"""AnySensor: one detector + classifier for whichever sensors are working.

Every sensor has its own ResNet-18 encoder and gives one token per image cell. A learned query attends over the tokens of the sensors
that are present, so the number of sensors is not fixed: an absent sensor is masked out. A per-sensor health estimate (trained on
injected faults) lowers the attention to a broken one. kind: any | concat (plain fusion baseline, absent sensor = zeros).
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 96


class Encoder(nn.Module):
    """RGB-like image + change channel -> D channels at stride 4 (targets are 8-16 px, so detail must be kept)."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = timm.create_model("resnet18", pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        old = self.net.conv1
        self.net.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            self.net.conv1.weight[:, :3] = old.weight
            self.net.conv1.weight[:, 3:] = old.weight.mean(1, keepdim=True)
        self.lat = nn.ModuleList([nn.Conv2d(c, D, 1) for c in (64, 64, 128, 256)])
        self.out = nn.Sequential(nn.Conv2d(D, D, 3, padding=1), nn.GroupNorm(8, D), nn.SiLU())
        self.register_buffer("m", torch.tensor([.485, .456, .406, 0.02]).view(1, 4, 1, 1))
        self.register_buffer("s", torch.tensor([.229, .224, .225, 0.05]).view(1, 4, 1, 1))

    def forward(self, x):
        f = self.net((x - self.m) / self.s)
        size = f[1].shape[-2:]                          # stride 4
        return self.out(sum(F.interpolate(l(a), size=size, mode="bilinear", align_corners=False) for l, a in zip(self.lat, f)))


class AnySensor(nn.Module):
    def __init__(self, sensors=2, kind="any", pretrained=True, classes=2):
        super().__init__()
        self.kind = kind
        self.enc = nn.ModuleList([Encoder(pretrained) for _ in range(sensors)])
        if kind == "any":
            self.id = nn.Parameter(torch.randn(sensors, D) * 0.02)
            self.q = nn.Conv2d(D, D, 1)
            self.k, self.v = nn.Conv2d(D, D, 1), nn.Conv2d(D, D, 1)
            self.health = nn.Sequential(nn.Linear(2 * D, 32), nn.SiLU(), nn.Linear(32, 1))
        else:
            self.mix = nn.Conv2d(D * sensors, D, 1)
        self.neck = nn.Sequential(nn.Conv2d(D, D, 3, padding=1), nn.GroupNorm(8, D), nn.SiLU(),
                                  nn.Conv2d(D, D, 3, padding=2, dilation=2), nn.GroupNorm(8, D), nn.SiLU())
        self.hm, self.reg = nn.Conv2d(D, classes, 1), nn.Conv2d(D, 4, 1)
        nn.init.constant_(self.hm.bias, -4.0)

    def forward(self, x, present):
        """x: (B, S, 4, H, W); present: (B, S), 1 = the sensor delivers something."""
        B, S = present.shape
        f = torch.stack([e(x[:, s]) for s, e in enumerate(self.enc)], 1)              # (B, S, D, h, w)
        p = present.view(B, S, 1, 1, 1)
        out = {}
        if self.kind == "concat":
            z = self.mix((f * p).flatten(1, 2))
        else:
            h = self.health(torch.cat([f.mean((3, 4)), f.std((3, 4))], -1)).squeeze(-1)  # (B, S) logit "healthy"
            t = (f + self.id.view(1, S, D, 1, 1)).flatten(0, 1)
            k, v = self.k(t).view_as(f), self.v(t).view_as(f)
            q = self.q((f * p).sum(1) / p.sum(1).clamp(min=1))
            a = (q.unsqueeze(1) * k).sum(2) / D ** 0.5 + 4 * F.logsigmoid(h).view(B, S, 1, 1)
            a = a.masked_fill(present.view(B, S, 1, 1) == 0, -1e4).softmax(1)
            z = (a.unsqueeze(2) * v).sum(1)
            out.update(health=h, att=a)
        z = self.neck(z)
        out.update(hm=self.hm(z), reg=self.reg(z))
        return out


def loss_fn(o, b, present):
    p, g = o["hm"].float().sigmoid().clamp(1e-4, 1 - 1e-4), b["hm"]
    pos = g.ge(0.999)
    n = pos.sum().clamp(min=1)
    fl = -(((1 - p) ** 2 * p.log())[pos].sum() + ((1 - g) ** 4 * p ** 2 * (1 - p).log())[~pos].sum()) / n
    m = b["mask"].unsqueeze(1)
    rl = (F.smooth_l1_loss(o["reg"].float(), b["reg"], reduction="none") * m).sum() / m.sum().clamp(min=1)
    l = fl + 0.5 * rl
    if "health" in o:
        w = present
        l = l + 0.2 * (F.binary_cross_entropy_with_logits(o["health"].float(), 1 - b["bad"], reduction="none") * w).sum() / w.sum()
    return l


@torch.no_grad()
def decode(o, k=8, stride=4):
    """(B, k, 7): score, p(bird), p(drone), cx, cy, w, h. The peak is found class-free, then its class is read."""
    p = o["hm"].float().sigmoid()
    a = p.max(1, keepdim=True).values
    a = a * (a == F.max_pool2d(a, 5, 1, 2))
    B, _, H, W = a.shape
    s, i = a.flatten(1).topk(k)
    g = lambda t: t.flatten(2).gather(2, i.unsqueeze(1).expand(-1, t.shape[1], -1))
    c, r = g(p), g(o["reg"].float())
    x, y = (i % W + r[:, 0]) * stride, (i // W + r[:, 1]) * stride
    return torch.stack([s, c[:, 0], c[:, 1], x, y, r[:, 2].exp() * 8, r[:, 3].exp() * 8], -1)
