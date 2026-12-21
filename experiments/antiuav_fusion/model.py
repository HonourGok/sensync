"""CenterNet-style single-class detector on a ResNet-18 backbone; single sensor, early fusion and mid fusion."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

CH = (64, 128, 256, 512)   # resnet18 features at strides 4, 8, 16, 32


def backbone(in_chans=3, pretrained=True):
    return timm.create_model("resnet18", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4),
                             in_chans=in_chans)


class Neck(nn.Module):
    """Top-down FPN to stride 4."""

    def __init__(self, ch=CH, out=128):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, out, 1) for c in ch])
        self.smooth = nn.Sequential(nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True))

    def forward(self, feats):
        x = self.lat[-1](feats[-1])
        for f, l in zip(reversed(feats[:-1]), reversed(self.lat[:-1])):
            x = F.interpolate(x, size=f.shape[-2:], mode="nearest") + l(f)
        return self.smooth(x)


class Head(nn.Module):
    def __init__(self, c=128):
        super().__init__()

        def br(o, bias=0.0):
            m = nn.Sequential(nn.Conv2d(c, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, o, 1))
            nn.init.constant_(m[-1].bias, bias)
            return m
        self.hm, self.wh, self.reg = br(1, -2.19), br(2), br(2)

    def forward(self, x):
        return {"hm": self.hm(x), "wh": self.wh(x), "reg": self.reg(x)}


class CenterNet(nn.Module):
    """Single sensor (in_chans=3) or early fusion (in_chans=4: RGB + IR)."""

    def __init__(self, in_chans=3, pretrained=True):
        super().__init__()
        self.backbone = backbone(in_chans, pretrained)
        self.neck, self.head = Neck(), Head()

    def forward(self, x, x2=None):
        return self.head(self.neck(self.backbone(x)))


class GatedFusion(nn.Module):
    """Per-pixel softmax weights over the two sensors + a residual mixing term."""

    def __init__(self, c):
        super().__init__()
        self.gate = nn.Conv2d(2 * c, 2, 1)
        self.mix = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.BatchNorm2d(c))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, a, b):
        cat = torch.cat([a, b], 1)
        g = torch.softmax(self.gate(cat), 1)
        return g[:, :1] * a + g[:, 1:] * b + self.mix(cat), g


class MidFusion(nn.Module):
    """Two ResNet-18 streams (IR, RGB on the IR grid), gated feature fusion at every scale.
    in_ch=6 when frame t-1 is stacked; aux=True adds a detection head on the RGB stream alone, trained with RGB's
    own labels (carried through the same warp), so the RGB stream learns to find the target by itself."""

    def __init__(self, pretrained=True, in_ch=3, aux=False):
        super().__init__()
        self.b_ir, self.b_rgb = backbone(in_ch, pretrained), backbone(in_ch, pretrained)
        self.fuse = nn.ModuleList([GatedFusion(c) for c in CH])
        self.neck, self.head = Neck(), Head()
        self.aux = aux
        if aux:
            self.aux_neck, self.aux_head = Neck(), Head()
        self.last_gates = None

    def forward(self, x, x2):
        fi, fr = self.b_ir(x), self.b_rgb(x2)
        out, gates = [], []
        for f, a, b in zip(self.fuse, fi, fr):
            o, g = f(a, b)
            out.append(o)
            gates.append(g.detach())
        self.last_gates = gates
        o = self.head(self.neck(out))
        if self.aux and self.training:
            o["aux"] = self.aux_head(self.aux_neck(fr))
        return o


def build(mode, pretrained=True, temporal=False, aux=False):
    k = 2 if temporal else 1
    if mode == "mid":
        return MidFusion(pretrained, 3 * k, aux)
    return CenterNet((4 if mode == "early" else 3) * k, pretrained)


# ------------------------------------------------------------------------------------------------------- loss
def focal_loss(pred_logit, gt):
    p = torch.sigmoid(pred_logit.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum()
    return -(pos_l.sum() + neg_l.sum()) / n.clamp(min=1.0)


def gather(feat, ind):
    B, C, H, W = feat.shape
    f = feat.view(B, C, H * W)
    return f.gather(2, ind.view(B, 1, 1).expand(B, C, 1)).squeeze(2)


def loss_fn(out, b, w_wh=0.1, w_reg=1.0, w_aux=0.5):
    total, parts = _det_loss(out, b, "", w_wh, w_reg)
    if "aux" in out and "a_hm" in b:
        la, pa = _det_loss(out["aux"], b, "a_", w_wh, w_reg)
        total = total + w_aux * la
        parts["aux"] = la.item()
    return total, parts


def _det_loss(out, b, p, w_wh, w_reg):
    b = {k[len(p):]: v for k, v in b.items() if k.startswith(p)} if p else b
    l_hm = focal_loss(out["hm"], b["hm"])
    m = b["mask"].unsqueeze(1)
    n = m.sum().clamp(min=1.0)
    l_wh = (torch.abs(gather(out["wh"].float(), b["ind"]) - b["wh"]) * m).sum() / n
    l_reg = (torch.abs(gather(out["reg"].float(), b["ind"]) - b["reg"]) * m).sum() / n
    return l_hm + w_wh * l_wh + w_reg * l_reg, {"hm": l_hm.item(), "wh": l_wh.item(), "reg": l_reg.item()}


@torch.no_grad()
def decode(out, k=10, stride=4):
    """-> (B, k, 5) boxes x, y, w, h, score in input pixels."""
    hm = torch.sigmoid(out["hm"].float())
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    hm = hm * keep
    B, _, H, W = hm.shape
    s, idx = hm.view(B, -1).topk(k)
    ys, xs = (idx // W).float(), (idx % W).float()
    wh = out["wh"].float().view(B, 2, -1).gather(2, idx.unsqueeze(1).expand(B, 2, k))
    rg = out["reg"].float().view(B, 2, -1).gather(2, idx.unsqueeze(1).expand(B, 2, k))
    cx, cy = (xs + rg[:, 0]) * stride, (ys + rg[:, 1]) * stride
    w, h = wh[:, 0].clamp(min=0.5) * stride, wh[:, 1].clamp(min=0.5) * stride
    return torch.stack([cx - w / 2, cy - h / 2, w, h, s], 2)
