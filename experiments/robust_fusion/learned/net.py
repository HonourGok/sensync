"""Mid fusion that learns when and where to trust each camera. Warm-started from mid_aux.

kind: augment     = the mid_aux network unchanged (control)
      reliability = + a reliability score per camera, added to the fusion gates at every scale
      full        = + learned local alignment: RGB features are moved onto the IR features before fusion
Outputs: head on the IR image's labels ("ir"), head on RGB's own labels on the same grid ("rgb"), reliability, flow.
Both heads read the fused features, so either camera can support either output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import CH, MidFusion, Head

STAT = 5


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.ModuleList([nn.Linear(CH[-1], 32) for _ in range(2)])
        self.net = nn.Sequential(nn.Linear(2 * (32 + STAT), 64), nn.ReLU(inplace=True), nn.Linear(64, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 3.0)            # start by trusting both

    def forward(self, fi, fr, stats):
        z = [torch.cat([l(f.mean((2, 3))), s], 1) for l, f, s in zip(self.f, (fi, fr), stats.unbind(1))]
        return self.net(torch.cat(z, 1))


class LocalAlign(nn.Module):
    """Expected displacement from a local correlation window (radius R cells of stride 16)."""
    R = 5

    def __init__(self, d=64):
        super().__init__()
        self.q, self.k = nn.Conv2d(CH[2], d, 1), nn.Conv2d(CH[2], d, 1)
        self.t = nn.Parameter(torch.tensor(10.0))
        self.null = nn.Parameter(torch.tensor(0.5))          # evidence for "stay where the calibration says"
        r = torch.arange(-self.R, self.R + 1.0)
        dy, dx = torch.meshgrid(r, r, indexing="ij")
        self.register_buffer("d", torch.stack([dx.flatten(), dy.flatten()]))   # (2, n)

    def forward(self, fi, fr, rel):
        q, k = F.normalize(self.q(fi), dim=1), F.normalize(self.k(fr), dim=1)
        B, C, H, W = q.shape
        n = 2 * self.R + 1
        k = F.unfold(k, n, padding=self.R).view(B, C, n * n, H, W)
        c = (q.unsqueeze(2) * k).sum(1)                       # (B, n*n, H, W)
        c = torch.cat([c, self.null.expand(B, 1, H, W)], 1) * self.t
        p = c.softmax(1)
        flow = torch.einsum("bnhw,cn->bchw", p[:, :-1], self.d)       # in stride-16 cells: IR position -> RGB position
        # without two working cameras there is nothing to match
        return flow * torch.sigmoid(rel).prod(1).view(B, 1, 1, 1)


def warp(f, flow16, stride):
    f, flow16 = f.float(), flow16.float()                    # half precision is too coarse for coordinates
    B, _, H, W = f.shape
    fl = F.interpolate(flow16, size=(H, W), mode="bilinear", align_corners=False) * (16 / stride)
    y, x = torch.meshgrid(torch.arange(H, device=f.device, dtype=fl.dtype), torch.arange(W, device=f.device, dtype=fl.dtype),
                          indexing="ij")
    g = torch.stack([(x + fl[:, 0] + 0.5) * 2 / W - 1, (y + fl[:, 1] + 0.5) * 2 / H - 1], -1)
    return F.grid_sample(f, g, padding_mode="border", align_corners=False)


class RobustFusion(nn.Module):
    def __init__(self, kind="full"):
        super().__init__()
        assert kind in ("augment", "reliability", "full")
        self.kind = kind
        self.base = MidFusion(pretrained=False, aux=False)
        self.head_rgb = Head()
        self.rel = Reliability() if kind != "augment" else None
        self.align = LocalAlign() if kind == "full" else None

    def warm_start(self, sd):
        miss = self.base.load_state_dict({k: v for k, v in sd.items() if not k.startswith("aux_")}, strict=True)
        self.head_rgb.load_state_dict(self.base.head.state_dict())    # same input (fused neck), so start from the IR head
        return miss

    def forward(self, x, x2, stats):
        b = self.base
        fi, fr = b.b_ir(x), b.b_rgb(x2)
        out = {}
        rel = None
        if self.rel is not None:
            rel = self.rel(fi[-1], fr[-1], stats)
            out["rel"] = rel
        if self.align is not None:
            flow = self.align(fi[2], fr[2], rel)
            fr = [warp(f, flow, s) for f, s in zip(fr, (4, 8, 16, 32))]
            out["flow"] = flow
        fused = []
        for m, a, c in zip(b.fuse, fi, fr):
            if rel is None:
                fused.append(m(a, c)[0])
                continue
            lr = F.logsigmoid(rel)
            # the residual mixing path must also stop reading an unusable camera
            r = lr.exp()
            cat = torch.cat([a * r[:, :1, None, None], c * r[:, 1:, None, None]], 1)
            g = torch.softmax(m.gate(torch.cat([a, c], 1)) + 4 * lr[:, :, None, None], 1)
            fused.append(g[:, :1] * a + g[:, 1:] * c + m.mix(cat))
        n = b.neck(fused)
        out["ir"], out["rgb"] = b.head(n), self.head_rgb(n)
        return out
