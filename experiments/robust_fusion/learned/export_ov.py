"""Learned model -> OpenVINO for the demo. Usage: python export_ov.py full_s0.pt WEIGHTS_DIR (writes learned.xml/.bin)"""
import sys

import numpy as np
import openvino as ov
import torch

import faults  # noqa: F401  (sets import paths)
from net import RobustFusion


class Heads(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x, x2, stats):
        o = self.n(x, x2, stats)
        return tuple(o[c][k] for c in ("ir", "rgb") for k in ("hm", "wh", "reg")) + (torch.sigmoid(o["rel"]),)


if __name__ == "__main__":
    c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    n = RobustFusion(c["kind"])
    n.load_state_dict(c["model"])
    h = Heads(n.eval()).eval()
    x = (torch.rand(1, 3, 512, 640), torch.rand(1, 3, 512, 640), torch.randn(1, 2, 5))
    m = ov.convert_model(torch.export.export(h, x))
    ov.save_model(m, f"{sys.argv[2]}/learned.xml", compress_to_fp16=False)
    r = ov.Core().compile_model(m, "CPU")([v.numpy() for v in x])
    with torch.no_grad():
        print("max |difference| per output:", [round(float(np.abs(r[i] - t.numpy()).max()), 5) for i, t in enumerate(h(*x))])
