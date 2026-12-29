"""Convert the PyTorch checkpoints to OpenVINO (about 5x faster on CPU). Usage: python export_ov.py WEIGHTS_DIR"""
import os
import sys

import numpy as np
import openvino as ov
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "antiuav_fusion"))
from model import build  # noqa: E402


class Heads(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x, x2=None):
        o = self.n(x, x2)
        return o["hm"], o["wh"], o["reg"]


for m, h, w in [("ir", 512, 640), ("rgb", 544, 960), ("mid_aux", 512, 640)]:
    c = torch.load(f"{sys.argv[1]}/{m}.pt", map_location="cpu", weights_only=True)
    n = build(c["mode"], False, False, c.get("aux", False)).eval()
    n.load_state_dict(c["model"])
    x = tuple(torch.rand(1, 3, h, w) for _ in range(2 if "mid" in m else 1))
    mm = ov.convert_model(torch.export.export(Heads(n).eval(), x))
    ov.save_model(mm, f"{sys.argv[1]}/{m}.xml", compress_to_fp16=False)
    r = ov.Core().compile_model(mm, "CPU")([v.numpy() for v in x])
    with torch.no_grad():
        print(m, "max |heatmap logit difference|", float(np.abs(r[0] - n(*x)["hm"].numpy()).max()))
