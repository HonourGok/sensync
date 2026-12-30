"""python figure.py RUNS OUT.png [FLIGHT] : when each sensor alone, and all four together, had the drone within 1 m."""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

s = sys.argv[3] if len(sys.argv) > 3 else "Pham4"
R = pickle.load(open(f"{sys.argv[1]}/{s}.pkl", "rb"))["runs"]
rows = [("Livox Avia (LiDAR)", ("avia",)), ("Mid-360 (LiDAR)", ("mid",)), ("Radar", ("radar",)), ("All four, fused", ("avia", "mid", "radar", "cam"))]
fig, ax = plt.subplots(figsize=(9, 2.6), dpi=160)
for y, (n, c) in enumerate(rows[::-1]):
    v = R["learned", c, None, None]
    ok = v["err"] < 1
    col = "#2a78d6" if y else "#1b8a5a"
    ax.bar(v["t"], 0.62, 0.11, y - 0.31, align="edge", color="#e6e6e3", linewidth=0)
    ax.bar(v["t"][ok], 0.62, 0.11, y - 0.31, align="edge", color=col, linewidth=0)
    ax.text(v["t"][-1] + 2, y, f"{ok.mean():.0%}", va="center", fontsize=10, color="#222")
ax.set_yticks(range(4), [r[0] for r in rows[::-1]], fontsize=10)
ax.set_xlabel("time in flight, s", fontsize=9)
ax.set_xlim(0, v["t"][-1] + 14)
ax.set_title(f"Drone located within 1 m ({s}; grey = not located)", fontsize=10, loc="left")
ax.tick_params(axis="y", length=0)
[ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
fig.tight_layout()
fig.savefig(sys.argv[2])
