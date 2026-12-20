"""Command line: `python -m sensync inspect manifest.yaml` | `python -m sensync run recipe.yaml`."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .manifest import load_manifest
from .pipeline import run_recipe


def describe(rec) -> str:
    lines = [f"recording '{rec.id}', reference={rec.reference}, {len(rec.streams)} streams"]
    for sid, s in rec.streams.items():
        dur = (s.t_ns[-1] - s.t_ns[0]) / 1e9 if s.n > 1 else 0.0
        rate = (s.n - 1) / dur if dur > 0 else float("nan")
        ties = int(np.sum(np.diff(s.t_ns) == 0))
        lines.append(f"  {sid:8s} {s.kind:7s} {s.driver:15s} n={s.n:<8d} {dur:8.2f}s  ~{rate:9.1f} Hz  ties={ties}  "
                     f"clock={s.clock.status}  pose={'set' if s.pose is not None else '-'}  "
                     f"intrinsics={'given' if s.meta.get('intrinsics_known') else 'ASSUMED' if s.intrinsics else '-'}")
        if sid in rec.labels:
            lab = rec.labels[sid]
            srcs = {k: int((lab.source == k).sum()) for k in np.unique(lab.source)}
            lines.append(f"           labels: {len(lab)} {srcs}")
    if rec.warnings:
        lines.append("warnings:")
        lines += [f"  - {w}" for w in rec.warnings]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sensync")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect", help="load a manifest and summarise every stream (first thing to run on new data)")
    a.add_argument("manifest")
    b = sub.add_parser("run", help="run a recipe (manifest + stages)")
    b.add_argument("recipe")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "inspect":
            print(describe(load_manifest(args.manifest)))
        else:
            rec = run_recipe(args.recipe, verbose=True)
            print(describe(rec))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
