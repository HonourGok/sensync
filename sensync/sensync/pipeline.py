"""recipe.yaml -> run stages on a manifest.

    manifest: manifest.yaml          # relative to the recipe file
    stages:
      - time_align: {}
      - spatial_align: {}
      - labels_from_tracks: {streams: [rgb1, ir1], every: 15}
      - label_fill: {}
      - label_transfer: {sources: [rgb1, ir1], targets: [ev1]}
      - export: {format: canonical, out: out}   # relative to the recipe file
"""
from __future__ import annotations

from pathlib import Path

import yaml

from . import align, export, labels, resample, spatial  # noqa: F401  (register stages)
from .manifest import load_manifest
from .registry import STAGES


def run_recipe(path, verbose=False):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    unknown = sorted(set(cfg) - {"manifest", "stages"})
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in recipe; allowed: ['manifest', 'stages']")
    rec = load_manifest(path.parent / cfg["manifest"])
    for step in cfg.get("stages", []):
        if len(step) != 1:
            raise ValueError(f"each stage must be a single 'name: {{kwargs}}' entry, got {step}")
        (name, kwargs), = step.items()
        kwargs = dict(kwargs or {})
        if name == "export" and "out" in kwargs:
            kwargs["out"] = str(path.parent / kwargs["out"])
        if verbose:
            print(f"-> {name} {kwargs}")
        rec = STAGES[name](**kwargs).run(rec)
    return rec
