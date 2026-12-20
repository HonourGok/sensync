"""Plugin registries: readers (file formats), drivers (sensor semantics), stages (pipeline steps)."""
from __future__ import annotations


class Registry(dict):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def register(self, name: str):
        def deco(obj):
            if name in self and self[name] is not obj:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self[name] = obj
            obj.name = name
            return obj

        return deco

    def __missing__(self, key):
        raise KeyError(f"unknown {self.kind} '{key}'. available: {sorted(self.keys())}")


READERS = Registry("reader")
DRIVERS = Registry("driver")
STAGES = Registry("stage")
