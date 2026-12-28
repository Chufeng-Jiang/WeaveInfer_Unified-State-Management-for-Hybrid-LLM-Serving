"""Immutable inputs for a single-round matrix. Formal multi-round studies still use suite."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from flexengine import __version__
from flexengine.models.revisions import MODEL_REVISIONS
from flexengine.research.benchmark.production_workload import Case

NEMOTRON = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
ENGINE_NAMES = {"flexengine": "FlexEngine", "vllm": "vLLM", "sglang": "SGLang"}


@dataclass(frozen=True)
class Plan:
    models: dict[str, str]
    engines: dict[str, str]
    shapes: list[list[int]]
    concurrency: list[int]
    requests: int = 64
    warmup: int = 2
    prefix_share: int = 50
    arrival: str = "burst"
    rate: int = 128
    seed: int = 42
    seed_stride: int = 1000
    ttft_slo_ms: int = 2000
    itl_slo_ms: int = 200
    timeout: int = 600
    port: int = 18084
    startup_timeout: int = 840

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("engines", {}).get("flexengine") == "installed":
            data["engines"]["flexengine"] = __version__
        return cls(**data)

    def __post_init__(self):
        if not self.models or len(set(self.models.values())) != len(self.models):
            raise ValueError("provide uniquely named models")
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", tag) for tag in self.models):
            raise ValueError("invalid model tag")
        if not self.engines or self.engines.keys() - ENGINE_NAMES.keys():
            raise ValueError("expected flexengine, vllm or sglang")
        if any(not re.fullmatch(r"[0-9][\w.+-]*", v) for v in self.engines.values()):
            raise ValueError("pin each engine version")
        if self.arrival not in ("poisson", "burst"):
            raise ValueError("unsupported single-round arrival pattern")
        if not self.shapes or any(len(pair) != 2 for pair in self.shapes) or not self.concurrency:
            raise ValueError("provide input/output pairs and concurrency levels")
        if len(set(map(tuple, self.shapes))) != len(self.shapes) or len(set(self.concurrency)) != len(
            self.concurrency
        ):
            raise ValueError("duplicate cases in the matrix")
        for name, n in asdict(self).items():
            if name not in {"models", "engines", "shapes", "concurrency", "arrival"}:
                low = 0 if name in {"seed", "warmup", "prefix_share"} else 1
                if type(n) is not int or n < low:
                    raise ValueError(f"invalid {name}")
        if self.port > 65535 or self.seed_stride < self.requests + self.warmup:
            raise ValueError("invalid port or overlapping seed ranges")
        for tag in self.models:
            # Case checks model, shape and cache policy against the runtime registry.
            list(self.matrix(tag, next(iter(self.engines))))

    @property
    def size(self):
        return len(self.models) * len(self.engines) * len(self.shapes) * len(self.concurrency)

    @property
    def revisions(self):
        return {name: MODEL_REVISIONS[name] for name in self.models.values()}

    @property
    def fingerprint(self):
        data = {"plan": asdict(self), "revisions": self.revisions}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def matrix(self, tag, engine):
        for n, ((length, output), c) in enumerate(product(self.shapes, self.concurrency)):
            yield (
                Case(self.models[tag], engine, c, length, output, self.prefix_share, self.arrival, "low"),
                self.seed + self.seed_stride * n,
            )

    def capacity(self, tag, engine):
        return max(
            (c for c, _ in self.matrix(tag, engine)),
            key=lambda c: (c.input_length + c.output_length, c.concurrency),
        )
