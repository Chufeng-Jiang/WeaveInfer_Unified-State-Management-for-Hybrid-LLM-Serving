"""Check package entry points and the canonical 5.0 module tree."""
from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("engine.config", "core.config"),
        ("engine.scheduler.state", "core.request"),
        ("engine.scheduler.cost", "scheduler.cost_model.model"),
        ("engine.kv_cache.allocator", "memory.allocator"),
        ("engine.execution.cuda_graph", "execution.graphs.cuda_graph"),
        ("engine.sampling.sampler", "execution.sampling.sampler"),
        ("inference.models.qwen2", "models.qwen.adapter"),
        ("inference.models.registry", "models.registry"),
        ("inference.attention.flashinfer_backend", "kernels.attention.flashinfer_backend"),
        ("inference.kernels.rmsnorm", "kernels.normalization.rmsnorm"),
        ("operations.observability.traces", "observability.traces"),
    ],
)
def test_single_public_module_tree(old, new):
    canonical = import_module(f"weaveinfer.{new}")
    assert canonical.__name__ == f"weaveinfer.{new}"
    with pytest.raises(ModuleNotFoundError):
        import_module(f"weaveinfer.{old}")


def test_source_cli_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "weaveinfer", "benchmark", "--help"],
        cwd=tmp_path,
        env=env,
        timeout=60,
        text=True,
        capture_output=True,
        check=True,
    )
    assert all(command in proc.stdout for command in ("run", "resume", "validate", "report"))
