"""Three-way trace replay using local synthetic steps with no GPU or model downloads."""

import csv
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from flexengine.research.analysis import replay_patch


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    root = tmp_path / "baseline"
    package = root / "src" / "flexengine"
    scheduler = package / "engine" / "scheduler"
    scheduler.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "3.3.0"', encoding="utf8")
    # Distinct from the live cost model. Last latency plus one millisecond
    # makes observation order and warmup handling visible in the CSV.
    (scheduler / "cost.py").write_text(
        """
from types import SimpleNamespace

class ArchitectureCost:
    def __init__(self, adapter, kv, state):
        self.hardware = {"gpu": "Fake", "gpu_total_bytes": 1024}
        self.weights = 400000000
        self.family = adapter.config.model_type
        self.previous = 0

    def estimate(self, *args):
        return SimpleNamespace(p50_ms=0, p95_ms=self.previous + 1)

    def observe(self, *args):
        self.previous = args[-1]
""",
        encoding="utf8",
    )
    props = SimpleNamespace(name="Fake", total_memory=1024, major=12, minor=0, multi_processor_count=64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    adapter = SimpleNamespace(
        model=SimpleNamespace(parameters=lambda: [SimpleNamespace(nbytes=400_000_000)]),
        config=SimpleNamespace(model_type="tiny"),
        device="cuda:0",
    )
    monkeypatch.setattr(replay_patch, "_metadata_only_adapter", lambda config: adapter)
    return root


def write_run(root, model, run, measured, gpu="Fake", revision="abc"):
    directory = root / model / "v32_state_aware" / run
    engine = directory / "engine-trace"
    engine.mkdir(parents=True)
    config = {
        "model": model,
        "model_revision": revision,
        "scheduler_policy": "state_aware",
        "attention_backend": "triton",
    }
    meta = {"gpu": gpu, "gpu_total_bytes": 1024, "config": config}
    (engine / "run_metadata.json").write_text(json.dumps(meta), encoding="utf8")
    (directory / "server.json").write_text('{"version": "3.2.0"}', encoding="utf8")
    (directory / "warmup.json").write_text('{"measured_from_step": 2}', encoding="utf8")
    layout = {"family": "tiny", "kv_bytes_per_token": 100, "state_bytes_per_request": 200}
    rows = [
        {
            "step": i,
            "policy": "state_aware",
            "attention": "triton",
            "running": 0,
            "waiting": 0,
            "cost_model": layout,
            "gpu_ms": value,
            "predicted_ms": 5,
            "prefill_tokens": 0,
            "decode_tokens": 1,
            "context_tokens": 32,
            "batch_size": 1,
        }
        for i, value in enumerate([900, 4, *measured], 1)
    ]
    (directory / "health.json").write_text(json.dumps({"steps": len(rows)}), encoding="utf8")
    path = engine / "steps.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return path


def test_cli_pools_measured_steps_across_independent_runs(tmp_path, baseline, monkeypatch):
    source = write_run(tmp_path, "A", "r1", [6])
    write_run(tmp_path, "A", "r2", [2, 8])
    write_run(tmp_path, "B", "r1", [4])
    original = source.read_bytes()
    monkeypatch.setattr(sys, "argv", ["replay_patch", str(tmp_path), "--baseline-33", str(baseline)])
    replay_patch.main()
    assert source.read_bytes() == original
    with (tmp_path / "calibration.csv").open(encoding="utf8") as stream:
        a, b = csv.DictReader(stream)
    assert [a["model"], b["model"]] == ["A", "B"]
    assert (a["runs"], a["steps"], a["parameter_bytes"]) == ("2", "3", "400000000")
    # Actual timings [6, 2, 8]. Predictions [5, 5, 5], [5, 5, 3], [4, 4, 4].
    for label, expected in (("v32", 2.3333), ("v33_p95", 3.0), ("v331_p95", 2.6667)):
        assert float(a[f"{label}_mae_ms"]) == expected
        assert float(a[f"{label}_under_pct"]) == 66.667
    assert b["steps"] == "1" and float(b["v331_p95_mae_ms"]) == 0
    assert float(b["v331_p95_under_pct"]) == 0


@pytest.mark.parametrize("problem", ["gpu", "version", "order", "revision", "timing"])
def test_incompatible_or_corrupt_inputs_do_not_publish_partial_results(tmp_path, baseline, problem):
    write_run(tmp_path, "A", "r1", [6])
    step_file = write_run(
        tmp_path,
        "A",
        "r2",
        [5],
        gpu="Other" if problem == "gpu" else "Fake",
        revision="other" if problem == "revision" else "abc",
    )
    if problem == "version":
        (baseline / "src/flexengine/__init__.py").write_text('__version__ = "3.3.1"', encoding="utf8")
    elif problem in ("order", "timing"):
        steps = [json.loads(line) for line in step_file.read_text().splitlines()]
        if problem == "order":
            steps.reverse()
        else:
            steps[-1]["gpu_ms"] = -1
        step_file.write_text("".join(json.dumps(row) + "\n" for row in steps), encoding="utf8")
    with pytest.raises(ValueError):
        replay_patch.analyze(tmp_path, baseline)
    assert not (tmp_path / "calibration.csv").exists()
