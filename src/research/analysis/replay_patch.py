"""Score 3.2 steps against the original, 3.3.0 and 3.3.1 cost predictions.

Use a trusted local 3.3.0 checkout. Only model metadata is loaded, but the
current CUDA device must match the one used to record the 3.2 traces.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from runpy import run_path
from statistics import fmean

from flexengine.research.analysis.compare_versions import _measured_steps, _read, _rows
from flexengine.research.analysis.replay_cost import _metadata_only_adapter, replay
from flexengine.scheduler.cost_model.model import ArchitectureCost


def _baseline_cost(root: Path):
    # 3.3.0 cost.py is self-contained. Keep the active flexengine package and
    # sys.path untouched, so its imports continue to select the patched code.
    package = root / "src" / "flexengine"
    if run_path(str(package / "__init__.py")).get("__version__") != "3.3.0":
        raise ValueError("--baseline-33 must point to the trusted 3.3.0 source tree")
    return run_path(str(package / "engine" / "scheduler" / "cost.py"))["ArchitectureCost"]


def _run(directory, original):
    engine = directory / "engine-trace"
    meta = _read(engine / "run_metadata.json")
    config = meta["config"]
    if _read(directory / "server.json")["version"] != "3.2.0" or config["scheduler_policy"] != "state_aware":
        raise ValueError(f"expected a 3.2 state_aware run: {directory}")
    steps = _rows(engine / "steps.jsonl")
    warmup = _read(directory / "warmup.json")
    _measured_steps(steps, warmup, _read(directory / "health.json"), "state_aware", config["attention_backend"])
    boundary = warmup["measured_from_step"]
    layout = steps[0]["cost_model"]
    fields = ("family", "kv_bytes_per_token", "state_bytes_per_request")
    for row in steps:
        if any(row["cost_model"][field] != layout[field] for field in fields):
            raise ValueError(f"inconsistent architecture: {directory}")
        for key in ("gpu_ms", "predicted_ms"):
            value = row[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {key} at step {row['step']}: {directory}")

    adapter = _metadata_only_adapter(config)
    args = (adapter, layout["kv_bytes_per_token"], layout["state_bytes_per_request"])
    baseline, patch = original(*args), ArchitectureCost(*args)
    for cost in (baseline, patch):
        if (
            not cost.hardware
            or cost.hardware["gpu"] != meta["gpu"]
            or cost.hardware["gpu_total_bytes"] != meta["gpu_total_bytes"]
            or cost.family != layout["family"]
            or cost.weights != patch.weights
        ):
            raise ValueError(f"replay device or architecture mismatch: {directory}")

    # Both estimators see this run's warmup. replay predicts before observe
    # and returns only the steps following the warmup boundary.
    old = replay(steps, boundary, baseline)
    new = replay(steps, boundary, patch)
    pairs = []
    for (actual, v32, _, v33), (_, _, _, v331) in zip(old, new, strict=True):
        if not all(math.isfinite(pred) and pred > 0 for pred in (v33, v331)):
            raise ValueError(f"invalid replay prediction: {directory}")
        pairs.append((actual, v32, v33, v331))
    identity = (config["model_revision"], patch.weights, *(layout[field] for field in fields))
    return config["model"], identity, pairs


def analyze(root: Path, baseline_33: Path):
    original = _baseline_cost(baseline_33)
    identities = {}
    runs = defaultdict(int)
    by_model = defaultdict(list)
    for directory in sorted(root.glob("*/v32_state_aware/r*")):
        if not directory.is_dir():
            continue
        model, identity, pairs = _run(directory, original)
        if identities.setdefault(model, identity) != identity:
            raise ValueError(f"inconsistent model revision or layout: {model}")
        runs[model] += 1
        by_model[model].extend(pairs)

    if not by_model:
        raise ValueError("no 3.2 state-aware traces")
    rows = []
    for model, pairs in sorted(by_model.items()):
        # Pool individual steps, not per-run means or rounded percentages.
        row = {"model": model, "runs": runs[model], "steps": len(pairs), "parameter_bytes": identities[model][1]}
        for i, label in enumerate(("v32", "v33_p95", "v331_p95"), 1):
            row[f"{label}_mae_ms"] = round(fmean(abs(pair[i] - pair[0]) for pair in pairs), 4)
            row[f"{label}_under_pct"] = round(100 * fmean(pair[i] * (1 + 1e-12) < pair[0] for pair in pairs), 3)
        rows.append(row)
    with (root / "calibration.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline-33", type=Path, required=True, help="trusted 3.3.0 source tree")
    args = parser.parse_args()
    for row in analyze(args.root, args.baseline_33):
        print(row)


if __name__ == "__main__":
    main()
