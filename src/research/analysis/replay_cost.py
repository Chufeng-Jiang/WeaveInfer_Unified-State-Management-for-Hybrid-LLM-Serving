"""Replay v3.2 batch shapes and measured GPU times through the v3.3 estimator.

One pass per server, including its warmup for calibration. Score only the
measured steps. No future timing or other run is used for prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch

from flexengine.scheduler.cost_model.model import ArchitectureCost


def replay(steps, boundary, cost):
    if not 0 < boundary < len(steps):
        raise ValueError("invalid warmup length")
    output = []
    for i, row in enumerate(steps):
        features = tuple(row[k] for k in ("prefill_tokens", "decode_tokens", "context_tokens", "batch_size"))
        actual = row["gpu_ms"]
        v2 = cost.estimate(*features)
        if i >= boundary:
            output.append((actual, row["predicted_ms"], v2.p50_ms, v2.p95_ms))
        cost.observe(*features, actual)
    return output


def _metadata_only_adapter(config):
    # Get exact parameter sizes, including tied embeddings, without reading
    # weights or allocating model tensors on the device.
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    cfg = AutoConfig.from_pretrained(config["model"], revision=config["model_revision"],
                                    trust_remote_code=False, local_files_only=True)
    if cfg.model_type != "qwen3_5" or config["dtype"] != "bfloat16":
        raise ValueError("expected a BF16 Qwen3.5 baseline")
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg.text_config).to(dtype=torch.bfloat16)
    return SimpleNamespace(model=model, config=model.config, device=config["device"])


def analyze(root):
    rows = []
    for directory in sorted(root.glob("*/v32_state_aware/r*")):
        engine = directory / "engine-trace"
        meta = json.loads((engine / "run_metadata.json").read_text())
        config = meta["config"]
        steps = [json.loads(line) for line in (engine / "steps.jsonl").read_text().splitlines()]
        boundary = json.loads((directory / "warmup.json").read_text())["measured_from_step"]
        layout = steps[0]["cost_model"]
        adapter = _metadata_only_adapter(config)
        cost = ArchitectureCost(adapter, layout["kv_bytes_per_token"], layout["state_bytes_per_request"])
        if (not cost.hardware or cost.hardware["gpu"] != meta["gpu"]
                or cost.hardware["gpu_total_bytes"] != meta["gpu_total_bytes"]
                or layout["family"] != cost.family):
            raise ValueError(f"replay device or architecture mismatch: {directory}")
        pairs = replay(steps, boundary, cost)
        stats = {"model": config["model"], "run": directory.name, "steps": len(pairs),
                 "parameter_bytes": cost.weights}
        for i, label in enumerate(("v32", "v33_p50", "v33_p95"), 1):
            stats[f"{label}_mae_ms"] = round(fmean(abs(row[i] - row[0]) for row in pairs), 4)
            stats[f"{label}_under_pct"] = round(100 * fmean(row[i] < row[0] for row in pairs), 3)
        rows.append(stats)
    if not rows:
        raise ValueError("no 3.2 state-aware traces")
    with (root / "cost_replay.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for row in analyze(parser.parse_args().root):
        print(row)
