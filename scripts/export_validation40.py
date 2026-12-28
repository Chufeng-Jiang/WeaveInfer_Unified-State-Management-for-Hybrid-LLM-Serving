"""Audit the RTX 5090 study and export compact, versionable results.

The input layout is documented in docs/experiments/archive/FLEXENGINE_4_0_CN.md. Fails on a
partial run instead of silently publishing a smaller comparison group.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from flexengine.research.benchmark.production import analyze
from flexengine.research.benchmark.production_workload import DIMENSIONS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(log, marker):
    return [json.loads(row.partition(marker + " ")[2]) for row in log.read_text().splitlines()
            if marker + " " in row]


def save(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def slo_breakdown(folder, group):
    """Recompute the overlap between TTFT and visible stream misses on successful runs."""
    first, interval = group["ttft_slo_ms"], group["itl_slo_ms"]
    late = gap = both = queued = dispatch = 0
    for i in range(group["repeats"]):
        with (folder / group["directory"] / f"r{i + 1}/requests.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                ttft, queue = row["ttft_ms"], row["client_queue_ms"]
                overdue = ttft is None or ttft > first
                stalled = max(row["sse_gaps_ms"], default=0) > interval
                late += overdue
                gap += stalled
                both += overdue and stalled
                queued += queue > first
                dispatch += ttft is not None and ttft - queue > first
    require(late + gap - both == group["requests"] - group["slo_pass"], "SLO accounting mismatch")
    return {"ttft_misses": late, "sse_misses": gap, "both_missed": both,
            "queue_over_ttft_slo": queued, "dispatch_over_ttft_slo": dispatch}


def study(root, logs, output):
    models = {"Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"}
    expected = {(m, "flexengine") for m in DIMENSIONS["model"]}
    expected.update((m, e) for m in models for e in DIMENSIONS["engine"])
    rows, diagnostics, rounds, comparisons = [], [], [], []
    with tempfile.TemporaryDirectory() as scratch:
        datasets = {"cross": "probe40", "pressure": "stress40", "formal": "formal40", "rate": "rates40"}
        for study_name, folder in datasets.items():
            directory = Path(scratch) / folder
            stats = analyze(root / folder, directory)
            groups = read(directory / "runs.json")
            require(all(r["audited"] and not r["failures"] and not r.get("profiling") for r in groups),
                    f"unaudited, failed or profiled group in {folder}")
            if study_name == "cross":
                require({(r["model"], r["engine"]) for r in groups} == expected and len(groups) == len(expected),
                        "incomplete cross-engine study")
                require(stats["matched_pairs"] == 6 and stats["requests"] == 624, "pairing mismatch")
            elif study_name == "formal":
                require(len(groups) == 2 and {r["model"] for r in groups} == models, "missing formal group")
                require(all(r["engine"] == "flexengine" and r["formal"] and r["independent_servers"] and r["repeats"] == 3
                            and r["requests"] == 3000 for r in groups), "formal sample size mismatch")
            elif study_name == "rate":
                require(len(groups) == 4 and stats["requests"] == 640
                        and {(r["model"], r["rate"]) for r in groups} == {(m, x) for m in models for x in (6, 12)},
                        "missing rate controls")
                for model in models:
                    pair = [r for r in groups if r["model"] == model]
                    fast, slow = sorted(pair, key=lambda row: -row["rate"])
                    trials = [read(root / folder / r["directory"] / "r1/workload.json") for r in (fast, slow)]
                    require(trials[0]["warmup"] == trials[1]["warmup"], "warmup mismatch")
                    for a, b in zip(trials[0]["requests"], trials[1]["requests"], strict=True):
                        require(all(a[k] == b[k] for k in ("seed", "prompt", "serial")), "offered prompt mismatch")
                        require(abs(a["arrival_offset_ns"] * 2 - b["arrival_offset_ns"]) <= 1, "bad arrival rate")
            else:
                require({r["pressure"] for r in groups} == {"low", "medium", "high"} and stats["requests"] == 48,
                        "missing pressure runs")
            rows.extend({"study": study_name, **r, **slo_breakdown(root / folder, r)} for r in groups)
            for name, data in (("engine", diagnostics), ("rounds", rounds), ("comparisons", comparisons)):
                path = directory / (name + ".csv")
                if path.is_file():
                    with path.open(encoding="utf8") as stream:
                        data.extend({"study": study_name, **row} for row in csv.DictReader(stream))
    formal = [r for r in diagnostics if r["study"] == "formal"]
    expected_servers = {(r["id"], str(i)) for r in rows if r["study"] == "formal" for i in range(1, 4)}
    require(len(formal) == 6 and {(r["id"], r["server"]) for r in formal} == expected_servers
            and all(r["matched_requests"] == "1000" and r["step_scope"] == "measured" for r in formal),
            "incomplete formal server traces")
    cold = records(logs / "cold35.log", "COLD35")
    tiers = records(logs / "tier35.log", "TIER35")
    for group in (cold, tiers):
        require(len(group) == 2 and {r["model"] for r in group} == models, "missing cold tests")
    compression = []
    for case in cold:
        require(case["fp32"]["max_logit_error"] == 0 and case["rows"] == 320, "FP32 restore mismatch")
        for kind in ("fp32", "bf16", "int8"):
            compression.append({k: case[k] for k in ("model", "prefix_tokens", "steps", "sequences", "rows")}
                               | {"format": kind, **case[kind]})
    require(all(r["cleanup_ok"] and r["matched"] == r["requests"] for r in tiers), "tiered replay mismatch")
    soak = read(root / "validation40/soak/report.json")
    require(soak["status"] == "passed" and soak["cancelled"] == len(soak["cycles"]) == 10, "incomplete soak")
    require(soak["completed"] == 60 and soak["rejected_invalid"] == 10 and soak["accepted"] == 70,
            "incomplete stability requests")
    stability = []
    for r in soak["cycles"]:
        end = r["drained"]
        require(not any(end[k] for k in ("active", "leases", "pending", "unaccounted_slots",
                                         "unaccounted_kv", "aborts", "duplicate_releases")), "leak on drain")
        stability.append({k: r[k] for k in ("cycle", "wall_s", "peak_waiting_sampled", "peak_running_sampled",
                                             "invalid_status")} | {k: v for k, v in end.items() if not isinstance(v, dict)}
                         | {"cold_" + k: v for k, v in end["cold"].items()})
    markers = list((root / "kernels40").glob("*/complete.json"))
    require(len(markers) == 1, "expected one profiling run")
    profile = markers[0].parent / read(markers[0])["attempt"]
    require("--profile-kernels" in read(profile / "server.json")["command"], "unprofiled group")
    measured = {json.loads(line)["server_request_id"]
                for line in (profile / "client/r1/requests.jsonl").read_text().splitlines()}
    require(len(measured) == 4 and None not in measured, "incomplete profiler requests")
    kernels = []
    observed = set()
    for line in (profile / "trace/steps.jsonl").read_text().splitlines():
        step = json.loads(line)
        ids = set(step["request_ids"])
        if ids & measured:
            require(ids <= measured, "mixed profiler warmup and measured step")
            observed.update(ids)
            kernels.append({k: step[k] for k in ("step", "batch_size", "prefill_tokens", "decode_tokens",
                                                 "kernel_launch_count", "launch_api_calls")}
                           | {"graph_replays": (step["cuda_graph_delta"] or {}).get("replays", 0)})
    require(observed == measured and all(r["kernel_launch_count"] for r in kernels), "incomplete profiler data")
    regression = logs / "final40.log"
    decode = records(regression, "DECODE34") if regression.is_file() else []
    if regression.is_file():
        expected_buckets = {(m, b) for m in models for b in (1, 2, 4, 8, 16)}
        require(len(decode) == 10 and {(r["model"], r["batch"]) for r in decode} == expected_buckets
                and all(r["rows"] == r["batch"] * 18 for r in decode), "incomplete CUDA graph trials")
    output.mkdir(parents=True, exist_ok=True)
    if decode:
        save(output / "decode.csv", decode)
    for label, data in (("runs", rows), ("rounds", rounds), ("engine", diagnostics),
                        ("comparisons", comparisons), ("compression", compression),
                        ("tiers", tiers), ("soak", stability), ("profile", kernels)):
        save(output / (label + ".csv"), data)
    print(f"Verified {len(rows)} groups, {sum(r['requests'] for r in rows)} HTTP requests and "
          f"{len(comparisons)} matched comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", dest="root", type=Path, default=Path("results"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
