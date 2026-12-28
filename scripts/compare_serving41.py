"""Compare two audited FlexEngine suite directories, retaining failed runs without speedups.

paired.csv pools raw samples and rounds.csv pairs individual trials. Step counts,
GPU times and tokens exclude warmups. Mixed steps process prefill AND decode
tokens. Per-1k costs use actual output tokens (including early stops).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from flexengine.research.benchmark.production import analyze
from flexengine.research.benchmark.production_http import summarize
from flexengine.research.benchmark.production_workload import DIMENSIONS

CASE = tuple(k for k in DIMENSIONS if k != "engine")
CONTROLS = (*CASE, "revision", "served_model", "rate", "seed", "warmup", "requested_per_round", "timeout",
            "ttft_slo_ms", "itl_slo_ms", "smoke", "formal", "independent_servers")
METRICS = ("requests", "completed", "failures", "timeouts", "rejected", "output_tokens", "wall_s", "output_tok_s",
           "slo_pass", "slo_pct", "goodput_rps", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
           "sse_gap_p95_ms", "token_itl_p95_ms", "client_queue_p95_ms", "dispatch_ttft_p95_ms")
# Compare resource limits, while allowing version-specific execution switches.
RESOURCE_KEYS = ("dtype", "max_model_len", "max_num_seqs", "max_num_batched_tokens", "prefill_chunk_size",
                 "hybrid_state_slots", "kv_block_size", "kv_num_blocks", "prefix_cache", "checkpoint_policy",
                 "checkpoint_slots", "checkpoint_interval", "cold_slots", "cold_dtype", "cuda_graph",
                 "scheduler_policy", "attention_backend", "ttft_slo_ms", "itl_slo_ms", "hybrid_state_backend",
                 "batched_decode", "hybrid_kernels", "selective_lm_head", "cold_prefetch", "cost_microbench")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def environment(server, run):
    info = read(server / "server.json")
    meta = read(server / "trace/run_metadata.json")
    cfg = meta["config"]
    if (info["engine"] != run["engine"] or cfg["model"] != run["model"] or cfg.get("profile_kernels")
            or cfg["model_revision"] != run["revision"] or info["revision"] != run["revision"]):
        raise ValueError(f"unexpected server or profiling enabled: {server}")
    controls = {key: meta[key] for key in ("gpu", "torch", "cuda", "driver", "transformers")}
    controls.update({key: cfg[key] for key in RESOURCE_KEYS})
    return info["version"], controls


def trace_counts(server, clients):
    """Map client IDs to rounds within one server lifetime, including shared smoke servers."""
    trace = server / "trace"
    owners, counters, requests = {}, {}, {}
    for number, (rows, warmup) in clients.items():
        counters[number] = Counter()
        for row in warmup + rows:
            key = row["server_request_id"]
            if not key or key in owners:
                raise ValueError(f"missing or repeated request ID: {server}")
            owners[key] = None
        for row in rows:
            key = row["server_request_id"]
            owners[key] = number
            requests[key] = row
    for item in lines(trace / "requests.jsonl"):
        key = item["request_id"]
        if key not in owners:
            raise ValueError(f"unattributed request in {server}")
        if owners[key] is None:
            continue
        if key not in requests:
            raise ValueError(f"duplicate server request: {key}")
        row = requests.pop(key)
        if (item["error"] or item["finish_reason"] != row["finish_reason"]
                or item["prompt_tokens"] != row["input_tokens"] or item["output_tokens"] != row["output_tokens"]
                or item["itl_ms"] != row["token_itl_ms"] or len(item["itl_ms"]) != row["output_tokens"] - 1):
            raise ValueError(f"client/server mismatch: {key}")
        count = counters[owners[key]]
        count["hits"] += item["prefix_cache_hit"]
        for metric in ("effective_reused_tokens", "replayed_tokens", "preemptions"):
            count[metric] += item[metric]
    if requests:
        raise ValueError(f"incomplete request trace: {server}")

    seen = set()
    steps = packed = 0
    for steps, step in enumerate(lines(trace / "steps.jsonl"), start=1):
        ids = step["request_ids"]
        if (step["step"] != steps or not ids or len(set(ids)) != len(ids) or len(ids) != step["batch_size"]
                or any(i not in owners or owners[i] != owners[ids[0]] for i in ids)):
            raise ValueError(f"missing step or mixed round IDs: {server}")
        current = step.get("packed_prefill_steps", 0)
        delta = current - packed
        if delta not in (0, 1) or (delta and not step["prefill_tokens"]):
            raise ValueError(f"invalid packed step counter: {server}")
        packed = current
        number = owners[ids[0]]
        if number is None:
            continue
        seen.update(ids)
        p, d, elapsed = step["prefill_tokens"], step["decode_tokens"], step["gpu_ms"]
        if (type(p) is not int or type(d) is not int or p < 0 or d < 0
                or p + d != step["new_tokens"] or p + d < len(ids) or d > len(ids)
                or elapsed is None or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError(f"invalid step timing or token count: {server}")
        phase = "mixed" if p and d else "prefill" if p else "decode"
        count = counters[number]
        count[phase + "_steps"] += 1
        count["packed_" + phase + "_steps"] += delta
        count[phase + "_gpu_ms"] += elapsed
        count[phase + "_tokens"] += p + d
        if phase == "mixed":
            count["mixed_prefill_tokens"] += p
            count["mixed_decode_tokens"] += d
        count["graph_replays"] += (step.get("cuda_graph_delta") or {}).get("replays", 0)
    if steps != read(server / "health.json")["steps"] or seen != {k for k, v in owners.items() if v is not None}:
        raise ValueError(f"incomplete step trace: {server}")
    return counters


def metrics(record, count):
    result = {k: record[k] for k in METRICS}
    if count is None:
        return result
    result.update(prefix_cache_hit_rate=count["hits"] / record["requests"], gpu_ms=0)
    for key in ("graph_replays", "packed_prefill_steps", "packed_mixed_steps", "preemptions", "replayed_tokens", "effective_reused_tokens",
                "mixed_prefill_tokens", "mixed_decode_tokens"):
        result[key] = count[key]
    for phase in ("prefill", "mixed", "decode"):
        steps = count[phase + "_steps"]
        gpu = count[phase + "_gpu_ms"]
        result[phase + "_steps"] = steps
        result[phase + "_gpu_ms"] = gpu
        result[phase + "_ms_per_step"] = gpu / steps if steps else None
        result[phase + "_tokens_per_step"] = count[phase + "_tokens"] / steps if steps else None
        result["gpu_ms"] += gpu
    for part in ("mixed_prefill", "mixed_decode"):
        result[part + "_tokens_per_step"] = count[part + "_tokens"] / count["mixed_steps"] if count["mixed_steps"] else None
    result["gpu_ms_per_1k_output"] = 1000 * result["gpu_ms"] / record["output_tokens"]
    result["mixed_gpu_ms_per_1k_output"] = 1000 * result["mixed_gpu_ms"] / record["output_tokens"]
    return result


def load_run(folder, run):
    parents, trials, servers = {}, {}, set()
    for n in range(1, run["repeats"] + 1):
        r = folder / f"r{n}"
        summary = read(r / "summary.json")
        if any(run[key] != summary[key] for key in CONTROLS):
            raise ValueError(f"round controls differ from aggregate: {r}")
        rows, warmup = list(lines(r / "requests.jsonl")), list(lines(r / "warmup.jsonl"))
        if len(warmup) != run["warmup"] or any(not row["completed"] for row in warmup):
            raise ValueError(f"missing or failed warmup: {r}")
        summary.update(summarize(rows, summary["wall_s"], summary["arrival_window_s"]))
        summary["round_seed"] = rows[0]["seed"]
        trials[n] = summary
        server = folder.parent / f"server-{n}" if run["independent_servers"] else folder.parent
        parents.setdefault(server, {})[n] = (rows, warmup)
        version, resources = environment(server, run)
        servers.add((version, tuple(resources.items())))
    if len(servers) != 1:
        raise ValueError(f"server changed between trials: {folder}")
    counts = {}
    if not run["failures"] and run["output_tokens"]:
        pooled = Counter()
        for server, clients in parents.items():
            counts.update(trace_counts(server, clients))
        for count in counts.values():
            pooled.update(count)
        counts[0] = pooled
    trials[0] = run
    trials = {n: (t["workload_sha256"], t.get("round_seed"), metrics(t, counts.get(n))) for n, t in trials.items()}
    return version, resources, trials


def audit(root, models=None, engine=None):
    with tempfile.TemporaryDirectory() as tmp:
        analyze(root, tmp)
        records = read(Path(tmp) / "runs.json")
    selected = {}
    for run in records:
        if (models and run["model"] not in models) or (engine and run["engine"] != engine):
            continue
        if not run["engine"].startswith("flex"):
            continue
        key = tuple(run[k] for k in (*CONTROLS, "repeats"))
        if key in selected or not run["audited"] or run["profiling"]:
            raise ValueError(f"duplicate, unaudited or profiled run: {run['directory']}")
        selected[key] = run
    if not selected or (models and set(models) != {r["model"] for r in selected.values()}):
        raise ValueError(f"missing requested FlexEngine groups: {root}")
    return selected


def compare(baseline, candidate, output, *, models=None, engine=None):
    old, new = (audit(root, models, engine) for root in (baseline, candidate))
    if old.keys() != new.keys():
        raise ValueError("unpaired workloads or different controls")
    paired, rounds = [], []
    for key in sorted(old):
        lhs, rhs = old[key], new[key]
        va, a_cfg, a = load_run(baseline / lhs["directory"], lhs)
        vb, b_cfg, b = load_run(candidate / rhs["directory"], rhs)
        if a_cfg != b_cfg:
            raise ValueError(f"resource controls differ: {[k for k in a_cfg if a_cfg[k] != b_cfg[k]]}")
        eligible = all(not x["failures"] and x["output_tokens"] for x in (lhs, rhs))
        for n in range(lhs["repeats"] + 1):
            digest, seed, before = a[n]
            fingerprint, other_seed, after = b[n]
            if digest != fingerprint or seed != other_seed:
                raise ValueError(f"workload fingerprint mismatch: {lhs['id']}, round {n}")
            row = {k: lhs[k] for k in (*CONTROLS, "repeats")}
            row.update(baseline_version=va, candidate_version=vb, workload_sha256=digest, comparable=eligible)
            if n:
                row.update(repeat=n, round_seed=seed)
            for k in dict.fromkeys((*before, *after)):
                x, y = before.get(k), after.get(k)
                row["baseline_" + k], row["candidate_" + k] = x, y
                if k in ("output_tok_s", "goodput_rps", "ttft_p95_ms", "token_itl_p95_ms",
                         "mixed_ms_per_step", "mixed_gpu_ms", "gpu_ms_per_1k_output", "mixed_gpu_ms_per_1k_output"):
                    row[k + "_change_pct"] = 100 * (y / x - 1) if eligible and x and y is not None else None
            row["slo_change_pp"] = after["slo_pct"] - before["slo_pct"] if eligible else None
            (rounds if n else paired).append(row)
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in (("paired", paired), ("rounds", rounds)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (output / f"{name}.csv").open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return {"pairs": len(paired), "comparable": sum(r["comparable"] for r in paired), "rounds": len(rounds)}


def export_mixed(log, output):
    """Export isolated paired mixer timings separately from request-level latency."""
    records = {}
    for line in Path(log).read_text(encoding="utf8").splitlines():
        _, match, payload = line.partition("PACKED41 ")
        if not match:
            continue
        row = json.loads(payload)
        key = row["model"], row["decode"], row["prefill"]
        if (key in records or row["chunk"] != 64 or row["trials"] < 1 or row["warmup"] < 1
                or row["packed_steps"] != row["trials"] + row["warmup"]):
            raise ValueError("duplicate or incomplete mixed probe")
        for field in ("baseline_ms", "packed_ms"):
            if not math.isfinite(row[field]) or row[field] <= 0:
                raise ValueError(f"invalid {field}")
        for group, width in (("mixed", 16), ("prefill", row["prefill"]), ("graph", 15)):
            total, matched = row[group + "_rows"], row[group + "_top1"]
            if total != width * row["packed_steps"] or not 0 <= matched <= total:
                raise ValueError(f"invalid {group} sample count")
        row["speedup"] = row["baseline_ms"] / row["packed_ms"]
        records[key] = row
    expected = {(model, 16 - p, p) for p in (1, 2) for model in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")}
    if set(records) != expected:
        raise ValueError("expected both 15+1 and 14+2 trials on both models")
    with (Path(output) / "mixed.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records[key] for key in sorted(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", dest="models", nargs="+", help="Subset by model ID")
    parser.add_argument("--engine", help="Subset by suite label, e.g. flexengine")
    parser.add_argument("--mixed-log", type=Path, help="Optional output from tests/gpu/test_packed41.py")
    args = vars(parser.parse_args())
    log = args.pop("mixed_log")
    result = compare(**args)
    if log:
        export_mixed(log, args["output"])
    print(json.dumps(result))
