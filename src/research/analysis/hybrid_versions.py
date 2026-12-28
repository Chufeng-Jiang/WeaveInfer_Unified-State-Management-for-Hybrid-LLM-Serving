"""Audit 3.3.1, 3.3.2 and both 3.4 paths; pool individual requests and steps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from weaveinfer.research.analysis.compare_versions import _check, _number, _read, _rows, _write, compare
from weaveinfer.research.benchmark.statistics import percentile

LABELS = {"v331_auto": "3.3.1", "v332_auto": "3.3.2", "v34_auto": "3.4 eager", "v34g_auto": "3.4 graph"}


def _details(root, model, variant, repeats):
    decode, itl, copies, gemms = [], [], [], []
    projected = skipped = graphs = padded = direct = fallback = preemptions = peak = 0
    for repeat in repeats:
        path = root / model / variant / repeat
        engine = path / "engine-trace"
        warm = _read(path / "warmup.json")
        health = _read(path / "health.json")
        _check(not any(health["hybrid_state"][k] for k in ("aborts", "duplicate_releases")), "state lifecycle error")
        all_steps = _rows(engine / "steps.jsonl")
        boundary = warm["measured_from_step"]
        start = all_steps[boundary - 1]
        steps = all_steps[boundary:]
        requests = _rows(engine / "requests.jsonl")[len(warm["server_request_ids"]):]
        _check(all(len(r["itl_ms"]) == r["output_tokens"] - 1 for r in requests), "incomplete ITL samples")
        rows = sum(s["batch_size"] for s in steps)
        sampled = sum(r["output_tokens"] for r in requests)
        run_graphs = sum((s["cuda_graph_delta"] or {}).get("replays", 0) for s in steps)
        graphs += run_graphs
        padded += sum((s["cuda_graph_delta"] or {}).get("padded_slots", 0) for s in steps)
        fallback += sum(s["cost_model"]["fallback"] for s in steps)
        preemptions += sum(r["preemptions"] for r in requests)
        peak = max(peak, max(s["cuda_max_allocated_bytes"] for s in steps))
        decode.extend(s["gpu_ms"] for s in steps if not s["prefill_tokens"])
        itl.extend(t for req in requests for t in req["itl_ms"])
        if variant != "v331_auto":
            bench = health["cost_model"]["microbench"]
            copies.append(bench["bytes_per_ms"] / 1e9)
            gemms.append(bench["flops_per_ms"] / 1e9)
        if variant.startswith("v34"):
            n = health["projected_rows"] - start["projected_rows"]
            dropped = health["skipped_rows"] - start["skipped_rows"]
            _check(n == sampled and n + dropped == rows, f"LM head accounting error at {path}")
            used = health["hybrid_kernel_steps"] - start["hybrid_kernel_steps"]
            _check(used >= run_graphs and used > 0, f"missing slot kernel steps at {path}")
            _check((variant == "v34g_auto") == bool(run_graphs), f"graph path mismatch at {path}")
            projected += n
            skipped += dropped
            direct += used
        else:
            projected += rows

    def rounded(x):
        return None if x is None else round(x, 4)

    return {
        "token_itl_n": len(itl),
        **{f"token_itl_p{p}_ms": rounded(percentile(itl, p)) for p in (50, 95, 99)},
        "pure_decode_steps": len(decode), "pure_decode_p50_ms": rounded(percentile(decode, 50)),
        "direct_slot_steps": direct, "graph_replays": graphs, "padded_rows": padded,
        "projected_rows": projected, "skipped_rows": skipped,
        "cost_fallback_steps": fallback, "preemptions": preemptions,
        "max_allocated_mib": round(peak / 2**20, 2),
        "copy_tb_s": rounded(median(copies)) if copies else None,
        "gemm_tflops": rounded(median(gemms)) if gemms else None,
    }


def export_decode(log: Path, output: Path):
    """Extract the held-out CUDA measurements from one pytest -s log."""
    records = []
    for line in log.read_text(encoding="utf8").splitlines():
        if "DECODE34 " not in line:
            continue
        record = json.loads(line.partition("DECODE34 ")[2])
        batch = record["batch"]
        _check(type(batch) is int and record["rows"] == batch * 18 and record["timed_steps"] == 15,
               "unexpected decode sample count")
        for key in ("native_ms", "slot_ms", "graph_ms"):
            _check(_number(record[key], key) > 0, "nonpositive time")
        for path in ("slot", "graph"):
            top = record[path + "_top1"]
            _check(type(top) is int and 0 <= top <= record["rows"], "invalid top-1 count")
            mean = _number(record[path + "_js_mean"], "mean JS")
            peak = _number(record[path + "_js_max"], "max JS")
            cosine = _number(record[path + "_cos_mean"], "mean cosine")
            _check(mean <= peak and mean < 0.02 and 0.99 < cosine <= 1.00001, "decode distribution mismatch")
        records.append(record)
    expected = [(m, n) for m in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B") for n in (1, 2, 4, 8, 16)]
    records.sort(key=lambda r: (r["model"], r["batch"]))
    _check([(r["model"], r["batch"]) for r in records] == expected, "incomplete or duplicate decode buckets")
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "RTX5090_3_4_decode.csv", records)
    return records


def summarize(root: Path, output: Path):
    totals, rounds = [], []
    for case, slots, cap in (("pressure", 4, 12), ("load", 8, 48)):
        directory = root / ("v34-" + case)
        per_run, pooled = compare(directory)
        _check({r["model"] for r in pooled} == {"Qwen3.5-4B", "Qwen3.5-9B"}, "unexpected models")
        for m in ("Qwen3.5-4B", "Qwen3.5-9B"):
            group = {r["variant"]: r for r in pooled if r["model"] == m}
            _check(set(group) == set(LABELS), "incomplete matrix")
            for v, version in LABELS.items():
                series = [r for r in per_run if r["model"] == m and r["variant"] == v]
                repeats = [r["repeat"] for r in series]
                _check(repeats == ["r1", "r2", "r3"], "expected three independent trials")
                shared = {"workload": case, "version": version, "slots": slots, "output_cap": cap}
                for row in series:
                    d = directory / m / v / row["repeat"]
                    cfg = _read(d / "engine-trace/run_metadata.json")["config"]
                    _check(cfg["max_num_seqs"] == cfg["hybrid_state_slots"] == slots, "slot count mismatch")
                    _check(cfg["batched_decode"] and not cfg.get("cost_profile"), "unexpected decode or cost profile")
                    _check(row["requests"] == 24 and row["wall_s"] >= 6, "wrong workload")
                    _check(row["output_tokens"] <= 24 * cap, "generation exceeded cap")
                    rounds.append({**shared, **row, **_details(directory, m, v, [row["repeat"]])})
                totals.append({**shared, **group[v], **_details(directory, m, v, repeats)})
        trace = _read(directory / "workload.json")
        _check(trace["arrival_window_s"] == 6 and all(x["max_output_tokens"] == cap for x in trace["requests"]),
               "wrong arrival window or output cap")
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "RTX5090_3_4.csv", totals)
    _write(output / "RTX5090_3_4_runs.csv", rounds)
    print(f"Validated {len(rounds)} runs, {sum(r['requests'] for r in totals)} measured requests")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode-log", type=Path, help="pytest -s output with all ten DECODE34 records")
    args = parser.parse_args()
    summarize(args.root, args.output)
    if args.decode_log:
        export_decode(args.decode_log, args.output)
