"""Reproducible, single-server HTTP runs and matched multi-engine comparisons.

Use plan, run and analyze in that order. The orchestrator owns server configuration,
including the case's pressure-dependent KV cap. A warm service is shared by the
rounds in one run. Restart it between calls when cold processes are required.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
from pathlib import Path

from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.production_http import join_tokens, replay, summarize
from weaveinfer.research.benchmark.production_workload import DIMENSIONS, Case, arrivals, make_tokenizer, prompts


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _record(path, obj):
    with path.open("x", encoding="utf8") as stream:
        stream.write(canonical_json(obj) + "\n")


def _rows(path, items):
    with path.open("x", encoding="utf8") as stream:
        for item in items:
            stream.write(canonical_json(item) + "\n")


def _sizes(requests, repeats, warmup, smoke):
    if requests < 1 or repeats < 1 or warmup < 0:
        raise ValueError("invalid request, repeat or warmup count")
    if not smoke and (requests < 1000 or repeats < 3):
        raise ValueError("formal runs require 1000 requests and 3 repeats, or explicitly use --smoke")


def _items(case, tokenizer, seed, offsets):
    texts = prompts(case, tokenizer, len(offsets), seed) if offsets else []
    return [{"serial": i, "arrival_offset_ns": offset, "seed": seed + i, "prompt": text}
            for i, (offset, text) in enumerate(zip(offsets, texts, strict=True))]


def run_case(case: Case, *, output, url=None, requests=1000, repeats=3, warmup=2, smoke=False,
             rate=4.0, seed=42, trace=None, served_model=None, ttft_slo_ms=2000, itl_slo_ms=200,
             tokenizer=None, tokenizer_path=None, engine_trace=None, timeout=600.0, round_context=None):
    """Run one configuration. A server factory enables independent restarts.

    round_context(1-based index, client round directory) must return a
    context manager yielding (completions URL, optional engine trace path).
    Setup, shutdown, trace matching and tokenization are outside the timer.
    """
    if round_context is None and not url:
        raise ValueError("provide a completions URL or round_context")
    _sizes(requests, repeats, warmup, smoke)
    if seed < 0 or not all(math.isfinite(x) and x > 0 for x in (ttft_slo_ms, itl_slo_ms, rate, timeout)):
        raise ValueError("invalid seed, rate or deadline")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "aggregate.json").exists() or any(root.glob("r[0-9]*")):
        raise FileExistsError(f"choose an unused output directory: {root}")
    if tokenizer is None:
        tokenizer = make_tokenizer(case.model, tokenizer_path)
    metadata = {
        **asdict(case), "id": case.id, "revision": MODEL_REVISIONS[case.model],
        "prefix_tokens": case.prefix_tokens, "requested_per_round": requests,
        "independent_servers": round_context is not None, "formal": not smoke and round_context is not None,
        "warmup": warmup, "smoke": smoke, "rate": rate, "seed": seed, "ttft_slo_ms": ttft_slo_ms,
        "itl_slo_ms": itl_slo_ms, "timeout": timeout, "served_model": served_model or case.model,
    }
    pooled, digests = [], []
    total_wall = total_window = 0.0
    for i in range(repeats):
        folder = root / f"r{i + 1}"
        folder.mkdir()
        round_seed = seed + 2 * i * max(requests, warmup)
        offsets, window = arrivals(case, requests, rate, round_seed, trace)
        workload = _items(case, tokenizer, round_seed, offsets)
        warm = _items(case, tokenizer, round_seed + requests, [0] * warmup)
        trace_data = {"arrival_window_s": window, "requests": workload, "warmup": warm}
        digests.append(hashlib.sha256(canonical_json(trace_data).encode()).hexdigest())
        _record(folder / "workload.json", trace_data)
        context = round_context(i + 1, folder) if round_context is not None else nullcontext((url, engine_trace))
        with context as (endpoint, trace_dir):
            rows, elapsed, warmed = asyncio.run(replay(case, workload, endpoint, served_model or case.model,
                                                      timeout, ttft_slo_ms, itl_slo_ms, warm))
            _rows(folder / "warmup.jsonl", warmed)
            try:
                join_tokens(rows, tokenizer, case, trace_dir)
            finally:
                _rows(folder / "requests.jsonl", rows)
        wall = max(window, elapsed)
        summary = {**metadata, "repeat": i + 1, "workload_sha256": digests[-1], **summarize(rows, wall, window)}
        _record(folder / "summary.json", summary)
        total_wall += wall
        total_window += window
        pooled.extend(rows)
    report = {**metadata, "repeats": repeats, "workload_sha256": hashlib.sha256(canonical_json(digests).encode()).hexdigest(),
              **summarize(pooled, total_wall, total_window)}
    _record(root / "aggregate.json", report)
    return report


def plan(output, *, gpu_mib=32607, reserve_mib=3072, checkpoint_slots=4, only_feasible=False,
         requests=1000, repeats=3, smoke=False, **filters):
    _sizes(requests, repeats, 0, smoke)
    if filters.keys() - DIMENSIONS.keys():
        raise ValueError("unknown matrix filter")
    axes = [filters.get(key) or values for key, values in DIMENSIONS.items()]
    if any(len(set(values)) != len(values) for values in axes):
        raise ValueError("duplicate matrix entries")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"total": 0, "feasible": 0, "written": 0}
    with output.open("x", encoding="utf8") as stream:
        for args in product(*axes):
            entry = Case(*args).plan(gpu_mib=gpu_mib, reserve_mib=reserve_mib, checkpoint_slots=checkpoint_slots)
            counts["total"] += 1
            counts["feasible"] += int(entry["feasible"])
            if entry["feasible"] or not only_feasible:
                entry.update(requests=requests, repeats=repeats, smoke=smoke)
                stream.write(canonical_json(entry) + "\n")
                counts["written"] += 1
    return counts


def verify_requests(measured, data, record, folder):
    for row, item in zip(measured, data["requests"], strict=True):
        if any(row[key] != item[key] for key in ("serial", "seed", "arrival_offset_ns")):
            raise ValueError(f"arrival mismatch: {folder}")
        gaps = row["sse_gaps_ms"]
        if len(gaps) != max(0, row["sse_events"] - 1) or any(not math.isfinite(g) or g < 0 for g in gaps):
            raise ValueError(f"invalid SSE intervals: {folder}")
        completed = (row["status"] == 200 and row["finish_reason"] in ("stop", "length")
                     and row["error"] is None and not row["timed_out"])
        passed = (completed and row["ttft_ms"] is not None and row["ttft_ms"] <= record["ttft_slo_ms"]
                  and max(gaps, default=0) <= record["itl_slo_ms"])
        if row["completed"] != completed or row["slo_pass"] != passed:
            raise ValueError(f"request status mismatch: {folder}")
        if completed and row["output_tokens"] is not None and (
                row["input_tokens"] != record["input_length"] or not 0 <= row["output_tokens"] <= record["output_length"]):
            raise ValueError(f"client token count mismatch: {folder}")


def _verify_rounds(folder, record, rounds):
    """When raw rounds are retained, verify counts, trace identity and pooled rates."""
    digests, rates = [], []
    rows = []
    wall = window = 0.0
    folders = [folder / f"r{i + 1}" for i in range(record["repeats"])]
    if not any(f.exists() for f in folders):
        return {"audited": False}
    if set(folders) != set(folder.glob("r[0-9]*")):
        raise ValueError(f"unexpected or missing rounds: {folder}")
    for number, f in enumerate(folders, 1):
        data = json.loads((f / "workload.json").read_text(encoding="utf8"))
        summary = json.loads((f / "summary.json").read_text(encoding="utf8"))
        measured = [json.loads(line) for line in (f / "requests.jsonl").read_text(encoding="utf8").splitlines()]
        digest = hashlib.sha256(canonical_json(data).encode()).hexdigest()
        if (digest != summary["workload_sha256"] or summary["id"] != record["id"]
                or summary["repeat"] != number or summary["engine"] != record["engine"]
                or any(summary.get(k, False) != record[k] for k in ("formal", "independent_servers"))
                or len(measured) != record["requested_per_round"] or len(data["warmup"]) != record["warmup"]
                or summary["wall_s"] < data["arrival_window_s"]):
            raise ValueError(f"inconsistent workload or request count: {f}")
        verify_requests(measured, data, record, f)
        metrics = summarize(measured, summary["wall_s"], data["arrival_window_s"])
        rounds.append({**summary, **metrics, "round_seed": data["requests"][0]["seed"],
                       **{k: record[k] for k in ("independent_servers", "formal", "directory", "profiling")}})
        for key, value in metrics.items():
            if key in summary and value != summary[key]:
                raise ValueError(f"round summary mismatch for {key}: {f}")
        window += data["arrival_window_s"]
        wall += summary["wall_s"]
        digests.append(digest)
        rows.extend(measured)
        rates.append(summary.get("output_tok_s"))
    if record["workload_sha256"] != hashlib.sha256(canonical_json(digests).encode()).hexdigest():
        raise ValueError(f"workload fingerprint mismatch: {folder}")
    metrics = summarize(rows, wall, window)
    for key, value in metrics.items():
        if key in record and value != record[key]:
            raise ValueError(f"aggregate mismatch for {key}: {folder}")
    result = {"audited": True, **metrics}
    if all(rate is not None for rate in rates):
        result.update(min_output_tok_s=min(rates), max_output_tok_s=max(rates))
        mean = statistics.mean(rates)
        if len(rates) > 1 and mean:
            result["output_tok_s_cv_pct"] = 100 * statistics.stdev(rates) / mean
    return result


def _comparisons(records):
    """Only pair cases with identical offered work. Keep ambiguous runs separate."""
    groups = defaultdict(list)
    controls = [k for k in DIMENSIONS if k != "engine"]
    controls += ["workload_sha256", "revision", "smoke", "ttft_slo_ms", "itl_slo_ms",
                 "requests", "repeats", "warmup", "timeout", "independent_servers"]
    for record in records:
        if record.get("audited") and not record["failures"] and not record.get("profiling"):
            groups[tuple(record[k] for k in controls)].append(record)
    for group in groups.values():
        for target in group:
            if target["engine"] != "weaveinfer":
                continue
            for ref in group:
                if ref["engine"] == "weaveinfer":
                    continue
                pair = {key: target[key] for key in controls}
                pair.update(baseline=ref["engine"], weaveinfer_dir=target["directory"], baseline_dir=ref["directory"])
                for metric in ("output_tok_s", "goodput_rps", "ttft_p95_ms", "sse_gap_p95_ms", "token_itl_p95_ms"):
                    a, b = target.get(metric), ref.get(metric)
                    pair[metric + "_change_pct"] = 100 * (a / b - 1) if a is not None and b else None
                yield pair


def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _selected(path):
    # Managed runs can have several attempts if an engine crashed during
    # teardown. Only the recorded, successfully drained attempt is eligible.
    attempt = path.parent.parent
    if path.parent.name != "client":
        return True
    if (attempt / "error.json").exists():
        return False
    if not attempt.name.startswith("attempt-") or not (attempt / "plan.json").is_file():
        return True
    marker = attempt.parent / "complete.json"
    if not marker.is_file():
        return False
    done = json.loads(marker.read_text(encoding="utf8"))
    if done["attempt"] != attempt.name:
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() != done["sha256"]:
        raise ValueError(f"modified managed result: {path}")
    return True


def _diagnostics(folder, item):
    """Write a separate row for every server lifetime, including restarts."""
    if folder.name != "client" or item["engine"] != "weaveinfer":
        return
    from weaveinfer.research.analysis.production_engine import collect

    independent = item["independent_servers"]
    for index in range(1, 1 + (item["repeats"] if independent else 1)):
        root = folder.parent / f"server-{index}" if independent else folder.parent
        if not (root / "trace" / "requests.jsonl").exists():
            if independent and not item["failures"]:
                raise ValueError(f"missing independent request trace in {root}")
            continue
        client = folder / f"r{index}" if independent else None
        stats = collect(root, client_round=client)
        if item["engine"] == "weaveinfer" and not item["failures"]:
            expected = item["requested_per_round"] if independent else item["requests"]
            if stats["matched_requests"] != expected:
                raise ValueError(f"request records missing from {root}")
        cold = stats.pop("cold") or {}
        measured = stats.pop("cold_measured") or {}
        yield {"id": item["id"], "directory": item["directory"],
               "server": index, "independent_servers": independent, **stats,
               **{"cold_" + k: v for k, v in measured.items()},
               **{"cold_" + k: cold.get(k) for k in ("dtype", "capacity", "bytes_per_slot", "staging_bytes")}}


def analyze(root, output):
    records = []
    diagnostics, rounds = [], []
    for path in sorted(Path(root).rglob("aggregate.json")):
        if not _selected(path):
            continue
        item = json.loads(path.read_text(encoding="utf8"))
        if isinstance(item, dict) and all(k in item for k in DIMENSIONS) and "workload_sha256" in item:
            # Early smoke files were collected against a single warm process.
            item.setdefault("independent_servers", False)
            item.setdefault("formal", False)
            if item["formal"] and (item["smoke"] or not item["independent_servers"]
                                   or item["requested_per_round"] < 1000 or item["repeats"] < 3):
                raise ValueError(f"invalid formal workload in {path}")
            base = path.parent.parent
            roots = ([base / f"server-{i + 1}" for i in range(item["repeats"])]
                     if item["independent_servers"] else [base])
            configs = [root / "server.json" for root in roots]
            if item["formal"] and path.parent.name == "client" and not all(p.is_file() for p in configs):
                raise ValueError(f"missing formal server configuration in {base}")
            item["profiling"] = any("--profile-kernels" in json.loads(p.read_text()).get("command", [])
                                    for p in configs if p.is_file())
            item["directory"] = str(path.parent.relative_to(root))
            item.update(_verify_rounds(path.parent, item, rounds))
            records.append(item)
            if item["audited"]:
                diagnostics.extend(_diagnostics(path.parent, item))
    if not records:
        raise ValueError("no complete cross-engine runs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pairs = list(_comparisons(records))
    _csv(output / "runs.csv", records)
    _record(output / "runs.json", records)
    if diagnostics:
        _csv(output / "engine.csv", diagnostics)
    if rounds:
        _csv(output / "rounds.csv", rounds)
    if pairs:
        _csv(output / "comparisons.csv", pairs)
    return {"runs": len(records), "matched_pairs": len(pairs), "requests": sum(r["requests"] for r in records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    matrix = sub.add_parser("plan")
    run = sub.add_parser("run")
    report = sub.add_parser("analyze")
    for command in (matrix, run, report):
        command.add_argument("--output", type=Path, required=True)
    for command in (matrix, run):
        for name, values in DIMENSIONS.items():
            command.add_argument("--" + name.replace("_", "-"), required=command is run,
                                 type=type(values[0]), choices=values if isinstance(values[0], str) else None,
                                 nargs="+" if command is matrix else None)
        command.add_argument("--requests", type=int, default=1000)
        command.add_argument("--repeats", type=int, default=3)
        command.add_argument("--smoke", action="store_true")
    matrix.add_argument("--gpu-mib", type=int, default=32607)
    matrix.add_argument("--reserve-mib", type=int, default=3072)
    matrix.add_argument("--checkpoint-slots", type=int, default=4)
    matrix.add_argument("--only-feasible", action="store_true")
    run.add_argument("--url", default="http://127.0.0.1:8080/v1/completions")
    run.add_argument("--served-model")
    run.add_argument("--tokenizer-path", type=Path)
    run.add_argument("--engine-trace", type=Path)
    run.add_argument("--trace", type=Path)
    run.add_argument("--rate", type=float, default=4.0)
    run.add_argument("--timeout", type=float, default=600.0)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--warmup", type=int, default=2)
    run.add_argument("--ttft-slo-ms", type=float, default=2000)
    run.add_argument("--itl-slo-ms", type=float, default=200)
    report.add_argument("root", type=Path)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    if action == "run":
        case = Case(**{k: args.pop(k) for k in DIMENSIONS})
        result = run_case(case, **args)
    elif action == "plan":
        result = plan(**args)
    else:
        result = analyze(**args)
    print(canonical_json(result), flush=True)


if __name__ == "__main__":
    main()
