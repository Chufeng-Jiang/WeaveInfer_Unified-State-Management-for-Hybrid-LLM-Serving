"""Pair benchmark_capacity runs and optional benchmark_decode JSON for one model.

Use complete result directories for raw request and trace verification. A standalone
summary.json can also be compared but is explicitly marked audited=False. The
steady window counts generated tokens by request completion, not by GPU event.
Decode timings with different Top-1 decisions are retained without speedups.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from weaveinfer.benchmarks import benchmark_capacity as capacity
from weaveinfer.benchmarks import benchmark_decode as decode
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.production import verify_requests
from weaveinfer.research.benchmark.production_http import summarize
from weaveinfer.research.benchmark.production_workload import DIMENSIONS, Case

COMMON = ("model", "revision", "gpu", "torch", "cuda")
HTTP = (*COMMON, "driver", "transformers", "case", "rates", "seed", "warmup", "ttft_slo_ms", "itl_slo_ms")
ROUND = (*DIMENSIONS, "rate", "mode", "primary", "server_round", "seed", "workload_sha256",
         "timeout", "served_model", "requested_per_round", "formal", "smoke", "independent_servers")
METRICS = (
    "requests", "completed", "failures", "timeouts", "rejected", "output_tokens", "wall_s", "arrival_window_s",
    "drain_s", "output_tok_s", "steady_tokens", "steady_s", "steady_tok_s", "slo_pass", "slo_pct", "goodput_rps",
    *(f"{key}_p{q}_ms" for key in ("ttft", "token_itl", "sse_gap", "latency", "client_queue", "dispatch_ttft")
      for q in (50, 95, 99)),
)
DECODE = ("rows", "rounds", "seed", "prefix", "warmup", "steps", "dtype")
TIMINGS = tuple(f"{key}_{suffix}" for key in decode.TIMERS
                for suffix in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "tok_s"))


def match(left, right, fields):
    for key in fields:
        if left[key] != right[key]:
            raise ValueError(f"mismatched {key}: {left[key]!r} vs {right[key]!r}")


def read_lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def audit_round(root, report, trial, server_index):
    n = trial["server_round"]
    server = root / f"server-{n}"
    if n not in server_index:
        info = capacity.read(server / "server.json")
        match(info, report, ("version", "revision"))
        meta = capacity.read(server / "trace/run_metadata.json")
        match(meta, report, ("gpu", "torch", "cuda", "driver", "transformers"))
        if {k: v for k, v in meta["config"].items() if k != "trace_dir"} != report["config"]:
            raise ValueError(f"server config changed: {server}")
        trace = read_lines(server / "trace/requests.jsonl")
        server_index[n] = {r["request_id"]: r for r in trace}
        if len(server_index[n]) != len(trace):
            raise ValueError(f"duplicate request ID: {server}")

    # Derive paths from known rounds, never from an arbitrary string in JSON.
    i = report["rates"].index(trial["rate"])
    folder = server / f"probe-{i}/r1" if i else root / f"client/r{n}"
    workload = capacity.read(folder / "workload.json")
    if capacity.digest(workload) != trial["workload_sha256"] or len(workload["warmup"]) != report["warmup"]:
        raise ValueError(f"workload fingerprint mismatch: {folder}")
    original = capacity.read(folder / "summary.json")
    match(original, trial, original.keys())
    rows = read_lines(folder / "requests.jsonl")
    verify_requests(rows, workload, trial, folder)
    match(workload, trial, ("arrival_window_s",))
    measured = summarize(rows, trial["wall_s"], trial["arrival_window_s"])
    match(measured, trial, measured.keys())
    if capacity.completion_window(rows, trial["wall_s"], trial["concurrency"]) != trial["completion_window"]:
        raise ValueError(f"invalid completion window: {folder}")
    for row in rows:
        if not row["completed"]:
            continue
        source = server_index[n].pop(row["server_request_id"], None)
        if (not source or source["error"] or row["token_source"] != "engine"
                or source["finish_reason"] != row["finish_reason"] or source["output_tokens"] != row["output_tokens"]
                or source["prompt_tokens"] != row["input_tokens"] or source["itl_ms"] != row["token_itl_ms"]):
            raise ValueError(f"client/server mismatch: {folder}")
    return rows


def check_rates(row):
    if (not 0 < row["arrival_window_s"] <= row["wall_s"] or not math.isfinite(row["wall_s"])
            or row["requests"] <= 0 or row["requests"] != row["completed"] + row["failures"]
            or not 0 <= row["slo_pass"] <= row["completed"]
            or row["goodput_rps"] != row["slo_pass"] / row["wall_s"]
            or row["slo_pct"] != 100 * row["slo_pass"] / row["requests"]
            or row["output_tok_s"] != (row["output_tokens"] / row["wall_s"] if row["output_tokens"] is not None else None)):
        raise ValueError("invalid request counts or capacity metrics")


def load_http(root, version=None):
    report = capacity.read(root / "summary.json")
    cfg = report["config"]
    recorded = report.get("version")
    if not isinstance(recorded, str) or not recorded.strip() or (version is not None and recorded != version):
        raise ValueError(f"unexpected version at {root}: {recorded!r}")
    if (report["revision"] != MODEL_REVISIONS[report["model"]]
            or cfg["model"] != report["model"] or cfg["model_revision"] != report["revision"]
            or cfg["profile_kernels"] or not cfg["packed_prefill"] or cfg["dtype"] != "bfloat16"):
        raise ValueError(f"unexpected version, model revision or execution path: {root}")
    rates = report["rates"]
    if (not rates or len(set(rates)) != len(rates) or [s["rate"] for s in report["summary"]] != rates
            or {t["rate"] for t in report["trials"]} != set(rates)):
        raise ValueError("missing or duplicate rates")
    audited = (root / "client").exists() or any(root.glob("server-*"))
    server_index = {}
    for summary in report["summary"]:
        rate = summary["rate"]
        trials = [t for t in report["trials"] if t["rate"] == rate]
        if not trials or [t["server_round"] for t in trials] != list(range(1, summary["rounds"] + 1)):
            raise ValueError("missing or duplicate server rounds")
        pooled = []
        for trial in trials:
            match(trial, report, ("model", "revision", "warmup", "ttft_slo_ms", "itl_slo_ms"))
            case = Case(**{key: trial[key] for key in DIMENSIONS})
            if (trial["id"] != report["case"] or case.id != report["case"] or trial["mode"] != summary["mode"]
                    or trial["primary"] != (rate == rates[0]) or trial["requests"] != summary["requests_per_round"]
                    or trial["requested_per_round"] != trial["requests"] or case.concurrency != cfg["max_num_seqs"]):
                raise ValueError(f"unexpected workload controls: {root}")
            check_rates(trial)
            if audited:
                pooled.extend(audit_round(root, report, trial, server_index))
            window = trial["completion_window"]
            trial["steady_s"] = window["duration_s"] if window else None
            trial["steady_tokens"] = window["tokens"] if window else None
            trial["drain_s"] = trial["wall_s"] - trial["arrival_window_s"]
            if trial["steady_tok_s"] != (window["tokens"] / window["duration_s"] if window else None):
                raise ValueError("invalid steady throughput")
        check_rates(summary)
        if audited:
            target = rate if summary["mode"] == "saturation_target" else None
            if capacity.summarize_rate(trials, pooled, rate, target) != summary:
                raise ValueError("aggregate metrics differ from raw trials")
        for key in ("requests", "completed", "failures", "wall_s", "arrival_window_s", "output_tokens",
                    "slo_pass", "steady_tokens", "steady_s"):
            values = [t[key] for t in trials]
            total = sum(values) if None not in values else None
            if key == "output_tokens" and summary["completed"]:
                total = sum(v for v in values if v is not None)
            if summary[key] != total:
                raise ValueError(f"aggregate {key} does not match rounds")
        if (summary["workload_sha256"] != capacity.digest([t["workload_sha256"] for t in trials])
                or summary["steady_tok_s"] != (summary["steady_tokens"] / summary["steady_s"]
                                              if summary["steady_s"] else None)):
            raise ValueError("invalid aggregate workload or steady throughput")
    report["audited"] = audited
    return report


def deltas(before, after, metrics, comparable):
    result = {"comparable": comparable}
    for name in metrics:
        a, b = before[name], after[name]
        result["baseline_" + name], result["candidate_" + name] = a, b
        if name.endswith(("_ms", "_tok_s", "_rps")):
            result[name + "_change_pct"] = 100 * (b / a - 1) if comparable and a and b is not None else None
    return result


def http_pairs(a, b, identity, kind):
    match(a, b, HTTP)
    left, right = a["config"].copy(), b["config"].copy()
    arithmetic = (left.pop("packed_numerics", "fast"), right.pop("packed_numerics", "fast"))
    if left != right:
        raise ValueError("different server configuration")
    rows = []
    fields = ROUND if kind == "trials" else ("rate", "mode", "rounds", "requests_per_round",
                                             "workload_sha256", "independent_primary")
    for x, y in zip(a[kind], b[kind], strict=True):
        match(x, y, fields)
        valid = all(not t["failures"] and t["output_tokens"] for t in (x, y))
        rows.append({**identity, "audited": a["audited"] and b["audited"],
                     "baseline_packed_numerics": arithmetic[0], "candidate_packed_numerics": arithmetic[1],
                     **{key: x[key] for key in fields}, **deltas(x, y, METRICS, valid),
                     "slo_change_pp": y["slo_pct"] - x["slo_pct"] if valid else None})
    return rows


def load_decode(path, http):
    report = capacity.read(path)
    match(report, http, (*COMMON, "version"))
    if (report["dtype"] != http["config"]["dtype"] or len(set(report["rows"])) != len(report["rows"])
            or [s["rows"] for s in report["summary"]] != report["rows"] or not report["rows"]
            or min(report["steps"], report["rounds"], report["warmup"]) < 1):
        raise ValueError("invalid decode controls")
    if {t["rows"] for t in report["trials"]} != set(report["rows"]):
        raise ValueError("unexpected decode row counts")
    for summary in report["summary"]:
        rows = summary["rows"]
        trials = [t for t in report["trials"] if t["rows"] == rows]
        if [t["round"] for t in trials] != list(range(1, report["rounds"] + 1)):
            raise ValueError("missing or duplicate decode rounds")
        for t in trials:
            top = t["top1"]
            if (not 0 < rows <= t["bucket"] <= 16 or len(t["samples"]) != report["steps"] or len(top) != report["steps"] or t["bucket"] != summary["bucket"]
                    or any(len(step) != rows or any(type(i) is not int or i < 0 for i in step) for step in top)
                    or decode.digest(top) != t["top1_sha256"]):
                raise ValueError("invalid decode samples, bucket or Top-1 values")
            measured = decode.summarize(rows, t["samples"])
            match(t, measured, measured.keys())
        combined = decode.summarize(rows, [s for t in trials for s in t["samples"]])
        for key in ("input_sha256", "top1_sha256"):
            combined[key] = decode.digest([t[key] for t in trials])
        match(summary, combined, combined.keys())
        summary["top1"] = [step for t in trials for step in t["top1"]]
    return report


def decode_pairs(a, b, identity, kind):
    match(a, b, DECODE)
    fields = ("rows", "bucket", "input_sha256", "measured_steps", "tokens")
    if kind == "trials":
        fields += ("round",)
    matches = []
    for x, y in zip(a[kind], b[kind], strict=True):
        match(x, y, fields)
        same = sum(i == j for tx, ty in zip(x["top1"], y["top1"], strict=True)
                   for i, j in zip(tx, ty, strict=True))
        matches.append({**identity, **{k: a[k] for k in DECODE}, **{k: x[k] for k in fields},
                        "top1_equal": same, "positions": x["tokens"], "top1_pct": 100 * same / x["tokens"],
                        "baseline_top1_sha256": x["top1_sha256"], "candidate_top1_sha256": y["top1_sha256"],
                        **deltas(x, y, TIMINGS, same == x["tokens"])})
    return matches


def compare(baseline, candidate, output, decode_baseline=None, decode_candidate=None, *,
            baseline_version=None, candidate_version=None):
    if bool(decode_baseline) != bool(decode_candidate):
        raise ValueError("supply both decode files or neither")
    before, after = load_http(baseline, baseline_version), load_http(candidate, candidate_version)
    identity = {k: before[k] for k in COMMON}
    identity.update(baseline_version=before["version"], candidate_version=after["version"])
    config = {**identity, **{k: before[k] for k in HTTP if k != "rates"}}
    reports = {"paired": http_pairs(before, after, config, "summary"),
               "rounds": http_pairs(before, after, config, "trials")}
    if decode_baseline:
        a, b = load_decode(decode_baseline, before), load_decode(decode_candidate, after)
        reports.update(decode=decode_pairs(a, b, identity, "summary"),
                       decode_rounds=decode_pairs(a, b, identity, "trials"))
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f"{name}.csv").exists() for name in reports):
        raise FileExistsError(f"choose an unused output directory: {output}")
    for name, rows in reports.items():
        with (output / f"{name}.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return {name: len(rows) for name, rows in reports.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output", "decode-baseline", "decode-candidate"):
        parser.add_argument("--" + name, required=not name.startswith("decode"), type=Path)
    parser.add_argument("--baseline-version", help="Require an exact baseline version")
    parser.add_argument("--candidate-version", help="Require an exact candidate version")
    print(json.dumps(compare(**vars(parser.parse_args(argv)))))
