"""Offline single-round audit of a 7 x 3 x 3 x 4 serving experiment.

Invoke from the checkout with:
  python docs/RTX5090_phase1/audit.py results/phase1 docs/RTX5090_phase1
No model imports, tokenization, network access or server processes required.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from flexengine.inference.models.revisions import MODEL_REVISIONS
from flexengine.research.benchmark.production import _dump, _verify_requests
from flexengine.research.benchmark.production_http import summarize
from flexengine.research.benchmark.production_workload import Case, arrivals

MODELS = {
    "q35s": "Qwen/Qwen3.5-0.8B",
    "q35m": "Qwen/Qwen3.5-4B",
    "q35l": "Qwen/Qwen3.5-9B",
    "q3m": "Qwen/Qwen3-4B",
    "q3l": "Qwen/Qwen3-8B",
    "olmo": "allenai/Olmo-Hybrid-7B",
    "nano": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
}
VERSIONS = {"flex4": "4.2.0", "vllm": "0.36.0", "sglang": "1.0.1"}
SHAPES = ((128, 32), (512, 128), (2048, 128))
CONCURRENCY = (1, 4, 8, 16)
NUM, RATE, WARM = 64, 128, 2
SERVER_MODULES = {
    "flex4": "flexengine.serving.cli.server",
    "vllm": "vllm.entrypoints.openai.api_server",
    "sglang": "sglang.launch_server",
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


def compare(data, target):
    for k, val in target.items():
        check(k in data and data[k] == val, f"field mismatch: {k}")


def flag(cmd, name):
    check(cmd.count(name) <= 1, f"duplicate server argument {name}")
    return cmd[cmd.index(name) + 1] if name in cmd else None


def server(directory, case):
    info = obj(directory / "server.json")
    engine, model = case.engine, case.model
    rev = MODEL_REVISIONS[model]
    compare(info, {"engine": engine, "version": VERSIONS[engine], "revision": rev})
    cmd = info["command"]
    check(cmd[1:3] == ["-m", SERVER_MODULES[engine]], "unexpected server module")
    cap = flag(cmd, "--max-running-requests" if engine == "sglang" else "--max-num-seqs")
    length = flag(cmd, "--context-length" if engine == "sglang" else "--max-model-len")
    check((cap, length) == ("16", "2176"), "server concurrency or context limit")
    check("--profile-kernels" not in cmd and "--quantization" not in cmd, "non-baseline execution")
    if engine == "flex4":
        check(flag(cmd, "--model") == model and flag(cmd, "--model-revision") == rev, "wrong model")
        cfg = obj(directory / "trace/run_metadata.json")["config"]
        compare(
            cfg,
            {
                "model": model,
                "model_revision": rev,
                "dtype": "bfloat16",
                "max_num_seqs": 16,
                "max_model_len": 2176,
            },
        )
    else:
        check(flag(cmd, "--dtype") in ("bf16", "bfloat16"), "unexpected dtype")
        check(flag(cmd, "--served-model-name") == model, "served model")
        location = flag(cmd, "--model-path" if engine == "sglang" else "--model")
        valid = (
            location == model
            and flag(cmd, "--revision") == rev
            or location
            and Path(location).parts[-3:] == ("models--" + model.replace("/", "--"), "snapshots", rev)
        )
        check(valid, "unpinned model location")
    # Keep command provenance with no absolute paths, server addresses,
    # authentication tokens or arbitrary command values in the exported file.
    params = {
        "--dtype",
        "--policy",
        "--attention",
        "--attention-backend",
        "--max-running-requests",
        "--max-num-seqs",
        "--max-model-len",
        "--context-length",
        "--max-num-batched-tokens",
        "--hybrid-state-slots",
        "--num-blocks",
        "--block-size",
        "--checkpoint-policy",
        "--checkpoint-interval",
        "--checkpoint-slots",
        "--cold-slots",
        "--cold-dtype",
        "--chunked-prefill-size",
        "--token-budget",
        "--prefill-chunk-size",
        "--packed-numerics",
        "--mamba-ssm-dtype",
        "--mamba-ssm-cache-dtype",
        "--gpu-memory-utilization",
        "--mem-fraction-static",
        "--max-cudagraph-capture-size",
        "--cuda-graph-max-bs-decode",
    }
    switches = {
        "--prefix-cache",
        "--enable-prefix-caching",
        "--cuda-graph",
        "--no-cuda-graph",
        "--cost-microbench",
        "--selective-lm-head",
        "--packed-prefill",
        "--hybrid-kernels",
        "--language-only",
        "--language-model-only",
        "--disable-prefill-cuda-graph",
        "--disable-cuda-graph",
        "--enforce-eager",
        "--disable-radix-cache",
        "--disable-prefix-caching",
    }
    override = flag(cmd, "--tokenizer-path") if "--tokenizer-path" in cmd else None
    if override:
        check(engine == "sglang" and model == MODELS["nano"], "unexpected tokenizer override")
        check(Path(override).name == "nano-no-auto-bos", "wrong tokenizer override")
        manifest = obj(directory.parents[4] / "nano_tokenizer_check.json")
        compare(manifest, {"revision": rev, "aligned_single": [{"Sequence": {"id": "A", "type_id": 0}}]})
        checks = manifest["checks"]
        check(len(checks) == 12 and all(r["prompts"] == NUM + WARM for r in checks), "prompt coverage")
        check(
            {(r["input_length"], r["concurrency"]) for r in checks}
            == {(i, c) for i, _ in SHAPES for c in CONCURRENCY},
            "tokenizer case coverage",
        )
    selected = {k: flag(cmd, k) for k in sorted(params) if k in cmd}
    check(all(re.fullmatch(r"[\w.+-]{1,48}", val) for val in selected.values()), "unexpected option value")
    return {
        "engine": engine,
        "version": info["version"],
        "model": model,
        "revision": rev,
        "module": cmd[2],
        "tokenizer": Path(override).name if override else "model",
        "command_sha256": hashlib.sha256(_dump(cmd).encode()).hexdigest(),
        "settings": selected,
        "flags": sorted(switches.intersection(cmd)),
        "startup_seconds": info["startup_seconds"],
    }


def validate(f, case, seed, trace_ids):
    s, data = obj(f / "summary.json"), obj(f / "workload.json")
    measured, warm = list(records(f / "requests.jsonl")), list(records(f / "warmup.jsonl"))
    revision = MODEL_REVISIONS[case.model]
    digest = hashlib.sha256(_dump(data).encode()).hexdigest()
    compare(
        s,
        {
            **asdict(case),
            "served_model": case.model,
            "id": case.id,
            "revision": revision,
            "seed": seed,
            "repeat": 1,
            "rate": RATE,
            "requested_per_round": NUM,
            "timeout": 600,
            "requests": NUM,
            "independent_servers": False,
            "smoke": True,
            "formal": False,
            "warmup": WARM,
            "prefix_tokens": case.prefix_tokens,
            "ttft_slo_ms": 2000,
            "itl_slo_ms": 200,
            "workload_sha256": digest,
        },
    )
    offsets, window = arrivals(case, NUM, RATE, seed)
    check(data["arrival_window_s"] == window and window <= s["wall_s"] < math.inf, "wall time")
    for name, rows, start, schedule in (
        ("warmup", warm, seed + NUM, [0] * WARM),
        ("requests", measured, seed, offsets),
    ):
        check(len(rows) == len(data[name]) == len(schedule), f"{name} cardinality")
        for i, (item, offset) in enumerate(zip(data[name], schedule, strict=True)):
            compare(item, {"serial": i, "seed": start + i, "arrival_offset_ns": offset})
            check(isinstance(item["prompt"], str) and item["prompt"], "empty prompt")
        _verify_requests(rows, {"requests": data[name]}, s, f)
    check(all(r["completed"] for r in warm), "warmup failure")
    for i, row in enumerate(measured):
        end = row["latency_ms"]
        check(0 <= end < math.inf and offsets[i] * 1e-6 + end <= s["wall_s"] * 1e3 + 1e-4, "completion timeline")
        if not row["completed"]:
            continue
        ttft = row["ttft_ms"]
        check((row["sse_events"] > 0) == (ttft is not None), "missing SSE time")
        if ttft is not None:
            check(
                0 <= row["client_queue_ms"] <= ttft and ttft + sum(row["sse_gaps_ms"]) <= end + 1e-4,
                "SSE timing mismatch",
            )
        check(
            row["input_tokens"] == case.input_length
            and type(row["output_tokens"]) is int
            and 0 <= row["output_tokens"] <= case.output_length,
            "token counts",
        )
        check(row["token_source"] == ("engine" if case.engine == "flex4" else "usage"), "token provenance")
        rid = row["server_request_id"]
        check(rid and rid not in trace_ids, "missing or reused completion id")
        trace_ids[rid] = (
            row["input_tokens"],
            row["output_tokens"],
            row["finish_reason"],
            row["token_itl_ms"],
        )
    metrics = summarize(measured, s["wall_s"], window)
    compare(s, metrics)
    aggregate_file = f.parent / "aggregate.json"
    if aggregate_file.exists():
        aggregate = obj(aggregate_file)
        compare(
            aggregate,
            {
                **metrics,
                "id": case.id,
                "repeats": 1,
                "workload_sha256": hashlib.sha256(_dump([digest]).encode()).hexdigest(),
            },
        )
    check(s["completed"] + s["failures"] == NUM, "completion count")
    return {
        **metrics,
        "workload_sha256": digest,
        "mean_output_tokens": s["output_tokens"] / s["completed"] if s["completed"] else None,
        "drain_s": s["wall_s"] - window,
    }


def verify_trace(path, ids):
    seen = set()
    for row in records(path):
        rid = row["request_id"]
        if rid not in ids:
            continue
        check(rid not in seen and not row["error"] and row["state"] == "finished", "invalid Flex trace")
        seen.add(rid)
        check(
            ids[rid] == (row["prompt_tokens"], row["output_tokens"], row["finish_reason"], row["itl_ms"]),
            "client and Flex trace mismatch",
        )
        check(
            len(row["itl_ms"]) == row["output_tokens"] - 1 and all(0 <= ms < math.inf for ms in row["itl_ms"]),
            "missing or invalid token intervals",
        )
    check(seen == ids.keys(), "missing Flex request trace")


def startup_error(trial):
    """Publish only recognized configuration failures, never arbitrary log content."""
    path = trial / "server/server.log"
    if not (trial / "error.txt").is_file() or not path.is_file():
        return ""
    signature = (
        "OlmoHybridForCausalLM has no SGlang implementation and the "
        "Transformers implementation is not compatible with SGLang."
    )
    if signature in path.read_text(encoding="utf8", errors="replace"):
        return signature
    return ""


def collect(root):
    results, launches, issues = [], [], []
    by_shape = defaultdict(dict)
    for tag, model in MODELS.items():
        for engine, version in VERSIONS.items():
            trials = root / "runs" / engine / tag
            attempts = sorted(
                (p for p in trials.glob("try*") if re.fullmatch("try[0-9]+", p.name)),
                key=lambda p: int(p.name[3:]),
            )
            unsupported = {trial: startup_error(trial) for trial in attempts}
            groups = defaultdict(dict)
            for i, (length, output) in enumerate(SHAPES):
                for j, c in enumerate(CONCURRENCY):
                    case = Case(model, engine, c, length, output, 50, "burst", "low")
                    row = {
                        **asdict(case),
                        "tag": tag,
                        "version": version,
                        "id": case.id,
                        "dtype": "bfloat16",
                        "revision": MODEL_REVISIONS[model],
                        "seed": 42 + 1000 * (i * 4 + j),
                        "warmup": WARM,
                        "rate": RATE,
                        "expected_requests": NUM,
                        "ttft_slo_ms": 2000,
                        "itl_slo_ms": 200,
                        "attempt": "",
                        "status": "missing",
                        "audited": False,
                        "workload_sha256": "",
                    }
                    successes = []
                    for trial in attempts:
                        run = trial / "cases" / case.id
                        if (run / "r1/summary.json").is_file():
                            successes.append(trial)
                        elif (run / "error.txt").exists():
                            row.update(status="failed", attempt=trial.name)
                        elif run.exists():
                            row.update(status="incomplete", attempt=trial.name)
                        elif (trial / "error.txt").exists() and not row["attempt"]:
                            row.update(
                                status="unsupported" if unsupported[trial] else "not_run_after_error",
                                attempt=trial.name,
                            )
                    check(len(successes) <= 1, f"duplicate completed case {case.id}")
                    if successes:
                        trial = successes[0]
                        row["attempt"] = trial.name
                        groups[trial][case] = row
                    results.append(row)
                    by_shape[model, length, output, c][engine] = row
            for trial, group in groups.items():
                ids = {}
                try:
                    metadata = server(trial / "server", next(iter(group)))
                    launches.append({"tag": tag, "attempt": trial.name, **metadata})
                    for case, row in group.items():
                        item = trial / "cases" / case.id / "r1"
                        values = validate(item, case, row["seed"], ids)
                        row.update(
                            values, status="completed" if values["failures"] == 0 else "partial", audited=True
                        )
                    if engine == "flex4":
                        verify_trace(trial / "server/trace/requests.jsonl", ids)
                except Exception as exc:
                    raise ValueError(f"invalid {engine}/{tag}/{trial.name}: {exc}") from exc
            for trial in attempts:
                server_info = trial / "server/server.json"
                issues.append(
                    {
                        "engine": engine,
                        "tag": tag,
                        "attempt": trial.name,
                        "completed_files": len(groups[trial]),
                        "run_error": (trial / "error.txt").exists(),
                        "unsupported_reason": unsupported[trial],
                        "invalid_prompt_length": any(
                            "expected 128 prompt tokens, server used 129" in file.read_text(encoding="utf8")
                            for file in trial.glob("cases/*/error.txt")
                        ),
                        "case_errors": len(list(trial.glob("cases/*/error.txt"))),
                        "server_ready": server_info.is_file() and "startup_seconds" in obj(server_info),
                        "done": (trial / "done.json").exists(),
                    }
                )
    return results, pairs(by_shape), launches, issues


def pairs(by_shape):
    table = []
    for (model, length, output, c), engines in by_shape.items():
        hashes = {r["workload_sha256"] for r in engines.values() if r["audited"]}
        check(len(hashes) < 2, f"workload mismatch across engines: {model} {length}/{output} C{c}")
        for a, b in combinations(VERSIONS, 2):
            lhs, rhs = engines[a], engines[b]
            matched = lhs["audited"] and rhs["audited"]
            valid = (
                matched
                and lhs["status"] == rhs["status"] == "completed"
                and min(lhs["output_tokens"], rhs["output_tokens"]) > 0
            )
            item = {
                "model": model,
                "input_length": length,
                "output_length": output,
                "concurrency": c,
                "engine_a": a,
                "engine_b": b,
                "status_a": lhs["status"],
                "status_b": rhs["status"],
                "matched": matched,
                "comparable": valid,
                "both_at_output_limit": valid and lhs["output_tokens"] == rhs["output_tokens"] == NUM * output,
                "output_volume_gap_pct": (
                    100
                    * abs(lhs["output_tokens"] - rhs["output_tokens"])
                    / max(lhs["output_tokens"], rhs["output_tokens"])
                    if valid
                    else None
                ),
                "workload_sha256": lhs["workload_sha256"] if matched else "",
            }
            for k in (
                "completed",
                "failures",
                "output_tokens",
                "mean_output_tokens",
                "output_tok_s",
                "goodput_rps",
                "slo_pct",
                "ttft_p95_ms",
                "dispatch_ttft_p95_ms",
                "sse_gap_p95_ms",
                "latency_p95_ms",
            ):
                x, y = lhs.get(k), rhs.get(k)
                item["a_" + k], item["b_" + k] = x, y
                if k not in ("completed", "failures", "slo_pct"):
                    item["a_vs_b_" + k + "_pct"] = 100 * (x / y - 1) if valid and x is not None and y else None
            item["slo_a_minus_b_pp"] = lhs["slo_pct"] - rhs["slo_pct"] if valid else None
            table.append(item)
    return table


def save(file, rows, keys=()):
    fields = dict.fromkeys([*keys, *(k for row in rows for k in row)])
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    runs, paired, launches, attempts = collect(args.root)
    summary = {
        "expected": len(runs),
        "status": dict(Counter(r["status"] for r in runs)),
        "requests": sum(r.get("requests", 0) for r in runs),
        "completed_requests": sum(r.get("completed", 0) for r in runs),
        "comparable_pairs": sum(r["comparable"] for r in paired),
        "pairs_at_output_limit": sum(r["both_at_output_limit"] for r in paired),
    }
    if not args.check_only:
        dest = args.destination
        dest.mkdir(parents=True, exist_ok=True)
        save(
            dest / "runs.csv",
            runs,
            [
                "tag",
                "model",
                "engine",
                "version",
                "input_length",
                "output_length",
                "concurrency",
                "status",
                "requests",
                "completed",
                "failures",
                "wall_s",
                "output_tokens",
                "output_tok_s",
                "slo_pct",
                "goodput_rps",
                "ttft_p95_ms",
                "dispatch_ttft_p95_ms",
                "sse_gap_p95_ms",
            ],
        )
        save(dest / "comparisons.csv", paired)
        save(dest / "attempts.csv", attempts, ["engine", "tag", "attempt"])
        (dest / "servers.json").write_text(json.dumps(launches, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (dest / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
