"""Independent validation of server arguments, raw SSE exchanges, aggregate metrics and trace IDs."""

import hashlib
import math
import re
from dataclasses import asdict
from pathlib import Path

from weaveinfer.benchmarks.config import NEMOTRON
from weaveinfer.benchmarks.state import check, obj, records
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.production import canonical_json, verify_requests
from weaveinfer.research.benchmark.production_http import summarize
from weaveinfer.research.benchmark.production_workload import arrivals

SERVER_MODULES = {
    "weaveinfer": "weaveinfer.serving.cli.server",
    "vllm": "vllm.entrypoints.openai.api_server",
    "sglang": "sglang.launch_server",
}


def compare(data, target):
    for k, val in target.items():
        check(k in data and data[k] == val, f"field mismatch: {k}")


def flag(cmd, name):
    check(cmd.count(name) <= 1, f"duplicate server argument {name}")
    return cmd[cmd.index(name) + 1] if name in cmd else None


def verify_server(directory, case, plan):
    cap_case = plan.capacity(next(tag for tag, model in plan.models.items() if model == case.model), case.engine)
    context = cap_case.input_length + cap_case.output_length
    info = obj(directory / "server.json")
    engine, model = case.engine, case.model
    rev = MODEL_REVISIONS[model]
    compare(info, {"engine": engine, "version": plan.engines[engine], "revision": rev})
    cmd = info["command"]
    check(cmd[1:3] == ["-m", SERVER_MODULES[engine]], "unexpected server module")
    cap = flag(cmd, "--max-running-requests" if engine == "sglang" else "--max-num-seqs")
    length = flag(cmd, "--context-length" if engine == "sglang" else "--max-model-len")
    check((cap, length) == (str(cap_case.concurrency), str(context)), "server concurrency or context limit")
    check("--profile-kernels" not in cmd and "--quantization" not in cmd, "non-baseline execution")
    if engine == "weaveinfer":
        check(flag(cmd, "--model") == model and flag(cmd, "--model-revision") == rev, "wrong model")
        cfg = obj(directory / "trace/run_metadata.json")["config"]
        compare(
            cfg,
            {
                "model": model,
                "model_revision": rev,
                "dtype": "bfloat16",
                "max_num_seqs": cap_case.concurrency,
                "max_model_len": context,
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
    if engine == "sglang" and model == NEMOTRON:
        check(override, "missing tokenizer correction")
    if override:
        check(engine == "sglang" and model == NEMOTRON, "unexpected tokenizer override")
        check(Path(override).name == "nano-no-auto-bos", "wrong tokenizer override")
        manifest = obj(directory.parents[4] / "nano_tokenizer_check.json")
        compare(manifest, {"revision": rev, "aligned_single": [{"Sequence": {"id": "A", "type_id": 0}}]})
        checks = manifest["checks"]
        check(
            len(checks) == len(plan.shapes) * len(plan.concurrency)
            and all(r["prompts"] == plan.requests + plan.warmup for r in checks),
            "prompt coverage",
        )
        check(
            {(r["input_length"], r["output_length"], r["concurrency"]) for r in checks}
            == {(i, o, c) for i, o in plan.shapes for c in plan.concurrency},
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
        "command_sha256": hashlib.sha256(canonical_json(cmd).encode()).hexdigest(),
        "settings": selected,
        "flags": sorted(switches.intersection(cmd)),
        "startup_seconds": info["startup_seconds"],
    }


def verify_case(f, case, seed, trace_ids, plan):
    s, data = obj(f / "summary.json"), obj(f / "workload.json")
    measured, warm = list(records(f / "requests.jsonl")), list(records(f / "warmup.jsonl"))
    revision = MODEL_REVISIONS[case.model]
    digest = hashlib.sha256(canonical_json(data).encode()).hexdigest()
    compare(
        s,
        {
            **asdict(case),
            "served_model": case.model,
            "id": case.id,
            "revision": revision,
            "seed": seed,
            "repeat": 1,
            "rate": plan.rate,
            "requested_per_round": plan.requests,
            "timeout": plan.timeout,
            "requests": plan.requests,
            "independent_servers": False,
            "smoke": True,
            "formal": False,
            "warmup": plan.warmup,
            "prefix_tokens": case.prefix_tokens,
            "ttft_slo_ms": plan.ttft_slo_ms,
            "itl_slo_ms": plan.itl_slo_ms,
            "workload_sha256": digest,
        },
    )
    offsets, window = arrivals(case, plan.requests, plan.rate, seed)
    check(data["arrival_window_s"] == window and window <= s["wall_s"] < math.inf, "wall time")
    for name, rows, start, schedule in (
        ("warmup", warm, seed + plan.requests, [0] * plan.warmup),
        ("requests", measured, seed, offsets),
    ):
        check(len(rows) == len(data[name]) == len(schedule), f"{name} cardinality")
        for i, (item, offset) in enumerate(zip(data[name], schedule, strict=True)):
            compare(item, {"serial": i, "seed": start + i, "arrival_offset_ns": offset})
            check(isinstance(item["prompt"], str) and item["prompt"], "empty prompt")
        verify_requests(rows, {"requests": data[name]}, s, f)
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
        check(row["token_source"] == ("engine" if case.engine == "weaveinfer" else "usage"), "token provenance")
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
    aggregate = obj(f.parent / "aggregate.json")
    compare(
        aggregate,
        {
            **metrics,
            "id": case.id,
            "repeats": 1,
            "workload_sha256": hashlib.sha256(canonical_json([digest]).encode()).hexdigest(),
        },
    )
    check(s["completed"] + s["failures"] == plan.requests, "completion count")
    return {
        **metrics,
        "workload_sha256": digest,
        "mean_output_tokens": s["output_tokens"] / s["completed"]
        if s["completed"] and s["output_tokens"] is not None
        else None,
        "drain_s": s["wall_s"] - window,
    }


def verify_trace(path, ids):
    seen = set()
    for row in records(path):
        rid = row["request_id"]
        if rid not in ids:
            continue
        check(rid not in seen and not row["error"] and row["state"] == "finished", "invalid WeaveInfer trace")
        seen.add(rid)
        check(
            ids[rid] == (row["prompt_tokens"], row["output_tokens"], row["finish_reason"], row["itl_ms"]),
            "client and WeaveInfer trace mismatch",
        )
        check(
            len(row["itl_ms"]) == row["output_tokens"] - 1 and all(0 <= ms < math.inf for ms in row["itl_ms"]),
            "missing or invalid token intervals",
        )
    check(seen == ids.keys(), "missing WeaveInfer request trace")
