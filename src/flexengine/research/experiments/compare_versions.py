"""Matched HTTP replay for separate FlexEngine source trees on one GPU."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import httpx

from flexengine import __version__
from flexengine.inference.models.revisions import MODEL_REVISIONS
from flexengine.research.analysis.compare_versions import VARIANTS as SUPPORTED
from flexengine.research.analysis.compare_versions import VERSIONS
from flexengine.research.benchmark.runner import save_workload_trace
from flexengine.research.experiments.artifacts import ROOT, running_server
from flexengine.research.experiments.cross_arch import workload

MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
IDENTITY = "hybrid-scheduler-v33-mixed-24"
PERIOD_MS = 2400
WINDOW = 4 * PERIOD_MS / 1000
OUTPUT = 12
MAX_NUM_SEQS = 4


def mixed_workload(period_ms=PERIOD_MS, bursts=4, max_output_tokens=OUTPUT):
    """Each burst contains shared and independent, short and long contexts."""
    if type(bursts) is not int or bursts <= 0:
        raise ValueError("bursts must be a positive integer")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 512:
        raise ValueError("max-output-tokens must be between 1 and 512")
    if type(period_ms) is not int or period_ms <= 900:
        raise ValueError("burst period must exceed the last within-burst offset (900 ms)")
    requests = []
    for burst in range(bursts):
        for j, original in enumerate(workload()):
            i = len(requests)
            row = original.copy()
            prompt = row["prompt"]
            if row["slo_class"] == "long":
                passage, question = prompt.split("Question: ")
                prompt = passage + "For reference, the notice is repeated below.\n" + passage + "Question: " + question
            if (j + burst) % 3 == 0:
                prompt = f"Independent route record {i}. " + prompt
            offset_ms = burst * period_ms + (0, 10, 30, 600, 640, 900)[j]
            row.update(prompt=prompt, seed=42 + i, request_id=f"route-{i}", serial=i,
                       max_output_tokens=max_output_tokens, arrival_offset_ns=offset_ms * 1_000_000)
            requests.append(row)
    return requests


def _server_env(source, identity):
    # Isolate editable installs and any ambient server flags.
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLEX_")}
    return {**env, "PYTHONPATH": str(source / "src"), "FLEX_TRACE_IDENTITY": identity,
            "FLEX_TTFT_SLO_MS": "2000", "FLEX_ITL_SLO_MS": "200", "FLEX_DTYPE": "bfloat16"}


def _warmup(client, folder, model):
    ids = []
    for repeat in (30, 6):
        response = client.post("/v1/completions", json={
            "model": model, "prompt": "Discuss efficiency and memory use in a text inference system. " * repeat,
            "max_tokens": OUTPUT, "temperature": 0, "seed": 21 + repeat,
        })
        response.raise_for_status()
        ids.append(response.json()["id"])
    health = client.get("/healthz").raise_for_status().json()
    if health["requests_completed"] != 2 or health["fault"] or health["running"] or health["waiting"]:
        raise RuntimeError("warmup did not drain")
    info = {"server_request_ids": ids, "measured_from_step": health["steps"]}
    (folder / "warmup.json").write_text(json.dumps(info, indent=2), encoding="utf8")


def run_one(root, source, model, variant, repetition, port, max_num_seqs=MAX_NUM_SEQS):
    version, policy = variant.split("_", 1)
    trace = json.loads((root / "workload.json").read_text())
    identity = trace["trace_identity"]
    count = len(trace["requests"])
    max_output_tokens = trace["requests"][0]["max_output_tokens"]
    folder = root / model.split("/")[-1] / variant / f"r{repetition}"
    folder.mkdir(parents=True, exist_ok=False)
    trace_dir = folder / "engine-trace"
    base = f"http://127.0.0.1:{port}"
    server = [
        sys.executable, "-m", "flexengine.serving.cli.server", "--host", "127.0.0.1", "--port", str(port),
        "--model", model, "--model-revision", MODEL_REVISIONS[model], "--policy", policy,
        "--trace-dir", str(trace_dir), "--prefix-cache", "--checkpoint-policy", "adaptive",
        "--checkpoint-interval", "64", "--checkpoint-slots", "4", "--prefill-chunk-size", "256",
        "--attention", "triton", "--no-cuda-graph", "--max-num-seqs", str(max_num_seqs), "--token-budget", "512",
        "--block-size", "16", "--num-blocks", "256", "--hybrid-state-backend", "pool",
        "--hybrid-state-slots", str(max_num_seqs),
    ]
    if version in ("v332", "v34", "v34g", "v40", "v40g", "v41", "v41g", "v42", "v42g"):
        server.append("--cost-microbench")
    if version in ("v34", "v34g", "v40", "v40g", "v41", "v41g", "v42", "v42g"):
        server.extend(("--hybrid-kernels", "--selective-lm-head"))
    if version in ("v41", "v41g", "v42", "v42g"):
        server.append("--packed-prefill")
    if version in ("v34g", "v40g", "v41g", "v42g"):
        server[server.index("--no-cuda-graph")] = "--cuda-graph"
    client_cmd = [
        sys.executable, "-m", "flexengine.research.benchmark.runner", "--url", base + "/v1/completions",
        "--model", model, "--mode", "trace", "--workload-trace", str(root / "workload.json"),
        "--trace-identity", identity, "--requests", str(count), "--concurrency", str(count),
        "--max-output-tokens", str(max_output_tokens), "--warmup-requests", "0", "--ttft-slo-ms", "2000",
        "--itl-slo-ms", "200", "--output", str(folder),
    ]
    expected = VERSIONS[version]
    print(f"Starting {model} {variant} r{repetition}", flush=True)
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} is already in use")
    with running_server(server, log_path=folder / "server.log", cwd=source, timeout=400,
                        health_url=base + "/healthz", env=_server_env(source, identity)), httpx.Client(
                            base_url=base, timeout=180, trust_env=False) as client:
        actual = client.get("/openapi.json").raise_for_status().json()["info"]["version"]
        ready = client.get("/readyz").raise_for_status().json()
        if actual != expected or ready["model"] != model or not ready["ready"]:
            raise RuntimeError(f"Unexpected model or version {ready}, {actual}")
        (folder / "server.json").write_text(json.dumps({"version": actual, "source": str(source),
                                                        "command": server}, indent=2), encoding="utf8")
        _warmup(client, folder, model)
        with (folder / "client.log").open("w", encoding="utf8") as log:
            subprocess.run(client_cmd, cwd=ROOT, env=_server_env(ROOT, identity), check=True, timeout=660,
                           stdout=log, stderr=subprocess.STDOUT)
        health = client.get("/healthz").raise_for_status().json()
        (folder / "health.json").write_text(json.dumps(health, indent=2), encoding="utf8")
        (folder / "metrics.prom").write_bytes(client.get("/metrics").raise_for_status().content)
        summary = json.loads((folder / "summary.json").read_text())
        state = health["hybrid_state"]
        if (summary["failures"] or health["fault"] or health["waiting"] or health["running"]
                or health["requests_completed"] != count + 2 or state["active"]
                or state["leases"] or state["pending"]):
            raise RuntimeError(f"replay failed or leaked state: {folder}")
        print(f"OK {model} {variant} r{repetition} SLO {summary['e2e_slo_pass_count']}/{summary['offered_requests']}"
              f" TTFT p95 {summary['e2e_ttft_p95_ms']:.1f} ms, steps {health['steps']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="3.2.0 source tree (legacy runs)")
    parser.add_argument("--baseline-331", type=Path, help="Frozen 3.3.1 source for hybrid kernel comparisons")
    parser.add_argument("--baseline-332", type=Path, help="Optional 3.3.2 scheduler-only release")
    parser.add_argument("--baseline-41", type=Path, help="Frozen 4.1.0 tree for decode comparisons")
    parser.add_argument("--baseline-40", type=Path, help="Frozen 4.0.0 tree for packed prefill comparisons")
    parser.add_argument("--baseline-34", type=Path, help="Frozen 3.4.0 tree for legacy replay")
    parser.add_argument("--baseline-33", type=Path, help="3.3.0 source tree for three-way comparisons")
    parser.add_argument("--bursts", type=int, default=4)
    parser.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS,
                        help="Server active request limit and number of hybrid state slots (default 4)")
    parser.add_argument("--max-output-tokens", type=int, default=OUTPUT, help="Generation cap, honoring EOS")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--burst-period-ms", type=int, default=PERIOD_MS)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--variants", nargs="+", choices=tuple(SUPPORTED))
    parser.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3])
    opts = parser.parse_args(argv)
    root = opts.output.resolve()
    if not any((opts.baseline, opts.baseline_331, opts.baseline_34, opts.baseline_40, opts.baseline_41)):
        parser.error("provide --baseline-41, --baseline-40, --baseline-34, --baseline-331 or --baseline")
    sources = {}
    defaults = []
    if opts.baseline is not None:
        sources["v32"] = opts.baseline.resolve()
        defaults.append("v32_state_aware")
    if opts.baseline_33 is not None:
        sources["v33"] = opts.baseline_33.resolve()
        defaults.append("v33_auto")
    if opts.baseline_331 is not None:
        sources["v331"] = opts.baseline_331.resolve()
        defaults.append("v331_auto")
    if opts.baseline_332 is not None:
        sources["v332"] = opts.baseline_332.resolve()
        defaults.append("v332_auto")
    if opts.baseline_34 is not None:
        sources.update(v34=opts.baseline_34.resolve(), v34g=opts.baseline_34.resolve())
        defaults.extend(("v34_auto", "v34g_auto"))
    if opts.baseline_40 is not None:
        sources.update(v40=opts.baseline_40.resolve(), v40g=opts.baseline_40.resolve())
        defaults.extend(("v40_auto", "v40g_auto"))
    if opts.baseline_41 is not None:
        sources.update(v41=opts.baseline_41.resolve(), v41g=opts.baseline_41.resolve())
        defaults.extend(("v41_auto", "v41g_auto"))
    if __version__ == VERSIONS["v42"]:
        sources.update(v42=ROOT, v42g=ROOT)
        defaults.extend(("v42_auto", "v42g_auto"))
    elif __version__ == VERSIONS["v41"] and "v41" not in sources:
        sources.update(v41=ROOT, v41g=ROOT)
        defaults.extend(("v41_auto", "v41g_auto"))
    elif __version__ == VERSIONS["v40"] and "v40" not in sources:
        sources.update(v40=ROOT, v40g=ROOT)
        defaults.extend(("v40_auto", "v40g_auto"))
    elif __version__ == VERSIONS["v34"] and "v34" not in sources:
        sources.update(v34=ROOT, v34g=ROOT)
        defaults.extend(("v34_auto", "v34g_auto"))
    elif __version__ == VERSIONS["v331"] and "v331" not in sources:
        sources["v331"] = ROOT
        if "v33" not in sources:
            defaults.append("v331_state_aware")
        defaults.append("v331_auto")
    elif __version__ == VERSIONS["v33"] and "v33" not in sources:
        sources["v33"] = ROOT
        defaults.extend(("v33_state_aware", "v33_auto"))
    variants = opts.variants or defaults
    if any(v.split("_", 1)[0] not in sources for v in variants):
        parser.error("requested version is missing its baseline path")
    for version, path in sources.items():
        if not (path / "src/flexengine/__init__.py").is_file():
            parser.error(f"{VERSIONS[version]} source tree not found: {path}")
    if opts.max_num_seqs < 1:
        parser.error("max-num-seqs must be positive")
    if not 1 <= opts.port <= 65535 or min(opts.rounds) < 1:
        parser.error("port must be 1..65535 and round numbers must be positive")
    if any(len(values) != len(set(values)) for values in (opts.rounds, opts.models, variants)):
        parser.error("duplicate rounds, models or variants")
    try:
        requests = mixed_workload(opts.burst_period_ms, opts.bursts, opts.max_output_tokens)
    except ValueError as exc:
        parser.error(str(exc))
    window = opts.bursts * opts.burst_period_ms / 1000
    if opts.bursts == 4 and opts.max_output_tokens == OUTPUT:
        # Preserve the original identity for existing 3.3 results at every period.
        identity = IDENTITY if opts.burst_period_ms == PERIOD_MS else f"{IDENTITY}-{opts.burst_period_ms}ms"
    else:
        identity = (f"hybrid-scheduler-v331-mixed-{len(requests)}-"
                    f"{opts.burst_period_ms}ms-{opts.max_output_tokens}tokens")
    if opts.max_num_seqs != MAX_NUM_SEQS:
        identity += f"-seqs{opts.max_num_seqs}"
    root.mkdir(parents=True, exist_ok=True)
    trace = root / "workload.json"
    if not trace.exists():
        save_workload_trace(trace, identity, requests, arrival_window_s=window)
    if json.loads(trace.read_text()) != {"trace_identity": identity, "requests": requests,
                                         "arrival_window_s": window}:
        parser.error("existing workload does not match the requested replay")
    for rep in opts.rounds:
        offset = (rep - 1) % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            source = sources[variant.split("_", 1)[0]]
            for model in opts.models[::1 if rep % 2 else -1]:
                run_one(root, source, model, variant, rep, opts.port, max_num_seqs=opts.max_num_seqs)


if __name__ == "__main__":
    main()
