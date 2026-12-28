"""Resumable E1-E6 HTTP benchmark runner with repeated, trace-locked trials."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

from weaveinfer.core.config import EngineConfig, matched_kv_blocks
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.runner import build_or_load_workload
from weaveinfer.research.experiments.artifacts import ROOT, running_server
from weaveinfer.research.experiments.matrix import (
    RunSpec,
    is_complete,
    load_matrix,
    mark_complete,
    name_value,
    spec_dict,
)


def server_command(spec: RunSpec, trace_dir: Path, *, port: int = 8000) -> list[str]:
    blocks = matched_kv_blocks(1024, 16, spec.block_size)
    command = [
        sys.executable, "-m", "weaveinfer.serving.cli.server", "--model", spec.model,
        "--port", str(port), "--policy", spec.policy, "--attention", spec.attention,
        "--trace-dir", str(trace_dir), "--token-budget", str(spec.token_budget),
        # E3 varies the budget without a separate per-request chunk ceiling.
        "--prefill-chunk-size", str(spec.prefill_chunk_size or spec.token_budget),
        "--block-size", str(spec.block_size), "--num-blocks", str(blocks),
        "--max-num-seqs", str(max(8, spec.concurrency)),
    ]
    if revision := MODEL_REVISIONS.get(spec.model):
        command += ["--model-revision", revision]
    command.append("--prefix-cache" if spec.prefix_cache else "--no-prefix-cache")
    command.append("--cuda-graph" if spec.cuda_graph else "--no-cuda-graph")
    return command


def _finished(directory: Path, identity: str, requests: int) -> bool:
    if not is_complete(directory, identity):
        return False
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(summary, dict)
        and summary.get("offered_requests") == requests
        and (directory / "client_metadata.json").is_file()
        and (directory / "client_requests.jsonl").is_file()
    )


def run_spec(
    spec: RunSpec, output_root: Path, repetitions: int, requests: int, max_output_tokens: int,
    *, warm: dict | None = None,
) -> None:
    if min(repetitions, requests, max_output_tokens) < 1:
        raise ValueError("repetitions, requests and max_output_tokens must be positive")
    port = int(os.getenv("WEAVEINFER_BENCH_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("WEAVEINFER_BENCH_PORT must be in [1, 65535]")
    base_url = f"http://127.0.0.1:{port}"
    output_root = output_root.resolve()
    identity = f"{spec.workload}-prefix{spec.prefix_ratio}-n{requests}"
    identity = f"warm-{identity}" if warm else f"{identity}-out{max_output_tokens}"
    trace = output_root / "workloads" / f"{identity}.json"
    build_or_load_workload(
        spec.workload, requests, max_output_tokens, seed=42,
        input_path=trace if trace.exists() else None, output_path=trace,
        trace_identity=identity, prefix_ratio=spec.prefix_ratio,
    )
    environment = os.environ.copy()
    if spec.model.startswith("Qwen/Qwen2.5"):
        environment.setdefault("WEAVEINFER_DTYPE", "float16")
    environment["WEAVEINFER_MAX_OUTPUT_TOKENS"] = str(max_output_tokens)
    environment["WEAVEINFER_TRACE_IDENTITY"] = identity
    if not warm:
        environment["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    # Clients share an immutable input trace, never a result directory. The
    # repetition count is deliberately excluded so a study can be extended.
    settings = warm or spec_dict(spec)
    manifest = {
        "spec": {k: v for k, v in settings.items() if k != "repetitions"},
        "model_revision": MODEL_REVISIONS.get(spec.model, environment.get("WEAVEINFER_MODEL_REVISION")),
        "requests": requests, "max_output_tokens": max_output_tokens, "seed": 42,
        "trace_identity": identity, "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "engine_env": {k: environment[k] for name in EngineConfig.__dataclass_fields__
                       if (k := f"WEAVEINFER_{name.upper()}") in environment},
    }
    encoded = json.dumps(manifest, sort_keys=True, indent=2)
    fingerprint = hashlib.sha256(encoded.encode()).hexdigest()
    folder = f"{spec.name}-{fingerprint[:12]}"
    destination = (output_root if warm else output_root / spec.experiment) / folder
    pending = []
    for repetition in range(1, repetitions + 1):
        run_dir = destination / f"run-{repetition}"
        key = f"{fingerprint}-r{repetition}"
        if not _finished(run_dir, key, requests):
            pending.append((run_dir, key))
    if not pending:
        print(f"SKIP {folder}", flush=True)
        return

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(encoded, encoding="utf8")
    (destination / "spec.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    log_path = ROOT / "logs" / ("warm-benchmarks" if warm else "proposal") / folder / "server.log"
    with running_server(
        server_command(spec, destination / "engine-trace", port=port), log_path=log_path,
        timeout=300.0, health_url=f"{base_url}/healthz", env=environment,
    ):
        for run_dir, key in pending:
            command = [
                sys.executable, "-m", "weaveinfer.research.benchmark.runner", "--model", spec.model,
                "--url", f"{base_url}/v1/completions", "--workload", spec.workload,
                "--prefix-ratio", str(spec.prefix_ratio), "--concurrency", str(spec.concurrency),
                "--requests", str(requests), "--max-output-tokens", str(max_output_tokens), "--seed", "42",
                "--trace-identity", identity, "--workload-trace", str(trace), "--output", str(run_dir),
            ]
            if warm:
                command += [
                    "--mode", warm["mode"], "--rate", str(warm["rate"]),
                    "--warmup-requests", str(warm["warmup_requests"]),
                ]
            subprocess.run(command, cwd=ROOT, check=True)
            mark_complete(run_dir, key, {"trace_identity": identity, "model_revision": manifest["model_revision"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="data/config/proposal_matrix.json")
    parser.add_argument("--output", default="results/proposal_20261108")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=32)
    parser.add_argument("--experiments", nargs="*", default=[])
    args = parser.parse_args()
    specs = load_matrix(Path(args.matrix))
    if args.experiments:
        specs = [spec for spec in specs if spec.experiment in args.experiments]
    for index, spec in enumerate(specs, 1):
        print(f"[{index}/{len(specs)}] {spec.name}", flush=True)
        run_spec(spec, Path(args.output), args.repetitions, args.requests, args.max_output_tokens)


def load_warm_matrix(path: Path) -> list[dict]:
    """Expand the post-Proposal warm-serving study matrix."""
    document = json.loads(path.read_text(encoding="utf8"))
    defaults = document["defaults"]
    specs = []
    for study in document["studies"]:
        keys = list(study["matrix"])
        for values in product(*(study["matrix"][key] for key in keys)):
            spec = {**defaults, **study.get("fixed", {}), **dict(zip(keys, values)), "study": study["study"]}
            labels = {key: name_value(key, spec[key]) if key == "model"
                      else str(spec[key]).lower().replace("_", "-") for key in keys}
            suffix = "-".join(f"{key}-{value}" for key, value in labels.items())
            spec["name"] = f"{study['study']}-{suffix}"
            specs.append(spec)
    if len({spec["name"] for spec in specs}) != len(specs):
        raise ValueError("warm benchmark matrix names must be unique")
    return specs


def run_warm_spec(spec: dict, output_root: Path) -> None:
    """Run one warm-serving ablation configuration."""
    options = {k: v for k, v in spec.items() if k in RunSpec.__dataclass_fields__}
    run_spec(
        RunSpec(experiment=spec["study"], **options), output_root, spec["repetitions"],
        spec["measured_requests"], 32, warm=spec,
    )


def warm_main() -> None:
    """CLI entry point for the post-Proposal warm-serving studies."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="data/config/warm_benchmark_matrix.json")
    parser.add_argument("--output", default="results/upgrade_20261109")
    parser.add_argument("--studies", nargs="*", default=[])
    args = parser.parse_args()
    specs = load_warm_matrix(Path(args.matrix))
    if args.studies:
        specs = [spec for spec in specs if spec["study"] in args.studies]
    for index, spec in enumerate(specs, 1):
        print(f"[{index}/{len(specs)}] {spec['name']}", flush=True)
        run_warm_spec(spec, Path(args.output))


if __name__ == "__main__":
    main()
