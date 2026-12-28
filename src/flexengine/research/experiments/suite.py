"""Run a filtered 4.0 JSONL plan on one local GPU without replacing prior results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from flexengine.inference.models.revisions import MODEL_REVISIONS
from flexengine.research.analysis.production_engine import collect
from flexengine.research.benchmark.production import run_case
from flexengine.research.benchmark.production_workload import DIMENSIONS, Case
from flexengine.research.experiments.managed import server


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


@lru_cache(maxsize=16)
def _source_digest(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@lru_cache(maxsize=8)
def _version(python, package):
    return subprocess.check_output(
        [str(python), "-c", f"from importlib.metadata import version; print(version('{package}'))"], text=True
    ).strip()


def _identity(entry, opts):
    """Keep a resume from silently mixing plans, controls or arrival traces."""
    source = {k: str(v) for k, v in vars(opts).items()
              if k not in ("plan", "output", "resume", "limit", "keep_going", "port")}
    if entry["arrival"] == "trace":
        if not opts.trace:
            raise ValueError("trace rows require --trace")
        source["trace_digest"] = hashlib.sha256(opts.trace.read_bytes()).hexdigest()
    source["revision"] = MODEL_REVISIONS[entry["model"]]
    source["runner"] = _source_digest(Path(__file__).resolve().parents[2])
    engine = entry["engine"]
    if engine == "flex32" and opts.baseline:
        source["baseline"] = _source_digest(opts.baseline / "src/flexengine")
    elif engine in ("sglang", "vllm"):
        python = getattr(opts, engine + "_python")
        if python is None:
            raise ValueError(f"provide --{engine}-python")
        source["version"] = _version(python, engine)
    return hashlib.sha256(json.dumps([source, entry], sort_keys=True).encode()).hexdigest()


def _verify(case, record, *, smoke):
    if case.id != record["id"] or case.kv_blocks != record["kv_blocks"]:
        raise ValueError("plan id or KV capacity mismatch")
    if record["revision"] != MODEL_REVISIONS[case.model] or record["checkpoint_slots"] < 1:
        raise ValueError("invalid pinned revision or checkpoint count")
    if record["smoke"] != smoke:
        raise ValueError("plan and execution must agree on --smoke")
    if not smoke and (record["requests"] < 1000 or record["repeats"] < 3):
        raise ValueError("insufficient formal workload")
    return record["feasible"] and record["required_mib"] <= record["gpu_mib"]


def execute(entry, opts):
    case = Case(**{k: entry[k] for k in DIMENSIONS})
    if opts.profile_kernels and (not opts.smoke or case.engine != "flex4"):
        raise ValueError("profiling requires a separate FlexEngine 4.0 smoke plan")
    if not _verify(case, entry, smoke=opts.smoke):
        return "filtered"
    identity = _identity(entry, opts)
    base = opts.output / case.id
    done = base / "complete.json"
    if done.is_file():
        old = json.loads(done.read_text())
        if opts.resume and old["identity"] == identity:
            result = base / old["attempt"] / "client" / "aggregate.json"
            if hashlib.sha256(result.read_bytes()).hexdigest() == old["sha256"]:
                return "resumed"
        raise FileExistsError(f"completed or changed case {base}")
    if base.exists() and not opts.resume:
        raise FileExistsError(f"unfinished case {base}, use --resume for a fresh attempt")
    folder = base / f"attempt-{1 + len(list(base.glob('attempt-*'))):03d}"
    folder.mkdir(parents=True)
    _save(folder / "plan.json", entry)
    path = None
    if opts.hub:
        path = opts.hub / ("models--" + case.model.replace("/", "--")) / "snapshots" / MODEL_REVISIONS[case.model]
        if not (path / "config.json").is_file():
            raise FileNotFoundError(path)
    external = {"vllm": opts.vllm_python, "sglang": opts.sglang_python}.get(case.engine)
    kwargs = {"port": opts.port, "startup_timeout": opts.startup_timeout, "baseline": opts.baseline, "external": external,
                  "cold_slots": opts.cold_slots, "compression": opts.cold_dtype, "model_path": path,
                  "checkpoint_slots": entry["checkpoint_slots"], "fixed": opts.fixed, "profile": opts.profile_kernels}
    workload = {"output": folder / "client", "requests": entry["requests"], "repeats": entry["repeats"],
                    "smoke": opts.smoke, "warmup": opts.warmup, "rate": opts.rate, "seed": opts.seed, "tokenizer_path": path,
                    "timeout": opts.timeout, "trace": opts.trace, "ttft_slo_ms": opts.ttft_slo_ms, "itl_slo_ms": opts.itl_slo_ms}
    is_flex = case.engine.startswith("flex")
    print("START", case.id, folder, flush=True)

    @contextmanager
    def lifetime(i, client):
        destination = folder / f"server-{i}"
        with server(case, destination, case.kv_blocks, **kwargs) as url:
            yield url + "/v1/completions", destination / "trace" if is_flex else None
        if is_flex:
            _save(destination / "diagnostics.json", collect(destination, client_round=client))

    try:
        if opts.smoke and not opts.restart:
            with server(case, folder, case.kv_blocks, **kwargs) as url:
                report = run_case(case, **workload, url=url + "/v1/completions",
                                  engine_trace=folder / "trace" if is_flex else None)
            if is_flex:
                _save(folder / "diagnostics.json", collect(folder))
        else:
            report = run_case(case, **workload, round_context=lifetime)
        if report["failures"]:
            # Preserve completed overload trials, including timeouts and rejections.
            # The analyzer excludes them from paired speedups.
            _save(folder / "overload.json", {"failures": report["failures"], "timeouts": report["timeouts"]})
        elif report["output_tokens"] is None:
            raise RuntimeError("unverified token counts")
        aggregate = folder / "client" / "aggregate.json"
        _save(done, {"identity": identity, "attempt": folder.name,
                     "sha256": hashlib.sha256(aggregate.read_bytes()).hexdigest()})
        result = "overloaded" if report["failures"] else "completed"
        print(result.upper(), case.id, report["completed"], report["output_tok_s"], flush=True)
        return result
    except Exception as exc:
        _save(folder / "error.json", {"error": repr(exc)})
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="Frozen FlexEngine 3.2.0 tree")
    p.add_argument("--hub", type=Path, help="Optional local Hugging Face hub cache")
    p.add_argument("--vllm-python", type=Path)
    p.add_argument("--sglang-python", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fixed", action="store_true", help="Fixed checkpoint intervals on FlexEngine")
    p.add_argument("--profile-kernels", action="store_true", help="Intrusive Flex4 profiling for separate short runs")
    p.add_argument("--restart", action="store_true", help="Restart even between smoke rounds")
    p.add_argument("--cold-slots", type=int, default=4)
    p.add_argument("--cold-dtype", choices=("fp32", "bf16", "int8"), default="fp32")
    p.add_argument("--rate", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--ttft-slo-ms", type=float, default=2000)
    p.add_argument("--itl-slo-ms", type=float, default=200)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--startup-timeout", type=float, default=600)
    p.add_argument("--trace", type=Path)
    p.add_argument("--limit", type=int, help="Maximum new server configurations for this invocation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-going", action="store_true", help="Preserve failures and proceed to independent cases")
    opts = p.parse_args(argv)
    if opts.cold_slots < 0 or not math.isfinite(opts.rate) or opts.rate <= 0 or (opts.limit is not None and opts.limit < 1):
        p.error("invalid cold capacity, rate or limit")
    counts = dict.fromkeys(("completed", "filtered", "resumed", "overloaded", "failed"), 0)
    with opts.plan.open(encoding="utf8") as rows:
        for line in rows:
            if opts.limit is not None and counts["completed"] + counts["failed"] + counts["overloaded"] >= opts.limit:
                break
            entry = json.loads(line)
            try:
                counts[execute(entry, opts)] += 1
            except Exception as exc:
                if not opts.keep_going:
                    raise
                counts["failed"] += 1
                print("FAIL", entry.get("id"), repr(exc), flush=True)
    print(json.dumps(counts), flush=True)
    return int(bool(counts["failed"] or counts["overloaded"]))


if __name__ == "__main__":
    raise SystemExit(main())
