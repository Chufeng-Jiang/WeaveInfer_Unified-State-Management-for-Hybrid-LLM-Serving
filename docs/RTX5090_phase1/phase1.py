"""Single-round, one-server-per-engine/model benchmark. Run from repo root with PYTHONPATH=src."""

import argparse
import fcntl
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from flexengine.inference.models.revisions import MODEL_REVISIONS
from flexengine.research.benchmark.production import run_case
from flexengine.research.benchmark.production_workload import Case, make_tokenizer
from flexengine.research.experiments.managed import server

MODELS = {
    "q35s": "Qwen/Qwen3.5-0.8B",
    "q35m": "Qwen/Qwen3.5-4B",
    "q35l": "Qwen/Qwen3.5-9B",
    "q3m": "Qwen/Qwen3-4B",
    "q3l": "Qwen/Qwen3-8B",
    "olmo": "allenai/Olmo-Hybrid-7B",
    "nano": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
}
ENGINES = {"flex4": "4.2.0", "sglang": "1.0.1", "vllm": "0.36.0"}
lengths = [(128, 32), (512, 128), (2048, 128)]
concs = [1, 4, 8, 16]


def matrix(tag, engine):
    for i, (l, o) in enumerate(lengths):
        for j, c in enumerate(concs):
            yield Case(MODELS[tag], engine, c, l, o, 50, "burst", "low"), 42 + 1000 * (4 * i + j)


def log(*values):
    print(time.strftime("%F %T", time.gmtime()), *values, flush=True)


def busy():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()


def run(root, tag, engine):
    model = MODELS[tag]
    group = root / "runs" / engine / tag
    missing = []
    for case, seed in matrix(tag, engine):
        if not list(group.glob(f"try*/cases/{case.id}/r1/summary.json")):
            missing.append((case, seed))
    if not missing:
        log("SKIP", engine, tag)
        return
    run_dir = group / f"try{len(list(group.glob('try*'))) + 1:02d}"
    run_dir.mkdir(parents=True)
    s = run_dir / "server"
    ext = (
        None if engine == "flex4" else (root.parent / "all5090" / (engine + "-env") / "bin" / "python").absolute()
    )
    path = (
        Path(os.environ["HF_HOME"])
        / "hub"
        / ("models--" + model.replace("/", "--"))
        / "snapshots"
        / MODEL_REVISIONS[model]
    )
    cap = Case(model, engine, 16, 2048, 128, 50, "burst", "low")
    log("START", engine, tag, run_dir, len(missing))
    try:
        tok = make_tokenizer(model, path)
        with server(cap, s, cap.kv_blocks, port=18084, startup_timeout=840, external=ext, model_path=path) as base:
            info = json.loads((s / "server.json").read_text())
            assert info["version"] == ENGINES[engine] and info["revision"] == MODEL_REVISIONS[model], info[
                "version"
            ]
            for case, seed in missing:
                if (root / "pause").exists():
                    return
                dest = run_dir / "cases" / case.id
                log("CASE", engine, tag, case.input_length, case.output_length, case.concurrency)
                try:
                    report = run_case(
                        case,
                        output=dest,
                        requests=64,
                        repeats=1,
                        warmup=2,
                        rate=128,
                        seed=seed,
                        smoke=True,
                        tokenizer=tok,
                        url=base + "/v1/completions",
                        timeout=600,
                        engine_trace=s / "trace" if engine == "flex4" else None,
                    )
                    log(
                        "RESULT",
                        engine,
                        tag,
                        case.input_length,
                        case.concurrency,
                        report["completed"],
                        report["output_tok_s"],
                    )
                    if report["failures"] or report["output_tokens"] is None:
                        raise RuntimeError("Some requests failed or usage counts are missing")
                except Exception:
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / "error.txt").write_text(traceback.format_exc())
                    raise
        (run_dir / "done.json").write_text(
            json.dumps({"engine": engine, "model": model, "completed": len(missing)})
        )
        log("DONE", engine, tag)
    except Exception as exc:  # noqa: BLE001 - record failure and continue with the next isolated server
        (run_dir / "error.txt").write_text(traceback.format_exc())
        log("ERROR", engine, tag, repr(exc)[:300])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/phase1", type=Path)
    parser.add_argument("--engines", choices=ENGINES, nargs="+", default=["flex4", "vllm", "sglang"])
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    opts = parser.parse_args()
    root = opts.root
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for tag in opts.models:
        for engine in opts.engines:
            if (root / "pause").exists():
                return
            for _ in range(20):
                if not busy():
                    break
                time.sleep(1)
            if busy():
                raise RuntimeError("Unexpected competing process on GPU")
            run(root, tag, engine)
    log("FINISHED")


if __name__ == "__main__":
    main()
