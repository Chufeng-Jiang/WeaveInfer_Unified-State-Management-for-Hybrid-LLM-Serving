"""Run each model/engine pair in a private managed service, committing one case at a time."""

from __future__ import annotations

import subprocess
import time
import traceback
from pathlib import Path

from weaveinfer.benchmarks import state, tokenizer
from weaveinfer.benchmarks.config import NEMOTRON
from weaveinfer.benchmarks.verify import verify_case, verify_server, verify_trace
from weaveinfer.research.benchmark.production import run_case
from weaveinfer.research.benchmark.production_workload import make_tokenizer
from weaveinfer.research.experiments.managed import server


def wait_idle():
    """Do not start a second server while another CUDA process owns this GPU."""
    for _ in range(20):
        pids = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        )
        if not pids.strip():
            return
        time.sleep(1)
    raise RuntimeError("unexpected competing process on GPU")


def measure(trial, base, case, seed, plan, tok):
    folder = trial / "cases" / case.id
    trace = trial / "server/trace" if case.engine == "weaveinfer" else None
    print("CASE", case.id, flush=True)
    try:
        result = run_case(
            case,
            output=folder,
            requests=plan.requests,
            repeats=1,
            warmup=plan.warmup,
            rate=plan.rate,
            seed=seed,
            smoke=True,
            tokenizer=tok,
            url=base + "/v1/completions",
            timeout=plan.timeout,
            ttft_slo_ms=plan.ttft_slo_ms,
            itl_slo_ms=plan.itl_slo_ms,
            engine_trace=trace,
        )
        if result["failures"] or result["output_tokens"] is None:
            raise RuntimeError("failed requests or missing usage")
        ids = {}
        verify_case(folder / "r1", case, seed, ids, plan)
        if trace:
            verify_trace(trace / "requests.jsonl", ids)
        state.atomic(folder / "complete.json", state.fingerprint(folder, plan))
    except Exception:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    print("RESULT", case.id, result["completed"], result["output_tok_s"], flush=True)


def launch(root, plan, options, tag, engine, trial, pending):
    model = plan.models[tag]
    snapshot = Path(options["hub"]) / ("models--" + model.replace("/", "--")) / "snapshots" / plan.revisions[model]
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(f"missing pinned model: {snapshot}")
    tok = make_tokenizer(model, snapshot)
    override = (
        tokenizer.prepare(root, plan, tag, snapshot, tok) if engine == "sglang" and model == NEMOTRON else None
    )
    cap = plan.capacity(tag, engine)
    directory = trial / "server"
    with server(
        cap,
        directory,
        cap.kv_blocks,
        port=plan.port,
        startup_timeout=plan.startup_timeout,
        model_path=snapshot,
        external=options.get(engine + "_python"),
        tokenizer_path=override,
        source=options["source"],
        source_version=plan.engines[engine],
    ) as url:
        verify_server(directory, cap, plan)
        for case, seed in pending:
            if (root / "pause").exists():
                return
            measure(trial, url, case, seed, plan, tok)
    state.atomic(trial / "done.json", {"engine": engine, "model": model, "completed": len(pending)})


def execute(root, plan, options, *, limit=None):
    """Skip only verified success markers. Failed attempts stay available for diagnosis."""
    import fcntl

    count = 0
    failed = False
    with (root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for tag in plan.models:
            for engine in plan.engines:
                if (root / "pause").exists() or count == limit:
                    return int(failed)
                trials = state.attempts(root, engine, tag)
                pending = [
                    (case, seed)
                    for case, seed in plan.matrix(tag, engine)
                    if state.selected(trials, case, plan) is None
                ]
                if not pending or (trials and state.unsupported(trials[-1])):
                    continue
                if limit is not None:
                    pending = pending[: limit - count]
                wait_idle()
                index = int(trials[-1].name[3:]) + 1 if trials else 1
                trial = root / "runs" / engine / tag / f"try{index:02d}"
                trial.mkdir(parents=True)
                try:
                    launch(root, plan, options, tag, engine, trial, pending)
                except Exception as exc:  # noqa: BLE001 - isolate a failing model from independent launches
                    (trial / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
                    reason = state.unsupported(trial)
                    failed |= not bool(reason)
                    print("UNSUPPORTED" if reason else "ERROR", engine, tag, reason or str(exc), flush=True)
                count += len(pending)
    return int(failed)
