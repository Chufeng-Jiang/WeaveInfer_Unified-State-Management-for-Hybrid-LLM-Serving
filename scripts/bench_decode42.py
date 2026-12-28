"""Matched Qwen3.5 decode measurements on one GPU using the current FlexEngine API.

    python scripts/bench_decode42.py --model Qwen/Qwen3.5-4B --output results/4b.json

Use each checkout’s own script and environment. Run versions sequentially
in separate processes, alternating their order across independent repetitions.
Each process loads weights once. Rounds reset KV and recurrent state and
shuffle the order of the active row counts using the same seed across builds.

The first timed step reads a context of --prefix tokens, including --warmup
teacher-forced decode steps. Timings exclude sampling, tokenization, HTTP,
scheduling, and prefill. graph_ms brackets CUDAGraph.replay with CUDA events.
gpu_ms brackets the whole graph manager forward on the CUDA stream, including
staging and possible idle gaps. wall_ms includes state reservations, staging,
forward, commit and synchronization. Rates count only active, unpadded rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

import torch

from flexengine import __version__
from flexengine.core.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.execution.state import BatchExecution
from flexengine.models.qwen.adapter import QwenAdapter
from flexengine.models.revisions import MODEL_REVISIONS
from flexengine.research.benchmark.statistics import percentile
from flexengine.scheduler.policies import Chunk

MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
TIMERS = ("graph", "gpu", "wall")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[14, 15, 16])
    p.add_argument("--prefix", type=int, default=128, help="Context length at first measured replay")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if (min(args.steps, args.warmup, args.rounds) < 1 or args.prefix <= args.warmup
            or args.prefix + args.steps > 2048):
        p.error("Require steps and rounds >= 1, 0 < warmup < prefix, prefix + steps <= 2048")
    if len(set(args.rows)) != len(args.rows) or not all(1 <= n <= 16 for n in args.rows):
        p.error("Provide unique active batch sizes in [1, 16]")
    if args.output.exists():
        p.error("Output already exists")
    return args


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def summarize(rows, samples):
    if not samples:
        raise ValueError("missing observations")
    stats = {"rows": rows, "measured_steps": len(samples), "tokens": rows * len(samples)}
    for key in TIMERS:
        times = [s[key + "_ms"] for s in samples]
        if any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError(f"invalid {key} timer")
        stats[key + "_mean_ms"] = fmean(times)
        stats[key + "_tok_s"] = stats["tokens"] * 1000 / sum(times)
        for q in (50, 95, 99):
            stats[f"{key}_p{q}_ms"] = percentile(times, q)
    return stats


class TimedReplay:
    """Bracket the real graph launch without bypassing any runtime checks or staging."""
    def __init__(self, graph):
        self.graph = graph
        self.count = 0
        self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def replay(self):
        self.begin.record()
        self.graph.replay()
        self.end.record()
        self.count += 1


def inputs(tokenizer, rows, length, seed):
    rng = random.Random(seed)
    result = []
    for i in range(rows):
        text = (f"Train {rng.randrange(1000)} travels from station {i} to the city center in {i + 27} minutes. "
                "Compare costs for the express and local routes. Which station has the shortest transfer? ")
        ids = tokenizer.encode(text, add_special_tokens=False)
        result.append((ids * math.ceil(length / len(ids)))[:length])
    return result


def prefill(engine, tokens, length):
    state = engine.hybrid_state
    group = max(1, engine.config.max_num_batched_tokens // length)
    for start in range(0, len(tokens), group):
        chunks = [Chunk(str(i), tokens[i][:length], 0) for i in range(start, min(start + group, len(tokens)))]
        leases = [state.try_reserve(c.request_id, length) for c in chunks]
        engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution))
        for lease in leases:
            state.commit(lease)
    torch.cuda.synchronize()


def trial(engine, tokens, args, repeat):
    rows = len(tokens)
    state, graphs = engine.hybrid_state, engine.graph_manager
    bucket = graphs.bucket_for(rows)
    captured = graphs._graphs[bucket]
    timer = TimedReplay(captured.graph)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples, top1 = [], []
    prefill_len = args.prefix - args.warmup
    before = graphs.stats()
    captured.graph = timer
    try:
        prefill(engine, tokens, prefill_len)
        for pos in range(prefill_len, args.prefix + args.steps):
            chunks = [Chunk(str(i), [ids[pos]], pos) for i, ids in enumerate(tokens)]
            t0 = perf_counter_ns()
            leases = [state.try_reserve(c.request_id, pos + 1) for c in chunks]
            start.record()
            logits = graphs.forward(chunks)
            end.record()
            for lease in leases:
                state.commit(lease)
            end.synchronize()
            wall_ms = (perf_counter_ns() - t0) / 1e6
            if logits is None or len(logits) != rows:
                raise RuntimeError("unexpected graph fallback or output shape")
            if pos >= args.prefix:
                samples.append({"graph_ms": timer.begin.elapsed_time(timer.end),
                                "gpu_ms": start.elapsed_time(end), "wall_ms": wall_ms})
            # Always use fixed teacher tokens for the next step regardless of predictions.
            # Execute the same untimed reduction during warmup for both old and new builds.
            scores, indices = torch.stack(logits).max(dim=1)
            if not torch.isfinite(scores).all().item():
                raise RuntimeError("non-finite logits maximum")
            if pos >= args.prefix:
                top1.append(indices.tolist())
        state.assert_invariants()
        delta = graphs.stats_delta(before)
        if delta["fallbacks"] or delta["replays"] != args.warmup + args.steps or timer.count != delta["replays"]:
            raise RuntimeError("graph replay count mismatch")
    finally:
        captured.graph = timer.graph
        for key in list(engine.cache.recurrent):
            state.release(key)
        torch.cuda.synchronize()
        state.assert_invariants()
    return {"round": repeat, "bucket": bucket, "input_sha256": digest(tokens), "top1_sha256": digest(top1),
            **summarize(rows, samples), "samples": samples, "top1": top1}


@torch.inference_mode()
def run(args):
    torch.manual_seed(args.seed)
    revision = MODEL_REVISIONS[args.model]
    adapter = QwenAdapter.from_pretrained(args.model, revision=revision, attention_backend="triton")
    length = args.prefix + args.steps
    # Use the same original prefill path on all versions to isolate pure decode.
    config = EngineConfig(model=args.model, model_revision=revision, attention_backend="triton",
                          hybrid_kernels=True, cuda_graph=True, max_num_seqs=16, max_model_len=length,
                          max_num_batched_tokens=max(512, args.prefix), kv_num_blocks=16 * math.ceil(length / 16),
                          trace_steps=False)
    engine = Engine(config, adapter)
    trials = []
    try:
        rng = random.Random(args.seed)
        for repeat in range(1, args.rounds + 1):
            order = args.rows.copy()
            rng.shuffle(order)
            tokens = inputs(adapter.tokenizer, max(order), length, args.seed + repeat)
            for rows in order:
                result = trial(engine, tokens[:rows], args, repeat)
                trials.append(result)
                print(f"round={repeat} rows={rows} graph={result['graph_mean_ms']:.3f} ms "
                      f"gpu={result['gpu_mean_ms']:.3f} ms wall={result['wall_mean_ms']:.3f} ms", flush=True)
    finally:
        engine.stop()
    summary = []
    for rows in args.rows:
        runs = [t for t in trials if t["rows"] == rows]
        aggregate = summarize(rows, [s for t in runs for s in t["samples"]])
        aggregate.update(bucket=runs[0]["bucket"], input_sha256=digest([r["input_sha256"] for r in runs]),
                         top1_sha256=digest([r["top1_sha256"] for r in runs]))
        summary.append(aggregate)
        print(json.dumps(aggregate, allow_nan=False), flush=True)
    return {"version": __version__, "model": args.model, "revision": revision, "dtype": config.dtype,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "rows": args.rows, "seed": args.seed, "prefix": args.prefix, "warmup": args.warmup,
            "steps": args.steps, "rounds": args.rounds, "summary": summary, "trials": trials}


if __name__ == "__main__":
    args = parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as output:
        output.write(json.dumps(result, allow_nan=False) + "\n")
