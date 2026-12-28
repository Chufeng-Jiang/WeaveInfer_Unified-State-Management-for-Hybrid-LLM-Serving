"""Matched mixed-step Qwen3.5 comparison on a single GPU with shared weights.

WEAVEINFER_RUN_SCHEDULER_TESTS=1 python -m pytest -qs tests/gpu/test_packed41.py
"""
import gc
import json
import math
import os
from dataclasses import replace
from statistics import median
from types import SimpleNamespace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.state import BatchExecution
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_SCHEDULER_TESTS") != "1", reason="real Qwen3.5 weights disabled"),
]

N = 16
PREFIX = 64
WARMUP = 2
TRIALS = 8


def _inputs(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefix = encode("Compare the following rail services using the timetable and transfer information. " * 8)[:PREFIX]
    suffixes = {}
    for i in range(N):
        language = (f"Route {i} runs from the airport to the old town in {28 + i} minutes. "
                    f"Passengers can take the express train at platform {i + 1} every fifteen minutes. ")
        if i % 2:
            language = f"线路{i}从机场出发，经过{i + 4}站到达市中心。乘客可以在中央车站换乘前往博物馆的列车。"
        suffixes[str(i)] = encode(language * 6)
    assert len(prefix) == PREFIX and min(map(len, suffixes.values())) >= 64
    return prefix, suffixes


def _step(engine, chunks, *, graph=False):
    manager = engine.hybrid_state
    leases = [manager.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    outputs = engine.graph_manager.forward(chunks) if graph else engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution))
    stop.record()
    for lease in leases:
        manager.commit(lease)
    stop.synchronize()
    manager.assert_invariants()
    return torch.stack(outputs), start.elapsed_time(stop)


def _seed(engine, prefix, suffixes):
    _step(engine, [Chunk("shared", prefix, 0)])
    engine.checkpoints.capture(SimpleNamespace(request_id="shared", prompt_ids=prefix, cached_tokens=len(prefix)))
    manager = engine.hybrid_state
    manager.release("shared")
    torch.cuda.synchronize()
    snapshot = engine.checkpoints.entries[tuple(prefix)]
    for key in suffixes:
        manager.restore(key, snapshot)
    # The same shared pages precede independent, nonuniform private histories.
    for i in range(0, N, 4):
        chunks = [Chunk(str(j), suffixes[str(j)][:48 + j], PREFIX) for j in range(i, i + 4)]
        _step(engine, chunks)
    return snapshot


def _history(engine, snapshot):
    cache, pool = engine.cache, engine.hybrid_state.pool
    blocks = torch.tensor(snapshot.blocks, device=cache.device)
    return (cache.k.index_select(1, blocks), cache.v.index_select(1, blocks),
            pool.conv[snapshot.slot.id].clone(), pool.recurrent[snapshot.slot.id].clone())


def _metrics(ref, got):
    ref, got = ref.float(), got.float()
    p, q = ref.log_softmax(1), got.log_softmax(1)
    m = torch.logaddexp(p, q) - math.log(2)
    js = ((p.exp() * (p - m) + q.exp() * (q - m)).sum(1) * 0.5).clamp_min(0)
    return torch.stack(((ref.argmax(1) == got.argmax(1)).float(), torch.cosine_similarity(ref, got), js), 1)


def _state_cosines(engines, keys):
    # Compare the actual recurrent and convolution tensors of the newly extended slots.
    scores = []
    for key in keys:
        rows = []
        for e in engines:
            manager = e.hybrid_state
            slot, state = manager.slots[key], e.cache.recurrent[key]
            assert slot is state.slot and slot.owner == key
            assert all(state.has_previous_state(idx) for idx in manager.layout.layer_indices)
            rows.append((manager.pool.conv[slot.id], manager.pool.recurrent[slot.id]))
        for left, right in zip(*rows, strict=True):
            scores.append(torch.cosine_similarity(left.flatten().float(), right.flatten().float(), dim=0))
    return torch.stack(scores)


def _trial(engines, snapshots, suffixes, prefill):
    timings = [[], []]
    scores, tails, graphs, states = [], [], [], []
    before = [e.execution.packed_prefill_steps for e in engines]
    for trial in range(WARMUP + TRIALS):
        # Rotate the prefill slots. The decode order differs from allocation order.
        order = [str((7 * i + trial * 3) % N) for i in range(N)]
        decode, fresh = order[:-prefill], order[-prefill:]
        for engine, snapshot in zip(engines, snapshots, strict=True):
            manager = engine.hybrid_state
            for key in fresh:
                manager.release(key)
            torch.cuda.synchronize()
            for key in reversed(fresh):
                manager.restore(key, snapshot)
            assert len({manager.slots[key].id for key in order}) == N
        pos = engines[0].hybrid_state.positions
        assert pos == engines[1].hybrid_state.positions
        # Use the same real text tokens on both paths even if greedy choices differ.
        mixed = [Chunk(key, [suffixes[key][pos[key] - PREFIX]], pos[key]) for key in decode]
        mixed += [Chunk(key, suffixes[key][:64], PREFIX) for key in fresh]
        results = {}
        for i in (trial % 2, 1 - trial % 2):
            results[i], ms = _step(engines[i], mixed)
            if trial >= WARMUP:
                timings[i].append(ms)
        rows = _metrics(results[0], results[1])
        scores.append(rows)
        tails.append(rows[-prefill:])
        states.append(_state_cosines(engines, fresh))
        # Immediately exercise the updated states and private KV through a padded graph.
        replay = [Chunk(key, [suffixes[key][pos[key] - PREFIX]], pos[key]) for key in reversed(order[1:])]
        graphs.append(_metrics(*[_step(engine, replay, graph=True)[0] for engine in engines]))

    report = {"model": engines[0].config.model, "decode": N - prefill, "prefill": prefill, "chunk": 64,
              "warmup": WARMUP, "trials": TRIALS, "baseline_ms": median(timings[0]), "packed_ms": median(timings[1]),
              "packed_steps": engines[1].execution.packed_prefill_steps - before[1],
              "state_cos_min": torch.cat(states).amin().item()}
    for name, samples in (("mixed", scores), ("prefill", tails), ("graph", graphs)):
        agree, cosine, js = torch.cat(samples).unbind(1)
        report.update({name + "_rows": len(agree), name + "_top1": int(agree.sum().item()),
                       name + "_cos_mean": cosine.mean().item(), name + "_cos_min": cosine.amin().item(),
                       name + "_js_mean": js.mean().item(), name + "_js_max": js.amax().item()})
    print("PACKED41", json.dumps(report, allow_nan=False), flush=True)
    assert not engines[0].execution.packed_prefill_steps and before[0] == 0
    assert report["packed_steps"] == WARMUP + TRIALS
    assert report["state_cos_min"] > 0.98
    if engines[1].config.model == "Qwen/Qwen3.5-4B":
        assert engines[1].execution.grouped_prefill_steps > 0
        assert engines[1].execution.chunk_graphs[64].replays > 0
        for name in ("mixed", "graph"):
            assert report[name + "_top1"] == report[name + "_rows"]
            assert report[name + "_cos_min"] > 0.99999
    for name in ("mixed", "prefill", "graph"):
        assert report[name + "_cos_mean"] > 0.99
        assert report[name + "_js_mean"] < 0.02


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_real_packed_mixed_prefill(model):
    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=revision, attention_backend="triton")
    config = EngineConfig(model=model, model_revision=revision, attention_backend="triton", hybrid_kernels=True,
                          cuda_graph=True, max_num_seqs=N, max_model_len=256, kv_num_blocks=256,
                          max_num_batched_tokens=512, prefix_cache=True, checkpoint_slots=1, checkpoint_policy="fixed",
                          checkpoint_interval=PREFIX, packed_prefill=False, trace_steps=False)
    engines = [Engine(config, adapter), Engine(replace(config, packed_prefill=True), adapter)]
    try:
        prefix, suffixes = _inputs(adapter.tokenizer)
        snapshots = [_seed(e, prefix, suffixes) for e in engines]
        original = [_history(e, s) for e, s in zip(engines, snapshots, strict=True)]
        for prefill in (1, 2):
            _trial(engines, snapshots, suffixes, prefill)
            for e, s, old in zip(engines, snapshots, original, strict=True):
                for before, after in zip(old, _history(e, s), strict=True):
                    assert torch.equal(before, after), "mutated immutable checkpoint"
        for engine in engines:
            assert engine.graph_manager.stats()["replays"] == 2 * (WARMUP + TRIALS)
    finally:
        for engine in engines:
            manager = engine.hybrid_state
            for key in list(engine.cache.recurrent):
                manager.release(key)
            engine.stop()
            torch.cuda.synchronize()
            manager.assert_invariants()
            assert not manager.pending and not engine.cache.used_blocks
            assert manager.pool.free_slots == manager.pool.capacity
