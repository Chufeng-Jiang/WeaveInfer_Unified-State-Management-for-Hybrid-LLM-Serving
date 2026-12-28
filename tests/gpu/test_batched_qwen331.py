"""WEAVEINFER_RUN_SCHEDULER_TESTS=1 pytest -s tests/gpu/test_batched_qwen331.py"""
import gc
import os
from dataclasses import replace
from itertools import pairwise

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.state import BatchExecution
from weaveinfer.models.registry import load_adapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_SCHEDULER_TESTS") != "1", reason="real scheduler tests disabled"),
]

PROMPTS = {
    "numbers": "1, 2, 3, 4, 5,",
    "letters": "The letters of the English alphabet are A, B, C, D, E,",
    "days": "Monday, Tuesday, Wednesday, Thursday,",
}


def _forward(engine, chunks, batched):
    assert engine.execution.capabilities.batched_decode is batched
    manager = engine.hybrid_state
    leases = [manager.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    output = torch.stack(engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution)))
    for lease in leases:
        manager.commit(lease)
    manager.assert_invariants()
    assert not manager.pending
    return output


def _views(engine):
    """Check all persistent views, including the identity of each row after permutation."""
    manager = engine.hybrid_state
    views = {"conv": [], "recurrent": []}
    for key in PROMPTS:
        state = engine.cache.recurrent[key]
        assert state.slot.owner == key
        for idx in manager.layout.layer_indices:
            assert state.has_previous_state(idx)
            conv, recurrent = manager.pool.views(manager.slots[key], idx)
            layer = state.layers[idx]
            assert layer.conv_states[0].data_ptr() == conv.data_ptr()
            assert layer.recurrent_states[0].data_ptr() == recurrent.data_ptr()
            views["conv"].append(conv)
            views["recurrent"].append(recurrent)
    return views


def _errors(left, right):
    left, right = left.float().flatten(), right.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(left, right, dim=0)
    return torch.stack(((left - right).abs().max(), cosine))


def _compare(reference, candidate, expected, actual, addresses, step):
    left, right = _views(reference), _views(candidate)
    intervals = []
    for views in (left, right):
        for rows in views.values():
            for view in rows:
                assert view.is_contiguous()
                intervals.append((view.data_ptr(), view.data_ptr() + view.nbytes))
    # Addresses must remain stable per request. Adjacent storage is allowed,
    # overlapping bytes between requests, layers or engines are not.
    assert addresses.setdefault("ranges", intervals) == intervals
    ordered = sorted(intervals)
    assert all(a[1] <= b[0] for a, b in pairwise(ordered))

    left["logits"], right["logits"] = expected, actual
    errors = {}
    for name in left:
        rows = torch.stack([_errors(a, b) for a, b in zip(left[name], right[name], strict=True)])
        errors[name] = (rows[:, 0].max().item(), rows[:, 1].min().item())
    greedy = actual.argmax(dim=-1)
    print(reference.config.model, "step", step, "max_abs/min_cos", errors, "top1", greedy.tolist(), flush=True)
    assert torch.equal(expected.argmax(dim=-1), greedy)
    for name, (maximum, cosine) in errors.items():
        if step == 0:
            assert maximum == 0.0, (name, maximum)
        assert cosine >= (0.999 if name == "logits" else 0.99), (step, name, maximum, cosine)
    return greedy.tolist()


def _paired_decode_timing(reference, candidate, chunks, expected):
    """Alternate order on one GPU and teacher-force the same 24 decode steps."""
    from statistics import median

    streams = [(reference, False), (candidate, True)]
    timings = {False: [], True: []}
    positions = [c.start + len(c.input_ids) for c in chunks]
    names = [c.request_id for c in chunks]
    ids = expected.argmax(-1).tolist()
    agree = 0
    similarity = []
    for i in range(24):
        rows = [Chunk(key, [token], pos + i) for key, token, pos in zip(names, ids, positions, strict=True)]
        out = {}
        for engine, batched in streams[::1 if i % 2 else -1]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out[batched] = _forward(engine, rows, batched)
            end.record()
            end.synchronize()
            if i >= 4:
                timings[batched].append(start.elapsed_time(end))
        ids = out[False].argmax(-1).tolist()
        comparison = out[True].argmax(-1).tolist()
        agree += sum(a == b for a, b in zip(ids, comparison, strict=True))
        similarity.append(torch.nn.functional.cosine_similarity(out[False].float(), out[True].float(), dim=-1))
    minimum = torch.stack(similarity).amin().item()
    print(reference.config.model, "paired_decode", "rows", len(names), "steps", len(timings[True]),
          "serial_median_ms", median(timings[False]), "batch_median_ms", median(timings[True]),
          "matched_top1", agree, "total", 24 * len(names), "min_logit_cos", minimum, flush=True)
    assert min(timings[True] + timings[False]) > 0
    assert minimum > 0.99


def _release(engine):
    manager = engine.hybrid_state
    for key in list(engine.cache.recurrent):
        manager.release(key)
    torch.cuda.synchronize()
    manager.pool.reap()
    manager.assert_invariants()
    assert not engine.cache.used_blocks and not manager.pending
    assert manager.pool.free_slots == manager.pool.capacity
    engine.stop()


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_three_reordered_decode_rows_match_unbatched(model):
    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = load_adapter(model, device="cuda:0", dtype="bfloat16", revision=revision,
                           attention_backend="triton", rmsnorm_backend="torch")
    config = EngineConfig(model=model, model_revision=revision, attention_backend="triton",
                          max_num_seqs=3, max_model_len=64, kv_num_blocks=12, kv_block_size=16,
                          hybrid_state_backend="pool", hybrid_state_slots=3, trace_steps=False)
    reference = Engine(replace(config, batched_decode=False), adapter)
    candidate = Engine(config, adapter)
    try:
        ids = {key: adapter.tokenizer.encode(prompt, add_special_tokens=False) for key, prompt in PROMPTS.items()}
        assert len({len(tokens) for tokens in ids.values()}) == 3
        a, b, c = PROMPTS
        orders = [(a, b, c), (c, a, b), (b, c, a), (c, b, a)]
        addresses = {}
        before = candidate.execution.batched_decode_steps
        for step, order in enumerate(orders):
            chunks = [
                Chunk(key, ids[key][-1:], len(ids[key]) - 1) if step else Chunk(key, ids[key].copy(), 0)
                for key in order
            ]
            expected = _forward(reference, chunks, batched=False)
            assert candidate.execution.batched_decode_steps == before + max(0, step - 1)
            actual = _forward(candidate, chunks, batched=True)
            assert candidate.execution.batched_decode_steps == before + step
            next_ids = _compare(reference, candidate, expected, actual, addresses, step)
            for key, token in zip(order, next_ids, strict=True):
                ids[key].append(token)
        assert candidate.execution.batched_decode_steps - before == 3
        assert not reference.execution.batched_decode_steps
        # Continue two independent rows, while replaying a multi-token
        # fragment in the third. The old batch order must not leak across rows.
        chunks = [Chunk(key, ids[key][-1:], len(ids[key]) - 1) for key in (b, a)]
        chunks.append(Chunk(c, ids[c][-1:] + [11, 220, 16], len(ids[c]) - 1))
        expected = _forward(reference, chunks, batched=False)
        actual = _forward(candidate, chunks, batched=True)
        _compare(reference, candidate, expected, actual, addresses, "mixed")
        assert candidate.execution.batched_decode_steps == 4
        assert candidate.execution.mixed_decode_steps == 1
        assert not reference.execution.batched_decode_steps
        _paired_decode_timing(reference, candidate, chunks, expected)
    finally:
        _release(candidate)
        _release(reference)
