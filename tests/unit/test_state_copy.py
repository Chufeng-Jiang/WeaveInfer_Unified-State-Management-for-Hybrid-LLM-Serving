"""Transactional snapshot fan-out and batched slot copy tests."""
import pytest
import torch

from flexengine.engine.kv_cache.allocator import CacheExhausted
from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool


def _pool(device="cpu"):
    # Neither state spans a multiple of the kernel's transfer tile.
    pool = StatePool(StateLayout((0, 2), (137, 4), (2, 9, 35)), 7, device, torch.bfloat16)
    assert not pool.fast_copy
    pool.fast_copy = True
    return pool


def _equal(pool, left, right):
    assert torch.equal(pool.conv[left.id], pool.conv[right.id])
    assert torch.equal(pool.recurrent[left.id], pool.recurrent[right.id])


def test_clone_many_private_forks_and_stale_source_preflight():
    pool = _pool()
    a, b = pool.acquire("a"), pool.acquire("b")
    pool.conv.normal_()
    pool.recurrent.normal_()
    assert pool.clone_many([], []) == []
    with pytest.raises(ValueError, match="one owner"):
        pool.clone_many([a, b], ["only"])
    with pytest.raises(ValueError, match="unique"):
        pool.clone_many([a, a], ["one", "one"], snapshot=False)
    with pytest.raises(ValueError, match="unique"):
        pool.clone_many([b], ["a"], snapshot=False)
    snapshots = pool.clone_many([b, a], ["cp", "cp"])
    for slot, src in zip(snapshots, [b, a], strict=True):
        _equal(pool, slot, src)
        assert slot.ready
        with pytest.raises(ValueError, match="immutable"):
            pool.validate(slot)
    forks = pool.clone_many([snapshots[0], snapshots[0]], ["f1", "f2"], snapshot=False)
    assert [s.owner for s in forks] == ["f1", "f2"]
    pool.conv[forks[0].id].zero_()
    pool.recurrent[forks[0].id].zero_()
    _equal(pool, forks[1], b)
    _equal(pool, snapshots[0], b)
    with pytest.raises(CacheExhausted):
        pool.clone_many([a, b], ["x", "y"])
    assert pool.free_slots == 1
    pool.retire(b)
    for invalid in (b, _pool().acquire("foreign")):
        with pytest.raises(ValueError, match="Stale or foreign"):
            pool.clone_many([a, invalid], ["x", "y"])
        assert pool.free_slots == 2
    pool.assert_invariants()


def test_partial_clone_failure_rolls_back_entire_batch(monkeypatch):
    pool = _pool()
    src = pool.acquire("a")
    pool.conv.normal_()
    pool.recurrent.normal_()
    conv, state = pool.conv[src.id].clone(), pool.recurrent[src.id].clone()
    before = pool.stats()
    copy = pool._copy_slots

    def fail(pairs):
        copy(pairs[:1])
        raise RuntimeError("injected second copy failure")

    monkeypatch.setattr(pool, "_copy_slots", fail)
    with pytest.raises(RuntimeError, match="injected"):
        pool.clone_many([src, src], ["a1", "a2"], snapshot=False)
    assert pool.stats() == before
    pool.validate(src)
    assert torch.equal(conv, pool.conv[src.id])
    assert torch.equal(state, pool.recurrent[src.id])
    pool.assert_invariants()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fast_snapshot_batch_events_stream_handoff_and_rollback(monkeypatch):
    pytest.importorskip("triton")
    from flexengine.inference.kernels.state_copy import copy_slot_pairs

    pool = _pool("cuda")
    src, other = pool.acquire("src"), pool.acquire("other")
    pool.conv.normal_()
    pool.recurrent.normal_()
    for bad in [[(0, 1), (1, 2)], [(0, 1), (0, 1)], [(0, -1)]]:
        with pytest.raises(ValueError, match="overlapping"):
            copy_slot_pairs(pool.conv, pool.recurrent, bad)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        first, second = pool.clone_many([other, src], ["cp", "cp"])
        single = pool.clone(first, "single")
    assert all(s.ready_event is not None for s in (first, second, single))
    # The consumer stream must wait on the producer without a host barrier.
    left, right = pool.clone_many([second, single], ["a", "b"], snapshot=False)
    _equal(pool, left, src)
    _equal(pool, right, other)
    assert first.ready and second.ready and single.ready
    for slot in (left, right, single):
        pool.retire(slot)
    torch.cuda.synchronize()
    available = pool.free_slots
    copy = pool._copy_slots

    def fail_after_submit(pairs):
        copy(pairs)
        raise RuntimeError("injected failure after enqueue")

    monkeypatch.setattr(pool, "_copy_slots", fail_after_submit)
    with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="injected"):
        pool.clone_many([src, other], ["cp", "cp"])
    torch.cuda.synchronize()
    assert pool.free_slots == available
    _equal(pool, first, other)
    _equal(pool, second, src)
    pool.assert_invariants()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("capacity", [1, 3])
def test_copy_warmup_does_not_write_or_allocate(capacity):
    pytest.importorskip("triton")
    pool = StatePool(StateLayout((0,), (18, 4), (2, 3, 6)), capacity, "cuda", torch.bfloat16)
    pool.fast_copy = True
    live = pool.acquire("live")
    pool.conv.normal_()
    pool.recurrent.normal_()
    conv, recurrent, stats = pool.conv.clone(), pool.recurrent.clone(), pool.stats()
    pool.warmup_copy()
    pool.validate(live)
    assert pool.stats() == stats
    assert torch.equal(conv, pool.conv)
    assert torch.equal(recurrent, pool.recurrent)
