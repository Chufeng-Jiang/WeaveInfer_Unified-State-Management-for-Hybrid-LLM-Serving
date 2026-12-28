"""CPU reference and lifecycle tests for cold recurrent checkpoints."""
import json

import pytest
import torch

from flexengine.engine.kv_cache.cold import ColdSnapshot, ColdStore
from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool


def _pool():
    return StatePool(StateLayout((0, 3), (7, 4), (2, 3, 17)), 3, "cpu", torch.bfloat16)


@pytest.mark.parametrize(("capacity", "dtype"), [(0, "fp32"), (-1, "fp32"), (1.5, "int8"), (2, "float8")])
def test_reject_invalid_config(capacity, dtype):
    with pytest.raises(ValueError):
        ColdStore(_pool(), capacity, dtype)


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
def test_cold_recurrent_roundtrip_and_residency(dtype):
    pool = _pool()
    store = ColdStore(pool, 3, dtype)
    conv = torch.randn_like(pool.conv[0])
    recurrent = torch.randn_like(pool.recurrent[0])
    recurrent[0, 0, 0] = 0
    # Rows have very different amplitudes. One global scale would erase a row.
    recurrent[:, :, 1] *= 0.000031
    recurrent[:, :, 2] *= 21000
    source = pool.acquire("origin")
    pool.conv[source.id].copy_(conv)
    pool.recurrent[source.id].copy_(recurrent)
    hot = pool.clone(source, "hot")
    cold = store.offload(hot)
    assert pool.retire(hot) and pool.retire(source)
    pool.recurrent.zero_()
    pool.conv.zero_()

    assert not store.ready(cold)
    assert store.prefetch(cold) and not store.prefetch(cold)
    assert store.ready(cold)
    for i in range(2):
        target = pool.acquire(str(i))
        store.restore(cold, target)
        assert torch.equal(pool.conv[target.id], conv)
        actual = pool.recurrent[target.id]
        if dtype == "int8":
            scales = recurrent.abs().amax(-1, keepdim=True) / 127
            assert ((actual - recurrent).abs() <= scales * 0.5001).all()
            assert not actual[0, 0, 0].count_nonzero()
        else:
            expected = recurrent if dtype == "fp32" else recurrent.bfloat16().float()
            assert torch.equal(actual, expected)
        assert not store.ready(cold)
        actual.fill_(42)
        pool.retire(target)

    encoded = recurrent.numel() * {"int8": 1, "bf16": 2, "fp32": 4}[dtype]
    scale_bytes = recurrent[..., 0].nbytes if dtype == "int8" else 0
    physical = conv.nbytes + encoded + scale_bytes
    stats = json.loads(json.dumps(store.stats(), allow_nan=False))
    assert physical == stats["bytes_per_slot"] == stats["used_bytes"]
    assert stats["reserved_bytes"] == physical * 3
    assert stats["h2d_bytes"] == physical * 2 and stats["d2h_bytes"] == physical
    assert stats["prefetches"] == stats["prefetch_hits"] == stats["offloads"] == 1
    assert stats["restores"] == 2 and stats["prefetch_waits"] == stats["staged"] == 0
    assert stats["save_ms"] > 0 and stats["restore_ms"] > 0
    tensors = [*store._stage, *store._encoded, store._scratch]
    assert sum(t.nbytes for t in tensors if t is not None) == store.staging_bytes
    assert store.drop(cold) and not store.drop(cold)
    assert store.free_slots == store.capacity
    pool.assert_invariants()


def test_prefetch_budget_cancellation_pressure_and_stale_handles():
    pool = _pool()
    store = ColdStore(pool, 3, "int8")
    source = pool.acquire("origin")
    handles = []
    for i in range(3):
        pool.conv[source.id].fill_(i + 1)
        pool.recurrent[source.id].fill_(i + 1)
        handles.append(store.offload(source))
    a, b, c = handles
    assert store.offload(source) is None
    assert store.prefetch(a) and store.prefetch(b) and not store.prefetch(c)
    target = pool.acquire("target")
    store.restore(c, target)
    assert not store.ready(a) and store.ready(b)
    assert torch.all(pool.recurrent[target.id] == 3)
    assert store.cancel_prefetch(b) and not store.cancel_prefetch(b)
    assert store.stats()["cancelled_prefetches"] == 2
    assert store.prefetch(b) and store.drop(b)
    assert not store.ready(b)
    newer = store.offload(source)
    assert b.id == newer.id
    for stale in (b, ColdSnapshot(newer.id)):
        assert not store.drop(stale) and not store.ready(stale)
        with pytest.raises(ValueError, match="Stale"):
            store.restore(stale, target)
        with pytest.raises(ValueError, match="Stale"):
            store.prefetch(stale)
    snap = pool.clone(source, "copy")
    with pytest.raises(ValueError, match="immutable"):
        store.restore(newer, snap)
    pool.retire(source)
    with pytest.raises(ValueError, match="Stale"):
        store.offload(source)
    assert store.prefetch(newer)
    store.clear()
    assert not store.ready(newer)
    assert store.free_slots == 3 and store.stats()["entries"] == 0
    assert store.offload(target) is not None


def test_failed_pack_or_load_preserves_ownership(monkeypatch):
    pool = _pool()
    store = ColdStore(pool, 1, "bf16")
    src = pool.acquire("origin")

    def fail(*_args):
        raise RuntimeError("injected")

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="injected"):
        patch.setattr(store, "_pack", fail)
        store.offload(src)
    assert store.free_slots == 1 and pool.retire(src)
    a = pool.acquire("a")
    pool.recurrent[a.id].fill_(3)
    handle = store.offload(a)
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="injected"):
        patch.setattr(store, "_load", fail)
        store.prefetch(handle)
    assert store.stats()["staged"] == 0
    assert store.prefetch(handle)
    out = pool.acquire("target")
    store.restore(handle, out)
    assert torch.all(pool.recurrent[out.id] == 3)
