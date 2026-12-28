"""Device storage, lifecycle and alias checks for private linear-attention state."""
import random
from types import SimpleNamespace

import pytest
import torch

from flexengine.engine.kv_cache.allocator import CacheExhausted
from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool


def tiny_pool(capacity=3, device="cpu"):
    layout = StateLayout((0, 2), (18, 4), (2, 3, 6))
    return StatePool(layout, capacity, device, torch.bfloat16)


def test_real_qwen35_4b_and_9b_layout():
    config = SimpleNamespace(
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
    )
    config.layer_types *= 8
    layout = StateLayout.from_config(config)
    assert layout.conv_shape == (8192, 4)
    assert layout.recurrent_shape == (32, 128, 128)
    assert layout.layer_indices == tuple(i for i in range(32) if i % 4 != 3)
    assert layout.bytes_per_slot(torch.bfloat16) == 49 * 2**20 + 2**19


def test_views_use_fixed_storage_and_map_original_layer_numbers():
    with torch.inference_mode():
        pool = tiny_pool()
    a = pool.acquire("a")
    b = pool.acquire("b")
    conv, recurrent = pool.views(a, 2)
    assert conv.shape == (1, 18, 4) and conv.dtype == torch.bfloat16
    assert recurrent.shape == (1, 2, 3, 6) and recurrent.dtype == torch.float32
    assert conv.data_ptr() == pool.conv[a.id, 1].data_ptr()
    assert recurrent.data_ptr() == pool.recurrent[a.id, 1].data_ptr()
    conv.fill_(1)
    recurrent.fill_(2)
    for other in (pool.views(b, 2), pool.views(a, 0)):
        for tensor in other:
            tensor.zero_()
    assert (conv == 1).all() and (recurrent == 2).all()
    with pytest.raises(KeyError):
        pool.views(a, 1)
    assert pool.stats()["reserved_bytes"] == 3 * 2 * (18 * 4 * 2 + 2 * 3 * 6 * 4)
    pool.assert_invariants()


def test_stale_and_foreign_handles_cannot_mutate_or_retire_recycled_storage():
    pool = tiny_pool(1)
    old = pool.acquire("a")
    assert pool.retire(old)
    current = pool.acquire("a")
    assert old.id == current.id and current.generation > old.generation
    other = tiny_pool(1).acquire("a")
    for invalid in (old, other):
        assert not pool.retire(invalid)
        with pytest.raises(ValueError):
            pool.views(invalid, 2)
        with pytest.raises(ValueError):
            pool.clone(invalid, "bad")
    assert pool.free_slots == 0
    assert pool.retire(current)
    pool.assert_invariants()


def test_snapshot_is_private_and_does_not_alias_restored_state():
    pool = tiny_pool()
    live = pool.acquire("a")
    for i in pool.layout.layer_indices:
        for view in pool.views(live, i):
            view.fill_(i + 1)
    snapshot = pool.clone(live, "branch")
    assert snapshot.ready
    with pytest.raises(ValueError, match="immutable"):
        pool.views(snapshot, 0)
    for view in pool.views(live, 2):
        view.zero_()
    restored = pool.clone(snapshot, "b", snapshot=False)
    assert pool.stats()["snapshots"] == 1
    assert pool.stats()["active"] == pool.stats()["peak_active"] == 2
    with pytest.raises(CacheExhausted):
        pool.clone(live, "bad")
    for view in pool.views(restored, 2):
        assert (view == 3).all()
        view.fill_(7)
    pool.retire(restored)
    after = pool.clone(snapshot, "c", snapshot=False)
    assert all((view == 3).all() for view in pool.views(after, 2))
    pool.assert_invariants()


def test_randomized_lifecycle_and_storage_accounting():
    rng = random.Random(12)
    pool = tiny_pool(8)
    addresses = pool.conv.data_ptr(), pool.recurrent.data_ptr()
    live = []
    for i in range(10_000):
        if not live or (pool.free_slots and rng.random() < 0.55):
            if live and rng.random() < 0.3:
                live.append(pool.clone(rng.choice(live), str(i), snapshot=rng.random() < 0.5))
            else:
                live.append(pool.acquire(str(i)))
        else:
            slot = live.pop(rng.randrange(len(live)))
            assert pool.retire(slot) and not pool.retire(slot)
        pool.assert_invariants()
        assert pool.free_slots == 8 - len(live)
    for slot in live:
        pool.retire(slot)
    assert pool.stats()["free"] == 8
    assert (pool.conv.data_ptr(), pool.recurrent.data_ptr()) == addresses


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_stream_snapshot_copy_and_retirement():
    pool = tiny_pool(device="cuda")
    producer, copier = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        live = pool.acquire("a")
        for i in pool.layout.layer_indices:
            for view in pool.views(live, i):
                view.fill_(9)
    with torch.cuda.stream(copier):
        snapshot = pool.clone(live, "snapshot")
        assert snapshot.ready_event is not None
        pool.retire(live)
    restored = pool.clone(snapshot, "b", snapshot=False)
    pool.retire(snapshot)
    for i in pool.layout.layer_indices:
        assert all((view == 9).all() for view in pool.views(restored, i))
    pool.retire(restored)
    torch.cuda.synchronize()
    assert pool.free_slots == pool.capacity
    pool.assert_invariants()
