"""CPU checks for atomic ownership of paged KV and recurrent state."""
import random
from types import SimpleNamespace

import pytest

from flexengine.engine.kv_cache.allocator import CacheExhausted, CacheLayout, PagedKVCache
from flexengine.engine.kv_cache.hybrid import Demand, HybridStateManager, StateExhausted


def make_manager(*, capacity=2, pages=4, snapshots=0):
    config = SimpleNamespace(
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1, linear_num_value_heads=1,
        linear_key_head_dim=2, linear_value_head_dim=3, linear_conv_kernel_dim=4,
    )
    cache = PagedKVCache(CacheLayout(1, pages, 4, 1, 4), device="cpu")
    return HybridStateManager(cache, config, capacity=capacity, snapshot_capacity=snapshots)


def assert_drained(manager):
    manager.assert_invariants()
    stats = manager.stats()
    assert stats["active"] == stats["leases"] == stats["pending"] == stats["snapshots"] == 0
    assert stats["free"] == stats["capacity"]
    assert manager.cache.free_blocks == manager.cache.layout.num_blocks
    assert not any(manager.cache.refs) and not any(manager.cache.retained_refs)


def test_independent_budgets_and_no_partial_admission():
    manager = make_manager(capacity=2, pages=3, snapshots=1)
    assert manager.estimate("a", 3) == Demand(pages=1, active_slots=1)
    manager.commit(manager.try_reserve("a", 3))
    assert manager.estimate("a", 4) == Demand(pages=0, active_slots=0)
    assert manager.estimate("a", 9) == Demand(pages=2, active_slots=0)
    b = manager.try_reserve("b", 4)
    # A spare snapshot slot cannot be borrowed for active requests.
    assert manager.pool.free_slots == 1
    with pytest.raises(StateExhausted):
        manager.try_reserve("c", 1)
    assert manager.cache.free_blocks == 1
    assert manager.abort(b)
    for key in ("a", "c"):
        with pytest.raises(CacheExhausted, match="KV"):
            manager.try_reserve(key, 13)
        assert manager.positions == {"a": 3} and not manager.pending
        assert manager.pool.free_slots == 2 and manager.cache.free_blocks == 2
        manager.assert_invariants()
    manager.commit(manager.try_reserve("a", 12))
    assert manager.release("a") and not manager.release("a")
    assert manager.stats()["duplicate_releases"] == 1
    assert_drained(manager)


@pytest.mark.parametrize("key", ["existing", "new"])
def test_exception_after_partial_page_allocation(monkeypatch, key):
    manager = make_manager()
    cache = manager.cache
    first = manager.try_reserve("existing", 4)
    manager.commit(first)
    original_pages = cache.tables["existing"].copy()
    original_state = cache.recurrent["existing"]
    reserve = cache.reserve

    def fail_mid_reservation(request_id, target_tokens):
        reserve(request_id, target_tokens - cache.layout.block_size)
        assert cache.missing_blocks(request_id, target_tokens) == 1
        raise RuntimeError("simulated allocation failure")

    monkeypatch.setattr(cache, "reserve", fail_mid_reservation)
    with pytest.raises(RuntimeError, match="simulated"):
        manager.try_reserve(key, 12)
    manager.assert_invariants()
    assert manager.positions == {"existing": 4} and not manager.pending
    assert cache.tables == {"existing": original_pages}
    assert cache.recurrent["existing"] is original_state
    assert manager.slots["existing"] is first.slot
    assert manager.pool.free_slots == 1 and cache.used_blocks == 1
    manager.release("existing")
    assert_drained(manager)


def test_stale_lease_cannot_commit_or_abort_same_slot_retry_or_reused_id():
    manager = make_manager(capacity=1)
    manager.commit(manager.try_reserve("a", 4))
    with pytest.raises(ValueError):
        manager.try_reserve("a", 4)
    old = manager.try_reserve("a", 8)
    with pytest.raises(ValueError):
        manager.try_reserve("a", 9)
    assert manager.abort(old)
    assert manager.positions == {"a": 4} and manager.cache.used_blocks == 1
    retry = manager.try_reserve("a", 8)
    assert retry.slot is old.slot
    with pytest.raises(ValueError, match="stale"):
        manager.commit(old)
    assert not manager.abort(old, after_write=True)
    assert manager.pending["a"] is retry

    state = manager.cache.recurrent["a"]
    assert manager.release("a")
    replacement = manager.try_reserve("a", 8)
    assert replacement.slot.id == old.slot.id
    assert replacement.slot.generation > old.slot.generation
    with pytest.raises(ValueError, match="stale"):
        manager.commit(retry)
    with pytest.raises(ValueError):
        state.has_previous_state(0)
    assert not manager.abort(retry) and not manager.pool.retire(retry.slot)
    manager.commit(replacement)
    assert manager.positions == {"a": 8}
    # A partially written recurrent state cannot be rolled back to position 8.
    extension = manager.try_reserve("a", 9)
    manager.pool.views(extension.slot, 0)[1].fill_(7)
    assert manager.abort(extension, after_write=True)
    assert not manager.abort(extension) and not manager.release("a")
    assert_drained(manager)


def test_ten_thousand_interleaved_request_lifecycles():
    rng = random.Random(5090)
    manager = make_manager(capacity=4, pages=16)
    keys = ["a", "b", "c", "d"]
    retired = {}
    for _ in range(2500):
        # Reuse a small set of request IDs so delayed callbacks hit live leases.
        rng.shuffle(keys)
        batch = [manager.try_reserve(key, rng.randint(1, 8)) for key in keys]
        manager.assert_invariants()
        rng.shuffle(batch)
        for lease in batch:
            key = lease.request_id
            if key in retired:
                assert not manager.abort(retired[key], after_write=True)
                assert not manager.pool.retire(retired[key].slot)
            action = rng.choice(("cancel", "preempt", "abort", "finish"))
            if action == "cancel":
                assert manager.abort(lease)
            else:
                manager.commit(lease)
                if action == "preempt":
                    assert manager.release(key)
                    replay = manager.try_reserve(key, lease.target_tokens)
                    assert replay.fresh and not manager.pool.retire(lease.slot)
                    manager.commit(replay)
                target = lease.target_tokens + rng.randint(1, 8)
                lease = manager.try_reserve(key, target)
                if action == "abort":
                    assert manager.abort(lease, after_write=True)
                else:
                    manager.commit(lease)
                    assert manager.positions[key] == target
                    assert manager.release(key)
            retired[key] = lease
            assert not manager.release(key)
            manager.assert_invariants()
        assert_drained(manager)
    assert manager.stats()["duplicate_releases"] == 10_000
