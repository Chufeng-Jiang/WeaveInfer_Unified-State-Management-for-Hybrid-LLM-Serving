"""One transactional owner for paged KV and per-request linear state.

The worker holds the engine lock from planning until commit. Reservations
may be rolled back before execution. After an in-place write the only safe
abort is to invalidate the request and reconstruct from a trusted prefix.
"""
from __future__ import annotations

from dataclasses import dataclass

from flexengine.engine.kv_cache.allocator import CacheExhausted, PagedKVCache
from flexengine.engine.kv_cache.state_pool import Slot, StateLayout, StatePool
from flexengine.inference.models.linear_state import LinearState


class StateExhausted(CacheExhausted):
    """Waiting for state retirement cannot be fixed by evicting KV pages."""


@dataclass(frozen=True)
class Demand:
    pages: int
    active_slots: int
    snapshot_slots: int = 0
    copy_bytes: int = 0


@dataclass(frozen=True)
class Lease:
    request_id: str
    slot: Slot | None
    previous_blocks: int
    target_tokens: int
    fresh: bool


class HybridStateManager:
    def __init__(self, cache: PagedKVCache, model_config, *, capacity: int,
                 backend: str = "pool", snapshot_capacity: int = 0):
        if backend not in ("reference", "pool") or capacity < 1 or snapshot_capacity < 0:
            raise ValueError("invalid hybrid state configuration")
        if snapshot_capacity and backend != "pool":
            raise ValueError("Hybrid checkpoints require the pool backend")
        self.cache = cache
        self.config = model_config
        self.backend = backend
        self.capacity = capacity
        self.layout = StateLayout.from_config(model_config)
        self.bytes_per_slot = self.layout.bytes_per_slot(cache.dtype)
        self.pool = None
        if backend == "pool":
            self.pool = StatePool(self.layout, capacity + snapshot_capacity, cache.device, cache.dtype)
        cache.state_pool = self.pool
        self.slots: dict[str, Slot] = {}
        self.pending: dict[str, Lease] = {}
        self.positions: dict[str, int] = {}
        self.aborts = self.peak = self.duplicate_releases = 0

    def estimate(self, request_id, target_tokens):
        return Demand(self.cache.missing_blocks(request_id, target_tokens),
                      int(request_id not in self.cache.recurrent))

    def _open(self, key, snapshot=None, *, cold=None):
        if len(self.cache.recurrent) >= self.capacity:
            raise StateExhausted("active state capacity reached")
        if self.pool is None:
            from transformers import DynamicCache

            self.cache.recurrent[key] = DynamicCache(config=self.config)
        else:
            if not self.pool.free_slots:
                raise StateExhausted("state slots pending retirement")
            slot = (self.pool.acquire(key) if snapshot is None or cold is not None
                    else self.pool.clone(snapshot, key, snapshot=False))
            try:
                if cold is not None:
                    cold.restore(snapshot, slot)
                self.cache.recurrent[key] = LinearState(self.pool, slot, initialized=snapshot is not None)
            except Exception:
                self.pool.retire(slot)
                raise
            self.slots[key] = slot
        self.peak = max(self.peak, len(self.cache.recurrent))

    def restore(self, key, entry, *, cold=None):
        if self.pool is None or key in self.cache.tables or key in self.cache.recurrent:
            raise ValueError("restore requires a fresh pooled request")
        if entry.slot is None:
            if cold is None or entry.cold is None:
                raise ValueError("missing cold state")
            self._open(key, entry.cold, cold=cold)
        else:
            if not entry.slot.ready:
                raise StateExhausted("snapshot copy is not ready")
            self._open(key, entry.slot)
        try:
            self.cache.attach_prefix(key, entry.blocks)
        except Exception:
            self.release(key)
            raise
        self.positions[key] = len(entry.blocks) * self.cache.layout.block_size

    def try_reserve(self, request_id: str, target_tokens: int) -> Lease:
        if request_id in self.pending or target_tokens <= self.positions.get(request_id, 0):
            raise ValueError("duplicate lease or non-advancing state")
        demand = self.estimate(request_id, target_tokens)
        if demand.pages > self.cache.free_blocks:
            raise CacheExhausted("insufficient physical KV pages")
        previous = len(self.cache.tables.get(request_id, ()))
        if demand.active_slots:
            self._open(request_id)
        try:
            self.cache.reserve(request_id, target_tokens)
        except Exception:
            if demand.active_slots:
                self.release(request_id)
            elif request_id in self.cache.tables:
                self.cache.rollback_growth(request_id, previous)
            raise
        lease = Lease(request_id, self.slots.get(request_id), previous, target_tokens, bool(demand.active_slots))
        self.pending[request_id] = lease
        return lease

    def commit(self, lease: Lease):
        key = lease.request_id
        if self.pending.get(key) is not lease or self.slots.get(key) is not lease.slot:
            raise ValueError("stale lease")
        self.positions[key] = lease.target_tokens
        del self.pending[key]

    def abort(self, lease: Lease, *, after_write=False):
        key = lease.request_id
        if self.pending.get(key) is not lease:
            return False
        self.aborts += 1
        del self.pending[key]
        if after_write or lease.fresh:
            self.release(key)
        else:
            self.cache.rollback_growth(key, lease.previous_blocks)
        return True

    def release(self, request_id: str):
        if request_id not in self.cache.recurrent:
            self.duplicate_releases += 1
            return False
        self.pending.pop(request_id, None)
        self.positions.pop(request_id, None)
        slot = self.slots.pop(request_id, None)
        if slot is not None:
            self.pool.retire(slot)
        self.cache.free_request(request_id)
        return True

    def stats(self):
        active = len(self.cache.recurrent)
        result = self.pool.stats() if self.pool else {
            "capacity": self.capacity, "free": self.capacity - active,
            "active": active, "peak_active": self.peak, "snapshots": 0, "pending": 0,
            "bytes_per_slot": self.bytes_per_slot, "reserved_bytes": 0,
        }
        return {**result, "backend": self.backend, "kv_used_blocks": self.cache.used_blocks,
                "kv_reserved_bytes": self.cache.k.nbytes + self.cache.v.nbytes,
                "active_limit": self.capacity, "leases": len(self.pending), "aborts": self.aborts,
                "duplicate_releases": self.duplicate_releases}

    def assert_invariants(self):
        self.cache.assert_invariants()
        keys = set(self.cache.recurrent)
        assert set(self.cache.tables) == keys == set(self.positions) | set(self.pending)
        assert len(keys) <= self.capacity
        if self.pool:
            self.pool.assert_invariants()
            assert set(self.slots) == keys
            assert self.pool.stats()["active"] == len(keys)
            for key, slot in self.slots.items():
                assert slot.owner == key
                self.pool.validate(slot, check_stream=False)
