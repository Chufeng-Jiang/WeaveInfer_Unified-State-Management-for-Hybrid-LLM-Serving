"""Aligned, immutable pairs of KV page references and hybrid state copies.

One index per engine / model revision. No global prefix sharing. Only exact
token matches qualify, and the last prompt token is always recomputed.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from time import perf_counter

import torch

from flexengine.engine.kv_cache.allocator import CacheExhausted
from flexengine.engine.kv_cache.cold import ColdSnapshot, ColdStore
from flexengine.engine.kv_cache.radix import RadixTree, eviction_group, utility
from flexengine.engine.kv_cache.state_pool import Slot


@dataclass
class Checkpoint:
    blocks: tuple[int, ...]
    slot: Slot | None
    value: float
    last_use: float = field(default_factory=perf_counter)
    frequency: float = 1.0
    hits: int = 0
    cold: ColdSnapshot | None = None


class Checkpoints:
    def __init__(self, manager, cost, config):
        self.manager = manager
        self.pool = manager.pool
        self.cache = manager.cache
        self.cost = cost
        self.policy = config.checkpoint_policy
        self.hot_limit = min(config.checkpoint_slots, config.prefix_cache_max_entries)
        self.limit = min(self.hot_limit + config.cold_slots, config.prefix_cache_max_entries)
        capacity = self.limit - self.hot_limit
        self.cold = ColdStore(self.pool, capacity, config.cold_dtype) if capacity else None
        self.lookahead = config.cold_prefetch
        self.predictions = set()
        self.cold_hits = 0
        self.interval = config.checkpoint_interval
        self.chunk = config.prefill_chunk_size
        self.block_size = self.cache.layout.block_size
        if self.interval % self.block_size:
            raise ValueError("checkpoint interval must be a multiple of the KV page size")
        self.radix = RadixTree(self.block_size)
        self.entries = OrderedDict()
        self.history = OrderedDict()
        self.recent = OrderedDict()
        self.hits = self.evictions = self.saved = self.insertions = self.skipped = self.deadline_skips = 0
        self.copied_bytes = 0
        self.timings = deque()
        self.restore_spike_pending = False
        self.restore_spike_deferrals = 0
        self.half_life_s = 60.0

    def _restore_ms(self, entry):
        if entry.slot is not None:
            return self.cost.restore_ms
        if self.cold.ready(entry.cold):
            return self.cold.stats()["unpack_ms"] or self.cost.restore_ms
        return self.cold.restore_ms

    def _lookup(self, tokens):
        for key, entry in self.radix.matches(tokens):
            if entry.slot is not None and not entry.slot.ready:
                continue
            if self.policy == "adaptive" and self.cost.replay_ms(len(key), self.chunk) <= self._restore_ms(entry):
                continue
            return key, entry
        return (), None

    def match(self, tokens):
        return len(self._lookup(tokens)[0])

    def estimate(self, tokens):
        key, entry = self._lookup(tokens)
        return len(key), self._restore_ms(entry) if entry else 0.0

    def prefetch(self, waiting):
        """Look ahead only for cold prefixes of queued requests, bounded by staging."""
        if not self.cold or not self.lookahead:
            return
        wanted = {}
        for req in waiting:
            _, entry = self._lookup(req.prompt_ids)
            if entry is not None and entry.cold is not None:
                wanted[entry.cold] = None
            if len(wanted) == min(2, self.cold.capacity):
                break
        for handle in self.predictions - wanted.keys():
            self.cold.cancel_prefetch(handle)
        for handle in wanted:
            self.cold.prefetch(handle)
        self.predictions = set(wanted)

    def restore(self, req):
        key, entry = self._lookup(req.prompt_ids)
        if not entry:
            return 0
        started = self._start_copy() if entry.slot is not None else None
        try:
            self.manager.restore(req.request_id, entry, cold=self.cold)
        except CacheExhausted:
            return 0
        if started:
            self._observe("restore_ms", started)
        else:
            self.cold_hits += 1
            self.predictions.discard(entry.cold)
        self.entries.move_to_end(key)
        entry.last_use = perf_counter()
        entry.hits += 1
        self.hits += 1
        self.saved += len(key)
        return len(key)

    def _score(self, key, slack_ms=float("inf")):
        entry = self.entries[key]
        parent = self.match(key)
        return utility(
            reuse=1 - 1 / (entry.frequency + entry.hits),
            replay_ms=self.cost.replay_ms(len(key) - parent, self.chunk),
            restore_ms=self._restore_ms(entry),
            save_ms=self.cost.save_ms if entry.slot else self.cold.save_ms,
            blocks=entry.blocks, retained_refs=self.cache.retained_refs,
            page_bytes=self.block_size * self.cost.kv_per_token,
            state_bytes=self.pool.bytes_per_slot if entry.slot else 0,
            age_s=perf_counter() - entry.last_use, half_life_s=self.half_life_s, slack_ms=slack_ms,
        )

    def _victim(self, hot, slack_ms):
        keys = (k for k, e in self.entries.items() if (e.slot is not None) == hot)
        if self.policy == "fixed":
            return next(keys)
        return min(keys, key=lambda k: self._score(k, slack_ms))

    def _make_room(self, value, slack_ms):
        hot = len(self.entries) - (self.cold.capacity - self.cold.free_slots if self.cold else 0)
        if hot < self.hot_limit:
            if len(self.entries) >= self.limit:
                self._remove(self._victim(False, slack_ms))
            return True
        victim = self._victim(True, slack_ms)
        if self.policy == "adaptive" and self._score(victim, slack_ms) > value:
            return False
        if not self.cold or self.limit <= self.hot_limit:
            self._remove(victim)
            return True
        if self.policy == "adaptive" and self.cost.save_ms + self.cold.save_ms >= slack_ms:
            self.deadline_skips += 1
            return False
        if len(self.entries) >= self.limit or not self.cold.free_slots:
            self._remove(self._victim(False, slack_ms))
        entry = self.entries[victim]
        handle = self.cold.offload(entry.slot)
        if handle is None:
            return False
        # The cold copy and all retained pages still refer to the exact same
        # immutable token boundary. New writes must wait for the D2H read.
        self.pool.recycle_snapshot(entry.slot)
        entry.slot, entry.cold = None, handle
        return True

    def _decay(self, previous, now):
        return 2 ** ((previous - now) / self.half_life_s)

    def _start_copy(self):
        start = None
        if self.cache.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        return perf_counter(), start

    def _update_cost(self, field, ms):
        prior = getattr(self.cost, field)
        if field == "restore_ms" and self.policy == "adaptive":
            # A single host stall can otherwise lift the EWMA above replay
            # cost, suppressing every future sample of this same hot prefix.
            # Confirm extreme spikes on the next restore. Ordinary samples
            # and sustained slow copies still update the estimator normally.
            spike = ms > max(4., 8 * prior)
            defer = spike and not self.restore_spike_pending
            self.restore_spike_pending = spike
            if defer:
                self.restore_spike_deferrals += 1
                return
        setattr(self.cost, field, 0.8 * prior + 0.2 * ms)

    def _observe(self, field, started):
        host_start, start = started
        host_ms = (perf_counter() - host_start) * 1000
        if start is None:
            self._update_cost(field, host_ms)
        else:
            # Query completed copies only. Waiting here would stall decoding.
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.timings.append((field, start, end, host_ms))
            self._poll()
        self.copied_bytes += self.pool.bytes_per_slot

    def _poll(self):
        while self.timings and self.timings[0][2].query():
            field, start, end, host_ms = self.timings.popleft()
            self._update_cost(field, max(host_ms, start.elapsed_time(end)))

    def notice(self, req):
        """Find one repeated branch boundary without splitting every prefill.

        Consecutive prompts with the same first interval can diverge inside
        a large chunk. Keep bounded hints, never use them for actual reuse.
        """
        req.checkpoint_target = 0
        if not self.cold or self.policy != "adaptive" or len(req.prompt_ids) <= self.interval:
            return
        tokens = tuple(req.prompt_ids)
        key = tokens[:self.interval]
        previous = self.recent.pop(key, ())
        self.recent[key] = tokens
        if len(self.recent) > max(16, self.limit * 2):
            self.recent.popitem(last=False)
        if not previous:
            return
        n = self.interval
        while n < min(len(tokens) - 1, len(previous)) and tokens[n] == previous[n]:
            n += 1
        n -= n % self.block_size
        if n > req.cached_tokens and tokens[:n] not in self.entries:
            req.checkpoint_target = n

    def boundary(self, req, start, length):
        """Fixed intervals or a single observed branch in tiered adaptive mode."""
        if start < req.checkpoint_target < start + length:
            return req.checkpoint_target - start
        if self.policy == "fixed" and start < len(req.prompt_ids):
            return min(length, self.interval - start % self.interval)
        return length

    def capture(self, req, slack_ms=float("inf")):
        n = req.cached_tokens
        if (n < self.interval or n > len(req.prompt_ids) or n % self.block_size
                or (self.policy == "fixed" and n % self.interval)):
            return
        key = tuple(req.prompt_ids[:n])
        if key in self.entries:
            return
        self._poll()
        now = perf_counter()
        count, previous = self.history.pop(key, (0, now))
        frequency = 1 + count * self._decay(previous, now)
        self.history[key] = (frequency, now)
        if len(self.history) > max(128, self.limit * 8):
            self.history.popitem(last=False)
        blocks = tuple(self.cache.tables[req.request_id][:n // self.block_size])
        value = 0.0
        if self.policy == "adaptive":
            value = utility(
                reuse=1 - 1 / frequency,
                replay_ms=self.cost.replay_ms(n - self.match(key), self.chunk),
                restore_ms=self.cost.restore_ms, save_ms=self.cost.save_ms,
                blocks=blocks, retained_refs=self.cache.retained_refs, incoming=True,
                page_bytes=self.block_size * self.cost.kv_per_token,
                state_bytes=self.pool.bytes_per_slot, slack_ms=slack_ms,
            )
            if value <= 0 or self.cost.save_ms >= slack_ms:
                self.skipped += 1
                self.deadline_skips += int(self.cost.save_ms >= slack_ms)
                return
        if not self._make_room(value, slack_ms) or not self.pool.free_slots:
            self.skipped += 1
            return
        started = self._start_copy()
        slot = self.pool.clone(self.manager.slots[req.request_id], "checkpoint")
        retained = []
        try:
            for block in blocks:
                self.cache.retain_block(block)
                retained.append(block)
            entry = Checkpoint(blocks, slot, value, now, frequency=frequency)
            self.radix.insert(key, entry)
            self.entries[key] = entry
        except Exception:
            for block in reversed(retained):
                self.cache.release_block(block)
            self.pool.retire(slot)
            raise
        self.insertions += 1
        self._observe("save_ms", started)

    def _remove(self, key):
        entry = self.entries.pop(key)
        self.radix.remove(key)
        for block in entry.blocks:
            self.cache.release_block(block)
        if entry.slot is not None:
            self.pool.retire(entry.slot)
        else:
            self.predictions.discard(entry.cold)
            self.cold.drop(entry.cold)
        self.evictions += 1

    def evict_for_capacity(self, required_free):
        before = self.evictions
        while self.cache.free_blocks < required_free:
            group = eviction_group(self.entries, self.cache.refs, self.cache.retained_refs, self._score,
                                   needed=required_free - self.cache.free_blocks)
            if not group:
                break
            for key in group:
                self._remove(key)
        return self.evictions - before

    def clear(self):
        for key in list(self.entries):
            self._remove(key)
        if self.cold:
            self.cold.clear()
        self.recent.clear()
        self.history.clear()
        self.timings.clear()
        self.restore_spike_pending = False

    @property
    def shared_blocks(self):
        return sum(n > 0 for n in self.cache.retained_refs)

    def stats(self):
        return {"policy": self.policy, "entries": len(self.entries), "hits": self.hits,
                "insertions": self.insertions, "saved_tokens": self.saved, "evictions": self.evictions,
                "skipped": self.skipped, "deadline_skips": self.deadline_skips,
                "copied_bytes": self.copied_bytes, "radix": self.radix.stats(),
                "restore_spike_deferrals": self.restore_spike_deferrals,
                "hot_entries": len(self.entries) - (self.cold.capacity - self.cold.free_slots if self.cold else 0),
                "cold_hits": self.cold_hits, "cold": self.cold.stats() if self.cold else None}
