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
from flexengine.engine.kv_cache.state_pool import Slot


@dataclass
class Checkpoint:
    blocks: tuple[int, ...]
    slot: Slot
    value: float
    last_use: float = field(default_factory=perf_counter)


class Checkpoints:
    def __init__(self, manager, cost, config):
        self.manager = manager
        self.pool = manager.pool
        self.cache = manager.cache
        self.cost = cost
        self.policy = config.checkpoint_policy
        self.limit = min(config.checkpoint_slots, config.prefix_cache_max_entries)
        self.interval = config.checkpoint_interval
        self.chunk = config.prefill_chunk_size
        self.block_size = self.cache.layout.block_size
        if self.interval % self.block_size:
            raise ValueError("checkpoint interval must be a multiple of the KV page size")
        self.entries = OrderedDict()
        self.history = OrderedDict()
        self.hits = self.evictions = self.saved = self.insertions = self.skipped = self.deadline_skips = 0
        self.copied_bytes = 0
        self.timings = deque()
        self.half_life_s = 60.0

    def match(self, tokens):
        best = 0
        for prefix, entry in self.entries.items():
            n = len(prefix)
            if best < n < len(tokens) and entry.slot.ready and prefix == tuple(tokens[:n]):
                best = n
        return best

    def restore(self, req):
        n = self.match(req.prompt_ids)
        if not n:
            return 0
        if self.policy == "adaptive" and self.cost.replay_ms(n, self.chunk) <= self.cost.restore_ms:
            return 0
        key = tuple(req.prompt_ids[:n])
        started = self._start_copy()
        try:
            self.manager.restore(req.request_id, self.entries[key])
        except CacheExhausted:
            return 0
        self._observe("restore_ms", started)
        self.entries.move_to_end(key)
        self.entries[key].last_use = perf_counter()
        self.hits += 1
        self.saved += n
        return n

    def _decay(self, previous, now):
        return 2 ** ((previous - now) / self.half_life_s)

    def _start_copy(self):
        start = None
        if self.cache.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        return perf_counter(), start

    def _update_cost(self, field, ms):
        setattr(self.cost, field, 0.8 * getattr(self.cost, field) + 0.2 * ms)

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

    def boundary(self, req, start, length):
        """Only fixed checkpoints deliberately split an existing chunk."""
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
            # Wait for a repeated boundary. Estimate the gain relative to
            # the nearest existing shorter snapshot, not a full recompute.
            extra = n - self.match(key)
            gain = (frequency - 1) * (self.cost.replay_ms(extra, self.chunk) - self.cost.restore_ms)
            fresh_pages = sum(self.cache.retained_refs[b] == 0 for b in blocks)
            physical = self.pool.bytes_per_slot + fresh_pages * self.block_size * self.cost.kv_per_token
            value = (gain - self.cost.save_ms) / physical
            if value <= 0 or self.cost.save_ms >= slack_ms:
                self.skipped += 1
                self.deadline_skips += int(self.cost.save_ms >= slack_ms)
                return
        if len(self.entries) >= self.limit:
            victim = next(iter(self.entries))
            if self.policy == "adaptive":
                def utility(k):
                    entry = self.entries[k]
                    return entry.value * self._decay(entry.last_use, now)

                victim = min(self.entries, key=utility)
                if utility(victim) > value:
                    self.skipped += 1
                    return
            self._remove(victim)
        if not self.pool.free_slots:
            self.skipped += 1
            return
        started = self._start_copy()
        slot = self.pool.clone(self.manager.slots[req.request_id], "checkpoint")
        retained = []
        try:
            for block in blocks:
                self.cache.retain_block(block)
                retained.append(block)
            self.entries[key] = Checkpoint(blocks, slot, value, now)
        except Exception:
            for block in reversed(retained):
                self.cache.release_block(block)
            self.pool.retire(slot)
            raise
        self.insertions += 1
        self._observe("save_ms", started)

    def _remove(self, key):
        entry = self.entries.pop(key)
        for block in entry.blocks:
            self.cache.release_block(block)
        self.pool.retire(entry.slot)
        self.evictions += 1

    def evict_for_capacity(self, required_free):
        before = self.evictions
        for key in list(self.entries):
            if self.cache.free_blocks >= required_free:
                break
            if any(self.cache.refs[b] == self.cache.retained_refs[b] for b in self.entries[key].blocks):
                self._remove(key)
        return self.evictions - before

    def clear(self):
        for key in list(self.entries):
            self._remove(key)
        self.history.clear()
        self.timings.clear()

    @property
    def shared_blocks(self):
        return sum(n > 0 for n in self.cache.retained_refs)

    def stats(self):
        return {"policy": self.policy, "entries": len(self.entries), "hits": self.hits,
                "insertions": self.insertions, "saved_tokens": self.saved, "evictions": self.evictions,
                "skipped": self.skipped, "deadline_skips": self.deadline_skips,
                "copied_bytes": self.copied_bytes}
