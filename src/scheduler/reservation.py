"""Reserve only runnable chunks. Lease commit is owned by Engine.step()."""

from __future__ import annotations

from flexengine.memory.allocator import CacheExhausted
from flexengine.memory.hybrid import StateExhausted
from flexengine.scheduler.policies import Chunk
from flexengine.scheduler.state_aware import StateAwareScheduler


class BatchPlanner:
    def __init__(self, resources, scheduler, metrics):
        self.cache = resources.cache
        self.cost = resources.cost
        self.prefix_index = resources.prefix_index
        self.hybrid_state = resources.hybrid_state
        self.checkpoints = resources.checkpoints
        self.scheduler = scheduler
        self.metrics = metrics

    def _reserve_kv(self, request_id: str, target: int):
        if self.prefix_index is not None:
            needed = self.cache.missing_blocks(request_id, target)
            if needed > self.cache.free_blocks:
                evicted = self.prefix_index.evict_for_capacity(needed)
                if evicted and self.metrics.registry is not None:
                    self.metrics.prefix_evictions.inc(evicted)
        if self.hybrid_state:
            return self.hybrid_state.try_reserve(request_id, target)
        self.cache.reserve(request_id, target)
        return None

    def reserve(self, proposed, leases, running, step_index, preempt):
        planned = []
        selected = set()
        for chunk in proposed:
            key = chunk.request_id
            req = running.get(key)
            if req is None:
                continue
            if self.checkpoints:
                limit = self.checkpoints.boundary(req, chunk.start, len(chunk.input_ids))
                chunk = Chunk(key, chunk.input_ids[:limit], chunk.start)
            target = chunk.start + len(chunk.input_ids)
            try:
                lease = self._reserve_kv(key, target)
            except StateExhausted:
                continue  # slot retirement is event-driven, evicting KV won't help
            except CacheExhausted:
                peers = [
                    r for k, r in running.items() if k != key and k not in selected and self.cache.tables.get(k)
                ]
                if not peers:
                    continue
                if isinstance(self.scheduler, StateAwareScheduler) and not self.cost.fallback:
                    missing = self.cache.missing_blocks(key, target) - self.cache.free_blocks
                    victims = self.scheduler.victims(peers, missing, step_index)
                    # A group may jointly hold pages, with no individual owner.
                    # If nobody can run, drain the peers and let one request progress.
                    if not victims and not planned:
                        victims = peers
                else:
                    victims = [min(peers, key=lambda r: (r.priority, -r.cached_tokens))]
                if not victims:
                    continue
                # A shared page becomes reclaimable only after its last live
                # owner leaves. Do not readmit the first victim before the
                # blocked head has had a chance to make forward progress.
                for victim in victims:
                    preempt(victim)
                remaining = [r for r in peers if r.request_id in running]
                while True:
                    try:
                        lease = self._reserve_kv(key, target)
                    except StateExhausted:
                        break
                    except CacheExhausted:
                        if planned or not remaining:
                            break
                        victim = min(remaining, key=lambda r: (r.priority, -r.cached_tokens))
                        remaining.remove(victim)
                        preempt(victim)
                    else:
                        if lease is not None:
                            leases.append(lease)
                        planned.append(chunk)
                        selected.add(key)
                        break
                continue
            if lease is not None:
                leases.append(lease)
            planned.append(chunk)
            selected.add(key)
        return planned
