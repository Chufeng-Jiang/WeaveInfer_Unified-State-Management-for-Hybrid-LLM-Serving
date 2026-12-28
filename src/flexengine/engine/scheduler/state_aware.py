"""Bounded, deadline-aware planning with a per-architecture online cost profile."""
from __future__ import annotations

from time import monotonic

from flexengine.engine.scheduler.policies import Chunk, Scheduler


class StateAwareScheduler(Scheduler):
    def __init__(self, config, cost, cache, checkpoints):
        super().__init__("decode_first", config.max_num_batched_tokens, config.ttft_slo_ms,
                         config.itl_slo_ms, config.prefill_chunk_size)
        self.cost = cost
        self.cache = cache
        self.checkpoints = checkpoints
        self.iteration = 0
        self.last_prediction_ms = 0.0

    def slack(self, request, now):
        if request.generated_ids:
            return self.itl_ms - (now - request.last_token_at) * 1000
        return self.ttft_ms - (now - request.arrived) * 1000

    def waiting_candidate(self, waiting):
        now = monotonic()
        if self.cost.fallback or self.slack(waiting[0], now) <= 0:
            return waiting[0]

        def rank(r):
            hit = self.checkpoints.match(r.prompt_ids) if self.checkpoints else 0
            work = self.cost.replay_ms(len(r.full_context) - hit, self.prefill_chunk_size)
            if hit:
                work += self.cost.restore_ms
            return self.slack(r, now) + work - 10 * r.priority

        return min(waiting, key=rank)

    def plan(self, requests):
        self.iteration += 1
        if self.cost.fallback:
            return super().plan(requests)
        now = monotonic()
        decodes = sorted((r for r in requests if not r.in_prefill), key=lambda r: self.slack(r, now))
        fills = sorted((r for r in requests if r.in_prefill), key=lambda r: r.arrived)
        budget = self.token_budget
        # Bound starvation even when there is always a full batch of decodes.
        force = bool(fills) and (self.iteration % 8 == 0 or self.slack(fills[0], now) < 0)
        decodes = decodes[:max(0, budget - int(force))]
        plan = [Chunk(r.request_id, r.next_inputs(1), r.cached_tokens) for r in decodes]
        budget -= len(plan)
        context = sum(r.cached_tokens for r in decodes)
        deadline = min((self.slack(r, now) for r in decodes), default=float("inf"))
        free_pages = max(0, self.cache.free_blocks - sum(
            self.cache.missing_blocks(c.request_id, c.start + len(c.input_ids)) for c in plan
        ))
        prefill = 0
        while budget and fills:
            choices = []
            for r in fills[:16]:
                remaining = len(r.full_context) - r.cached_tokens
                limit = min(remaining, budget, self.prefill_chunk_size)
                rid = r.request_id
                # Shrink rather than evict an active peer for a large prefill.
                headroom = (self.cache.available_slots(rid) - r.cached_tokens
                            + free_pages * self.cache.layout.block_size)
                if headroom > 0:
                    limit = min(limit, headroom)
                elif plan:
                    continue
                for size in sorted({limit, *(n for n in (32, 64, 128, 256) if n < limit)}, reverse=True):
                    predicted = self.cost.predict(prefill + size, len(decodes), context + r.cached_tokens,
                                                  len(plan) + 1)
                    must_progress = force and r is fills[0]
                    if predicted > deadline and decodes and not must_progress:
                        continue
                    slack = self.slack(r, now)
                    rank = (not must_progress, slack >= predicted, -r.priority, size < remaining,
                            slack + self.cost.replay_ms(remaining, self.prefill_chunk_size), r.arrived)
                    choices.append((rank, r, size))
                    break
            if not choices:
                break
            _, req, n = min(choices, key=lambda item: item[0])
            plan.append(Chunk(req.request_id, req.next_inputs(n), req.cached_tokens))
            free_pages = max(0, free_pages - self.cache.missing_blocks(
                req.request_id, req.cached_tokens + n
            ))
            budget -= n
            prefill += n
            context += req.cached_tokens
            fills.remove(req)
            force = False
        self.last_prediction_ms = self.cost.predict(prefill, len(decodes), context, len(plan))
        return plan

    def victims(self, requests, missing, step):
        """Select a sufficient set by estimated recovery penalty per reclaimable page."""
        now = monotonic()
        if missing <= 0:
            return []
        candidates = []
        for r in requests:
            pages = sum(self.cache.refs[b] - self.cache.retained_refs[b] == 1
                        for b in self.cache.tables.get(r.request_id, ()))
            if not pages:
                continue
            saved = self.checkpoints.match(r.prompt_ids) if self.checkpoints else 0
            penalty = self.cost.replay_ms(max(0, r.cached_tokens - saved), self.prefill_chunk_size)
            if saved:
                penalty += self.cost.restore_ms
            penalty += max(0, penalty - self.slack(r, now))
            candidates.append(((step - r.last_preempt_step < 2, r.priority, penalty / pages), r, pages))
        victims = []
        for _, request, count in sorted(candidates, key=lambda item: item[0]):
            victims.append(request)
            missing -= count
            if missing <= 0:
                return victims
        return []
