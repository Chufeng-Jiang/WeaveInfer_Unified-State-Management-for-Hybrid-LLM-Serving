"""Deadline-bounded adaptive chunks and pressure-aware admission for one GPU."""
from __future__ import annotations

from collections import deque
from itertools import chain
from time import monotonic

from flexengine.execution.capabilities import QWEN_HYBRID, ExecutionCapabilities, packed_plan
from flexengine.scheduler.controller import PolicyController
from flexengine.scheduler.policies import Chunk, Scheduler


class StateAwareScheduler(Scheduler):
    def __init__(self, config, cost, cache, checkpoints, *, capabilities: ExecutionCapabilities):
        super().__init__("decode_first", config.max_num_batched_tokens, config.ttft_slo_ms,
                         config.itl_slo_ms, config.prefill_chunk_size)
        self.cost = cost
        self.cache = cache
        self.checkpoints = checkpoints
        # BF16 text weight bytes separate the smaller Qwen3.5 decoders
        # without relying on a repo name. Leave other families unchanged.
        family = getattr(cost, "family", None)
        qwen = family == QWEN_HYBRID
        self.packed, self.grouped = packed_plan(capabilities, family, config.max_model_len)
        self.compact = qwen and 0 < getattr(cost, "weights", 0) <= 12 * 2**30
        self.profile = ("compact" if self.compact else "large") if qwen else "default"
        self.prefill_reserve = (64 if self.compact else 32) if qwen else 0
        self.revisit_steps = 3 if self.compact else 5
        self.deferred_steps = self.reserved_steps = self.reserved_tokens = 0
        self.controller = None
        if config.scheduler_policy == "auto":
            self.controller = PolicyController(window_size=config.policy_window, min_dwell=config.policy_min_dwell)
        self.default_mode = "memory_aware" if config.scheduler_policy == "memory_aware" else "state_aware"
        self.mode = self.default_mode
        self.recent_hits = deque(maxlen=config.policy_window)
        self.iteration = 0
        self.last_prediction_ms = 0.0
        self.chunk_cap = self.prefill_chunk_size
        self.deadline_deferrals = 0
        self.fairness_steps = 0

    def stats(self):
        stats = self.controller.stats() if self.controller else {"policy": self.mode}
        return {**stats, "profile": self.profile, "prefill_reserve": self.prefill_reserve,
                "reserved_steps": self.reserved_steps, "reserved_tokens": self.reserved_tokens,
                "chunk_cap": self.chunk_cap, "deadline_deferrals": self.deadline_deferrals,
                "fairness_steps": self.fairness_steps}

    def record_admission(self, hit):
        self.recent_hits.append(hit)

    def begin_step(self, running, waiting):
        """Choose before admission so the queue and the batch see the same policy."""
        if not self.controller:
            self.mode = "decode_first" if self.cost.fallback else self.default_mode
            return
        now = monotonic()
        slack = min((self.slack(r, now) for r in chain(running, waiting)), default=float("inf"))
        self.mode = self.controller.update(
            running=len(running), waiting=len(waiting), decodes=sum(not r.in_prefill for r in running),
            kv_utilization=self.cache.used_blocks / self.cache.layout.num_blocks,
            hit_rate=sum(self.recent_hits) / max(len(self.recent_hits), 1),
            min_slack_ms=slack, itl_ms=self.itl_ms, fallback=self.cost.fallback,
            compact=self.compact,
        )

    def slack(self, request, now):
        if request.generated_ids:
            return self.itl_ms - (now - (request.last_token_at or request.arrived)) * 1000
        return self.ttft_ms - (now - request.arrived) * 1000

    def next_admission(self, waiting, running):
        # Continuous short arrivals can keep a large victim out of the
        # eligible set forever. Once overdue, let it reclaim enough pages,
        # then avoid filling its replay space until the next token is out.
        now = monotonic()
        if any(r.preemptions and self.slack(r, now) <= 0 for r in running):
            return None
        free = self.cache.free_blocks * self.cache.layout.block_size
        overdue = min((r for r in waiting if r.preemptions and self.slack(r, now) <= 0),
                      key=lambda r: r.arrived, default=None)
        if overdue is not None:
            return overdue if not running or free >= len(overdue.full_context) + 1 else None
        eligible = [r for r in waiting if not running or not r.preemptions or free >= len(r.full_context) + 1]
        return self.waiting_candidate(eligible) if eligible else None

    def _reuse(self, tokens):
        if not self.checkpoints:
            return 0, 0.0
        if hasattr(self.checkpoints, "estimate"):
            return self.checkpoints.estimate(tokens)
        hit = self.checkpoints.match(tokens)
        return hit, self.cost.restore_ms if hit else 0.0

    def waiting_candidate(self, waiting):
        now = monotonic()
        # Compact models can finish a queued short/hot prefill within one
        # mixed step. Prefer it during decode pressure, with bounded ageing.
        if self.cost.fallback or self.mode == "fcfs" or (self.mode == "decode_first" and not self.compact):
            return waiting[0]
        oldest = min(waiting, key=lambda r: r.arrived)
        if self.mode == "slo_aware":
            return min(waiting, key=lambda r: self.slack(r, now) - 10 * r.priority)
        # Reserve a chance for long prompts before the first-token deadline.
        if self.slack(oldest, now) <= self.ttft_ms * (0.75 if self.compact else 0.5):
            return oldest

        def rank(r):
            hit, restore_ms = self._reuse(r.prompt_ids)
            remaining = len(r.full_context) - hit
            work = self.cost.replay_ms(remaining, self.prefill_chunk_size)
            if hit:
                work += restore_ms
            score = self.slack(r, now) + work - 10 * r.priority
            if self.mode == "memory_aware":
                page = self.cache.layout.block_size
                return ((remaining + page - 1) // page, score)
            return (score,)

        return min(waiting, key=rank)

    def _cap(self, decode_count, deadline):
        """Apply an upper bound first. The batch P95 check can shrink it again."""
        cap = self.prefill_chunk_size
        if self.mode == "memory_aware":
            cap = min(cap, max(32, self.cache.free_blocks * self.cache.layout.block_size))
        if not decode_count:
            return cap
        slack = deadline / self.itl_ms
        if slack <= 0.25:
            return min(cap, 32)
        # With a packed mixer, completing a short suffix avoids a second
        # mixed step. Keep the deadline guard and all hard token/page caps.
        if self.packed and slack >= 0.75:
            return min(cap, 128 if decode_count >= 4 else 256)
        if slack <= 0.50 or decode_count >= 4:
            return min(cap, 64)
        # With sufficient ITL slack, avoid splitting a compact model's
        # prompt into two or three launches. _fit still checks the full P95.
        if slack < 0.75 or (decode_count >= 2 and not self.compact):
            return min(cap, 128)
        return min(cap, 256)

    def _fill_rank(self, req, now, remaining, size, must_progress):
        age = (now - req.arrived) * 1000
        urgent = age >= 0.5 * self.ttft_ms
        if self.mode == "memory_aware":
            added = self.cache.missing_blocks(req.request_id, req.cached_tokens + size)
            return (not must_progress, added, remaining, req.arrived)
        if self.mode == "slo_aware":
            return (not must_progress, self.slack(req, now) - 10 * req.priority, req.arrived)
        if self.mode == "decode_first":
            return (not must_progress, -req.priority, req.arrived)
        # Ageing protects a large prefill from a continuous stream of small ones.
        return (not must_progress, not urgent, -req.priority,
                req.arrived if urgent else self.slack(req, now) + self.cost.replay_ms(
                    remaining, self.prefill_chunk_size), req.arrived)

    def _fit(self, limit, prefill, decodes, context, batch, deadline, must_progress, group_length=None):
        if not decodes:
            return limit
        for size in sorted({limit, *(n for n in (32, 64, 128, 256) if n < limit)}, reverse=True):
            features = (prefill + size, decodes, context, batch)
            # Predictions based on sparse or neighboring bins need extra margin.
            if hasattr(self.cost, "estimate"):
                estimate = self.cost.estimate(*features)
                upper = estimate.p95_ms * (1 + 0.1 * (1 - estimate.confidence))
                # Native Qwen rows and new shape groups need extra margin
                # in poorly sampled bins. Matching neighbors share conv and
                # SDPA. The prior already includes their private state costs.
                shared = self.packed and (not self.grouped or size == group_length)
                if not shared and self.prefill_reserve and decodes >= 2 and batch - decodes > 2:
                    extra = self.cost.estimate(size, 0, 0, 1)
                    upper += (1 - estimate.confidence) * extra.p95_ms
            else:
                upper = self.cost.predict(*features)
            if upper <= deadline:
                return size
        if must_progress:
            return min(32, limit)
        return 0

    def plan(self, requests):
        self.iteration += 1
        if self.cost.fallback:
            self.deferred_steps = 0
            self.chunk_cap = self.prefill_chunk_size
            return super().plan(requests)
        now = monotonic()
        decodes = sorted((r for r in requests if not r.in_prefill), key=lambda r: self.slack(r, now))
        fills = sorted((r for r in requests if r.in_prefill), key=lambda r: r.arrived)
        if self.mode == "memory_aware":
            decodes.sort(key=lambda r: (self.slack(r, now) > 0,
                                        self.cache.missing_blocks(r.request_id, r.cached_tokens + 1),
                                        r.max_tokens - len(r.generated_ids)))
        budget = self.token_budget
        deadline = min((self.slack(r, now) for r in decodes), default=float("inf"))
        if not fills or not decodes:
            self.deferred_steps = 0
        # Reserve otherwise spare tokens for the oldest prefill when the
        # request is ageing or a previous P95 estimate repeatedly deferred it.
        # Never drop an active decoder to meet this soft target.
        reserve = 0
        if fills and decodes and self.prefill_reserve and deadline > 0.5 * self.itl_ms:
            aged = self.slack(fills[0], now) <= self.ttft_ms * (0.75 if self.compact else 0.5)
            if aged or self.deferred_steps >= self.revisit_steps:
                reserve = min(self.prefill_reserve, max(0, budget - len(decodes)))
        force = bool(fills) and (self.iteration % 8 == 0 or self.slack(fills[0], now) < 0)
        self.chunk_cap = self._cap(len(decodes), deadline)
        if self.mode == "fcfs" and not force and not (self.prefill_reserve and decodes and fills):
            # Low load: preserve admission order. Under tight deadlines the
            # controller bypasses its minimum dwell and selects SLO mode.
            return Scheduler("fcfs", budget, self.ttft_ms, self.itl_ms, self.chunk_cap).plan(requests)
        decodes = decodes[:max(0, budget - int(force))]
        plan = [Chunk(r.request_id, r.next_inputs(1), r.cached_tokens) for r in decodes]
        budget -= len(plan)
        context = sum(r.cached_tokens for r in decodes)
        free_pages = max(0, self.cache.free_blocks - sum(
            self.cache.missing_blocks(c.request_id, c.start + len(c.input_ids)) for c in plan
        ))
        prefill = 0
        while budget and fills:
            choices = []
            for r in fills[:16]:
                remaining = len(r.full_context) - r.cached_tokens
                limit = min(remaining, budget, self.chunk_cap)
                headroom = (self.cache.available_slots(r.request_id) - r.cached_tokens
                            + free_pages * self.cache.layout.block_size)
                if headroom > 0:
                    limit = min(limit, headroom)
                elif plan:
                    continue
                must_progress = (force or bool(reserve)) and r is fills[0]
                group_length = None
                if self.grouped and prefill and plan[-1].start == r.cached_tokens:
                    group_length = len(plan[-1].input_ids)
                n = self._fit(limit, prefill, len(decodes), context + r.cached_tokens, len(plan) + 1,
                              deadline, must_progress, group_length)
                if reserve and r is fills[0]:
                    # A large uncertain P95 must not stall every mixed step.
                    # Reserve at most one small chunk subject to KV headroom.
                    n = max(n, min(limit, reserve))
                if n:
                    choices.append((self._fill_rank(r, now, remaining, n, must_progress), r, n))
            if not choices:
                if decodes:
                    self.deadline_deferrals += 1
                break
            _, req, n = min(choices, key=lambda item: item[0])
            if reserve and req is fills[0]:
                self.reserved_steps += 1
                self.reserved_tokens += min(n, reserve)
            reserve = 0
            if force and req is fills[0]:
                self.fairness_steps += 1
            plan.append(Chunk(req.request_id, req.next_inputs(n), req.cached_tokens))
            free_pages = max(0, free_pages - self.cache.missing_blocks(
                req.request_id, req.cached_tokens + n
            ))
            budget -= n
            prefill += n
            context += req.cached_tokens
            fills.remove(req)
            force = False
        self.deferred_steps = self.deferred_steps + 1 if fills and not prefill else 0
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
            saved, restore_ms = self._reuse(r.prompt_ids)
            penalty = self.cost.replay_ms(max(0, r.cached_tokens - saved), self.prefill_chunk_size)
            if saved:
                penalty += restore_ms
            penalty += max(0, penalty - self.slack(r, now))
            candidates.append(((step - r.last_preempt_step < 2, r.priority, penalty / pages), r, pages))
        victims = []
        for _, request, count in sorted(candidates, key=lambda item: item[0]):
            victims.append(request)
            missing -= count
            if missing <= 0:
                return victims
        return []
