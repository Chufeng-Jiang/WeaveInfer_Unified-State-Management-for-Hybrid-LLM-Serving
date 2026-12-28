"""Step-based scheduling policy selection for a single engine worker."""
from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple


class _Load(NamedTuple):
    running: float
    waiting: float
    decodes: float
    kv_utilization: float
    hit_rate: float


class PolicyController:
    """Smooth ordinary load changes but react immediately to deadline risk.

    One update represents one scheduling decision, not one generated token.
    The thresholds are heuristic. Exit thresholds are lower than entry
    thresholds to avoid repeatedly switching on small variations in load.
    """

    def __init__(self, *, window_size: int = 8, min_dwell: int = 4):
        if window_size < 1 or min_dwell < 1:
            raise ValueError("window_size and min_dwell must be positive")
        self._samples: deque[_Load] = deque(maxlen=window_size)
        self._mean = _Load(0, 0, 0, 0, 0)
        self.min_dwell = min_dwell
        self.policy = self.candidate = "fcfs"
        self.reason = "initial"
        self.dwell_steps = self.switches = 0
        self.policy_steps = dict.fromkeys(("fcfs", "decode_first", "state_aware", "memory_aware", "slo_aware"), 0)
        self._fallback = False
        self._slack_ms = None

    def _choose(self, active: bool, slack_ms: float, itl_ms: float, compact: bool) -> tuple[str, str]:
        if self._fallback:
            return "decode_first", "cost_fallback"
        if not active:
            return "fcfs", "idle"

        # Slack is instantaneous. Averaging it can hide a single overdue request.
        urgent = 0.30 if self.policy == "slo_aware" else 0.10
        if slack_ms <= urgent * itl_ms:
            return "slo_aware", "deadline"

        load = self._mean
        if load.kv_utilization >= (0.70 if self.policy == "memory_aware" else 0.85):
            return "memory_aware", "kv_pressure"
        prefill = load.running - load.decodes + load.waiting
        if compact and load.waiting >= 0.5 and slack_ms >= itl_ms * 0.5:
            return "state_aware", "prefill_backlog"
        reuse = 0.25 if compact else 0.40
        if prefill > 0 and load.hit_rate >= (reuse * 0.625 if self.policy == "state_aware" else reuse):
            return "state_aware", "prefix_reuse"

        # Two concurrent decoders competing with prefill or a larger decode
        # batch justify prioritizing decode. A lone stream is not pressure.
        threshold = 2 if prefill >= 1 else 3
        if self.policy == "decode_first":
            threshold = max(1.5, threshold - 1)
        if load.decodes >= threshold:
            return "decode_first", "decode_pressure"
        return "fcfs", "light_load"

    def update(self, *, running: int, waiting: int, decodes: int, kv_utilization: float,
               hit_rate: float, min_slack_ms: float, itl_ms: float, fallback: bool, compact: bool = False) -> str:
        self._samples.append(_Load(running, waiting, decodes, kv_utilization, hit_rate))
        self._mean = _Load(*(sum(column) / len(self._samples) for column in zip(*self._samples)))
        self._fallback = fallback
        # No deadline is commonly represented by +inf. Keep traces strict JSON.
        self._slack_ms = min_slack_ms if math.isfinite(min_slack_ms) else None
        self.candidate, self.reason = self._choose(running + waiting > 0, min_slack_ms, itl_ms, compact)
        if self.candidate != self.policy:
            if fallback or self.candidate == "slo_aware" or self.dwell_steps >= self.min_dwell:
                self.policy = self.candidate
                self.switches += 1
                self.dwell_steps = 0
            else:
                self.reason = "min_dwell"
        self.dwell_steps += 1
        self.policy_steps[self.policy] += 1
        return self.policy

    def stats(self) -> dict:
        return {
            "policy": self.policy, "candidate": self.candidate, "reason": self.reason,
            "switches": self.switches, "policy_steps": self.policy_steps.copy(),
            "dwell_steps": self.dwell_steps, "min_dwell": self.min_dwell,
            "fallback": self._fallback, "min_slack_ms": self._slack_ms,
            "window": {"size": self._samples.maxlen, "samples": len(self._samples), **self._mean._asdict()},
        }
