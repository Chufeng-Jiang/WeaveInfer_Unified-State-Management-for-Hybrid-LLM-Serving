"""Describe a batch after page reservations but before changing request state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    request_id: str
    input_ids: list[int]
    start: int


@dataclass(frozen=True, slots=True)
class ExecutionBatch:
    chunks: list[Chunk]
    prefill_ids: frozenset[str]
    features: tuple[int, int, int, int]

    @classmethod
    def from_plan(cls, planned, running):
        new_tokens = sum(len(c.input_ids) for c in planned)
        prefill_ids = {c.request_id for c in planned if running[c.request_id].in_prefill}
        prefill_tokens = sum(len(c.input_ids) for c in planned if c.request_id in prefill_ids)
        features = (prefill_tokens, new_tokens - prefill_tokens, sum(c.start for c in planned), len(planned))
        return cls(planned, frozenset(prefill_ids), features)

    @property
    def new_tokens(self):
        return self.features[0] + self.features[1]
