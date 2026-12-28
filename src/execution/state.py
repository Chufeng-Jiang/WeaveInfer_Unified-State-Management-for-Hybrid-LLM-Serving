"""Per-engine execution resources and per-forward sampling metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from weaveinfer.execution.capabilities import ExecutionCapabilities

if TYPE_CHECKING:
    from weaveinfer.execution.graphs.chunk_graph import ChunkGraph

SamplingRows = tuple[int, ...] | None


@dataclass(slots=True)
class ExecutionState:
    """Mutable counters and captured graphs have the lifetime of one engine."""

    capabilities: ExecutionCapabilities = field(default_factory=ExecutionCapabilities)
    chunk_graphs: dict[int, ChunkGraph] = field(default_factory=dict)
    hybrid_kernel_steps: int = 0
    packed_prefill_steps: int = 0
    grouped_prefill_steps: int = 0
    projected_rows: int = 0
    skipped_rows: int = 0
    batched_decode_steps: int = 0
    mixed_decode_steps: int = 0

    @classmethod
    def from_config(cls, config, adapter):
        return cls(
            ExecutionCapabilities.resolve(
                config,
                adapter.config,
                cuda=torch.device(adapter.device).type == "cuda",
                hybrid=getattr(adapter, "hybrid", False),
                adapter_backend=getattr(adapter, "attention_backend", None),
            )
        )

    def stats(self) -> dict[str, int]:
        return {
            "hybrid_kernel_steps": self.hybrid_kernel_steps,
            "packed_prefill_steps": self.packed_prefill_steps,
            "grouped_prefill_steps": self.grouped_prefill_steps,
            "chunk_graph_replays": sum(graph.replays for graph in self.chunk_graphs.values()),
            "projected_rows": self.projected_rows,
            "skipped_rows": self.skipped_rows,
            "batched_decode_steps": self.batched_decode_steps,
            "mixed_decode_steps": self.mixed_decode_steps,
        }


@dataclass(frozen=True, slots=True)
class BatchExecution:
    """None selects all LM-head rows. An empty tuple skips projection entirely."""

    state: ExecutionState
    sampling_rows: SamplingRows = None
