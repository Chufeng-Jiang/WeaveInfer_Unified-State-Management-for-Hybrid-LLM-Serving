"""Cached decode prefix shared by the OLMo Hybrid and Nemotron-H executors."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from flexengine.inference.models.linear_state import paged_attention


@dataclass(frozen=True)
class SlotRows:
    ids: torch.Tensor
    active: torch.Tensor
    tables: torch.Tensor | None = None

    @classmethod
    def from_chunks(cls, chunks, states, cache, backend, activation):
        # gather_linear_states has checked the current slot generation, owner
        # and stream. Only previously initialized single tokens can use it.
        if (backend != "triton" or cache.device.type != "cuda" or cache.state_pool is None
                or not cache.batched_decode or not getattr(cache, "hybrid_kernels", False)
                or activation not in ("silu", "swish")):
            return None
        slots = []
        for chunk, state in zip(chunks, states, strict=True):
            if chunk.start <= 0 or len(chunk.input_ids) != 1 or not state.has_previous_state():
                break
            slots.append(state.slot.id)
        if not slots:
            return None
        if len({s.slot.id for s in states}) != len(states):
            raise ValueError("duplicate state slot in hybrid decode")
        ids = torch.tensor(slots, device=cache.device)
        return cls(ids, torch.ones(len(slots), device=cache.device, dtype=torch.bool))

    def record(self, cache, total):
        cache.hybrid_kernel_steps += 1
        if len(self.ids) > 1:
            cache.batched_decode_steps += 1
            if len(self.ids) < total:
                cache.mixed_decode_steps += 1


def slot_attention(q, k, v, chunks, cache, layer, positions, backend, rows):
    if rows is None or rows.tables is None:
        return paged_attention(q, k, v, chunks, cache, layer, positions, backend)
    from flexengine.inference.kernels.paged_attention import scatter_decode_kv, triton_paged_decode_batch

    # Captured padding can alias the first slot and KV page. Every device
    # write (including the KV scatter) must be guarded by the active mask.
    scatter_decode_kv(k, v, cache, layer, rows.tables, positions, rows.active)
    return triton_paged_decode_batch(q, cache, layer, rows.tables, positions, rows.active).flatten(1)
