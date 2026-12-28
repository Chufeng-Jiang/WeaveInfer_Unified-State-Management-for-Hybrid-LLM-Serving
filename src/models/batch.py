"""Shared input layout for the text adapters and the slot-based decoders."""
from __future__ import annotations

from itertools import accumulate

import torch

from flexengine.execution.state import BatchExecution
from flexengine.models.linear_state import gather_linear_states
from flexengine.models.projection import project_rows
from flexengine.models.slot_rows import SlotRows


def batch_inputs(chunks, device):
    """Flatten requests without losing each request's position origin."""
    lengths = [len(c.input_ids) for c in chunks]
    if not lengths or min(lengths) < 1:
        raise ValueError("empty forward chunks")
    ids = torch.tensor([t for c in chunks for t in c.input_ids], device=device, dtype=torch.long)
    positions = torch.tensor(
        [i for c in chunks for i in range(c.start, c.start + len(c.input_ids))],
        device=device, dtype=torch.long,
    )
    return lengths, ids, positions


def last_indices(lengths, device):
    return torch.tensor([n - 1 for n in accumulate(lengths)], device=device, dtype=torch.long)


class SlotAdapter:
    """OLMo and Nemotron share dispatch and output layout, with distinct layer math."""

    hybrid = True

    @torch.inference_mode()
    def forward(self, chunks, cache, batch: BatchExecution) -> list[torch.Tensor | None]:
        lengths, ids, positions = batch_inputs(chunks, self.device)
        states = gather_linear_states(self.config, chunks, cache)
        rows = SlotRows.from_chunks(chunks, states, cache, batch.state.capabilities)
        x = self._layers(ids, positions, cache, rows, chunks, lengths, states)
        if rows:
            rows.record(batch.state, len(chunks))
        return project_rows(x, last_indices(lengths, self.device), self.final_norm, self.model.lm_head, batch)

    @torch.inference_mode()
    def decode_slots(self, input_ids, positions, block_tables, slot_ids, active_mask, cache):
        rows = SlotRows(slot_ids, active_mask.bool(), block_tables)
        hidden = self._layers(input_ids, positions, cache, rows)
        return self.model.lm_head(self.final_norm(hidden))
