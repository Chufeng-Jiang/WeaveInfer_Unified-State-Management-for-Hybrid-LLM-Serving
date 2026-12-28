"""Keep executor outputs aligned even when intermediate rows skip the head."""
from __future__ import annotations

import torch

from flexengine.execution.state import BatchExecution


def project_rows(hidden, ends, norm, lm_head, batch: BatchExecution):
    """Project only sampling rows, leaving None at prefill/replay positions."""
    count = len(ends)
    rows = batch.sampling_rows
    if rows is None:
        rows = range(count)
    else:
        if any(i < 0 or i >= count or (j and rows[j - 1] >= i) for j, i in enumerate(rows)):
            raise ValueError("invalid sampling row order")
    batch.state.projected_rows += len(rows)
    batch.state.skipped_rows += count - len(rows)
    if not rows:
        return [None] * count
    if len(rows) != count:
        ends = ends.index_select(0, torch.tensor(rows, device=ends.device, dtype=torch.long))
    logits = lm_head(norm(hidden.index_select(0, ends)))
    outputs = [None] * count
    for index, row in enumerate(rows):
        outputs[row] = logits[index]
    return outputs
