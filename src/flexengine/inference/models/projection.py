"""Keep executor outputs aligned even when intermediate rows skip the head."""
from __future__ import annotations

import torch


def project_rows(hidden, ends, norm, lm_head, cache):
    """Project only sampling rows, leaving None at prefill/replay positions."""
    count = len(ends)
    rows = getattr(cache, "sampling_rows", None)
    if rows is None:
        rows = range(count)
    else:
        if any(i < 0 or i >= count or (j and rows[j - 1] >= i) for j, i in enumerate(rows)):
            raise ValueError("invalid sampling row order")
    if hasattr(cache, "projected_rows"):
        cache.projected_rows += len(rows)
        cache.skipped_rows += count - len(rows)
    if not rows:
        return [None] * count
    if len(rows) != count:
        ends = ends.index_select(0, torch.tensor(rows, device=ends.device, dtype=torch.long))
    logits = lm_head(norm(hidden.index_select(0, ends)))
    outputs = [None] * count
    for index, row in enumerate(rows):
        outputs[row] = logits[index]
    return outputs
