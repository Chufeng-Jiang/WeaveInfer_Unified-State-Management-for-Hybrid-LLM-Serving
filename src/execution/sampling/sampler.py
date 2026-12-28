"""Per-request RNG; greedy and temperature/top-k multinomial sampling."""

from __future__ import annotations

import torch


def sample(logits: torch.Tensor, temperature: float, top_k: int, generator: torch.Generator | None = None) -> int:
    if logits.ndim != 1:
        raise ValueError("Expected vocabulary logits [vocab]")
    if temperature < 0 or top_k < 0:
        raise ValueError("temperature and top_k must be >= 0")
    if temperature == 0.0:
        return int(logits.argmax().item())
    # Sampling on CPU with a separate per-request RNG keeps results stable
    # across scheduling strategies and batch positions (at a performance cost).
    x = logits.detach().to(device="cpu", dtype=torch.float32) / temperature
    if top_k > 0 and top_k < x.numel():
        vals, idxs = torch.topk(x, top_k)
        probs = torch.softmax(vals, dim=-1)
        return int(idxs[torch.multinomial(probs, 1, generator=generator)].item())
    probs = torch.softmax(x, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def batched_greedy(outputs, indices) -> dict[int, int]:
    """Read one small vector of greedy IDs instead of synchronizing per row.

    A projected or replayed matrix is returned as individual row views. Under
    inference_mode those views have no _base. Verify storage and layout before
    viewing them as one matrix, including when the active rows start at an
    offset or a selective projection left gaps in the *request* order.
    """
    selected = [(i, outputs[i]) for i in indices if outputs[i] is not None]
    if len(selected) < 2:
        return {}
    first = selected[0][1]
    if any(row.device != first.device for _, row in selected):
        return {}
    if any(row.ndim != 1 for _, row in selected):
        raise ValueError("Expected vocabulary logits [vocab]")
    width, start = first.numel(), first.storage_offset()
    storage = first.untyped_storage()
    if all(
        row.is_contiguous()
        and row.numel() == width
        and row.dtype == first.dtype
        and row.untyped_storage() is storage
        and row.storage_offset() == start + j * width
        and row.is_neg() == first.is_neg()
        for j, (_, row) in enumerate(selected)
    ):
        matrix = first.as_strided((len(selected), width), (width, 1))
        tokens = matrix.argmax(dim=1)
    else:
        # Never repack full vocabularies from unrelated allocations or
        # non-consecutive rows in a mixed greedy / stochastic batch.
        tokens = torch.stack([row.argmax() for _, row in selected])
    return dict(zip((i for i, _ in selected), tokens.tolist(), strict=True))
