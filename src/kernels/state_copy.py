"""One launch for all convolution and FP32 recurrent pages in a snapshot batch."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["src_id", "dst_id"])
def _copy_pairs(
    CONV, RECURRENT, PAIRS, src_id, dst_id,
    NC: tl.constexpr, NR: tl.constexpr, CONV_BLOCKS: tl.constexpr, BLOCK: tl.constexpr,
):
    # Pass single IDs as launch parameters to avoid a metadata upload for
    # the common one-request case. Larger batches share a compact device map.
    if PAIRS is not None:
        pair = tl.program_id(1) * 2
        source = tl.load(PAIRS + pair).to(tl.int64)
        target = tl.load(PAIRS + pair + 1).to(tl.int64)
    else:
        source = src_id.to(tl.int64)
        target = dst_id.to(tl.int64)
    block = tl.program_id(0)
    if block < CONV_BLOCKS:
        offsets = block * BLOCK + tl.arange(0, BLOCK)
        data = tl.load(CONV + source * NC + offsets, offsets < NC, 0.)
        tl.store(CONV + target * NC + offsets, data, offsets < NC)
    else:
        offsets = (block - CONV_BLOCKS) * BLOCK + tl.arange(0, BLOCK)
        rec = tl.load(RECURRENT + source * NR + offsets, offsets < NR, 0.)
        tl.store(RECURRENT + target * NR + offsets, rec, offsets < NR)


def _copy_plan(conv, recurrent):
    nc, nr = conv.stride(0), recurrent.stride(0)
    block = 1024
    nconv = triton.cdiv(nc, block)
    return nconv + triton.cdiv(nr, block), (nc, nr, nconv, block)


def warmup_slot_copy(conv, recurrent):
    """Compile without launching. Both IDs are runtime parameters, even for slot zero."""
    programs, args = _copy_plan(conv, recurrent)
    with torch.cuda.device(conv.device):
        _copy_pairs.warmup(conv, recurrent, None, 0, 0, *args, grid=(programs, 1), num_warps=4)
        if conv.shape[0] >= 3:  # One source, two or more independent destinations.
            _copy_pairs.warmup(conv, recurrent, torch.int32, 0, 0, *args, grid=(programs, 2), num_warps=4)


def copy_slot_pairs(conv, recurrent, pairs):
    """Copy disjoint slots on the caller's stream. Repeated sources are allowed."""
    if not pairs:
        return
    capacity = conv.shape[0]
    if (not conv.is_cuda or conv.device != recurrent.device or recurrent.shape[0] != capacity
            or not conv.is_contiguous() or not recurrent.is_contiguous()):
        raise ValueError("expected contiguous state pools on one CUDA device")
    targets = {dst for _, dst in pairs}
    if len(targets) != len(pairs) or any(
        src in targets or not 0 <= src < capacity or not 0 <= dst < capacity for src, dst in pairs
    ):
        raise ValueError("invalid or overlapping slot copy")
    mapping = None
    if len(pairs) > 1:
        indices = torch.tensor(pairs, device="cpu", dtype=torch.int32, pin_memory=True)
        mapping = indices.to(conv.device, non_blocking=True)
    programs, args = _copy_plan(conv, recurrent)
    with torch.cuda.device(conv.device):
        _copy_pairs[(programs, len(pairs))](conv, recurrent, mapping, *pairs[0], *args, num_warps=4)
