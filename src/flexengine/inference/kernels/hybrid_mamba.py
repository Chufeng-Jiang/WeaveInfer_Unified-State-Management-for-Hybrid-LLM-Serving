"""Nemotron-H Mamba-2 incremental decoding into private FP32 state-pool slots."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _selective_update(
    XBC, DT, DT_BIAS, A_LOG, SKIP, STATE, SLOTS, ACTIVE, OUT,
    stride_x: tl.constexpr, stride_dt: tl.constexpr,
    stride_slot: tl.constexpr, stride_layer: tl.constexpr, layer,
    CAPACITY: tl.constexpr, SLOT_STRIDE: tl.constexpr, MASK_STRIDE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, GROUPS: tl.constexpr,
    N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    # Each program owns its entire state vector for a tile of head channels.
    # Neither the state update nor the reduction over N needs atomics.
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    channel = head * DIM + d
    out_ptr = OUT + row * HEADS * DIM + channel
    slot = tl.load(SLOTS + row * SLOT_STRIDE).to(tl.int64)
    live = tl.load(ACTIVE + row * MASK_STRIDE) & (slot >= 0) & (slot < CAPACITY)
    if live == 0:
        tl.store(out_ptr, tl.full((BLOCK_D,), 0.0, tl.float32), mask=d < DIM)
        return
    n = tl.arange(0, BLOCK_N)
    state = STATE + slot * stride_slot + layer * stride_layer + channel[:, None] * N + n[None, :]
    valid = (d[:, None] < DIM) & (n[None, :] < N)
    prev = tl.load(state, mask=valid, other=0.0).to(tl.float32)

    xbc = XBC + row * stride_x
    group = head // (HEADS // GROUPS)
    coeff = xbc + HEADS * DIM + group * N + n
    b = tl.load(coeff, mask=n < N, other=0.0).to(tl.float32)
    c = tl.load(coeff + GROUPS * N, mask=n < N, other=0.0).to(tl.float32)
    x = tl.load(xbc + channel, mask=d < DIM, other=0.0).to(tl.float32)
    dt = tl.load(DT + row * stride_dt + head).to(tl.float32)
    bias = tl.load(DT_BIAS + head).to(DT.dtype.element_ty).to(tl.float32)
    # Match the native low-precision discretization and FP32 recurrence.
    z = (dt + bias).to(DT.dtype.element_ty).to(tl.float32)
    delta = tl.maximum(z, 0.0) + libdevice.log1p(tl.exp(-tl.abs(z)))
    delta = delta.to(DT.dtype.element_ty).to(tl.float32)
    decay = tl.exp(-tl.exp(tl.load(A_LOG + head).to(tl.float32)) * delta)
    db = (delta * b).to(XBC.dtype.element_ty).to(tl.float32)
    impulse = (x[:, None] * db[None, :]).to(XBC.dtype.element_ty).to(tl.float32)
    result = prev * decay + impulse
    tl.store(state, result, mask=valid)
    projected = tl.sum(result.to(XBC.dtype.element_ty).to(tl.float32) * c[None, :], axis=1)
    skip = x * tl.load(SKIP + head).to(tl.float32)
    if SKIP.dtype.element_ty != tl.float32:
        skip = skip.to(XBC.dtype.element_ty).to(tl.float32)
    y = projected.to(XBC.dtype.element_ty).to(tl.float32) + skip
    tl.store(out_ptr, y, mask=d < DIM)


@triton.jit
def _group_gate_norm(
    X, GATE, WEIGHT, OUT, EPS: tl.constexpr, stride_gate: tl.constexpr,
    WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    features = tl.program_id(1) * GROUP_SIZE + cols
    mask = cols < GROUP_SIZE
    offset = row * WIDTH + features
    x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(GATE + row * stride_gate + features, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(WEIGHT + features, mask=mask, other=0.0).to(tl.float32)
    # Nemotron gates before normalizing each group (unlike Qwen/OLMo GDN).
    v = x * (gate * tl.sigmoid(gate))
    norm = v * tl.rsqrt(tl.sum(v * v, axis=0) / GROUP_SIZE + EPS)
    tl.store(OUT + offset, norm.to(X.dtype.element_ty).to(tl.float32) * weight, mask=mask)


def selective_update(mixer, xbc, dt, recurrent_pool, slot_ids, layer_index, active):
    """Update [slot, physical layer, head, channel, state] without packing state."""
    batch = len(slot_ids)
    heads, dim, size = mixer.num_heads, mixer.head_dim, mixer.ssm_state_size
    groups = mixer.n_groups
    if (recurrent_pool.shape[2:] != (heads, dim, size) or recurrent_pool.dtype != torch.float32
            or not recurrent_pool.is_contiguous() or not 0 <= layer_index < recurrent_pool.shape[1]
            or slot_ids.shape != (batch,) or active.shape != (batch,) or active.dtype != torch.bool
            or slot_ids.dtype not in (torch.int32, torch.int64)
            or heads % groups or xbc.shape != (batch, heads * dim + 2 * groups * size)
            or dt.shape != (batch, heads) or xbc.stride(1) != 1 or dt.stride(1) != 1):
        raise ValueError("incompatible Mamba-2 decode state or projection layout")
    out = xbc.new_empty((batch, heads * dim))
    tile = 16
    _selective_update[(batch, heads, triton.cdiv(dim, tile))](
        xbc, dt, mixer.dt_bias, mixer.A_log, mixer.D, recurrent_pool, slot_ids, active, out,
        xbc.stride(0), dt.stride(0), recurrent_pool.stride(0), recurrent_pool.stride(1), layer_index,
        recurrent_pool.shape[0], slot_ids.stride(0), active.stride(0),
        heads, dim, groups, size, triton.next_power_of_2(size), tile,
    )
    return out


def mamba_decode(mixer, hidden, conv_pool, recurrent_pool, slot_ids, layer_index, active):
    """One independent token per active slot. The caller validates slot leases."""
    from flexengine.inference.kernels.hybrid_qwen import slot_conv1d

    if (mixer.activation not in ("silu", "swish")
            or conv_pool.shape[2:] != (mixer.conv_dim, mixer.conv_kernel_size)
            or recurrent_pool.shape != (*conv_pool.shape[:2], mixer.num_heads, mixer.head_dim, mixer.ssm_state_size)
            or recurrent_pool.dtype != torch.float32 or not recurrent_pool.is_contiguous()):
        raise ValueError("invalid Mamba-2 slot layout or activation")
    width = mixer.intermediate_size
    gate, channels, dt = mixer.in_proj(hidden).split([width, mixer.conv_dim, mixer.num_heads], dim=-1)
    conv = mixer.conv1d
    xbc = slot_conv1d(channels, conv.weight, conv_pool, slot_ids, layer_index, active, bias=conv.bias)
    values = selective_update(mixer, xbc, dt, recurrent_pool, slot_ids, layer_index, active)
    norm = mixer.norm
    out = torch.empty_like(values)
    group_size = width // mixer.n_groups
    _group_gate_norm[(len(hidden), mixer.n_groups)](
        values, gate, norm.weight, out, norm.variance_epsilon, gate.stride(0),
        width, group_size, triton.next_power_of_2(group_size),
    )
    return mixer.out_proj(out)
