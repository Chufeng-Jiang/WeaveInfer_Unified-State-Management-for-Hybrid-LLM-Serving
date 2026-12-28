"""Single-token Triton kernels operating on private slots in a hybrid state pool.

Slot ownership and uniqueness are checked by the engine before launch. Slot
values and the active mask stay on device so captured graphs can change rows
without touching an inactive, retired or padding slot.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _conv_step(
    X, W, BIAS, HIST, SLOTS, ACTIVE, OUT,
    X_ROW: tl.constexpr, HIST_SLOT: tl.constexpr, SLOT_ROW: tl.constexpr, MASK_ROW: tl.constexpr,
    CAPACITY: tl.constexpr, CHANNELS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
):
    # A lane owns all history samples of one channel. Update oldest first
    # so the left shift never overwrites an input needed by another lane.
    row = tl.program_id(1)
    c = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(SLOTS + row * SLOT_ROW).to(tl.int64)
    valid = tl.load(ACTIVE + row * MASK_ROW) & (slot >= 0) & (slot < CAPACITY)
    mask = (c < CHANNELS) & valid
    index = tl.where(valid, slot, 0) * HIST_SLOT + c * WIDTH
    acc = tl.full((TILE,), 0.0, tl.float32)
    for i in tl.static_range(WIDTH):
        if i == WIDTH - 1:
            sample = tl.load(X + row * X_ROW + c, mask, 0.)
        else:
            sample = tl.load(HIST + index + i + 1, mask, 0.)
        weight = tl.load(W + c * WIDTH + i, mask, 0.)
        acc += sample.to(tl.float32) * weight.to(tl.float32)
        tl.store(HIST + index + i, sample, mask)
    if BIAS is not None:
        acc += tl.load(BIAS + c, mask, 0.).to(tl.float32)
    # The native convolution rounds to the input dtype before the activation.
    z = acc.to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + row * CHANNELS + c, z * tl.sigmoid(z), c < CHANNELS)


@triton.jit
def _recurrent_step(
    QKV, A, B, A_LOG, DT, STATE, SLOTS, ACTIVE, OUT,
    STATE_SLOT: tl.constexpr, SLOT_ROW: tl.constexpr, MASK_ROW: tl.constexpr,
    CAPACITY: tl.constexpr, HK: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    DOUBLE_BETA: tl.constexpr,
):
    # Each program owns a disjoint stripe of the K x V recurrent matrix.
    # K is reduced in registers; no second pass or pooled state copy is needed.
    bh = tl.program_id(1)
    row = bh // HV
    head = bh % HV
    k_head = head // (HV // HK)
    slot = tl.load(SLOTS + row * SLOT_ROW).to(tl.int64)
    valid = tl.load(ACTIVE + row * MASK_ROW) & (slot >= 0) & (slot < CAPACITY)
    k = tl.arange(0, BK)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    base = row * (2 * HK * K + HV * V)
    query = tl.load(QKV + base + k_head * K + k, k < K, 0.).to(tl.float32)
    key = tl.load(QKV + base + HK * K + k_head * K + k, k < K, 0.).to(tl.float32)
    value = tl.load(QKV + base + 2 * HK * K + head * V + v, v < V, 0.).to(tl.float32)
    query = query * tl.rsqrt(tl.sum(query * query, 0) + 1e-6) * (K ** -0.5)
    key = key * tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
    a = tl.load(A + bh).to(tl.float32) + tl.load(DT + head).to(tl.float32)
    a_log = tl.load(A_LOG + head).to(tl.float32)
    softplus = tl.where(a > 20.0, a, libdevice.log1p(tl.exp(tl.minimum(a, 20.0))))
    decay = tl.exp(-tl.exp(a_log) * softplus)
    beta = tl.sigmoid(tl.load(B + bh).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)
    if DOUBLE_BETA:
        beta *= 2.0
    offset = tl.where(valid, slot, 0) * STATE_SLOT + head * K * V
    ptr = STATE + offset + k[:, None] * V + v[None, :]
    mask = valid & (k[:, None] < K) & (v[None, :] < V)
    state = tl.load(ptr, mask, 0.).to(tl.float32) * decay
    residual = beta * (value - tl.sum(state * key[:, None], 0))
    state = state + key[:, None] * residual[None, :]
    tl.store(ptr, state, mask)
    result = tl.sum(state * query[:, None], 0)
    tl.store(OUT + bh * V + v, tl.where(valid, result, 0.), v < V)


@triton.jit
def _norm_gate(X, Z, W, OUT, V: tl.constexpr, BV: tl.constexpr, EPS: tl.constexpr):
    i = tl.arange(0, BV)
    offset = tl.program_id(0) * V + i
    x = tl.load(X + offset, i < V, 0.).to(tl.float32)
    z = tl.load(Z + offset, i < V, 0.).to(tl.float32)
    w = tl.load(W + i, i < V, 0.)
    normed = (x * tl.rsqrt(tl.sum(x * x, 0) / V + EPS)).to(X.dtype.element_ty)
    weighted = (normed * w).to(X.dtype.element_ty)
    tl.store(OUT + offset, weighted.to(tl.float32) * z * tl.sigmoid(z), i < V)


def slot_conv1d(x, weight, conv_pool, slot_ids, layer_index, active, bias=None):
    """Shift the per-slot convolution history and emit one SiLU-activated row."""
    rows, channels = x.shape
    capacity, layers, features, width = conv_pool.shape
    if (not 0 <= layer_index < layers or channels != features or x.stride(1) != 1
            or not conv_pool.is_contiguous() or weight.numel() != channels * width
            or not weight.is_contiguous() or (bias is not None and (bias.shape != (channels,) or not bias.is_contiguous()))
            or slot_ids.shape != (rows,) or active.shape != (rows,) or active.dtype != torch.bool
            or slot_ids.dtype not in (torch.int32, torch.int64) or x.dtype != conv_pool.dtype):
        raise ValueError("invalid slot convolution layout")
    out = x.new_empty((rows, channels))
    _conv_step[(triton.cdiv(channels, 128), rows)](
        x, weight, bias, conv_pool[:, layer_index], slot_ids, active, out,
        x.stride(0), conv_pool.stride(0), slot_ids.stride(0), active.stride(0),
        capacity, channels, width, 128, num_warps=2,
    )
    return out


def delta_decode(mixer, hidden, conv_pool, recurrent_pool, slot_ids, layer_index, active):
    """Apply a cached Qwen3.5 or OLMo Hybrid mixer to [batch, hidden] inputs."""
    rows = hidden.shape[0]
    hk, hv = mixer.num_k_heads, mixer.num_v_heads
    k, v = mixer.head_k_dim, mixer.head_v_dim
    if (hv % hk or recurrent_pool.shape != (*conv_pool.shape[:2], hv, k, v)
            or recurrent_pool.dtype != torch.float32 or not recurrent_pool.is_contiguous()
            or conv_pool.shape[2:] != (2 * hk * k + hv * v, mixer.conv_kernel_size)
            or mixer.activation not in ("silu", "swish")):
        raise ValueError("invalid gated delta decode layout or activation")
    if hasattr(mixer, "in_proj_qkv"):
        qkv = mixer.in_proj_qkv(hidden)
        z, a, b = mixer.in_proj_z(hidden), mixer.in_proj_a(hidden), mixer.in_proj_b(hidden)
        norm, out_proj, double_beta = mixer.norm, mixer.out_proj, False
    else:
        qkv = torch.cat((mixer.q_proj(hidden), mixer.k_proj(hidden), mixer.v_proj(hidden)), dim=-1)
        z, a, b = mixer.g_proj(hidden), mixer.a_proj(hidden), mixer.b_proj(hidden)
        norm, out_proj, double_beta = mixer.o_norm, mixer.o_proj, mixer.allow_neg_eigval
    mixed = slot_conv1d(qkv, mixer.conv1d.weight, conv_pool, slot_ids, layer_index, active, mixer.conv1d.bias)
    core = torch.empty_like(z)
    _recurrent_step[(triton.cdiv(v, 16), rows * hv)](
        mixed, a, b, mixer.A_log, mixer.dt_bias, recurrent_pool[:, layer_index], slot_ids, active, core,
        recurrent_pool.stride(0), slot_ids.stride(0), active.stride(0),
        conv_pool.shape[0], hk, hv, k, v, triton.next_power_of_2(k), 16, double_beta, num_warps=2,
    )
    gated = torch.empty_like(core)
    _norm_gate[(rows * hv,)](
        core, z, norm.weight, gated, v, triton.next_power_of_2(v), norm.variance_epsilon, num_warps=1,
    )
    return out_proj(gated)
