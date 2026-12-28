"""Ragged Qwen3.5 mixer. One private slot and one causal interval per request."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flexengine.inference.kernels.hybrid_qwen import _norm_gate


@triton.jit
def _conv(X, W, BIAS, HIST, META, OUT, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
          STRIDE: tl.constexpr, TILE: tl.constexpr):
    # One token per program row. History is immutable until the tail launch.
    t = tl.program_id(1)
    c = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = c < CHANNELS
    start = tl.load(META + t * 3)
    slot = tl.load(META + t * 3 + 1).to(tl.int64)
    cached = tl.load(META + t * 3 + 2) != 0
    acc = tl.full((TILE,), 0., tl.float32)
    for i in tl.static_range(WIDTH):
        pos = t + 1 + i - WIDTH
        if pos < start:
            value = tl.load(HIST + slot * STRIDE + c * WIDTH + (pos - start + WIDTH), valid & cached, 0.)
        else:
            value = tl.load(X + pos * CHANNELS + c, valid, 0.)
        w = tl.load(W + c * WIDTH + i, valid, 0.)
        acc += value.to(tl.float32) * w.to(tl.float32)
    if BIAS is not None:
        acc += tl.load(BIAS + c, valid, 0.).to(tl.float32)
    rounded = acc.to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + t * CHANNELS + c, rounded * tl.sigmoid(rounded), valid)


@triton.jit
def _tail(X, HIST, ROWS, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
          STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(1) * 4
    c = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = c < CHANNELS
    start = tl.load(ROWS + row)
    length = tl.load(ROWS + row + 1)
    slot = tl.load(ROWS + row + 2).to(tl.int64)
    cached = tl.load(ROWS + row + 3) != 0
    base = HIST + slot * STRIDE + c * WIDTH
    # Oldest first. When length < WIDTH, all reads come from higher columns.
    for i in tl.static_range(WIDTH):
        pos = length - WIDTH + i
        if pos < 0:
            v = tl.load(base + length + i, valid & cached, 0.)
        else:
            v = tl.load(X + (start + pos) * CHANNELS + c, valid, 0.)
        tl.store(base + i, v, valid)


@triton.jit
def _delta(QKV, A, B, A_LOG, DT, STATE, ROWS, OUT, STRIDE: tl.constexpr,
           HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
           BV: tl.constexpr):
    # Keep one disjoint K x BV stripe in registers across the request.
    # The inner loop has a dynamic trip count, including one for decode rows.
    bh = tl.program_id(1)
    row = bh // HV * 4
    head = bh % HV
    kh = head // (HV // HK)
    start = tl.load(ROWS + row)
    length = tl.load(ROWS + row + 1)
    slot = tl.load(ROWS + row + 2).to(tl.int64)
    cached = tl.load(ROWS + row + 3) != 0
    k = tl.arange(0, K)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    ptr = STATE + slot * STRIDE + (head * K + k[:, None]) * V + v[None, :]
    state = tl.load(ptr, cached, 0.)
    coef = -tl.exp(tl.load(A_LOG + head).to(tl.float32))
    bias = tl.load(DT + head).to(tl.float32)
    for t in tl.range(start, start + length, num_stages=1):
        base = t * (2 * HK * K + HV * V)
        q = tl.load(QKV + base + kh * K + k).to(tl.float32)
        key = tl.load(QKV + base + (HK + kh) * K + k).to(tl.float32)
        value = tl.load(QKV + base + 2 * HK * K + head * V + v).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * (K ** -0.5)
        key = key * tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        idx = t * HV + head
        a = tl.load(A + idx).to(tl.float32) + bias
        beta = tl.sigmoid(tl.load(B + idx).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)
        softplus = tl.where(a > 20., a, libdevice.log1p(tl.exp(tl.minimum(a, 20.))))
        state = state * tl.exp(coef * softplus)
        residual = beta * (value - tl.sum(state * key[:, None], 0))
        state = state + key[:, None] * residual[None, :]
        tl.store(OUT + idx * V + v, tl.sum(state * q[:, None], 0))
    tl.store(ptr, state)


def delta_chunks(mixer, hidden, pool, layer, rows, token_meta):
    """One shared projection pass and independent per-slot state updates."""
    n = hidden.shape[0]
    hk, hv = mixer.num_k_heads, mixer.num_v_heads
    k, v = mixer.head_k_dim, mixer.head_v_dim
    conv, rec = pool.conv, pool.recurrent
    channels, width = conv.shape[2:]
    if (not 0 <= layer < conv.shape[1] or conv.shape[2:] != (2 * hk * k + hv * v, mixer.conv_kernel_size)
            or rec.shape != (*conv.shape[:2], hv, k, v) or rec.dtype != torch.float32
            or not conv.is_contiguous() or not rec.is_contiguous() or not mixer.conv1d.weight.is_contiguous()
            or hk < 1 or hv % hk or k != triton.next_power_of_2(k) or v % 16
            or mixer.activation not in ("silu", "swish")):
        raise ValueError("invalid packed Qwen3.5 mixer layout")
    qkv = mixer.in_proj_qkv(hidden)
    z = mixer.in_proj_z(hidden)
    a, b = mixer.in_proj_a(hidden), mixer.in_proj_b(hidden)
    mixed = torch.empty_like(qkv)
    _conv[(triton.cdiv(channels, 256), n)](
        qkv, mixer.conv1d.weight, mixer.conv1d.bias, conv[:, layer], token_meta, mixed,
        channels, width, conv.stride(0), 256, num_warps=4)
    _tail[(triton.cdiv(channels, 128), len(rows))](
        qkv, conv[:, layer], rows, channels, width, conv.stride(0), 128, num_warps=2)
    core = torch.empty_like(z)
    _delta[(v // 16, len(rows) * hv)](
        mixed, a, b, mixer.A_log, mixer.dt_bias, rec[:, layer], rows, core,
        rec.stride(0), hk, hv, k, v, 16, num_warps=2)
    gated = torch.empty_like(core)
    _norm_gate[(n * hv,)](
        core, z, mixer.norm.weight, gated, v, triton.next_power_of_2(v), mixer.norm.variance_epsilon, num_warps=1)
    return mixer.out_proj(gated)
