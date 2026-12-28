"""Qwen3.5 BF16 CUDA Graph decode. Keep the native FP32 reduction order."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _square(X, SQUARES, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + row * STRIDE + col, col < WIDTH, 0.).to(tl.float32)
    tl.store(SQUARES + row * WIDTH + col, values * values, col < WIDTH)


@triton.jit
def _finish(X, MEAN, W, COS, SIN, OUT, STRIDE: tl.constexpr, WIDTH: tl.constexpr,
            EPS: tl.constexpr, HEADS: tl.constexpr, ROTARY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    scale = libdevice.rsqrt(tl.load(MEAN + row) + EPS)
    values = tl.load(X + row * STRIDE + col, col < WIDTH, 0.).to(tl.float32)
    weight = tl.load(W + col, col < WIDTH, 0.).to(tl.float32)
    z = (values * scale * (1. + weight)).to(X.dtype.element_ty)
    if ROTARY:
        # Pair across rotary halves only, leaving unrotated channels intact.
        inside = col < ROTARY
        first = col < ROTARY // 2
        other = tl.where(first, col + ROTARY // 2, col - ROTARY // 2)
        y = tl.load(X + row * STRIDE + other, inside, 0.).to(tl.float32)
        w = tl.load(W + other, inside, 0.).to(tl.float32)
        partner = (y * scale * (1. + w)).to(X.dtype.element_ty).to(tl.float32)
        freq = row // HEADS * ROTARY + col
        c = tl.load(COS + freq, inside, 0.).to(tl.float32)
        s = tl.load(SIN + freq, inside, 0.).to(tl.float32)
        # The two products in torch RoPE are individually rounded before
        # the sum. Combining them in FP32 changes later token choices.
        a = (z.to(tl.float32) * c).to(X.dtype.element_ty)
        b = (tl.where(first, -partner, partner) * s).to(X.dtype.element_ty)
        z = tl.where(inside, (a.to(tl.float32) + b.to(tl.float32)).to(X.dtype.element_ty), z)
    tl.store(OUT + row * WIDTH + col, z, col < WIDTH)


def decode_norm(x, norm, rope=None):
    """Offset RMSNorm for [batch, hidden] or strided [batch, heads, dim] Q/K."""
    width, stride = x.shape[-1], x.stride(-2)
    if (x.ndim not in (2, 3) or x.stride(-1) != 1 or not norm.weight.is_contiguous()
            or norm.weight.shape != (width,) or (x.ndim == 3 and x.stride(0) != x.shape[1] * stride)):
        raise ValueError("invalid Qwen graph norm layout")
    cos, sin = rope if rope is not None else (None, None)
    rotary = cos.shape[-1] if rope is not None else 0
    if rope is not None and (x.ndim != 3 or rotary > width or rotary % 2 or cos.shape != (len(x), 1, rotary)
                             or sin.shape != cos.shape or not cos.is_contiguous() or not sin.is_contiguous()):
        raise ValueError("invalid Qwen graph rotary layout")
    # Preserve torch.mean on the very same contiguous FP32 shape. Triton's
    # default tree reduction can differ at a BF16 rounding boundary.
    squares = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    tile = 256
    grid = (triton.cdiv(width, tile), x.numel() // width)
    _square[grid](x, squares, stride, width, tile, num_warps=2)
    mean = squares.mean(-1, keepdim=True)
    _finish[grid](x, mean, norm.weight, cos, sin, out, stride, width, norm.eps,
                  x.shape[1] if x.ndim == 3 else 1, rotary, tile, num_warps=2, enable_fp_fusion=False)
    return out
