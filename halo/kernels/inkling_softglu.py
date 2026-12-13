"""Strided single-pass Triton forward and backward for Inkling 2's softcapped SwiGLU activation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)


def _launch_config(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows"])
def _inkling_softglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_softcap,
    up_softcap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    inv_gate_cap = 1.0 / gate_softcap
    inv_up_cap = 1.0 / up_softcap
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        g = gate_softcap * tanh(gate * inv_gate_cap)
        u = up_softcap * tanh(up * inv_up_cap)
        out = (g * tl.sigmoid(gate)) * u
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _inkling_softglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_softcap,
    up_softcap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    inv_gate_cap = 1.0 / gate_softcap
    inv_up_cap = 1.0 / up_softcap
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)

        th_g = tanh(gate * inv_gate_cap)
        g = gate_softcap * th_g
        dg_dgate = 1.0 - th_g * th_g

        th_u = tanh(up * inv_up_cap)
        u = up_softcap * th_u
        du_dup = 1.0 - th_u * th_u

        sig = tl.sigmoid(gate)
        gated = g * sig
        dgated_dgate = sig * (dg_dgate + g * (1.0 - sig))

        dgate = dout * u * dgated_dgate
        dup = dout * gated * du_dup
        tl.store(dgate_ptr + row * width + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * width + cols, dup, mask=mask)


def _as_unit_last_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1 or tensor.dim() != 2:
        if tensor.stride(-1) != 1:
            tensor = tensor.contiguous()
        tensor = tensor.reshape(-1, tensor.shape[-1])
    return tensor


class _InklingSoftcappedGluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        orig_shape = gate.shape
        gate_rows = _as_unit_last_rows(gate)
        up_rows = _as_unit_last_rows(up)
        n_rows, width = gate_rows.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if n_rows > 0 and width > 0:
            grid, tile = _launch_config(n_rows, width)
            _inkling_softglu_fwd_kernel[grid](
                gate_rows,
                up_rows,
                out,
                n_rows,
                width,
                gate_rows.stride(0),
                up_rows.stride(0),
                gate_softcap,
                up_softcap,
                **tile,
            )
        ctx.save_for_backward(gate_rows, up_rows)
        ctx.orig_shape = orig_shape
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_rows, up_rows = ctx.saved_tensors
        n_rows, width = gate_rows.shape
        dgate = torch.empty((n_rows, width), device=gate_rows.device, dtype=gate_rows.dtype)
        dup = torch.empty((n_rows, width), device=up_rows.device, dtype=up_rows.dtype)
        if n_rows > 0 and width > 0:
            dout_rows = grad_out.contiguous().view(n_rows, width)
            grid, tile = _launch_config(n_rows, width)
            _inkling_softglu_bwd_kernel[grid](
                gate_rows,
                up_rows,
                dout_rows,
                dgate,
                dup,
                n_rows,
                width,
                gate_rows.stride(0),
                up_rows.stride(0),
                ctx.gate_softcap,
                ctx.up_softcap,
                **tile,
            )
        return dgate.view(ctx.orig_shape), dup.view(ctx.orig_shape), None, None


def inkling_softglu_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    input_dtype = gate.dtype
    gate_f, up_f = gate.float(), up.float()
    g = torch.tanh(gate_f / gate_softcap) * gate_softcap
    u = torch.tanh(up_f / up_softcap) * up_softcap
    return (g * torch.sigmoid(gate_f) * u).to(input_dtype)


def inkling_softglu(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Fused strided Triton softcapped SwiGLU on CUDA; eager fallback on CPU or under ``HALO_FUSED_GLU=0``."""
    if gate.is_cuda and _FUSED_GLU_ENABLED:
        return _InklingSoftcappedGluFn.apply(gate, up, gate_softcap, up_softcap)
    return inkling_softglu_eager(gate, up, gate_softcap, up_softcap)
