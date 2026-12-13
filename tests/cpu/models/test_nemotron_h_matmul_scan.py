#!/usr/bin/env python
"""Unit and CUDA numerical parity tests for Nemotron-H's batched-matmul Mamba-2 grouped chunk scan."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.models.families.nemotron_h import _grouped_chunk_scan


def _reference_einsum_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


@pytest.mark.parametrize("device", ["cpu", *(["cuda"] if torch.cuda.is_available() else [])])
@pytest.mark.parametrize("length", [64, 97])
def test_grouped_chunk_scan_matmul_matches_einsum_fwd_and_bwd(device: str, length: int):
    torch.manual_seed(31)
    batch, heads, head_dim, groups, state_size, chunk_size = 2, 16, 32, 4, 24, 32
    hs1 = torch.randn(batch, length, heads, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    dt1 = torch.randn(batch, length, heads, device=device, dtype=torch.bfloat16, requires_grad=True)
    A1 = (-torch.rand(heads, device=device, dtype=torch.float32) - 0.5).requires_grad_(True)
    B1 = torch.randn(batch, length, groups, state_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    C1 = torch.randn(batch, length, groups, state_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    D1 = torch.randn(heads, device=device, dtype=torch.float32, requires_grad=True)
    bias1 = torch.randn(heads, device=device, dtype=torch.float32, requires_grad=True)
    init1 = torch.randn(batch, heads, head_dim, state_size, device=device, dtype=torch.float32, requires_grad=True)

    tensors2 = [t.detach().clone().requires_grad_(True) for t in (hs1, dt1, A1, B1, C1, D1, bias1, init1)]
    hs2, dt2, A2, B2, C2, D2, bias2, init2 = tensors2

    dout = torch.randn(batch, length, heads, head_dim, device=device, dtype=torch.float32)
    dstate = torch.randn(batch, heads, head_dim, state_size, device=device, dtype=torch.float32)

    out_ref, st_ref = _reference_einsum_scan(
        hs1, dt1, A1, B1, C1, chunk_size, D1, bias1, init1, True, (0.0, float("inf"))
    )
    ((out_ref * dout).sum() + (st_ref * dstate).sum()).backward()

    out_new, st_new = _grouped_chunk_scan(
        hs2, dt2, A2, B2, C2, chunk_size, D2, bias2, init2, True, (0.0, float("inf"))
    )
    ((out_new * dout).sum() + (st_new * dstate).sum()).backward()

    assert (out_ref - out_new).abs().max().item() < 1e-4
    assert (st_ref - st_new).abs().max().item() < 1e-4
    for t1, t2 in zip((hs1, dt1, A1, B1, C1, D1, bias1, init1), tensors2, strict=True):
        assert t1.grad is not None and t2.grad is not None
        cos = torch.nn.functional.cosine_similarity(t1.grad.flatten().float(), t2.grad.flatten().float(), dim=0).item()
        assert cos > 0.9999, f"Gradient mismatch: {cos}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
