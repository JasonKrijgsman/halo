#!/usr/bin/env python
"""Unit and CUDA numerical parity tests for Inkling 2's strided Triton softcapped SwiGLU, CUDA RMSNorm, and fused Liger softcapped head cross-entropy."""

from __future__ import annotations

import copy

import pytest
import torch

import halo.models.families.inkling2 as inkling2_family
from halo.kernels.inkling_softglu import inkling_softglu, inkling_softglu_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def test_softglu_cpu_eager_matches_reference():
    torch.manual_seed(7)
    gate_up = torch.randn(17, 128, dtype=torch.bfloat16) * 12.0
    gate, up = gate_up.chunk(2, dim=-1)
    g1 = gate.clone().requires_grad_(True)
    u1 = up.clone().requires_grad_(True)
    out = inkling_softglu(g1, u1, 50.0, 20.0)
    ref = inkling_softglu_eager(gate.detach(), up.detach(), 50.0, 20.0)
    assert torch.equal(out, ref)
    out.float().square().mean().backward()
    assert g1.grad is not None and u1.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton softglu and Liger head parity")
def test_cuda_strided_softglu_and_fused_causal_lm_parity(monkeypatch):
    torch.manual_seed(11)
    # 1. Strided chunked [N, 2*W] forward + backward parity (exact EP MoE expert layout)
    gate_up = (torch.randn(193, 2560, device="cuda", dtype=torch.bfloat16) * 18.0).detach()
    g_ref, u_ref = gate_up.clone().chunk(2, dim=-1)
    g_ref = g_ref.detach().requires_grad_(True)
    u_ref = u_ref.detach().requires_grad_(True)

    g_tri_base = gate_up.clone().requires_grad_(True)
    g_tri, u_tri = g_tri_base.chunk(2, dim=-1)
    assert g_tri.stride(0) == 2560 and g_tri.stride(1) == 1

    dout = torch.randn_like(g_ref)
    out_ref = inkling_softglu_eager(g_ref, u_ref, 50.0, 20.0)
    (out_ref * dout).float().sum().backward()

    out_tri = inkling_softglu(g_tri, u_tri, 50.0, 20.0)
    (out_tri * dout).float().sum().backward()
    dg_tri, du_tri = g_tri_base.grad.chunk(2, dim=-1)

    assert (out_ref.float() - out_tri.float()).abs().max().item() < 0.15
    assert torch.nn.functional.cosine_similarity(out_ref.flatten().float(), out_tri.flatten().float(), dim=0) > 0.9999
    assert (
        torch.nn.functional.cosine_similarity(g_ref.grad.flatten().float(), dg_tri.flatten().float(), dim=0) > 0.9999
    )
    assert (
        torch.nn.functional.cosine_similarity(u_ref.grad.flatten().float(), du_tri.flatten().float(), dim=0) > 0.9999
    )

    # 2. End-to-end Inkling2LoopForCausalLM training forward + backward parity vs unfused head/norm
    apply_inkling2_patches()
    torch.manual_seed(19)
    model_fused = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device="cuda", dtype=torch.bfloat16)
    excite_messages(model_fused)
    model_fused.lm_head.weight.requires_grad_(False)
    model_fused.train()
    model_eager = copy.deepcopy(model_fused)

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(3, vocab, (2, 32), device="cuda")
    labels = input_ids.clone()
    labels[:, :6] = -100
    nib = int((labels[:, 1:] != -100).sum().item())

    out_fused = model_fused(input_ids=input_ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_fused.logits is None
    assert out_fused.loss is not None
    out_fused.loss.backward()

    monkeypatch.setattr(inkling2_family, "_FUSED_HEAD_ENABLED", False)
    monkeypatch.setattr(inkling2_family, "_FUSED_RMSNORM_ENABLED", False)
    out_eager = model_eager(input_ids=input_ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_eager.logits is not None
    out_eager.loss.backward()

    loss_diff = abs(float(out_fused.loss.detach()) - float(out_eager.loss.detach()))
    assert loss_diff < 2e-2, f"Unexpected loss gap: {loss_diff}"

    for (n1, p1), (n2, p2) in zip(model_fused.named_parameters(), model_eager.named_parameters(), strict=True):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), n1
        if p1.grad is not None and p1.grad.norm().item() > 1e-6:
            cos = torch.nn.functional.cosine_similarity(
                p1.grad.flatten().float(), p2.grad.flatten().float(), dim=0
            ).item()
            assert cos > 0.995, f"Low gradient cosine on {n1}: {cos}"

    # 3. Eval mode returns dense logits
    monkeypatch.setattr(inkling2_family, "_FUSED_HEAD_ENABLED", True)
    model_fused.eval()
    with torch.no_grad():
        eval_out = model_fused(input_ids=input_ids, use_cache=False)
    assert eval_out.logits is not None and eval_out.logits.shape == (2, 32, vocab)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
