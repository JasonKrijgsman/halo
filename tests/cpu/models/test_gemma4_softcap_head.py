#!/usr/bin/env python
"""Unit and CUDA numerical parity tests for Gemma 4's fused Liger softcapped head cross-entropy."""

from __future__ import annotations

import copy

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

import halo.models.families.gemma4 as gemma4_family
from halo.models.families.gemma4 import apply_gemma4_patches


def _tiny_gemma4_causal_lm() -> gemma4_modeling.Gemma4ForCausalLM:
    cfg = gemma4_modeling.Gemma4TextConfig(
        vocab_size=320,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        sliding_window=16,
        hidden_size_per_layer_input=0,
        final_logit_softcapping=30.0,
        attn_implementation="eager",
    )
    cfg._attn_implementation = "eager"
    return gemma4_modeling.Gemma4ForCausalLM(cfg)


def test_gemma4_cpu_fallback_returns_dense_logits():
    apply_gemma4_patches()
    torch.manual_seed(5)
    model = _tiny_gemma4_causal_lm().train()
    ids = torch.randint(4, 250, (2, 16))
    out = model(input_ids=ids, labels=ids.clone(), use_cache=False)
    assert out.logits is not None and out.loss is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Liger softcap FLCE parity")
def test_gemma4_cuda_fused_softcap_head_parity(monkeypatch):
    apply_gemma4_patches()
    torch.manual_seed(23)
    model_fused = _tiny_gemma4_causal_lm().to(device="cuda", dtype=torch.bfloat16)
    model_fused.lm_head.weight.requires_grad_(False)
    model_fused.train()
    model_eager = copy.deepcopy(model_fused)

    ids = torch.randint(4, 300, (2, 24), device="cuda")
    labels = ids.clone()
    labels[:, :5] = -100
    nib = int((labels[:, 1:] != -100).sum().item())

    out_fused = model_fused(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_fused.logits is None
    assert out_fused.loss is not None
    out_fused.loss.backward()

    monkeypatch.setattr(gemma4_family, "_FUSED_HEAD_ENABLED", False)
    monkeypatch.setattr(gemma4_family, "_FUSED_RMSNORM_ENABLED", False)
    out_eager = model_eager(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_eager.logits is not None
    out_eager.loss.backward()

    loss_diff = abs(float(out_fused.loss.detach()) - float(out_eager.loss.detach()))
    assert loss_diff < 2e-2, f"Unexpected Gemma 4 loss gap: {loss_diff}"

    for (n1, p1), (n2, p2) in zip(model_fused.named_parameters(), model_eager.named_parameters(), strict=True):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), n1
        if p1.grad is not None and p1.grad.norm().item() > 1e-6:
            cos = torch.nn.functional.cosine_similarity(
                p1.grad.flatten().float(), p2.grad.flatten().float(), dim=0
            ).item()
            assert cos > 0.995, f"Low gradient cosine on {n1}: {cos}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
