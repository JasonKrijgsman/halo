#!/usr/bin/env python
"""Unit and CUDA numerical parity tests for Muse Glimmer's fused RMSNorms and multiplier-folded Liger softcap head cross-entropy."""

from __future__ import annotations

import copy

import pytest
import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as glimmer_modeling

import halo.models.families.muse_glimmer as glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches


def _tiny_glimmer_model() -> glimmer_modeling.MuseGlimmerForConditionalGeneration:
    text_cfg = glimmer_modeling.MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        output_multiplier=0.196,
        final_logit_softcapping=20.0,
        attn_implementation="eager",
    )
    vision_cfg = glimmer_modeling.MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        out_hidden_size=64,
    )
    cfg = glimmer_modeling.MuseGlimmerConfig(text_config=text_cfg, vision_config=vision_cfg)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    return glimmer_modeling.MuseGlimmerForConditionalGeneration(cfg)


def test_cpu_fallback_returns_dense_logits():
    apply_muse_glimmer_patches()
    torch.manual_seed(3)
    model = _tiny_glimmer_model().train()
    ids = torch.randint(4, 200, (2, 16))
    out = model(input_ids=ids, labels=ids.clone(), use_cache=False)
    assert out.logits is not None and out.loss is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Liger FLCE and fused RMSNorm parity")
def test_cuda_fused_glimmer_norms_and_head_parity(monkeypatch):
    apply_muse_glimmer_patches()
    torch.manual_seed(17)
    model_fused = _tiny_glimmer_model().to(device="cuda", dtype=torch.bfloat16)
    model_fused.lm_head.weight.requires_grad_(False)
    model_fused.train()
    model_eager = copy.deepcopy(model_fused)

    ids = torch.randint(4, 240, (2, 24), device="cuda")
    labels = ids.clone()
    labels[:, :5] = -100
    nib = int((labels[:, 1:] != -100).sum().item())

    out_fused = model_fused(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_fused.logits is None
    assert out_fused.loss is not None
    out_fused.loss.backward()

    monkeypatch.setattr(glimmer_family, "_FUSED_HEAD_ENABLED", False)
    monkeypatch.setattr(glimmer_family, "_FUSED_RMSNORM_ENABLED", False)
    out_eager = model_eager(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=nib)
    assert out_eager.logits is not None
    out_eager.loss.backward()

    loss_diff = abs(float(out_fused.loss.detach()) - float(out_eager.loss.detach()))
    assert loss_diff < 2e-2, f"Unexpected Muse Glimmer loss gap: {loss_diff}"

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
