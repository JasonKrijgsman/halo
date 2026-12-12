#!/usr/bin/env python
"""Ministral 3 (`mistral3` composite wrapping a `ministral3` tower) Liger dispatch and fused-head parity."""

from __future__ import annotations

import pytest
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.model_loading.liger import dispatch
from tests.common.repo import probe_findings


def test_ministral3_composite_resolves_flce_rms_norm_and_swiglu_by_default():
    text_cfg = CONFIG_MAPPING["ministral3"](
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    composite_cfg = CONFIG_MAPPING["mistral3"](text_config=text_cfg)
    model_type, fallback = dispatch._liger_model_types(composite_cfg)
    resolved, applier = dispatch._resolve_applier(model_type, fallback)
    assert resolved == "ministral3" and applier is not None
    toolkit = dispatch._toolkit_applier(resolved, applier)
    assert toolkit is not None and toolkit.patches_wrapper_head("mistral3") is True
    flags = dispatch._build_liger_config(applier, resolved, {}, frozenset(), wrapper_head=False)
    assert flags == {
        "rope": False,
        "cross_entropy": False,
        "fused_linear_cross_entropy": True,
        "rms_norm": True,
        "swiglu": True,
    }


def test_mistral3_wrapper_fused_head_reproduces_stock_forward_bit_for_bit():
    """Verify `Mistral3ForConditionalGeneration` under `build_lce_forward` (`skip_logits=False`) reproduces loss,
    logits, and every parameter gradient bit-for-bit on CPU."""
    script = """
import torch
from transformers import Mistral3ForConditionalGeneration
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from halo.model_loading.liger.dispatch import apply_liger_kernel

text_cfg = CONFIG_MAPPING["ministral3"](
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=256,
    attn_implementation="eager",
)
vision_cfg = CONFIG_MAPPING["pixtral"](
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    image_size=32,
    patch_size=16,
    attn_implementation="eager",
)
cfg = CONFIG_MAPPING["mistral3"](
    text_config=text_cfg,
    vision_config=vision_cfg,
    image_token_index=10,
    attn_implementation="eager",
)

torch.manual_seed(0)
ref = Mistral3ForConditionalGeneration(cfg).float()
ref.train()
ids = torch.randint(12, 256, (2, 12))
ref_out = ref(input_ids=ids, labels=ids.clone())
ref_out.loss.backward()
ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}

applied = apply_liger_kernel(cfg, None)
failures = []
if not applied or not applied.get("fused_linear_cross_entropy"):
    failures.append(f"unexpected applied config: {applied}")

torch.manual_seed(0)
patched = Mistral3ForConditionalGeneration(cfg).float()
patched.load_state_dict(ref.state_dict())
patched.train()
out = patched(input_ids=ids, labels=ids.clone(), skip_logits=False)
out.loss.backward()

if out.loss.item() != ref_out.loss.item():
    failures.append(f"loss {out.loss.item()} != {ref_out.loss.item()}")
if not torch.equal(out.logits, ref_out.logits):
    failures.append("logits differ")
for n, p in patched.named_parameters():
    if p.grad is not None and not torch.equal(p.grad, ref_grads[n]):
        failures.append(f"grad {n} differs")
print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

