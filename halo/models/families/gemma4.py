"""Fused CUDA Liger softcapped linear cross-entropy for Gemma 4 multimodal and text-only causal heads."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FUSED_HEAD_ENABLED = env_flag("HALO_GEMMA4_FUSED_HEAD", True)
_FUSED_RMSNORM_ENABLED = env_flag("HALO_GEMMA4_FUSED_RMSNORM", True)

_CONDITIONAL_GEN_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "attention_mask",
    "input_features_mask",
    "position_ids",
    "image_position_ids",
    "video_position_ids",
    "num_frames_per_video",
    "cache",
    "mm_token_type_ids",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "per_layer_inputs",
    "mm_encoder_outputs",
    "kwargs",
)

_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "per_layer_inputs",
    "kwargs",
)


def _gemma4_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ATen CUDA fp32 RMSNorm (with or without scale); upstream fp32 eager fallback on CPU."""
    if hidden_states.is_cuda and _FUSED_RMSNORM_ENABLED:
        eps = getattr(self, "eps", None)
        if eps is None:
            eps = self.variance_epsilon
        weight = self.weight.float() if getattr(self, "with_scale", True) else None
        return F.rms_norm(
            hidden_states.float(),
            (hidden_states.shape[-1],),
            weight,
            eps,
        ).type_as(hidden_states)
    normed_output = self._norm(hidden_states.float())
    if self.with_scale:
        normed_output = normed_output * self.weight.float()
    return normed_output.type_as(hidden_states)


def _can_fuse_head(model: nn.Module, labels: torch.Tensor | None, logits_to_keep, kwargs: dict) -> bool:
    if not (_FUSED_HEAD_ENABLED and model.training and labels is not None and labels.is_cuda):
        return False
    if kwargs.get("return_dict", True) is False:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    lm_head = getattr(model, "lm_head", None)
    if type(lm_head) is not nn.Linear or lm_head.bias is not None:
        return False
    if hasattr(lm_head.weight, "_local_tensor"):
        return False
    return not any(getattr(m, "base_layer", None) is lm_head for m in model.modules())


def _conditional_gen_forward(upstream):
    """Fuse ``lm_head`` + ``final_logit_softcapping`` + cross-entropy on ``Gemma4ForConditionalGeneration`` so the
    ``[batch, seq, 262144]`` logits plane is never materialized during CUDA training."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        num_frames_per_video: torch.LongTensor | None = None,
        cache=None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        per_layer_inputs: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _can_fuse_head(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")
        forward_kwargs = dict(kwargs)
        forward_kwargs.pop("return_dict", None)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **forward_kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if hidden_states.dtype != self.lm_head.weight.dtype:
            hidden_states = hidden_states.to(self.lm_head.weight.dtype)
        softcap = self.config.get_text_config().final_logit_softcapping
        loss = unpack_cross_entropy_result(
            LigerForCausalLMLoss(
                hidden_states=hidden_states,
                lm_head_weight=self.lm_head.weight,
                labels=labels,
                hidden_size=hidden_states.shape[-1],
                final_logit_softcapping=float(softcap) if softcap is not None else None,
                **forward_kwargs,
            )
        )[0]
        return gemma4_modeling.Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )

    return forward


def _causal_lm_forward(upstream):
    """Fuse ``lm_head`` + ``final_logit_softcapping`` + cross-entropy on ``Gemma4ForCausalLM``."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ):
        if not _can_fuse_head(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                per_layer_inputs=per_layer_inputs,
                **kwargs,
            )
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if hidden_states.dtype != self.lm_head.weight.dtype:
            hidden_states = hidden_states.to(self.lm_head.weight.dtype)
        softcap = self.config.final_logit_softcapping
        loss = unpack_cross_entropy_result(
            LigerForCausalLMLoss(
                hidden_states=hidden_states,
                lm_head_weight=self.lm_head.weight,
                labels=labels,
                hidden_size=hidden_states.shape[-1],
                final_logit_softcapping=float(softcap) if softcap is not None else None,
                **kwargs,
            )
        )[0]
        return gemma4_modeling.Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )

    return forward


_GEMMA4_HEAD_PATCHED = False


def apply_gemma4_patches() -> None:
    """Install fused softcapped Liger head cross-entropy on Gemma 4 multimodal and text-only classes once."""
    global _GEMMA4_HEAD_PATCHED
    if _GEMMA4_HEAD_PATCHED:
        return
    cond_cls = gemma4_modeling.Gemma4ForConditionalGeneration
    causal_cls = gemma4_modeling.Gemma4ForCausalLM
    rms_cls = gemma4_modeling.Gemma4RMSNorm

    verify_upstream_parameters(cond_cls.forward, _CONDITIONAL_GEN_PARAMETERS, "_conditional_gen_forward")
    verify_upstream_parameters(causal_cls.forward, _CAUSAL_LM_PARAMETERS, "_causal_lm_forward")

    # Only patch Gemma4RMSNorm if Liger's native subclass swap has not already replaced its forward.
    if rms_cls.forward.__qualname__ == "Gemma4RMSNorm.forward":
        verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), "_gemma4_rms_norm_forward")
        patch_layer_forward(rms_cls, _gemma4_rms_norm_forward)

    patch_layer_forward(cond_cls, _conditional_gen_forward(cond_cls.forward))
    patch_layer_forward(causal_cls, _causal_lm_forward(causal_cls.forward))
    _GEMMA4_HEAD_PATCHED = True
