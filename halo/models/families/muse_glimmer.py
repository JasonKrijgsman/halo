"""Fused CUDA RMSNorm and multiplier-folded Liger softcap head cross-entropy for Muse Glimmer."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.muse_glimmer.modeling_muse_glimmer as glimmer_modeling
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FUSED_HEAD_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD", True)
_FUSED_RMSNORM_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_RMSNORM", True)

_CONDITIONAL_GEN_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ATen CUDA fp32 RMSNorm (with optional scale); upstream fp32 eager fallback on CPU."""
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


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused ATen CUDA fp32 ``(1 + weight)`` centered RMSNorm; upstream fp32 eager fallback on CPU."""
    if x.is_cuda and _FUSED_RMSNORM_ENABLED:
        return F.rms_norm(
            x.float(),
            (x.shape[-1],),
            1.0 + self.weight.float(),
            self.eps,
        ).type_as(x)
    output = self._norm(x.float())
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)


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
    """Fold ``output_multiplier`` onto ``hidden_states`` before ``lm_head`` and fuse ``final_logit_softcapping`` +
    cross-entropy via ``LigerForCausalLMLoss`` so ``[batch, seq, vocab]`` logits are never materialized during CUDA
    training."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _can_fuse_head(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        text_cfg = self.config.text_config
        mult = getattr(text_cfg, "output_multiplier", None)
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        target_dtype = self.lm_head.weight.dtype
        if mult is not None and float(mult) != 1.0:
            scaled_hidden = (hidden_states.float() * float(mult)).to(target_dtype)
        elif hidden_states.dtype != target_dtype:
            scaled_hidden = hidden_states.to(target_dtype)
        else:
            scaled_hidden = hidden_states
        loss = unpack_cross_entropy_result(
            LigerForCausalLMLoss(
                hidden_states=scaled_hidden,
                lm_head_weight=self.lm_head.weight,
                labels=labels,
                hidden_size=scaled_hidden.shape[-1],
                final_logit_softcapping=float(softcap) if softcap is not None else None,
                **kwargs,
            )
        )[0]
        return glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )

    return forward


def apply_muse_glimmer_patches() -> None:
    """Install CUDA RMSNorm and multiplier-folded Liger softcap head loss on Muse Glimmer once."""
    rms_cls = glimmer_modeling.MuseGlimmerRMSNorm
    if rms_cls.forward is _rms_norm_forward:
        return
    centered_cls = glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
    cond_cls = glimmer_modeling.MuseGlimmerForConditionalGeneration

    verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(centered_cls.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(cond_cls.forward, _CONDITIONAL_GEN_PARAMETERS, "_conditional_gen_forward")

    patch_layer_forward(rms_cls, _rms_norm_forward)
    patch_layer_forward(centered_cls, _centered_rms_norm_forward)
    patch_layer_forward(cond_cls, _conditional_gen_forward(cond_cls.forward))
