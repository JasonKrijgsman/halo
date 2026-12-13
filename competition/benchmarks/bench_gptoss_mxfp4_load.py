#!/usr/bin/env python
"""End-to-end native MXFP4 lazy weight-loading and decode benchmark for openai/gpt-oss-20b."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time

from huggingface_hub import snapshot_download
import torch
from transformers import AutoConfig, GptOssForCausalLM

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.distributed.expert_parallel.config import EPConfig
from halo.model_loading.lazy_safetensors.conversion import MXFP4_PROJECTIONS
from halo.model_loading.parallel.ep import load_ep_model_lazy

MODEL_ID = "openai/gpt-oss-20b"
MODEL_REV = "6cee5e81ee83917806bbde320786a8fb61efebee"


def measure_once(ep_size: int = 1, snap_dir: str | None = None) -> dict:
    snap = snap_dir or os.environ.get("SNAP_DIR") or snapshot_download(MODEL_ID, revision=MODEL_REV, token=False)
    orig_apply = ep_lazy_loader.apply_ep_layers
    ep_lazy_loader.apply_ep_layers = lambda model, *a, **k: model
    try:
        gc.collect()
        cfg = AutoConfig.from_pretrained(snap)
        ep_cfg = EPConfig(
            ep_size=ep_size,
            stage_world_size=ep_size,
            nvlink_domain_size=ep_size,
            experts_fsdp_managed=ep_size == 1,
            fp32_experts=False,
        )
        t0 = time.perf_counter()
        model = load_ep_model_lazy(
            snap,
            ep_cfg,
            cfg,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            model_class=GptOssForCausalLM,
        )
        elapsed_s = time.perf_counter() - t0
        sd = model.state_dict()
        expert_bytes = 0
        checksum_i64 = 0
        for k, v in sd.items():
            if k.rpartition(".")[2] in MXFP4_PROJECTIONS:
                expert_bytes += v.numel() * v.element_size()
                flat_i16 = v.view(torch.int16).reshape(-1)
                checksum_i64 = (checksum_i64 + int(flat_i16[:4096].to(torch.int64).sum().item())) & 0xFFFFFFFFFFFFFFFF
        decoded_gib = expert_bytes / (1024.0**3)
        gib_per_s = decoded_gib / elapsed_s
        del sd, model
        gc.collect()
        return {
            "ep_size": ep_size,
            "load_seconds": round(elapsed_s, 4),
            "decoded_expert_bf16_gib": round(decoded_gib, 4),
            "decoded_gib_per_s": round(gib_per_s, 4),
            "bit_checksum_u64": f"{checksum_i64:016x}",
        }
    finally:
        ep_lazy_loader.apply_ep_layers = orig_apply


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-size", type=int, default=1)
    ap.add_argument("--snap-dir", type=str, default=None)
    args = ap.parse_args()
    res = measure_once(args.ep_size, args.snap_dir)
    print("GPTOSS_MXFP4_RESULT " + json.dumps(res, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
