#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal B200 launcher for Halo Stage 1 surgical-edit LoRA SFT on Gemma 4 26B-A4B."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import modal

app = modal.App("halo-gemma4-stage1-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


def _export_scaled_variants(ckpt_dir: Path, alphas: tuple[int, ...] = (6, 8, 12, 16, 32)) -> dict[str, str]:
    """Create ready-to-serve PEFT copies with lora_alpha set to each candidate inference strength."""
    adapter_cfg_path = ckpt_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        subdirs = sorted(
            [p for p in ckpt_dir.glob("checkpoint-*") if (p / "adapter_config.json").is_file()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not subdirs:
            raise FileNotFoundError(f"No adapter_config.json found in {ckpt_dir} or its checkpoint-* subdirectories.")
        ckpt_dir = subdirs[-1]
        adapter_cfg_path = ckpt_dir / "adapter_config.json"

    exported: dict[str, str] = {}
    base_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    out_root = ckpt_dir.parent / f"{ckpt_dir.parent.name}-served-variants"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for alpha in alphas:
        dest = out_root / f"alpha-{alpha}"
        dest.mkdir(parents=True, exist_ok=True)
        for item in ckpt_dir.iterdir():
            if item.is_file() and item.name not in ("trainer_state.json", "scheduler.pt") and not item.name.startswith(("optimizer", "rng_state")):
                shutil.copy2(item, dest / item.name)
        cfg = dict(base_cfg)
        cfg["lora_alpha"] = alpha
        (dest / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        exported[f"alpha_{alpha}"] = str(dest)
    return {"final_checkpoint": str(ckpt_dir), "variants": exported}


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_stage1_recipe(
    recipe_name: str,
    dataset_path: str,
    output_dir_str: str,
    warmup_steps: int,
    eval_steps: int,
) -> dict:
    import os
    import time
    import whitehalo as wh

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    output_dir = Path(output_dir_str)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    os.chdir("/workspace")
    t0 = time.time()
    cfg = wh.InlineConfig(
        model_name_or_path="google/gemma-4-26B-A4B-it",
        output_dir=output_dir,
        dataset=(dataset_path,),
        extra=(
            wh.ConfigEntry(key="moe_balancing", value="none"),
            wh.ConfigEntry(key="attn_implementation", value="sdpa"),
            wh.ConfigEntry(key="max_length", value=16384),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="train_on_completions_only", value=True),
            wh.ConfigEntry(key="assistant_message_template", value="<|turn>model\n"),
            wh.ConfigEntry(key="pad_token", value="<pad>"),
            wh.ConfigEntry(key="expert_parallel_size", value=1),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(key="use_rslora", value=False),
            wh.ConfigEntry(key="lora_dropout", value=0.0),
            wh.ConfigEntry(key="lora_target_modules", value=["q_proj", "k_proj", "v_proj", "o_proj"]),
            wh.ConfigEntry(key="per_device_train_batch_size", value=1),
            wh.ConfigEntry(key="per_device_eval_batch_size", value=1),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="num_train_epochs", value=1.0),
            wh.ConfigEntry(key="gradient_checkpointing", value=True),
            wh.ConfigEntry(key="gradient_checkpointing_kwargs", value={"use_reentrant": True}),
            wh.ConfigEntry(key="seed", value=20261019),
            wh.ConfigEntry(key="learning_rate", value=2.0e-4),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=warmup_steps),
            wh.ConfigEntry(key="max_grad_norm", value=1.0),
            wh.ConfigEntry(key="eval_strategy", value="steps"),
            wh.ConfigEntry(key="eval_steps", value=eval_steps),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=eval_steps),
            wh.ConfigEntry(key="save_total_limit", value=3),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="logging_first_step", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
            wh.ConfigEntry(key="remove_unused_columns", value=False),
            wh.ConfigEntry(key="dataloader_num_workers", value=2),
        ),
    )

    result = wh.sft(cfg, nproc=1)
    elapsed = round(time.time() - t0, 2)
    if result.returncode != 0:
        volume.commit()
        raise RuntimeError(f"{recipe_name} exited with code {result.returncode}")

    export_info = _export_scaled_variants(output_dir)
    receipt = {
        "recipe_name": recipe_name,
        "dataset_path": dataset_path,
        "elapsed_seconds": elapsed,
        "returncode": result.returncode,
        **export_info,
    }
    (output_dir / "stage1_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


@app.local_entrypoint()
def main(which: str = "both") -> None:
    jobs = []
    if which in ("adapter31", "both"):
        jobs.append(
            (
                "adapter31_154",
                "/mnt/halo/datasets/gemma4-26b-a4b-adapter31-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-adapter31-r16",
                3,
                13,
            )
        )
    if which in ("bigrecipe1", "both"):
        jobs.append(
            (
                "bigrecipe1_432",
                "/mnt/halo/datasets/gemma4-26b-a4b-repair-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-bigrecipe1-r16",
                5,
                36,
            )
        )

    handles = [run_stage1_recipe.spawn(*args) for args in jobs]
    receipts = [h.get() for h in handles]
    print(json.dumps(receipts, indent=2))
