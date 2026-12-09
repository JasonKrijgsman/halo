#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal B200 launcher for Halo Stage 1 surgical-edit LoRA SFT on Gemma 4 26B-A4B."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE_IGNORE = [".git", ".git/**", "**/__pycache__", "**/.pytest_cache", "**/*.pyc"]

app = modal.App("halo-gemma4-stage1-sft")

_base_image = (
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

image = _base_image.add_local_dir(REPO_ROOT, remote_path="/workspace", copy=False, ignore=_WORKSPACE_IGNORE)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


def _export_scaled_variants(ckpt_dir: Path, alphas: tuple[int, ...] = (4, 5, 6, 8, 10, 12, 16, 32)) -> dict[str, str]:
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
    target_modules: list[str] | None = None,
    lora_r: int = 16,
) -> dict:
    import os
    import subprocess
    import time
    import yaml

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    output_dir = Path(output_dir_str)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    os.chdir("/workspace")
    t0 = time.time()
    meta_path = Path(dataset_path) / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rendered_tpl = meta["rendered_chat_template"]
    if meta.get("config", {}).get("chat_template") != rendered_tpl:
        meta.setdefault("config", {})["chat_template"] = rendered_tpl
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    cfg_dict = {
        "model_name_or_path": "google/gemma-4-26B-A4B-it",
        "moe_balancing": "none",
        "attn_implementation": "sdpa",
        "dataset": dataset_path,
        "chat_template": rendered_tpl,
        "force_chat_template": True,
        "max_length": 16384,
        "packing": False,
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n",
        "pad_token": "<pad>",
        "expert_parallel_size": 1,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 1.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "seed": 20261019,
        "learning_rate": 2.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "max_grad_norm": 1.0,
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 3,
        "save_only_model": True,
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
    }
    cfg_path = Path("/mnt/halo/tmp") / f"{recipe_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        ["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)],
        check=False,
    )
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
    if which in ("wcmax", "wave2"):
        jobs.append(
            (
                "wcmax_clean",
                "/mnt/halo/datasets/gemma4-26b-a4b-wcmax-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-r16",
                8,
                60,
            )
        )
    if which in ("unpolmax", "wave2"):
        jobs.append(
            (
                "unpolmax_raw",
                "/mnt/halo/datasets/gemma4-26b-a4b-unpolmax-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-unpolmax-r16",
                8,
                60,
            )
        )
    attn_plus_mlp = ["q_proj", "k_proj", "v_proj", "o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    if which in ("wcmax_mlp", "wave3_mlp"):
        jobs.append(
            (
                "w3_wcmax_mlp",
                "/mnt/halo/datasets/gemma4-26b-a4b-wcmax-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-mlp-r16",
                8,
                60,
                attn_plus_mlp,
            )
        )
    if which in ("wcmax_postk_mlp", "wave3_mlp"):
        jobs.append(
            (
                "w3_wcmax_postk_mlp",
                "/mnt/halo/datasets/gemma4-26b-a4b-wcmax-postk-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-postk-mlp-r16",
                8,
                60,
                attn_plus_mlp,
            )
        )
    if which in ("wcmax_mlp_r32", "wave4_mlp_r32"):
        jobs.append(
            (
                "w4_wcmax_mlp_r32",
                "/mnt/halo/datasets/gemma4-26b-a4b-wcmax-sft/preprocessed",
                "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-mlp-r32",
                8,
                60,
                attn_plus_mlp,
                32,
            )
        )

    handles = [run_stage1_recipe.spawn(*args) for args in jobs]
    receipts = [h.get() for h in handles]
    print(json.dumps(receipts, indent=2))
