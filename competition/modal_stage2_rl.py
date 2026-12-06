#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal launcher for Halo Stage 2 merge, All-Turn KTO, and Forked Offline GRPO on Gemma 4 26B-A4B."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import modal

app = modal.App("halo-gemma4-stage2-rl")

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
    adapter_cfg_path = ckpt_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        subdirs = sorted(
            [p for p in ckpt_dir.glob("checkpoint-*") if (p / "adapter_config.json").is_file()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not subdirs:
            raise FileNotFoundError(f"No adapter_config.json found in {ckpt_dir}")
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
    cpu=8.0,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_stage1_adapter(adapter_dir_str: str, output_dir_str: str) -> dict:
    """Fold the winning Stage 1 PEFT adapter into base Gemma 4 26B-A4B on CPU via --streaming."""
    import os
    import subprocess
    import time

    volume.reload()
    os.chdir("/workspace")
    t0 = time.time()
    result = subprocess.run(
        [
            "python3",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir_str,
            "--output_dir",
            output_dir_str,
            "--streaming",
        ],
        check=False,
    )
    elapsed = round(time.time() - t0, 2)
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters exited with code {result.returncode}")
    return {"merged_dir": output_dir_str, "elapsed_seconds": elapsed}


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def run_stage2_kto(
    run_name: str,
    base_model_path: str,
    dataset_path: str,
    output_dir_str: str,
    learning_rate: float = 5.0e-6,
    beta: float = 0.1,
) -> dict:
    import os
    import subprocess
    import time
    import yaml

    volume.reload()
    output_dir = Path(output_dir_str)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    os.chdir("/workspace")
    t0 = time.time()
    cfg_dict = {
        "model_name_or_path": base_model_path,
        "moe_balancing": "none",
        "attn_implementation": "sdpa",
        "dataset": dataset_path,
        "test_size": 0.05,
        "loss_type": "kto",
        "beta": beta,
        "desirable_weight": 1.0,
        "undesirable_weight": 1.0,
        "expert_parallel_size": 1,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 1.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": 16384,
        "save_strategy": "steps",
        "save_steps": 50,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_total_limit": 2,
        "save_only_model": True,
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
    }
    cfg_path = Path("/mnt/halo/tmp") / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        ["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/preference/kto.py", str(cfg_path)],
        check=False,
    )
    elapsed = round(time.time() - t0, 2)
    if result.returncode != 0:
        volume.commit()
        raise RuntimeError(f"{run_name} exited with code {result.returncode}")

    export_info = _export_scaled_variants(output_dir)
    receipt = {"run_name": run_name, "elapsed_seconds": elapsed, **export_info}
    (output_dir / "stage2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def run_stage2_offline_grpo(
    run_name: str,
    base_model_path: str,
    dataset_path: str,
    output_dir_str: str,
    learning_rate: float = 5.0e-6,
    kl_beta: float = 0.04,
) -> dict:
    import os
    import subprocess
    import time
    import yaml

    volume.reload()
    output_dir = Path(output_dir_str)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    os.chdir("/workspace")
    t0 = time.time()
    cfg_dict = {
        "model_name_or_path": base_model_path,
        "moe_balancing": "none",
        "attn_implementation": "sdpa",
        "dataset": [dataset_path],
        "tools_field": "tools",
        "test_size": 0.05,
        "advantage_method": "quantile_norm",
        "loss_type": "dapo",
        "kl_beta": kl_beta,
        "initial_min_log_prob": -0.5,
        "use_chunked_grpo_logprobs": True,
        "drop_degenerate_groups": True,
        "expert_parallel_size": 1,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 1.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_prompt_length": 12288,
        "max_completion_length": 4096,
        "save_strategy": "steps",
        "save_steps": 40,
        "eval_strategy": "steps",
        "eval_steps": 40,
        "save_total_limit": 2,
        "save_only_model": True,
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
    }
    cfg_path = Path("/mnt/halo/tmp") / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        ["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/grpo/offline.py", str(cfg_path)],
        check=False,
    )
    elapsed = round(time.time() - t0, 2)
    if result.returncode != 0:
        volume.commit()
        raise RuntimeError(f"{run_name} exited with code {result.returncode}")

    export_info = _export_scaled_variants(output_dir)
    receipt = {"run_name": run_name, "elapsed_seconds": elapsed, **export_info}
    (output_dir / "stage2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt
