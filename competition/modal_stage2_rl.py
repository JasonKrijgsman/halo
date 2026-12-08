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


def _compose_rank32_variants(
    stage1_dir: Path,
    stage2_ckpt_dir: Path,
    out_root: Path,
    stage2_alphas: tuple[int, ...] = (6, 8, 12, 16, 32),
) -> dict[str, str]:
    """Compose Stage 1 rank-16 LoRA (alpha=8) + Stage 2 rank-16 LoRA into an exact rank-32 LoRA on base Gemma 4."""
    from safetensors.torch import load_file, save_file
    import torch

    if not stage1_dir.is_dir():
        return {}
    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((stage2_ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1 = int(cfg1["r"])
    s1 = float(cfg1["lora_alpha"]) / r1
    r2 = int(cfg2["r"])

    st1 = load_file(str(stage1_dir / "adapter_model.safetensors"))
    st2 = load_file(str(stage2_ckpt_dir / "adapter_model.safetensors"))
    if set(st1.keys()) != set(st2.keys()):
        raise ValueError(f"Stage 1 vs Stage 2 LoRA key mismatch: {len(st1)} vs {len(st2)}")

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    exported: dict[str, str] = {}
    for a2 in stage2_alphas:
        s2 = float(a2) / r2
        merged_tensors = {}
        for k in sorted(st1.keys()):
            t1 = st1[k]
            t2 = st2[k]
            if ".lora_A." in k:
                merged_tensors[k] = torch.cat([t1, t2], dim=0).contiguous()
            elif ".lora_B." in k:
                b1 = (t1.float() * s1).to(t1.dtype)
                b2 = (t2.float() * s2).to(t2.dtype)
                merged_tensors[k] = torch.cat([b1, b2], dim=1).contiguous()
            else:
                raise ValueError(f"Unexpected LoRA tensor key: {k}")

        dest = out_root / f"alpha-{a2}"
        dest.mkdir(parents=True, exist_ok=True)
        for item in stage1_dir.iterdir():
            if item.is_file() and item.name not in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copy2(item, dest / item.name)
        save_file(merged_tensors, str(dest / "adapter_model.safetensors"))
        out_cfg = dict(cfg1)
        out_cfg["base_model_name_or_path"] = "google/gemma-4-26B-A4B-it"
        out_cfg["r"] = r1 + r2
        out_cfg["lora_alpha"] = r1 + r2
        (dest / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        exported[f"alpha_{a2}"] = str(dest)
    return exported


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
    stage1_adapter_path: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-bigrecipe1-r16/sft-gemma4-26b-a4b-bigrecipe1-r16-served-variants/alpha-8",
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
    comp_info = _compose_rank32_variants(
        Path(stage1_adapter_path),
        Path(export_info["final_checkpoint"]),
        output_dir / "rank32-composite-variants",
    )
    receipt = {"run_name": run_name, "elapsed_seconds": elapsed, **export_info, "composite_rank32": comp_info}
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
    stage1_adapter_path: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-bigrecipe1-r16/sft-gemma4-26b-a4b-bigrecipe1-r16-served-variants/alpha-8",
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
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 2.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 3,
        "max_prompt_length": 12288,
        "max_completion_length": 2048,
        "save_strategy": "steps",
        "save_steps": 18,
        "eval_strategy": "steps",
        "eval_steps": 18,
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
    comp_info = _compose_rank32_variants(
        Path(stage1_adapter_path),
        Path(export_info["final_checkpoint"]),
        output_dir / "rank32-composite-variants",
    )
    receipt = {"run_name": run_name, "elapsed_seconds": elapsed, **export_info, "composite_rank32": comp_info}
    (output_dir / "stage2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


@app.local_entrypoint()
def main(
    action: str = "merge",
    learning_rate: float = 5.0e-6,
    beta: float = 0.1,
) -> None:
    s1_alpha8 = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-bigrecipe1-r16/sft-gemma4-26b-a4b-bigrecipe1-r16-served-variants/alpha-8"
    merged_path = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-br1-a8"
    wcmax_a6 = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-r16/sft-gemma4-26b-a4b-wcmax-r16-served-variants/alpha-6"
    merged_wcmax_a6 = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6"

    if action == "merge":
        res = merge_stage1_adapter.remote(s1_alpha8, merged_path)
        print(json.dumps(res, indent=2))
    elif action == "kto":
        jobs = [
            (
                "s2kto_policed",
                merged_path,
                "/mnt/halo/datasets/stage2-kto/kto_policed.jsonl",
                "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-policed-r16",
                learning_rate,
                beta,
                s1_alpha8,
            ),
            (
                "s2kto_unpoliced",
                merged_path,
                "/mnt/halo/datasets/stage2-kto/kto_unpoliced.jsonl",
                "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-unpoliced-r16",
                learning_rate,
                beta,
                s1_alpha8,
            ),
        ]
        handles = [run_stage2_kto.spawn(*j) for j in jobs]
        receipts = [h.get() for h in handles]
        print(json.dumps(receipts, indent=2))
    elif action == "grpo":
        res = run_stage2_offline_grpo.remote(
            "s2grpo_policed",
            merged_path,
            "/mnt/halo/datasets/stage2-grpo/grpo_forked_policed.jsonl",
            "/mnt/halo/checkpoints/grpo-gemma4-26b-a4b-policed-r16",
            learning_rate,
            0.04,
            s1_alpha8,
        )
        print(json.dumps(res, indent=2))
    elif action == "wave3_wcmax":
        merge_res = merge_stage1_adapter.remote(wcmax_a6, merged_wcmax_a6)
        print("Merged wcmax-a6:", json.dumps(merge_res, indent=2), flush=True)
        kto5_h = run_stage2_kto.spawn(
            "w3kto_wcmax_lr5e6",
            merged_wcmax_a6,
            "/mnt/halo/datasets/stage2-kto/kto_policed.jsonl",
            "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-wcmax-lr5e6-r16",
            5.0e-6,
            beta,
            wcmax_a6,
        )
        kto15_h = run_stage2_kto.spawn(
            "w3kto_wcmax_lr15e6",
            merged_wcmax_a6,
            "/mnt/halo/datasets/stage2-kto/kto_policed.jsonl",
            "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-wcmax-lr15e6-r16",
            1.5e-5,
            beta,
            wcmax_a6,
        )
        grpo15_h = run_stage2_offline_grpo.spawn(
            "w3grpo_wcmax_lr15e6",
            merged_wcmax_a6,
            "/mnt/halo/datasets/stage2-grpo/grpo_forked_policed.jsonl",
            "/mnt/halo/checkpoints/grpo-gemma4-26b-a4b-wcmax-lr15e6-r16",
            1.5e-5,
            0.04,
            wcmax_a6,
        )
        receipts = [h.get() for h in (kto5_h, kto15_h, grpo15_h)]
        print(json.dumps({"merge": merge_res, "wave3_rl": receipts}, indent=2))
    elif action == "wave3_editonly_kto":
        res = run_stage2_kto.remote(
            "w3_editonly_kto_lr15e6",
            merged_wcmax_a6,
            "/mnt/halo/datasets/stage2-kto/kto_editonly_policed.jsonl",
            "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-wcmax-editonly-lr15e6-r16",
            1.5e-5,
            beta,
            wcmax_a6,
        )
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown action: {action!r}")
