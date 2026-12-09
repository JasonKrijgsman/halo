#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal launcher for Halo Stage 2 merge, All-Turn KTO, and Forked Offline GRPO on Gemma 4 26B-A4B."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE_IGNORE = [".git", ".git/**", "**/__pycache__", "**/.pytest_cache", "**/*.pyc"]

app = modal.App("halo-gemma4-stage2-rl")

image_container_halo = (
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

image = image_container_halo.add_local_dir(REPO_ROOT, remote_path="/workspace", copy=False, ignore=_WORKSPACE_IGNORE)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


def _export_scaled_variants(ckpt_dir: Path, alphas: tuple[int, ...] = (3, 4, 6, 8, 12, 16, 32)) -> dict[str, str]:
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
    stage2_alphas: tuple[int, ...] = (3, 4, 6, 8, 12, 16, 32),
) -> dict[str, str]:
    """Compose Stage 1 rank-16 LoRA + Stage 2 rank-16 LoRA into an exact rank-32 LoRA on base Gemma 4.

    Supports both matching target_modules (e.g. attention + attention) and superset/subset target_modules
    (e.g. MLP+attention Stage 1 + attention-only Stage 2) by zero-padding missing rank blocks so every
    module in union(target_modules) has uniform rank r1 + r2 = 32 for vLLM Punica kernels.
    """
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
    all_keys = sorted(set(st1.keys()) | set(st2.keys()))

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    exported: dict[str, str] = {}
    for a2 in stage2_alphas:
        s2 = float(a2) / r2
        merged_tensors = {}
        for k in all_keys:
            t1 = st1.get(k)
            t2 = st2.get(k)
            if ".lora_A." in k:
                if t1 is None:
                    t1 = torch.zeros((r1, t2.shape[1]), dtype=t2.dtype)
                if t2 is None:
                    t2 = torch.zeros((r2, t1.shape[1]), dtype=t1.dtype)
                merged_tensors[k] = torch.cat([t1, t2], dim=0).contiguous()
            elif ".lora_B." in k:
                if t1 is None:
                    b1 = torch.zeros((t2.shape[0], r1), dtype=t2.dtype)
                else:
                    b1 = (t1.float() * s1).to(t1.dtype)
                if t2 is None:
                    b2 = torch.zeros((t1.shape[0], r2), dtype=t1.dtype)
                else:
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
        mods1 = list(cfg1.get("target_modules") or [])
        mods2 = list(cfg2.get("target_modules") or [])
        out_cfg["target_modules"] = list(dict.fromkeys(mods1 + mods2))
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
    target_modules: list[str] | None = None,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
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
        "desirable_weight": desirable_weight,
        "undesirable_weight": undesirable_weight,
        "expert_parallel_size": 1,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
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
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=1800,
)
def write_dataset_to_volume(remote_path_str: str, content_bytes: bytes) -> dict:
    """Upload a local JSONL dataset file into /mnt/halo/datasets/... on CPU (zero GPU seconds)."""
    volume.reload()
    dest = Path(remote_path_str)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content_bytes)
    volume.commit()
    rows = sum(1 for ln in content_bytes.splitlines() if ln.strip())
    return {"remote_path": str(dest), "bytes": len(content_bytes), "rows": rows}


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=1800,
)
def read_dir_tar_from_volume(remote_dir_str: str) -> bytes:
    """Pack a directory on /mnt/halo (e.g. rank32-composite-variants) into a .tar.gz for local/Spark download."""
    import io
    import tarfile

    volume.reload()
    src = Path(remote_dir_str)
    if not src.is_dir():
        raise FileNotFoundError(f"Remote directory not found on Modal Volume: {src}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for item in sorted(src.rglob("*")):
            if item.is_file():
                tf.add(item, arcname=str(item.relative_to(src)))
    return buf.getvalue()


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
    kl_beta: float = 0.05,
    stage1_adapter_path: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-r16/sft-gemma4-26b-a4b-wcmax-r16-served-variants/alpha-6",
    num_train_epochs: float = 1.0,
    target_modules: list[str] | None = None,
    max_prompt_length: int = 30464,
    max_completion_length: int = 4096,
    warmup_steps: int = 3,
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
        "chat_template": "/workspace/competition/configs/gemma4-served-thinking.jinja",
        "force_chat_template": True,
        "log_decoded_samples": True,
        "tools_field": "tools",
        "advantage_method": "quantile_norm",
        "loss_type": "dapo",
        "kl_beta": kl_beta,
        "use_chunked_grpo_logprobs": True,
        "drop_degenerate_groups": True,
        "expert_parallel_size": 1,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": num_train_epochs,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "save_strategy": "epoch",
        "eval_strategy": "no",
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
    # Approximate B200 cost at Modal's ~$6.25/hr ($0.001736/s)
    approx_usd = round(elapsed * (6.25 / 3600.0), 4)
    receipt = {
        "run_name": run_name,
        "kl_beta": kl_beta,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "elapsed_seconds": elapsed,
        "approx_b200_usd": approx_usd,
        **export_info,
        "composite_rank32": comp_info,
    }
    (output_dir / "stage2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


def _run_workspace_smoke(label: str) -> dict:
    import hashlib
    import os
    import subprocess
    import time
    import yaml

    volume.reload()
    os.chdir("/workspace")
    out_dir = Path("/mnt/halo/tmp") / f"ws_smoke_{label}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    dataset_path = "/mnt/halo/datasets/gemma4-26b-a4b-wcmax-sft/preprocessed"
    meta_path = Path(dataset_path) / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rendered_tpl = meta["rendered_chat_template"]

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
        "lora_r": 16,
        "lora_alpha": 32,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 3,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "seed": 20261019,
        "learning_rate": 2.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1,
        "max_grad_norm": 1.0,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": 3,
        "save_only_model": False,
        "output_dir": str(out_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
    }
    cfg_path = Path("/mnt/halo/tmp") / f"smoke_{label}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    sft_sha = hashlib.sha256(Path("/workspace/scripts/training/sft.py").read_bytes()).hexdigest()[:16]
    grpo_sha = hashlib.sha256(Path("/workspace/halo/trainers/grpo/offline/group_rows.py").read_bytes()).hexdigest()[:16]
    has_mounted_jinja = Path("/workspace/competition/configs/gemma4-served-thinking.jinja").is_file()

    t0 = time.time()
    res = subprocess.run(
        ["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.time() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"Smoke {label} failed ({res.returncode}):\n{res.stderr[-2000:]}\n{res.stdout[-2000:]}")

    ts_files = sorted(out_dir.rglob("trainer_state.json"))
    losses = []
    if ts_files:
        ts = json.loads(ts_files[-1].read_text(encoding="utf-8"))
        losses = [{"step": e["step"], "loss": e["loss"]} for e in ts.get("log_history", []) if "loss" in e]
    shutil.rmtree(out_dir, ignore_errors=True)
    return {
        "label": label,
        "elapsed_seconds": elapsed,
        "sft_py_sha16": sft_sha,
        "group_rows_sha16": grpo_sha,
        "has_mounted_competition_jinja": has_mounted_jinja,
        "step_losses": losses,
    }


@app.function(
    image=image_container_halo,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def smoke_image_halo() -> dict:
    return _run_workspace_smoke("image_halo_1_3_0")


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def smoke_mounted_checkout() -> dict:
    return _run_workspace_smoke("mounted_base_commit_checkout")


@app.local_entrypoint()
def main(
    action: str = "merge",
    learning_rate: float = 5.0e-6,
    beta: float = 0.1,
    kl_beta: float = 0.05,
    num_train_epochs: float = 1.0,
    warmup_steps: int = 3,
    run_name: str = "v8_grpo",
    base_model_path: str = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6",
    stage1_adapter_path: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-r16/sft-gemma4-26b-a4b-wcmax-r16-served-variants/alpha-6",
    local_dataset: str = "",
    local_unpoliced_dataset: str = "",
    remote_dataset: str = "",
    remote_dir: str = "",
    local_out_dir: str = "",
    output_dir: str = "",
) -> None:
    if action == "compare_workspace_smoke":
        h_img = smoke_image_halo.spawn()
        h_mnt = smoke_mounted_checkout.spawn()
        out = {"image_halo": h_img.get(), "mounted_checkout": h_mnt.get()}
        print(json.dumps(out, indent=2))
        return

    if action == "upload_dataset":
        src = Path(local_dataset)
        assert src.is_file(), f"Missing --local-dataset: {src}"
        dst = remote_dataset or f"/mnt/halo/datasets/v8/{src.name}"
        res = write_dataset_to_volume.remote(dst, src.read_bytes())
        print(json.dumps(res, indent=2), flush=True)
        return

    if action == "download_dir":
        import io
        import tarfile

        assert remote_dir and local_out_dir, "Pass --remote-dir and --local-out-dir"
        tar_bytes = read_dir_tar_from_volume.remote(remote_dir)
        dest = Path(local_out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(dest)
        print(json.dumps({"downloaded_from": remote_dir, "extracted_to": str(dest), "tar_bytes": len(tar_bytes)}, indent=2), flush=True)
        return

    if action == "merge_custom":
        assert stage1_adapter_path and base_model_path, "Pass --stage1-adapter-path and --base-model-path"
        res = merge_stage1_adapter.remote(stage1_adapter_path, base_model_path)
        print(json.dumps(res, indent=2), flush=True)
        return

    if action == "v8_pilot":
        src = Path(local_dataset)
        assert src.is_file(), f"Missing --local-dataset (policed_grpo.jsonl): {src}"
        dst = remote_dataset or "/mnt/halo/datasets/v8/v8_pilot_edit_policed.jsonl"
        up_res = write_dataset_to_volume.remote(dst, src.read_bytes())
        print("Uploaded pilot dataset:", json.dumps(up_res), flush=True)

        h_005 = run_stage2_offline_grpo.spawn(
            f"{run_name}_kl005",
            base_model_path,
            dst,
            f"/mnt/halo/checkpoints/{run_name}-kl005-r16",
            learning_rate,
            0.05,
            stage1_adapter_path,
            num_train_epochs,
        )
        h_010 = run_stage2_offline_grpo.spawn(
            f"{run_name}_kl010",
            base_model_path,
            dst,
            f"/mnt/halo/checkpoints/{run_name}-kl010-r16",
            learning_rate,
            0.10,
            stage1_adapter_path,
            num_train_epochs,
        )
        receipts = {"upload": up_res, "kl_005": h_005.get(), "kl_010": h_010.get()}
        if local_out_dir:
            out_p = Path(local_out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "v8_pilot_training_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipts, indent=2), flush=True)
        return

    if action == "v8_full_ablation":
        pol_src = Path(local_dataset)
        unpol_src = Path(local_unpoliced_dataset)
        assert pol_src.is_file(), f"Missing --local-dataset (policed_grpo.jsonl): {pol_src}"
        assert unpol_src.is_file(), f"Missing --local-unpoliced-dataset (unpoliced_grpo.jsonl): {unpol_src}"
        pol_dst = f"/mnt/halo/datasets/v8/{run_name}_policed.jsonl"
        unpol_dst = f"/mnt/halo/datasets/v8/{run_name}_unpoliced.jsonl"
        up_pol = write_dataset_to_volume.remote(pol_dst, pol_src.read_bytes())
        up_unpol = write_dataset_to_volume.remote(unpol_dst, unpol_src.read_bytes())
        print("Uploaded full Policed & Unpoliced datasets:", json.dumps({"policed": up_pol, "unpoliced": up_unpol}), flush=True)

        h_pol = run_stage2_offline_grpo.spawn(
            f"{run_name}_policed",
            base_model_path,
            pol_dst,
            f"/mnt/halo/checkpoints/{run_name}-policed-r16",
            learning_rate,
            kl_beta,
            stage1_adapter_path,
            num_train_epochs,
            warmup_steps=warmup_steps,
        )
        h_unpol = run_stage2_offline_grpo.spawn(
            f"{run_name}_unpoliced",
            base_model_path,
            unpol_dst,
            f"/mnt/halo/checkpoints/{run_name}-unpoliced-r16",
            learning_rate,
            kl_beta,
            stage1_adapter_path,
            num_train_epochs,
            warmup_steps=warmup_steps,
        )
        receipts = {"upload_policed": up_pol, "upload_unpoliced": up_unpol, "policed": h_pol.get(), "unpoliced": h_unpol.get()}
        if local_out_dir:
            out_p = Path(local_out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "v8_full_ablation_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipts, indent=2), flush=True)
        return

    if action == "v8_single_grpo":
        dst = remote_dataset
        up_res = None
        if local_dataset:
            src = Path(local_dataset)
            assert src.is_file(), f"Missing --local-dataset: {src}"
            dst = dst or f"/mnt/halo/datasets/v8/{run_name}.jsonl"
            up_res = write_dataset_to_volume.remote(dst, src.read_bytes())
        assert dst, "Pass --local-dataset or --remote-dataset"
        ckpt_out = output_dir or f"/mnt/halo/checkpoints/{run_name}-r16"
        res = run_stage2_offline_grpo.remote(
            run_name,
            base_model_path,
            dst,
            ckpt_out,
            learning_rate,
            kl_beta,
            stage1_adapter_path,
            num_train_epochs,
        )
        receipt = {"upload": up_res, "grpo": res}
        if local_out_dir:
            out_p = Path(local_out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / f"{run_name}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)
        return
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
    elif action == "wave4_w3mlp":
        w3mlp_a5 = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-mlp-r16/sft-gemma4-26b-a4b-wcmax-mlp-r16-served-variants/alpha-5"
        merged_w3mlp_a5 = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-w3mlp-a5"
        attn_plus_mlp = ["q_proj", "k_proj", "v_proj", "o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        sync_grpo_dst = "/mnt/halo/datasets/stage2-grpo/grpo_thoughtsync_policed.jsonl"
        up_res = None
        if local_dataset:
            src_p = Path(local_dataset)
            assert src_p.is_file(), f"Missing --local-dataset: {src_p}"
            up_res = write_dataset_to_volume.remote(sync_grpo_dst, src_p.read_bytes())
            print("Uploaded thought-synced GRPO dataset:", json.dumps(up_res), flush=True)
        merge_res = merge_stage1_adapter.remote(w3mlp_a5, merged_w3mlp_a5)
        print("Merged 103/210 w3mlp-a5:", json.dumps(merge_res, indent=2), flush=True)

        kto_h = run_stage2_kto.spawn(
            "w4_w3mlp_editkto_dw135_lr6e6",
            merged_w3mlp_a5,
            "/mnt/halo/datasets/stage2-kto/kto_editonly_policed.jsonl",
            "/mnt/halo/checkpoints/kto-gemma4-26b-a4b-w3mlp-editonly-dw135-lr6e6-r16",
            6.0e-6,
            beta,
            w3mlp_a5,
            attn_plus_mlp,
            1.35,
            1.0,
        )
        grpo_h = run_stage2_offline_grpo.spawn(
            "w4_w3mlp_thoughtsync_grpo_lr6e6",
            merged_w3mlp_a5,
            sync_grpo_dst,
            "/mnt/halo/checkpoints/grpo-gemma4-26b-a4b-w3mlp-thoughtsync-lr6e6-r16",
            6.0e-6,
            0.06,
            w3mlp_a5,
            2.0,
            attn_plus_mlp,
        )
        receipts = {"upload": up_res, "merge": merge_res, "editkto": kto_h.get(), "syncgrpo": grpo_h.get()}
        print(json.dumps(receipts, indent=2), flush=True)
    else:
        raise ValueError(f"Unknown action: {action!r}")
