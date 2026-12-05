#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Launch Stage 1 Gemma 4 26B-A4B surgical edit-span LoRA SFT on Modal B200 GPUs."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "competition" / "configs"

app = modal.App("halo-gemma4-26b-a4b-stage1-sft")

blackwell_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(CONFIGS_DIR), remote_path="/opt/competition-configs")
)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


def _stage_preprocessed_dataset(hf_dataset_repo: str, volume_dataset_subdir: str) -> Path:
    local_target = Path("/tmp/gemma4-26b-a4b-repair-sft/preprocessed")
    if local_target.exists():
        shutil.rmtree(local_target)
    local_target.parent.mkdir(parents=True, exist_ok=True)

    vol_source = Path("/mnt/halo") / volume_dataset_subdir
    if (vol_source / "metadata.json").is_file():
        shutil.copytree(vol_source, local_target)
        return local_target

    if not hf_dataset_repo:
        raise FileNotFoundError(
            f"No staged dataset at {vol_source} and no --hf-dataset-repo provided."
        )

    subprocess.run(
        [
            "hf",
            "download",
            hf_dataset_repo,
            "--repo-type",
            "dataset",
            "--local-dir",
            str(local_target),
        ],
        check=True,
    )
    return local_target


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage1_ep1_lora(
    run_name: str = "stage1-ep1-attn-lora-seed42",
    seed: int = 42,
    hf_dataset_repo: str = "",
    volume_dataset_subdir: str = "datasets/gemma4-26b-a4b-repair-sft/preprocessed",
    hub_model_id: str = "",
) -> dict[str, str | int]:
    for subdir in ("hf", "hf/datasets", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    _stage_preprocessed_dataset(hf_dataset_repo, volume_dataset_subdir)
    out_dir = f"/mnt/halo/checkpoints/{run_name}"

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/workspace/scripts/training/sft.py",
        "/opt/competition-configs/sft-gemma4-26b-a4b-repair-lora.yaml",
        f"--output_dir={out_dir}",
        f"--seed={seed}",
        "--report_to=none",
    ]
    if hub_model_id:
        cmd.extend(
            [
                "--push_to_hub=true",
                f"--hub_model_id={hub_model_id}",
                "--hub_private_repo=true",
            ]
        )

    result = subprocess.run(cmd, cwd="/workspace", check=False)
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Stage 1 EP=1 LoRA SFT exited with code {result.returncode}.")
    return {"status": "ok", "output_dir": out_dir, "seed": seed, "gpus": 1}


@app.function(
    image=blackwell_image,
    gpu="B200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage1_ep2_expert_lora(
    run_name: str = "stage1-ep2-expert-lora-seed42",
    seed: int = 42,
    hf_dataset_repo: str = "",
    volume_dataset_subdir: str = "datasets/gemma4-26b-a4b-repair-sft/preprocessed",
) -> dict[str, str | int]:
    for subdir in ("hf", "hf/datasets", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    _stage_preprocessed_dataset(hf_dataset_repo, volume_dataset_subdir)
    out_dir = f"/mnt/halo/checkpoints/{run_name}"

    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "/workspace/scripts/training/sft.py",
        "/opt/competition-configs/sft-gemma4-26b-a4b-repair-ep2-expert-lora.yaml",
        f"--output_dir={out_dir}",
        f"--seed={seed}",
        "--report_to=none",
    ]

    result = subprocess.run(cmd, cwd="/workspace", check=False)
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Stage 1 EP=2 expert LoRA SFT exited with code {result.returncode}.")
    return {"status": "ok", "output_dir": out_dir, "seed": seed, "gpus": 2}


@app.local_entrypoint()
def main(
    mode: str = "ep1",
    run_name: str = "",
    seed: int = 42,
    hf_dataset_repo: str = "",
    hub_model_id: str = "",
) -> None:
    if mode == "ep1":
        chosen_name = run_name or f"stage1-ep1-attn-lora-seed{seed}"
        summary = run_stage1_ep1_lora.remote(
            run_name=chosen_name,
            seed=seed,
            hf_dataset_repo=hf_dataset_repo,
            hub_model_id=hub_model_id,
        )
    elif mode == "ep2":
        chosen_name = run_name or f"stage1-ep2-expert-lora-seed{seed}"
        summary = run_stage1_ep2_expert_lora.remote(
            run_name=chosen_name,
            seed=seed,
            hf_dataset_repo=hf_dataset_repo,
        )
    else:
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'ep1' or 'ep2'.")
    print(summary)
