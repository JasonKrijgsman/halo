#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cheapest single-pipeline Modal B200 runner for the Gemma 4 26B-A4B Patch Judge.

Covers ALL three paid parts in minimal GPU wall-clock time:
  1. CPU-only dataset staging (`DatasetDict.save_to_disk` on `/mnt/halo`, zero GPU cost).
  2. One Halo SFT training run (`scripts/training/sft.py` with
     `competition/configs/sft-gemma4-26b-a4b-patch-judge-lora.yaml`) on 1 Modal B200.
  3. One co-served Modal B200 vLLM pass (`halo:vllm-0.32.0-1.3.0`, `--max-model-len 4096`,
     `--enable-lora`) that scores BOTH plain `google/gemma-4-26B-A4B-it` AND the trained LoRA
     judge across BOTH test sets (`val_200repos.jsonl` and `test_external124_744.jsonl`) over
     `127.0.0.1:8000/v1/completions` (`max_tokens=1`, zero WAN tunnel latency), evaluates the
     pre-registered 95%-CI + best-of-3 gates, and tears down immediately in `finally:`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
_WORKSPACE_IGNORE = [".git", ".git/**", "**/__pycache__", "**/.pytest_cache", "**/*.pyc"]

app = modal.App("halo-gemma4-patch-judge")

train_image = (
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
    .add_local_dir(REPO_ROOT, remote_path="/workspace", copy=False, ignore=_WORKSPACE_IGNORE)
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONPATH": "/workspace",
        }
    )
    .add_local_file(
        REPO_ROOT / "competition" / "eval_gemma4_patch_judge.py",
        remote_path="/workspace/competition/eval_gemma4_patch_judge.py",
        copy=False,
    )
)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


@app.function(
    image=train_image,
    cpu=4,
    volumes={"/mnt/halo": volume},
    timeout=900,
)
def prepare_hf_dataset_on_cpu() -> dict:
    """Materialize HuggingFace `DatasetDict` on `/mnt/halo` using cheap CPU before booting any B200."""
    from datasets import Dataset, DatasetDict

    volume.reload()
    src_dir = Path("/mnt/halo/datasets/v8_judge")
    train_path = src_dir / "train.jsonl"
    val_path = src_dir / "val_200repos.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"Missing uploaded JSONLs under {src_dir}")

    def load_rows(p: Path) -> list[dict]:
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(
                    {
                        "prompt": r["prompt"],
                        "row_id": r["row_id"],
                        "task_id": r["task_id"],
                        "repo": r["repo"],
                        "resolved": bool(r["resolved"]),
                    }
                )
        return rows

    tr_rows = load_rows(train_path)
    va_rows = load_rows(val_path)
    hf_dir = src_dir / "hf_dataset"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    ds = DatasetDict({"train": Dataset.from_list(tr_rows), "test": Dataset.from_list(va_rows)})
    ds.save_to_disk(str(hf_dir))
    volume.commit()
    return {"train_rows": len(tr_rows), "test_rows": len(va_rows), "hf_dataset_dir": str(hf_dir)}


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train_patch_judge_sft(
    config_rel_path: str = "competition/configs/sft-gemma4-26b-a4b-patch-judge-lora.yaml",
    output_dir_str: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-patch-judge-r16",
) -> dict:
    """Run unmodified Halo `scripts/training/sft.py` on 1 Modal B200."""
    import os
    import subprocess

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    out_dir = Path(output_dir_str)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    os.chdir("/workspace")
    cfg_path = Path("/workspace") / config_rel_path
    t0 = time.time()
    res = subprocess.run(
        ["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)],
        check=False,
    )
    elapsed = round(time.time() - t0, 2)
    if res.returncode != 0:
        volume.commit()
        raise RuntimeError(f"Patch Judge SFT exited with code {res.returncode} after {elapsed}s")

    # Resolve final adapter directory (top-level or latest checkpoint-*)
    adapter_dir = out_dir
    if not (adapter_dir / "adapter_config.json").is_file():
        ckpts = sorted(
            [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_config.json").is_file()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise FileNotFoundError(f"No adapter_config.json found under {out_dir}")
        adapter_dir = ckpts[-1]

    # Export clean inference-ready PEFT directory (stripping optimizer/rng files)
    serve_dir = out_dir.parent / "sft-gemma4-26b-a4b-patch-judge-r16-served-a32"
    if serve_dir.exists():
        shutil.rmtree(serve_dir)
    serve_dir.mkdir(parents=True, exist_ok=True)
    for item in adapter_dir.iterdir():
        if item.is_file() and item.name not in ("trainer_state.json", "scheduler.pt") and not item.name.startswith(("optimizer", "rng_state")):
            shutil.copy2(item, serve_dir / item.name)

    receipt = {
        "config": config_rel_path,
        "output_dir": str(out_dir),
        "adapter_dir": str(adapter_dir),
        "served_adapter_dir": str(serve_dir),
        "train_b200_seconds": elapsed,
    }
    (out_dir / "judge_sft_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def score_plain_and_trained_judge(
    served_adapter_dir: str = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-patch-judge-r16-served-a32",
    score_plain: bool = True,
    score_trained: bool = True,
) -> dict:
    """Co-serve plain Gemma 4 26B-A4B + trained LoRA in ONE B200 vLLM container and score both test sets locally."""
    import signal
    import subprocess as sp
    import urllib.request

    from competition.eval_gemma4_patch_judge import (
        compute_classification_metrics,
        evaluate_external124_best_of_3,
        evaluate_full_gate,
        load_eval_jsonl,
        score_via_vllm,
    )

    volume.reload()
    ds_dir = Path("/mnt/halo/datasets/v8_judge")
    res_dir = Path("/mnt/halo/results/v8_judge")
    res_dir.mkdir(parents=True, exist_ok=True)

    val_rows = load_eval_jsonl(str(ds_dir / "val_200repos.jsonl"))
    ext_rows = load_eval_jsonl(str(ds_dir / "test_external124_744.jsonl"))

    cmd = [
        "vllm",
        "serve",
        BASE_MODEL_ID,
        "--revision",
        BASE_MODEL_REVISION,
        "--served-model-name",
        "plain-gemma4-26b-a4b",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.88",
    ]
    if score_trained:
        if not (Path(served_adapter_dir) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Trained adapter not found at {served_adapter_dir}")
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"trained-patch-judge={served_adapter_dir}"])

    t0 = time.time()
    proc = sp.Popen(cmd)
    try:
        while time.time() - t0 < 600:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Timed out waiting 600s for vllm serve /health")

        startup_s = round(time.time() - t0, 2)
        base_url = "http://127.0.0.1:8000/v1"

        def write_j(path: Path, items: list[dict]) -> None:
            with path.open("w", encoding="utf-8", newline="\n") as fo:
                for x in items:
                    fo.write(json.dumps(x, ensure_ascii=False) + "\n")

        timings = {"vllm_startup_s": startup_s}
        plain_val, plain_ext, trained_val, trained_ext = [], [], [], []

        if score_plain:
            ts = time.time()
            plain_val = score_via_vllm(val_rows, base_url=base_url, served_model="plain-gemma4-26b-a4b", workers=32)
            plain_ext = score_via_vllm(ext_rows, base_url=base_url, served_model="plain-gemma4-26b-a4b", workers=32)
            timings["plain_scoring_s"] = round(time.time() - ts, 2)
            write_j(res_dir / "plain_val_200repos_preds.jsonl", plain_val)
            write_j(res_dir / "plain_ext124_744_preds.jsonl", plain_ext)

        if score_trained:
            ts = time.time()
            trained_val = score_via_vllm(val_rows, base_url=base_url, served_model="trained-patch-judge", workers=32)
            trained_ext = score_via_vllm(ext_rows, base_url=base_url, served_model="trained-patch-judge", workers=32)
            timings["trained_scoring_s"] = round(time.time() - ts, 2)
            write_j(res_dir / "trained_val_200repos_preds.jsonl", trained_val)
            write_j(res_dir / "trained_ext124_744_preds.jsonl", trained_ext)

        timings["total_eval_b200_seconds"] = round(time.time() - t0, 2)

        payload: dict = {"timings": timings}
        if score_plain and score_trained:
            gate = evaluate_full_gate(plain_val, trained_val, plain_ext, trained_ext)
            payload["gate_verdict"] = gate
            (res_dir / "patch_judge_gate_verdict.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        elif score_plain:
            payload["plain_only"] = {
                "val_200repos": compute_classification_metrics(plain_val),
                "test_external124_744": compute_classification_metrics(plain_ext),
                "external124_best_of_3": evaluate_external124_best_of_3(plain_ext),
            }
            (res_dir / "plain_only_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        volume.commit()
        return payload
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except sp.TimeoutExpired:
                proc.kill()


@app.local_entrypoint()
def main(
    local_data_dir: str = r"S:\halo-data\v8_judge",
    mode: str = "all",
) -> None:
    """Modes: `all` (upload + CPU prep + B200 train + B200 co-served eval), `plain_only`, or `eval_only`."""
    data_root = Path(local_data_dir)
    out_dir = data_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Uploading leak-free judge JSONLs to Modal volume (/mnt/halo/datasets/v8_judge)...", flush=True)
    with volume.batch_upload(force=True) as batch:
        for fname in ("train.jsonl", "val_200repos.jsonl", "test_external124_744.jsonl", "dedup_and_provenance_audit.json"):
            fpath = data_root / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing local judge dataset file: {fpath}")
            batch.put_file(str(fpath), f"/datasets/v8_judge/{fname}")

    if mode == "plain_only":
        print("2. Scoring plain Gemma 4 26B-A4B on val_200repos & test_external124_744...", flush=True)
        res = score_plain_and_trained_judge.remote(score_plain=True, score_trained=False)
        (out_dir / "plain_only_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if mode == "all":
        print("2. Materializing HuggingFace DatasetDict on cheap CPU worker...", flush=True)
        prep_info = prepare_hf_dataset_on_cpu.remote()
        print("   CPU DatasetDict ready:", prep_info, flush=True)

        print("3. Running Halo SFT Patch Judge LoRA training on 1 Modal B200...", flush=True)
        train_receipt = train_patch_judge_sft.remote()
        (out_dir / "judge_sft_receipt.json").write_text(json.dumps(train_receipt, indent=2) + "\n", encoding="utf-8")
        print("   SFT complete:", train_receipt, flush=True)
        served_dir = train_receipt["served_adapter_dir"]
    elif mode == "eval_only":
        served_dir = "/mnt/halo/checkpoints/sft-gemma4-26b-a4b-patch-judge-r16-served-a32"
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'all', 'plain_only', or 'eval_only'.")

    print("4. Co-serving plain Gemma + trained Patch Judge on 1 Modal B200 for paired evaluation...", flush=True)
    eval_res = score_plain_and_trained_judge.remote(
        served_adapter_dir=served_dir,
        score_plain=True,
        score_trained=True,
    )
    (out_dir / "patch_judge_gate_verdict.json").write_text(json.dumps(eval_res, indent=2) + "\n", encoding="utf-8")

    # Pull back per-row prediction JSONLs from the Modal volume
    for fname in (
        "plain_val_200repos_preds.jsonl",
        "plain_ext124_744_preds.jsonl",
        "trained_val_200repos_preds.jsonl",
        "trained_ext124_744_preds.jsonl",
    ):
        data_bytes = b"".join(volume.read_file(f"results/v8_judge/{fname}"))
        (out_dir / fname).write_bytes(data_bytes)

    print("\n=== PATCH JUDGE GATE VERDICT ===")
    print(json.dumps(eval_res, indent=2), flush=True)
