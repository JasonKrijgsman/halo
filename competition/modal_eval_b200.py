#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal B200 vLLM server + tunnel runner for scoring Gemma 4 26B-A4B on external124 (3 seeds).

Starts one Modal B200 container from Halo's official vLLM image (`halo:vllm-0.32.0-1.3.0`),
exposes an ephemeral TLS tunnel via `modal.forward(8000)`, runs a 2-task non-blind dev60 smoke check
followed by the requested seeds of `competition/eval_gemma4_external124.py`, and tears down the B200
immediately in `finally:` so zero idle GPU seconds ever accrue.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

app = modal.App("halo-gemma4-b200-eval")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_file(
        REPO_ROOT / "competition" / "configs" / "gemma4-served-thinking.jinja",
        remote_path="/tmp/gemma4-served-thinking.jinja",
        copy=False,
    )
)

volume = modal.Volume.from_name("halo-gemma4-runs", create_if_missing=True, version=2)


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def serve_b200_tunnel(
    ready_q: modal.Queue,
    stop_q: modal.Queue,
    model_path: str = "google/gemma-4-26B-A4B-it",
    adapter_spec: str = "",
    max_lifetime_seconds: int = 3 * 3600,
) -> dict:
    import signal
    import subprocess as sp
    import urllib.request

    volume.reload()
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name",
        "gemma-4-26b-a4b",
        "--host",
        "0.0.0.0",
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
        "32768",
        "--max-num-seqs",
        "16",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/tmp/gemma4-served-thinking.jinja",
    ]
    if model_path == "google/gemma-4-26B-A4B-it":
        cmd.extend(["--revision", BASE_MODEL_REVISION])
    if adapter_spec:
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", adapter_spec])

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
            raise TimeoutError("Timed out waiting 600s for vllm serve /health on Modal B200")

        startup_s = round(time.time() - t0, 1)
        with modal.forward(8000) as tunnel:
            ready_q.put({"url": tunnel.url, "startup_seconds": startup_s})
            deadline = time.time() + max_lifetime_seconds
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vllm serve crashed mid-run with code {proc.returncode}")
                try:
                    msg = stop_q.get(timeout=5.0)
                    if msg == "STOP":
                        break
                except Exception:
                    pass
        return {"startup_seconds": startup_s, "total_b200_seconds": round(time.time() - t0, 1)}
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except sp.TimeoutExpired:
                proc.kill()


@app.local_entrypoint()
def main(
    served_model: str = "gemma-4-26b-a4b",
    model_path: str = "google/gemma-4-26B-A4B-it",
    adapter_spec: str = "",
    seeds: str = "20261030,20261031,20261101",
    workers: int = 8,
    out_tag: str = "external124_baseline_plain26b",
    skip_smoke: bool = False,
    smoke_only: bool = False,
) -> None:
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    wsl_eval_script = "/mnt/c/Users/jason/CodingProjects/halo-competition/competition/eval_gemma4_external124.py"
    win_out_root = Path(r"S:\halo-data\v8_step1") / out_tag
    win_out_root.mkdir(parents=True, exist_ok=True)
    wsl_out_root = f"/mnt/s/halo-data/v8_step1/{out_tag}"

    with modal.Queue.ephemeral() as ready_q, modal.Queue.ephemeral() as stop_q:
        server_handle = serve_b200_tunnel.spawn(
            ready_q,
            stop_q,
            model_path=model_path,
            adapter_spec=adapter_spec,
        )
        try:
            print("Waiting for Modal B200 vLLM server startup...", flush=True)
            info = ready_q.get(timeout=720)
            base_url = info["url"].rstrip("/") + "/v1"
            print(f"Modal B200 vLLM ready in {info['startup_seconds']}s at {base_url}", flush=True)

            if not skip_smoke:
                print("Running 2-task non-blind dev60 smoke check first...", flush=True)
                smoke_cmd = [
                    "wsl", "-d", "Ubuntu-24.04", "--", "python3", wsl_eval_script,
                    "--model", served_model,
                    "--base-url", base_url,
                    "--seed", str(seed_list[0]),
                    "--workers", "2",
                    "--smoke-dev2",
                    "--output-dir", f"{wsl_out_root}/smoke_dev2",
                ]
                smoke_res = subprocess.run(smoke_cmd, check=False)
                if smoke_res.returncode != 0:
                    raise RuntimeError(f"2-task dev60 smoke check failed (rc={smoke_res.returncode}); aborting before external124!")
                if smoke_only:
                    print("Smoke-only mode succeeded!", flush=True)
                    return

            seed_summaries = []
            for sd in seed_list:
                print(f"\n=== Running blind external124 seed {sd} ({workers} workers) ===", flush=True)
                cmd = [
                    "wsl", "-d", "Ubuntu-24.04", "--", "python3", wsl_eval_script,
                    "--model", served_model,
                    "--base-url", base_url,
                    "--seed", str(sd),
                    "--workers", str(workers),
                    "--output-dir", f"{wsl_out_root}/seed_{sd}",
                ]
                res = subprocess.run(cmd, check=False)
                sum_file = win_out_root / f"seed_{sd}" / "summary.json"
                if sum_file.is_file():
                    seed_summaries.append(json.loads(sum_file.read_text(encoding="utf-8")))
                if res.returncode != 0:
                    raise RuntimeError(f"Seed {sd} exited with code {res.returncode}")

            passes_list = [s["passed"] for s in seed_summaries]
            agg = {
                "out_tag": out_tag,
                "served_model": served_model,
                "model_path": model_path,
                "adapter_spec": adapter_spec,
                "repeats": len(seed_summaries),
                "seeds": seed_list,
                "passes_per_seed": passes_list,
                "mean_passes": round(sum(passes_list) / max(1, len(passes_list)), 4),
                "mean_pass_rate_pct": round(100.0 * sum(passes_list) / max(1, 124 * len(passes_list)), 4),
                "seed_summaries": seed_summaries,
            }
            (win_out_root / "aggregate_3seed_summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
            print("\n=== AGGREGATE 3-SEED SUMMARY ===")
            print(json.dumps(agg, indent=2), flush=True)
        finally:
            print("Signalling Modal B200 vLLM container to stop immediately...", flush=True)
            try:
                stop_q.put("STOP")
                srv_stats = server_handle.get(timeout=60)
                print("Modal B200 container stopped cleanly:", srv_stats, flush=True)
            except Exception as exc:
                print(f"Stopping server handle via cancel ({exc})...", flush=True)
                try:
                    server_handle.cancel()
                except Exception:
                    pass
