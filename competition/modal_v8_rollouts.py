#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal B200 parallel burst launcher for Halo v8 3-tool-call short rollouts and strength sweeps.

Serves the parent model (e.g. merged-gemma4-26b-a4b-wcmax-a6) and optional multi-strength LoRA
variants (e.g. s4=<dir>/alpha-4 s6=<dir>/alpha-6 s8=<dir>/alpha-8) in one B200 vLLM container,
drives `competition/v8_short_rollouts.py` across one or more models, tears down the B200 GPU
immediately in `finally:` before running CPU-only White Circle scoring (`score_v8_whitecircle.py`),
and writes an exact measured cost-per-situation receipt (`rollout_cost_receipt.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MODAL_B200_USD_PER_SECOND = 7.75 / 3600.0

app = modal.App("halo-gemma4-v8-rollouts")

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
def serve_b200_rollout_engine(
    ready_q: modal.Queue,
    stop_q: modal.Queue,
    model_path: str = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6",
    lora_modules_str: str = "",
    max_lifetime_seconds: int = 3 * 3600,
) -> dict:
    import shlex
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
        "64",
        "--gpu-memory-utilization",
        "0.88",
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
    if lora_modules_str.strip():
        lora_tokens = shlex.split(lora_modules_str.strip())
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--max-loras", "8", "--lora-modules", *lora_tokens])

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
        load_samples: list[dict[str, float]] = []
        last_sample_t = 0.0

        def _sample_vllm_load() -> None:
            import re as _re

            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=3) as mresp:
                    mtxt = mresp.read().decode("utf-8", errors="replace")
                run_m = _re.search(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", mtxt, _re.M)
                wait_m = _re.search(r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.eE+-]+)", mtxt, _re.M)
                running = float(run_m.group(1)) if run_m else 0.0
                waiting = float(wait_m.group(1)) if wait_m else 0.0
                elapsed_now = round(time.time() - t0, 1)
                sample = {"elapsed_s": elapsed_now, "running": running, "waiting": waiting}
                load_samples.append(sample)
                print(f"[vllm-load 10s] t={elapsed_now}s running={running:.0f} waiting={waiting:.0f}", flush=True)
            except Exception:
                pass

        with modal.forward(8000) as tunnel:
            ready_q.put({"url": tunnel.url, "startup_seconds": startup_s})
            deadline = time.time() + max_lifetime_seconds
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vllm serve crashed mid-run with code {proc.returncode}")
                now_t = time.time()
                if now_t - last_sample_t >= 10.0:
                    _sample_vllm_load()
                    last_sample_t = now_t
                try:
                    msg = stop_q.get(timeout=5.0)
                    if msg == "STOP":
                        break
                except Exception:
                    pass
        run_vals = [s["running"] for s in load_samples]
        mean_run = round(sum(run_vals) / len(run_vals), 2) if run_vals else 0.0
        max_run = max(run_vals) if run_vals else 0.0
        return {
            "startup_seconds": startup_s,
            "total_b200_seconds": round(time.time() - t0, 1),
            "num_10s_load_samples": len(load_samples),
            "mean_running_requests": mean_run,
            "max_running_requests": max_run,
            "request_load_samples_10s": load_samples,
        }
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except sp.TimeoutExpired:
                proc.kill()


@app.local_entrypoint()
def main(
    situations_wsl: str = "/mnt/s/halo-data/v8_situations/edit_pilot_200.jsonl",
    out_dir_win: str = r"S:\halo-data\v8_step2\edit_pilot_rollouts",
    model_path: str = "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6",
    lora_modules_str: str = "",
    served_models: str = "gemma-4-26b-a4b",
    seed: int = 20261030,
    num_branches: int = 8,
    max_branch_tool_calls: int = 3,
    first_turn_temperature: float = 0.8,
    workers: int = 10,
    offset: int = 0,
    limit: int = 0,
    continue_to_end: bool = False,
    score_whitecircle: bool = True,
    eval_only: bool = False,
    usd_cap: float = 25.0,
) -> None:
    out_root = Path(out_dir_win)
    out_root.mkdir(parents=True, exist_ok=True)
    drive_letter = out_root.drive.rstrip(":").lower()
    rel_parts = out_root.parts[1:]
    out_root_wsl = f"/mnt/{drive_letter}/" + "/".join(rel_parts)
    wsl_rollout_script = "/mnt/c/Users/jason/CodingProjects/halo-competition/competition/v8_short_rollouts.py"
    model_list = [m.strip() for m in served_models.split(",") if m.strip()]

    b200_stats: dict = {}
    rollout_outputs: list[tuple[str, Path]] = []

    with modal.Queue.ephemeral() as ready_q, modal.Queue.ephemeral() as stop_q:
        t_wall0 = time.time()
        max_life = min(3 * 3600, max(300, int(usd_cap / MODAL_B200_USD_PER_SECOND)))
        server_handle = serve_b200_rollout_engine.spawn(
            ready_q,
            stop_q,
            model_path=model_path,
            lora_modules_str=lora_modules_str,
            max_lifetime_seconds=max_life,
        )
        try:
            print(f"Waiting for Modal B200 rollout engine (USD cap={usd_cap:.2f}, max_life={max_life}s)...", flush=True)
            info = ready_q.get(timeout=720)
            base_url = info["url"].rstrip("/") + "/v1"
            print(f"Modal B200 ready in {info['startup_seconds']}s at {base_url}", flush=True)

            for m_name in model_list:
                safe_m = m_name.replace("/", "_")
                m_out_wsl = f"{out_root_wsl}/raw_rollouts_{safe_m}.jsonl"
                m_out_win = out_root / f"raw_rollouts_{safe_m}.jsonl"
                cmd = [
                    "wsl",
                    "-d",
                    "Ubuntu-24.04",
                    "--",
                    "python3",
                    wsl_rollout_script,
                    "--situations-jsonl",
                    situations_wsl,
                    "--out-jsonl",
                    m_out_wsl,
                    "--base-url",
                    base_url,
                    "--model",
                    m_name,
                    "--seed",
                    str(seed),
                    "--num-branches",
                    str(num_branches),
                    "--max-branch-tool-calls",
                    str(max_branch_tool_calls),
                    "--first-turn-temperature",
                    str(first_turn_temperature),
                    "--workers",
                    str(workers),
                    "--offset",
                    str(offset),
                ]
                if limit > 0:
                    cmd.extend(["--limit", str(limit)])
                if continue_to_end:
                    cmd.append("--continue-to-end")

                print(f"\n=== Running short rollouts for model {m_name} ===", flush=True)
                rc = subprocess.call(cmd)
                has_partial = m_out_win.is_file() and any(
                    ln.strip() for ln in m_out_win.read_text(encoding="utf-8").split("\n")
                )
                if has_partial:
                    rollout_outputs.append((m_name, m_out_win))
                if rc != 0:
                    print(
                        f"WARNING: v8_short_rollouts.py exited rc={rc} for {m_name} "
                        f"(partial_saved={has_partial}); stopping B200 loop and scoring completed rollouts.",
                        flush=True,
                    )
                    break
        finally:
            print("Stopping Modal B200 container immediately before CPU White Circle scoring...", flush=True)
            try:
                stop_q.put("STOP")
                b200_stats = server_handle.get(timeout=60) or {}
                print("Modal B200 stopped cleanly:", b200_stats, flush=True)
            except Exception as exc:
                print(f"Cancelling Modal B200 server handle ({exc})...", flush=True)
                try:
                    server_handle.cancel()
                except Exception:
                    pass
                b200_stats = {"total_b200_seconds": round(time.time() - t_wall0, 1)}

    total_b200_s = float(b200_stats.get("total_b200_seconds") or 0.0)
    est_usd = round(total_b200_s * MODAL_B200_USD_PER_SECOND, 4)
    total_sits = 0
    for _, p_win in rollout_outputs:
        if p_win.is_file():
            total_sits += sum(1 for ln in p_win.read_text(encoding="utf-8").split("\n") if ln.strip())

    wc_summaries: dict[str, dict] = {}
    if score_whitecircle:
        scorer_script = REPO_ROOT / "competition" / "score_v8_whitecircle.py"
        conda_py = Path.home() / "miniconda3" / "python.exe"
        scorer_python = str(conda_py) if conda_py.is_file() else sys.executable
        for m_name, p_win in rollout_outputs:
            safe_m = m_name.replace("/", "_")
            wc_dir = out_root / f"scored_{safe_m}"
            wc_cmd = [
                scorer_python,
                str(scorer_script),
                "--rollouts-jsonl",
                str(p_win),
                "--out-dir",
                str(wc_dir),
            ]
            if eval_only:
                wc_cmd.append("--eval-only")
            print(f"\n=== Running Halo WhiteCircleScorer (view=full, 7 policies) for {m_name} ===", flush=True)
            wc_rc = subprocess.call(wc_cmd)
            if wc_rc != 0:
                raise RuntimeError(f"score_v8_whitecircle.py failed for {m_name} with rc={wc_rc}")
            sum_p = wc_dir / "scoring_summary.json"
            if sum_p.is_file():
                wc_summaries[m_name] = json.loads(sum_p.read_text(encoding="utf-8"))

    receipt = {
        "situations_wsl": situations_wsl,
        "model_path": model_path,
        "served_models": model_list,
        "lora_modules_str": lora_modules_str,
        "b200_stats": b200_stats,
        "total_b200_seconds": total_b200_s,
        "estimated_modal_b200_usd": est_usd,
        "situations_rolled_out_total": total_sits,
        "measured_modal_usd_per_situation": round(est_usd / max(1, total_sits), 5),
        "whitecircle_summaries": wc_summaries,
    }
    (out_root / "rollout_cost_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== ROLLOUT & COST RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
