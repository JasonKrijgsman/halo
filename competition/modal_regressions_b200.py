#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal B200 runner for general capability regressions (GSM8K + CodeContests) on wcmax-a6.

Reuses Halo's official vLLM image (`halo:vllm-0.32.0-1.3.0`), enforces a hard 2,215-second
container timeout (`<= USD 4.00` at Modal B200 `$6.50/hr`), runs `eval_regressions_gsm8k_code.py`
with the exact same seed (`20261030`), item limits (`250` GSM8K, `165` CodeContests), and chat
template as `regressions_baseline_plain26b`, computes paired item-level McNemar comparisons, and
tears down the B200 container immediately in `finally:` so zero idle GPU seconds ever accrue.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DEFAULT_WCMAX_ADAPTER_SPEC = (
    "wcmax-a6=/mnt/halo/checkpoints/sft-gemma4-26b-a4b-wcmax-r16/"
    "sft-gemma4-26b-a4b-wcmax-r16-served-variants/alpha-6"
)
# Hard ceiling for resumed CodeContests pass: 1,800s * ($6.50 / 3600s) = $3.25
# (+ $0.6583 completed GSM8K pass = <= $3.91 total <= $4.00 approved cap)
HARD_B200_TIMEOUT_SECONDS = 1800
PRIOR_GSM8K_B200_SECONDS = 364.62

app = modal.App("halo-gemma4-b200-regressions")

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


def _exact_mcnemar_two_sided(b_wins: int, c_wins: int) -> float:
    n = b_wins + c_wins
    if n == 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def _compute_paired_regression_report(plain_dir: Path, cand_dir: Path) -> dict:
    report: dict = {}
    for bench, fname, key_ok in [
        ("gsm8k", "gsm8k_results.jsonl", "correct"),
        ("code_contests", "code_contests_results.jsonl", "passed"),
    ]:
        p_file = plain_dir / fname
        c_file = cand_dir / fname
        if not (p_file.is_file() and c_file.is_file()):
            continue
        p_map = {
            int(r["index"]): bool(r[key_ok])
            for ln in p_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
            for r in [json.loads(ln)]
        }
        c_map = {
            int(r["index"]): bool(r[key_ok])
            for ln in c_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
            for r in [json.loads(ln)]
        }
        shared = sorted(set(p_map) & set(c_map))
        p_pass = sum(1 for i in shared if p_map[i])
        c_pass = sum(1 for i in shared if c_map[i])
        c_wins = sum(1 for i in shared if c_map[i] and not p_map[i])
        p_wins = sum(1 for i in shared if p_map[i] and not c_map[i])
        both = sum(1 for i in shared if p_map[i] and c_map[i])
        report[bench] = {
            "items": len(shared),
            "plain_passed": p_pass,
            "plain_pct": round(100.0 * p_pass / max(1, len(shared)), 2),
            "wcmax_a6_passed": c_pass,
            "wcmax_a6_pct": round(100.0 * c_pass / max(1, len(shared)), 2),
            "delta_items": c_pass - p_pass,
            "delta_pp": round(100.0 * (c_pass - p_pass) / max(1, len(shared)), 2),
            "wcmax_a6_wins": c_wins,
            "plain_wins": p_wins,
            "both_pass": both,
            "mcnemar_exact_p_two_sided": _exact_mcnemar_two_sided(p_wins, c_wins),
        }
    return report


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=HARD_B200_TIMEOUT_SECONDS,
)
def serve_b200_regressions_tunnel(
    ready_q: modal.Queue,
    stop_q: modal.Queue,
    model_path: str = "google/gemma-4-26B-A4B-it",
    adapter_spec: str = DEFAULT_WCMAX_ADAPTER_SPEC,
    max_lifetime_seconds: int = 2100,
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
        "16384",
        "--max-num-seqs",
        "24",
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
        while time.time() - t0 < 540:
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
            raise TimeoutError("Timed out waiting 540s for vllm serve /health on Modal B200")

        startup_s = round(time.time() - t0, 1)
        with modal.forward(8000) as tunnel:
            ready_q.put({"url": tunnel.url, "startup_seconds": startup_s})
            deadline = time.time() + max_lifetime_seconds
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vllm serve crashed mid-run with code {proc.returncode}")
                try:
                    msg = stop_q.get(timeout=4.0)
                    if msg == "STOP":
                        break
                except Exception:
                    pass
        total_s = round(time.time() - t0, 2)
        return {
            "startup_seconds": startup_s,
            "total_b200_seconds": total_s,
            "estimated_usd_at_6p50_per_hr": round(total_s * 6.50 / 3600.0, 4),
        }
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                proc.kill()


@app.local_entrypoint()
def main(
    served_model: str = "wcmax-a6",
    model_path: str = "google/gemma-4-26B-A4B-it",
    adapter_spec: str = DEFAULT_WCMAX_ADAPTER_SPEC,
    seed: int = 20261030,
    gsm8k_limit: int = 250,
    code_contests_limit: int = 165,
    workers: int = 16,
    out_dir_str: str = r"S:\halo-data\v8_step4\regressions_locked_winner",
) -> None:
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_script = REPO_ROOT / "competition" / "eval_regressions_gsm8k_code.py"

    with modal.Queue.ephemeral() as ready_q, modal.Queue.ephemeral() as stop_q:
        server_handle = serve_b200_regressions_tunnel.spawn(
            ready_q,
            stop_q,
            model_path=model_path,
            adapter_spec=adapter_spec,
        )
        srv_stats = None
        try:
            print("Waiting for Modal B200 vLLM server startup for wcmax-a6 regressions...", flush=True)
            info = ready_q.get(timeout=600)
            base_url = info["url"].rstrip("/") + "/v1"
            print(f"Modal B200 vLLM ready in {info['startup_seconds']}s at {base_url}", flush=True)

            cmd = [
                sys.executable,
                str(eval_script),
                "--base-url",
                base_url,
                "--model",
                served_model,
                "--output-dir",
                str(out_dir),
                "--seed",
                str(seed),
                "--gsm8k-limit",
                str(gsm8k_limit),
                "--code-contests-limit",
                str(code_contests_limit),
                "--workers",
                str(workers),
            ]
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"eval_regressions_gsm8k_code.py failed with rc={res.returncode}")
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

        plain_dir = Path(r"S:\halo-data\v8_step1\regressions_baseline_plain26b")
        paired = _compute_paired_regression_report(plain_dir, out_dir)
        combined_s = round(PRIOR_GSM8K_B200_SECONDS + float((srv_stats or {}).get("total_b200_seconds") or 0.0), 2)
        combined_stats = {
            "gsm8k_pass_b200_seconds": PRIOR_GSM8K_B200_SECONDS,
            "code_contests_pass_b200_stats": srv_stats,
            "total_b200_seconds": combined_s,
            "estimated_usd_at_6p50_per_hr": round(combined_s * 6.50 / 3600.0, 4),
        }
        receipt = {
            "served_model": served_model,
            "adapter_spec": adapter_spec,
            "seed": seed,
            "b200_stats": combined_stats,
            "paired_vs_plain": paired,
        }
        (out_dir / "paired_vs_plain_regressions.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        print("=== PAIRED REGRESSION RECEIPT ===")
        print(json.dumps(receipt, indent=2), flush=True)
