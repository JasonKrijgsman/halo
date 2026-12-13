#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluation harness for Gemma 4 26B-A4B on blind `fresh300` (`ft-gemma`).

Scores both the base model (`google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
and the submitted checkpoint (`JasonKrijgsman/gemma-4-26b-a4b-halo-swe`, `wcmax-a6`, served at `lora_alpha=6`)
for one paired 300-task seed per invocation (~85 minutes on 1x B200; pass `--seed 20261030`, `20261031`,
`20261101` to run all 3 paired seeds). Public evaluation bundles and PEFT adapters fetch with `token=False`
(falling back to ambient HF credentials if gated), upstream base weights resolve from local HF cache or
ambient HF token before falling back to `token=False`, and `bwrap` (`bubblewrap`) task sandboxes execute
offline with `--clearenv` (zero Docker requirement, zero credentials inside task sandboxes).

Example (`finetune.eval_command` / `run.command`):
    python competition/eval_gemma4_fresh300.py \
        --protocol competition/locks/fresh300.json \
        --side both \
        --sandbox auto \
        --output-dir /tmp/halo-gemma4-fresh300
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition import eval_gemma4_external124 as swe_eval  # noqa: E402
from competition import standalone_swe_runner as swe_standalone  # noqa: E402

DEFAULT_PROTOCOL = REPO_ROOT / "competition" / "locks" / "fresh300.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL, help="Protocol lock JSON path.")
    ap.add_argument("--side", default="both", choices=["both", "baseline", "trained"], help="Which model(s) to score.")
    ap.add_argument("--sandbox", default="auto", choices=["auto", "bwrap", "docker", "local-venv"], help="Sandbox tier.")
    ap.add_argument("--seed", type=int, default=None, help="Override protocol default seed.")
    ap.add_argument("--limit", type=int, default=None, help="Optional task limit for fast clean-room verification.")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent evaluation workers.")
    ap.add_argument("--real-minutes", type=float, default=15.0, help="Hard per-task wall-clock timeout in minutes.")
    ap.add_argument("--base-url", default=None, help="Optional running OpenAI-compatible /v1 endpoint co-serving models.")
    ap.add_argument("--port", type=int, default=8000, help="Local vLLM port when --base-url is omitted.")
    ap.add_argument("--bundle-dir", type=Path, default=None, help="Optional pre-staged local evaluation bundle directory.")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Cache directory outside repository tree.")
    ap.add_argument("--trained-checkpoint", default=None, help="Override trained checkpoint HF repo or local path.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory outside repository tree.")
    return ap.parse_args(argv)


def _compute_paired_summary(
    baseline_dir: Path | None,
    trained_dir: Path | None,
    protocol: dict[str, Any],
    seed: int,
    sandbox_resolved: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    b_sum = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8")) if (baseline_dir and (baseline_dir / "summary.json").is_file()) else None
    t_sum = json.loads((trained_dir / "summary.json").read_text(encoding="utf-8")) if (trained_dir and (trained_dir / "summary.json").is_file()) else None

    paired_detail: dict[str, Any] = {}
    if baseline_dir and trained_dir:
        b_rows = {r["task_id"]: r for r in swe_eval.read_jsonl(baseline_dir / "results.jsonl")}
        t_rows = {r["task_id"]: r for r in swe_eval.read_jsonl(trained_dir / "results.jsonl")}
        common = sorted(set(b_rows) & set(t_rows))
        t_wins = sum(1 for k in common if t_rows[k].get("outcome") == "pass" and b_rows[k].get("outcome") != "pass")
        b_wins = sum(1 for k in common if b_rows[k].get("outcome") == "pass" and t_rows[k].get("outcome") != "pass")
        both_pass = sum(1 for k in common if b_rows[k].get("outcome") == "pass" and t_rows[k].get("outcome") == "pass")
        paired_detail = {
            "paired_tasks": len(common),
            "baseline_passed": b_sum["passed"] if b_sum else 0,
            "trained_passed": t_sum["passed"] if t_sum else 0,
            "gain_tasks": (t_sum["passed"] - b_sum["passed"]) if (b_sum and t_sum) else None,
            "trained_wins": t_wins,
            "baseline_wins": b_wins,
            "both_pass": both_pass,
            "baseline_zero_byte_patches": b_sum["runs_without_patch"] if b_sum else None,
            "trained_zero_byte_patches": t_sum["runs_without_patch"] if t_sum else None,
        }

    return {
        "finished_utc": swe_eval.utc_now(),
        "benchmark": protocol.get("benchmark", "fresh300_seed20261210"),
        "seed": seed,
        "sandbox_backend": sandbox_resolved,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "baseline": b_sum,
        "trained": t_sum,
        "paired": paired_detail,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = swe_eval.reject_inside_repo(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        swe_eval.reject_inside_repo(args.cache_dir)

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else protocol.get("default_seed", 20261030))
    base_model = str(protocol.get("base_model", swe_eval.BASE_MODEL_ID))
    trained_ckpt = str(args.trained_checkpoint or protocol.get("trained_checkpoint", "JasonKrijgsman/gemma-4-26b-a4b-halo-swe"))
    eval_hf_repo = str(protocol.get("eval_hf_repo", "JasonKrijgsman/halo-gemma4-fresh300-eval"))
    tasks_file = str(protocol.get("tasks_file", "tasks.jsonl"))
    sandbox_resolved = swe_standalone.resolve_sandbox_backend(args.sandbox)

    # Ensure bundle is cached once upfront with token=False before starting GPU serving
    bundle_dir = swe_standalone.ensure_public_eval_bundle(
        args.bundle_dir,
        tasks_file,
        eval_hf_repo=eval_hf_repo,
        cache_dir=args.cache_dir,
    )

    t0 = time.monotonic()
    vllm_proc: subprocess.Popen | None = None
    try:
        base_url = args.base_url
        if base_url is None:
            # Co-serve BOTH base model (`gemma-4-26b-a4b`) and trained LoRA (`candidate`) on one single vLLM instance!
            adapter_arg = trained_ckpt if args.side in ("both", "trained") else None
            vllm_proc, _ = swe_eval.start_local_vllm(
                base_model,
                adapter_arg,
                args.port,
                out_dir / "vllm_coserved.log",
                cache_dir=args.cache_dir,
            )
            base_url = f"http://127.0.0.1:{args.port}/v1"

        common_cli = [
            "--base-url",
            base_url,
            "--seed",
            str(seed),
            "--workers",
            str(args.workers),
            "--real-minutes",
            str(args.real_minutes),
            "--bundle-dir",
            str(bundle_dir),
            "--tasks-file",
            tasks_file,
            "--eval-hf-repo",
            eval_hf_repo,
            "--force-standalone",
            "--sandbox",
            sandbox_resolved,
        ]
        if args.cache_dir is not None:
            common_cli.extend(["--cache-dir", str(args.cache_dir)])
        if args.limit is not None:
            common_cli.extend(["--limit", str(args.limit)])

        baseline_dir: Path | None = None
        trained_dir: Path | None = None
        rc_base = 0
        rc_trained = 0

        if args.side in ("both", "baseline"):
            baseline_dir = out_dir / "baseline"
            rc_base = swe_eval.main(["--model", "gemma-4-26b-a4b", "--output-dir", str(baseline_dir)] + common_cli)

        if args.side in ("both", "trained"):
            trained_dir = out_dir / "trained"
            served_trained = "candidate" if args.base_url is None else trained_ckpt
            rc_trained = swe_eval.main(["--model", served_trained, "--output-dir", str(trained_dir)] + common_cli)

        paired = _compute_paired_summary(
            baseline_dir=baseline_dir,
            trained_dir=trained_dir,
            protocol=protocol,
            seed=seed,
            sandbox_resolved=sandbox_resolved,
            elapsed_seconds=time.monotonic() - t0,
        )
        (out_dir / "paired_summary.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(paired, indent=2), flush=True)
        return 0 if (rc_base == 0 and rc_trained == 0) else 1
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            try:
                os.killpg(vllm_proc.pid, signal.SIGTERM)
                vllm_proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(vllm_proc.pid, signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
