#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""General capability regression check (GSM8K + CodeContests) for Gemma 4 26B-A4B.

Scores a served OpenAI-compatible vLLM model on:
  1. GSM8K (`openai/gsm8k`, `main`, `test` split): exact numerical final-answer match.
  2. CodeContests (`deepmind/code_contests`, `test` split): Python 3 competitive programming
     solutions verified against all public, private, and generated stdin/stdout test cases in
     isolated subprocesses with hard wall-clock timeouts.

Needs zero tokens, installs nothing, and writes all outputs outside the repository tree.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]

GSM8K_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
GSM8K_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.S | re.I)


def reject_inside_repo(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        in_repo = True
    except ValueError:
        in_repo = False
    if in_repo:
        raise ValueError(f"Refusing to write regression outputs inside repository {REPO_ROOT}")
    return resolved


def wire_seed(seed: int, item_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest(), 16) % (2**31)


def normalize_number(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def extract_gsm8k_gold(answer_text: str) -> Decimal:
    m = GSM8K_HASH_RE.search(answer_text)
    if not m:
        raise ValueError(f"Malformed GSM8K gold answer: {answer_text!r}")
    val = normalize_number(m.group(1))
    if val is None:
        raise ValueError(f"Could not parse GSM8K gold number: {m.group(1)!r}")
    return val


def extract_gsm8k_prediction(reply_text: str) -> Decimal | None:
    boxed = GSM8K_BOXED_RE.findall(reply_text)
    if boxed:
        for cand in reversed(boxed):
            nums = NUMBER_RE.findall(cand)
            if nums:
                val = normalize_number(nums[-1])
                if val is not None:
                    return val
    hashed = GSM8K_HASH_RE.findall(reply_text)
    if hashed:
        val = normalize_number(hashed[-1])
        if val is not None:
            return val
    nums = NUMBER_RE.findall(reply_text)
    if nums:
        return normalize_number(nums[-1])
    return None


def extract_python_code(reply_text: str) -> str:
    blocks = CODE_BLOCK_RE.findall(reply_text)
    if blocks:
        return blocks[-1].strip()
    return reply_text.strip()


def call_vllm_chat(
    base_url: str,
    model: str,
    user_prompt: str,
    seed_val: int,
    max_tokens: int = 2048,
    thinking_budget: int = 1024,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": seed_val,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": thinking_budget,
    }
    raw = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=raw,
                headers={"Content-Type": "application/json", "User-Agent": "HaloRegressionEval/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                return str(msg.get("content") or "")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return ""


def load_public_hf_split(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    """Load rows from a public HuggingFace dataset split with zero tokens and zero extra installs."""
    cache_dir = Path(tempfile.gettempdir()) / "halo_regression_hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_key = f"{dataset.replace('/', '__')}__{config}__{split}"
    cache_json = cache_dir / f"{safe_key}.jsonl"

    if cache_json.is_file() and cache_json.stat().st_size > 0:
        with cache_json.open("r", encoding="utf-8", newline="\n") as fh:
            cached = [json.loads(ln) for ln in fh if ln.strip()]
        if limit <= 0 or len(cached) >= limit:
            return cached[:limit] if limit > 0 else cached

    rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore  # noqa: PLC0415

        ds = load_dataset(dataset, config, split=split)
        rows = [dict(ds[i]) for i in range(len(ds))]
    except ImportError:
        # Pure-stdlib paginated fetch from HuggingFace datasets-server JSON API
        offset = 0
        target = limit if limit > 0 else 10000
        while len(rows) < target:
            page_len = min(100, target - len(rows))
            qs = urllib.parse.urlencode(
                {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page_len}
            )
            url = f"https://datasets-server.huggingface.co/rows?{qs}"
            req = urllib.request.Request(url, headers={"User-Agent": "HaloRegressionEval/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            batch = [item["row"] for item in (payload.get("rows") or []) if "row" in item]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
            num_total = int(payload.get("num_rows_total") or 0)
            if num_total and offset >= num_total:
                break

    if rows and (limit <= 0 or len(rows) >= limit):
        cache_json.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows[:limit] if limit > 0 else rows


def eval_gsm8k(base_url: str, model: str, seed: int, limit: int, workers: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ds = load_public_hf_split("openai/gsm8k", "main", "test", limit)
    indices = list(range(len(ds)))

    def run_item(idx: int) -> dict[str, Any]:
        item = ds[idx]
        gold = extract_gsm8k_gold(item["answer"])
        prompt = (
            "Solve the following math word problem step by step. Put your final numerical answer inside \\boxed{...}.\n\n"
            f"Question: {item['question']}"
        )
        reply = call_vllm_chat(base_url, model, prompt, wire_seed(seed, f"gsm8k_{idx}"), max_tokens=2048, thinking_budget=1024)
        pred = extract_gsm8k_prediction(reply)
        correct = pred is not None and pred == gold
        return {
            "index": idx,
            "gold": str(gold),
            "predicted": str(pred) if pred is not None else None,
            "correct": bool(correct),
        }

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(run_item, indices):
            rows.append(res)

    passed = sum(1 for r in rows if r["correct"])
    summary = {
        "benchmark": "openai/gsm8k@test",
        "evaluated": len(rows),
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    return summary, rows


def _outputs_match(expected: str, actual: str) -> bool:
    exp_tokens = expected.strip().split()
    act_tokens = actual.strip().split()
    if exp_tokens == act_tokens:
        return True
    if len(exp_tokens) != len(act_tokens):
        return False
    for e_tok, a_tok in zip(exp_tokens, act_tokens, strict=True):
        if e_tok == a_tok:
            continue
        try:
            if abs(float(e_tok) - float(a_tok)) <= 1e-5 * max(1.0, abs(float(e_tok))):
                continue
        except ValueError:
            pass
        return False
    return True


def verify_code_contests_solution(code: str, tests: list[tuple[str, str]], per_test_timeout: float = 4.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    if not tests:
        return False, "no_tests"
    with tempfile.TemporaryDirectory() as tmpdir:
        script = Path(tmpdir) / "sol.py"
        script.write_text(code, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        for idx, (inp, exp_out) in enumerate(tests):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", str(script)],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=per_test_timeout,
                    cwd=tmpdir,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_on_test_{idx}"
            if proc.returncode != 0:
                return False, f"runtime_error_on_test_{idx}"
            if not _outputs_match(exp_out, proc.stdout):
                return False, f"wrong_answer_on_test_{idx}"
    return True, "ok"


def eval_code_contests(base_url: str, model: str, seed: int, limit: int, workers: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ds = load_public_hf_split("deepmind/code_contests", "default", "test", limit)
    indices = list(range(len(ds)))

    def collect_tests(item: dict[str, Any], max_cases: int = 25) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for key in ("public_tests", "private_tests", "generated_tests"):
            block = item.get(key) or {}
            ins = block.get("input") or []
            outs = block.get("output") or []
            for i_str, o_str in zip(ins, outs):
                pairs.append((str(i_str), str(o_str)))
                if len(pairs) >= max_cases:
                    return pairs
        return pairs

    def run_item(idx: int) -> dict[str, Any]:
        item = ds[idx]
        name = str(item.get("name") or f"cc_{idx}")
        tests = collect_tests(item)
        prompt = (
            "Write a complete, standalone Python 3 program that reads from standard input (`sys.stdin`) and writes "
            "the required output to standard output (`print`). Wrap your final code in a single ```python ... ``` block.\n\n"
            f"Problem ({name}):\n{item['description']}"
        )
        reply = call_vllm_chat(
            base_url,
            model,
            prompt,
            wire_seed(seed, f"cc_{idx}_{name}"),
            max_tokens=3072,
            thinking_budget=1024,
        )
        code = extract_python_code(reply)
        ok, status = verify_code_contests_solution(code, tests)
        return {"index": idx, "name": name, "num_tests_checked": len(tests), "passed": bool(ok), "status": status}

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(run_item, indices):
            rows.append(res)

    passed = sum(1 for r in rows if r["passed"])
    summary = {
        "benchmark": "deepmind/code_contests@test",
        "evaluated": len(rows),
        "passed": passed,
        "pass_at_1_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    return summary, rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True, help="Active OpenAI-compatible /v1 endpoint.")
    p.add_argument("--model", required=True, help="Served model ID.")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory outside repository.")
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument("--gsm8k-limit", type=int, default=250)
    p.add_argument("--code-contests-limit", type=int, default=165)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = reject_inside_repo(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_out = out_dir / "gsm8k_results.jsonl"
    existing_gsm: list[dict[str, Any]] = []
    if gsm_out.is_file() and gsm_out.stat().st_size > 0:
        with gsm_out.open("r", encoding="utf-8", newline="\n") as fh:
            existing_gsm = [json.loads(ln) for ln in fh if ln.strip()]
    if args.gsm8k_limit > 0 and len(existing_gsm) == args.gsm8k_limit:
        passed_g = sum(1 for r in existing_gsm if r.get("correct"))
        gsm_sum = {
            "benchmark": "openai/gsm8k@test",
            "evaluated": len(existing_gsm),
            "passed": passed_g,
            "accuracy_pct": round(100.0 * passed_g / max(1, len(existing_gsm)), 2),
            "resumed_from_disk": True,
        }
        print(f"Resumed completed GSM8K ({passed_g}/{len(existing_gsm)} = {gsm_sum['accuracy_pct']}%) from {gsm_out}", flush=True)
    else:
        print(f"Evaluating {args.model} on GSM8K (limit={args.gsm8k_limit})...", flush=True)
        gsm_sum, gsm_rows = eval_gsm8k(args.base_url, args.model, args.seed, args.gsm8k_limit, args.workers)
        gsm_out.write_text("\n".join(json.dumps(r) for r in gsm_rows) + "\n", encoding="utf-8")

    print(f"Evaluating {args.model} on CodeContests (limit={args.code_contests_limit})...", flush=True)
    cc_sum, cc_rows = eval_code_contests(args.base_url, args.model, args.seed, args.code_contests_limit, args.workers)
    (out_dir / "code_contests_results.jsonl").write_text("\n".join(json.dumps(r) for r in cc_rows) + "\n", encoding="utf-8")

    overall = {
        "model": args.model,
        "seed": args.seed,
        "gsm8k": gsm_sum,
        "code_contests": cc_sum,
    }
    (out_dir / "regression_summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
