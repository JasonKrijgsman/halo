#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Synthesize multi-author SWE candidate patches via OpenRouter with hard USD budget enforcement.

Queries two open-weight code author families on repository-disjoint training tasks
(`qwen/qwen3-coder` and `deepseek/deepseek-v3.2`) and a held-out third author family
(`meta-llama/llama-3.3-70b-instruct`) on unseen-repository test tasks. Every proposed edit
is converted deterministically against the baseline snapshot source files into a valid
unified `git diff` ready for hermetic `pytest --junitxml` execution labeling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.request

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

TRAIN_AUTHORS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("qwen/qwen3-coder", (0.2, 0.8)),
    ("deepseek/deepseek-v3.2", (0.2, 0.8)),
)
HELDOUT_AUTHORS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("meta-llama/llama-3.3-70b-instruct", (0.15, 0.5, 0.8, 1.0)),
    ("mistralai/codestral-2508", (0.15, 0.7)),
    ("openai/gpt-4.1-mini", (0.15, 0.7)),
)

AUTHOR_SYSTEM_PROMPT = (
    "You are an expert Python software engineer fixing an issue in an open-source repository. "
    "Inspect the problem statement and the provided library source files. "
    "Return ONLY valid JSON matching this schema:\n"
    '{"edits": [{"filepath": "relative/path.py", "old_string": "exact existing lines", "new_string": "replacement lines"}]}\n'
    "Copy old_string verbatim with 2 to 5 lines of unique context from the provided file so it matches unambiguously. "
    "Modify only library source files (never test files). Do not include markdown prose outside the JSON object."
)


def apply_single_edit(content: str, old_string: str, new_string: str) -> str | None:
    if not old_string or old_string == new_string:
        return None
    cnt = content.count(old_string)
    if cnt == 1:
        return content.replace(old_string, new_string, 1)
    src_lines = content.splitlines(keepends=True)
    old_lines = [ln.strip() for ln in old_string.splitlines()]
    if not old_lines:
        return None
    n_old = len(old_lines)
    matches = [
        i for i in range(len(src_lines) - n_old + 1) if all(src_lines[i + j].strip() == old_lines[j] for j in range(n_old))
    ]
    if len(matches) != 1:
        return None
    m_idx = matches[0]
    rep = new_string if (not new_string or new_string.endswith("\n")) else new_string + "\n"
    return "".join([*src_lines[:m_idx], rep, *src_lines[m_idx + n_old :]])


def extract_json_edits(raw_text: str) -> list[dict[str, str]]:
    text = (raw_text or "").strip()
    if not text:
        return []
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [m_fence.group(1)] if m_fence else []
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
                out = []
                for e in obj["edits"]:
                    if isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("filepath", "old_string", "new_string")):
                        out.append(
                            {
                                "filepath": e["filepath"].strip().lstrip("/"),
                                "old_string": e["old_string"],
                                "new_string": e["new_string"],
                            }
                        )
                if out:
                    return out
        except json.JSONDecodeError:
            continue
    return []


def build_git_diff_from_edits(focal_files: dict[str, str], edits: list[dict[str, str]]) -> str:
    working = dict(focal_files)
    touched: list[str] = []
    for e in edits:
        fp = e["filepath"]
        if fp.startswith("workspace/"):
            fp = fp[len("workspace/") :]
        if fp not in working:
            # Try suffix match if model omitted leading package subdir
            matches = [k for k in working if k.endswith("/" + fp) or Path(k).name == fp]
            if len(matches) == 1:
                fp = matches[0]
            else:
                continue
        updated = apply_single_edit(working[fp], e["old_string"], e["new_string"])
        if updated is not None and updated != working[fp]:
            working[fp] = updated
            if fp not in touched:
                touched.append(fp)

    diffs: list[str] = []
    for fp in touched:
        orig_lines = focal_files[fp].splitlines(keepends=True)
        new_lines = working[fp].splitlines(keepends=True)
        if orig_lines and not orig_lines[-1].endswith("\n"):
            orig_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        ud = list(difflib.unified_diff(orig_lines, new_lines, fromfile=f"a/{fp}", tofile=f"b/{fp}", n=3))
        if ud:
            diffs.append(f"diff --git a/{fp} b/{fp}\n" + "".join(ud))
    return "".join(diffs)


def build_author_user_prompt(task_rec: dict[str, Any]) -> str:
    parts = [
        f"Repository: {task_rec['repo']}",
        f"Problem Statement:\n{task_rec['problem_statement'].strip()}",
    ]
    hints = (task_rec.get("hints_text") or "").strip()
    if hints:
        parts.append(f"Hints:\n{hints[:1500]}")
    parts.append("Repository Files (sample):\n" + "\n".join(task_rec.get("tree_sample", [])[:50]))
    for fp, content in task_rec["focal_files"].items():
        parts.append(f"=== FILE: {fp} ===\n```python\n{content}\n```")
    parts.append(
        'Return ONLY the JSON object {"edits": [{"filepath": "...", "old_string": "...", "new_string": "..."}]} fixing this issue.'
    )
    return "\n\n".join(parts)


class BudgetTracker:
    def __init__(self, max_usd: float) -> None:
        self.max_usd = max_usd
        self.lock = threading.Lock()
        self.spent_usd = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def can_spend(self) -> bool:
        with self.lock:
            return self.spent_usd < self.max_usd

    def record(self, usage: dict[str, Any]) -> float:
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            cost = float(usage["cost"])
        else:
            cost = (pt * 0.60 + ct * 1.20) / 1_000_000.0
        with self.lock:
            self.spent_usd += cost
            self.calls += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            return self.spent_usd


def call_openrouter(
    api_key: str,
    model: str,
    user_prompt: str,
    temperature: float,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": AUTHOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 1200,
        "seed": seed,
    }
    raw = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                OPENROUTER_CHAT_URL,
                data=raw,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/whitecircle-ai/halo",
                    "X-Title": "Halo Competition PatchJudge-4B Synthesis",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = body.get("usage") or {}
            return str(content), usage
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    return "", {}


def run_synthesis(
    focal_jsonl: Path,
    out_jsonl: Path,
    receipt_json: Path,
    api_key: str,
    max_usd: float = 12.0,
    workers: int = 16,
) -> dict[str, Any]:
    tasks = [json.loads(ln) for ln in focal_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing_keys: set[str] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_keys.add(r["job_key"])

    jobs: list[dict[str, Any]] = []
    for rec in tasks:
        if rec["split"] == "heldout_test":
            author_specs = list(HELDOUT_AUTHORS)
        else:
            author_specs = list(TRAIN_AUTHORS)
        for model_id, temps in author_specs:
            for t_idx, temp in enumerate(temps):
                jkey = f"{rec['split']}__{rec['task_id']}__{model_id}__t{t_idx}"
                if jkey in existing_keys:
                    continue
                seed_val = int(hashlib.sha256(jkey.encode("utf-8")).hexdigest(), 16) % (2**31)
                jobs.append(
                    {
                        "job_key": jkey,
                        "task_rec": rec,
                        "author_model": model_id,
                        "temperature": temp,
                        "sample_idx": t_idx,
                        "seed": seed_val,
                    }
                )

    budget = BudgetTracker(max_usd=max_usd)
    write_lock = threading.Lock()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    valid_diffs = 0
    done_count = 0

    def _worker(job: dict[str, Any]) -> None:
        nonlocal valid_diffs, done_count
        if not budget.can_spend():
            return
        rec = job["task_rec"]
        uprompt = build_author_user_prompt(rec)
        try:
            reply, usage = call_openrouter(
                api_key=api_key,
                model=job["author_model"],
                user_prompt=uprompt,
                temperature=job["temperature"],
                seed=job["seed"],
            )
            spent = budget.record(usage)
            edits = extract_json_edits(reply)
            diff_text = build_git_diff_from_edits(rec["focal_files"], edits) if edits else ""
        except Exception as exc:
            diff_text = ""
            edits = []
            spent = budget.spent_usd
            reply = f"ERROR: {type(exc).__name__}"

        has_diff = bool(diff_text.strip())
        out_row = {
            "job_key": job["job_key"],
            "split": rec["split"],
            "bundle_name": rec["bundle_name"],
            "bundle_dir": rec["bundle_dir"],
            "task_id": rec["task_id"],
            "repo": rec["repo"],
            "repo_norm": rec["repo_norm"],
            "author_model": job["author_model"],
            "temperature": job["temperature"],
            "sample_idx": job["sample_idx"],
            "seed": job["seed"],
            "has_patch": has_diff,
            "patch_bytes": len(diff_text.encode("utf-8")),
            "patch_text": diff_text,
            "edits_count": len(edits),
        }
        with write_lock:
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out_row) + "\n")
            if has_diff:
                valid_diffs += 1
            done_count += 1
            if done_count % 50 == 0 or done_count == len(jobs):
                print(
                    f"[{done_count}/{len(jobs)}] valid_diffs={valid_diffs} spent_usd={spent:.4f} ({round(time.monotonic()-t0,1)}s)",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    receipt = {
        "total_jobs_attempted": done_count,
        "valid_nonempty_diffs": valid_diffs,
        "openrouter_calls": budget.calls,
        "prompt_tokens": budget.prompt_tokens,
        "completion_tokens": budget.completion_tokens,
        "spent_usd": round(budget.spent_usd, 6),
        "hard_cap_usd": max_usd,
        "train_authors": [m for m, _ in TRAIN_AUTHORS],
        "heldout_test_authors": [m for m, _ in HELDOUT_AUTHORS],
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    receipt_json.parent.mkdir(parents=True, exist_ok=True)
    receipt_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--focal-jsonl", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--receipt-json", type=Path, required=True)
    p.add_argument("--max-usd", type=float, default=12.0)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in environment before running synthesis.")
    if args.max_usd > 14.0:
        raise ValueError("Refusing max_usd > 14.00 (hard Halo grant protection cap).")

    receipt = run_synthesis(
        focal_jsonl=args.focal_jsonl,
        out_jsonl=args.out_jsonl,
        receipt_json=args.receipt_json,
        api_key=api_key,
        max_usd=args.max_usd,
        workers=args.workers,
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
