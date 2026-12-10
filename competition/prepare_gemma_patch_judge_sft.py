#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and audit leak-free Gemma Patch Judge SFT & evaluation datasets (< 4,000 tokens/row).

Implements the 10 Dec 2026 (08:25 CET) specification:
  1. Pure Gemma-only runs from /root/gemma-agent/runs (all teacher, takeover, proxy, cloud-gauntlet,
     and conflicting-label rows purged).
  2. Strict task + repository exclusion of practice 270 (dev60 + solvable210), external124 (15 repos),
     and fresh300 (300 repos; fresh300 traces are never opened).
  3. Deterministic 200-repository held-out validation split (`val_200repos.jsonl`, seed 20261210),
     per-task caps (max 4 passes, max 4 fails per task), all capped passes kept in train with fails
     sampled 2:1 (contrastive same-task fails prioritized, then uniform across remaining tasks).
  4. Exact and near-duplicate filtering (normalized diff hash + 5-gram Jaccard on patches & prompts)
     between train and both test sets (`val_200repos` and `test_external124_744`).
  5. Single-prompt, single-answer-token (`pass` or `fail`) chat rows tokenized with Gemma 4's
     canonical tokenizer and strictly bounded to <= 4,000 tokens, exported both as JSONL and as a
     HuggingFace `DatasetDict.save_to_disk` directory for unmodified `scripts/training/sft.py`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any

from tokenizers import Tokenizer

try:
    from datasets import Dataset, DatasetDict
except ImportError:
    Dataset = None  # type: ignore[assignment]
    DatasetDict = None  # type: ignore[assignment]

DEFAULT_TOKENIZER_JSON = Path(
    r"S:\halo-data\stage1_checkpoints\adapter31-variants\sft-gemma4-26b-a4b-adapter31-r16-served-variants\alpha-12\tokenizer.json"
)
DEFAULT_OUT_DIR = Path(r"S:\halo-data\v8_judge")
DEFAULT_EXT124_ROOT = Path(r"S:\halo-data\v8_step1")

FAILPAT = re.compile(r"\d+ failed|FAILED|Traceback|AssertionError|\d+ error|Error:|ERROR|FAIL\b", re.I)
CHECKCMD = re.compile(r"pytest|unittest|python3?\s|py\.test|tox|nox", re.I)
WRITECMD = re.compile(r"\.write\(|sed\s+-i|git apply|patch\s+-p|\bapply_patch|>\s*(?!/tmp)[\w./-]+\.py")

PASS_TOKEN_ID = 4373
FAIL_TOKEN_ID = 33955
MODEL_TURN_MARKER_IDS = [105, 4368, 107]  # '<|turn>model\n'


def repo_key(repo_str: str) -> str:
    n = repo_str.split(":", 1)[1] if repo_str.startswith("PREFIX:") else repo_str.split("/")[-1]
    return n.strip().lower().replace("-", "_")


def extract_problem_statement_from_trace(trace_obj: dict[str, Any]) -> str:
    for step in trace_obj.get("steps", []):
        if step.get("source") == "user":
            msg = step.get("message") or ""
            if not msg.strip():
                continue
            for marker in ("\n## Task Budget", "\n## Execution Environment Rules", "\n## Instructions:"):
                idx = msg.find(marker)
                if idx > 0:
                    msg = msg[:idx]
                    break
            return msg.strip()
    return ""


def extract_last_check_from_trace(trace_obj: dict[str, Any]) -> dict[str, Any]:
    """Identical check-after-last-edit signal definition to `parta.py`, plus command & stdout/stderr."""
    steps = trace_obj.get("steps", [])
    events = []
    for i, s in enumerate(steps):
        for tc in s.get("tool_calls") or []:
            name = tc.get("function_name")
            args = tc.get("arguments") or {}
            obs_raw = (s.get("observation") or {}).get("content", "")
            try:
                o = json.loads(obs_raw) if obs_raw else {}
                if not isinstance(o, dict):
                    o = {}
            except Exception:
                o = {}
            ok = o.get("status") == "ok"
            if name == "edit_file":
                events.append((i, "edit" if ok else "editfail", None))
            elif name == "run_command":
                cmd = args.get("command", "") or ""
                is_write = bool(WRITECMD.search(cmd)) and "/tmp/" not in cmd.split("<<")[0]
                if is_write and ok:
                    events.append((i, "edit", None))
                    continue
                if CHECKCMD.search(cmd):
                    if ok:
                        stdout = str(o.get("stdout") or "")
                        stderr = str(o.get("stderr") or "")
                        code = o.get("exit_code", 0)
                        comb = (stdout + ("\n" + stderr if stderr else "")).strip()
                        good = (code == 0) and not FAILPAT.search(stdout + stderr)
                    else:
                        det = o.get("details") if isinstance(o.get("details"), dict) else {}
                        stdout = str(det.get("stdout") or "")
                        stderr = str(det.get("stderr") or "")
                        err_m = str(o.get("error_message") or o.get("error") or "")
                        code = det.get("exit_code", -1)
                        comb = "\n".join(x for x in (stdout, stderr, err_m) if x).strip()
                        good = False
                    events.append((i, "check", (good, cmd, code, comb)))

    last_edit = max([e[0] for e in events if e[1] == "edit"], default=-1)
    if last_edit < 0:
        return {"sig": "none", "cmd": "", "exit_code": None, "output": ""}
    after = [e for e in events if e[1] == "check" and e[0] > last_edit]
    if not after:
        return {"sig": "none", "cmd": "", "exit_code": None, "output": ""}
    good, cmd, code, comb = after[-1][2]
    return {
        "sig": "passed" if good else "failed",
        "cmd": cmd[:1000],
        "exit_code": code,
        "output": comb,
    }


def normalize_patch_body(patch_text: str) -> str:
    """Canonicalize +/- diff lines (ignoring index/header lines and collapsing whitespace)."""
    lines = []
    for raw in patch_text.splitlines():
        if raw.startswith(("+++", "---", "index ", "diff --git", "@@")):
            continue
        if raw.startswith(("+", "-")):
            collapsed = re.sub(r"\s+", " ", raw[1:].strip())
            if collapsed:
                lines.append(raw[0] + collapsed)
    return "\n".join(lines)


def patch_norm_sha256(patch_text: str) -> str:
    body = normalize_patch_body(patch_text)
    if not body:
        body = re.sub(r"\s+", " ", patch_text.strip())
    return hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()


def word_shingles(text: str, k: int = 5, max_shingles: int = 400) -> frozenset[str]:
    toks = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if not toks:
        return frozenset()
    if len(toks) < k:
        return frozenset([" ".join(toks)])
    grams = [" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)]
    if len(grams) > max_shingles:
        # Deterministic min-hash subsample by blake2b digest
        grams = sorted(set(grams), key=lambda g: hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest())[:max_shingles]
    return frozenset(grams)


def trim_by_tokens(tok: Tokenizer, text: str, max_tokens: int, head_ratio: float = 0.65, marker: str = "\n...[truncated]...\n") -> str:
    if not text:
        return ""
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= max_tokens:
        return text
    marker_ids = tok.encode(marker, add_special_tokens=False).ids
    avail = max(16, max_tokens - len(marker_ids))
    head_n = max(8, int(avail * head_ratio))
    tail_n = max(8, avail - head_n)
    trimmed = tok.decode(ids[:head_n]) + marker + tok.decode(ids[-tail_n:])
    return trimmed


def format_last_check_section(check: dict[str, Any]) -> str:
    sig = check.get("sig") or "none"
    if sig == "none":
        return "Status: none (no verification check was executed after the final edit)."
    cmd = (check.get("cmd") or "").strip()
    code = check.get("exit_code")
    out = (check.get("output") or "").strip()
    return (
        f"Status: {sig}\n"
        f"Exit code: {code}\n"
        f"Command: {cmd}\n"
        f"Output:\n{out if out else '(no stdout/stderr)'}"
    )


def build_judge_conversation(
    tok: Tokenizer,
    problem_statement: str,
    patch_text: str,
    check: dict[str, Any],
    resolved: bool,
    max_total_tokens: int = 4000,
) -> tuple[list[dict[str, str]], int]:
    """Build single-turn `[user, assistant]` conversation strictly `<= max_total_tokens`."""
    label_str = "pass" if resolved else "fail"
    raw_check = format_last_check_section(check)
    has_patch = bool(patch_text and patch_text.strip())
    raw_patch = patch_text.strip() if has_patch else "(empty diff — agent made no edits to the repository)"

    prob_ids = len(tok.encode(problem_statement, add_special_tokens=False).ids)
    chk_ids = len(tok.encode(raw_check, add_special_tokens=False).ids)
    pat_ids = len(tok.encode(raw_patch, add_special_tokens=False).ids)

    # Reserve ~155 tokens for prompt header/footer + Gemma turn markers + 1-token answer
    content_budget = max_total_tokens - 165

    # Initial fair caps: Patch 1950, Task 1150, Last Check 735 (sum = 3835)
    # Donate unused budget from shorter sections to longer sections!
    base_caps = {"patch": 1950, "prob": 1150, "chk": 735}
    actuals = {"patch": pat_ids, "prob": prob_ids, "chk": chk_ids}
    if sum(actuals.values()) <= content_budget:
        p_txt, c_txt, d_txt = problem_statement, raw_check, raw_patch
    else:
        caps = dict(base_caps)
        slack = sum(max(0, caps[k] - actuals[k]) for k in caps)
        over = [k for k in ("patch", "prob", "chk") if actuals[k] > caps[k]]
        if slack > 0 and over:
            # Prioritize giving slack to patch first, then problem statement, then check output
            for k in over:
                need = actuals[k] - caps[k]
                give = min(slack, need)
                caps[k] += give
                slack -= give
        p_txt = trim_by_tokens(tok, problem_statement, caps["prob"], head_ratio=0.78, marker="\n...[problem statement truncated]...\n")
        # For test output, tail carries pytest summary/tracebacks, so head_ratio=0.35 keeps more tail!
        c_txt = trim_by_tokens(tok, raw_check, caps["chk"], head_ratio=0.35, marker="\n...[check output truncated]...\n")
        d_txt = trim_by_tokens(tok, raw_patch, caps["patch"], head_ratio=0.70, marker="\n... [diff truncated] ...\n")

    def assemble(pt: str, ct: str, dt: str) -> str:
        return (
            "You are a software engineering patch judge. Given a repository task description, "
            "the output of the agent's last verification check after its final edit, and the agent's "
            "final git diff patch, predict whether the patch resolves the task and passes the sealed test suite.\n\n"
            "Reply with one word only: pass or fail.\n\n"
            f"### Task\n{pt}\n\n"
            f"### Last Check After Final Edit\n{ct}\n\n"
            f"### Final Git Patch\n```diff\n{dt}\n```\n\n"
            "Does this patch pass the sealed test suite? Answer with one word (pass or fail):"
        )

    user_msg = assemble(p_txt, c_txt, d_txt)
    rendered = f"<bos><|turn>user\n{user_msg.strip()}<turn|>\n<|turn>model\n{label_str}<turn|>\n"
    full_ids = tok.encode(rendered, add_special_tokens=False).ids

    # Hard safety squeeze loop if BPE boundary merges pushed slightly over max_total_tokens
    squeeze_budget = 1800
    while len(full_ids) > max_total_tokens and squeeze_budget >= 300:
        d_txt = trim_by_tokens(tok, d_txt, squeeze_budget, head_ratio=0.70, marker="\n... [diff truncated] ...\n")
        p_txt = trim_by_tokens(tok, p_txt, min(1000, squeeze_budget), head_ratio=0.78, marker="\n...[problem statement truncated]...\n")
        c_txt = trim_by_tokens(tok, c_txt, min(600, squeeze_budget), head_ratio=0.35, marker="\n...[check output truncated]...\n")
        user_msg = assemble(p_txt, c_txt, d_txt)
        rendered = f"<bos><|turn>user\n{user_msg.strip()}<turn|>\n<|turn>model\n{label_str}<turn|>\n"
        full_ids = tok.encode(rendered, add_special_tokens=False).ids
        squeeze_budget -= 150

    if len(full_ids) > max_total_tokens:
        raise ValueError(f"Row exceeded max_total_tokens={max_total_tokens}: got {len(full_ids)}")

    # Verify Halo completion-masking invariant: `<|turn>model\n` appears once at [-6:-3] followed by [ans_id, 106, 107]
    marker_hits = [
        idx for idx in range(len(full_ids) - 2) if full_ids[idx : idx + 3] == MODEL_TURN_MARKER_IDS
    ]
    if len(marker_hits) != 1:
        raise ValueError(f"Expected exactly 1 '<|turn>model\\n' marker in row, found {len(marker_hits)}")
    expected_ans = PASS_TOKEN_ID if resolved else FAIL_TOKEN_ID
    tail_after_marker = full_ids[marker_hits[0] + 3 :]
    if tail_after_marker != [expected_ans, 106, 107]:
        raise ValueError(f"Unexpected completion token tail after '<|turn>model\\n': {tail_after_marker}")

    messages = [
        {"role": "user", "content": user_msg.strip()},
        {"role": "assistant", "content": label_str},
    ]
    return messages, len(full_ids)


def build_external124_744(tok: Tokenizer, ext_root: Path, max_total_tokens: int = 4000) -> list[dict[str, Any]]:
    models = [
        ("plain", "external124_baseline_plain26b"),
        ("wcmax-a6", "external124_transfer_wcmax_a6"),
    ]
    seeds = ["20261030", "20261031", "20261101"]
    out_rows: list[dict[str, Any]] = []

    for model_label, folder in models:
        for seed in seeds:
            base = ext_root / folder / f"seed_{seed}"
            res_path = base / "results.jsonl"
            first_rows: dict[str, dict[str, Any]] = {}
            for line in res_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    first_rows.setdefault(r["task_id"], r)
            if len(first_rows) != 124:
                raise ValueError(f"Expected 124 unique tasks in {res_path}, got {len(first_rows)}")

            for tid, r in first_rows.items():
                patch_txt = ""
                for cand in (base / "patches" / f"{tid}.patch", base / "tasks" / tid / "patches" / f"{tid}.patch"):
                    if cand.is_file():
                        patch_txt = cand.read_text(encoding="utf-8", errors="replace")
                        break
                trace_path = base / "tasks" / tid / "traces" / f"trace_{tid}.json"
                trace_obj = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
                prob = extract_problem_statement_from_trace(trace_obj)
                if not prob:
                    raise ValueError(f"Empty problem statement in {trace_path}")
                chk = extract_last_check_from_trace(trace_obj)
                resolved = bool(r.get("outcome") == "pass")
                has_patch = bool(patch_txt.strip())
                msgs, n_tok = build_judge_conversation(tok, prob, patch_txt, chk, resolved, max_total_tokens=max_total_tokens)
                repo_str = r.get("repo") or tid.rsplit("_", 1)[0]
                out_rows.append(
                    {
                        "row_id": f"ext124__{model_label}__seed_{seed}__{tid}",
                        "split": "test_external124_744",
                        "model": model_label,
                        "seed": f"seed_{seed}",
                        "task_id": tid,
                        "repo": repo_str,
                        "repo_norm": repo_key(repo_str),
                        "resolved": resolved,
                        "outcome": r.get("outcome"),
                        "has_patch": has_patch,
                        "patch_bytes": int(r.get("patch_bytes") or 0),
                        "check_signal": chk["sig"],
                        "token_count": n_tok,
                        "patch_norm_sha256": patch_norm_sha256(patch_txt) if has_patch else None,
                        "raw_patch_for_dedup": patch_txt if has_patch else "",
                        "raw_prob_for_dedup": prob,
                        "prompt": msgs,
                    }
                )
    if len(out_rows) != 744:
        raise ValueError(f"Expected 744 rows in test_external124_744, got {len(out_rows)}")
    return out_rows


def find_near_duplicates_against_tests(
    train_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
    patch_jaccard_thresh: float = 0.80,
    prob_jaccard_thresh: float = 0.70,
) -> tuple[set[int], dict[str, int]]:
    """Return indices of `train_items` that are exact or near duplicates of any item in `test_items`."""
    test_patch_hashes = {
        x["patch_norm_sha256"] for x in test_items if x.get("patch_norm_sha256")
    }

    test_patch_shingles: list[frozenset[str]] = []
    patch_inv: dict[str, list[int]] = collections.defaultdict(list)
    for idx, x in enumerate(test_items):
        raw_p = x.get("raw_patch_for_dedup") or ""
        if not raw_p.strip():
            test_patch_shingles.append(frozenset())
            continue
        sh = word_shingles(normalize_patch_body(raw_p) or raw_p, k=5)
        test_patch_shingles.append(sh)
        for g in sh:
            patch_inv[g].append(idx)

    # Deduplicate identical problem statements across the 6 external124 seeds before indexing
    unique_probs = list({x["raw_prob_for_dedup"] for x in test_items if x.get("raw_prob_for_dedup")})
    test_prob_shingles: list[frozenset[str]] = []
    prob_inv: dict[str, list[int]] = collections.defaultdict(list)
    for idx, ptxt in enumerate(unique_probs):
        sh = word_shingles(ptxt, k=5)
        test_prob_shingles.append(sh)
        for g in sh:
            prob_inv[g].append(idx)

    flagged: set[int] = set()
    reasons = {"exact_patch_norm_hash": 0, "near_dup_patch_jaccard": 0, "near_dup_problem_jaccard": 0}

    for t_idx, item in enumerate(train_items):
        if item["patch_norm_sha256"] in test_patch_hashes:
            flagged.add(t_idx)
            reasons["exact_patch_norm_hash"] += 1
            continue

        # Check patch near-dup (require >= 5 shingles so tiny 2-word identifiers don't false-trigger across unrelated repos)
        sh_p = word_shingles(normalize_patch_body(item["raw_patch_for_dedup"]) or item["raw_patch_for_dedup"], k=5)
        if len(sh_p) >= 5:
            cand_counts: dict[int, int] = collections.Counter()
            for g in sh_p:
                for c_idx in patch_inv.get(g, ()):
                    cand_counts[c_idx] += 1
            hit_p = False
            for c_idx, inter in cand_counts.items():
                if inter < 4:
                    continue
                union = len(sh_p) + len(test_patch_shingles[c_idx]) - inter
                if union > 0 and (inter / union) >= patch_jaccard_thresh:
                    hit_p = True
                    break
            if hit_p:
                flagged.add(t_idx)
                reasons["near_dup_patch_jaccard"] += 1
                continue

        # Check problem statement near-dup
        sh_q = word_shingles(item["raw_prob_for_dedup"], k=5)
        if len(sh_q) >= 8:
            cand_q: dict[int, int] = collections.Counter()
            for g in sh_q:
                for c_idx in prob_inv.get(g, ()):
                    cand_q[c_idx] += 1
            hit_q = False
            for c_idx, inter in cand_q.items():
                if inter < 6:
                    continue
                union = len(sh_q) + len(test_prob_shingles[c_idx]) - inter
                if union > 0 and (inter / union) >= prob_jaccard_thresh:
                    hit_q = True
                    break
            if hit_q:
                flagged.add(t_idx)
                reasons["near_dup_problem_jaccard"] += 1
                continue

    return flagged, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and audit Gemma Patch Judge datasets.")
    parser.add_argument("--raw-candidates", type=Path, default=DEFAULT_OUT_DIR / "raw_extracted_candidates.jsonl")
    parser.add_argument("--raw-meta", type=Path, default=DEFAULT_OUT_DIR / "raw_extraction_meta.json")
    parser.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER_JSON)
    parser.add_argument("--ext124-root", type=Path, default=DEFAULT_EXT124_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--max-pass-per-task", type=int, default=4)
    parser.add_argument("--max-fail-per-task", type=int, default=4)
    parser.add_argument("--fails-per-pass", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer_json))

    # Load forbidden benchmark lists for hard verification
    dev60 = {x.strip() for x in Path(r"S:\halo-data\eval_lists\dev60-all.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    sol210 = {x.strip() for x in Path(r"S:\halo-data\eval_lists\solvable210-all.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    fresh300 = {x.strip() for x in Path(r"S:\halo-data\v8_step4\fresh300_seed20261210.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    prac270 = dev60 | sol210

    print("1. Building test_external124_744.jsonl ...")
    ext744_rows = build_external124_744(tok, args.ext124_root, max_total_tokens=args.max_tokens)
    ext124_tasks = {r["task_id"] for r in ext744_rows}
    ext124_repos = {r["repo_norm"] for r in ext744_rows}
    fresh300_repos = {repo_key(t.rsplit("_", 1)[0]) for t in fresh300}

    print("2. Tokenizing raw pure-Gemma train & val_200repos candidates ...")
    train_raw_cands: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_train_tid_norm = set()
    seen_val_tid_norm = set()

    with args.raw_candidates.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            p_norm = patch_norm_sha256(rec["patch_text"])
            key_tn = (rec["tid"], p_norm)
            if rec["split_candidate"] == "val_200repos":
                if key_tn in seen_val_tid_norm:
                    continue
                seen_val_tid_norm.add(key_tn)
            else:
                if key_tn in seen_train_tid_norm:
                    continue
                seen_train_tid_norm.add(key_tn)

            msgs, n_tok = build_judge_conversation(
                tok,
                rec["problem_statement"],
                rec["patch_text"],
                rec["check"],
                bool(rec["resolved"]),
                max_total_tokens=args.max_tokens,
            )
            built = {
                "row_id": f"{rec['split_candidate']}__{rec['tid']}__{rec['sha'][:12]}",
                "split": rec["split_candidate"],
                "run": rec["run"],
                "rel": rec["rel"],
                "model": rec["mn"],
                "task_id": rec["tid"],
                "repo": rec["repo_full"],
                "repo_norm": rec["repo_norm"],
                "resolved": bool(rec["resolved"]),
                "has_patch": True,
                "patch_bytes": int(rec["psize"]),
                "check_signal": rec["check"]["sig"],
                "token_count": n_tok,
                "patch_norm_sha256": p_norm,
                "raw_patch_for_dedup": rec["patch_text"],
                "raw_prob_for_dedup": rec["problem_statement"],
                "prompt": msgs,
            }
            if rec["split_candidate"] == "val_200repos":
                val_rows.append(built)
            else:
                train_raw_cands.append(built)

    # Enforce per-task caps on val_200repos (already capped at 4 pass / 4 fail in extraction, double-enforce here)
    val_by_task_p = collections.defaultdict(list)
    val_by_task_f = collections.defaultdict(list)
    for r in val_rows:
        (val_by_task_p if r["resolved"] else val_by_task_f)[r["task_id"]].append(r)
    val_final: list[dict[str, Any]] = []
    for tid in sorted(set(val_by_task_p) | set(val_by_task_f)):
        val_final.extend(val_by_task_p[tid][: args.max_pass_per_task])
        val_final.extend(val_by_task_f[tid][: args.max_fail_per_task])

    print(f"   val_200repos built: {len(val_final)} rows (pass={sum(r['resolved'] for r in val_final)}, fail={sum(not r['resolved'] for r in val_final)})")

    print("3. Running exact & near-duplicate audit between train candidates and (val_200repos + test_external124_744) ...")
    all_test_items = val_final + ext744_rows
    flagged_idxs, dedup_reasons = find_near_duplicates_against_tests(train_raw_cands, all_test_items)
    train_clean_cands = [r for idx, r in enumerate(train_raw_cands) if idx not in flagged_idxs]
    print(f"   Removed {len(flagged_idxs)} train candidates in cross-split exact/near-dup audit: {dedup_reasons}")

    # Verify zero remaining exact/near-duplicates after removal
    recheck_flagged, _ = find_near_duplicates_against_tests(train_clean_cands, all_test_items)
    if recheck_flagged:
        raise AssertionError(f"Post-dedup verification found {len(recheck_flagged)} remaining duplicates!")

    print("4. Applying per-task caps and 2:1 fail-to-pass sampling on train ...")
    tr_by_task_p: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    tr_by_task_f: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_clean_cands:
        (tr_by_task_p if r["resolved"] else tr_by_task_f)[r["task_id"]].append(r)

    rng = random.Random(args.seed)
    kept_passes: list[dict[str, Any]] = []
    capped_fails_by_task: dict[str, list[dict[str, Any]]] = {}
    for tid in sorted(set(tr_by_task_p) | set(tr_by_task_f)):
        ps = list(tr_by_task_p[tid])[: args.max_pass_per_task]
        fs = list(tr_by_task_f[tid])[: args.max_fail_per_task]
        kept_passes.extend(ps)
        if fs:
            capped_fails_by_task[tid] = fs

    target_fails = int(round(len(kept_passes) * args.fails_per_pass))
    # Stage A: prioritize contrastive same-task fails (up to min(2*n_pass, max_fail_per_task))
    same_task_fails: list[dict[str, Any]] = []
    other_fails_pool: list[dict[str, Any]] = []
    for tid, fs in sorted(capped_fails_by_task.items()):
        n_p = min(len(tr_by_task_p.get(tid, ())), args.max_pass_per_task)
        if n_p > 0:
            take_same = min(len(fs), int(round(n_p * args.fails_per_pass)))
            same_task_fails.extend(fs[:take_same])
            other_fails_pool.extend(fs[take_same:])
        else:
            other_fails_pool.extend(fs)

    rng.shuffle(same_task_fails)
    rng.shuffle(other_fails_pool)
    if len(same_task_fails) >= target_fails:
        kept_fails = same_task_fails[:target_fails]
        n_same_task_fails = target_fails
    else:
        need_more = target_fails - len(same_task_fails)
        kept_fails = same_task_fails + other_fails_pool[:need_more]
        n_same_task_fails = len(same_task_fails)

    train_final = kept_passes + kept_fails
    rng.shuffle(train_final)

    # Hard zero-leakage invariants
    train_repos = {r["repo_norm"] for r in train_final}
    val_repos = {r["repo_norm"] for r in val_final}
    train_tasks = {r["task_id"] for r in train_final}
    val_tasks = {r["task_id"] for r in val_final}

    assert not (train_repos & val_repos), "Train/Val repo overlap!"
    assert not (train_tasks & val_tasks), "Train/Val task overlap!"
    assert not ((train_tasks | val_tasks) & (prac270 | ext124_tasks | fresh300)), "Benchmark task overlap!"
    assert not ((train_repos | val_repos) & (ext124_repos | fresh300_repos)), "Benchmark repo overlap!"

    # Strip temporary dedup helper fields before writing JSONL
    def strip_tmp(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = []
        for r in rows:
            c = {k: v for k, v in r.items() if k not in ("raw_patch_for_dedup", "raw_prob_for_dedup")}
            cleaned.append(c)
        return cleaned

    train_clean = strip_tmp(train_final)
    val_clean = strip_tmp(val_final)
    ext744_clean = strip_tmp(ext744_rows)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        with path.open("w", encoding="utf-8", newline="\n") as fo:
            for r in rows:
                line = json.dumps(r, ensure_ascii=False) + "\n"
                h.update(line.encode("utf-8"))
                fo.write(line)
        return h.hexdigest()

    train_sha = write_jsonl(args.out_dir / "train.jsonl", train_clean)
    val_sha = write_jsonl(args.out_dir / "val_200repos.jsonl", val_clean)
    ext_sha = write_jsonl(args.out_dir / "test_external124_744.jsonl", ext744_clean)

    # Save HuggingFace DatasetDict (`train` and `test`) if `datasets` is available locally
    # (Modal runner also materializes `DatasetDict.save_to_disk` from train.jsonl & val_200repos.jsonl on /mnt/halo).
    hf_dir = args.out_dir / "hf_dataset"
    if Dataset is not None and DatasetDict is not None:
        if hf_dir.exists():
            import shutil
            shutil.rmtree(hf_dir)
        ds_dict = DatasetDict(
            {
                "train": Dataset.from_list([{"prompt": r["prompt"], "row_id": r["row_id"], "task_id": r["task_id"], "repo": r["repo"], "resolved": r["resolved"]} for r in train_clean]),
                "test": Dataset.from_list([{"prompt": r["prompt"], "row_id": r["row_id"], "task_id": r["task_id"], "repo": r["repo"], "resolved": r["resolved"]} for r in val_clean]),
            }
        )
        ds_dict.save_to_disk(str(hf_dir))

    def token_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        toks = sorted(r["token_count"] for r in rows)
        n = len(toks)
        return {
            "rows": n,
            "passes": sum(1 for r in rows if r["resolved"]),
            "fails": sum(1 for r in rows if not r["resolved"]),
            "pass_rate": round(sum(1 for r in rows if r["resolved"]) / max(1, n), 4),
            "unique_tasks": len({r["task_id"] for r in rows}),
            "unique_repos": len({r["repo_norm"] for r in rows}),
            "total_tokens": sum(toks),
            "mean_tokens": round(sum(toks) / max(1, n), 1),
            "p50_tokens": toks[n // 2] if n else 0,
            "p95_tokens": toks[min(n - 1, int(n * 0.95))] if n else 0,
            "max_tokens": toks[-1] if n else 0,
            "over_4000_tokens": sum(1 for t in toks if t > 4000),
            "check_signal_counts": dict(collections.Counter(r["check_signal"] for r in rows)),
        }

    raw_meta = json.loads(args.raw_meta.read_text(encoding="utf-8")) if args.raw_meta.is_file() else {}
    audit = {
        "seed": args.seed,
        "max_tokens_cap": args.max_tokens,
        "max_pass_per_task": args.max_pass_per_task,
        "max_fail_per_task": args.max_fail_per_task,
        "fails_per_pass_target": args.fails_per_pass,
        "provenance_recount": raw_meta,
        "cross_split_dedup_removed_from_train": {
            "total_removed": len(flagged_idxs),
            "by_reason": dedup_reasons,
            "post_removal_remaining_duplicates": 0,
        },
        "contrastive_same_task_fails_in_train": n_same_task_fails,
        "zero_leakage_checks": {
            "train_val_repo_overlap": len(train_repos & val_repos),
            "train_val_task_overlap": len(train_tasks & val_tasks),
            "practice270_task_overlap": len((train_tasks | val_tasks) & prac270),
            "external124_repo_overlap": len((train_repos | val_repos) & ext124_repos),
            "fresh300_repo_overlap": len((train_repos | val_repos) & fresh300_repos),
        },
        "splits": {
            "train": {**token_stats(train_clean), "sha256": train_sha},
            "val_200repos": {**token_stats(val_clean), "sha256": val_sha},
            "test_external124_744": {
                **token_stats(ext744_clean),
                "nonempty_patches": sum(1 for r in ext744_clean if r["has_patch"]),
                "empty_patches": sum(1 for r in ext744_clean if not r["has_patch"]),
                "sha256": ext_sha,
            },
        },
    }
    audit_path = args.out_dir / "dedup_and_provenance_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("\n=== JUDGE DATASET BUILD & AUDIT SUMMARY ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "provenance_recount"}, indent=2))


if __name__ == "__main__":
    main()
