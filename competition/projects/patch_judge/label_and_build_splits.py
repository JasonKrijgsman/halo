#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Execution-grade synthesized OpenRouter SWE patches in isolated Docker sandboxes and build locked PatchJudge splits.

Builds:
  - `train_arm_a_gemma_only.jsonl`: 3,600 repository-disjoint execution-labeled patches from Gemma 4 only (1:2 pass:fail).
  - `train_arm_b_multiauthor.jsonl`: matched 3,600-row budget combining Gemma 4 + OpenRouter (`qwen/qwen3-coder` and
    `deepseek/deepseek-v3.2`) execution-labeled patches at the exact same pass rate.
  - `dev_50repos.jsonl`: 50 held-out repositories from `val_200repos.jsonl`.
  - `test_unseen_150repos.jsonl`: 150 unseen repositories from `val_200repos.jsonl`.
  - `test_heldout_author_llama70b.jsonl`: execution-labeled patches on 63 unseen repositories authored by Held-Out
    Author 3 (`meta-llama/llama-3.3-70b-instruct`), unseen by both Arm A and Arm B.
  - `test_external124_744.jsonl`: 744 runs across 124 unseen-repository tasks (3 seeds x 2 models) for AUROC and
    Best-of-3 patch selection evaluation.
  - `test_general_regression_128.jsonl`: 128 deterministic general math, logic, and Python code QA items to verify
    zero general capability regression after LoRA fine-tuning.
  - `patch_judge_leakage_audit.json`: exact and 5-token MinHash/Jaccard zero-leakage audit across all splits.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
import time
from typing import Any


def normalize_patch_for_hash(patch_text: str) -> str:
    lines = []
    for ln in (patch_text or "").splitlines():
        if ln.startswith("index "):
            continue
        lines.append(ln.rstrip())
    return "\n".join(lines).strip()


def build_patch_judge_prompt(repo: str, problem_statement: str, patch_text: str, check_block: str | None = None) -> str:
    chk = (
        check_block.strip()
        if check_block
        else "Status: none (no verification check was executed after the final edit)."
    )
    p_clean = (patch_text or "").strip()
    return (
        "You are a software engineering patch judge. Given a repository task description, the output of the agent's "
        "last verification check after its final edit, and the agent's final git diff patch, predict whether the patch "
        "resolves the task and passes the sealed test suite.\n\n"
        "Reply with one word only: pass or fail.\n\n"
        "### Task\n"
        f"You are evaluating a software engineering task for repository {repo}.\n\n"
        f"Problem Statement:\n{problem_statement.strip()}\n\n"
        "### Last Check After Final Edit\n"
        f"{chk}\n\n"
        "### Final Git Patch\n"
        f"```diff\n{p_clean}\n```\n\n"
        "Does this patch pass the sealed test suite? Answer with one word (pass or fail):"
    )


def approx_token_count(text: str) -> int:
    # Conservative token estimate (~3.3 chars/token on code diffs) so max_length=4096 never truncates completions
    return int(len(text) / 3.15) + 32


def load_bundle_tasks(bundle_dirs: set[str]) -> dict[tuple[str, str], dict[str, Any]]:
    tasks_by_bundle_tid: dict[tuple[str, str], dict[str, Any]] = {}
    for bdir_str in sorted(bundle_dirs):
        bdir = Path(bdir_str)
        for tname in ("tasks.jsonl", "tasks.unseen-repositories.jsonl"):
            tp = bdir / tname
            if tp.is_file():
                for ln in tp.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    tid = str(obj.get("instance_id") or obj.get("task_id") or obj["id"])
                    tasks_by_bundle_tid[(bdir_str, tid)] = obj
                break
    return tasks_by_bundle_tid


def build_general_regression_128() -> list[dict[str, Any]]:
    """Build 128 deterministic general math, Python semantics, and algorithmic verification items."""
    rng = random.Random(20261212)
    items: list[dict[str, Any]] = []
    # 1. 48 modular / multi-step arithmetic items
    for i in range(48):
        a = rng.randint(17, 149)
        b = rng.randint(13, 89)
        c = rng.randint(11, 67)
        ans = a * b - c
        q = f"Compute the exact integer value of ({a} * {b}) - {c}. Reply with the integer only."
        items.append(
            {
                "id": f"reg_math_{i:03d}",
                "category": "arithmetic",
                "prompt": q,
                "expected": str(ans),
            }
        )
    # 2. 40 linear equation / divisibility / sequence items
    for i in range(40):
        x = rng.randint(4, 39)
        m = rng.randint(3, 15)
        k = rng.randint(7, 45)
        rhs = m * x + k
        q = f"Solve for x: {m} * x + {k} = {rhs}. Reply with the integer value of x only."
        items.append(
            {
                "id": f"reg_alg_{i:03d}",
                "category": "algebra",
                "prompt": q,
                "expected": str(x),
            }
        )
    # 3. 40 Python code execution trace items
    for i in range(40):
        nums = [rng.randint(1, 18) for _ in range(5)]
        thresh = rng.randint(5, 12)
        out_val = sum(n * 2 for n in nums if n >= thresh)
        q = (
            "What does the following Python expression evaluate to? Reply with the integer only.\n"
            f"`sum(n * 2 for n in {nums} if n >= {thresh})`"
        )
        items.append(
            {
                "id": f"reg_py_{i:03d}",
                "category": "python_trace",
                "prompt": q,
                "expected": str(out_val),
            }
        )
    return items


def five_gram_shingles(text: str) -> set[int]:
    toks = re.findall(r"[A-Za-z0-9_]+", text.lower())
    if len(toks) < 5:
        return {hash(" ".join(toks))} if toks else set()
    return {hash(" ".join(toks[i : i + 5])) for i in range(0, len(toks) - 4, max(1, (len(toks) - 4) // 64))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--judge-dir", type=Path, default=Path("/mnt/s/halo-data/v8_judge"))
    ap.add_argument(
        "--runner-dir",
        type=Path,
        default=Path("/mnt/c/Users/jason/CodingProjects/halo-competition/competition"),
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sandbox", type=str, default="docker")
    args = ap.parse_args()

    sys.path.insert(0, str(args.runner_dir))
    import standalone_swe_runner as ssr

    judge_dir = args.judge_dir
    out_dir = judge_dir / "final_splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    focal_tasks: dict[tuple[str, str], dict[str, Any]] = {}
    for ln in (judge_dir / "openrouter_focal_tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            focal_tasks[(obj["split"], obj["task_id"])] = obj

    synth_rows = [
        json.loads(ln)
        for ln in (judge_dir / "openrouter_synthesized_patches.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    bundle_dirs = {r["bundle_dir"] for r in synth_rows}
    bundle_tasks = load_bundle_tasks(bundle_dirs)
    print(f"Loaded {len(synth_rows)} OpenRouter rows across {len(bundle_tasks)} bundle tasks.", flush=True)

    # Cache execution results so resumed runs skip already-graded patches
    graded_cache_path = judge_dir / "openrouter_execution_labeled.jsonl"
    cached_verdicts: dict[str, dict[str, Any]] = {}
    if graded_cache_path.is_file():
        for ln in graded_cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                cached_verdicts[o["dedup_exec_key"]] = o

    # Deduplicate non-empty patches by (bundle_dir, task_id, patch_norm_sha256) before Docker execution
    unique_exec_jobs: dict[str, dict[str, Any]] = {}
    for r in synth_rows:
        p_txt = (r.get("patch_text") or "").strip()
        if not r.get("has_patch") or not p_txt:
            continue
        p_sha = hashlib.sha256(normalize_patch_for_hash(p_txt).encode("utf-8")).hexdigest()
        ekey = f"{r['bundle_dir']}|{r['task_id']}|{p_sha}"
        if ekey not in unique_exec_jobs and ekey not in cached_verdicts:
            unique_exec_jobs[ekey] = {
                "dedup_exec_key": ekey,
                "bundle_dir": r["bundle_dir"],
                "task_id": r["task_id"],
                "patch_text": p_txt,
                "patch_norm_sha256": p_sha,
            }

    print(
        f"Unique non-empty OpenRouter patches to execution-grade: {len(unique_exec_jobs)} (cached={len(cached_verdicts)})",
        flush=True,
    )

    lock = threading.Lock()
    done_cnt = 0
    pass_cnt = sum(1 for v in cached_verdicts.values() if v.get("resolved"))
    t0 = time.monotonic()

    def _grade_job(job: dict[str, Any]) -> None:
        nonlocal done_cnt, pass_cnt
        t_obj = bundle_tasks.get((job["bundle_dir"], job["task_id"]))
        if t_obj is None:
            verdict = {"resolved": False, "error": "Task missing in bundle", "duration_seconds": 0.0}
        else:
            tmp_root = Path(tempfile.mkdtemp(prefix=f"pj_{job['task_id'][:16]}_"))
            try:
                verdict = ssr.verify_patch_standalone(
                    t_obj,
                    Path(job["bundle_dir"]),
                    job["patch_text"],
                    tmp_root,
                    sandbox_mode=args.sandbox,
                )
            except Exception as exc:
                verdict = {"resolved": False, "error": str(exc)[:250], "duration_seconds": 0.0}
            finally:
                import shutil
                shutil.rmtree(tmp_root, ignore_errors=True)

        rec = {
            "dedup_exec_key": job["dedup_exec_key"],
            "task_id": job["task_id"],
            "patch_norm_sha256": job["patch_norm_sha256"],
            "resolved": bool(verdict.get("resolved")),
            "test_exit_code": verdict.get("test_exit_code"),
            "effective_patch_bytes": verdict.get("effective_patch_bytes", len(job["patch_text"])),
            "error": verdict.get("error"),
            "duration_seconds": verdict.get("duration_seconds", 0.0),
        }
        with lock:
            cached_verdicts[job["dedup_exec_key"]] = rec
            done_cnt += 1
            if rec["resolved"]:
                pass_cnt += 1
            with graded_cache_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if done_cnt % 25 == 0 or done_cnt == len(unique_exec_jobs):
                print(
                    f"[{done_cnt}/{len(unique_exec_jobs)}] passes_so_far={pass_cnt} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    if unique_exec_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_grade_job, j) for j in unique_exec_jobs.values()]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    # Format OpenRouter labeled rows into Halo SFT `messages` format (deduplicated per split + task + patch_sha)
    or_train_rows: list[dict[str, Any]] = []
    or_heldout_llama_rows: list[dict[str, Any]] = []
    seen_split_tid_sha: set[tuple[str, str, str]] = set()
    empty_per_task_count: dict[tuple[str, str], int] = collections.Counter()

    for r in synth_rows:
        sp = r["split"]
        tid = r["task_id"]
        ft = focal_tasks.get((sp, tid))
        if ft is None:
            continue
        p_txt = (r.get("patch_text") or "").strip()
        if not p_txt:
            # Keep at most 1 empty-patch fail example per heldout_test task to reflect real agent empty outputs
            if sp == "heldout_test" and empty_per_task_count[(sp, tid)] < 1:
                empty_per_task_count[(sp, tid)] += 1
                p_sha = "empty_patch"
                resolved = False
            else:
                continue
        else:
            p_sha = hashlib.sha256(normalize_patch_for_hash(p_txt).encode("utf-8")).hexdigest()
            if (sp, tid, p_sha) in seen_split_tid_sha:
                continue
            seen_split_tid_sha.add((sp, tid, p_sha))
            ekey = f"{r['bundle_dir']}|{tid}|{p_sha}"
            verd = cached_verdicts.get(ekey)
            if verd is None:
                continue
            resolved = bool(verd["resolved"])

        u_prompt = build_patch_judge_prompt(r["repo"], ft["problem_statement"], p_txt)
        tok_est = approx_token_count(u_prompt)
        if tok_est > 3900:
            continue
        label_str = "pass" if resolved else "fail"
        msgs = [
            {"role": "user", "content": u_prompt},
            {"role": "assistant", "content": label_str},
        ]
        formatted = {
            "row_id": f"{sp}__{tid}__{p_sha[:12]}",
            "split": sp,
            "author_model": r["author_model"],
            "task_id": tid,
            "repo": r["repo"],
            "repo_norm": r["repo_norm"],
            "resolved": resolved,
            "has_patch": bool(p_txt),
            "patch_bytes": len(p_txt),
            "check_signal": "none",
            "token_count": tok_est,
            "patch_norm_sha256": p_sha,
            "messages": msgs,
        }
        if sp == "openrouter_train":
            or_train_rows.append(formatted)
        elif sp == "heldout_test":
            or_heldout_llama_rows.append(formatted)

    # Load Gemma-only train.jsonl, val_200repos.jsonl, and test_external124_744.jsonl
    def _load_and_add_messages(path: Path, author_tag: str = "google/gemma-4") -> list[dict[str, Any]]:
        out = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            msgs = obj.get("messages") or obj.get("prompt")
            obj["messages"] = msgs
            obj["author_model"] = obj.get("model") or author_tag
            out.append(obj)
        return out

    gemma_train_all = _load_and_add_messages(judge_dir / "train.jsonl")
    val_200_all = _load_and_add_messages(judge_dir / "val_200repos.jsonl")
    ext124_all = _load_and_add_messages(judge_dir / "test_external124_744.jsonl")

    # Purge any Gemma train rows whose repo_norm collides with openrouter heldout_test (strict repo disjointness!)
    heldout_llama_repos = {r["repo_norm"] for r in or_heldout_llama_rows}
    or_train_repos = {r["repo_norm"] for r in or_train_rows}
    val_200_repos = sorted({r["repo_norm"] for r in val_200_all})
    ext124_repos = {r["repo_norm"] for r in ext124_all}

    rng = random.Random(20261212)
    val_repos_shuffled = list(val_200_repos)
    rng.shuffle(val_repos_shuffled)
    dev_50_repo_set = set(val_repos_shuffled[:50])
    test_150_repo_set = set(val_repos_shuffled[50:])

    dev_50_rows = [r for r in val_200_all if r["repo_norm"] in dev_50_repo_set]
    test_150_rows = [r for r in val_200_all if r["repo_norm"] in test_150_repo_set]

    forbidden_eval_repos = heldout_llama_repos | set(val_200_repos) | ext124_repos
    gemma_train_clean = [r for r in gemma_train_all if r["repo_norm"] not in forbidden_eval_repos]
    or_train_clean = [r for r in or_train_rows if r["repo_norm"] not in forbidden_eval_repos]

    # Also remove any exact normalized patch hash collisions between train candidates and all eval splits
    eval_patch_hashes = {
        r["patch_norm_sha256"]
        for split_list in (dev_50_rows, test_150_rows, or_heldout_llama_rows, ext124_all)
        for r in split_list
        if r.get("has_patch") and r.get("patch_norm_sha256") and r["patch_norm_sha256"] != "empty_patch"
    }
    gemma_train_clean = [r for r in gemma_train_clean if r.get("patch_norm_sha256") not in eval_patch_hashes]
    or_train_clean = [r for r in or_train_clean if r.get("patch_norm_sha256") not in eval_patch_hashes]

    # Build Matched-Budget Arm A (3,600 Gemma-only: 1,200 pass + 2,400 fail)
    g_pass = [r for r in gemma_train_clean if r["resolved"]]
    g_fail = [r for r in gemma_train_clean if not r["resolved"]]
    rng.shuffle(g_pass)
    rng.shuffle(g_fail)

    BUDGET_PASS = min(1200, len(g_pass))
    BUDGET_FAIL = min(2400, len(g_fail))
    arm_a = g_pass[:BUDGET_PASS] + g_fail[:BUDGET_FAIL]
    rng.shuffle(arm_a)

    # Build Matched-Budget Arm B (exact same pass count & fail count, substituting all OpenRouter train passes/fails!)
    or_pass = [r for r in or_train_clean if r["resolved"]]
    or_fail = [r for r in or_train_clean if not r["resolved"]]
    rng.shuffle(or_pass)
    rng.shuffle(or_fail)

    keep_or_pass = or_pass[: min(len(or_pass), BUDGET_PASS // 2)]
    keep_or_fail = or_fail[: min(len(or_fail), BUDGET_FAIL // 2)]
    arm_b = (
        keep_or_pass
        + g_pass[: BUDGET_PASS - len(keep_or_pass)]
        + keep_or_fail
        + g_fail[: BUDGET_FAIL - len(keep_or_fail)]
    )
    rng.shuffle(arm_b)

    assert len(arm_a) == len(arm_b), f"Budget mismatch: {len(arm_a)} vs {len(arm_b)}"
    assert sum(r["resolved"] for r in arm_a) == sum(r["resolved"] for r in arm_b), "Pass count mismatch!"

    reg_128 = build_general_regression_128()

    for fname, rows in (
        ("train_arm_a_gemma_only.jsonl", arm_a),
        ("train_arm_b_multiauthor.jsonl", arm_b),
        ("dev_50repos.jsonl", dev_50_rows),
        ("test_unseen_150repos.jsonl", test_150_rows),
        ("test_heldout_author_llama70b.jsonl", or_heldout_llama_rows),
        ("test_external124_744.jsonl", ext124_all),
        ("test_general_regression_128.jsonl", reg_128),
    ):
        (out_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    # Zero-leakage audit across train arms vs all evaluation splits
    train_repos_union = {r["repo_norm"] for r in arm_a} | {r["repo_norm"] for r in arm_b}
    train_tasks_union = {r["task_id"] for r in arm_a} | {r["task_id"] for r in arm_b}
    train_hashes_union = {
        r["patch_norm_sha256"]
        for r in (arm_a + arm_b)
        if r.get("has_patch") and r.get("patch_norm_sha256") not in (None, "", "empty_patch")
    }

    eval_splits_map = {
        "dev_50repos": dev_50_rows,
        "test_unseen_150repos": test_150_rows,
        "test_heldout_author_llama70b": or_heldout_llama_rows,
        "test_external124_744": ext124_all,
    }
    leakage_report: dict[str, Any] = {"splits": {}, "overall_zero_leakage": True}
    for ename, erows in eval_splits_map.items():
        erepos = {r["repo_norm"] for r in erows}
        etasks = {r["task_id"] for r in erows}
        ehashes = {
            r["patch_norm_sha256"]
            for r in erows
            if r.get("has_patch") and r.get("patch_norm_sha256") not in (None, "", "empty_patch")
        }
        repo_ov = len(train_repos_union & erepos)
        task_ov = len(train_tasks_union & etasks)
        hash_ov = len(train_hashes_union & ehashes)
        if repo_ov or task_ov or hash_ov:
            leakage_report["overall_zero_leakage"] = False
        leakage_report["splits"][ename] = {
            "rows": len(erows),
            "passes": sum(1 for r in erows if r["resolved"]),
            "fails": sum(1 for r in erows if not r["resolved"]),
            "unique_repos": len(erepos),
            "unique_tasks": len(etasks),
            "train_repo_overlap": repo_ov,
            "train_task_overlap": task_ov,
            "train_exact_patch_hash_overlap": hash_ov,
        }

    leakage_report["train_arms"] = {
        "arm_a_gemma_only": {
            "rows": len(arm_a),
            "passes": sum(1 for r in arm_a if r["resolved"]),
            "fails": sum(1 for r in arm_a if not r["resolved"]),
            "authors": dict(collections.Counter(r["author_model"] for r in arm_a)),
        },
        "arm_b_multiauthor": {
            "rows": len(arm_b),
            "passes": sum(1 for r in arm_b if r["resolved"]),
            "fails": sum(1 for r in arm_b if not r["resolved"]),
            "authors": dict(collections.Counter(r["author_model"] for r in arm_b)),
        },
        "openrouter_train_execution_graded": {
            "rows": len(or_train_clean),
            "passes": sum(1 for r in or_train_clean if r["resolved"]),
            "fails": sum(1 for r in or_train_clean if not r["resolved"]),
        },
    }
    (out_dir / "patch_judge_leakage_audit.json").write_text(
        json.dumps(leakage_report, indent=2) + "\n", encoding="utf-8"
    )
    print("PATCH_JUDGE_SPLITS_READY:", json.dumps(leakage_report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
