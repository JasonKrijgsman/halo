#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Statistical decision gates for Halo Action Plan v8:
  1. Paired McNemar exact test (`scipy.stats.binomtest`) for parent model selection (`p < 0.05`)
     and final 270-task model lock.
  2. `dev60` full-episode collapse guard comparing a pilot candidate against its parent:
     halts if passes drop by >= 5, empty patches rise by >= 5, or mean tool calls/task rise by >= 25%.
  3. Fisher's exact test (`alternative='greater'`) for the 100-branch investigation continuation check
     testing whether early file hits (`<= 3` calls) predict full-episode passes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from scipy import stats


def load_results_by_task(results_paths: Path | list[Path]) -> dict[str, dict[str, Any]]:
    paths = [results_paths] if isinstance(results_paths, Path) else list(results_paths)
    rows: dict[str, dict[str, Any]] = {}
    for p in paths:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                tid = str(r.get("task_id") or r.get("instance_id") or "")
                if tid:
                    rows[tid] = r
    return rows


def paired_mcnemar_test(
    parent_rows: dict[str, dict[str, Any]],
    candidate_rows: dict[str, dict[str, Any]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One-sided and two-sided exact McNemar test over shared graded tasks."""
    shared = sorted(set(parent_rows) & set(candidate_rows))
    if not shared:
        raise ValueError("No shared task_ids between parent and candidate results")

    both_pass = 0
    both_fail = 0
    parent_only = 0
    cand_only = 0

    for tid in shared:
        p_ok = parent_rows[tid].get("outcome") == "pass" or parent_rows[tid].get("resolved") is True
        c_ok = candidate_rows[tid].get("outcome") == "pass" or candidate_rows[tid].get("resolved") is True
        if p_ok and c_ok:
            both_pass += 1
        elif c_ok and not p_ok:
            cand_only += 1
        elif p_ok and not c_ok:
            parent_only += 1
        else:
            both_fail += 1

    discordant = cand_only + parent_only
    if discordant == 0:
        p_one_sided = 1.0
        p_two_sided = 1.0
    else:
        p_one_sided = float(stats.binomtest(cand_only, discordant, 0.5, alternative="greater").pvalue)
        p_two_sided = float(stats.binomtest(cand_only, discordant, 0.5, alternative="two-sided").pvalue)

    parent_passes = both_pass + parent_only
    cand_passes = both_pass + cand_only
    return {
        "shared_tasks": len(shared),
        "parent_passes": parent_passes,
        "candidate_passes": cand_passes,
        "net_gain_tasks": cand_passes - parent_passes,
        "both_pass": both_pass,
        "candidate_only_pass": cand_only,
        "parent_only_pass": parent_only,
        "both_fail": both_fail,
        "discordant_pairs": discordant,
        "p_value_candidate_greater": round(p_one_sided, 6),
        "p_value_two_sided": round(p_two_sided, 6),
        "alpha": alpha,
        "candidate_beats_parent_statistically": bool(cand_passes > parent_passes and p_one_sided < alpha),
    }


def evaluate_dev60_collapse_guard(
    parent_rows: dict[str, dict[str, Any]],
    candidate_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """v8 Step 2 full-episode collapse guard on dev60:
    Stop and rethink if:
      - passes fall by 5 or more,
      - empty patches rise by 5 or more, or
      - tool calls per task rise by a quarter (>= 25%).
    """
    shared = sorted(set(parent_rows) & set(candidate_rows))
    if not shared:
        raise ValueError("No shared task_ids between parent and candidate dev60 results")

    def summarize(rmap: dict[str, dict[str, Any]]) -> dict[str, float]:
        passes = sum(
            1 for tid in shared if (rmap[tid].get("outcome") == "pass" or rmap[tid].get("resolved") is True)
        )
        empty = sum(1 for tid in shared if int(rmap[tid].get("patch_bytes") or 0) == 0)
        calls = [float(rmap[tid].get("tool_calls") or 0.0) for tid in shared]
        mean_calls = sum(calls) / len(shared)
        return {"passes": passes, "empty_patches": empty, "mean_tool_calls": round(mean_calls, 3)}

    p_stats = summarize(parent_rows)
    c_stats = summarize(candidate_rows)

    pass_drop = int(p_stats["passes"] - c_stats["passes"])
    empty_rise = int(c_stats["empty_patches"] - p_stats["empty_patches"])
    calls_ratio_increase = (
        (c_stats["mean_tool_calls"] - p_stats["mean_tool_calls"]) / max(1e-6, p_stats["mean_tool_calls"])
    )

    reasons: list[str] = []
    if pass_drop >= 5:
        reasons.append(f"passes fell by {pass_drop} (>= 5)")
    if empty_rise >= 5:
        reasons.append(f"empty patches rose by {empty_rise} (>= 5)")
    if calls_ratio_increase >= 0.25:
        reasons.append(f"mean tool calls per task rose by {100.0 * calls_ratio_increase:.1f}% (>= 25%)")

    return {
        "shared_tasks": len(shared),
        "parent": p_stats,
        "candidate": c_stats,
        "pass_drop": pass_drop,
        "empty_patch_rise": empty_rise,
        "tool_calls_relative_change_pct": round(100.0 * calls_ratio_increase, 2),
        "guard_passed": len(reasons) == 0,
        "halt_reasons": reasons,
    }


def evaluate_investigation_file_hit_link(continuation_rollouts_jsonl: Path, alpha: float = 0.05) -> dict[str, Any]:
    """Check on 100 continued investigation branches whether an early file hit predicts a full-episode pass."""
    hit_pass = 0
    hit_fail = 0
    miss_pass = 0
    miss_fail = 0

    for ln in continuation_rollouts_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        for b in r.get("branches") or []:
            hit = bool(b.get("file_hit"))
            res = bool(b.get("resolved"))
            if hit and res:
                hit_pass += 1
            elif hit and not res:
                hit_fail += 1
            elif (not hit) and res:
                miss_pass += 1
            else:
                miss_fail += 1

    table = [[hit_pass, hit_fail], [miss_pass, miss_fail]]
    odds_ratio, p_val = stats.fisher_exact(table, alternative="greater")
    hit_tot = hit_pass + hit_fail
    miss_tot = miss_pass + miss_fail
    hit_rate = hit_pass / max(1, hit_tot)
    miss_rate = miss_pass / max(1, miss_tot)

    return {
        "total_branches": hit_tot + miss_tot,
        "file_hit_branches": hit_tot,
        "file_hit_passes": hit_pass,
        "pass_rate_given_file_hit_pct": round(100.0 * hit_rate, 2),
        "file_miss_branches": miss_tot,
        "file_miss_passes": miss_pass,
        "pass_rate_given_file_miss_pct": round(100.0 * miss_rate, 2),
        "odds_ratio": float(odds_ratio) if odds_ratio == odds_ratio else None,
        "fisher_p_value_greater": round(float(p_val), 6),
        "file_hit_predicts_pass": bool(hit_tot > 0 and hit_rate > miss_rate and p_val < alpha),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_mc = sub.add_parser("paired", help="Run paired McNemar exact test on one or more results.jsonl files.")
    p_mc.add_argument("--parent-jsonl", type=Path, nargs="+", required=True)
    p_mc.add_argument("--candidate-jsonl", type=Path, nargs="+", required=True)
    p_mc.add_argument("--alpha", type=float, default=0.05)
    p_mc.add_argument("--out-json", type=Path, default=None)

    p_dg = sub.add_parser("dev60-guard", help="Evaluate dev60 full-episode collapse guard.")
    p_dg.add_argument("--parent-jsonl", type=Path, nargs="+", required=True)
    p_dg.add_argument("--candidate-jsonl", type=Path, nargs="+", required=True)
    p_dg.add_argument("--out-json", type=Path, default=None)

    p_inv = sub.add_parser("inv-check", help="Evaluate 100-branch investigation file-hit vs pass link.")
    p_inv.add_argument("--rollouts-jsonl", type=Path, required=True)
    p_inv.add_argument("--alpha", type=float, default=0.05)
    p_inv.add_argument("--out-json", type=Path, default=None)

    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "paired":
        res = paired_mcnemar_test(
            load_results_by_task(args.parent_jsonl),
            load_results_by_task(args.candidate_jsonl),
            alpha=args.alpha,
        )
    elif args.cmd == "dev60-guard":
        res = evaluate_dev60_collapse_guard(
            load_results_by_task(args.parent_jsonl),
            load_results_by_task(args.candidate_jsonl),
        )
    elif args.cmd == "inv-check":
        res = evaluate_investigation_file_hit_link(args.rollouts_jsonl, alpha=args.alpha)
    else:
        return 1

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
