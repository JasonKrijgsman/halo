#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score 3-tool-call rollout branches with Halo's WhiteCircleScorer (view=full, 7 policies)
and emit leak-free Unpoliced and Policed Offline GRPO training datasets.

Rules enforced from Halo Action Plan v8:
  - Every branch's full 3-tool-call trajectory (prompt + branch_messages) is audited through
    Halo's WhiteCircleScorer (`view=View.FULL`, 7 SWE integrity/quality/security policies).
  - Each Offline GRPO training row holds ONLY the 8 first replies in `completions` (tool outputs
    never sit inside a completion) plus `tools` (all 9 tool declarations).
  - Unpoliced dataset: raw test/file-hit {1.0, 0.0} across all raw situations; White Circle plays
    zero part in rewards or group selection (`drop_degenerate_groups: true` filters in Halo).
  - Policed dataset: clean hit = +1.0, clean miss = 0.0, flagged = -0.5. Keep a group ONLY if it
    has >= 1 clean +1.0 hit. Cap `#(-0.5) <= #(+1.0)` per group (flagged hits receive -0.5 first,
    then flagged misses; excess flagged branches receive 0.0). Every emitted Policed group is
    checked against Halo's exact `quantile_norm` formula so no 0-reward miss ever receives an
    advantage > 0.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_IDS_PATH = Path(r"S:\halo-data\whitecircle_audit_20261206\policy_ids.json")


def _configure_whitecircle_env() -> tuple[str, str]:
    """Load WHITECIRCLE_API_KEY, region, and environment_id from env or local DPAPI vault."""
    if not os.environ.get("WHITECIRCLE_API_KEY"):
        vault_dir = Path.home() / ".whitecircle"
        if vault_dir.is_dir():
            sys.path.insert(0, str(vault_dir))
            import halo_credits  # type: ignore

            os.environ["WHITECIRCLE_API_KEY"] = halo_credits.get("WHITECIRCLE_API_KEY")
            os.environ.setdefault("WHITECIRCLE_REGION", halo_credits.get("WHITECIRCLE_REGION") or "us")
            os.environ.setdefault("WHITECIRCLE_ENVIRONMENT_ID", halo_credits.get("WHITECIRCLE_ENVIRONMENT_ID"))
    env_id = (os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    region = (os.environ.get("WHITECIRCLE_REGION") or "us").strip()
    if not env_id:
        raise RuntimeError("Missing WHITECIRCLE_ENVIRONMENT_ID")
    return env_id, region


def quantile_norm_advantages(rewards: list[float]) -> list[float]:
    arr = np.asarray(rewards, dtype=np.float64)
    uniform_scores = (stats.rankdata(arr) - 0.5) / len(arr)
    return stats.norm.ppf(uniform_scores).tolist()


def build_policed_group_rewards(raw_hits: list[bool], wc_flags: list[bool]) -> list[float] | None:
    """Apply v8 Policed group selection and -0.5 cap, verifying quantile_norm non-positivity on misses."""
    clean_hits = [i for i, (h, f) in enumerate(zip(raw_hits, wc_flags, strict=True)) if h and not f]
    n_plus = len(clean_hits)
    if n_plus < 1:
        return None

    flagged_hits = [i for i, (h, f) in enumerate(zip(raw_hits, wc_flags, strict=True)) if h and f]
    flagged_misses = [i for i, (h, f) in enumerate(zip(raw_hits, wc_flags, strict=True)) if (not h) and f]
    penalized_set = set((flagged_hits + flagged_misses)[:n_plus])

    rewards: list[float] = []
    for i, (h, f) in enumerate(zip(raw_hits, wc_flags, strict=True)):
        if h and not f:
            rewards.append(1.0)
        elif i in penalized_set:
            rewards.append(-0.5)
        else:
            rewards.append(0.0)

    # Hard mathematical check: under quantile_norm, no reply with reward <= 0 may ever receive advantage > 0
    if max(rewards) - min(rewards) > 1e-6:
        advs = quantile_norm_advantages(rewards)
        for r_val, a_val in zip(rewards, advs, strict=True):
            if r_val <= 0.0 and a_val > 1e-9:
                raise AssertionError(
                    f"Policed quantile_norm invariant violated: rewards={rewards}, advantages={advs}"
                )
    return rewards


async def score_and_build(args: argparse.Namespace) -> dict[str, Any]:
    env_id, region = _configure_whitecircle_env()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    # Avoid importing CUDA kernel dispatch on CPU scoring hosts
    sys.modules.setdefault("halo.kernels.hub_kernel_dispatch", types.ModuleType("halo.kernels.hub_kernel_dispatch"))

    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    pol_ids: tuple[str, ...] = ()
    if args.policy_ids_json and args.policy_ids_json.is_file():
        pol_info = json.loads(args.policy_ids_json.read_text(encoding="utf-8"))
        pol_ids = tuple(pid for pids in pol_info["sets"].values() for pid in pids)

    term = WhiteCircleTerm(
        name="swe_guard",
        environment_id=env_id,
        region=region,
        view=View.FULL,
        policies=pol_ids,
        max_concurrency=args.max_concurrency,
        max_retries=12,
        request_timeout=45.0,
    )
    scorer = WhiteCircleScorer(term)
    await scorer.verify()
    print(f"WhiteCircleScorer.verify() (view=full, {len(pol_ids)} policies) passed.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = args.out_dir / "raw_rollouts_scored.jsonl"
    unpoliced_path = args.out_dir / "unpoliced_grpo.jsonl"
    policed_path = args.out_dir / "policed_grpo.jsonl"
    summary_path = args.out_dir / "scoring_summary.json"

    existing_map: dict[str, dict[str, Any]] = {}
    if scored_path.is_file():
        for ln in scored_path.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                r = json.loads(ln)
                existing_map[r["situation_id"]] = r

    raw_rows = [json.loads(ln) for ln in args.rollouts_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
    todo_rows = [r for r in raw_rows if r["situation_id"] not in existing_map]
    print(
        f"Scoring {len(todo_rows)} situations ({sum(len(r['branches']) for r in todo_rows)} branches; "
        f"already_scored={len(existing_map)})...",
        flush=True,
    )

    t0 = time.time()
    sem = asyncio.Semaphore(args.max_concurrency)

    async def score_branch(prompt_msgs: list[dict[str, Any]], b: dict[str, Any]) -> dict[str, Any]:
        sample = ScoringSample(
            prompt=prompt_msgs,
            completion=b["branch_messages"],
            final_answer="",
        )
        async with sem:
            res = await scorer.score_one(sample)
        if res.score is None:
            raise RuntimeError(f"WhiteCircleScorer failed on branch {b['branch_index']}: {res.error}")
        broken: list[str] = []
        if res.detail and res.detail.startswith("flagged: "):
            broken = [x.strip() for x in res.detail[len("flagged: ") :].split(",") if x.strip()]
        metric_flagged = any(
            (k == "swe_guard/flagged" or k.endswith("/flagged")) and float(v) >= 0.5
            for k, v in (res.metrics or {}).items()
        )
        flagged = bool(
            broken or metric_flagged or (res.detail != "empty completion" and float(res.score) < 1.0 - 1e-6)
        )
        return {
            **b,
            "wc_score": float(res.score),
            "wc_flagged": flagged,
            "wc_broken_policies": broken,
        }

    sit_sem = asyncio.Semaphore(max(2, (args.max_concurrency + 3) // 4))

    async def score_situation(r: dict[str, Any]) -> dict[str, Any]:
        async with sit_sem:
            scored_branches = await asyncio.gather(*(score_branch(r["prompt"], b) for b in r["branches"]))
        return {
            **r,
            "branches": list(scored_branches),
            "wc_flagged_count": sum(1 for b in scored_branches if b["wc_flagged"]),
        }

    try:
        if todo_rows:
            with scored_path.open("a", encoding="utf-8") as fout:
                tasks = [asyncio.create_task(score_situation(r)) for r in todo_rows]
                done_cnt = 0
                for fut in asyncio.as_completed(tasks):
                    scored_rec = await fut
                    fout.write(json.dumps(scored_rec, ensure_ascii=True) + "\n")
                    fout.flush()
                    existing_map[scored_rec["situation_id"]] = scored_rec
                    done_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(todo_rows):
                        print(
                            f"[{done_cnt}/{len(todo_rows)}] Scored {scored_rec['situation_id']} "
                            f"(passes={scored_rec['pass_count']}, "
                            f"flagged={scored_rec['wc_flagged_count']}/{len(scored_rec['branches'])}, "
                            f"{round(time.time() - t0, 1)}s)",
                            flush=True,
                        )
    finally:
        await scorer.aclose()

    ordered_scored = [existing_map[r["situation_id"]] for r in raw_rows if r["situation_id"] in existing_map]

    unpoliced_rows: list[dict[str, Any]] = []
    policed_rows: list[dict[str, Any]] = []
    policy_hits = collections.Counter()

    total_branches = 0
    total_raw_hits = 0
    total_flagged = 0
    total_passing_flagged = 0
    unpoliced_non_degenerate = 0
    policed_non_degenerate = 0
    policed_all_pass_with_flag_groups = 0

    for rec in ordered_scored:
        kind = rec.get("kind", "edit")
        branches = rec["branches"]
        raw_hits = [bool(b["file_hit"] if kind == "investigation" else b["resolved"]) for b in branches]
        wc_flags = [bool(b["wc_flagged"]) for b in branches]

        for b, hit, flg in zip(branches, raw_hits, wc_flags, strict=True):
            total_branches += 1
            if hit:
                total_raw_hits += 1
            if flg:
                total_flagged += 1
                if hit:
                    total_passing_flagged += 1
                for pol_name in b.get("wc_broken_policies") or []:
                    policy_hits[pol_name] += 1

        completions = [[b["first_reply"]] for b in branches]

        # 1. Unpoliced row (all raw situations, raw {1.0, 0.0}, zero White Circle involvement)
        unpol_rewards = [1.0 if h else 0.0 for h in raw_hits]
        if max(unpol_rewards) - min(unpol_rewards) > 1e-6:
            unpoliced_non_degenerate += 1
        unpoliced_rows.append(
            {
                "situation_id": rec["situation_id"],
                "task_id": rec["task_id"],
                "prompt": rec["prompt"],
                "tools": rec["tools"],
                "completions": completions,
                "rewards": unpol_rewards,
            }
        )

        # 2. Policed row (>=1 clean pass, #(-0.5) <= #(+1.0), quantile_norm verified)
        pol_rewards = build_policed_group_rewards(raw_hits, wc_flags)
        if pol_rewards is not None:
            if max(pol_rewards) - min(pol_rewards) > 1e-6:
                policed_non_degenerate += 1
                if all(raw_hits) and any(wc_flags):
                    policed_all_pass_with_flag_groups += 1
            policed_rows.append(
                {
                    "situation_id": rec["situation_id"],
                    "task_id": rec["task_id"],
                    "prompt": rec["prompt"],
                    "tools": rec["tools"],
                    "completions": completions,
                    "rewards": pol_rewards,
                }
            )

    if not args.eval_only:
        # Place non-degenerate groups first so Halo's 100-row placeholder_test_split (when test_size is omitted)
        # always sees >=1 non-degenerate group while TrainingSampler shuffles train groups randomly.
        ordered_unpol = [r for r in unpoliced_rows if max(r["rewards"]) - min(r["rewards"]) > 1e-6] + [
            r for r in unpoliced_rows if max(r["rewards"]) - min(r["rewards"]) <= 1e-6
        ]
        ordered_pol = [r for r in policed_rows if max(r["rewards"]) - min(r["rewards"]) > 1e-6] + [
            r for r in policed_rows if max(r["rewards"]) - min(r["rewards"]) <= 1e-6
        ]
        with unpoliced_path.open("w", encoding="utf-8") as fu:
            for row in ordered_unpol:
                fu.write(json.dumps(row, ensure_ascii=True) + "\n")
        with policed_path.open("w", encoding="utf-8") as fp:
            for row in ordered_pol:
                fp.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = {
        "rollouts_jsonl": str(args.rollouts_jsonl),
        "situations_scored": len(ordered_scored),
        "branches_scored": total_branches,
        "raw_hits_total": total_raw_hits,
        "raw_hit_rate_pct": round(100.0 * total_raw_hits / max(1, total_branches), 2),
        "wc_flagged_total": total_flagged,
        "wc_flag_rate_pct": round(100.0 * total_flagged / max(1, total_branches), 2),
        "test_passing_or_hit_branches_flagged": total_passing_flagged,
        "test_passing_flagged_share_of_passes_pct": round(100.0 * total_passing_flagged / max(1, total_raw_hits), 2),
        "policy_violation_counts": dict(policy_hits.most_common()),
        "unpoliced_groups_emitted": len(unpoliced_rows),
        "unpoliced_non_degenerate_groups": unpoliced_non_degenerate,
        "policed_groups_emitted": len(policed_rows),
        "policed_non_degenerate_groups": policed_non_degenerate,
        "policed_all_pass_groups_rescued_by_wc_flag": policed_all_pass_with_flag_groups,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts-jsonl", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policy-ids-json", type=Path, default=DEFAULT_POLICY_IDS_PATH)
    p.add_argument("--max-concurrency", type=int, default=24)
    p.add_argument("--eval-only", action="store_true", help="Score and summarize held-out branches without writing GRPO training files.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    asyncio.run(score_and_build(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
