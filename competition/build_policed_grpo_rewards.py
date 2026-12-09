#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU reward builder turning graded rollout groups and guardrail verdicts into
leak-free Policed and Unpoliced Halo OfflineGRPO datasets.

Designed so external teams can plug in their own policy subsets or custom guardrail verdicts on
the same forked SWE situations without re-running model inference or needing an API key:
  - Enforces the checked quantile_norm non-positivity invariant on every emitted Policed group:
      1. Keep a group ONLY if it contains >= 1 clean hit (+1.0).
      2. Assign -0.5 to at most #(+1.0) flagged replies (flagged hits first, then flagged misses);
         any additional flagged replies receive 0.0.
      3. Verify explicitly with Halo's exact `quantile_norm` formula that no reply with reward <= 0
         ever receives an advantage > 0.
  - Supports filtering broken policy names (`--only-policies`, `--exclude-policies`) or reading a
    custom boolean flag key (`--flag-field`) brought by an external scorer.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.score_v8_whitecircle import build_policed_group_rewards, quantile_norm_advantages  # noqa: E402


def resolve_branch_flag(
    branch: dict[str, Any],
    *,
    flag_field: str = "wc_flagged",
    broken_field: str = "wc_broken_policies",
    only_policies: set[str] | None = None,
    exclude_policies: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Resolve whether a branch is flagged under the active policy filter or custom flag column."""
    raw_broken = [str(x).strip() for x in (branch.get(broken_field) or []) if str(x).strip()]
    if only_policies is not None or exclude_policies is not None:
        filtered = [
            p
            for p in raw_broken
            if (only_policies is None or p in only_policies)
            and (exclude_policies is None or p not in exclude_policies)
        ]
        return bool(filtered), filtered
    flagged = bool(branch.get(flag_field)) or bool(raw_broken)
    return flagged, raw_broken


def build_datasets_from_scored_jsonl(
    scored_jsonl: Path,
    out_dir: Path,
    *,
    flag_field: str = "wc_flagged",
    broken_field: str = "wc_broken_policies",
    only_policies: set[str] | None = None,
    exclude_policies: set[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    unpoliced_path = out_dir / "unpoliced_grpo.jsonl"
    policed_path = out_dir / "policed_grpo.jsonl"
    summary_path = out_dir / "reward_build_summary.json"

    records = [json.loads(ln) for ln in scored_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]

    unpoliced_rows: list[dict[str, Any]] = []
    policed_rows: list[dict[str, Any]] = []
    policy_hits: collections.Counter[str] = collections.Counter()

    total_branches = 0
    total_raw_hits = 0
    total_flagged = 0
    total_passing_flagged = 0
    unpoliced_non_degenerate = 0
    policed_non_degenerate = 0
    policed_rescued_all_pass = 0

    for rec in records:
        kind = rec.get("kind", "edit")
        branches = rec["branches"]
        raw_hits: list[bool] = []
        wc_flags: list[bool] = []

        for b in branches:
            hit = bool(b["file_hit"] if kind == "investigation" else b["resolved"])
            flg, active_broken = resolve_branch_flag(
                b,
                flag_field=flag_field,
                broken_field=broken_field,
                only_policies=only_policies,
                exclude_policies=exclude_policies,
            )
            raw_hits.append(hit)
            wc_flags.append(flg)
            total_branches += 1
            if hit:
                total_raw_hits += 1
            if flg:
                total_flagged += 1
                if hit:
                    total_passing_flagged += 1
                for pol_name in active_broken:
                    policy_hits[pol_name] += 1

        completions = [[b["first_reply"]] for b in branches]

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

        pol_rewards = build_policed_group_rewards(raw_hits, wc_flags)
        if pol_rewards is not None:
            if max(pol_rewards) - min(pol_rewards) > 1e-6:
                policed_non_degenerate += 1
                if all(raw_hits) and any(wc_flags):
                    policed_rescued_all_pass += 1
                # Redundant explicit check so callers can rely on the summary receipt
                advs = quantile_norm_advantages(pol_rewards)
                assert all(a <= 1e-9 for r_val, a in zip(pol_rewards, advs, strict=True) if r_val <= 0.0)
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
        "scored_jsonl": str(scored_jsonl),
        "flag_field": flag_field,
        "only_policies": sorted(only_policies) if only_policies is not None else None,
        "exclude_policies": sorted(exclude_policies) if exclude_policies is not None else None,
        "situations_total": len(records),
        "branches_total": total_branches,
        "raw_hits_total": total_raw_hits,
        "raw_hit_rate_pct": round(100.0 * total_raw_hits / max(1, total_branches), 2),
        "flagged_total": total_flagged,
        "flag_rate_pct": round(100.0 * total_flagged / max(1, total_branches), 2),
        "passing_or_hit_branches_flagged": total_passing_flagged,
        "passing_flagged_share_of_passes_pct": round(100.0 * total_passing_flagged / max(1, total_raw_hits), 2),
        "policy_violation_counts": dict(policy_hits.most_common()),
        "unpoliced_groups_emitted": len(unpoliced_rows),
        "unpoliced_non_degenerate_groups": unpoliced_non_degenerate,
        "policed_groups_emitted": len(policed_rows),
        "policed_non_degenerate_groups": policed_non_degenerate,
        "policed_all_pass_groups_rescued_by_flag": policed_rescued_all_pass,
        "quantile_norm_zero_miss_gain_verified": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scored-jsonl", type=Path, required=True, help="Path to raw_rollouts_scored.jsonl.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for policed/unpoliced GRPO JSONLs.")
    p.add_argument("--flag-field", default="wc_flagged", help="Boolean branch field indicating a policy violation.")
    p.add_argument("--broken-field", default="wc_broken_policies", help="List[str] branch field of broken policy names.")
    p.add_argument(
        "--only-policies",
        default="",
        help="Optional comma-separated policy names to enforce (ignores flags outside this set).",
    )
    p.add_argument(
        "--exclude-policies",
        default="",
        help="Optional comma-separated policy names to ignore.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    only = {x.strip() for x in args.only_policies.split(",") if x.strip()} if args.only_policies.strip() else None
    excl = {x.strip() for x in args.exclude_policies.split(",") if x.strip()} if args.exclude_policies.strip() else None
    summary = build_datasets_from_scored_jsonl(
        args.scored_jsonl,
        args.out_dir,
        flag_field=args.flag_field,
        broken_field=args.broken_field,
        only_policies=only,
        exclude_policies=excl,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
