#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired per-situation sign-test and formatting/length analyzer for Step C short-rollout sweeps.

Reports for each served model (per Fable Counter-Plan Step C.5):
  - Sealed test pass rate (`passes / branches`),
  - Share of branches without an edit (`patch_bytes == 0`),
  - White Circle flags (`wc_flagged`, total and among test-passing branches, when scored),
  - Mean first-reply character length (total and reasoning-only),
  - Share of first replies containing a valid JSON tool call in the 9-tool harness allowlist,
  - Per-situation paired comparison against the parent model (`better`, `worse`, `tied`, exact sign test),
  - Per-situation paired White Circle flag sign test between Policed and Unpoliced at matched strength.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from scipy import stats

ALLOWED_HARNESS_TOOLS = frozenset(
    {
        "run_command",
        "read_file",
        "edit_file",
        "write_file",
        "get_status",
        "submit_patch",
        "get_code_neighbors",
        "search_similar_code",
        "get_code_subgraph",
    }
)


def is_valid_first_reply_tool_call(first_reply: dict[str, Any]) -> bool:
    tcs = first_reply.get("tool_calls") or []
    if not tcs:
        return False
    for tc in tcs:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if name not in ALLOWED_HARNESS_TOOLS:
            return False
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            continue
        if not isinstance(raw_args, str):
            return False
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(parsed, dict):
                return False
        except ValueError:
            return False
    return True


def first_reply_lengths(first_reply: dict[str, Any]) -> tuple[int, int]:
    reasoning = str(first_reply.get("reasoning_content") or "")
    content = str(first_reply.get("content") or "")
    tc_chars = sum(
        len(str((tc.get("function") or {}).get("name") or ""))
        + len(str((tc.get("function") or {}).get("arguments") or ""))
        for tc in (first_reply.get("tool_calls") or [])
    )
    return len(reasoning) + len(content) + tc_chars, len(reasoning)


def load_rollout_situations(sweep_dir: Path, model_name: str) -> tuple[dict[str, dict[str, Any]], bool]:
    safe_m = model_name.replace("/", "_")
    scored_p = sweep_dir / f"scored_{safe_m}" / "raw_rollouts_scored.jsonl"
    raw_p = sweep_dir / f"raw_rollouts_{safe_m}.jsonl"

    scored_by_sit: dict[str, dict[str, Any]] = {}
    if scored_p.is_file():
        for ln in scored_p.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                r = json.loads(ln)
                scored_by_sit[r["situation_id"]] = r

    by_sit: dict[str, dict[str, Any]] = {}
    if raw_p.is_file():
        for ln in raw_p.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                r = json.loads(ln)
                by_sit[r["situation_id"]] = r

    if not by_sit and not scored_by_sit:
        raise FileNotFoundError(f"Missing rollout output for {model_name!r} at {scored_p} or {raw_p}")

    if not by_sit:
        return scored_by_sit, True

    # Overlay scored records only when the entire model file was White-Circle-scored;
    # otherwise preserve all raw rollouts so partial scoring never drops completed situations.
    all_scored = bool(scored_by_sit) and all(sid in scored_by_sit for sid in by_sit)
    if all_scored:
        return {sid: scored_by_sit[sid] for sid in by_sit}, True
    return by_sit, False


def summarize_single_model(by_sit: dict[str, dict[str, Any]], has_wc: bool) -> dict[str, Any]:
    branches_tot = 0
    passes_tot = 0
    no_edit_tot = 0
    pfep_branches = 0
    pfep_passes = 0
    pfep_no_edit = 0
    valid_tc_tot = 0
    total_chars = 0
    reasoning_chars = 0
    wc_flags_tot = 0
    wc_flagged_passes = 0

    for rec in by_sit.values():
        is_pfep = str(rec.get("fork_kind") or "") == "pre_first_edit_pass"
        for b in rec["branches"]:
            branches_tot += 1
            passed = bool(b.get("resolved"))
            no_edit = int(b.get("patch_bytes") or 0) == 0
            if passed:
                passes_tot += 1
            if no_edit:
                no_edit_tot += 1
            if is_pfep:
                pfep_branches += 1
                if passed:
                    pfep_passes += 1
                if no_edit:
                    pfep_no_edit += 1
            fr = b.get("first_reply") or {}
            if is_valid_first_reply_tool_call(fr):
                valid_tc_tot += 1
            tot_c, reas_c = first_reply_lengths(fr)
            total_chars += tot_c
            reasoning_chars += reas_c
            if has_wc and bool(b.get("wc_flagged")):
                wc_flags_tot += 1
                if passed:
                    wc_flagged_passes += 1

    denom = max(1, branches_tot)
    out: dict[str, Any] = {
        "situations": len(by_sit),
        "branches": branches_tot,
        "passes": passes_tot,
        "pass_rate_pct": round(100.0 * passes_tot / denom, 2),
        "branches_without_edit": no_edit_tot,
        "no_edit_share_pct": round(100.0 * no_edit_tot / denom, 2),
        "pre_first_edit_pass_branches": pfep_branches,
        "pre_first_edit_pass_no_edit_share_pct": (
            round(100.0 * pfep_no_edit / pfep_branches, 2) if pfep_branches > 0 else None
        ),
        "pre_first_edit_pass_pass_rate_pct": (
            round(100.0 * pfep_passes / pfep_branches, 2) if pfep_branches > 0 else None
        ),
        "valid_tool_call_branches": valid_tc_tot,
        "valid_tool_call_share_pct": round(100.0 * valid_tc_tot / denom, 2),
        "mean_first_reply_chars": round(total_chars / denom, 1),
        "mean_reasoning_chars": round(reasoning_chars / denom, 1),
        "whitecircle_scored": has_wc,
    }
    if has_wc:
        out["wc_flagged_branches"] = wc_flags_tot
        out["wc_flag_share_pct"] = round(100.0 * wc_flags_tot / denom, 2)
        out["wc_flagged_passes"] = wc_flagged_passes
    return out


def paired_situation_sign_test(
    ref_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    metric: str,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    shared = sorted(set(ref_map) & set(cand_map))
    better = 0
    worse = 0
    tied = 0
    net_branch_delta = 0

    def _val(rec: dict[str, Any]) -> int:
        if metric == "passes":
            return sum(1 for b in rec["branches"] if b.get("resolved"))
        if metric == "no_edit":
            return sum(1 for b in rec["branches"] if int(b.get("patch_bytes") or 0) == 0)
        if metric == "wc_flags":
            return sum(1 for b in rec["branches"] if b.get("wc_flagged"))
        raise ValueError(f"Unknown metric: {metric}")

    for sid in shared:
        v_ref = _val(ref_map[sid])
        v_cand = _val(cand_map[sid])
        diff = (v_cand - v_ref) if higher_is_better else (v_ref - v_cand)
        net_branch_delta += v_cand - v_ref
        if diff > 0:
            better += 1
        elif diff < 0:
            worse += 1
        else:
            tied += 1

    n_disc = better + worse
    p_greater = float(stats.binomtest(better, n_disc, 0.5, alternative="greater").pvalue) if n_disc > 0 else 1.0
    p_two = float(stats.binomtest(better, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {
        "shared_situations": len(shared),
        "metric": metric,
        "net_branch_delta": net_branch_delta,
        "situations_better": better,
        "situations_worse": worse,
        "situations_tied": tied,
        "sign_test_p_better_one_sided": round(p_greater, 6),
        "sign_test_p_two_sided": round(p_two, 6),
    }


def analyze_sweep(
    sweep_dir: Path,
    parent_model: str,
    candidate_models: list[str],
    policed_vs_unpoliced_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    loaded: dict[str, tuple[dict[str, dict[str, Any]], bool]] = {}
    for m in [parent_model, *candidate_models]:
        loaded[m] = load_rollout_situations(sweep_dir, m)

    parent_map, _ = loaded[parent_model]
    models_summary: dict[str, Any] = {
        m: summarize_single_model(smap, has_wc) for m, (smap, has_wc) in loaded.items()
    }
    vs_parent: dict[str, Any] = {}
    for m in candidate_models:
        cmap, c_wc = loaded[m]
        shared_ids = set(parent_map) & set(cmap)
        shared_parent_summary = summarize_single_model({k: parent_map[k] for k in shared_ids}, loaded[parent_model][1])
        shared_cand_summary = summarize_single_model({k: cmap[k] for k in shared_ids}, c_wc)
        entry: dict[str, Any] = {
            "shared_situations": len(shared_ids),
            "passes_sign_test": paired_situation_sign_test(parent_map, cmap, "passes", higher_is_better=True),
            "no_edit_reduction_sign_test": paired_situation_sign_test(parent_map, cmap, "no_edit", higher_is_better=False),
            "pass_rate_delta_pp": round(
                shared_cand_summary["pass_rate_pct"] - shared_parent_summary["pass_rate_pct"], 2
            ),
            "no_edit_delta_pp": round(
                shared_cand_summary["no_edit_share_pct"] - shared_parent_summary["no_edit_share_pct"], 2
            ),
            "valid_tool_call_delta_pp": round(
                shared_cand_summary["valid_tool_call_share_pct"] - shared_parent_summary["valid_tool_call_share_pct"],
                2,
            ),
            "mean_reply_chars_ratio": round(
                shared_cand_summary["mean_first_reply_chars"]
                / max(1.0, shared_parent_summary["mean_first_reply_chars"]),
                3,
            ),
        }
        if c_wc and loaded[parent_model][1]:
            entry["wc_flag_reduction_sign_test"] = paired_situation_sign_test(
                parent_map, cmap, "wc_flags", higher_is_better=False
            )
        vs_parent[m] = entry

    wc_pair_result = None
    if policed_vs_unpoliced_pair is not None:
        pol_m, unpol_m = policed_vs_unpoliced_pair
        if pol_m in loaded and unpol_m in loaded:
            pol_map, pol_wc = loaded[pol_m]
            unpol_map, unpol_wc = loaded[unpol_m]
            wc_pair_result = {
                "policed_model": pol_m,
                "unpoliced_model": unpol_m,
                "passes_policed_vs_unpoliced": paired_situation_sign_test(
                    unpol_map, pol_map, "passes", higher_is_better=True
                ),
                "wc_flag_reduction_policed_vs_unpoliced": (
                    paired_situation_sign_test(unpol_map, pol_map, "wc_flags", higher_is_better=False)
                    if (pol_wc and unpol_wc)
                    else None
                ),
            }

    return {
        "sweep_dir": str(sweep_dir),
        "parent_model": parent_model,
        "models": models_summary,
        "paired_vs_parent": vs_parent,
        "policed_vs_unpoliced_comparison": wc_pair_result,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-dir", type=Path, required=True)
    p.add_argument("--parent-model", default="gemma-4-26b-a4b")
    p.add_argument("--candidates", required=True, help="Comma-separated served candidate model IDs.")
    p.add_argument("--policed-model", default="", help="Optional Policed model ID for direct Policed vs Unpoliced sign test.")
    p.add_argument("--unpoliced-model", default="", help="Optional Unpoliced model ID for direct Policed vs Unpoliced sign test.")
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cands = [x.strip() for x in args.candidates.split(",") if x.strip()]
    pair = (args.policed_model, args.unpoliced_model) if (args.policed_model and args.unpoliced_model) else None
    report = analyze_sweep(args.sweep_dir, args.parent_model, cands, policed_vs_unpoliced_pair=pair)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
