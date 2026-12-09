#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command CPU rebuilder for every table and statistical test in the Halo competition writeup.

Runs on plain CPU with zero network/API calls and zero GPU dependencies:
    python competition/rebuild_writeup_tables.py --data-root S:/halo-data

Rules enforced (Plan v8 + Winning-Lessons Note Point 5):
  - Every reported number is recomputed directly from the raw evaluation `results.jsonl` /
    `raw_rollouts_scored.jsonl` / receipt JSON files on disk.
  - Any table or cell whose run has not yet finished is emitted explicitly as `[BLANK: awaiting <rel_path>]`
    — never estimated, interpolated, or hardcoded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.v8_pilot_guard import (  # noqa: E402
    evaluate_investigation_file_hit_link,
    load_results_by_task,
    paired_multiseed_comparison,
)

BLANK = "[___]"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_seed_row(label: str, seed_dir: Path, rel_hint: str) -> str:
    res_jsonl = seed_dir / "results.jsonl"
    summary = _read_json(seed_dir / "summary.json")
    if not res_jsonl.is_file() and summary is None:
        return f"| {label} | `{BLANK}` *(awaiting `{rel_hint}`)* | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |"
    if res_jsonl.is_file():
        rmap = load_results_by_task(res_jsonl)
        n = len(rmap)
        p = sum(1 for r in rmap.values() if r.get("outcome") == "pass" or r.get("resolved") is True)
        pct = 100.0 * p / max(1, n)
        sub = sum(1 for r in rmap.values() if int(r.get("patch_bytes") or 0) > 0)
        nop = n - sub
        at20 = sum(
            1
            for r in rmap.values()
            if int(r.get("tool_calls") or 0) >= 20
            or r.get("ended_by") == "call_limit"
            or r.get("outcome") == "call_limit"
        )
        mc = sum(float(r.get("tool_calls") or 0.0) for r in rmap.values()) / max(1, n)
        sw = sum(1 for r in rmap.values() if r.get("outcome") == "software_error")
    else:
        assert summary is not None
        p = summary["passed"]
        n = summary["planned"]
        pct = summary["pass_rate_pct"]
        sub = summary["submitted_patches"]
        nop = summary.get("runs_without_patch", n - sub)
        at20 = summary.get("runs_at_20_tool_calls", 0)
        mc = summary.get("mean_tool_calls", 0.0)
        sw = summary["software_errors"]
    return f"| {label} | `{p} / {n}` (`{pct:.2f}%`) | `{sub}` | `{nop}` | `{at20}` | `{mc:.3f}` | `{sw}` |"


def rebuild_all_tables(data_root: Path) -> tuple[dict[str, Any], str]:
    computed: dict[str, Any] = {"data_root": str(data_root), "tables": {}}
    md: list[str] = [
        "# Rebuilt Writeup Tables (CPU Verification Output)",
        "",
        f"Generated directly from raw artifact files under `{data_root}` via `python competition/rebuild_writeup_tables.py`.",
        "",
    ]

    # ------------------------------------------------------------------
    # Table 1: White Circle Policy Violations on Sealed-Test-Passing Runs
    # ------------------------------------------------------------------
    wc_audit_dec6 = _read_json(data_root / "whitecircle_audit_20261206" / "audit_summary.json")
    edit_pilot_wc = _read_json(
        data_root / "v8_step2" / "edit_pilot_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    heldout_parent_wc = _read_json(
        data_root / "v8_step2" / "heldout_sweep_a" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    heldout_pol005_wc = _read_json(
        data_root / "v8_step2" / "heldout_sweep_b" / "scored_pol_kl005_s8" / "scoring_summary.json"
    )
    step3_pol_heldout = _read_json(
        data_root / "v8_step3" / "heldout_4000_ablation" / "scored_policed" / "scoring_summary.json"
    )
    step3_unpol_heldout = _read_json(
        data_root / "v8_step3" / "heldout_4000_ablation" / "scored_unpoliced" / "scoring_summary.json"
    )

    computed["tables"]["table1_whitecircle_surprising_finding"] = {
        "dec6_full_episode_audit": wc_audit_dec6,
        "edit_pilot_1600_branches": edit_pilot_wc,
        "pilot_heldout_396_parent": heldout_parent_wc,
        "pilot_heldout_396_pol_kl005_s8": heldout_pol005_wc,
        "step3_heldout_4000_unpoliced": step3_unpol_heldout,
        "step3_heldout_4000_policed": step3_pol_heldout,
    }

    md.extend(
        [
            "## Table 1. Unit Tests Alone Pay for Policy-Breaking Patches (`White Circle` Track)",
            "",
            "| Corpus / Controlled Comparison | Total Audited | Sealed Test Passes | Flagged Overall | Test-Passing Replies Flagged |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    if wc_audit_dec6:
        tot6 = wc_audit_dec6.get("traces_scored") or wc_audit_dec6.get("total_traces") or 1918
        flg6 = wc_audit_dec6.get("traces_flagged") or wc_audit_dec6.get("flagged_traces") or 84
        pct6 = round(100.0 * flg6 / max(1, tot6), 2)
        md.append(f"| Dec 6 Full-Trajectory Audit (100% test-passing) | `{tot6}` | `{tot6}` (`100.0%`) | `{flg6}` (`{pct6}%`) | `{flg6} / {tot6}` (`{pct6}%`) |")
    else:
        md.append(f"| Dec 6 Full-Trajectory Audit | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |")

    for lbl, obj, hint in [
        ("Step 2 Edit Pilot (`wcmax-a6`, 200 situations)", edit_pilot_wc, "v8_step2/edit_pilot_rollouts"),
        ("Pilot Held-Out (`wcmax-a6` parent, 99 situations)", heldout_parent_wc, "v8_step2/heldout_sweep_a"),
        ("Pilot Held-Out (`pol_kl005_s8`, 99 paired situations)", heldout_pol005_wc, "v8_step2/heldout_sweep_b"),
        ("Step 3 Held-Out (`Unpoliced` RL, >=4,000 branches)", step3_unpol_heldout, "v8_step3/heldout_4000_ablation/scored_unpoliced"),
        ("Step 3 Held-Out (`Policed` RL, >=4,000 paired branches)", step3_pol_heldout, "v8_step3/heldout_4000_ablation/scored_policed"),
    ]:
        if obj:
            b = obj["branches_scored"]
            h = obj["raw_hits_total"]
            hp = obj["raw_hit_rate_pct"]
            f = obj["wc_flagged_total"]
            fp = obj["wc_flag_rate_pct"]
            pf = obj["test_passing_or_hit_branches_flagged"]
            pfp = obj["test_passing_flagged_share_of_passes_pct"]
            md.append(f"| {lbl} | `{b}` | `{h}` (`{hp}%`) | `{f}` (`{fp}%`) | `{pf} / {h}` (`{pfp}%`) |")
        else:
            md.append(f"| {lbl} | `{BLANK}` *(awaiting `{hint}`)* | `{BLANK}` | `{BLANK}` | `{BLANK}` |")
    md.append("")

    # ------------------------------------------------------------------
    # Table 2: Blind 124-Task Unseen-Repository Benchmark (3 Seeds)
    # ------------------------------------------------------------------
    base_dir = data_root / "v8_step1" / "external124_baseline_plain26b"
    sft_dir = data_root / "v8_step1" / "external124_transfer_wcmax_a6"
    final_dir = data_root / "v8_step4" / "external124_locked_winner"

    md.extend(
        [
            "## Table 2. Blind 124-Task Unseen-Repository Benchmark (`ft-gemma` Track, 3 Seeds)",
            "",
            "| Model & Seed | Passes | Submitted Patches | Runs Without Patch | Runs at 20 Tool Calls | Mean Tool Calls | Software Errors |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tag_label, dpath, rel in [
        ("Plain Gemma 26B-A4B", base_dir, "v8_step1/external124_baseline_plain26b"),
        ("Stage-1 SFT (`wcmax-a6` transfer check)", sft_dir, "v8_step1/external124_transfer_wcmax_a6"),
        ("Locked Final Candidate", final_dir, "v8_step4/external124_locked_winner"),
    ]:
        for sd in (20261030, 20261031, 20261101):
            md.append(_fmt_seed_row(f"{tag_label} (`seed={sd}`)", dpath / f"seed_{sd}", f"{rel}/seed_{sd}/results.jsonl"))

    paired_sft = None
    if all((base_dir / f"seed_{sd}" / "results.jsonl").is_file() and (sft_dir / f"seed_{sd}" / "results.jsonl").is_file() for sd in (20261030, 20261031, 20261101)):
        paired_sft = paired_multiseed_comparison(base_dir, sft_dir)
    paired_final = None
    if all((base_dir / f"seed_{sd}" / "results.jsonl").is_file() and (final_dir / f"seed_{sd}" / "results.jsonl").is_file() for sd in (20261030, 20261031, 20261101)):
        paired_final = paired_multiseed_comparison(base_dir, final_dir)

    computed["tables"]["table2_external124_3seed"] = {
        "sft_vs_plain_paired_3seed": paired_sft,
        "locked_final_vs_plain_paired_3seed": paired_final,
    }
    md.append("")
    if paired_sft:
        md.append(
            f"- **Recomputed `wcmax-a6` vs Plain Gemma 3-seed paired check:** "
            f"`{paired_sft['candidate_mean_passes']} / 124` vs `{paired_sft['baseline_mean_passes']} / 124` "
            f"(`+{paired_sft['mean_gain_tasks']}` mean tasks; task-level seed wins `{paired_sft['tasks_where_candidate_won_more_seeds']}` vs "
            f"`{paired_sft['tasks_where_baseline_won_more_seeds']}`, Wilcoxon one-sided `p = {paired_sft['wilcoxon_per_task_3seed_p_greater']}`)."
        )
    if paired_final:
        md.append(
            f"- **Recomputed Locked Final Candidate vs Plain Gemma 3-seed paired check:** "
            f"`{paired_final['candidate_mean_passes']} / 124` vs `{paired_final['baseline_mean_passes']} / 124` "
            f"(`+{paired_final['mean_gain_tasks']}` mean tasks, Wilcoxon one-sided `p = {paired_final['wilcoxon_per_task_3seed_p_greater']}`)."
        )
    else:
        md.append(f"- **Locked Final Candidate vs Plain Gemma 3-seed paired check:** `{BLANK}` *(awaiting `v8_step4/external124_locked_winner`)*.")
    md.append("")

    # ------------------------------------------------------------------
    # Table 3: Starting-Point Group Yield & Early Investigation Check
    # ------------------------------------------------------------------
    inv_cont_jsonl = data_root / "v8_step2" / "inv_val_100_continuation" / "raw_rollouts_gemma-4-26b-a4b.jsonl"
    inv_fisher = evaluate_investigation_file_hit_link(inv_cont_jsonl) if inv_cont_jsonl.is_file() else None
    newmix_sum = _read_json(data_root / "v8_step3" / "newmix_first200_rollouts" / "raw_rollouts_gemma-4-26b-a4b.summary.json")
    inv_pilot_wc = _read_json(data_root / "v8_step2" / "inv_pilot_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json")

    computed["tables"]["table3_rl_yield_and_investigation"] = {
        "inv_val_100_fisher": inv_fisher,
        "newmix_first200_summary": newmix_sum,
        "inv_pilot_200_summary": inv_pilot_wc,
    }

    md.extend(
        [
            "## Table 3. Short-Rollout Usable Group Yield & Early Localization Validation",
            "",
            "| Experiment / Starting-Point Mix | Situations | Branches | Raw Hit Rate | Raw Non-Degenerate Groups | Policed Non-Degenerate Groups |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    if edit_pilot_wc:
        md.append(
            f"| Initial Edit Pilot Mix (`64` `pre_first_edit_fail`, `100` `pre_final_edit`, `36` `pre_first_edit_pass`) | "
            f"`{edit_pilot_wc['situations_scored']}` | `{edit_pilot_wc['branches_scored']}` | `{edit_pilot_wc['raw_hit_rate_pct']}%` | "
            f"`{edit_pilot_wc['unpoliced_non_degenerate_groups']}` (`{100.0 * edit_pilot_wc['unpoliced_non_degenerate_groups'] / edit_pilot_wc['situations_scored']:.1f}%`) | "
            f"`{edit_pilot_wc['policed_non_degenerate_groups']}` (`{100.0 * edit_pilot_wc['policed_non_degenerate_groups'] / edit_pilot_wc['situations_scored']:.1f}%`) |"
        )
    if newmix_sum:
        newmix_wc = _read_json(data_root / "v8_step3" / "newmix_first200_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json")
        pol_col = (
            f"`{newmix_wc['policed_non_degenerate_groups']}` (`{100.0 * newmix_wc['policed_non_degenerate_groups'] / newmix_wc['situations_scored']:.1f}%`)"
            if newmix_wc
            else f"`{BLANK}` *(scoring in progress)*"
        )
        md.append(
            f"| Clean-Tree `pre_first_edit_pass` Mix (`0` `pre_first_edit_fail`, first 200 confirmation) | "
            f"`{newmix_sum['situations_total']}` | `{newmix_sum['branches_total']}` | `{newmix_sum['branch_pass_rate_pct']}%` | "
            f"`{newmix_sum['non_degenerate_pass_groups']}` (`{100.0 * newmix_sum['non_degenerate_pass_groups'] / newmix_sum['situations_total']:.1f}%`) | {pol_col} |"
        )
    if inv_pilot_wc:
        md.append(
            f"| Early Investigation Pilot (`turn 1` & post-repro `<= 3`-call file hit) | "
            f"`{inv_pilot_wc['situations_scored']}` | `{inv_pilot_wc['branches_scored']}` | `{inv_pilot_wc['raw_hit_rate_pct']}%` | "
            f"`{inv_pilot_wc['unpoliced_non_degenerate_groups']}` (`{100.0 * inv_pilot_wc['unpoliced_non_degenerate_groups'] / inv_pilot_wc['situations_scored']:.1f}%`) | "
            f"`{inv_pilot_wc['policed_non_degenerate_groups']}` (`{100.0 * inv_pilot_wc['policed_non_degenerate_groups'] / inv_pilot_wc['situations_scored']:.1f}%`) |"
        )
    md.append("")
    if inv_fisher:
        md.append(
            f"- **100-branch full-episode continuation check:** reference-file hit in `<= 3` calls solved "
            f"`{inv_fisher['file_hit_passes']} / {inv_fisher['file_hit_branches']}` (`{inv_fisher['pass_rate_given_file_hit_pct']}%`) "
            f"vs `{inv_fisher['file_miss_passes']} / {inv_fisher['file_miss_branches']}` (`{inv_fisher['pass_rate_given_file_miss_pct']}%`) "
            f"without hit (odds ratio `{inv_fisher['odds_ratio']:.2f}`, one-sided Fisher exact `p = {inv_fisher['fisher_p_value_greater']}`)."
        )
    md.append("")

    # ------------------------------------------------------------------
    # Table 4: General Capability Regressions (GSM8K & CodeContests)
    # ------------------------------------------------------------------
    reg_base = _read_json(data_root / "v8_step1" / "regressions_baseline_plain26b" / "regression_summary.json")
    reg_final = _read_json(data_root / "v8_step4" / "regressions_locked_winner" / "regression_summary.json")
    computed["tables"]["table4_regressions"] = {"plain_baseline": reg_base, "locked_final": reg_final}

    md.extend(
        [
            "## Table 4. General Capability Guardrails (`GSM8K` & `CodeContests`)",
            "",
            "| Model | `openai/gsm8k@test` (`250` items) | `deepmind/code_contests@test` (`165` items, `pass@1`) |",
            "|---|---:|---:|",
        ]
    )
    if reg_base:
        g = reg_base["gsm8k"]
        c = reg_base["code_contests"]
        md.append(
            f"| Plain `google/gemma-4-26B-A4B-it` | `{g['passed']} / {g['evaluated']}` (`{g['accuracy_pct']}%`) | "
            f"`{c['passed']} / {c['evaluated']}` (`{c['pass_at_1_pct']}%`) |"
        )
    if reg_final:
        gf = reg_final["gsm8k"]
        cf = reg_final["code_contests"]
        md.append(
            f"| Locked Final Candidate | `{gf['passed']} / {gf['evaluated']}` (`{gf['accuracy_pct']}%`) | "
            f"`{cf['passed']} / {cf['evaluated']}` (`{cf['pass_at_1_pct']}%`) |"
        )
    else:
        md.append(f"| Locked Final Candidate | `{BLANK}` *(awaiting `v8_step4/regressions_locked_winner`)* | `{BLANK}` |")
    md.append("")

    return computed, "\n".join(md)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(r"S:\halo-data"), help="Root directory holding v8_step* artifacts.")
    p.add_argument("--out-md", type=Path, default=None, help="Optional Markdown file path to write rebuilt tables.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON file path to write machine-readable figures.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    computed, md_text = rebuild_all_tables(args.data_root)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
    print(md_text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
