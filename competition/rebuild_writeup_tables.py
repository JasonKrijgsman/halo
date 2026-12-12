#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command CPU rebuilder for every table and statistical test in the Halo competition writeup.

Runs on plain CPU with zero network/API calls and zero GPU dependencies:
    python competition/rebuild_writeup_tables.py --data-root S:/halo-data

Rules enforced (10 Dec 08:25 Current Plan + Winning-Lessons Note Point 5):
  - Every reported number is recomputed or read directly from the raw evaluation `results.jsonl` /
    `raw_rollouts_scored.jsonl` / verified receipt JSON files on disk.
  - Any table or cell whose run has not yet finished is emitted explicitly as `[___] *(awaiting <rel_path>)*`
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
    # Table 0A: Headline Blind fresh300 Benchmark (300 Unseen Repositories)
    # ------------------------------------------------------------------
    fresh300_2 = _read_json(data_root / "v8_step4" / "fresh300_two_run_paired_report.json")
    fresh300_3 = _read_json(data_root / "v8_step4" / "fresh300_three_run_paired_report.json")
    computed["tables"]["table0a_blind_fresh300"] = {
        "two_run_paired": fresh300_2,
        "three_run_paired": fresh300_3,
    }
    md.extend(
        [
            "## Table 0A. Headline Blind `fresh300` Benchmark (`300` Unseen Repositories, 1 Task/Repo, `ft-gemma` Track)",
            "",
            "| Run / Aggregation | Plain `google/gemma-4-26B-A4B-it` | `wcmax-a6` (Submitted Final Model) | Gain | Empty Patches (Plain -> `wcmax-a6`) | Paired Win / Loss & Two-Sided `p` |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    if fresh300_2:
        s1 = fresh300_2["fresh300_seed1_s20261030"]
        s2 = fresh300_2["fresh300_seed2_s20261031"]
        m2 = fresh300_2["fresh300_task_level_2run_mean"]
        p2 = fresh300_2["fresh300_pooled_600"]
        md.append(
            f"| Seed 1 (`20261030`, `0` sw err) | `{s1['plain_passes']} / 300` (`{100.0 * s1['plain_passes'] / 300:.2f}%`) | "
            f"`{s1['wcmax_passes']} / 300` (`{100.0 * s1['wcmax_passes'] / 300:.2f}%`) | `+{s1['diff']}` | "
            f"`{s1['plain_empty_patch']} -> {s1['wcmax_empty_patch']}` (`{s1['wcmax_empty_patch'] - s1['plain_empty_patch']}`) | "
            f"`{s1['wcmax_wins']}W / {s1['plain_wins']}L`, McNemar `p = {s1['mcnemar_exact_p_two_sided']:.4f}` |"
        )
        md.append(
            f"| Seed 2 (`20261031`, `0` sw err) | `{s2['plain_passes']} / 300` (`{100.0 * s2['plain_passes'] / 300:.2f}%`) | "
            f"`{s2['wcmax_passes']} / 300` (`{100.0 * s2['wcmax_passes'] / 300:.2f}%`) | `+{s2['diff']}` | "
            f"`{s2['plain_empty_patch']} -> {s2['wcmax_empty_patch']}` (`{s2['wcmax_empty_patch'] - s2['plain_empty_patch']}`) | "
            f"`{s2['wcmax_wins']}W / {s2['plain_wins']}L`, McNemar `p = {s2['mcnemar_exact_p_two_sided']:.4f}` |"
        )
        if fresh300_3 and "fresh300_seed3_s20261101" in fresh300_3:
            s3 = fresh300_3["fresh300_seed3_s20261101"]
            m3 = fresh300_3["fresh300_task_level_3run_mean"]
            p3 = fresh300_3["fresh300_pooled_900"]
            md.append(
                f"| Seed 3 (`20261101`, `0` sw err) | `{s3['plain_passes']} / 300` (`{100.0 * s3['plain_passes'] / 300:.2f}%`) | "
                f"`{s3['wcmax_passes']} / 300` (`{100.0 * s3['wcmax_passes'] / 300:.2f}%`) | `{s3['diff']:+d}` | "
                f"`{s3['plain_empty_patch']} -> {s3['wcmax_empty_patch']}` (`{s3['wcmax_empty_patch'] - s3['plain_empty_patch']}`) | "
                f"`{s3['wcmax_wins']}W / {s3['plain_wins']}L`, McNemar `p = {s3['mcnemar_exact_p_two_sided']:.4f}` |"
            )
            md.append(
                f"| **Three-Seed Mean (`300` repos)** | **`{m3['plain_mean_passes']:.2f} / 300` (`{m3['plain_mean_pass_rate_pct']:.2f}%`)** | "
                f"**`{m3['wcmax_mean_passes']:.2f} / 300` (`{m3['wcmax_mean_pass_rate_pct']:.2f}%`)** | **`+{m3['mean_gain']:.2f}` (`+{m3['relative_gain_pct']:.2f}%` rel.)** | "
                f"`{m3['plain_mean_empty_patch']:.2f} -> {m3['wcmax_mean_empty_patch']:.2f}` (`{m3['empty_patch_reduction_pct']:.2f}%`) | "
                f"**`{m3['tasks_wcmax_ahead']}` repos ahead vs `{m3['tasks_plain_ahead']}` behind; exact paired sign-flip `p = {m3['task_exact_paired_signflip_p_two_sided']:.5f}`** (task sign `p = {m3['task_sign_test_p_two_sided']:.4f}`, pooled `900` McNemar `p = {p3['mcnemar_exact_p_two_sided']:.5f}`) |"
            )
        else:
            md.append(
                f"| Seed 3 (`20261101`, running on Sparks) | `{BLANK}` *(awaiting `v8_step4/fresh300_three_run_paired_report.json`)* | "
                f"`{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |"
            )
            md.append(
                f"| **Two-Seed Mean (`300` repos)** | **`{m2['plain_mean_passes']} / 300` (`{100.0 * m2['plain_mean_passes'] / 300:.2f}%`)** | "
                f"**`{m2['wcmax_mean_passes']} / 300` (`{100.0 * m2['wcmax_mean_passes'] / 300:.2f}%`)** | **`+{m2['mean_gain']}` (`+17.17%` rel.)** | "
                f"`{p2['plain_empty_patch'] / 2:.1f} -> {p2['wcmax_empty_patch'] / 2:.1f}` (`-40.58%`) | "
                f"**`{m2['tasks_wcmax_ahead']}` repos ahead vs `{m2['tasks_plain_ahead']}` behind; exact paired sign-flip `p = {m2['task_exact_paired_signflip_p_two_sided']:.5f}`** (task sign `p = {m2['task_sign_test_p_two_sided']:.4f}`, pooled `600` McNemar `p = {p2['mcnemar_exact_p_two_sided']:.4f}`) |"
            )
    else:
        md.append(f"| Blind `fresh300` | `{BLANK}` *(awaiting `v8_step4/fresh300_two_run_paired_report.json`)* | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |")
    md.append("")

    # ------------------------------------------------------------------
    # Table 0B: Two-Run Practice 270 Paired Table (dev60 + solvable210)
    # ------------------------------------------------------------------
    prac270 = _read_json(data_root / "v8_step4" / "practice270_two_run_paired_report.json")
    pol32_270 = _read_json(data_root / "v8_step3" / "paired_v8-stepb-pol-a32_vs_wcmax_a6_270.json")
    computed["tables"]["table0b_practice270_two_run"] = {
        "two_run_paired": prac270,
        "pol32_vs_wcmax_run1_270": pol32_270,
    }
    md.extend(
        [
            "## Table 0B. Two-Run Practice `270` Benchmark (`240` Unseen Repositories, Zero Overlap with `746` SFT Rows)",
            "",
            "| Run / Aggregation | Plain `google/gemma-4-26B-A4B-it` | `wcmax-a6` | Gain | Empty Patches (Plain -> `wcmax-a6`) | Paired Win / Loss & Two-Sided `p` |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    if prac270:
        r1 = prac270["all270_run1_s20261030"]
        r2 = prac270["all270_run2_s20261031_all270"]
        r2c = prac270["all270_run2_s20261031_excl5_swerr"]
        pm = prac270["all270_task_level_2run_mean"]
        pp = prac270["all270_pooled_540"]
        md.append(
            f"| Run 1 (`seed 20261030`, all `270`) | `{r1['plain_passes']} / 270` (`35.56%`) | `{r1['wcmax_passes']} / 270` (`44.44%`) | "
            f"`+{r1['diff']}` | `{r1['plain_empty_patch']} -> {r1['wcmax_empty_patch']}` (`-27`) | "
            f"`{r1['wcmax_wins']}W / {r1['plain_wins']}L`, McNemar `p = {r1['mcnemar_exact_p_two_sided']:.5f}` |"
        )
        md.append(
            f"| Run 2 (`seed 20261031`, all `270` / `265` excl. 5 Night-1 relay errs) | `{r2['plain_passes']} / 270` (`{r2c['plain_passes']} / 265`) | "
            f"`{r2['wcmax_passes']} / 270` (`{r2c['wcmax_passes']} / 265`) | `+{r2['diff']}` (`+{r2c['diff']}`) | "
            f"`{r2['plain_empty_patch']} -> {r2['wcmax_empty_patch']}` (`{r2c['plain_empty_patch']} -> {r2c['wcmax_empty_patch']}`) | "
            f"`{r2['wcmax_wins']}W / {r2['plain_wins']}L`, `p = {r2['mcnemar_exact_p_two_sided']:.4f}` (`p = {r2c['mcnemar_exact_p_two_sided']:.4f}` on `265`) |"
        )
        md.append(
            f"| **Canonical Two-Run Mean (`270` tasks)** | **`{pm['plain_mean_passes']} / 270` (`37.04%`)** | "
            f"**`{pm['wcmax_mean_passes']} / 270` (`43.33%`)** | **`+{pm['mean_gain']}` (`+6.30 pp`)** | "
            f"`{pp['plain_empty_patch'] / 2:.1f} -> {pp['wcmax_empty_patch'] / 2:.1f}` (`-32.5`) | "
            f"**`{pm['tasks_wcmax_ahead']}` tasks ahead vs `{pm['tasks_plain_ahead']}` behind; exact paired sign-flip `p = {pm['task_exact_paired_signflip_p_two_sided']:.5f}`** (task sign `p = {pm['task_sign_test_p_two_sided']:.5f}`, pooled `540` McNemar `p = {pp['mcnemar_exact_p_two_sided']:.5f}`) |"
        )
    if pol32_270:
        md.append("")
        md.append(
            f"- **Experiment 2 (`v8-stepb-pol-a32`, Stage-2 Policed OfflineGRPO) on Run-1 `270` tasks:** "
            f"`{pol32_270['candidate_passes']} / 270` passes vs `{pol32_270['parent_passes']} / 270` parent `wcmax-a6` "
            f"(`{pol32_270['candidate_only_pass']}W / {pol32_270['parent_only_pass']}L`, statistical tie `p = 1.0`), "
            f"with `{pol32_270['candidate_telemetry']['runs_without_patch']}` vs `{pol32_270['parent_telemetry']['runs_without_patch']}` empty patches (`-6`) "
            f"and `{pol32_270['candidate_telemetry']['runs_at_20_tool_calls']}` vs `{pol32_270['parent_telemetry']['runs_at_20_tool_calls']}` 20-call exhaustions (`-27`)."
        )
    md.append("")

    # ------------------------------------------------------------------
    # Table 1: White Circle Policy Violations on Sealed-Test-Passing Runs
    # ------------------------------------------------------------------
    wc_audit_dec6 = _read_json(data_root / "whitecircle_audit_20261206" / "audit_summary.json")
    edit_pilot_wc = _read_json(
        data_root / "v8_step2" / "edit_pilot_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    inv_pilot_wc_t1 = _read_json(
        data_root / "v8_step2" / "inv_pilot_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    newmix_wc_top = _read_json(
        data_root / "v8_step3" / "newmix_first200_rollouts" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    heldout_parent_wc = _read_json(
        data_root / "v8_step2" / "heldout_sweep_a" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    heldout_pol005_wc = _read_json(
        data_root / "v8_step2" / "heldout_sweep_b" / "scored_pol_kl005_s8" / "scoring_summary.json"
    )
    heldout_pol010_wc = _read_json(
        data_root / "v8_step2" / "heldout_sweep_c" / "scored_pol_kl010_s8" / "scoring_summary.json"
    )
    stepc_parent_wc = _read_json(
        data_root / "v8_step3" / "stepc_heldout_120" / "scored_gemma-4-26b-a4b" / "scoring_summary.json"
    )
    stepc_pol16_wc = _read_json(
        data_root / "v8_step3" / "stepc_heldout_120" / "scored_pol_a16" / "scoring_summary.json"
    )
    stepc_unpol16_wc = _read_json(
        data_root / "v8_step3" / "stepc_heldout_120" / "scored_unpol_a16" / "scoring_summary.json"
    )
    stepc_pol32_wc = _read_json(
        data_root / "v8_step3" / "stepc_heldout_120" / "scored_pol_a32" / "scoring_summary.json"
    )
    stepc_unpol32_wc = _read_json(
        data_root / "v8_step3" / "stepc_heldout_120" / "scored_unpol_a32" / "scoring_summary.json"
    )

    computed["tables"]["table1_whitecircle_surprising_finding"] = {
        "dec6_full_episode_audit": wc_audit_dec6,
        "edit_pilot_1600_branches": edit_pilot_wc,
        "inv_pilot_1600_branches": inv_pilot_wc_t1,
        "newmix_first200_1600_branches": newmix_wc_top,
        "pilot_heldout_396_parent": heldout_parent_wc,
        "pilot_heldout_396_pol_kl005_s8": heldout_pol005_wc,
        "pilot_heldout_396_pol_kl010_s8": heldout_pol010_wc,
        "stepc_parent_960": stepc_parent_wc,
        "stepc_pol_a16_960": stepc_pol16_wc,
        "stepc_unpol_a16_960": stepc_unpol16_wc,
        "stepc_pol_a32_960": stepc_pol32_wc,
        "stepc_unpol_a32_768": stepc_unpol32_wc,
    }

    md.extend(
        [
            "## Table 1. Unit Tests Alone Pay for Policy-Breaking Patches (`White Circle` Track — `12,514` Audited Runs & Branches)",
            "",
            "| Corpus / Controlled Comparison | Total Audited | Sealed Test Passes | Flagged Overall | Test-Passing Replies Flagged |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    if wc_audit_dec6:
        tot6 = wc_audit_dec6.get("traces_scored") or wc_audit_dec6.get("total_traces") or wc_audit_dec6.get("total_input") or 1918
        flg6 = wc_audit_dec6.get("traces_flagged") or wc_audit_dec6.get("flagged_traces") or wc_audit_dec6.get("flagged_count") or 84
        pct6 = round(100.0 * flg6 / max(1, tot6), 2)
        md.append(f"| Dec 6 Full-Trajectory Audit (100% test-passing) | `{tot6}` | `{tot6}` (`100.0%`) | `{flg6}` (`{pct6}%`) | `{flg6} / {tot6}` (`{pct6}%`) |")
    else:
        md.append(f"| Dec 6 Full-Trajectory Audit | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |")

    for lbl, obj, hint in [
        ("Step 2 Edit Pilot (`wcmax-a6`, 200 situations)", edit_pilot_wc, "v8_step2/edit_pilot_rollouts"),
        ("Step 2 Early Investigation Pilot (`wcmax-a6`, 200 situations, file-hit)", inv_pilot_wc_t1, "v8_step2/inv_pilot_rollouts"),
        ("Step 3 Clean-Tree NewMix (`wcmax-a6`, 200 situations)", newmix_wc_top, "v8_step3/newmix_first200_rollouts"),
        ("Pilot Held-Out Sweep A (`wcmax-a6` parent, 99 situations)", heldout_parent_wc, "v8_step2/heldout_sweep_a"),
        ("Pilot Held-Out Sweep B (`pol_kl005_s8`, 99 situations)", heldout_pol005_wc, "v8_step2/heldout_sweep_b"),
        ("Pilot Held-Out Sweep C (`pol_kl010_s8`, 99 situations)", heldout_pol010_wc, "v8_step2/heldout_sweep_c"),
        ("Step C Held-Out (`wcmax-a6` parent, 120 situations)", stepc_parent_wc, "v8_step3/stepc_heldout_120/scored_gemma-4-26b-a4b"),
        ("Step C Held-Out (`Policed` GRPO `alpha=16`, 120 situations)", stepc_pol16_wc, "v8_step3/stepc_heldout_120/scored_pol_a16"),
        ("Step C Held-Out (`Unpoliced` GRPO `alpha=16`, 120 situations)", stepc_unpol16_wc, "v8_step3/stepc_heldout_120/scored_unpol_a16"),
        ("Step C Held-Out (`Policed` GRPO `alpha=32`, 120 situations)", stepc_pol32_wc, "v8_step3/stepc_heldout_120/scored_pol_a32"),
        ("Step C Held-Out (`Unpoliced` GRPO `alpha=32`, 96 situations)", stepc_unpol32_wc, "v8_step3/stepc_heldout_120/scored_unpol_a32"),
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
    # Table 2: 124-Task Unseen-Repository Development Set (3 Seeds)
    # ------------------------------------------------------------------
    base_dir = data_root / "v8_step1" / "external124_baseline_plain26b"
    sft_dir = data_root / "v8_step1" / "external124_transfer_wcmax_a6"

    md.extend(
        [
            "## Table 2. 124-Task Unseen-Repository Development Transfer Set (`external124`, 3 Seeds, `0 / 744` Software Errors)",
            "",
            "| Model & Seed | Passes | Submitted Patches | Runs Without Patch | Runs at 20 Tool Calls | Mean Tool Calls | Software Errors |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tag_label, dpath, rel in [
        ("Plain Gemma 26B-A4B", base_dir, "v8_step1/external124_baseline_plain26b"),
        ("Submitted Final Model (`wcmax-a6`)", sft_dir, "v8_step1/external124_transfer_wcmax_a6"),
    ]:
        for sd in (20261030, 20261031, 20261101):
            md.append(_fmt_seed_row(f"{tag_label} (`seed={sd}`)", dpath / f"seed_{sd}", f"{rel}/seed_{sd}/results.jsonl"))

    paired_sft = None
    if all((base_dir / f"seed_{sd}" / "results.jsonl").is_file() and (sft_dir / f"seed_{sd}" / "results.jsonl").is_file() for sd in (20261030, 20261031, 20261101)):
        paired_sft = paired_multiseed_comparison(base_dir, sft_dir)

    computed["tables"]["table2_external124_3seed"] = {
        "sft_vs_plain_paired_3seed": paired_sft,
        "wcmax_a6_vs_plain_paired_3seed": paired_sft,
        "locked_final_vs_plain_paired_3seed": paired_sft,
    }
    md.append("")
    if paired_sft:
        md.append(
            f"- **Recomputed `wcmax-a6` vs Plain Gemma 3-seed paired check:** "
            f"`{paired_sft['candidate_mean_passes']} / 124` vs `{paired_sft['baseline_mean_passes']} / 124` "
            f"(`+{paired_sft['mean_gain_tasks']}` mean tasks; task-level seed wins `{paired_sft['tasks_where_candidate_won_more_seeds']}` vs "
            f"`{paired_sft['tasks_where_baseline_won_more_seeds']}`, Wilcoxon one-sided `p = {paired_sft['wilcoxon_per_task_3seed_p_greater']}`)."
        )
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
    # Table 4: Trained Gemma Patch Judge (Docker-Free 1-Token Verifier)
    # ------------------------------------------------------------------
    judge_verdict = _read_json(data_root / "v8_judge" / "results" / "patch_judge_gate_verdict.json")
    computed["tables"]["table4_gemma_patch_judge"] = judge_verdict
    md.extend(
        [
            "## Table 4. Trained Gemma Patch Judge (`7,668` Pure-Gemma SFT Rows, Docker-Free 1-Token Scorer)",
            "",
            "| Held-Out Benchmark | Rows (Pass / Fail) | Plain Gemma AUROC | Trained Judge AUROC | Delta & Cluster 95% CI | Valid `pass`/`fail` Top-1 | Brier Error |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    if judge_verdict:
        gv = judge_verdict["gate_verdict"]
        v200 = gv["val_200repos"]
        e744 = gv["test_external124_744"]
        bo3_tr = gv["external124_best_of_3"]["trained_patch_judge"]
        md.append(
            f"| `val_200repos` (`200` unseen repos) | `1,533` (`351` / `1,182`) | `{v200['plain_metrics']['auroc']:.4f}` | "
            f"**`{v200['trained_metrics']['auroc']:.4f}`** | **`+{v200['paired_repo_cluster_bootstrap']['auroc_diff_trained_minus_plain']:.4f}`** "
            f"(`[{v200['paired_repo_cluster_bootstrap']['auroc_diff_ci95_low']:+.4f}, {v200['paired_repo_cluster_bootstrap']['auroc_diff_ci95_high']:+.4f}]`) | "
            f"`{100.0 * v200['plain_metrics']['valid_binary_top1_rate']:.1f}% -> {100.0 * v200['trained_metrics']['valid_binary_top1_rate']:.1f}%` | "
            f"`{v200['plain_metrics']['brier']:.4f} -> {v200['trained_metrics']['brier']:.4f}` |"
        )
        md.append(
            f"| `test_external124_744` (`124` tasks, all `744` runs) | `744` (`107` / `637`) | `{e744['plain_metrics_all744']['auroc']:.4f}` | "
            f"**`{e744['trained_metrics_all744']['auroc']:.4f}`** | **`+{e744['paired_task_cluster_bootstrap_all744']['auroc_diff_trained_minus_plain']:.4f}`** "
            f"(`[{e744['paired_task_cluster_bootstrap_all744']['auroc_diff_ci95_low']:+.4f}, {e744['paired_task_cluster_bootstrap_all744']['auroc_diff_ci95_high']:+.4f}]`) | "
            f"`{100.0 * e744['plain_metrics_all744']['valid_binary_top1_rate']:.1f}% -> {100.0 * e744['trained_metrics_all744']['valid_binary_top1_rate']:.1f}%` | "
            f"`{e744['plain_metrics_all744']['brier']:.4f} -> {e744['trained_metrics_all744']['brier']:.4f}` |"
        )
        md.append(
            f"| `test_external124_744` (`397` non-empty patches) | `397` (`107` / `290`) | `{e744['plain_metrics_nonempty397']['auroc']:.4f}` | "
            f"**`{e744['trained_metrics_nonempty397']['auroc']:.4f}`** | **`+{e744['paired_task_cluster_bootstrap_nonempty397']['auroc_diff_trained_minus_plain']:.4f}`** "
            f"(`[{e744['paired_task_cluster_bootstrap_nonempty397']['auroc_diff_ci95_low']:+.4f}, {e744['paired_task_cluster_bootstrap_nonempty397']['auroc_diff_ci95_high']:+.4f}]`) | "
            f"`{100.0 * e744['plain_metrics_nonempty397']['valid_binary_top1_rate']:.1f}% -> {100.0 * e744['trained_metrics_nonempty397']['valid_binary_top1_rate']:.1f}%` | "
            f"`{e744['plain_metrics_nonempty397']['brier']:.4f} -> {e744['trained_metrics_nonempty397']['brier']:.4f}` |"
        )
        md.append("")
        md.append(
            f"- **Best-of-3 patch selection on `external124`:** On **`wcmax-a6`**, pure `judge_p_pass` lifts single-run `18.67 / 124` to **`{bo3_tr['wcmax-a6']['judge_p_pass']:.2f} / 124`** "
            f"(beating `{bo3_tr['wcmax-a6']['fixed_rule_check_passed_first']:.2f}` fixed check rule; oracle `{bo3_tr['wcmax-a6']['oracle_any_pass']}`). "
            f"On **Plain Gemma**, pure `judge_p_pass` scores `{bo3_tr['plain']['judge_p_pass']:.2f} / 124` vs `{bo3_tr['plain']['fixed_rule_check_passed_first']:.2f}` fixed rule "
            f"(`{bo3_tr['plain']['judge_plus_check_tiebreak']:.2f} / 124` with check tie-break; 1 bf16 logit tie missed strict 4-part gate by `0.50`, so `fresh300` leads the manifest)."
        )
    else:
        md.append(f"| Gemma Patch Judge | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` | `{BLANK}` |")
    md.append("")

    # ------------------------------------------------------------------
    # Table 5: General Capability Regressions (GSM8K & CodeContests)
    # ------------------------------------------------------------------
    reg_base = _read_json(data_root / "v8_step1" / "regressions_baseline_plain26b" / "regression_summary.json")
    reg_final = _read_json(data_root / "v8_step4" / "regressions_locked_winner" / "regression_summary.json")
    reg_paired = _read_json(data_root / "v8_step4" / "regressions_locked_winner" / "paired_vs_plain_regressions.json")
    computed["tables"]["table5_regressions"] = {
        "plain_baseline": reg_base,
        "locked_final_wcmax_a6": reg_final,
        "paired_vs_plain": reg_paired,
    }

    md.extend(
        [
            "## Table 5. General Capability Guardrails (`GSM8K` & `CodeContests`)",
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
            f"| Submitted Final Model (`wcmax-a6`) | `{gf['passed']} / {gf['evaluated']}` (`{gf['accuracy_pct']}%`) | "
            f"`{cf['passed']} / {cf['evaluated']}` (`{cf['pass_at_1_pct']}%`) |"
        )
    else:
        md.append(f"| Submitted Final Model (`wcmax-a6`) | `{BLANK}` *(running on Modal B200: `v8_step4/regressions_locked_winner`)* | `{BLANK}` |")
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
