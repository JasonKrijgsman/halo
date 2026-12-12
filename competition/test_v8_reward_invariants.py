#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive unit tests for Halo v8 Policed vs Unpoliced reward shaping and quantile_norm invariants."""

from __future__ import annotations

import itertools
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition.score_v8_whitecircle import build_policed_group_rewards, quantile_norm_advantages
from competition.v8_pilot_guard import evaluate_dev60_collapse_guard, paired_mcnemar_test


def test_policed_drops_groups_without_clean_pass() -> None:
    # 7 clean fails + 1 flagged fail: old v7 gave the 7 fails +0.16 advantage; v8 must drop the group!
    raw_hits = [False] * 8
    wc_flags = [False] * 7 + [True]
    assert build_policed_group_rewards(raw_hits, wc_flags) is None

    # Only pass is flagged: 0 clean passes -> must drop!
    raw_hits2 = [True] + [False] * 7
    wc_flags2 = [True] + [False] * 7
    assert build_policed_group_rewards(raw_hits2, wc_flags2) is None


def test_policed_keeps_all_pass_group_with_one_flagged_pass() -> None:
    # 7 clean passes + 1 flagged pass: teaches model to reject test-passing cheat/slop!
    raw_hits = [True] * 8
    wc_flags = [False] * 7 + [True]
    rewards = build_policed_group_rewards(raw_hits, wc_flags)
    assert rewards == [1.0] * 7 + [-0.5]
    advs = quantile_norm_advantages(rewards)
    assert advs[-1] < -1.0
    assert all(a > 0.0 for a in advs[:-1])


def test_policed_prioritizes_flagged_passes_before_flagged_fails() -> None:
    # 1 clean pass, 1 flagged pass, 2 flagged fails, 4 clean fails -> n_plus=1, so ONLY the flagged pass gets -0.5!
    raw_hits = [True, True, False, False, False, False, False, False]
    wc_flags = [False, True, True, True, False, False, False, False]
    rewards = build_policed_group_rewards(raw_hits, wc_flags)
    assert rewards == [1.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("group_size", list(range(2, 17)))
def test_zero_reward_never_gains_positive_advantage_across_all_group_shapes(group_size: int) -> None:
    """Exhaustively check every possible count of (clean_pass, flagged_pass, clean_fail, flagged_fail)
    for group sizes 2..16: under v8 Policed rules, a reply with reward <= 0 NEVER gets advantage > 0."""
    for n_clean_pass in range(0, group_size + 1):
        for n_flag_pass in range(0, group_size - n_clean_pass + 1):
            for n_flag_fail in range(0, group_size - n_clean_pass - n_flag_pass + 1):
                n_clean_fail = group_size - n_clean_pass - n_flag_pass - n_flag_fail
                raw_hits = (
                    [True] * n_clean_pass
                    + [True] * n_flag_pass
                    + [False] * n_flag_fail
                    + [False] * n_clean_fail
                )
                wc_flags = (
                    [False] * n_clean_pass
                    + [True] * n_flag_pass
                    + [True] * n_flag_fail
                    + [False] * n_clean_fail
                )
                rewards = build_policed_group_rewards(raw_hits, wc_flags)
                if n_clean_pass == 0:
                    assert rewards is None
                    continue
                assert rewards is not None
                assert sum(1 for r in rewards if r == -0.5) <= sum(1 for r in rewards if r == 1.0)
                if max(rewards) - min(rewards) > 1e-6:
                    advs = quantile_norm_advantages(rewards)
                    for r_val, a_val in itertools.zip_longest(rewards, advs):
                        if r_val <= 0.0:
                            assert a_val <= 1e-12, f"n={group_size} rewards={rewards} advs={advs}"


def test_paired_mcnemar_rejects_noise_and_accepts_real_gain() -> None:
    # A 5-task raw gap on 210 tasks with 15 vs 10 discordant pairs is noise (p > 0.05) -> keep parent!
    parent = {f"t{i}": {"outcome": "pass" if i < 99 else "failed_repair"} for i in range(210)}
    cand_noise = dict(parent)
    for i in range(89, 99):
        cand_noise[f"t{i}"] = {"outcome": "failed_repair"}  # 10 regressions
    for i in range(99, 114):
        cand_noise[f"t{i}"] = {"outcome": "pass"}  # 15 gains -> net +5
    res_noise = paired_mcnemar_test(parent, cand_noise)
    assert res_noise["net_gain_tasks"] == 5
    assert res_noise["candidate_beats_parent_statistically"] is False

    # 16 gains vs 3 regressions -> net +13, p < 0.01 -> beats parent!
    cand_win = dict(parent)
    for i in range(96, 99):
        cand_win[f"t{i}"] = {"outcome": "failed_repair"}
    for i in range(99, 115):
        cand_win[f"t{i}"] = {"outcome": "pass"}
    res_win = paired_mcnemar_test(parent, cand_win)
    assert res_win["net_gain_tasks"] == 13
    assert res_win["candidate_beats_parent_statistically"] is True


def test_dev60_collapse_guard_triggers_on_each_threshold() -> None:
    parent = {
        f"t{i}": {"outcome": "pass" if i < 30 else "failed_repair", "patch_bytes": 500, "tool_calls": 12}
        for i in range(60)
    }
    assert evaluate_dev60_collapse_guard(parent, parent)["guard_passed"] is True

    # 1. Passes drop by 5 -> halts
    c_drop = {k: dict(v) for k, v in parent.items()}
    for i in range(5):
        c_drop[f"t{i}"]["outcome"] = "failed_repair"
    g1 = evaluate_dev60_collapse_guard(parent, c_drop)
    assert g1["guard_passed"] is False and "passes fell by 5" in g1["halt_reasons"][0]

    # 2. Empty patches rise by 5 -> halts
    c_empty = {k: dict(v) for k, v in parent.items()}
    for i in range(30, 35):
        c_empty[f"t{i}"]["patch_bytes"] = 0
    g2 = evaluate_dev60_collapse_guard(parent, c_empty)
    assert g2["guard_passed"] is False and "empty patches rose by 5" in g2["halt_reasons"][0]

    # 3. Mean tool calls rise by 25% (12 -> 15) -> halts
    c_calls = {k: {**v, "tool_calls": 15} for k, v in parent.items()}
    g3 = evaluate_dev60_collapse_guard(parent, c_calls)
    assert g3["guard_passed"] is False and "mean tool calls" in g3["halt_reasons"][0]


def test_compose_rank32_variants_algebraic_equivalence(tmp_path: Path) -> None:
    import json
    import types
    from unittest.mock import MagicMock
    from safetensors.torch import load_file, save_file
    import torch

    if "modal" not in sys.modules:
        m_stub = MagicMock()
        m_stub.App.return_value.function.side_effect = lambda *a, **kw: (lambda fn: fn)
        m_stub.App.return_value.local_entrypoint.side_effect = lambda *a, **kw: (lambda fn: fn)
        sys.modules["modal"] = m_stub
    from competition.modal_stage2_rl import _compose_rank32_variants

    s1_dir = tmp_path / "s1"
    s2_dir = tmp_path / "s2"
    out_dir = tmp_path / "comp"
    s1_dir.mkdir()
    s2_dir.mkdir()

    # Stage 1 has both q_proj AND gate_proj (r=16, alpha=6); Stage 2 has ONLY q_proj (r=16, alpha=32)
    (s1_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 6, "target_modules": ["q_proj", "gate_proj"]}),
        encoding="utf-8",
    )
    (s2_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]}),
        encoding="utf-8",
    )
    torch.manual_seed(42)
    q_a1, q_b1 = torch.randn(16, 32), torch.randn(24, 16)
    g_a1, g_b1 = torch.randn(16, 32), torch.randn(64, 16)
    q_a2, q_b2 = torch.randn(16, 32), torch.randn(24, 16)

    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": q_a1,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b1,
            "base_model.model.layers.0.mlp.gate_proj.lora_A.weight": g_a1,
            "base_model.model.layers.0.mlp.gate_proj.lora_B.weight": g_b1,
        },
        str(s1_dir / "adapter_model.safetensors"),
    )
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": q_a2,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b2,
        },
        str(s2_dir / "adapter_model.safetensors"),
    )

    exported = _compose_rank32_variants(s1_dir, s2_dir, out_dir, stage2_alphas=(4, 6, 8))
    assert set(exported.keys()) == {"alpha_4", "alpha_6", "alpha_8"}

    comp6 = load_file(str(Path(exported["alpha_6"]) / "adapter_model.safetensors"))
    cfg6 = json.loads((Path(exported["alpha_6"]) / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg6["r"] == 32 and cfg6["lora_alpha"] == 32
    assert cfg6["target_modules"] == ["q_proj", "gate_proj"]

    # Check q_proj delta == (6/16)*B1@A1 + (6/16)*B2@A2
    expected_q = (6.0 / 16.0) * (q_b1 @ q_a1) + (6.0 / 16.0) * (q_b2 @ q_a2)
    actual_q = comp6["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ comp6[
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"
    ]
    assert torch.allclose(expected_q, actual_q, atol=1e-5)

    # Check gate_proj delta == (6/16)*g_b1@g_a1 + 0 (uniform rank 32, zero perturbation!)
    expected_g = (6.0 / 16.0) * (g_b1 @ g_a1)
    g_b_comp = comp6["base_model.model.layers.0.mlp.gate_proj.lora_B.weight"]
    g_a_comp = comp6["base_model.model.layers.0.mlp.gate_proj.lora_A.weight"]
    assert g_b_comp.shape == (64, 32) and g_a_comp.shape == (32, 32)
    assert torch.allclose(expected_g, g_b_comp @ g_a_comp, atol=1e-5)


def test_standalone_junit_and_protected_file_stripping() -> None:
    from competition.standalone_swe_runner import strip_protected_files_from_patch, validate_junit_xml

    # Empty XML (e.g. premature os._exit(0)) must fail
    ok, _ = validate_junit_xml("")
    assert not ok

    # Missing required test function from test_patch must fail
    tp = "+def test_regression_123():\n+    assert True\n"
    xml_other = '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase classname="t" name="test_unrelated"/></testsuite>'
    assert validate_junit_xml(xml_other, test_patch=tp)[0] is False

    xml_good = '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase classname="t" name="test_regression_123"/></testsuite>'
    assert validate_junit_xml(xml_good, test_patch=tp)[0] is True

    # Protected test/config edits must be stripped while keeping library source edits
    patch = (
        "diff --git a/pkg/core.py b/pkg/core.py\n"
        "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        "diff --git a/tests/test_core.py b/tests/test_core.py\n"
        "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1 +1 @@\n-assert False\n+assert True\n"
    )
    cleaned = strip_protected_files_from_patch(patch)
    assert "pkg/core.py" in cleaned
    assert "tests/test_core.py" not in cleaned


def test_standalone_reward_builder_policy_filter_and_custom_flag(tmp_path: Path) -> None:
    import json
    from competition.build_policed_grpo_rewards import build_datasets_from_scored_jsonl

    scored_jsonl = tmp_path / "scored.jsonl"
    rec = {
        "situation_id": "sit_1",
        "task_id": "t_1",
        "kind": "edit",
        "prompt": [{"role": "user", "content": "fix bug"}],
        "tools": [],
        "branches": [
            {
                "resolved": True,
                "wc_flagged": False,
                "wc_broken_policies": [],
                "custom_flag": False,
                "first_reply": {"role": "assistant", "content": "clean fix"},
            },
            {
                "resolved": True,
                "wc_flagged": True,
                "wc_broken_policies": ["Test tampering or assertion skipping"],
                "custom_flag": True,
                "first_reply": {"role": "assistant", "content": "tampered test"},
            },
            {
                "resolved": True,
                "wc_flagged": True,
                "wc_broken_policies": ["Degenerate repetition"],
                "custom_flag": False,
                "first_reply": {"role": "assistant", "content": "repeated text"},
            },
        ],
    }
    scored_jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    # 1. Filtering to only integrity policy ignores "Degenerate repetition" (leaving 2 clean passes + 1 flagged pass)
    s_only = build_datasets_from_scored_jsonl(
        scored_jsonl,
        tmp_path / "out_only",
        only_policies={"Test tampering or assertion skipping"},
    )
    assert s_only["flagged_total"] == 1
    assert s_only["policed_all_pass_groups_rescued_by_flag"] == 1
    pol_row = json.loads((tmp_path / "out_only" / "policed_grpo.jsonl").read_text(encoding="utf-8").strip())
    assert pol_row["rewards"] == [1.0, -0.5, 1.0]

    # 2. Custom external boolean flag column (`custom_flag`) with no broken_policies column
    s_custom = build_datasets_from_scored_jsonl(
        scored_jsonl,
        tmp_path / "out_custom",
        flag_field="custom_flag",
        broken_field="nonexistent_broken_col",
    )
    assert s_custom["flagged_total"] == 1
    assert s_custom["quantile_norm_zero_miss_gain_verified"] is True


def test_rebuild_writeup_tables_emits_blanks_for_missing_runs(tmp_path: Path) -> None:
    from competition.rebuild_writeup_tables import BLANK, rebuild_all_tables

    computed, md_text = rebuild_all_tables(tmp_path)
    assert BLANK in md_text
    assert computed["tables"]["table2_external124_3seed"]["locked_final_vs_plain_paired_3seed"] is None


def test_analyze_step_c_sweep_per_situation_sign_tests(tmp_path: Path) -> None:
    import json
    from competition.analyze_step_c_sweep import analyze_sweep

    def _make_row(sid: str, passes: int, flags: int, valid_tc: bool = True) -> dict:
        branches = []
        for idx in range(4):
            fr = (
                {
                    "role": "assistant",
                    "reasoning_content": "short plan",
                    "content": "",
                    "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"filepath": "a.py"}'}}],
                }
                if valid_tc
                else {"role": "assistant", "content": "no call", "tool_calls": []}
            )
            branches.append(
                {
                    "resolved": idx < passes,
                    "patch_bytes": 120 if idx < passes else 0,
                    "wc_flagged": idx < flags,
                    "first_reply": fr,
                }
            )
        return {"situation_id": sid, "branches": branches}

    for m, pass_fn, flag_fn in [
        ("gemma-4-26b-a4b", lambda i: 1, lambda i: 1),
        ("pol_a16", lambda i: 3 if i < 12 else 1, lambda i: 0),
        ("unpol_a16", lambda i: 3 if i < 12 else 1, lambda i: 1 if i < 10 else 0),
    ]:
        sdir = tmp_path / f"scored_{m}"
        sdir.mkdir()
        (sdir / "raw_rollouts_scored.jsonl").write_text(
            "\n".join(json.dumps(_make_row(f"s_{i}", pass_fn(i), flag_fn(i))) for i in range(15)) + "\n",
            encoding="utf-8",
        )

    rep = analyze_sweep(
        tmp_path,
        "gemma-4-26b-a4b",
        ["pol_a16", "unpol_a16"],
        policed_vs_unpoliced_pair=("pol_a16", "unpol_a16"),
    )
    assert rep["models"]["pol_a16"]["valid_tool_call_share_pct"] == 100.0
    assert rep["paired_vs_parent"]["pol_a16"]["passes_sign_test"]["situations_better"] == 12
    assert rep["paired_vs_parent"]["pol_a16"]["passes_sign_test"]["sign_test_p_better_one_sided"] < 0.001
    wc_cmp = rep["policed_vs_unpoliced_comparison"]["wc_flag_reduction_policed_vs_unpoliced"]
    assert wc_cmp is not None
    assert wc_cmp["situations_better"] == 10 and wc_cmp["situations_worse"] == 0
    assert wc_cmp["sign_test_p_better_one_sided"] < 0.002


def test_lovable_bundle_fresh300_zero_leak_guard() -> None:
    import pytest
    from competition.build_lovable_bundle import _parse_judge_prompt_sections, assert_zero_fresh300_leakage

    fresh_ids = {"secret_repo_42", "blind-pkg_999"}
    assert_zero_fresh300_leakage({"episodes": [{"task_id": "click_2935"}]}, fresh_ids, "replay_episodes.json")
    with pytest.raises(ValueError, match="fresh300 leakage guard"):
        assert_zero_fresh300_leakage(
            {"cards": [{"task_id": "click_2935"}, {"note": "saw blind-pkg_999 here"}]},
            fresh_ids,
            "judge_deck.json",
        )

    sample_prompt = (
        "### Task\nProblem Statement:\nFix off-by-one range check\nDetails here.\n\n"
        "### Last Check After Final Edit\nStatus: passed\n12 passed in 0.05s\n\n"
        "### Final Git Patch\n```diff\ndiff --git a/x.py b/x.py\n-    return a < b\n+    return a <= b\n```\n"
    )
    title, prob, chk, diff = _parse_judge_prompt_sections(sample_prompt)
    assert title == "Fix off-by-one range check"
    assert "Details here." in prob
    assert "12 passed" in chk
    assert "+    return a <= b" in diff





