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

