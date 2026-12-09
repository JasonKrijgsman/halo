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
