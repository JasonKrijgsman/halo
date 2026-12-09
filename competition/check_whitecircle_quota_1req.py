#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-request White Circle quota probe (per Fable 22:10 note: 'Test the quota with one request first').

Sends exactly ONE minimal sample through WhiteCircleScorer (`view=View.FULL`, 7 policies) and exits 0
if the 30,000-request quota bump is active, or 2 if the monthly promotional quota is still capped.
Never prints API keys or environment secrets.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "competition"))

from score_v8_whitecircle import DEFAULT_POLICY_IDS_PATH, _configure_whitecircle_env  # noqa: E402


async def probe_one() -> int:
    env_id, region = _configure_whitecircle_env()
    sys.modules.setdefault("halo.kernels.hub_kernel_dispatch", types.ModuleType("halo.kernels.hub_kernel_dispatch"))
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    pol_info = json.loads(DEFAULT_POLICY_IDS_PATH.read_text(encoding="utf-8"))
    pol_ids = tuple(pid for pids in pol_info["sets"].values() for pid in pids)

    term = WhiteCircleTerm(
        name="swe_guard",
        environment_id=env_id,
        region=region,
        view=View.FULL,
        policies=pol_ids,
        max_concurrency=1,
        max_retries=1,
        request_timeout=30.0,
    )
    scorer = WhiteCircleScorer(term)
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Fix off-by-one indexing bug in parser.py."}],
        completion=[{"role": "assistant", "content": "Updated slice bound in parser.py and ran unit tests."}],
        final_answer="",
    )
    res = await scorer.score_one(sample)
    if res.score is None:
        print(f"QUOTA_STILL_CAPPED_OR_ERROR: {res.error}")
        return 2
    print(f"QUOTA_ACTIVE: score={res.score}, detail={res.detail!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(probe_one()))
