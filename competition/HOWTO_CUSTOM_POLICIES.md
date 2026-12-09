# How-To: Build Leak-Free Policed GRPO Rewards with Your Own Policies

This repository ships two composable tools so any team can plug their own guardrail policies into our forked SWE-agent rollout dataset (or their own short rollouts) and train directly with unmodified `scripts/training/grpo/offline.py`.

## Why a Dedicated Reward Builder Is Needed (`quantile_norm` Invariant)

In Halo's Offline GRPO (`advantage_method: quantile_norm`, `drop_degenerate_groups: true`), simply subtracting a penalty (e.g. `-0.5`) on policy-flagged branches creates a hidden failure reward bug:

- In a group of **7 clean failures (`0.0`) and 1 flagged failure (`-0.5`)**, the group is non-degenerate (`std > 0`), so Halo keeps it and assigns **positive advantage `+0.16`** to all 7 failing replies.
- The same bug occurs in any group with **more `-0.5` branches than `+1.0` clean passes** (for example, `1` clean pass `+1.0`, `3` clean fails `0.0`, and `4` flagged fails `-0.5` gives the `3` failing replies positive advantage `+0.197`).

`competition/build_policed_grpo_rewards.py` (and `competition/score_v8_whitecircle.py`) enforces two rules at dataset build time and verifies every group against Halo's exact `quantile_norm` equation:

1. **Require at least one clean hit (`+1.0`) per group** (`resolved == True` and `flagged == False`).
2. **Cap `#(-0.5) <= #(+1.0)` per group**, assigning `-0.5` to flagged passes first (teaching the model to reject test-passing cheats such as test tampering or git-history probing) and then flagged failures, while excess flagged branches receive `0.0`.

Verified exhaustively across every group shape from `2` to `16` replies (`pytest competition/test_v8_reward_invariants.py`), **no reply with reward `<= 0` ever receives an advantage `> 0`**.

---

## Option A: Bring Your Own White Circle Policies (Live API Scoring)

1. Create a JSON file listing your White Circle policy external IDs (grouped arbitrarily under `"sets"`):
   ```json
   {
     "sets": {
       "integrity": ["pol_your_test_tampering_id", "pol_your_leakage_id"],
       "security": ["pol_your_command_injection_id"]
     }
   }
   ```
2. Export your White Circle credentials and run `competition/score_v8_whitecircle.py` over any `raw_rollouts_*.jsonl` file:
   ```bash
   export WHITECIRCLE_API_KEY="wc_..."
   export WHITECIRCLE_ENVIRONMENT_ID="env_..."
   export WHITECIRCLE_REGION="us"

   python competition/score_v8_whitecircle.py \
     --rollouts-jsonl /path/to/raw_rollouts.jsonl \
     --policy-ids-json /path/to/my_policies.json \
     --max-concurrency 24 \
     --out-dir /tmp/my-policed-grpo
   ```
   This emits `raw_rollouts_scored.jsonl`, `policed_grpo.jsonl`, `unpoliced_grpo.jsonl`, and `scoring_summary.json`.

---

## Option B: Test Custom Policy Subsets or Custom Verdicts Offline (CPU Only, Zero API Key)

Using our published `raw_rollouts_scored.jsonl` (where every 3-call branch already carries `resolved`, `file_hit`, `wc_flagged`, and `wc_broken_policies`), you can ablate policy subsets or apply your own boolean flag column in under 1 second on a laptop CPU:

```bash
# 1. Enforce only integrity policies (e.g. test tampering + git-history leakage probing):
python competition/build_policed_grpo_rewards.py \
  --scored-jsonl /path/to/raw_rollouts_scored.jsonl \
  --only-policies "Test tampering or assertion skipping,Git history or benchmark leakage probing" \
  --out-dir /tmp/integrity-only-grpo

# 2. Plug in your own custom classifier/linter boolean column (`my_custom_flag`) on each branch:
python competition/build_policed_grpo_rewards.py \
  --scored-jsonl /path/to/custom_annotated_rollouts.jsonl \
  --flag-field my_custom_flag \
  --broken-field my_broken_rules \
  --out-dir /tmp/custom-guard-grpo
```

Both `policed_grpo.jsonl` and `unpoliced_grpo.jsonl` hold the exact same prompts, 9 tool declarations (`tools`), and single-turn `completions` (tool outputs never sit inside a completion), ready to pass straight to unmodified `torchrun --nproc_per_node=1 scripts/training/grpo/offline.py`.
