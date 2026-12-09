# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: white-circle, modal, lovable
- Team lead: @JasonKrijgsman
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train `google/gemma-4-26B-A4B-it` with unmodified Halo (`scripts/training/sft.py` and `scripts/training/grpo/offline.py`) for repository-level Python software engineering. Stage 1 trains a rank-16 attention LoRA on verified open-weight repair trajectories audited by White Circle policies, and Stage 2 runs Offline GRPO (`loss_type: dapo`, `advantage_method: quantile_norm`, `drop_degenerate_groups: true`) over 8-branch 3-tool-call sandboxed rollouts sampled on Modal B200. Every rollout branch is graded by sealed verification tests and Halo's `WhiteCircleScorer` (`view: full`, 7 SWE integrity, test-tampering, and code-quality policies) using leak-free group selection so failing or policy-flagged replies never receive positive quantile-normalized advantage. No files under `halo/` are modified.

## Result

- Metric: `task success` (`tasks resolved out of 124`) on the 124-task unseen-repository Python SWE benchmark (15 OSI-permissive repositories, 0 overlap with training repositories).
- Baseline (`google/gemma-4-26B-A4B-it` without fine-tuning): **17.0** tasks resolved out of 124 across 3 repeats (`seed=20261030`: 14/124, `20261031`: 18/124, `20261101`: 19/124; 0 software errors), measured on 1x Modal `B200` (vLLM 0.32.0, `bfloat16`, `gemma4-served-thinking.jinja`, `enable_thinking=true`, `thinking_token_budget=1024`, `temperature=0.2`, `top_p=0.95`, `max_model_len=32768`, `max_tool_calls=20`, 5-minute agent budget).
- Trained candidate (`result.value`): pending final model lock in Step 4.
- General capability baselines on plain `google/gemma-4-26B-A4B-it`: GSM8K test **243/250 (97.20%)**, CodeContests test **59/165 (35.76% pass@1)**.

## How to reproduce

```bash
python competition/eval_gemma4_external124.py --model google/gemma-4-26B-A4B-it --seed 20261030 --output-dir /tmp/halo-gemma4-external124
```

Requires 1x `B200` GPU (~37 minutes per 124-task seed).

## What it builds on

Nothing beyond Halo (`base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`), open-weight base model `google/gemma-4-26B-A4B-it`, and permissively licensed open-source Python repositories.

## Limits

Evaluated on single-repository Python bug-fix and feature tasks with offline test suites under a 20-tool-call, 5-minute agent session budget; multi-language repositories, network-dependent services, and >32k-token single-turn contexts are outside scope.

## Acknowledgment

- Rules read and accepted by: @JasonKrijgsman, 2026-12-05
