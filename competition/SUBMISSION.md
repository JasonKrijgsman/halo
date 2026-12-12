# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: `openrouter`
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-hf-patch-judge`

## What changed and why

Running full container test suites on every candidate SWE agent patch is slow and needs sandbox privileges.
Unmodified `Qwen/Qwen3-4B-Instruct-2507` scores near-random `0.5721` AUROC when judging patches on unseen repositories.
Single-author patch verifiers also overfit one generator's diff formatting and edit habits.

We synthesized multi-author candidate diffs through OpenRouter using `deepseek/deepseek-v3.2`, `qwen/qwen3-coder-next`, and `z-ai/glm-5.1`.
Every candidate diff was graded by sealed offline `pytest` execution and paired with graded `gemma-4-26b-a4b` diffs.
We trained a rank-16 all-linear LoRA on 3,600 execution-graded diffs across 563 repositories via Halo `scripts/training/sft.py`.
We also trained a matched 3,600-row single-author Gemma control Arm A to isolate OpenRouter's causal contribution.

## Result

We evaluated base, Arm B, and Arm A across 3 seeds: `20261212`, `20261213`, and `20261214`.

- Primary `unseen_150repos` AUROC across 1,201 diffs and 150 unseen repos rose from `0.5721` to `0.7131` (`p<0.0001`).
- Threshold-0.5 accuracy on `unseen_150repos` rose from `50.54%` to `76.27%` and Brier error fell from `0.4822` to `0.1730`.
- Held-out OpenRouter author AUROC across 392 unseen-repo diffs rose from `0.7293` to `0.8124` (`97.45%` accuracy).
- `external124_744` AUROC rose from `0.8220` to `0.8747` and Best-of-3 resolved tasks rose from `49` to `51` of 248.
- Causal OpenRouter Arm B beat Gemma-only Arm A: `0.8124` vs `0.7993` on `heldout_author` and `0.8747` vs `0.8425` on `external124_744`.
- General 128-item math, algebra, and Python accuracy went from `39.06%` on base to `47.66%` on trained.

## How to reproduce

```bash
python competition/projects/patch_judge/evaluate.py --protocol competition/locks/patch_judge_4b.json --side both --output-dir /tmp/halo-patch-judge-eval
```

This command runs keyless (`token=False`) inside `halo:blackwell-1.3.0` on one `B200` GPU in 5 minutes.

## What it builds on

Nothing outside Halo 1.3.0, `Qwen/Qwen3-4B-Instruct-2507`, OpenRouter model completions, and OSI-permissive Python repositories.

## Limits

Inputs truncate at 4,096 tokens, so multi-file diffs larger than 4,096 tokens are scored from their prefix.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
