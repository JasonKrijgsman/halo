# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: `openrouter`
- Team lead: @JasonKrijgsman
- Branch of the public fork that holds the final code: `ft-hf-patch-judge`

## What changed and why

Running full container test suites on every candidate software-engineering patch is slow and needs sandbox privileges.
Unmodified `Qwen/Qwen3-4B-Instruct-2507` scores `0.5721` deterministic exact log-probability AUROC when judging patches across 150 unseen repositories.
Verifiers trained on a single patch generator also overfit one model's diff formatting and collapse on general prompts.

We synthesized multi-author candidate diffs through OpenRouter using `qwen/qwen3-coder` and `deepseek/deepseek-v3.2`, then graded every diff by sealed offline `pytest` execution.
Combining `392` execution-graded OpenRouter diffs (`205` from `qwen/qwen3-coder` and `187` from `deepseek/deepseek-v3.2`) with `3,208` execution-graded Gemma 4 diffs produced `3,600` training examples across `1,188` repositories for `Arm B`, with `1,200` passes, `2,400` fails, and zero repository, task, or patch-hash overlap against any evaluation split.
We trained a rank-16 all-linear LoRA for one epoch of `225` steps at seed `20261212` via unmodified Halo `scripts/training/sft.py`.
We also trained a matched `3,600`-row Gemma-only control across `1,176` repositories at the identical `1,200` pass and `2,400` fail balance (`Arm A`) for a matched single-author versus multi-author training comparison enabled by OpenRouter.

## Result

Primary evaluation runs on one NVIDIA `B200` GPU at `batch_size=8` and `max_length=4096`.
It reports deterministic exact 1-token `pass`/`fail` log-probability AUROC separately from three locked stochastic sensitivity repeats at `temperature=0.2` (`20261212`, `20261213`, `20261214`).

- On `unseen_150repos` across `1,201` diffs (`288` pass, `913` fail) and `150` unseen repositories, deterministic exact log-probability AUROC rose from `0.5721` on base to `0.7131` on `Arm B`, an exact point gain of `+0.1410`. Resampling the `150` repository clusters `2,000` times gave a paired bootstrap mean difference of `+0.1452` with 95% CI `[+0.0976, +0.2067]` with `0/2,000` nonpositive bootstrap differences (`two-sided add-one p < 0.001`). Threshold-`0.5` accuracy rose from `50.54%` to `76.27%` and Brier score fell from `0.4822` to `0.1730`.
- Across the three stochastic sensitivity repeats on `unseen_150repos`, per-seed AUROCs moved from `[0.5724, 0.5725, 0.5726]` on base to `[0.7141, 0.7144, 0.7141]` on `Arm B`, with stochastic means `0.5725` and `0.7142`. Sampled binary accuracy moved from `[50.87%, 50.62%, 50.54%]` to `[72.52%, 72.94%, 74.94%]`.
- On `heldout_author_llama70b`, `392` diffs across `63` unseen repositories were authored via OpenRouter by `meta-llama/llama-3.3-70b-instruct`, `mistralai/codestral-2508`, and `openai/gpt-4.1-mini`. Negative class prevalence is `382/392` or `97.45%` (`10/392` pass), so an always-fail rule reaches `97.45%` threshold accuracy; threshold-free exact-logprob AUROC rose from `0.7293` on base and `0.7993` on `Arm A` to `0.8124` on `Arm B`.
- On `external124_744` across `744` diffs and `124` unseen tasks, exact-logprob AUROC rose from `0.8220` on base and `0.8425` on `Arm A` to `0.8747` on `Arm B`, where `Arm B` versus base has exact gain `+0.0527` and repository-cluster bootstrap mean `+0.0508` (95% CI `[+0.0146, +0.0735]`, `p = 0.006`). Best-of-3 task resolution across `248` model-task groups rose from `35.67` single-seed mean and `49/248` on base (`50/248` on `Arm A`) to `51/248` on `Arm B`, reaching `94.4%` of the `54`-task 3-seed oracle ceiling.
- On `general_regression_128` across `128` math, algebra, and Python trace prompts at greedy `max_new_tokens=96`, single-author `Arm A` dropped to `10.16%` accuracy from `39.06%` on base, whereas multi-author `Arm B` reached `47.66%` (`+37.50` percentage points higher general retention than `Arm A`).

| Evaluation split | Base | Arm A: Gemma-only | Arm B: Multi-author (OpenRouter) | Arm B minus Arm A |
|---|---:|---:|---:|---:|
| `unseen_150repos` exact-logprob AUROC (`1,201` diffs, `150` repos) | `0.5721` | `0.7098` | `0.7131` | `+0.0033` (bootstrap mean `+0.0034`, 95% CI `[-0.0097, +0.0165]`) |
| `heldout_author_llama70b` exact-logprob AUROC (`392` diffs, `63` repos) | `0.7293` | `0.7993` | `0.8124` | `+0.0131` (bootstrap mean `+0.0137`, 95% CI `[-0.0453, +0.0703]`) |
| `external124_744` exact-logprob AUROC (`744` diffs, `124` tasks) | `0.8220` | `0.8425` | `0.8747` | `+0.0322` (point diff; Arm B minus Arm A CI not saved) |
| `external124` Best-of-3 resolved tasks (of `248` groups) | `49/248` | `50/248` | `51/248` | `+1` task |
| `general_regression_128` greedy accuracy (`128` items) | `39.06%` | `10.16%` | `47.66%` | `+37.50` pp |

## How to reproduce

```bash
python competition/projects/patch_judge/evaluate.py --protocol competition/locks/patch_judge_4b.json --side both --output-dir /tmp/halo-patch-judge-eval
```

This command runs inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU in about 6 minutes, or `478.2` seconds when `--arm-a-adapter` is also scored.
It uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False` downloads for public Hub repositories.

## Platforms used

- Halo 1.3.0: Unmodified `scripts/training/sft.py` at `b33183caa566f75af85d7d9d71b53f28ac91bd47` with `0` edits under `halo/` trained both the submitted multi-author rank-16 LoRA (`Arm B`, `225` steps, `434.2` seconds) and the matched single-author control (`Arm A`).
- OpenRouter: `1,464` logged chat-completion calls (`1,132` in `openrouter_synthesis_receipt.json` and `332` in `openrouter_synthesis_receipt_v2.json`), `5,615,632` prompt tokens, and `651,772` completion tokens totaling `USD 2.24` (`USD 2.2410`) across `qwen/qwen3-coder` and `deepseek/deepseek-v3.2` for training synthesis plus `meta-llama/llama-3.3-70b-instruct`, `mistralai/codestral-2508`, and `openai/gpt-4.1-mini` for held-out author evaluation.
- Local compute: Sealed offline Docker `pytest` sandboxes execution-graded all candidate patches and verified zero repository, task, and normalized-diff-hash leakage across splits.
- Modal: One NVIDIA `B200` container ran `Arm B` SFT, `Arm A` SFT, and 4-split paired evaluation across `1,427.82` B200 seconds at `USD 3.33` conservative compute cost; the Modal partner track is not nominated on this branch.
- Hugging Face: Hosts the LoRA checkpoint (`JasonKrijgsman/qwen3-4b-halo-patch-judge`), training dataset (`JasonKrijgsman/halo-qwen3-patch-judge-data`), evaluation suite (`JasonKrijgsman/halo-qwen3-patch-judge-eval`), and static Space writeup (`JasonKrijgsman/halo-qwen3-patch-judge-writeup`).

## What it builds on

Nothing outside Halo 1.3.0, `Qwen/Qwen3-4B-Instruct-2507` under Apache-2.0, OpenRouter model completions, local Gemma 4 candidate diffs, and permissively licensed Python repositories.

## Limits

Inputs truncate at `4,096` tokens, so multi-file diffs longer than `4,096` tokens are scored from their prefix.
The `heldout_author_llama70b` split has only `10` passing diffs out of `392` (`2.55%`), so its repository-cluster AUROC difference between `Arm B` and `Arm A` (`+0.0131` point, `+0.0137` bootstrap mean) carries a wide 95% confidence interval of `[-0.0453, +0.0703]`.

## Acknowledgment

- Rules read and accepted by: @JasonKrijgsman, 2026-12-06
