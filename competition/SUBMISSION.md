# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: `baseten`
- Team lead: @JasonKrijgsman
- Branch of the public fork that holds the final code: `ft-gptoss-specclarify`

## What changed and why

Infrastructure change tickets written in prose can omit required parameters or violate cross-parameter invariants.
On `300` tickets from two unseen infrastructure domains (`envoy_circuit_breaker` and `clickhouse_mergetree`), unmodified `openai/gpt-oss-20b` scores `788/900` (`87.56%`) pooled joint exact triage across three seeds and localizes only `122/180` (`67.78%`) contradictory parameter pairs.

We built an algebraic invariant sampler across `10` disjoint infrastructure domains (`6` train, `2` dev, `2` unseen test) covering actionable, single-omission, and minimal-pair contradictory configurations.
We rendered natural-language SRE and pull-request tickets through Baseten Model APIs using `deepseek-ai/DeepSeek-V4.1-Flash` and `openai/gpt-oss-120b`, retaining only prose that passed deterministic integer-inclusion and omitted-parameter non-leakage checks.
Across all `1,020` sampled items, `868/1,020` (`85.1%`) passed the deterministic prose audit, yielding `518/600` Baseten prose items plus `82/600` template fallbacks in `train` and `239/300` Baseten prose items plus `61/300` template fallbacks in `test_unseen_domains`.
We trained a rank-16 attention LoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`) with `reset_sinks: false` and `gpt-oss-multiturn.jinja` for `2` epochs of `76` steps at seed `20261212` via unmodified Halo `scripts/training/sft.py`.
We also trained a matched `600`-row deterministic template-control LoRA without Baseten prose on the same `6` training domains.

## Result

We evaluated unmodified base, the deterministic template-control LoRA, and the submitted Baseten-synthesized LoRA on one NVIDIA `B200` GPU at `batch_size=16`, `max_length=2048`, and `max_new_tokens=192`.
Each arm ran across three locked seeds (`20261212`, `20261213`, `20261214`) at `temperature=0.2` and `top_p=0.95` on the `300` unseen-domain tickets, comprising `120` `actionable`, `120` `needs_clarification`, and `60` `contradictory` items per seed for `900` pooled evaluations.

- Unseen-domain joint exact triage accuracy rose from `788/900` (`87.56%`) on base to `897/900` (`99.67%`) on the submitted adapter, a gain of `+12.11` percentage points with `2,000`-draw task-level paired bootstrap 95% CI `[+8.56, +15.89]` percentage points with `0/2,000` nonpositive bootstrap differences (`two-sided add-one p < 0.001`).
- Per-seed exact counts moved from `262/300` (`87.33%`), `263/300` (`87.67%`), and `263/300` (`87.67%`) on base, corresponding to `38`, `37`, and `37` errors, to `299/300` (`99.67%`) with `1` error on every seed for the submitted adapter.
- Contradictory minimal-pair localization rose `+32.22` percentage points from `122/180` (`67.78%`) to `180/180` (`100.00%`), missing-parameter localization rose from `331/360` (`91.94%`) to `360/360` (`100.00%`), and actionable full integer config extraction rose from `335/360` (`93.06%`) to `357/360` (`99.17%`).
- The deterministic template-control LoRA scored 297/300 on each seed, with nine pooled errors across three seeds: six actionable-configuration errors and three contradictory-pair errors (`891/900`, `99.00%`). Compared with that control, the submitted Baseten-synthesized adapter scored `299/300` (`99.67%`) with `1` actionable-configuration error on every seed, an absolute difference of `+2` correct items out of `300` or `+0.67` percentage points. Resampling the `300` tasks after averaging the three seeds per task gives a paired bootstrap 95% CI of `[-0.67, +2.00]` percentage points (`p = 0.429`), so both trained recipes sit near the `300`-item ceiling and the `+2`-item difference is within task-level sampling noise.
- On `test_general_regression_128` at greedy decoding, base scored `26/128` (`20.31%`), the template-control LoRA scored `23/128` (`17.97%`), and the submitted adapter scored `25/128` (`19.53%`), a difference of `-0.78` percentage points versus base.

| Model arm | Train rows | Pooled joint exact (`900` evals) | Per-seed counts (`of 300`) | Actionable (`of 360`) | Missing parameter (`of 360`) | Conflict pair (`of 180`) | Status Macro-F1 | General 128 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Base `openai/gpt-oss-20b` | `0` | `788/900` (`87.56%`) | `262, 263, 263` | `335/360` (`93.06%`) | `331/360` (`91.94%`) | `122/180` (`67.78%`) | `93.37%` | `20.31%` |
| Template-control LoRA | `600` | `891/900` (`99.00%`) | `297, 297, 297` | `354/360` (`98.33%`) | `360/360` (`100.00%`) | `177/180` (`98.33%`) | `99.44%` | `17.97%` |
| Submitted Baseten LoRA | `600` | `897/900` (`99.67%`) | `299, 299, 299` | `357/360` (`99.17%`) | `360/360` (`100.00%`) | `180/180` (`100.00%`) | `99.72%` | `19.53%` |

## How to reproduce

```bash
python competition/projects/specclarify/evaluate.py --protocol competition/locks/specclarify.json --side both --output-dir /tmp/halo-specclarify-eval
```

This command runs inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU in about 8 minutes, or `475.2` seconds when `--template-control-adapter` is also scored.
It uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False` downloads for public Hub repositories.

## Platforms used

- Halo 1.3.0: Unmodified `scripts/training/sft.py` at `b33183caa566f75af85d7d9d71b53f28ac91bd47` with `0` edits under `halo/` trained both the submitted attention LoRA (`76` steps, `145.6` seconds, `reset_sinks: false`) and the matched `600`-row deterministic template-control LoRA.
- Baseten Model APIs: Executed `922` chat-completion requests via `https://inference.baseten.co/v1/chat/completions` totaling `220,674` prompt tokens, `527,947` completion tokens, and `USD 0.68` (`USD 0.67501` in `specclarify_build_receipt.json`) with zero Dedicated Inference usage across `deepseek-ai/DeepSeek-V4.1-Flash` (`729` verified tickets across splits) and `openai/gpt-oss-120b` (`139` verified tickets across splits).
- Modal: One NVIDIA `B200` container ran both SFT jobs and 3-seed paired evaluation across `879.05` B200 seconds at `USD 2.05` conservative compute cost; the Modal partner track is not nominated on this branch.
- Hugging Face: Hosts the LoRA checkpoint (`JasonKrijgsman/gpt-oss-20b-halo-specclarify`), training dataset (`JasonKrijgsman/halo-gptoss-specclarify-data`), evaluation suite (`JasonKrijgsman/halo-gptoss-specclarify-eval`), and static Space writeup (`JasonKrijgsman/halo-gptoss-specclarify-writeup`).

## What it builds on

Nothing outside Halo 1.3.0, `openai/gpt-oss-20b`, and Baseten Model APIs completions from `deepseek-ai/DeepSeek-V4.1-Flash` and `openai/gpt-oss-120b`.

## Limits

Evaluation covers single-turn English infrastructure specification schemas with integer algebraic invariants up to `2,048` context tokens.
Per-item prediction logs were not saved separately from `specclarify_eval_summary.json`, so individual failed ticket IDs are not listed.
While the submitted adapter's `360/360` missing-parameter and `180/180` contradictory totals establish one actionable-configuration error on each `299/300` seed, the template-control LoRA's pooled totals (`354/360` actionable, `360/360` missing-parameter, and `177/180` contradictory across three `297/300` seeds) do not uniquely determine its per-seed regime allocation, and the `2`-item difference over template control is not statistically significant (`p = 0.429`).

## Acknowledgment

- Rules read and accepted by: @JasonKrijgsman, 2026-12-06
