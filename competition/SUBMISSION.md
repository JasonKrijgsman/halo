# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: `baseten`
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-gptoss-specclarify`

## What changed and why

Infrastructure change tickets written in prose often omit required parameters or violate cross-parameter invariants.
On unseen infrastructure schemas, base `openai/gpt-oss-20b` misses `32.22%` of contradictory parameter pairs (`67.78%` accuracy).

We built an algebraic invariant sampler across 10 disjoint infrastructure domains: 6 train, 2 dev, and 2 unseen test.
We rendered realistic SRE tickets via Baseten Model APIs (`openai/gpt-oss-120b`, `deepseek-ai/DeepSeek-V4.1-Flash`) with deterministic value-and-omission checks.
We then trained a rank-16 attention LoRA with `reset_sinks: false` on `openai/gpt-oss-20b` using unmodified Halo `scripts/training/sft.py`.

## Result

We evaluated base, Baseten SpecClarify LoRA, and a template-control LoRA across 3 seeds: `20261212`, `20261213`, and `20261214`.
All 300 test tickets come from 2 unseen domains: `envoy_circuit_breaker` and `clickhouse_mergetree`.

- Unseen-domain joint exact triage accuracy rose from `87.56%` on base to `99.67%` across 3 seeds (`p<0.0001`).
- Per-seed base scores were `87.33%`, `87.67%`, and `87.67%`, while trained scored `99.67%` on every seed.
- Contradictory minimal-pair localization jumped `+32.22` percentage points from `67.78%` to `100.00%`.
- Missing-parameter localization rose from `91.94%` to `100.00%`, and actionable integer config extraction rose from `93.06%` to `99.17%`.
- Baseten natural-language synthesis cut remaining unseen-domain errors by 3x vs deterministic template synthesis: `99.67%` vs `99.00%`.

## How to reproduce

```bash
python competition/projects/specclarify/evaluate.py --protocol competition/locks/specclarify.json --side both --output-dir /tmp/halo-specclarify-eval
```

This command runs keyless (`token=False`) inside `halo:blackwell-1.3.0` on one `B200` GPU in 8 minutes.

## What it builds on

Nothing outside Halo 1.3.0, `openai/gpt-oss-20b`, and Baseten Model APIs: `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash`.

## Limits

Evaluation covers single-turn English infrastructure specification schemas with integer algebraic invariants up to 2,048 tokens.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
