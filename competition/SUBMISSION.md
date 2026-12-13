# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-inkling-tracecheck`

## What we built and why

Distributed traces often obey local syntax while violating multi-step safety invariants like fencing tokens or lease expiry.
We built `TraceCheck` in `competition/projects/tracecheck/build_tracecheck_dataset.py` with executable Python state machines across 10 disjoint protocols.
Training covers 480 traces across 6 protocols, and validation covers 120 traces across 2 disjoint protocols.
Testing holds out 300 traces on `etcd_mvcc_watch_stream` and `github_merge_queue_speculative_ci`.
We trained `thinkingmachines/Inkling-2-Mini` via `scripts/training/sft.py` with rank-16 LoRA on the looped decoder's attention projections.

## Result

We evaluated base `thinkingmachines/Inkling-2-Mini` and our Halo LoRA adapter across 3 locked seeds on 300 unseen examples.
Paired bootstrap confidence interval is `+47.89` to `+58.56` pp with two-sided `p < 0.0001`.

- Primary unseen split accuracy rose from `28.67%` on base to `81.89%` on trained, `+53.22` pp.
- Verdict macro-F1: `53.43%` on base vs `99.25%` on trained.
- Violated-invariant and root-step localization: `53.50%` on base vs `99.50%` on trained.
- Pre-fault committed-operation count exact match: `31.11%` on base vs `81.89%` on trained.
- General 128-item math/algebra/Python regression: `46.09%` on base vs `46.88%` on trained.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/configs/inkling2-mini-tracecheck-lora.yaml --report_to=none
```

Run 3-seed paired evaluation on base and trained checkpoints:

```bash
python competition/projects/tracecheck/evaluate.py --protocol competition/locks/tracecheck.json --side both --output-dir /tmp/halo-tracecheck-eval
```

## What it builds on

Base weights `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` trained with unmodified Halo 1.3.0.

## Limits

TraceCheck evaluates single-trace logs up to 2,048 tokens with four invariants per protocol. Multi-file packet captures above 16k tokens were not tested.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
