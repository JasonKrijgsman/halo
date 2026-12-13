# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-meta-chartproof`

## What we built and why

Observability alerts often attach rendered PNG charts without raw series numbers, requiring visual SLA breach localization.
We built `ChartProof` in `competition/projects/chartproof/build_chartproof_dataset.py` with 900 `336x224` PNG charts and zero prompt y-values.
Training spans 480 charts across 6 domains, and validation spans 120 charts across 2 disjoint domains.
Testing holds out 300 charts in `triton_autotune_reg_spill` and `bwrap_sandbox_rss_headroom`.
We trained `meta-models/Muse-Glimmer-30B` via Halo VLM SFT and verified visual grounding with a blank-image control.

## Result

We evaluated base `meta-models/Muse-Glimmer-30B` and our Halo LoRA adapter across 3 locked seeds on 300 unseen examples.
Paired bootstrap confidence interval is `+0.00` to `+1.00` pp with two-sided `p = 0.7270`.

- Primary unseen split accuracy rose from `99.67%` on base to `100.00%` on trained, `+0.33` pp.
- SLA verdict macro-F1: `99.83%` on base vs `100.00%` on trained.
- Breaching-series and first-step visual localization: `99.50%` on base vs `100.00%` on trained.
- Peak y-axis band visual classification: `99.67%` on base vs `100.00%` on trained.
- General 128-item math/algebra/Python regression: `100.00%` on base vs `35.16%` on trained.
- Causal blank-image ablation dropped trained accuracy from `100.00%` to `4.33%`, proving genuine visual chart perception.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/configs/muse-glimmer-30b-chartproof-lora.yaml --report_to=none
```

Run 3-seed paired evaluation on base and trained checkpoints:

```bash
python competition/projects/chartproof/evaluate.py --protocol competition/locks/chartproof.json --side both --output-dir /tmp/halo-chartproof-eval
```

## What it builds on

Base weights `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7` trained with unmodified Halo 1.3.0.

## Limits

Base Muse-Glimmer-30B hits a 99.67% ceiling on 4-band charts (+0.33 pp to 100.00%, p = 0.7270). Strict JSON output tuning lowers 96-token free-form text math regression from 100.00% to 35.16%.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
