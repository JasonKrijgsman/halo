# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-meta-chartproof`

## What changed and why

`ChartProof: Visual Grounding, Task Saturation and Specialization Trade-offs on Muse-Glimmer-30B` studies fine-tuning a high-capacity multimodal model on a narrow structured visual task without general replay data.
Across 300 unseen-domain `336x224` PNG telemetry charts, base `meta-models/Muse-Glimmer-30B` already scored `99.67%` (`299/300`) and moved to `100.00%` (`300/300`, `p = 0.7270`), a statistically null task change.
At the same time, 128-item general text math, algebra, and Python accuracy regressed from `100.00%` (`128/128`) to `35.16%` (`45/128`), a `64.84` percentage-point drop.
We built `ChartProof` in `competition/projects/chartproof/build_chartproof_dataset.py` with 900 rendered PNG charts and zero prompt y-values across 480 training charts in 6 domains, 120 validation charts in 2 domains, and 300 test charts in `triton_autotune_reg_spill` and `bwrap_sandbox_rss_headroom`.
We trained rank-16 decoder LoRA via unmodified Halo 1.3.0 `scripts/training/sft.py` with zero edits to `halo/`, and ran a white-image control (`100.00%` down to `4.33%`) testing visual-input dependence.

## Result

We evaluated base `meta-models/Muse-Glimmer-30B` and our Halo LoRA adapter on one `B200` GPU across 3 locked seeds (`20261212, 20261213, 20261214`) on 300 unseen PNG charts and 128 general text regression items.
The 2,000-draw item-level paired bootstrap over the 300 test charts produced a 95% confidence interval of `+0.00` to `+1.00` percentage points and two-sided `p = 0.7270` from one discordant chart out of 300.

- Unseen chart accuracy on 300 items, 3-seed mean: `99.67%` (`299/300`) on base vs `100.00%` (`300/300`) on trained (`+0.33` percentage points, `p = 0.7270`, saturated null result).
- General 128-item math, algebra, and Python evaluation: `100.00%` (`128/128`) on base vs `35.16%` (`45/128`) on trained (`-64.84` percentage points specialization regression).
- SLA verdict Macro-F1: `99.83%` on base vs `100.00%` on trained.
- Breaching-series and first-step visual localization: `99.50%` on base vs `100.00%` on trained.
- Peak y-axis band visual classification: `99.67%` on base vs `100.00%` on trained.
- Blank-image visual-grounding control on the trained model with white `336x224` images: `4.33%` vs `100.00%` on real charts (`-95.67` percentage points); this confirms visual-input dependence through the vision tower rather than fine-tuning uplift over the `99.67%` base model.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/configs/muse-glimmer-30b-chartproof-lora.yaml --report_to=none
```

Run three-seed paired evaluation and the blank-image control on one `B200` GPU in approximately 36 minutes, based on the measured evaluator wall time of 2,134.47 seconds; the script uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False`:

```bash
python competition/projects/chartproof/evaluate.py --protocol competition/locks/chartproof.json --side both --output-dir /tmp/halo-chartproof-eval
```

## Platforms used

- Halo 1.3.0: unmodified `scripts/training/sft.py` for 60-step, 2.0-epoch multimodal VLM rank-16 decoder LoRA SFT inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU containers for 60-step VLM LoRA SFT (`379.0` s trainer wall time) and 3-seed paired chart, blank-image ablation, and 128-item general evaluation (`2,134.47` s evaluator wall time; `49.59` B200 GPU-minutes including one initial `save_strategy=no` configuration run).
- Hugging Face Hub: storage for base weights `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`, LoRA adapter `JasonKrijgsman/muse-glimmer-30b-halo-chartproof`, PNG chart datasets, and writeup Space.

## What it builds on

Base weights `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7` trained with unmodified Halo 1.3.0.

## Limits

Base `Muse-Glimmer-30B` already saturates the 4-band chart benchmark at `99.67%`, so the `+0.33` percentage-point move to `100.00%` is within noise at `p = 0.7270`.
Training exclusively on strict JSON chart labels without general text replay causes a `64.84` percentage-point drop from `100.00%` to `35.16%` on free-form general text problems, and the blank-image control shows visual dependence rather than post-training gains in visual perception.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
