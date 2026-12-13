# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `other`
- Reference row: `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-meta-glimmer-head`

## What changed and why

`Muse-Glimmer-30B` projects into `202,048` vocabulary tokens with `0.196116` output scaling, `20.0` tanh softcapping, and 208 sandwich norms.
On `base_commit`, `use_liger_kernel: false` materialized full `fp32` vocabulary logits and allocated `165.88 GiB` at `1k` tokens and batch `32`.
We added `apply_muse_glimmer_patches` in `halo/models/families/muse_glimmer.py` and invoked it during `halo/model_loading/model_preparation.py`.
It fuses output-scaled softcapped chunked cross-entropy and routes weighted decoder norms through `LigerRMSNormFunction` with `offset=1.0`.

## Result

We measured `base_commit` and `opt-meta-glimmer-head` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side (`seed=42`, 8 steps, measured steps 6 to 8).
Both sides trained identical canonical pre-tokenized `HuggingFaceH4/ultrachat_200k` (`train_sft` split, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) rows built for `muse-glimmer-30b-sft-lora-1gpu`.
Because only the `1024x1` and `1024x32` operating points were measured with 3 repeats rather than the full 12-point `1k` to `32k` `sft-step-time` sweep, this entry uses `category: other` (`README.md` lists `other` workloads on `Muse Glimmer 30B`).
Headline `step throughput at 1k tokens, batch 32` rose from `4169.38` to `5319.58` `tokens per second per GPU` (`1.276x`), while peak allocated VRAM fell by 69.98 GiB from unrounded peak allocations (165.88 to 95.91 GiB displayed, from `165.8847` to `95.9086` GiB) with passing `batch_digests`, `step1_loss`, `loss_band`, and `loss_mean` checks.

- `seq 1k, batch 1`: `3083.60` to `3546.41` tok/s (`1.150x`), peak VRAM `61.01` to `58.87` GiB.
- `seq 1k, batch 32`: `4169.38` to `5319.58` tok/s (`1.276x`), peak VRAM `165.88` to `95.91` GiB.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x32
```

This single-point `compare.py measure` command runs one launch and prints `REFERENCE_RESULT` with `batch_digests_sha256` on both `base_commit` and `opt-meta-glimmer-head` on one `B200` GPU in about 4 minutes; the 3-repeat interleaved comparison is stored in `competition/artifacts/muse_glimmer_30b_b200_head/b200_benchmark_summary.json`.

## Platforms used

- Halo 1.3.0: `scripts/training/sft.py`, `scripts/benchmarks/reference/compare.py`, and Liger kernel integration inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU container for the 3-repeat interleaved `1024x1` and `1024x32` benchmarks and exploratory capacity checks (`38.92` B200 GPU-minutes).
- Hugging Face Hub: model weights `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`, dataset `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a`, and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

The fused head activates on training forwards with labels where full-sequence logits are not explicitly requested; generation calls without labels retain the stock logits forward.
Only the `1024x1` and `1024x32` points carry 3-repeat interleaved launch logs; exploratory power-of-two capacity counts in `b200_benchmark_summary.json` lacked saved per-probe logs and are excluded from `result.points`, and `2k` to `32k` step-time points were not measured.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
