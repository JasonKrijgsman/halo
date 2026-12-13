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
On `base_commit`, `use_liger_kernel: false` materialized full `fp32` vocabulary logits and capped `1k`-token batches at `32` (`165.88 GiB`).
We added `apply_muse_glimmer_patches` in `halo/models/families/muse_glimmer.py` and invoked it during `halo/model_loading/model_preparation.py`.
It fuses scaled softcapped chunked cross-entropy and routes weighted decoder norms through `LigerRMSNormFunction` with `offset=1.0`.

## Result

We measured `base_commit` and `opt-meta-glimmer-head` inside `halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side.
Headline `step throughput at 1k tokens, batch 32 (base maximum fitting batch)` moved from `4169.38` to `5319.58` `tokens per second per GPU` with identical `batch_digests` and `step1_loss`.

- `seq 1k, batch 1`: `3083.6` to `3546.41` tok/s (`1.150x`), peak VRAM `61.01` to `58.87` GiB.
- `seq 1k, batch 32`: `4169.38` to `5319.58` tok/s (`1.276x`), peak VRAM `165.88` to `95.91` GiB.
- Maximum fitting batch size on one `B200` doubled across lengths: `1k` `32` to `64`, `2k` `16` to `32`, `4k` `8` to `16`, `8k` `4` to `8`, `16k` `2` to `4`, `32k` `1` to `2`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x32
```

This command runs unmodified on both `base_commit` and `opt-meta-glimmer-head` on one `B200` GPU in 4 minutes.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

Activates on training forwards where labels are provided without explicit full-sequence logit return requests. Generation calls without labels retain the stock logits forward.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
