# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `other`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-inkling-softglu`

## What changed and why

Halo's `Inkling-2-Mini` looped-MoE decoder ran eager Python `SoftcappedSwiGLU`, `fp32` `RMSNorm`, and full `[B*S, 201024]` softcapped logits.
We wrote strided Triton forward and backward kernels in `halo/kernels/inkling_softglu.py` that read `chunk(2, dim=-1)` views without copies.
In `halo/models/families/inkling2.py`, we routed `RMSNorm` through CUDA `F.rms_norm` and fused `30.0` head softcapping into chunked Liger cross-entropy.
All `batch_digests`, `step1_loss`, `loss_band`, and `loss_mean` checks pass against `base_commit` on `inkling2-mini-sft-lora-1gpu`.

## Result

We measured `base_commit` and `opt-inkling-softglu` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side (`seed=42`, 8 steps, measured steps 6 to 8).
Both sides trained identical canonical pre-tokenized `HuggingFaceH4/ultrachat_200k` (`train_sft` split, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) rows built for `inkling2-mini-sft-lora-1gpu`.
Because only the `1024x1` point was measured with 3 repeats rather than the full 12-point `1k` to `32k` `sft-step-time` sweep, this entry uses `category: other` (`README.md` lists `other` workloads on `Inkling 2`).
Headline raw `median step throughput at 1k tokens, batch 1` moved from `1041.99` to `1078.79` `tokens per second per GPU` (`+3.53%`), while the reference kit's conservative noise-adjusted speedup (`noise_margin = 0.0473`, `within_noise = true`) floors at `1.000x`.

- `seq 1k, batch 1`: `1041.99` to `1078.79` tok/s raw median (`1.035x` raw, `1.000x` noise-adjusted), peak VRAM `53.58` to `53.58` GiB.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

This single-point `compare.py measure` command executes one cold launch emitting `REFERENCE_RESULT` and `batch_digests_sha256` on both `base_commit` and `opt-inkling-softglu` on one `B200` GPU in about 4 minutes; the 3-repeat interleaved comparison sits in `competition/artifacts/inkling2_mini_b200_softglu/b200_benchmark_summary.json`.

## Platforms used

- Halo 1.3.0: `scripts/training/sft.py`, `scripts/benchmarks/reference/compare.py`, Triton kernel runtime, and Liger linear cross-entropy inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU container for the 3-repeat interleaved `1024x1` benchmark and baseline capacity checks (`38.92` B200 GPU-minutes).
- Hugging Face Hub: model weights `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, dataset `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a`, and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1k tokens and batch 1, frozen `bfloat16` looped-MoE expert projections dominate step time, so raw median throughput rises 3.53% while conservative noise-adjusted speedup floors at `1.000x`.
Larger batch sizes and 2k to 32k sequence lengths were not completed with 3 repeats, and vocabulary-sharded tensor-parallel heads fall back to the stock forward.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
