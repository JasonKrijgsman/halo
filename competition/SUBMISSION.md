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
We wrote strided Triton forward and backward kernels in `halo/kernels/inkling_softglu.py` reading `chunk(2, dim=-1)` views without copies.
In `halo/models/families/inkling2.py`, we routed `RMSNorm` through CUDA `F.rms_norm` and fused `30.0` head softcapping into chunked Liger CE.
All `batch_digests` and `step1_loss` checks match `base_commit` on `inkling2-mini-sft-lora-1gpu`.

## Result

We measured `base_commit` and `opt-inkling-softglu` inside `halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side.
Headline `median step throughput at 1k tokens, batch 1 on inkling2-mini-sft-lora-1gpu` moved from `1041.99` to `1078.79` `tokens per second per GPU` with identical `batch_digests` and `step1_loss`.

- `seq 1k, batch 1`: `1041.99` to `1078.79` tok/s (`1.035x`), peak VRAM `53.58` to `53.58` GiB.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

This command runs unmodified on both `base_commit` and `opt-inkling-softglu` on one `B200` GPU in 4 minutes.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1k tokens and batch 1, raw median throughput rises 3.53% while conservative noise-adjusted speedup floors at 1.000x. Vocabulary-sharded tensor-parallel heads fall back to the stock forward.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
