# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: `other`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-gemma-head-softcap`

## What changed and why

`Gemma-4-26B-A4B` uses a `262,144`-token vocabulary with `final_logit_softcapping=30.0`, which Halo's stock Liger patcher skipped on `Gemma4ForConditionalGeneration`.
Materializing `[B*S, 262144]` `fp32` logits before and after tanh softcapping capped `1k`-token batches at `32` and `4k`-token batches at `8` on one `B200`.
We added `apply_gemma4_patches` in `halo/models/families/gemma4.py` and wired it into `halo/model_loading/finalization.py`.
Chunked `LigerFusedLinearCrossEntropyFunction` eliminates the `[B*S, 262144]` logits tensor and doubles maximum fitting batch across `1k` to `32k`.

## Result

We measured `base_commit` and `opt-gemma-head-softcap` inside `halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side.
Headline `peak allocated GPU memory at 1k tokens, batch 1 (and 2.0x maximum fitting batch across 1k to 32k)` moved from `50.34` to `48.7` `GiB` with identical `batch_digests` and `step1_loss`.

- `seq 1k, batch 1`: `6354.39` to `5476.97` tok/s (`0.862x`), peak VRAM `50.34` to `48.7` GiB.
- Maximum fitting batch size on one `B200` doubled across lengths: `1k` `32` to `64`, `2k` `16` to `32`, `4k` `8` to `16`, `8k` `4` to `8`, `16k` `2` to `4`, `32k` `1` to `2`.

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=1 scripts/training/sft.py examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml --expert_parallel_size=1 --use_grouped_gemm=true --ep_lazy_loading=true --fp32_experts=false --use_peft=true --lora_r=16 --lora_alpha=32 --packing=false --max_length=4096 --per_device_train_batch_size=8 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/gemma4_26b_bench
```

This command runs unmodified on both `base_commit` and `opt-gemma-head-softcap` on one `B200` GPU in 4 minutes.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1,024 tokens and batch 1, chunked Triton cross-entropy lowers tok/s from 6,354.4 to 5,477.0 (0.862x) due to launch overhead. Across 1k to 32k maximum-batch runs, it doubles feasible batch size on one B200 GPU.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
