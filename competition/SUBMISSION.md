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
Materializing `[B*S, 262144]` `fp32` logits before and after tanh softcapping allocates multi-gigabyte vocabulary buffers during SFT.
We added `apply_gemma4_patches` in `halo/models/families/gemma4.py` and wired it into `halo/model_loading/finalization.py`.
Routing training forwards through chunked `LigerFusedLinearCrossEntropyFunction` with `softcap=30.0` eliminates the `[B*S, 262144]` logits tensor while preserving `batch_digests` and `step1_loss` parity.

## Result

We measured `base_commit` and `opt-gemma-head-softcap` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side (`seed=42`, 8 steps, measured steps 6 to 8).
Both sides trained identical canonical pre-tokenized `HuggingFaceH4/ultrachat_200k` (`train_sft` split, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) rows built via Halo's reference builder matching `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`.
Halo 1.3.0 defines Gemma 4 SFT reference rows only for 2-GPU and 8-GPU full fine-tuning (`gemma4-26b-a4b-sft-ep2` and `ep8`), so this single-GPU `1x B200` `EP=1` LoRA memory measurement enters `category: other`.
Headline `peak allocated GPU memory at 1k tokens, batch 1` dropped by 1.63 GiB from unrounded peak allocations (50.34 to 48.70 GiB displayed, from `50.3350` to `48.7049` GiB) with passing `batch_digests`, `step1_loss`, `loss_band`, and `loss_mean` checks.

- `seq 1k, batch 1` peak allocated VRAM: `50.34` GiB on base vs `48.70` GiB on head, a reduction of 1.63 GiB from unrounded peak allocations (50.34 to 48.70 GiB displayed).
- `seq 1k, batch 1` median step throughput: `6354.39` tok/s on base vs `5476.97` tok/s on head (`0.862x`, a 13.8% batch-1 slowdown from Triton chunking launch overhead).

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=1 scripts/training/sft.py examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml --expert_parallel_size=1 --use_grouped_gemm=true --ep_lazy_loading=true --fp32_experts=false --use_peft=true --lora_r=16 --lora_alpha=32 --packing=false --max_length=1024 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/gemma4_26b_bench
```

This single-run command executes unmodified on both `base_commit` and `opt-gemma-head-softcap` on one `B200` GPU in about 4 minutes over `HuggingFaceH4/ultrachat_200k@train_sft`.

## Platforms used

- Halo 1.3.0: `scripts/training/sft.py`, `EP=1` grouped-GEMM lazy MoE loader, Liger fused linear cross-entropy, and reference SFT data builder inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU container for the 3-repeat interleaved `1024x1` benchmark and exploratory capacity probes (`26.58` B200 GPU-minutes).
- Hugging Face Hub: model weights `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, dataset `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a`, and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1,024 tokens and batch 1, chunked Triton cross-entropy lowers median throughput from `6354.39` to `5476.97` tok/s (`0.862x`) because small-token chunk launches cost more than materializing one `1024 x 262144` logits slice.
Exploratory power-of-two capacity counts recorded in `b200_benchmark_summary.json` did not retain per-probe launch logs, so they are excluded from `result.points` and headline claims, and 3-repeat throughput sweeps at 2k to 32k tokens were not measured.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
