# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `other`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-nemotron-mamba-scan`

## What changed and why

`Nemotron-3.5-Lightning-30B-A3B` executes 23 hybrid Mamba2 SSD `linear_attention` layers on every training step.
In Halo 1.3.0, `_mamba_chunk_scan_combined` ran four `fp32` 5D and 6D `torch.einsum` calls plus a `repeat` and `cumsum` `segsum` allocation.
In `halo/models/families/nemotron_h.py`, we updated `segsum` by replacing repeated cumulative-sum construction with a linear-time prefix-sum calculation followed by broadcast pairwise subtraction under a cached causal mask.
We reformulated all four SSD chunk contractions as Tensor-Core `torch.matmul` calls in compute dtype while keeping `fp32` inter-chunk state recurrence and decay scaling.

## Result

We measured `base_commit` and `opt-nemotron-mamba-scan` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side (`seed=42`, 8 steps, measured steps 6 to 8).
Both sides trained identical canonical pre-tokenized `HuggingFaceH4/ultrachat_200k` (`train_sft` split, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) rows built via Halo's reference builder matching `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`.
Halo 1.3.0 defines Nemotron-3.5-Lightning SFT reference rows only on 8-GPU `EP=8` nodes (`nemotron-3.5-lightning-sft-ep8` and `sft-lora-ep8`), so this single-GPU `1x B200` `EP=1` LoRA measurement enters `category: other`.
Headline raw `median step throughput at 1k tokens, batch 1` moved from `4449.23` to `4649.03` `tokens per second per GPU` (`+4.49%`), while conservative noise-adjusted speedup (`noise_margin = 0.0637`, `within_noise = true`) floors at `1.000x`.
Numerical checks showed exact batch-digest and step-1 loss agreement, with multi-step loss-band and mean-loss checks passing within reference tolerances (`step1_loss = 1.4488975`, `loss_mean` `1.06146` base vs `1.06047` head within `0.00539`).

- `seq 1k, batch 1`: `4449.23` to `4649.03` tok/s raw median (`1.045x` raw, `1.000x` noise-adjusted), peak VRAM `59.57` to `59.57` GiB.

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=1 scripts/training/sft.py examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml --expert_parallel_size=1 --moe_balancing=none --lora_r=16 --lora_alpha=32 --packing=false --max_length=1024 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/nemotron_30b_bench
```

This single-run command executes unmodified on both `base_commit` and `opt-nemotron-mamba-scan` on one `B200` GPU in about 4 minutes over `HuggingFaceH4/ultrachat_200k@train_sft`.

## Platforms used

- Halo 1.3.0: `scripts/training/sft.py`, `EP=1` grouped-GEMM lazy MoE loader, and reference SFT data builder inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU container for the 3-repeat interleaved `1024x1` benchmark and baseline capacity checks (`26.67` B200 GPU-minutes).
- Hugging Face Hub: model weights `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, dataset `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a`, and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1k tokens (only 4 Mamba2 chunks of 256) and batch 1, raw median throughput rises 4.49% while conservative noise-adjusted speedup floors at `1.000x`, and larger batch sizes or 2k to 32k lengths were not completed with 3 repeats.
Environments that load external `mamba_ssm` CUDA extensions bypass the PyTorch `_mamba_chunk_scan_combined` path.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
