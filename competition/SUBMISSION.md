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
In Halo 1.3.0, `_mamba_chunk_scan_combined` ran four `fp32` 5D and 6D `torch.einsum` calls plus a `repeat` `cumsum` `segsum` allocation.
In `halo/models/families/nemotron_h.py`, we replaced `segsum` with an `O(L)` prefix-sum broadcast difference under a cached causal mask.
We reformulated all four SSD chunk contractions as Tensor-Core `torch.matmul` calls in compute dtype while keeping `fp32` state recurrence.

## Result

We measured `base_commit` and `opt-nemotron-mamba-scan` inside `halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side.
Headline `median step throughput at 1k tokens, batch 1 on Nemotron-3.5-Lightning EP=1 LoRA SFT` moved from `4449.23` to `4649.03` `tokens per second per GPU` with identical `batch_digests` and `step1_loss`.

- `seq 1k, batch 1`: `4449.23` to `4649.03` tok/s (`1.045x`), peak VRAM `59.57` to `59.57` GiB.

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=1 scripts/training/sft.py examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml --expert_parallel_size=1 --moe_balancing=none --lora_r=16 --lora_alpha=32 --packing=false --max_length=1024 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/nemotron_30b_bench
```

This command runs unmodified on both `base_commit` and `opt-nemotron-mamba-scan` on one `B200` GPU in 4 minutes.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At 1k tokens (only 4 Mamba2 chunks of 256) and batch 1, raw median throughput rises 4.49% while conservative noise-floored speedup is 1.000x. Runs using external mamba_ssm CUDA extensions bypass the PyTorch fallback scan.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
