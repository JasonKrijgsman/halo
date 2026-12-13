# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category: `other`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-ministral-head-ce`

## What changed and why

In Halo 1.3.0, `Mistral3ForConditionalGeneration` composites lacked a Liger family entry and materialized full `[B*S, 131072]` `fp32` logits.
At `65,536` tokens per micro-step, that unchunked vocabulary projection allocated `164.85 GiB` on one `B200` GPU.
We registered `mistral3` in `halo/model_loading/liger/family_specs.py` and wired wrapper-level fused linear cross-entropy across the Liger loader.
The patch fuses `RMSNorm`, `SwiGLU`, and chunked `lm_head` cross-entropy on the text decoder while leaving vision modules unchanged.

## Result

We measured `base_commit` and `opt-ministral-head-ce` inside `halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side.
Headline `peak allocated GPU memory at 4k tokens, batch 16 (65,536 tokens per step)` moved from `164.85` to `80.97` `GiB` with identical `batch_digests` and `step1_loss`.

- `seq 1k, batch 1`: `5222.56` to `4852.27` tok/s (`0.929x`), peak VRAM `65.67` to `65.67` GiB.
- `seq 1k, batch 64`: `13897.7` to `16327.66` tok/s (`1.175x`), peak VRAM `164.85` to `80.97` GiB.
- `seq 2k, batch 1`: `10060.26` to `9311.63` tok/s (`0.926x`), peak VRAM `65.68` to `65.68` GiB.
- `seq 2k, batch 32`: `13597.24` to `15941.03` tok/s (`1.172x`), peak VRAM `164.85` to `80.97` GiB.
- `seq 4k, batch 1`: `11923.85` to `12802.11` tok/s (`1.074x`), peak VRAM `65.76` to `65.76` GiB.
- `seq 4k, batch 16`: `13547.06` to `15957.27` tok/s (`1.178x`), peak VRAM `164.85` to `80.97` GiB.

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml --use_liger_kernel=true --chat_template=jinja-templates/mistral4/mistral4-multiturn.jinja --force_chat_template=true --max_length=4096 --per_device_train_batch_size=16 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/ministral3_8b_bench
```

This command runs unmodified on both `base_commit` and `opt-ministral-head-ce` on one `B200` GPU in 4 minutes.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At batch 1 on 1k or 2k tokens, chunked Triton cross-entropy adds launch overhead and lowers tok/s by 7%. From 4k tokens upward and across all max-batch points, it raises throughput by 17.8% and saves 83.9 GiB.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
