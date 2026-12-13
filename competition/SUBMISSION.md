# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category: `other`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-ministral-head-ce`

## What changed and why

In Halo 1.3.0, `Mistral3ForConditionalGeneration` composites lacked a Liger family entry and materialized full `[B*S, 131072]` `fp32` logits during SFT.
At `65,536` tokens per micro-step, that unchunked vocabulary projection allocated `164.85 GiB` on one `B200` GPU.
We registered `mistral3` in `halo/model_loading/liger/family_specs.py` and wired wrapper-level fused linear cross-entropy across `halo/model_loading/liger/`.
The patch fuses `RMSNorm`, `SwiGLU`, and chunked `lm_head` cross-entropy on the text decoder while leaving vision modules unchanged.

## Result

We measured `base_commit` and `opt-ministral-head-ce` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU with 3 cold interleaved repeats per side (`seed=42`, 8 steps, measured steps 6 to 8).
Both sides trained identical canonical pre-tokenized `HuggingFaceH4/ultrachat_200k` (`train_sft` split, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) rows built via Halo's reference builder matching `examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml`.
Halo 1.3.0 ships no `Ministral-3-8B` reference row (`README.md` lists only `mistral-small-4-*` rows), so this 6-point `1k` to `4k` single-GPU study enters `category: other`.
Headline `peak allocated GPU memory at 4k tokens, batch 16` dropped from `164.85` to `80.97` `GiB` (`-83.88` `GiB`), while step throughput rose from `13,547.06` to `15,957.27` tok/s (`1.178x`) with passing `batch_digests`, `step1_loss`, `loss_band`, and `loss_mean` checks.

- `seq 1k, batch 1`: `5222.56` to `4852.27` tok/s (`0.929x`), peak VRAM `65.67` to `65.67` GiB.
- `seq 1k, batch 64`: `13897.70` to `16327.66` tok/s (`1.175x`), peak VRAM `164.85` to `80.97` GiB.
- `seq 2k, batch 1`: `10060.26` to `9311.63` tok/s (`0.926x`), peak VRAM `65.68` to `65.68` GiB.
- `seq 2k, batch 32`: `13597.24` to `15941.03` tok/s (`1.172x`), peak VRAM `164.85` to `80.97` GiB.
- `seq 4k, batch 1`: `11923.85` to `12802.11` tok/s (`1.074x`), peak VRAM `65.76` to `65.76` GiB.
- `seq 4k, batch 16`: `13547.06` to `15957.27` tok/s (`1.178x`), peak VRAM `164.85` to `80.97` GiB.

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml --use_liger_kernel=true --chat_template=jinja-templates/mistral4/mistral4-multiturn.jinja --force_chat_template=true --max_length=4096 --per_device_train_batch_size=16 --gradient_accumulation_steps=1 --max_steps=8 --train_sampling_strategy=sequential --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/ministral3_8b_bench
```

This single-run command executes unmodified on both `base_commit` and `opt-ministral-head-ce` on one `B200` GPU in about 4 minutes over `HuggingFaceH4/ultrachat_200k@train_sft`.

## Platforms used

- Halo 1.3.0: `scripts/training/sft.py`, Liger kernel integration, and reference SFT data builder inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU containers for interleaved `base_commit` and `opt-ministral-head-ce` benchmarking across the 6 operating points (`38.42` B200 GPU-minutes for the final 6-point benchmark run; `68.97` B200 GPU-minutes across all setup and capacity runs).
- Hugging Face Hub: model weights `mistralai/Ministral-3-8B-Instruct-2512-BF16`, dataset `HuggingFaceH4/ultrachat_200k` at `8049631c405ae6576f93f445c6b8166f76f5505a`, and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, Triton, and Liger Kernel already shipped in the container image.

## Limits

At batch 1 on 1k or 2k tokens, chunked Triton cross-entropy adds kernel launch overhead and lowers throughput by about 7% (`0.929x` and `0.926x`).
At 4k batch 1 (`1.074x`) and across all high-batch points (`1024x64`, `2048x32`, and `4096x16`), it raises throughput by 17.2% to 17.8% and saves 83.88 GiB of peak allocated VRAM; sequence lengths of 8k to 32k were not benchmarked.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
