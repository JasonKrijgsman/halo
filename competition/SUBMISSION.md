# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `data-processing`
- Reference row: `qwen3-4b-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-hf-text-bake`

## What changed and why

Halo's text baker tokenized raw text one row at a time in Python across 100,000 rows.
It also built unused `attention_mask` lists during packed bakes and ran a second 16-worker filter pass.
`build_text_batch_processor` in `halo/data/pipeline/text_rows.py` clones the fast Rust `Tokenizer` without mutating caller truncation or padding state.
It encodes 1,000-row Arrow slices in one `encode_batch_fast` call, appends `eos_token_id`, and drops empty rows immediately.
`tokenize_dataset` in `halo/data/preprocessed/tokenization.py` emits `int32` lists directly, omits `attention_mask` when packing is enabled, skips the redundant second filter pass, and disables inner Rayon thread contention inside multi-worker forks.
Token IDs, packed row boundaries, and `batch_digests` match `base_commit` bit for bit.

## Result

We ran `compare.py run qwen3-4b-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` node with 16 pinned CPUs (`CPUs 0-15`).
The benchmark used `HuggingFaceFW/fineweb-edu` (`sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, `100,000` rows, `max_length=4096`, `seed=null`, 1 discarded warm-up launch, and 3 cold interleaved repeats per side).

- `whole sample`: `3551.4` rows/s on base vs `4971.2` rows/s on head (`1.3998x`, `+39.98%`).
- Median cold launch wall time dropped from `45.3` s to `37.2` s with `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` passing on every repeat.
- Companion row `qwen3-4b-tokenization-cpu16` in the same job rose from `3,885,545.9` to `5,410,182.6` text-tokens/s (`1.3924x`, `+39.24%`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Per `README.md`, `run.command` uses `compare.py measure` to execute one cold single-invocation pass emitting `REFERENCE_RESULT` and `batch_digests_sha256` on 16 pinned CPUs of a `B200` node in under 2 minutes; to run the complete 1-warmup plus 3-interleaved-repeat A/B comparison across both commits, run `python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47`.

## Platforms used

- Halo 1.3.0: `scripts/before_training/prepare_dataset.py` and `scripts/benchmarks/reference/compare.py` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` container node with 16 pinned CPUs (`CPUs 0-15`) running the official `compare.py run` A/B protocol across `qwen3-4b-data-processing-cpu16` and `qwen3-4b-tokenization-cpu16` (`14.27` B200-node minutes; `14.37` minutes including one 6-second path check).
- Hugging Face Hub: tokenizer files of `Qwen/Qwen3-4B-Instruct-2507`, `HuggingFaceFW/fineweb-edu` (`sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`), and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0 and the Hugging Face `datasets`, `transformers`, and `tokenizers` libraries shipped in the image.

## Limits

This fast path targets `--mode text` with Rust-backed fast tokenizers (`PreTrainedTokenizerFast`).
Chat SFT rendering (`--mode sft`), Python-only slow tokenizers, and `GigatokenTokenizerProxy` retain their per-row path for exact behavioral compatibility.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
