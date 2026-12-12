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
`tokenize_dataset` in `halo/data/preprocessed/tokenization.py` emits `int32` lists directly and omits `attention_mask` when packing is enabled.
It skips the redundant second filter pass and disables inner Rayon thread contention inside multi-worker forks.
Token IDs, packed row boundaries, and `batch_digests` match `base_commit` bit for bit.

## Result

We ran `compare.py run qwen3-4b-data-processing-cpu16` inside `halo:blackwell-1.3.0` on one `B200` node with 16 pinned CPUs.
The benchmark used `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `100,000` rows, `max_length=4096`, `seed=null`, `1` warm-up, `3` cold interleaved repeats).

- `whole sample`: `3551.4` rows/s on base vs `4971.2` rows/s on head (`1.3998x`, `+39.98%`).
- Median cold launch time dropped from `45.3` s to `37.2` s with `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` passing.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

This command runs on one `B200` node with 16 pinned CPUs and finishes in 2 minutes.

## What it builds on

Nothing outside Halo 1.3.0 and the Hugging Face `datasets`, `transformers`, and `tokenizers` libraries in the image.

## Limits

This fast path targets `--mode text` with Rust-backed fast tokenizers.
Chat SFT rendering, Python-only slow tokenizers, and `GigatokenTokenizerProxy` retain their per-row path for exact compatibility.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
