# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-inkling-tracecheck`

## What changed and why

Distributed execution logs can satisfy local line syntax while violating multi-step state invariants such as fencing epochs or lease deadlines.
We built `TraceCheck` in `competition/projects/tracecheck/build_tracecheck_dataset.py` using deterministic Python state-machine verifiers across 10 disjoint protocol schemas.
Training covers 480 traces across 6 protocols, validation covers 120 traces across 2 disjoint protocols, and testing holds out 300 traces on `etcd_mvcc_watch_stream` and `github_merge_queue_speculative_ci`.
We fine-tuned `thinkingmachines/Inkling-2-Mini` via `scripts/training/sft.py` with rank-16 LoRA on the looped decoder's attention projections and zero edits to `halo/`.
Post-training lifts verdict Macro-F1 to `99.25%` and violated-invariant plus root-step localization to `99.50%`, leaving exact pre-fault committed-operation counting at `81.89%` as the primary bottleneck.

## Result

We evaluated base `thinkingmachines/Inkling-2-Mini` and our Halo LoRA adapter in exact `bfloat16` across 3 locked seeds (`20261212, 20261213, 20261214`) on 300 unseen-protocol traces and 128 general regression items.
The 2,000-draw item-level paired bootstrap produced a 95% confidence interval of `+47.89` to `+58.56` percentage points (`[+47.89, +58.56]` pp), with `0/2,000` nonpositive bootstrap differences observed (`two-sided add-one p < 0.001`).
LoRA SFT ran on one Modal `B200` GPU in `285.0` s.
The 3-seed paired evaluation was measured locally on one `32` GiB `RTX 5090` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` in `12,469.04` s using pinned PCIe expert streaming; `run.hardware: B200` targets a single `B200` GPU where all `52.8` GB `bfloat16` weights stay resident in GPU memory, with an estimated rerun runtime of about `14` minutes.

- Unseen evaluation split joint 4-field accuracy on 300 items, 3-seed mean: `28.67%` on base vs `81.89%` on trained (`+53.22` percentage points).
- Verdict Macro-F1: `53.43%` on base vs `99.25%` on trained.
- Violated-invariant and root-step localization: `53.50%` on base vs `99.50%` on trained.
- Pre-fault committed-operation count exact match, the binding submetric bottleneck: `31.11%` on base vs `81.89%` on trained.
- General 128-item math, algebra, and Python check: `46.09%` on base vs `46.88%` on trained.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/configs/inkling2-mini-tracecheck-lora.yaml --report_to=none
```

Run 3-seed paired evaluation on base and trained checkpoints on one `B200` GPU in an estimated rerun runtime of about 14 minutes; the script uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False`:

```bash
python competition/projects/tracecheck/evaluate.py --protocol competition/locks/tracecheck.json --side both --output-dir /tmp/halo-tracecheck-eval
```

## Platforms used

- Halo 1.3.0: unmodified `scripts/training/sft.py` for 60-step, 2.0-epoch rank-16 attention LoRA SFT and `apply_inkling2_patches` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` container for the 60-step LoRA SFT training run (`285.0` s trainer wall time).
- Local compute: `1x NVIDIA RTX 5090` with `32` GiB VRAM running `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` in exact `bfloat16` with pinned PCIe expert streaming for the 3-seed paired evaluation (`12,469.04` s across 300 unseen traces and 128 general regression items per side).
- Hugging Face Hub: storage for base weights `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, LoRA adapter `JasonKrijgsman/inkling-2-mini-halo-tracecheck`, datasets, and writeup Space.

## What it builds on

Base weights `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` trained with unmodified Halo 1.3.0.

## Limits

All 10 TraceCheck protocols instantiate a shared synthetic 4-invariant state-machine grammar covering monotonic epochs, lease deadlines, quorum counts, and durable watermarks with protocol-specific field names and benign distractor lines up to 2,048 tokens.
Exact pre-fault committed-operation counting at `81.89%` lags verdict Macro-F1 at `99.25%` and root-step localization at `99.50%`, and organic multi-file production logs above 16k tokens were not tested.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
