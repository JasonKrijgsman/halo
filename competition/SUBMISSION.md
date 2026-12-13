# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-nemotron-depsolve`

## What we built and why

Package managers fail when version constraints conflict or admit only one compatible version tuple across transitive flags.
We built `DepSolve` in `competition/projects/depsolve/build_depsolve_dataset.py` with an exhaustive constraint-satisfaction verifier.
Every example guarantees either one unique satisfying version assignment or one unique minimal unsatisfiable core.
Training covers 480 manifests across 6 ecosystems, and validation covers 120 manifests across 2 disjoint ecosystems.
Testing holds out 300 manifests in `conda_cuda_nvshmem_stack` and `debian_apt_multiarch_pin`.
We trained `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` via Halo `EP=1` `scripts/training/sft.py` with rank-16 attention and Mamba2 LoRA.

## Result

We evaluated base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and our Halo LoRA adapter across 3 locked seeds on 300 unseen examples.
Paired bootstrap confidence interval is `+44.78` to `+56.11` pp with two-sided `p < 0.0001`.

- Primary unseen split accuracy rose from `13.78%` on base to `64.11%` on trained, `+50.33` pp.
- Satisfiability status macro-F1: `56.16%` on base vs `97.78%` on trained.
- SAT unique version-assignment exact match: `9.55%` on base vs `46.00%` on trained.
- UNSAT minimal unsatisfiable core exact match: `18.00%` on base vs `82.22%` on trained.
- General 128-item math/algebra/Python regression: `20.31%` on base vs `17.19%` on trained.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=1 scripts/training/sft.py competition/configs/nemotron-lightning-depsolve-lora.yaml --report_to=none
```

Run 3-seed paired evaluation on base and trained checkpoints:

```bash
python competition/projects/depsolve/evaluate.py --protocol competition/locks/depsolve.json --side both --output-dir /tmp/halo-depsolve-eval
```

## What it builds on

Base weights `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` trained with unmodified Halo 1.3.0.

## Limits

DepSolve benchmarks closed-world dependency graphs of 5 to 7 coupled packages. Open-registry URL fetching requires an external package index snapshot.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
