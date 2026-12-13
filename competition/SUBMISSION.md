# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-nemotron-depsolve`

## What changed and why

Package version resolution requires either finding a compatible version tuple across coupled packages or isolating the smallest conflicting subset of rules.
We built `DepSolve` in `competition/projects/depsolve/build_depsolve_dataset.py` using an exhaustive constraint-satisfaction verifier over closed-world 5-package dependency graphs with `5` coupled packages, `4` candidate versions each across `4^5 = 1,024` candidate tuples, and `6` to `8` numbered constraints per manifest.
Every example has either one unique satisfying version assignment or one unique minimal unsatisfiable core of 2 or 3 constraints.
Training covers 480 manifests across 6 ecosystems, validation covers 120 manifests across 2 disjoint ecosystems, and testing holds out 300 manifests in `conda_cuda_nvshmem_stack` and `debian_apt_multiarch_pin`.
We post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` via Halo `EP=1` `scripts/training/sft.py` with rank-16 attention and Mamba2 LoRA and zero edits to `halo/`.
Contradiction classification at `97.78` SAT/UNSAT Macro-F1 and minimal UNSAT core identification at `82.22%` improved far more than full SAT version assignment at `46.00%`.

## Result

We evaluated base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and our Halo LoRA adapter on one `B200` GPU across 3 locked seeds (`20261212, 20261213, 20261214`) on 300 unseen-ecosystem manifests with `enable_thinking=False`.
The 2,000-draw item-level paired bootstrap produced a 95% confidence interval of `+44.78` to `+56.11` percentage points, `[+44.78, +56.11]` pp, with `0/2,000` nonpositive bootstrap differences observed (`two-sided add-one p < 0.001`).

- Unseen evaluation split joint exact accuracy on 300 items, split into `150` SAT and `150` UNSAT per seed: `13.78%` or `124/900` across per-seed counts `43/300`, `34/300`, and `47/300` on base vs `64.11%` or `577/900` across `191/300`, `194/300`, and `192/300` on trained, a `+50.33` percentage-point gain.
- SAT/UNSAT satisfiability status Macro-F1: `56.16` on base vs `97.78` on trained.
- Minimal UNSAT core exact match across `450` pooled UNSAT evaluations: `18.00%` or `81/450` on base vs `82.22%` or `370/450` on trained.
- Full SAT unique version-assignment exact match across `450` pooled SAT evaluations: `43/450` on base, which is `9.56%` unrounded pooled and recorded as `9.55%` in `depsolve_eval_summary.json` after averaging two-decimal rounded per-seed rates out of `150`, vs `207/450` or `46.00%` on trained.
- General 128-item non-thinking math, algebra, and Python check: `20.31%` (`26/128`) on base vs `17.19%` (`22/128`) on trained, a `-3.12` percentage-point difference; an unpaired 95% normal interval at `N = 128` spans about `+/- 9.5` percentage points and per-item paired regression hits were not stored, so this sample neither establishes equivalence nor rules out a moderate capability drop.

## How to reproduce

Train with unmodified Halo 1.3.0 on one `B200` GPU:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=1 scripts/training/sft.py competition/configs/nemotron-lightning-depsolve-lora.yaml --report_to=none
```

Run 3-seed paired evaluation on base and trained checkpoints on one `B200` GPU. Warm evaluation measured `538.6` s or `8.98` minutes, while `run.minutes: 18` includes cold-cache base-weight and dataset download margin; the script uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False`:

```bash
python competition/projects/depsolve/evaluate.py --protocol competition/locks/depsolve.json --side both --output-dir /tmp/halo-depsolve-eval
```

## Platforms used

- Halo 1.3.0: unmodified `scripts/training/sft.py` at `EP=1` for 75-step, 2.5-epoch rank-16 attention and Mamba2 LoRA SFT and `load_ep_model_lazy` grouped-GEMM inference inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` GPU containers for the 75-step LoRA SFT run (`199.8` s trainer wall time) and the 3-seed non-thinking paired evaluation (`538.6` s evaluator wall time; `40.89` B200 GPU-minutes across initial and non-thinking runs).
- Hugging Face Hub: storage for base weights `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, LoRA adapter `JasonKrijgsman/nemotron-3.5-lightning-halo-depsolve`, datasets, and writeup Space.

## What it builds on

Base weights `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` trained with unmodified Halo 1.3.0.

## Limits

DepSolve evaluates closed-world 5-package dependency graphs with `5` coupled packages, `4` candidate versions per package, and `6` to `8` constraints per manifest without live registry fetching.
Full SAT assignment construction at `46.00%` remains much weaker than UNSAT core localization at `82.22%`, and the 128-item non-thinking general check (`20.31%` vs `17.19%`) is underpowered to rule out a moderate general-domain regression.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
