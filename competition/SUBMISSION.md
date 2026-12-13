# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `white-circle`, `modal`, `lovable`
- Team lead: @JasonKrijgsman
- Branch of the public fork that holds the final code: `work`

## What changed and why

`google/gemma-4-26B-A4B-it` locates the relevant file in a Python repository and then exhausts its remaining tool calls reading without editing. On `Practice 270`, 79.25% of empty-patch episodes opened the target file by tool call 12 of 20 yet submitted no diff. Auditing test-passing trajectories with `WhiteCircleScorer` also showed that 4.38% of full test-passing episodes and 9.50% of test-passing 3-call edit branches broke software engineering integrity, quality, or security rules despite passing `pytest`.

We post-trained `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` on unmodified Halo 1.3.0 with zero edits under `halo/`. Our submitted checkpoint `wcmax-a6` trains a rank-16 language-model attention LoRA via `scripts/training/sft.py` exclusively on verified `edit_file` tool-call spans from 746 zero-flag open-weight fixes across 493 repositories, served at `lora_alpha=6`. A 10-dimension exact and 5-token MinHash audit confirmed zero task or repository overlap with every evaluation set.

Controlled Experiment 2 ran trajectory-scored `OfflineGRPO` (`v8-stepb-pol-a32`) with `loss_type=dapo`, `advantage_method=quantile_norm`, and a `#(-0.5) <= #(+1.0)` group cap that prevents `quantile_norm` sign inversion on failing replies. Controlled Experiment 3 trained a 1-token Gemma Patch Judge to score candidate patches without running Docker.

## Result

We evaluated 3 paired seeds `20261030`, `20261031`, and `20261101` on blind `fresh300` across 300 distinct unseen Python repositories, 1 task per repository, with 0 software errors across 1,800 episodes.

- Headline `fresh300` mean resolved tasks rose from `49.33` out of 300 on base (`16.44%`, seeds `52`, `47`, `49`) to `57.33` on `wcmax-a6` (`19.11%`, seeds `56`, `60`, `56`), split into: `+8.00` resolved tasks per 300-repository seed, `+2.67` percentage points, and `+16.22%` relative.
- Aggregating the 3 paired seeds within each independent repository put `wcmax-a6` ahead on `32` repositories, behind on `15`, and tied on `253`. That repository-level paired sign-flip test gives exact two-sided `p=0.00456`, with secondary pooled 900-run McNemar `p=0.00708`.
- Mean zero-byte git diffs on `fresh300` dropped 38.39% from `70.33` to `43.33` per seed, while finished `no_patch` outcomes dropped from `57.67` to `35.67`.
- Replication on `Practice 270` lifted the two-run mean from `100.0` to `117.0` out of 270 across runs `96` to `120` and `104` to `114` (repository-paired sign-flip `p=0.00319`); the `external124` secondary development set rose from `17.0` to `18.67` out of 124.
- Controlled Experiment 2 lifted held-out 3-call branch passes from `774` to `807` out of 960 (`+33` passes, two-sided sign test `p=0.0186`) and cut no-edit branches by 33.33% at `p=0.00031`. Full-episode Practice 270 resolution was 121/270 versus 120/270 for the SFT parent (+1 task; two-sided p = 1.0), providing no statistically detectable full-episode improvement despite `27` fewer 20-call exhaustions.
- Controlled Experiment 3 lifted Patch Judge AUROC from `0.5486` to `0.7782` on 200 unseen repositories and from `0.7017` to `0.8816` on `external124`, reaching `26.00` out of 124 Best-of-3 passes on `wcmax-a6`.
- General capability checks moved from `97.2%` to `95.6%` on 250 GSM8K items and from `35.76%` to `41.82%` pass@1 on 165 CodeContests items.

## Platforms used

- Halo 1.3.0: Unmodified Stage-1 surgical edit-span SFT, Stage-2 `OfflineGRPO`, and Stage-3 Patch Judge SFT at `base_commit` `b33183caa566f75af85d7d9d71b53f28ac91bd47`.
- White Circle: `12,514` completed `WhiteCircleScorer` checks at `view=full` across 7 software engineering integrity, quality, and security policies. Those checks comprise `1,918` Stage-1 full-episode screening checks and `10,596` Stage-2 3-call RL trajectory checks (`4,800` training rollout branches plus `5,796` held-out RL audit branches). The `192` Step C `unpol_a32` quota-cap errors are excluded from verdict denominators and reported separately.
- Modal: Serverless `B200` GPUs and Volume v2 for Halo SFT, `OfflineGRPO`, `external124`, GSM8K, CodeContests, and multi-LoRA rollouts. The documented 5-model, `4,608`-branch rollout operation cost USD 9.45 at `1,968` tok/s peak, and the documented co-served Patch Judge training and `4,554`-prompt evaluation operation cost USD 4.14.
- Local compute: Local DGX Spark GB10 vLLM 0.32.0 endpoints paired with x86_64 sealed JUnit XML sandboxes ran the historical 3-seed `fresh300` and `Practice 270` evaluations.
- Hugging Face: Hosted the released rank-16 attention LoRA checkpoint (`JasonKrijgsman/gemma-4-26b-a4b-halo-swe`), the post-training and Patch Judge dataset (`JasonKrijgsman/halo-gemma4-swe-posttrain`), the evaluation bundles (`JasonKrijgsman/halo-gemma4-fresh300-eval` and `JasonKrijgsman/halo-gemma4-external124-eval`), the redacted coding-agent trajectories, and the static writeup mirror (`JasonKrijgsman/halo-gemma4-swe-writeup`).
- Lovable: Live Forensic Graphite software-agent debugging and evaluation studio deployed at `https://halo-repair-lab.lovable.app` with Apache-2.0 source at `https://github.com/JasonKrijgsman/the-unfinished-patch` (`3.50` free Lovable build credits used across `2` native Lovable builds and two-way GitHub sync). Features a searchable 3-task `Practice 270` paired trace debugger, a 40-diff balanced Patch Judge challenge, a browser-local Paired Run Inspector and `OfflineGRPO` `quantile_norm` Reward Doctor, the `12,514`-check White Circle policy audit, Modal `B200` telemetry, and live in-browser WebCrypto SHA-256 verification across 8 locked data artifacts.

## How to reproduce

```bash
python competition/eval_gemma4_fresh300.py --protocol competition/locks/fresh300.json --side both --sandbox auto --output-dir /tmp/halo-gemma4-fresh300
```

One invocation co-serves `google/gemma-4-26B-A4B-it` and `JasonKrijgsman/gemma-4-26b-a4b-halo-swe` on one `B200` GPU and scores one paired 300-task seed in about 85 minutes (`run.minutes: 85`, `default_seed=20261030`, 600 episodes). Pass `--seed 20261030`, `--seed 20261031`, and `--seed 20261101` to run all 3 paired seeds in about 255 minutes total. Public evaluation and adapter bundles fetch with `token=False` and fall back to ambient credentials if gated. Upstream `google/gemma-4-26B-A4B-it` resolves from local HF cache or ambient `HF_TOKEN` before falling back to `token=False`. Task execution runs offline inside `bwrap` with `--clearenv` and bundled `cp312` and `cp313` wheels (`300/300` `fresh300` gold parity).

To retrain `wcmax-a6` from scratch with `finetune.command`, run `python scripts/training/sft.py competition/configs/sft-gemma4-26b-a4b-repair-lora.yaml --report_to=none --output_dir=/tmp/halo-wcmax-a6` at training `lora_alpha=32` and seed `20261019`. Then set `"lora_alpha": 6` in `/tmp/halo-wcmax-a6/adapter_config.json` via `competition/modal_stage1_sft.py:_export_scaled_variants` to produce the exact served adapter.

## What it builds on

Nothing outside Halo 1.3.0, `google/gemma-4-26B-A4B-it`, open-weight trajectory generators (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `deepseek-v4`), and OSI-permissive Python repositories.

## Limits

Evaluation covers single-repository Python bug-fix and feature tasks with offline pytest suites under a 20-tool-call, 5-minute budget (`max_model_len=32768`); multi-language toolchains and network-dependent services remain out of scope. Short-horizon 3-call `OfflineGRPO` gains reduced 20-call exhaustions on full episodes without a statistically detectable full-episode gain over the SFT parent, consistent with the patch-verification bottleneck studied in Experiment 3.

## Acknowledgment

- Rules read and accepted by: @JasonKrijgsman, 2026-12-05
