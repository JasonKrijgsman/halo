# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `white-circle`, `modal`, `lovable`
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `google/gemma-4-26B-A4B-it` on unmodified Halo 1.3.0 with zero edits under `halo/`.
Auditing 12,514 completed `WhiteCircleScorer` checks revealed test-passing fixes that still broke SWE integrity rules.
Meanwhile, 79.25% of empty-patch episodes opened the target file by tool call 12 without editing.

Our submitted adapter `wcmax-a6` trains a rank-16 attention LoRA exclusively on `edit_file` tool-call spans.
It learns from 746 zero-flag open-weight fixes across 493 repositories and serves at `lora_alpha=6`.
A 10-dimension exact and 5-token MinHash audit verified zero repository or task overlap against all benchmarks.

Experiment 2 tests policed `OfflineGRPO` (`v8-stepb-pol-a32`) across 4,608 3-call branches on one Modal `B200`.
Experiment 3 trains a 1-token Gemma Patch Judge to rank candidate patches without running Docker.

## Result

We measured 3 paired seeds (`20261030`, `20261031`, `20261101`) on blind `fresh300` (300 unseen repositories, 0 software errors).

- Headline `fresh300` task success: `49.33` out of 300 on base (`52`, `47`, `49`) vs `57.33` on `wcmax-a6` (`56`, `60`, `56`).
- That gain adds `+8.00` tasks per seed (`+16.22%`, paired sign-flip `p=0.00456`, pooled McNemar `p=0.00708`).
- Zero-byte git diffs dropped 38.39% from `70.33` to `43.33` per seed (`no_patch` dropped `57.67` to `35.67`).
- `Practice 270` two-run mean rose from `100.0` to `117.0` (`96` to `120` and `104` to `114`, `p=0.00319`).
- `external124` 3-seed mean rose from `17.0` to `18.67` out of 124 tasks.
- Experiment 2 lifted 3-call branch passes from `774` to `807` out of 960 and tied `121` vs `120` on `Practice 270`.
- Experiment 3 lifted Patch Judge AUROC from `0.5486` to `0.7782` on 200 unseen repos and `0.7017` to `0.8816` on `external124`.
- General checks scored `97.2%` to `95.6%` on GSM8K and `35.76%` to `41.82%` pass@1 on CodeContests.

## How to reproduce

```bash
python competition/eval_gemma4_fresh300.py --protocol competition/locks/fresh300.json --side both --sandbox auto --output-dir /tmp/halo-gemma4-fresh300
```

This command runs keyless (`token=False`) on one `B200` GPU in about 85 minutes per seed.
It isolates tasks via `bwrap` (`bubblewrap`) with bundled offline `cp312` and `cp313` wheels (`300/300` `fresh300` and `124/124` `external124` gold parity).

## What it builds on

Nothing outside Halo 1.3.0, `google/gemma-4-26B-A4B-it`, open-weight trajectory generators (`gemma-4-31B-it`, `gemma-4-26B-A4B-it`, `deepseek-v4`), and OSI-permissive Python repositories.

## Limits

Evaluation covers single-repository Python tasks with offline pytest suites under a 20-call, 5-minute budget.
Multi-language toolchains and network-dependent services remain outside scope.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-05
