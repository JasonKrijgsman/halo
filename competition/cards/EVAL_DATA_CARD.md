---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - whitecircle-halo-competition
  - halo
  - gemma-4
  - software-engineering
  - benchmark
  - evaluation
size_categories:
  - n<1K
---

# Halo Gemma 4 Unseen-Repository Evaluation Bundles (`fresh300` Blind Headline, `external124` Dev Transfer, & Docker-Free Patch Judge)

> **White Circle Halo Competition Evaluation Dataset (`ft-gemma` track)**
> - **Team lead:** `@JasonKrijgsman`
> - **Manifest field:** `finetune.eval_data`
> - **Evaluation commands:** `competition/eval_gemma4_fresh300.py` (single-command paired `fresh300` runner co-serving base and adapter on one vLLM server with `--sandbox auto` primary `bwrap` isolation), `competition/eval_gemma4_external124.py` (hermetic two-sandbox SWE agent runner supporting `bwrap`, `local-venv`, and `docker`), and `competition/eval_gemma4_patch_judge.py` (Docker-free 1-token Patch Judge scorer)

---

## 1. Benchmark Overview

This release packages our self-contained, offline-executable **unseen-repository Python software engineering evaluation bundles** referenced in `competition/submission.yaml` and `competition/SUBMISSION.md` for the **White Circle Halo Competition**:

1. **Headline Blind `fresh300_seed20261210` (`300` tasks across `300` distinct unseen OSI-permissive Python repositories, 1 task/repo, SHA-256 `c5478b0b77d686b3c0bd2b9a7b4894a6bbdc6c54a8e55522ff7a057853a5210d`):**
   - Three-seed paired mean (`seeds 20261030, 20261031, 20261101`): Plain `google/gemma-4-26B-A4B-it` **`49.33 / 300` (`16.44%`; `52, 47, 49`)** -> Submitted `wcmax-a6` **`57.33 / 300` (`19.11%`; `56, 60, 56`, `+8.00` tasks/run, `+16.22%` relative gain, empty patches `70.33 -> 43.33` = `-38.39%`, `32` repos ahead vs `15` behind, exact paired sign-flip `p = 0.00456`, pooled `900` McNemar `p = 0.00708`, `0 / 1,800` software errors).**
2. **Development Transfer `external124` (`124` tasks across `15` OSI-permissive Python repositories, SHA-256 `a0059fc33a5d981f48035e1d84fe569327b9116c93a481bd26436f2602bc7679`):**
   - Three-seed mean: Plain **`17.00 / 124` (`14, 18, 19`)** -> `wcmax-a6` **`18.67 / 124` (`18, 18, 20`)** (`26.00 / 124` Best-of-3 with our trained Gemma Patch Judge; `0 / 744` software errors).
3. **Docker-Free Patch Judge Test Splits (`val_200repos.jsonl` `1,533` patches across `200` unseen repos; `test_external124_744.jsonl` `744` patches):**
   - Scored anywhere a single GPU loads vLLM without Docker (`AUROC 0.5486 -> 0.7782` on `val_200repos`; `0.7017 -> 0.8816` on `external124`).
- **Strict zero overlap (`0` shared tasks and `0` shared repositories)** with our Stage-1 SFT dataset (`746` rows across `493` repositories), Stage-2 `OfflineGRPO` rollout corpus (`600` situations / `4,800` branches), Stage-3 Patch Judge training split (`7,668` rows across `1,456` repositories), Step C held-out short-rollout set (`120` situations), and `270`-task practice set (`dev60 + solvable210`).
- **100% hermetic two-sandbox execution (no Docker daemon required):** Every repository git snapshot (`.tgz`) and dual-ABI Python 3.12 (`cp312`) + Python 3.13 (`cp313`) wheel dependency (`.whl`) is bundled inside this repository so both agent execution (`Container A`) and sealed grading (`Container B`) run offline via Linux `bubblewrap` (`bwrap --unshare-net`, `--sandbox auto` default), `--without-pip` `local-venv`, or `docker run --network none` with zero internet or PyPI access.

---

## 2. Repository Layout & Schema

The bundle supports direct unpacked directories as well as archive-packed (`snapshots.tar.gz`, `wheels.tar.gz`) or deduplicated (`wheels_manifest.json` + `wheels_pool/`) layouts normalized automatically by `competition/standalone_swe_runner.py:ensure_public_eval_bundle`:

```text
halo-gemma4-external124-eval/
├── tasks.unseen-repositories.jsonl   # 124 benchmark task records
├── snapshots/                        # (or snapshots.tar.gz)
│   └── <instance_id>.tgz             # Offline git checkout at base_commit
├── wheels/                           # (or wheels.tar.gz / wheels_pool + wheels_manifest.json)
│   └── <instance_id>/*.whl           # Pre-built cp313 / abi3 / py3-none-any offline wheels
├── modules.json                      # Per-task editable import root mapping
├── setup-profile.json                # Post-wheel editable setup task list
├── qualification-profile.json        # Per-task pytest timeout rules (e.g. tenacity signal timeout)
└── sandbox/
    └── setup.py                      # Offline fast-path workspace initializer
```

### `tasks.unseen-repositories.jsonl` Per-Row Fields

| Field | Type | Description |
|---|---|---|
| `instance_id` (or `task_id`) | `str` | Unique benchmark task identifier (`<repo>_<issue_or_pr>`). |
| `repo` | `str` | Upstream GitHub repository (`owner/name`). |
| `base_commit` | `str` | 40-char git commit SHA checked out in `snapshots/<instance_id>.tgz`. |
| `problem_statement` | `str` | Issue description shown to the agent in `Container A` (never carries `test_patch` or gold `patch`). |
| `hints_text` | `str` | Optional upstream issue clarifications (empty string when none). |
| `test_patch` | `str` | Sealed unified git diff of regression tests applied **only** in clean `Container B` after `Container A` terminates. |
| `FAIL_TO_PASS` | `list[str]` | Pytest node IDs that fail at `base_commit` and must pass in `Container B` JUnit XML. |
| `PASS_TO_PASS` | `list[str]` | Pytest regression node IDs that must remain passing in `Container B` JUnit XML. |
| `test_files` | `list[str]` | Protected test paths stripped from any agent patch before grading. |

---

## 3. Two-Container Anti-Tampering Grading Protocol

`competition/standalone_swe_runner.py` enforces exact parity with the reference evaluation harness:

1. **`Container A` (Agent Workspace, `--network none`):**
   - Extracts `snapshots/<instance_id>.tgz` into `/workspace`, injects offline Python 3.13 wheels into `/usr/local/lib/python3.13/site-packages`, tags `_swegemma_baseline`, and exposes the 9 SWE tools (`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `get_code_neighbors`, `search_similar_code`, `get_code_subgraph`).
   - Enforces a hard `20`-tool-call budget (`submit_patch` and `get_status` are free), `120`-second per-command timeout, and `5`-minute session budget (`real_minutes = 15.0` outer safety cap).
   - Never contains `test_patch`, `FAIL_TO_PASS`, or any reference patch.
2. **`Container B` (Clean Verification Sandbox, `--network none`):**
   - Starts a fresh container from `swebench-sandbox:gemma-2026-10-03` (auto-built from `python:3.13-slim-trixie` if absent on the host).
   - Strips all protected test and configuration paths (`tests/**`, `test_*.py`, `*_test.py`, `conftest.py`, `pytest.ini`, `pyproject.toml`, `setup.cfg`, `tox.ini`, `sitecustomize.py`, `*.pth`, plus `task["test_files"]`) from the agent's unified diff via `strip_protected_files_from_patch()`.
   - Applies the sanitized library patch, resets protected files to `HEAD`, applies the sealed `test_patch`, and executes `PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest ... --junitxml=...`.
   - Marks `resolved = True` **only** if `pytest` exits `0`, stdout confirms `> 0` passing tests, and `validate_junit_xml()` verifies `0` failures/errors and explicit pass records for every required `FAIL_TO_PASS` and `PASS_TO_PASS` test node (defeating premature `os._exit(0)` or test-collection short-circuits).

---

## 4. Token-Free One-Command Reproduction

Requires 1x `B200` (or `80GB+` Hopper/Blackwell) Linux host with `vllm >= 0.32.0` and Linux `bubblewrap` (`bwrap`, or `--without-pip` `local-venv` / `docker`). No `HF_TOKEN`, no Docker daemon, no private packages, and no extra pip installs are required (`huggingface_hub.snapshot_download(..., token=False)` with automatic pure-stdlib `urllib` fallback):

```bash
# 0. Single-command paired headline fresh300 evaluation (co-serves base + adapter on one vLLM server):
python competition/eval_gemma4_fresh300.py \
  --protocol competition/locks/fresh300.json \
  --side both \
  --sandbox auto \
  --output-dir /tmp/halo-gemma4-fresh300

# 1. Plain google/gemma-4-26B-A4B-it baseline on external124 (3 seeds: 20261030, 20261031, 20261101 -> 14, 18, 19 / 124 = 17.0 mean):
for SEED in 20261030 20261031 20261101; do
  python competition/eval_gemma4_external124.py \
    --model google/gemma-4-26B-A4B-it \
    --seed "${SEED}" \
    --sandbox auto \
    --eval-hf-repo JasonKrijgsman/halo-gemma4-external124-eval \
    --cache-dir /tmp/halo-external124-cache \
    --output-dir "/tmp/halo-gemma4-base-seed-${SEED}"
done

# 2. Post-trained candidate checkpoint / PEFT adapter on external124 (3 seeds):
for SEED in 20261030 20261031 20261101; do
  python competition/eval_gemma4_external124.py \
    --model JasonKrijgsman/gemma-4-26b-a4b-halo-swe \
    --seed "${SEED}" \
    --sandbox auto \
    --eval-hf-repo JasonKrijgsman/halo-gemma4-external124-eval \
    --cache-dir /tmp/halo-external124-cache \
    --output-dir "/tmp/halo-gemma4-ft-seed-${SEED}"
done
```

Each run writes per-task verdicts (`outcome`, `resolved`, `patch_bytes`, `tool_calls`, `llm_calls`, `wire_seed`, `wall_seconds`) to `<output-dir>/results.jsonl` and aggregate metrics (`passed`, `pass_rate_pct`, `submitted_patches`, `runs_without_patch`, `runs_at_20_tool_calls`, `mean_tool_calls`, `software_errors`) to `<output-dir>/summary.json`.
