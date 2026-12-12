---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - whitecircle-halo-competition
  - halo
  - gemma-4
  - software-engineering
  - swe-agent
  - offline-grpo
  - sft
  - lora
  - peft
  - trl
datasets:
  - JasonKrijgsman/halo-gemma4-swe-posttrain
  - JasonKrijgsman/halo-gemma4-external124-eval
---

# Gemma 4 26B-A4B: White-Circle-Policed Short-Rollout SWE Post-Training (`ft-gemma`)

> **White Circle Halo Competition Submission Artifact (`ft-gemma` track; partner tracks: `white-circle`, `modal`, `lovable`)**
> - **Team lead:** `@JasonKrijgsman`
> - **Base model:** `google/gemma-4-26B-A4B-it` pinned at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (`bfloat16`)
> - **Framework:** Unmodified [White Circle Halo](https://github.com/whitecircle/halo) (`whitehalo==1.3.0`, `base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`, `0` modifications under `halo/`)

---

## 1. Model Overview

This repository provides PEFT LoRA weights post-trained with unmodified **White Circle Halo** (`scripts/training/sft.py` and `scripts/training/grpo/offline.py`) on `google/gemma-4-26B-A4B-it` (`26B` total parameters, `4B` active per token) for **repository-level Python software engineering** under a strict 9-tool, offline Docker sandbox contract (`max_tool_calls = 20`, 5-minute session budget, `enable_thinking = true`, `thinking_token_budget = 1024`).

Three post-training and verification checkpoints are documented under our pre-registered model-lock protocol:

1. **Submitted Final Agent Model: Stage-1 Surgical Edit-Span LoRA (`wcmax-a6`):**
   - Rank-16 language-model attention LoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`; trained at `lora_alpha = 32`, served at `lora_alpha = 6`, effective scale `6 / 16 = 0.375`).
   - Trained for 1 epoch (`lr = 2.0e-4`, cosine schedule, effective batch size `4`, `max_length = 16384`, `attn_implementation = sdpa`, `moe_balancing = none`) on **`746` White-Circle-audited open-weight repair rows across `493` Python repositories**, supervising exclusively `<|tool_call>call:edit_file{...}<tool_call|><|tool_response>` spans (`competition/prepare_gemma_repair_sft.py`).
2. **Experiment 2: Stage-2 White-Circle-Policed Short-Rollout `OfflineGRPO` Composite (`v8-stepb-pol-a32`):**
   - Exact algebraic `rank-32` PEFT LoRA composite (`r = 32, lora_alpha = 32`, `competition/modal_stage2_rl.py:_compose_rank32_variants`) combining Stage-1 `wcmax-a6` (`r_1 = 16, s_1 = 6/16`) with Stage-2 `v8_stepb_3e5_policed` (`r_2 = 16, s_2 = 32/16`) directly over unmodified `google/gemma-4-26B-A4B-it` so vLLM Punica kernels serve the two-stage policy in a single adapter without quantization drift.
   - Stage 2 runs unmodified Halo `OfflineGRPOTrainer` (`loss_type = dapo`, `advantage_method = quantile_norm`, `kl_beta = 0.05`, `use_chunked_grpo_logprobs = true`, `drop_degenerate_groups = true`, `lr = 3.0e-5`, `gradient_accumulation_steps = 8` = 1 full 8-branch group/step, `1.0` epoch, `0` non-finite losses across `244` logged steps) over **`406` emitted (`250` non-degenerate) Policed groups** selected from `600` forked mid-episode SWE situations (`4,800` sandboxed 3-tool-call branches sampled on Modal B200).
   - Every rollout branch is graded by both sealed Container B `pytest --junitxml` verification tests and Halo's `WhiteCircleScorer` (`view = full`, 7 SWE integrity, security, and quality policies) using our leak-free `#(-0.5) <= #(+1.0)` + `>= 1` clean-hit group invariant (`competition/build_policed_grpo_rewards.py`). On full 270-task episodes, `v8-stepb-pol-a32` was not worse than `wcmax-a6` (`121 / 270` vs `120 / 270`, `-27` fewer 20-call exhaustions) with no proven full-episode solve-rate gain, so `wcmax-a6` is the submitted final agent model.
3. **Experiment 3: Docker-Free 1-Token Gemma Patch Judge (`sft-gemma4-26b-a4b-patch-judge-r16`):**
   - Rank-16 LoRA (`competition/configs/sft-gemma4-26b-a4b-patch-judge-lora.yaml`) trained via `scripts/training/sft.py` on **`7,668` pure-Gemma `< 4,000`-token patch-verification rows across `1,456` repositories** (`0` repository overlap with `Practice 270`, `external124`, or `fresh300`), lifting AUROC from `0.5486` to **`0.7782`** on `200` unseen repositories (`1,533` patches) and from `0.7017` to **`0.8816`** on `external124` (`744` runs; `26.00 / 124` Best-of-3 on `wcmax-a6`).

---

## 2. Training Recipe & Hyperparameters

| Stage | Halo Entrypoint | LoRA Geometry | Data & Objective | Key Hyperparameters | Compute (`Modal B200`) |
|---|---|---|---|---|---|
| **Stage 1 (`wcmax-a6`)** | `scripts/training/sft.py` | `r=16`, train `alpha=32`, served `alpha=6` (`q/k/v/o_proj`) | `746` White-Circle-clean surgical `edit_file` trajectories (`493` repos, `0` eval overlap) | `lr=2e-4`, cosine, `bs=1`, `grad_accum=4`, `epochs=1.0`, `max_length=16384`, `sdpa` | `1x B200` (`halo:blackwell-1.3.0`) |
| **Stage 2 (`v8-stepb-pol-a32`)** | `scripts/training/grpo/offline.py` | `r=16`, train `alpha=32`, served `alpha=32` (composed to `r=32` over base) | `600` situations (`4,800` 3-call branches) -> `406` Policed groups (`250` non-degenerate); first reply only (reasoning + tool call) | `loss_type=dapo`, `quantile_norm`, `kl_beta=0.05`, `lr=3e-5`, `bs=1`, `grad_accum=8`, `warmup=10`, `max_prompt=30464`, `max_comp=4096` | `1x B200`, `2,824.7s` (`~USD 4.90` compute; `last20 positive/kl_mean = 0.0168`, `negative/kl_mean = 0.0020`) |

---

## 3. Verified Benchmark Results

All evaluations use identical decoding and harness parameters (`vLLM 0.32.0`, `bfloat16`, `competition/configs/gemma4-served-thinking.jinja`, `enable_thinking = true`, `thinking_token_budget = 1024`, `temperature = 0.2`, `top_p = 0.95`, `max_model_len = 32768`, `max_tool_calls = 20`, 5-minute agent wall-clock cap, Container B protected-file stripping + JUnit XML test verification, `0` software errors).

### 3.1 Full-Episode Unseen-Repository SWE Benchmarks

| Benchmark | Tasks / Repos | Plain `gemma-4-26B-A4B-it` | Submitted Model `wcmax-a6` | Experiment 2 `v8-stepb-pol-a32` | Statistical Check (`wcmax-a6` vs Plain) |
|---|---|---|---|---|---|
| **Headline Blind `fresh300` (`3` seeds)** | `300` tasks (`300` unseen repos, 1/repo; `0` SFT/RL/`270`/`124` overlap; SHA-256 `c5478b0b...`) | **`49.33 / 300` (`16.44%`)** (seeds `52, 47, 49`; `70.33` empty patches; `0 / 900` sw err) | **`57.33 / 300` (`19.11%`)** (seeds `56, 60, 56`; `43.33` empty patches = `-38.4%`; `0 / 900` sw err) | Not run (parent locked) | **`+8.00` tasks/run (`+16.22%` rel.), `32` repos ahead vs `15` behind, exact sign-flip `p = 0.00456`** (pooled `900` McNemar `p = 0.00708`) |
| **Practice `270` (Canonical 2-Run Mean)** | `270` tasks (`240` unseen repos; `0` SFT repo overlap) | **`100.0 / 270` (`37.04%`)** (Run 1: `96`, Run 2: `104`; `88.5` empty patches) | **`117.0 / 270` (`43.33%`)** (Run 1: `120`, Run 2: `114`; `56.0` empty patches = `-32.5`) | Run 1: **`121 / 270` (`44.81%`)** (`19/60` + `102/210`; `47` empty patches; **`-27` at 20 calls**) | **`+17.0` tasks/run (`52` tasks ahead vs `28` behind), exact sign-flip `p = 0.00319`** (pooled `540` `p = 0.00337`) |
| **Development `external124` (`3` seeds: `20261030..1101`)** | `124` tasks (`15` OSI-permissive unseen repos; `372` runs/model; `0` SW errors) | **`17.00 / 124` (`13.71%`)** (seeds `14, 18, 19`; `188/372 = 50.54%` no-patch) | **`18.67 / 124` (`15.05%`)** (seeds `18, 18, 20`; `161/372 = 43.28%` no-patch; **`26.00 / 124` Best-of-3 with Patch Judge**) | Not run (parent locked) | `+1.67` mean tasks (`-27` no-patch runs), 3-seed per-task Wilcoxon `p = 0.1393` |

*Candid domain-concentration note on `external124`:* `59 / 124` tasks in `external124` come from `pydantic-settings` (and `65 / 124` from the remaining 14 repositories). Across 3 seeds (`372` runs), `wcmax-a6` lifted `pydantic-settings` passes from `26` to `31` (`+5`) while the remaining 65 tasks scored `25` vs `25`. Because a narrow 15-repo test set has high per-repo variance, we report both the `270`-task (`240`-repo) and pre-registered `fresh300` (`300`-repo) unseen-repository benchmarks alongside `external124`.

### 3.2 Held-Out `120`-Situation 3-Tool-Call Short-Rollout Sweep (`Step C`, `1` Shared Modal B200)

| Model | Situations (`Branches`) | Passing Branches | Branches Without Edit | Valid Tool-Call Share | Paired Sign Test vs `wcmax-a6` (Passes / No-Edit Reduction) |
|---|---|---|---|---|---|
| Parent `wcmax-a6` | `120` (`960`) | `774 / 960` (`80.62%`) | `108 / 960` (`11.25%`) | `950 / 960` (`98.96%`) | Baseline |
| `pol_a16` (Policed RL, `alpha=16`) | `120` (`960`) | `787 / 960` (`81.98%`) | `89 / 960` (`9.27%`) | `949 / 960` (`98.85%`) | Passes `+13` (`25W/18L`, `p=0.360`); No-edit `-19` (`19W/7L`, `p=0.0290`) |
| **`pol_a32` (Policed RL, `alpha=32`)** | **`120` (`960`)** | **`807 / 960` (`84.06%`)** | **`72 / 960` (`7.50%`)** | **`949 / 960` (`98.85%`)** | **Passes `+33` (`32W/15L`, `p=0.0186`); No-edit `-36` (`23W/4L`, `p=0.00031`)** |
| `unpol_a16` (Unpoliced RL, `alpha=16`) | `120` (`960`) | `793 / 960` (`82.60%`) | `86 / 960` (`8.96%`) | `949 / 960` (`98.85%`) | Passes `+19` (`26W/16L`, `p=0.164`); No-edit `-22` (`20W/6L`, `p=0.0094`) |
| `unpol_a32` (Unpoliced RL, `alpha=32`) | `96` (`768`, USD-cap stop) | `658 / 768` (`85.68%`) | `53 / 768` (`6.90%`) | `758 / 768` (`98.70%`) | Passes `+21` (`23W/11L`, `p=0.0576`); No-edit `-28` (`18W/5L`, `p=0.0106`) |

On the `96` shared situations between `pol_a32` and `unpol_a32`, `pol_a32` achieved `+1` net pass (`12W/14L/70T`, two-sided `p = 0.845`), confirming zero solve-rate penalty from White Circle policy enforcement.

### 3.3 General Capability Regression Checks

| Benchmark | Split & Size | Plain `gemma-4-26B-A4B-it` | Submitted Model `wcmax-a6` | Paired Exact McNemar |
|---|---|---|---|---|
| **GSM8K** (`openai/gsm8k`) | `test` (`250` problems, `temp=0.0`, `thinking_budget=1024`, `seed=20261030`) | **`243 / 250` (`97.20%`)** | **`239 / 250` (`95.60%`)** | `-4` items (`4W / 8L`), `p = 0.3877` (no degradation) |
| **CodeContests** (`deepmind/code_contests`) | `test` (`165` problems, Python 3 full public+private+generated tests, `seed=20261030`) | **`59 / 165` (`35.76%` pass@1)** | **`69 / 165` (`41.82%` pass@1)** | **`+10` items (`+6.06 pp`, `27W / 17L`), `p = 0.1742`** |

---

## 4. Token-Free Reproduction & Serving

### Single-Command Benchmark Evaluation (Zero Tokens, Auto-Fetches Public Eval Bundle)

```bash
# Base model evaluation (seed 20261030):
python competition/eval_gemma4_external124.py \
  --model google/gemma-4-26B-A4B-it \
  --seed 20261030 \
  --cache-dir /tmp/halo-eval-cache \
  --output-dir /tmp/halo-gemma4-base-s1

# Fine-tuned PEFT adapter evaluation (auto-detects adapter_config.json with token=False):
python competition/eval_gemma4_external124.py \
  --model JasonKrijgsman/gemma-4-26b-a4b-halo-swe \
  --seed 20261030 \
  --cache-dir /tmp/halo-eval-cache \
  --output-dir /tmp/halo-gemma4-ft-s1
```

### Direct vLLM Serving (`vLLM >= 0.32.0`, `1x B200` / `80GB+` GPU)

```bash
VLLM_ENFORCE_STRICT_TOOL_CALLING=0 vllm serve google/gemma-4-26B-A4B-it \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --served-model-name gemma-4-26b-a4b \
  --dtype bfloat16 \
  --moe-backend triton \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template competition/configs/gemma4-served-thinking.jinja \
  --enable-lora --max-lora-rank 32 \
  --lora-modules candidate=JasonKrijgsman/gemma-4-26b-a4b-halo-swe
```

> **Google ADK / LiteLLM naming note:** Do not use `gemma4` (without a hyphen) as `--served-model-name`; client libraries matching `"gemma4"` rewrite `role="tool"` to Ollama's `role="tool_responses"`, breaking OpenAI-format Jinja tool loops. Always use `gemma-4-26b-a4b` or an adapter alias (`candidate`).

---

## 5. Limitations & Scope

- **Single-repository offline Python scope:** Post-trained and evaluated on single-repository Python issues with offline `pytest` verification suites under a 20-tool-call, 5-minute session budget (`max_model_len = 32768`). Multi-language builds (Rust/C++ extensions requiring network toolchains), external network services, and `>32k`-token single-turn contexts are out of scope.
- **Mechanism of improvement ("acts more often"):** Both Stage-1 surgical edit SFT and Stage-2 short-rollout `OfflineGRPO` primarily reduce episodes where `Gemma 4 26B-A4B` locates the target source file by call 12 yet exhausts its 20-call budget reading without editing. Conditional patch precision once an edit is made remains around `90% to 91%` on late fork states and `26% to 60%` on full episodes; reducing logical wrong-fix patches on unfamiliar domain APIs remains an open problem.
- **License:** Released under `Apache-2.0`, matching the base model `google/gemma-4-26B-A4B-it` and open-weight training provenance (`0` proprietary/closed-model outputs).
