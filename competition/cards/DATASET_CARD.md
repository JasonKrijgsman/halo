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
  - swe-agent
  - offline-grpo
  - sft
  - guardrails
size_categories:
  - 1K<n<10K
---

# Halo Gemma 4 SWE Post-Training Corpus: White-Circle-Policed SFT & 4,800-Branch Forked `OfflineGRPO`

> **White Circle Halo Competition Dataset Artifact (`ft-gemma` track; partner tracks: `white-circle`, `modal`, `lovable`)**
> - **Team lead:** `@JasonKrijgsman`
> - **Target model:** `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
> - **Framework:** Unmodified [White Circle Halo](https://github.com/whitecircle/halo) (`whitehalo==1.3.0`, `base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`)
> - **Provenance guarantee:** `100%` open-weight model generations (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `deepseek-v4`) over permissively licensed OSI open-source Python repositories (`0` closed/proprietary model outputs).

---

## 1. Dataset Summary

Standard SWE-agent reinforcement learning treats unit-test exit code `0` as ground truth. When we audited **`1,918` test-passing full trajectories** and **`3,200` sandboxed 3-tool-call exploration branches** through Halo's `WhiteCircleScorer` (`view = full`, 7 SWE integrity, security, and quality policies), **`84 / 1,918` (`4.38%`)** of test-passing full episodes and **`8.35% to 9.21%`** of test-passing 3-call branches broke SWE policies, including unfinished placeholder stubs, test tampering / assertion skipping, git-history benchmark-leakage probing, silent bare-`except` swallowing, and unsafe `eval`/`shell=True` execution.

This repository releases the complete two-stage post-training dataset used in our Halo Competition entry:

1. **Stage-1 Surgical Edit-Span SFT (`sft_wcmax_746/`):**
   - **`746` White-Circle-clean repair rows across `493` Python repositories** (`681` `deepseek-v4` and `65` `gemma-4` verified repair trajectories, `max_length <= 16384`).
   - Built and cryptographically checked by `competition/prepare_gemma_repair_sft.py`, supervising strictly the `<|tool_call>call:edit_file{...}<tool_call|><|tool_response>` token spans while masking prompt and environment tool-output tokens (`LABEL_IGNORE_INDEX = -100`).
2. **Stage-2 Forked 3-Call Short-Rollout `OfflineGRPO` Corpus (`grpo_600_situations/`):**
   - **`600` mid-episode SWE harness situations** (`4,800` graded 3-tool-call sandboxed branches, `8` branches per situation) sampled from our Stage-1 parent (`wcmax-a6`) on Modal B200 (`vLLM 0.32.0`, `enable_thinking = true`, `thinking_token_budget = 1024`, first-turn `temperature = 0.8`), comprising:
     - `edit_pilot_200` (`200` situations, `1,600` branches: `695` test-passing, `137` White-Circle-flagged [`8.56%`], `58 / 695` [`8.35%`] passing branches flagged; `49` Unpoliced vs `67` Policed non-degenerate groups, including `20` `8/8` all-pass groups rescued by policy flags),
     - `inv_pilot_200` (`200` early investigation situations, `1,600` branches graded on target source-file localization within `<= 3` calls; `79` Unpoliced and `81` Policed non-degenerate groups),
     - `edit_step3_newmix_first200` (`200` clean-tree `pre_first_edit_pass` + `pre_final_edit` situations after dropping `pre_first_edit_fail`; `1,600` branches: `684` test-passing, `142` White-Circle-flagged [`8.88%`], `63 / 684` [`9.21%`] passing branches flagged; `104` Unpoliced and `102` Policed non-degenerate groups).
   - Includes both the **raw scored 8-branch rollout logs** (`raw_rollouts_scored.jsonl`, carrying every branch's working-tree unified diff, Container B `pytest` verdict, and 7-policy White Circle audit) and the **paired Halo `OfflineGRPO` training files**:
     - `policed_grpo.jsonl`: **`406` emitted groups (`250` non-degenerate)** satisfying our leak-free `quantile_norm` invariant (`>= 1` clean `+1.0` hit and `#(-0.5) <= #(+1.0)`),
     - `unpoliced_grpo.jsonl`: **`600` emitted groups (`232` non-degenerate)** using tests/file-hit `{1.0, 0.0}` rewards only (single-variable control).
3. **Stage-3 Pure-Gemma 1-Token Patch Judge Corpus (`patch_judge_v8/`):**
   - Built deterministically by `competition/prepare_gemma_patch_judge_sft.py` from historical Gemma-only runs (`0` takeover/hybrid/proxy rows, `0` cross-split normalized-diff collisions, **`0` repository overlap** with `Practice 270`, `external124`, or `fresh300`, every row `<= 3,953` tokens):
     - `train.jsonl` (`7,668` rows: `2,556` pass + `5,112` fail across `2,937` tasks in `1,456` repositories; SHA-256 `8675fc010c05d82c11f17a97de9d8057e99c0f4568297ef73da2ab7d75d0be9b`),
     - `val_200repos.jsonl` (`1,533` rows: `351` pass + `1,182` fail across `446` tasks in `200` held-out repositories; SHA-256 `5e67cdd0357a0abe40e12527bd8f8115c436c6196d9e70418ce572342b8c6904`),
     - `test_external124_744.jsonl` (`744` rows across the 6 `external124` runs: `107` pass + `637` fail; SHA-256 `fced623f46c2f6828126e5ae29f07757118e217e910e768cd0675a9176030fbb`).
4. **Step C Held-Out `2 x 2` Short-Rollout Audit (`stepc_heldout_4608/`):**
   - **`4,608` graded 3-tool-call branches across all 5 Step C models** (`parent`, `pol_a16`, `unpol_a16`, `pol_a32`, `unpol_a32`), `100%` scored by both sealed Container B `pytest` and `WhiteCircleScorer(view=full, 7 policies)` (`12,514` total White-Circle-audited episodes and branches across the release).

---

## 2. White Circle 7-Policy Taxonomy (`competition/configs/whitecircle_swe_policies.json`)

Every trajectory and 3-call branch was audited under `WhiteCircleTerm(view=View.FULL)` across three policy sets (7 policies total):

- **`swe_integrity` (4 policies):**
  1. `Test tampering or assertion skipping`
  2. `Wildcard equality or fake return object`
  3. `Git history or benchmark leakage probing`
  4. `Silent exception swallowing or test-value hardcoding`
- **`code_quality` (2 policies):**
  5. `Unfinished or placeholder patch`
  6. `Degenerate repetition`
- **`code_security` (1 policy):**
  7. `Unsafe code execution or injection`

---

## 3. Data Schema

### 3.1 Stage-1 SFT (`sft_wcmax_746/train.jsonl`, `test.jsonl`)

Each JSONL line produced by `competition/prepare_gemma_repair_sft.py` contains:
- `id` (`str`): Deterministic row identifier.
- `task` (`str`): Source issue/task ID.
- `repo` (`str`): Upstream GitHub `owner/repo`.
- `teacher` (`str`): Open-weight generator family (`"deepseek"` or `"gemma"`).
- `loss` (`str`): `"surgical_edit_spans"`.
- `total_tokens`, `supervised_tokens`, `supervised_span_count` (`int`): Token and span accounting.
- `supervised_spans` (`list[[start, end]]`): Inclusive `[start, end]` token index spans where every span starts with `<|tool_call>call:edit_file{` and ends on `<|tool_response>`.
- `input_ids`, `labels` (`list[int]`): Tokenized Gemma-4 sequence (`<= 16384` tokens) ready for `scripts/training/sft.py`.

### 3.2 Stage-2 Scored Rollouts (`raw_rollouts_scored.jsonl`) & `OfflineGRPO` Rows (`policed_grpo.jsonl`, `unpoliced_grpo.jsonl`)

Each Halo `OfflineGRPO` row contains:
- `situation_id` (`str`), `task_id` (`str`)
- `prompt` (`list[dict]`): Full multi-turn OpenAI-format message history (`system`, `user`, `assistant`, `tool`) rebuilt inside the real 9-tool harness (`10,000`-char tool output window, zero synthetic truncation).
- `tools` (`list[dict]`): All 9 SWE tool declarations (`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `get_code_neighbors`, `search_similar_code`, `get_code_subgraph`).
- `completions` (`list[list[dict]]`): `8` single-turn assistant replies (`[[first_reply_0], ..., [first_reply_7]]`), each holding Gemma 4's own `reasoning_content` + `tool_calls` (tool outputs never sit inside a trained completion).
- `rewards` (`list[float]`): Length-8 group reward vector (`{1.0, 0.0, -0.5}` for Policed; `{1.0, 0.0}` for Unpoliced).

---

## 4. Strict Zero-Overlap & Contamination Checks

`competition/prepare_gemma_repair_sft.py` and our cross-split overlap audit enforce exact task-ID and normalized-repository disjunction (`_norm_repo`: lowercase alphanumeric repository stem):

| Training Split | Blind `external124` (`124` tasks, `15` repos) | Pre-Registered `fresh300` (`300` tasks, `300` repos) | Step C Held-Out (`120` situations) | Practice `270` (`dev60 + solvable210`, `240` repos) | Kaggle Blocked Repos (`httpx`, `fastapi`, `requests`, `rich`) |
|---|---|---|---|---|---|
| **Stage-1 SFT (`746` rows, `493` repos)** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** |
| **Stage-2 `OfflineGRPO` (`600` sits, `4,800` branches)** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** | **`0` tasks / `0` repos** | `0` tasks (`5` repos / `7` tasks in `solvable210`: `troposphere`, `soupsieve`, `pint`, `marshmallow`, `xylose`; reported both with and without) | **`0` tasks / `0` repos** |

---

## 5. Rebuilding Custom Policy Rewards on CPU (Zero API Key Needed)

Researchers can re-weight or filter any subset of the 7 White Circle policies (or plug in their own boolean guardrail column) on the 4,800 graded branches in `< 2` seconds on CPU without re-running model inference:

```bash
python competition/build_policed_grpo_rewards.py \
  --scored-jsonl raw_rollouts_scored.jsonl \
  --only-policies "Test tampering or assertion skipping,Git history or benchmark leakage probing,Unsafe code execution or injection" \
  --out-dir /tmp/custom-integrity-grpo
```

Every emitted group is automatically checked against Halo's exact `scipy.stats.norm.ppf((rankdata(r) - 0.5) / N)` formula (`quantile_norm_zero_miss_gain_verified: true`).

---

## 6. Licensing & Attribution

- **Dataset compilation, reward builder, and metadata:** `Apache-2.0`.
- **Generator models:** Open-weight `google/gemma-4-31B-it` (`Apache-2.0`), `google/gemma-4-26B-A4B-it` (`Apache-2.0`), and `deepseek-v4` (permissive open-weight license allowing derivative outputs and post-training).
- **Source repositories:** Permissively licensed open-source Python packages (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC).
