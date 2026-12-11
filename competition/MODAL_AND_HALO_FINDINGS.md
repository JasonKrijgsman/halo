# Modal B200 Burst Engineering & Upstream Halo Technical Findings

**Track:** `ft-gemma` · **Partner Tracks:** `modal`, `white-circle`, `lovable`  
**Team lead:** `@JasonKrijgsman` · **Base Commit:** `b33183caa566f75af85d7d9d71b53f28ac91bd47` (`0` modifications under `halo/`)

> **Verification rule:** Every number below is verified directly from raw JSON receipts and run logs on disk (`S:\halo-data\v8_step1\`, `S:\halo-data\v8_step3\`, and unmodified `halo/` source files). Upstream issue filing waits for Jason's explicit authorization.

---

## Part I — Modal Best-Use Showcase (Lane D): 5 Concurrent Models & 4,608 Graded Sandboxed Branches on 1 Shared Modal B200 for USD 9.45

### 1. Architecture: Multi-LoRA B200 Burst Inference + Immediate Zero-Idle GPU Teardown

Full 20-tool-call SWE-agent episodes spend over 85% of wall-clock time inside CPU `pytest` sandboxes or re-reading repository trees, making naive single-episode online RL prohibitively expensive on frontier MoE models. In `competition/modal_v8_rollouts.py`, `competition/modal_stage2_rl.py`, and `competition/modal_eval_b200.py`, we designed a **decoupled Modal B200 burst architecture**:

1. **5 Models Served Simultaneously on 1 Shared Modal B200 (`serve_b200_rollout_engine`):**
   - Container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` attached to persistent Modal `Volume` v2 (`halo-gemma4-runs` at `/mnt/halo`) and exposed via ephemeral TLS tunnel (`modal.forward(8000)`).
   - Base trunk loaded once in `bfloat16` (`48.07 GiB` across 11 safetensors shards loaded in `20.67 s`, full Triton MoE + Punica LoRA CUDA-graph compilation ready in `222.1 s`): `/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6`.
   - Four `2 x 2` Stage-2 rank-16 LoRA variants (`{Policed, Unpoliced} x {alpha=16, alpha=32}`) hot-mounted simultaneously on the same B200 via Punica GPU kernels (`--enable-lora --max-loras 8 --max-lora-rank 32 --moe-backend triton --enable-prefix-caching --max-model-len 32768 --max-num-seqs 64 --gpu-memory-utilization 0.88`):
     - `gemma-4-26b-a4b` (`wcmax-a6` parent),
     - `pol_a16` (`v8_stepb_3e5-policed-r16/.../alpha-16`),
     - `pol_a32` (`v8_stepb_3e5-policed-r16/.../alpha-32`),
     - `unpol_a16` (`v8_stepb_3e5-unpoliced-r16/.../alpha-16`),
     - `unpol_a32` (`v8_stepb_3e5-unpoliced-r16/.../alpha-32`).
2. **Hard Dollar-Cap Enforcement & Zero-Idle `finally:` GPU Teardown:**
   - Each Modal launch converts `--usd-cap` into an exact B200 container lifetime bound (`max_life`) and tears down the remote B200 container via `stop_q.put("STOP")` inside `finally:` **before** CPU-only `WhiteCircleScorer` (`view=full`, 7 policies) begins (`modal_v8_rollouts.py:278-291`), guaranteeing **`0` idle B200 GPU seconds** during guardrail API scoring.
3. **Exact `base_commit` `/workspace` Mount Hygiene on Modal (`workspace_mount_diagnosis.json`):**
   - A 3-step `1x B200` A/B smoke check (`modal_stage2_rl.py:compare_workspace_smoke`) caught that `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` ships tag `v1.3.0` (`2026-12-01`, `sft.py` SHA-16 `22b192b0451d3c5f`) inside its built-in `/workspace`, whereas `base_commit` (`b33183caa566f75af85d7d9d71b53f28ac91bd47`, `2026-12-05`, `sft.py` SHA-16 `77ce469efdbdd446`) includes `157` upstream commits (`+13,652 / -638` lines), notably `f9a4e63d` (Gemma 4 B200 `sdpa_flex_sliding` tile sizing), `017c1643` (cached low-precision weight version advance), and `f7d345ae` (over-budget thinking-prompt GRPO row drop). Steps 1 and 2 SFT losses matched to 17 decimal places (`0.10485496371984482`, `0.10833864659070969`) before diverging on Step 3 (`0.126353` vs `0.117950`). Mounting our unmodified `base_commit` checkout at `/workspace` across all Modal training functions eliminated image-drift completely.

---

### 2. `[vllm-load 10s]` Telemetry Diagnosis: Exposing Host Starvation and Lifting B200 Throughput 4.6x

During our initial 200-situation rollouts (`--workers 10`, `--max-num-seqs 32`, `newmix_first200_rollouts/modal_rollouts.log:414-480` and `edit_pilot_rollouts/modal_rollout.log:382-440`), vLLM engine logs revealed that the rented Modal B200 was **starved by host Docker container setup and `pytest` grading**:
- Active requests at 10-second snapshots sat at **`0–2` running requests** (`0.0%–0.7%` GPU KV cache usage), holding generation throughput down to **`428.7 tok/s`** (`125.1–428.7 tok/s` range, `90.7%` prefix cache hit rate) and requiring `5,303.7 s` of B200 time for `1,600` branches (`USD 0.0285` per 8-branch situation).

We instrumented an in-container 10-second Prometheus `/metrics` scraper (`_sample_vllm_load()` in `modal_v8_rollouts.py:128-144`, logging `[vllm-load 10s] t=... running=... waiting=...`) and raised host rollout concurrency to **`--workers 24`** alongside vLLM **`--max-num-seqs 64`** (`--gpu-memory-utilization 0.88`).

| Metric (1x Modal `B200`, `vLLM 0.32.0`, `bf16`, `n=8` branches) | Before Fix (`newmix_first200`) | After Fix (`stepc_heldout_120`, 5 Models) | Measured Improvement |
|---|---|---|---|
| Host worker concurrency / vLLM `max_num_seqs` | `--workers 10` / `32` | **`--workers 24` / `64`** | `+2.4x` workers / `+2.0x` batch slots |
| Active vLLM requests (`[vllm-load 10s]`) | `0–2` running (`0` waiting) | **`20–22` steady-state** (`17.25` mean across all `463` 10s samples including model-handoff tails; **`64` peak** on `n=8` burst prefill) | **`~15x` higher GPU batch occupancy** |
| Prefix cache hit rate (`~5.5k`-token shared history) | `90.7%` | **`91.8%`** | Shared prompt prefill amortized across 8 branches |
| Peak / steady vLLM generation throughput | `428.7 tok/s` | **`1,967.7 tok/s`** | **`4.59x` (`4.6x`) tok/s speedup** |
| End-to-end wall time per `960` graded 3-call branches | `3,068.8 s` (`5,114.6 s` for `1,600`) | **`887.9 s`** (`wcmax-a6`), **`936.6 s`** (`pol_a32`), **`999.0 s`** (`unpol_a16`) | **`3.46x` faster end-to-end branch grading** |
| Modal B200 billed cost | `USD 0.0285` / situation (`1,600` branches) | **`USD 9.45` total for `4,608` graded branches (`576` situations across 5 models)** | **`USD 0.01641` / situation (`USD 0.00205` / branch)** |

In a single `4,867.5 s` (`81.1`-minute) B200 session (`stepc_heldout_120/modal_rollouts.log:1144`, `STATE_LEDGER.md` Section 3), one Modal B200 concurrently served all 5 models (`wcmax-a6`, `pol_a16`, `pol_a32`, `unpol_a16`, `unpol_a32`) and graded **`4,608` multi-step Docker-verified SWE branches** for **`USD 9.45`** (`pol_a32`: `774 -> 807 / 960` passes, `+3.44 pp`, two-sided sign-test `p = 0.0186`; no-edit branches cut by one third `108 -> 72`, `p = 0.00031`). Subsequent `100%` White Circle scoring across all `4,608` branches (`STATE_LEDGER.md` Section 8) audited `95 / 960` (`9.90%`) flagged on `parent` (`83 / 774 = 10.72%` of passes), `88 / 960` (`9.17%`) on `pol_a16`, `89 / 960` (`9.27%`) on `unpol_a16`, `92 / 960` (`9.58%`) on `pol_a32` (`77 / 807 = 9.54%` of passes), and `82 / 768` (`10.68%`) on `unpol_a32` (`70 / 658 = 10.64%` of passes).

---

### 3. Co-Served Modal B200 1-Token Patch Judge Pipeline: Halo SFT + 4-Way Evaluation (`4,554` Prompts) for USD 4.14

To build and verify a Docker-free patch verifier (`competition/modal_patch_judge.py` + `competition/eval_gemma4_patch_judge.py`) at minimum GPU cost:
1. **CPU-First `DatasetDict` Staging (`0` GPU Seconds):** `prepare_hf_dataset_on_cpu()` materializes the `7,668`-row (`< 4,000`-token) pure-Gemma training set and `1,533`-row (`200`-repo) held-out validation set onto `/mnt/halo` using a 4-CPU container before booting any B200.
2. **Single-Pass Halo SFT (`1,584.93 s` on `1x B200`):** Runs unmodified `scripts/training/sft.py` (`competition/configs/sft-gemma4-26b-a4b-patch-judge-lora.yaml`, rank-16 LoRA, `checkpoint-480`).
3. **Co-Located Loopback Multi-LoRA 1-Token Scoring (`290.02 s` total B200 time, `0` WAN Tunnel Latency):** Instead of streaming `4,554` prompts across a transatlantic TLS tunnel, `score_patch_judge_on_b200` boots `vllm serve` (`--max-model-len 4096 --enable-lora`) and executes `eval_gemma4_patch_judge.py` inside the **same B200 container over `http://127.0.0.1:8000/v1/completions`** (`max_tokens=1`, `logprobs=20`), scoring all `2,277` test rows (`val_200repos` + `test_external124_744`) on plain `google/gemma-4-26B-A4B-it` in **`22.72 s`** and on the trained LoRA judge in **`33.11 s`** (**`81.6 prompts/s`** active throughput) for a total verified Modal charge of **`USD 4.1423`** (`AUROC 0.5486 -> 0.7782` on `200` unseen repos; `0.7017 -> 0.8816` on `external124`; `26.00 / 124` Best-of-3 on `wcmax-a6`).

---

## Part II — Upstream Halo Technical Findings (Lane H)

All three findings below were verified against unmodified Halo `1.3.0` (`base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`) and resolved entirely in user-space (`competition/`) so `git diff halo/` remains empty.

---

### Finding 1: `OfflineGRPO` `quantile_norm` Positive-Advantage Leak on Negative-Penalty Groups

- **Where in `halo/`:** `halo/trainers/grpo/objective/advantages.py` (`_quantile_norm`, lines 36–39; `degenerate_group_mask`, lines 215–230) and `halo/trainers/grpo/offline/group_rows.py` (`tokenize_offline_grpo_rows`, lines 45–47).
- **Mechanism:** In verifiable RL with safety, format, or code-quality guardrails, standard reward shaping pairs binary task success (`+1.0` pass, `0.0` fail) with a negative penalty (`-0.5`) on policy-breaking replies. When a group of $N = 8$ completions contains zero passes, seven clean failures (`0.0`), and one policy-flagged failure (`-0.5`) — i.e., `rewards = [0, 0, 0, 0, 0, 0, 0, -0.5]`:
  1. `drop_degenerate_groups: true` (`max(rewards_list) == min(rewards_list)`) **retains** the group because `0.0 - (-0.5) = 0.5 > 0`.
  2. `_quantile_norm` computes `uniform_scores = (stats.rankdata(rewards) - 0.5) / len(rewards)` and `stats.norm.ppf(uniform_scores)`:
     - `-0.5` receives rank `1` $\implies u = 0.5 / 8 = 0.0625 \implies A(-0.5) = -1.534121$.
     - All seven `0.0` failing replies tie across ranks `2..8` (average rank `5.0`) $\implies u_0 = (5.0 - 0.5) / 8 = 0.5625 \implies$ **`A(0.0) = +0.157311` positive advantage** (and `+0.516575` if `best_completion_emphasis="auto"`; at $N = 13$, $u_0 = 7/13 \implies A(0.0) = +0.096559$; with two `-0.5` penalties `[0, 0, 0, 0, 0, 0, -0.5, -0.5]`, $A(0.0)$ jumps to **`+0.318639`**).
  3. Notice that `_z_norm` ($A(0.0) = +0.3534$), `_minmax` ($A(0.0) = +1.0$), and `_quantile_uniform` ($A(0.0) = +0.1429$) suffer the same sign inversion whenever $\max(r) = 0$ and $\min(r) < 0$, and `_quantile_norm` additionally leaks positive advantage to `0.0` misses even when clean `+1.0` hits exist whenever `#(-0.5) > #(+1.0)` (for example, `[1.0, 0, 0, 0, 0, 0, -0.5, -0.5]` gives `0.0` misses average rank `5.0` $\implies A(0.0) = +0.157311$).
- **Closed-Form Necessary & Sufficient Invariant (`competition/build_policed_grpo_rewards.py`):**
  For any group of size $N = n_+ + n_0 + n_-$ with $n_+ = \#(+1.0)$, $n_0 = \#(0.0) > 0$, and $n_- = \#(-0.5)$, the tied zero-reward replies occupy ranks $(n_- + 1)\dots(n_- + n_0)$ with average rank:
  $$\bar{r}_0 = \frac{(n_- + 1) + (n_- + n_0)}{2} = \frac{N + (n_- - n_+) + 1}{2} \implies u_0 = \frac{\bar{r}_0 - 0.5}{N} = \frac{1}{2} + \frac{n_- - n_+}{2N}.$$
  Therefore, **$\Phi^{-1}(u_0) \le 0$ if and only if $n_- \le n_+$ (`#(-0.5) <= #(+1.0)`)**.
- **Verified User-Space Fix:** `build_policed_group_rewards()` (`competition/score_v8_whitecircle.py:64-92` & `competition/build_policed_grpo_rewards.py`) retains a Policed group only if $n_+ \ge 1$ and assigns `-0.5` to at most $n_+$ flagged branches (flagged passes first, then flagged misses; any additional flagged branches receive `0.0`). Exhaustively verified in `competition/test_v8_reward_invariants.py` across every 4-part composition $(n_+, n_{\text{flag\_pass}}, n_{\text{flag\_fail}}, n_0)$ for all group sizes $N \in \{2\dots 16\}$, no reply with $r \le 0$ ever receives $A > 0$, while `8/8` all-pass groups with a policy-flagged cheat (`[1, 1, 1, 1, 1, 1, 1, -0.5]`) are cleanly rescued (`25` all-pass groups rescued across our 400 edit situations).

---

### Finding 2: `positive/kl_mean ~ 0.0015` bf16 MoE Routing Noise-Floor Diagnostic on 26B MoE LoRA GRPO

- **Where in `halo/`:** `halo/trainers/grpo/offline/trainer.py` (`_record_sign_metrics`, lines 466–491) and `examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-gsm8k.yaml` (`learning_rate: 5.0e-06`).
- **Empirical Finding:** When we ran 1-epoch rank-16 attention LoRA `OfflineGRPO` (`lora_alpha = 32`, `kl_beta = 0.05`) on `Gemma 4 26B-A4B` at the example recipe's `learning_rate = 5.0e-6` (`67` optimizer steps), Halo's logged `positive/kl_mean` sat flat at **`0.0012–0.0017` (`~0.0015`)** from step 3 to step 67 — never growing as weights accumulated updates — and produced zero measurable behavioral change on `396` held-out branches (`168 / 396` vs `164 / 396` parent passes; per-situation White Circle flags `16` better vs `11` worse, sign-test `p = 0.44`).
- **Root Cause:** As noted in `agent-docs/models/gemma4.md:78`, `Gemma 4 26B-A4B` router logits sit near `0.02–0.06` with thin top-$k$ margins in `bfloat16`. Between the PEFT-wrapped policy forward and PEFT's adapter-disabled reference forward (`with self._reference_policy()`), minor bf16 rounding/expert-tie perturbations create a stationary **`~0.0015` nat noise floor** on `kl_mean`. Under full-parameter fine-tuning `lr = 5e-6` moves all 26B weights, whereas on a 4-projection attention LoRA (`r = 16`, served at `alpha = 8..32`), `67` steps at `5e-6` displaces effective weights by `< 2%` of Stage-1 SFT (`lr = 2e-4`), remaining buried inside the `0.0015` KL floor.
- **Verified Calibration (`S:\halo-data\v8_step3\stepb_training_3e5\stepb_health_report.json`):** Raising LoRA `OfflineGRPO` to **`lr = 3.0e-5`** with `gradient_accumulation_steps = 8` (`1` full 8-branch group per step, `1.0` epoch, `kl_beta = 0.05`, `min_log_prob = -3.0`) cleanly cleared the noise floor without instability (`0` non-finite losses across `470` logged steps):

| Run (`1x Modal B200`, `r=16`, `kl_beta=0.05`) | Learning Rate | Logged Steps | `positive/kl_mean` (Last 20 / All) | `negative/kl_mean` (Last 20 / All) | Last-20 `grad_norm` | Held-Out Behavioral Shift (`Step C`) |
|---|---|---|---|---|---|---|
| Pilot Policed (`v8_step2`) | `5.0e-6` | `67` | `~0.0015` (flat noise floor) | `~0.0015` | — | None (`168/396` vs `164/396`, `p = 0.44`) |
| **Step B Policed (`v8_stepb_3e5_policed`)** | **`3.0e-5`** | **`244`** | **`0.016785` / `0.019434`** (`11.2x` floor) | **`0.001971` / `0.002441`** | `0.2587` | **`774 -> 807/960` passes (`p = 0.0186`), `-33%` no-edit (`p = 0.00031`)** |
| **Step B Unpoliced (`v8_stepb_3e5_unpoliced`)** | **`3.0e-5`** | **`226`** | **`0.012436` / `0.018707`** (`8.3x` floor) | **`0.002115` / `0.002146`** | `0.2109` | **`774 -> 793/960` (`a16`) & `85.68%` (`a32`), `-33%` no-edit (`p = 0.0106`)** |

Notice how Halo's `clamp_negative_advantage_logps` (`min_log_prob = -3.0`) kept `negative/kl_mean` tightly anchored near **`~0.0020`** while `positive/kl_mean` moved cleanly into **`0.0124–0.0168`**, preserving `98.85%` valid Gemma-4 tool-call syntax (`-0.11 pp` vs parent).

---

### Finding 3: Gemma-4 Thinking + Tool-Call Chat-Template Token Parity (Issue `#433`) & Multi-Turn vLLM Serving

- **Where in `halo/`:** `scripts/training/grpo/offline.py` (`render_offline_grpo_row`, lines 41–53) and `halo/data/pipeline/prompt_completion.py` (`render_prompt_completions` / `tokenize_prompt_completions`).
- **Mechanism:** The HuggingFace Hub `google/gemma-4-26B-A4B-it` checkpoint (`rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) ships a `chat_template` that defaults `enable_thinking` to `false`. During vLLM tool-use inference, callers enable thinking per request via `chat_template_kwargs: {"enable_thinking": True}`, which injects `<|think|>\n` at the top of `<|turn>system\n` and appends `<|channel>thought\n` after `<tool_response|>` on generation prompts. However, `render_offline_grpo_row` in `scripts/training/grpo/offline.py` renders stored `(prompt, completions)` rows without passing `enable_thinking=True`. If a user runs `OfflineGRPO` on Gemma-4 thinking + tool-call trajectories using the default Hub tokenizer template, the rendered prompt omits `<|think|>\n` and `<|channel>thought\n`, breaking prefix subtraction and token alignment between the rollout engine and trainer (related to Halo issue `#433`).
- **Bit-Identical Parity Verification (`S:\halo-data\v8_step1\chat_template_token_parity.json`):**
  Pinning `competition/configs/gemma4-served-thinking.jinja` (`SHA-256: 9e1b46763390e2cfa967311edec8a24615948c47a2436256bb24bcfe0336ecfc`, Google's canonical Gemma-4 template with `enable_thinking | default(true)`) via `force_chat_template: true` and `tools_field: tools` in `OfflineGRPO` — and passing the identical `.jinja` file to `vllm serve --chat-template` — produced **exact bit-for-bit token parity**:
  - `served_prompt_tokens` (`vLLM /tokenize` with `add_generation_prompt=True`, `enable_thinking=True`): **`5,560`**
  - `halo_offline_grpo_prompt_tokens` (`tokenize_prompt_completions` with `joint_boundary=False`): **`5,560`**
  - `prompt_token_ids_bit_identical`: **`true`** (`5,560 / 5,560` token IDs identical)
  - `prefix_subtraction_exact`: **`true`** (prompt ends on `...<tool_response|><|channel>thought\n`; `42`-token completion begins immediately with `Read target function lines before editing.\n<channel|><|tool_call>call:read_file{...`).
- **Two Companion Multi-Turn Serving Guards (`vLLM 0.32.0`):**
  1. **`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`:** Required on `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`--tool-call-parser gemma4 --reasoning-parser gemma4`) so multi-turn SWE episodes that transition from tool calls to a final post-`submit_patch` natural-language summary turn are not rejected by strict tool-call validation.
  2. **Hyphenated Served Model Alias (`gemma-4-26b-a4b`, never `gemma4`):** LiteLLM / Google ADK matches the substring `"gemma4"` (without a hyphen) to rewrite OpenAI `role="tool"` messages into Ollama's `role="tool_responses"`, breaking standard Jinja `role == "tool"` forward-scans; `reject_adk_gemma4_alias()` in `competition/eval_gemma4_external124.py` enforces this invariant automatically at startup.
