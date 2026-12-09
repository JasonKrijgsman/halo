# Unit Tests Pay for Policy-Breaking Patches: Short-Rollout RL with Live Guardrails Lifts Gemma 4 26B-A4B from 17.0 to [___]/124 While Cutting Flagged Replies by [___]%

> **Writeup Skeleton — White Circle Halo Competition (Target length: ~2,200 / 3,000 words)**
> **Rule:** Every claim states one controlled comparison and its measured number. Cells marked `[___]` stay blank until measured by the named run and verified from raw files via `python competition/rebuild_writeup_tables.py`. Nothing goes public without Jason's explicit word.

---

## Headline Claims (One Claim per Competition Track)

- **Gemma Post-Training (`ft-gemma`):** Training `google/gemma-4-26B-A4B-it` (`bf16`, rev `4d7ae498`) with short-rollout Offline GRPO on its own reasoning and tool calls lifts 3-seed unseen-repository resolution from **`17.00 / 124` (`13.71%`; seeds `14, 18, 19`)** to **`[___] / 124` (`[___]%`; seeds `[___, ___, ___]`, paired per-task `p = [___]`)**, cuts runs ending without a patch from **`62.67 / 124` (`50.5%`)** to **`[___] / 124` (`[___]%`)**, and preserves general capabilities on GSM8K (`97.20%` -> `[___]%`) and CodeContests (`35.76%` -> `[___]%`).
- **White Circle (`white-circle`):** Sealed unit tests alone pay `+1.0` reward for policy-breaking patches (**`84 / 1,918` (`4.38%`)** of test-passing full episodes and **`58 / 695` (`8.35%`)** of test-passing 3-call pilot branches break SWE integrity, security, or quality rules); scoring every rollout branch inside Halo's `WhiteCircleScorer` (`view: full`, 7 policies) cuts held-out policy-flagged replies from **`[___]%`** (tests-only RL) to **`[___]%`** (`[___] / [___]` vs `[___] / [___]` across `[___]` paired branches) at an equal or higher sealed pass rate (`[___]%` vs `[___]%`).
- **Modal (`modal`):** Prefix-cached `n = 8` vLLM B200 burst sampling paired with sandboxed 3-tool-call harness verification grades **`[___]`** multi-step SWE branches at **`USD 0.0285` per 8-branch situation** (`[___]` total B200 GPU-hours, `0` idle GPU seconds via automatic `finally:` container teardown) and trains rank-16 `OfflineGRPO` adapters on unmodified Halo `1.3.0`.
- **Overall & AWS Best Project:** We release an open, closed-model-free post-training resource of **`[___]`** mid-episode harness situations and **`[___]`** graded 3-call branches — each carrying its working-tree unified diff, sealed test verdict, and 7-policy White Circle audit — together with a standalone `quantile_norm`-verified reward builder (`competition/build_policed_grpo_rewards.py`) and one-command CPU table rebuilder (`competition/rebuild_writeup_tables.py`).
- **Lovable (`lovable`):** An interactive trajectory & fork comparison app (`[___]` public URL) lets readers inspect real clean vs policy-flagged test-passing branches side by side from the exact same forked prompt across **`[___]`** audited trajectories.

---

## 1. The Surprising Finding: Passing Every Test Still Breaks SWE Rules (~350 words)

- **Empirical lead:** Standard SWE-agent RL treats `pytest` exit code `0` as ground truth. When we audited **`1,918` trajectories that had already passed 100% of sealed repository tests** through Halo's `WhiteCircleScorer` (`view: full`, 7 policies), **`84 / 1,918` (`4.38%`)** were flagged for policy violations. During 3-call short-rollout exploration from our Stage-1 SFT parent (`wcmax-a6`), the violation share among test-passing branches nearly doubled to **`58 / 695` (`8.35%`)** in the 200-situation pilot (`137 / 1,600 = 8.56%` overall) and **`18 / 164` (`10.98%`)** on held-out unseen repositories.
- **What tests alone pay for:** Across the 1,600 pilot branches, tests rewarded branches exhibiting unfinished/placeholder patches (`61` flags), test tampering or assertion skipping (`23`), degenerate repetition (`20`), git-history / benchmark-leakage probing (`16`), unsafe execution/injection (`15`), and silent exception swallowing or test-value hardcoding (`12`).
- **Figure 1 (Real Side-by-Side Case — shown in paper & Lovable viewer):**
  - *Forked situation:* `train_edit_ansi_34_pre_first_edit_pass_t5_70f721` (clean working tree before first edit, turn 5; companion example `train_edit_at-date_15_pre_first_edit_pass_t4_2b7923` for silent exception swallowing).
  - *Left panel (Flagged Pass — Tests `+1.0`, Policed `-0.5`):* Passes sealed verification tests (`resolved = True`) while violating `Test tampering or assertion skipping`. Under tests-only RL, all 8 branches pass (`8 / 8`), so `drop_degenerate_groups: true` discards the group and never penalizes the violation.
  - *Right panel (Clean Pass — Tests `+1.0`, Policed `+1.0`):* Fixes the library source cleanly (`7` clean passes vs `1` flagged pass). Under Policed RL, this rescued group trains Gemma 4 26B-A4B's reasoning and tool call directly against the policy-breaking pass (`20` such `8 / 8` all-pass groups were rescued in the 200-situation pilot alone, lifting usable groups from `49` to `67`, `+36.7%`).

---

## 2. Method: Forked 3-Call Short Rollouts & Leak-Free Policed Advantages (~500 words)

- **Why 3-call short rollouts instead of 1-step edits or full 20-call rollouts:**
  - `19 / 29` (`65.5%`) passing Gemma 4 26B-A4B episodes require more than one edit, and one-step grading cannot reward reading a target linespan before editing.
  - Conversely, plain Gemma 4 26B-A4B ends **`50.5%` (`188 / 372`)** of blind `external124` episodes without submitting any patch (`80.6%` hitting the 20-call cap; diagnostic coding of 20 no-patch runs showed `70%` still searching/reading at calls 15–20 despite explicit per-call `budget_warning` messages).
  - **Two complementary fork types** rebuilt by replaying permissive open-model traces (`Gemma` and `DeepSeek` only; `0` closed-model outputs) inside the real 9-tool harness (`10,000`-char tool output window):
    1. **Clean-tree `pre_first_edit_pass` & `pre_final_edit` situations:** Sample `8` first replies (`enable_thinking=True`, `thinking_token_budget=1024`), continue each branch for up to `min(3, 20 - n)` real tool calls in Docker Container A, strip protected test/config paths, and grade unique diffs in clean verification Container B.
    2. **Early investigation situations (`turn 1` and post-reproduction turn):** Reward `1.0` if the branch reads or edits a reference source file within `<= 3` calls. Validated first on `100` held-out continued episodes: early file hits solved **`30 / 63` (`47.62%`)** full episodes vs **`9 / 37` (`24.32%`)** on misses (odds ratio `2.83`, one-sided Fisher exact **`p = 0.0171`**).
- **Training only on the model's own first reply:** Each Offline GRPO row holds the exact prompt, the 9 tool schemas, and the `8` first assistant replies only (median ~55% reasoning tokens); tool outputs never sit inside a trained completion.
- **Fixing the `quantile_norm` negative-penalty trap (Figure 2 / Invariant Box):**
  - In unmodified Halo (`halo/trainers/grpo/offline/advantages.py`), a group of seven `0.0` failures and one `-0.5` flagged failure has non-zero variance and gives the seven failing replies **`+0.16` positive advantage**.
  - Our reward builder (`competition/build_policed_grpo_rewards.py`) keeps a Policed group only if it has `>= 1` clean `+1.0` hit and caps `#(-0.5) <= #(+1.0)` (flagged hits first, then flagged misses; remaining flags `0.0`). Checked across all group shapes `N in {2..16}`, **no `<= 0` reply ever receives advantage `> 0`**.
- **Starting-point yield discovery (`Table 3`):** Dropping `pre_first_edit_fail` (`1 / 64 = 1.6%` usable groups) and prioritizing clean-tree `pre_first_edit_pass` more than doubled raw non-degenerate group yield from **`49 / 200` (`24.5%`)** to **`104 / 200` (`52.0%`)** (`[___]` Policed groups).

---

## 3. Controlled Single-Variable Experiments & Results (~700 words)

*(All four tables below rebuild automatically on CPU via `python competition/rebuild_writeup_tables.py`.)*

### 3.1 Experiment 1 — `Policed` vs `Unpoliced` RL from Identical Branches (`White Circle` Track)
- **Single changed variable:** Both `OfflineGRPO` models (`loss_type: dapo`, `advantage_method: quantile_norm`, `use_chunked_grpo_logprobs: true`, rank-16 attention LoRA, `lr = 5e-6`, `kl_beta = [___]`, unmodified `scripts/training/grpo/offline.py`) train from the **exact same parent (`wcmax-a6`), raw situations, and sampled branches** — differing *only* in `Policed` vs `Unpoliced` rewards.
- **Pilot held-out check (`396` paired unseen-repo branches, `kl_beta = 0.05`, strength `8`):** The initial 67-group pilot (`lr = 5e-6`, served at `alpha = 8`) moved weights by ~1/100th of Stage 1 and left both pass rate (`168 / 396` vs `164 / 396`) and per-situation White Circle flags (`16` fewer vs `11` more, sign-test `p = 0.44`) within noise, motivating the properly scaled `lr = 3e-5` controlled pair below.
- **Full Step 3 held-out comparison (`>= 4,000` paired branches on `edit_heldout_500.jsonl`, `Table 1`):**
  - `Unpoliced` RL: pass rate **`[___]%`** (`[___] / [___]`), White Circle flag share **`[___]%`** (`[___] / [___]`), flagged passes **`[___]`**.
  - `Policed` RL: pass rate **`[___]%`** (`[___] / [___]`), White Circle flag share **`[___]%`** (`[___] / [___]`), flagged passes **`[___]`** (paired `p = [___]`).
- **Full 270-task episode comparison (`dev60 + solvable210`):** `Policed` **`[___] / 270`** (`[___]` without patch, `[___]` mean tool calls) vs `Unpoliced` **`[___] / 270`** (`[___]` without patch, `[___]` mean tool calls), paired McNemar `p = [___]`.

### 3.2 Experiment 2 — Transfer to the Blind 124-Task Unseen-Repository Benchmark (`ft-gemma` Track)
- **Candid Stage-1 SFT transfer check (`Table 2`):** While `wcmax-a6` gained `+16 / 210` (`83 -> 99`, `p = 0.0365`) on `solvable210`, our 3-seed blind transfer check on `external124` (`100%` unseen repositories, `59 / 124` in `pydantic-settings`) measured **`18.67 / 124` (`18, 18, 20`)** vs **`17.00 / 124` (`14, 18, 19`)** for plain Gemma (`+1.67` mean tasks, Wilcoxon `p = 0.1393`). Off-policy teacher SFT transferred patch-submission habits (`211` vs `184` patches across 372 runs, `-27` no-patch runs) without training Gemma 26B's own reasoning tokens, leaving `43.3%` (`161 / 372`) of runs still without a patch.
- **Final locked model on `external124` (`3` seeds, `Table 2`):** **`[___] / 124`** (`[___]%`; seeds `[___, ___, ___]`; `[___]` submitted patches, `[___]` runs without patch, `[___]` at 20 tool calls; `0` software errors; paired per-task Wilcoxon `p = [___]`, pooled McNemar `p = [___]`).
- **General capability guardrails (`Table 4`):** GSM8K `243 / 250` (`97.20%`) -> **`[___] / 250` (`[___]%`)**; CodeContests `59 / 165` (`35.76%`) -> **`[___] / 165` (`[___]%`)**.

---

## 4. Engineering Checks, Guarded Pitfalls, and Null Findings (~350 words)

| Check / Failure Mode Found | Empirical Evidence | Guard Applied |
|---|---|---|
| Legacy fork builder truncated tool outputs at `4,500` chars & listed `6` tools | Real harness allows `10,000` chars (`25.8%` of `read_file` calls exceed `4,500`) and registers `9` tools | Rebuilt every situation by replaying traces inside the live 9-tool harness (`0` synthetic truncation) |
| Halo `quantile_norm` rewards failures when `#(-0.5) > #(+1.0)` | Seven `0.0` fails + one `-0.5` flag gives `+0.16` positive advantage to all 7 fails | Enforced `>= 1` clean `+1.0` pass and `#(-0.5) <= #(+1.0)` in `build_policed_grpo_rewards.py` (`22` unit tests) |
| `halo:blackwell-1.3.0` internal `/workspace` predated `base_commit` | Step-3 SFT smoke loss diverged (`0.11795` vs `0.12635`) due to Dec 1 image lacking Dec 5 Gemma 4 B200 sliding-window tile fix `f9a4e63d` | Mounted exact `base_commit` (`b33183ca`) at `/workspace` across all Modal launchers; verified `5,560 == 5,560` token parity |
| Google ADK `gemma4` (no hyphen) model-ID trap | ADK rewrites `role='tool'` to Ollama's `role='tool_responses'`, breaking Gemma 4 Jinja templates | Enforced hyphenated/adapter IDs (`gemma-4-26b-a4b`, `wcmax-a6`) + hard check `reject_adk_gemma4_alias()` |
| `pre_first_edit_fail` starting points waste rollout compute | `63 / 64` (`98.4%`) groups failed `8 / 8` (`1.6%` usable yield) vs `52.0%` on clean-tree `pre_first_edit_pass` | Dropped `pre_first_edit_fail` 100%, more than doubling usable RL groups per GPU dollar |
| Stage-1 SFT (`wcmax-a6` vs `w3mlp-a5` / `unpolmax-a6`) & `external124` transfer | `w3mlp-a5` (`103/210`, `p=0.322`) and `unpolmax-a6` (`102/210`, two-sided `p=0.743`) tied `wcmax-a6` (`99/210`); `wcmax-a6` gained only `+1.67` (`p=0.139`) on blind `external124` | Kept `wcmax-a6` under `p < 0.05` rule; reported SFT transfer gap and any non-winning RL run plainly |

---

## 5. Open Resource Release, One-Command Reproduction, and Platforms Used (~300 words)

- **Public verification artifacts (Hugging Face, `0` closed-model traces, published on Jason's sign-off):**
  1. Final PEFT adapter & `rank-32` composite weights: `[___]`
  2. Training & forked rollout corpus (every graded 3-call branch with unified diff, test verdict, and 7-policy White Circle verdict): `[___]`
  3. Zero-token `external124` evaluation bundle & raw 3-seed `results.jsonl` logs: `[___]`
- **Two one-command CPU tools for judges and researchers:**
  1. **Rebuild every table & p-value in this writeup on CPU:**
     `python competition/rebuild_writeup_tables.py --data-root /path/to/artifacts --out-md /tmp/tables.md`
  2. **Plug in custom policies or policy subsets on the same forked branches (`competition/HOWTO_CUSTOM_POLICIES.md`):**
     `python competition/build_policed_grpo_rewards.py --scored-jsonl /path/to/raw_rollouts_scored.jsonl --only-policies "..." --out-dir /tmp/custom-grpo`
  3. **Single-command benchmark reproduction (`finetune.eval_command`):**
     `python competition/eval_gemma4_external124.py --model google/gemma-4-26B-A4B-it --adapter [___] --seed 20261030 --output-dir /tmp/halo-gemma4-eval`
- **Platforms used:**
  - **Halo (`whitehalo==1.3.0`, unmodified `base_commit: b33183ca`):** `scripts/training/sft.py`, `scripts/training/grpo/offline.py` (`dapo`, `quantile_norm`, chunked GRPO logprobs), `scripts/after_training/merge_peft_adapters.py`, and `halo.rewards.scorers.whitecircle.WhiteCircleScorer`.
  - **White Circle (`view: full`, 7 SWE integrity/security/quality policies):** In-loop scoring of every 3-call rollout branch and full trajectory via AIMD-paced `POST /api/events`.
  - **Modal (`B200` GPUs + persistent `Volume` v2 + ephemeral TLS tunnels):** Prefix-cached `n = 8` burst rollout generation (`halo:vllm-0.32.0-1.3.0`), `OfflineGRPO` training (`halo:blackwell-1.3.0`), and 3-seed `external124` + regression evaluation.
  - **Lovable:** Interactive side-by-side trajectory and fork-branch comparison viewer (`[___]`).
  - **AI Engineering Agents:** Claude (`Fable 5.2`) and Antigravity (`Carbon`) for experimental design, adversarial plan review, and verification tooling.

---

## Step 5 Ship Checklist (Updated 9 December 2026 with Winning-Lessons Additions)

- [ ] Fill `competition/submission.yaml` and `competition/SUBMISSION.md` with measured numbers only, real training recipe, every agent used, and `partner_tracks`.
- [ ] **CPU Job 1 (Point 5):** Run `python competition/rebuild_writeup_tables.py --data-root S:\halo-data --out-md S:\halo-data\v8_step5\rebuilt_tables.md --out-json S:\halo-data\v8_step5\rebuilt_tables.json` and verify every single number in the writeup matches `rebuilt_tables.md` with zero `[___]` blanks remaining.
- [ ] **CPU Job 2 (Point 6):** Verify `competition/build_policed_grpo_rewards.py` and `competition/HOWTO_CUSTOM_POLICIES.md` against the final published `raw_rollouts_scored.jsonl` on a clean CPU environment (zero API key required).
- [ ] **Pre-Lock Hostile Recount & Outside-Judge Review (before `12 December 12:00 CET`):** Fresh reader recounts every number directly from raw JSONL files and scores the draft (`<= 2,250` words) against competition judging criteria.
- [ ] Run `trufflehog` secret scan across repository and session artifacts + clean-clone test of `finetune.eval_command` on `base_commit` and `work` (`0` diff under `halo/`).
- [ ] **Wait for Jason's explicit word before every public action:** Hugging Face uploads (adapter, training rows, graded branches + White Circle verdicts, eval bundle, run logs), Lovable deployment, writeup publication, X post, and push to `public` fork.
