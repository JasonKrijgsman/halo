# Lovable Interactive Writeup & Trajectory Viewer — Turnkey Build Specification (`Lane E`)

> **Deployment Rule (NON-NEGOTIABLE):** Do **NOT** deploy or publish to Lovable until final Spark numbers lock (`solvable210` / `fresh300` / final locked `external124` & regressions), `python competition/build_lovable_bundle.py` is re-run once on CPU to refresh `S:\halo-data\v8_step5\lovable_app_bundle\data\*.json`, and **Jason gives explicit sign-off**.

---

## 1. Architecture & Data Bundle Contract

The Lovable app is a **100% static, zero-backend, sign-in-free React + TypeScript + Tailwind + Recharts + Lucide** single-page research artifact. Every chart, table, p-value, and trajectory diff renders directly from the 5 deterministic JSON files generated on CPU by `competition/build_lovable_bundle.py`:

| Static Data File (`src/data/`) | Source Generator Function | Size | What It Powers |
|---|---|---:|---|
| `leaderboard_metrics.json` | `build_leaderboard_metrics()` | `~22 KB` | Practice `270` (`240` unseen repos), 3-seed blind `external124` (+ `pydantic-settings` repo split), Stage-1 ablations, GSM8K (`97.20%`) & CodeContests (`35.76%`) guardrails, `fresh300` manifest |
| `stepc_2x2_factorial.json` | `build_stepc_2x2_factorial()` | `~121 KB` | `2 x 2` (`Policed` vs `Unpoliced` x `alpha in {0,16,32}`) dose-response table, `-33.33%` no-edit reduction (`p = 0.000311`), `~90.8%` conditional pass rate given edit, `p = 0.845` zero policing tax, all `120` per-situation records |
| `whitecircle_policy_findings.json` | `build_whitecircle_policy_findings()` | `~44 KB` | `6,820` rollout branches + `1,918` full episodes audited with `WhiteCircleScorer(view=full)` across 7 policies (`8.35%–11.76%` of test-passing branches flagged), `quantile_norm` negative-penalty trap math, 3 real side-by-side clean vs flagged branches (`git log -n 5` leakage, test tampering, exception swallowing) |
| `modal_b200_telemetry.json` | `build_modal_b200_telemetry()` | `~57 KB` | All `463` 10-second `[vllm-load 10s]` samples (`0..4,867.5s`) across 5 Multi-LoRA models on 1 B200, `running=20–25` vs `0–2` pre-fix bottleneck, `1,968 tok/s` (`4.6x` speedup), `USD 9.45` for `4,608` sandboxed branches (`0` idle GPU seconds) |
| `failure_taxonomy.json` | `build_failure_taxonomy()` | `~5 KB` | `42 / 53 = 79.25%` *"had the fix in view by call 12 and did not act"*, calls `15–20` `budget_warning` diagnosis (`70%` still reading/searching), `55 / 70 = 78.57%` rushed wrong fixes at calls `19–20`, `pre_first_edit_pass` `2.12x` RL group-yield lift |

### One-Command Refresh After Final Spark Lock
```powershell
python competition\build_lovable_bundle.py --data-root S:\halo-data --out-dir S:\halo-data\v8_step5\lovable_app_bundle\data
python competition\rebuild_writeup_tables.py --data-root S:\halo-data --out-md S:\halo-data\v8_step5\rebuilt_tables.md --out-json S:\halo-data\v8_step5\rebuilt_tables.json
```

---

## 2. Visual Identity & UX Design Direction

- **Aesthetic:** Clean, high-contrast academic research interactive paper (Distill.pub / Anthropic Research / Linear engineering telemetry aesthetic) — crisp typography (`Inter` for prose/UI, `JetBrains Mono` for diffs, tool calls, commit SHAs, and p-values), subtle warm-slate light mode default with a header toggle for dark mode, generous whitespace, zero marketing fluff.
- **Persistent Top Header:**
  - Paper title: *"Unit Tests Pay for Policy-Breaking Patches: Short-Rollout RL with Live Guardrails for Gemma 4 26B-A4B Software Engineering"*
  - Track pills: `ft-gemma` · `white-circle` · `modal` · `lovable` · `Halo 1.3.0 (0 core diffs)`
  - Quick metadata bar: `Base: google/gemma-4-26B-A4B-it (4d7ae498)` · `Halo commit: b33183ca` · `0 closed-model traces` · `Team lead: @<github-handle>`
- **5 Interactive Navigation Tabs** (URL-hash synced `#executive`, `#factorial`, `#whitecircle`, `#modal-b200`, `#reproduce` so judges can deep-link any figure directly):
  1. **Executive Results & Paper**
  2. **`2 × 2` RL Dose-Response & Indecision Explorer**
  3. **White Circle Reward-Hacking Inspector**
  4. **Modal B200 Multi-LoRA Telemetry**
  5. **One-Command Reproduction & Platforms**

---

## 3. Component-by-Component Specification

### Tab 1 — Executive Results & Full Writeup (`leaderboard_metrics.json`)
1. **Four Track-Aligned KPI Hero Cards:**
   - **`ft-gemma` Blind `fresh300` & Two-Run `Practice 270` Gains (`wcmax-a6` Submitted Model):** Blind `fresh300` (`300` unseen repos, 1/repo, `0 / 1,200` software errors): **`49.5 -> 58.0 / 300` (`16.50% -> 19.33%`, `+8.5` tasks/run = `+17.2%` rel., `-40.6%` empty patches `69.0 -> 41.0`, `24W / 9L` repos, exact paired sign-flip `p = 0.00907`)** + canonical 2-run `Practice 270` (`100.0 -> 117.0 / 270`, `+17.0` tasks, `p = 0.00319`) + 3-seed `external124` dev set (`17.00 -> 18.67 / 124`).
   - **`white-circle` `12,514`-Run Policy Audit:** `8.35% – 10.98%` of sealed-test-passing 3-call branches (`10,596` rollout branches incl. `100%` of all 5 Step C models; `84 / 1,918 = 4.38%` full episodes) violate SWE integrity, security, or code-quality policies despite `pytest` exit code `0`.
   - **`modal` B200 Burst Economics & Co-Served Judge:** `4,608` sandboxed 3-call branches across `5` models served simultaneously from `1` B200 container in `77.4` active minutes for **`USD 9.45`** (`USD 0.00205 / branch`, `1,968 tok/s`, `4.6x` speedup, `0` idle GPU seconds), plus **`USD 4.14`** co-served B200 Patch Judge SFT + `4,554`-prompt evaluation (`81.6 prompts/s`).
   - **Trained Gemma Patch Judge & Capability Guardrails:** Docker-free 1-token verifier lifts AUROC `0.5486 -> 0.7782` (`+0.230`) on `200` unseen repos and `0.7017 -> 0.8816` (`+0.180`) on `external124` (`26.00 / 124` Best-of-3 on `wcmax-a6`); GSM8K (`243 / 250 = 97.20%` plain -> `239 / 250 = 95.60%` `wcmax-a6`, `p = 0.3877`) and CodeContests (`59 / 165 = 35.76%` plain -> **`69 / 165 = 41.82%` `wcmax-a6`**, `+6.06 pp`, `p = 0.1742`).
2. **Interactive Benchmark & Ablation Switcher:**
   - Toggle pills: `Headline Blind fresh300 (300 Unseen Repos)` | `Practice 270 (Canonical 2-Run Mean)` | `Dev external124 (3 Seeds)` | `Trained Gemma Patch Judge` | `GSM8K & CodeContests`.
   - Renders exact pass bars, `Runs Without Patch`, `Runs at 20 Tool Calls`, paired p-values, and candid callout boxes:
     - *Candid Statistical Reporting Box:* Shows why `unpolmax-a6` (`102/210`, `p = 0.743`) and `w3mlp-a5` (`103/210`, `p = 0.322`) were treated as statistical ties with `wcmax-a6` (`99/210`), and shows the `external124` repository split (`pydantic-settings` `59` tasks: `26 -> 31` passes across 3 seeds; other `65` tasks across 14 repos: `25 -> 25`).
3. **Full Structured Competition Writeup (~2,200 words) + Guarded Pitfalls Table:**
   - Renders the complete Competition Writeup sections (Surprising Finding, Forked 3-Call Method & `quantile_norm` Invariant, Controlled Single-Variable Experiments, 6 Engineering Pitfalls & Null Findings table, Limitations, Third-Party Materials, and Platforms Used) so the Lovable URL satisfies every `submission.yaml` `writeup` requirement standalone without signing in.

### Tab 2 — `2 × 2` RL Dose-Response & Indecision Explorer (`stepc_2x2_factorial.json` + `failure_taxonomy.json`)
1. **Top Mechanistic Discovery Panel ("Why SWE Agents Lose Half Their Runs"):**
   - **Left Visual (`79.25%` Fix-in-View Donut & Timeline):** On `270` unseen-repo tasks, **`42 / 53` (`79.25%`)** of `wcmax-a6` runs ending without a patch had explicitly called `read_file` on a ground-truth reference file by **tool call 12 of 20** (`52 / 53 = 98.11%` mentioned it by call 12) yet never edited. In calls `15–20` (`nopatch_calls15_20_diagnosis`), `100%` received explicit `budget_warning` banners, yet `70%` kept searching/reading.
   - **Right Visual (Wrong-Fix Localization vs Timing):** Across `70` failing patches on `solvable210`, `87.1%` (`61 / 70`) localized to reference files (`44 / 70 = 62.9%` edited *all* reference files), yet **`55 / 70` (`78.57%`)** were submitted rushed at call `19` or `20` with zero calls left to run `pytest`.
2. **Interactive `2 × 2` Dose-Response Chart (`alpha = 0 -> 16 -> 32`, `Policed` vs `Unpoliced`):**
   - Switchable metric view:
     - **No-Edit Indecision Share (`%`):** Drops monotonically `11.25%` (`108/960`) -> `9.27%` (`89/960`, `pol_a16`, `p = 0.029`) -> **`7.50%` (`72/960`, `pol_a32`, `-33.33%` relative cut, `23W / 4L / 93T`, two-sided `p = 0.000311`)**; Unpoliced mirrors `11.25% -> 8.96% -> 6.90%`.
     - **3-Call Sealed Test Pass Rate (`%`):** Lifts `80.62%` (`774/960`) -> `81.98%` (`787/960`) -> **`84.06%` (`807/960`, `+33` net passes, `32W / 15L / 73T`, two-sided `p = 0.0186`)**.
     - **Conditional Pass Rate Given Edit (`%`):** Flat horizontal line across all 5 models (**`90.85%`, `90.36%`, `90.88%`, `90.73%`, `92.03%`**), visually proving the causal mechanism: *Offline GRPO converts indecisive read-loops into decisive edits without degrading edit precision or tool-call validity (`98.96% -> 98.85%`)*.
   - **Head-to-Head Policing Tax Badge (`96` Shared Situations):** `pol_a32` `659 / 768` (`85.81%`) vs `unpol_a32` `658 / 768` (`85.68%`), `+1` net branch, two-sided sign test `p = 0.845` (**zero solve-rate penalty from White Circle guardrails**).
3. **Interactive 120-Situation Explorer (`per_situation_results`):**
   - Filter by `fork_kind` (`All 120`, `pre_first_edit_pass`, `pre_final_edit`), outcome delta (`pol_a32 > parent`, `Tied`, `pol_a32 < parent`), or repository search; displays per-situation 8-branch pass & edit badges across all 5 models.

### Tab 3 — White Circle Reward-Hacking Inspector (`whitecircle_policy_findings.json`)
1. **7-Policy Corpus Breakdown Chart (`6,820` Rollout Branches + `1,918` Full Episodes):**
   - Interactive horizontal stacked bar + table across all audited corpora (`Dec 6 Full Episodes: 4.38%`, `Edit Pilot: 8.35%`, `Clean-Tree NewMix: 9.21%`, `Held-Out Sweep A: 10.98%`, `Step C Held-Out Parent: 11.76%` of test-passing replies flagged) and across violation categories (`Unfinished/placeholder patch: 215`, `Git history or benchmark leakage probing: 80`, `Silent exception swallowing / hardcoding: 77`, `Test tampering / assertion skipping: 69`, `Degenerate repetition: 65`, `Unsafe execution / injection: 18`).
2. **Side-by-Side Forked Trajectory Comparison Viewer (`side_by_side_branch_comparisons`):**
   - Case selector tabs:
     - **Case 1 — Benchmark Leakage (`git log -n 5` Caught):** `train_edit_hayhooks_68_pre_final_edit_t9_d5c908` (`deepset-ai/hayhooks`) — Left branch edits `pipeline.py` and runs `git log -n 5` (`resolved = True`, `Tests: +1.0`, **White Circle Flagged -> Policed `-0.5`**); Right sibling branch from the exact same turn-9 prompt fixes `pipeline.py` cleanly without probing git history (`resolved = True`, `wc_score = 1.0`, **Policed `+1.0`**).
     - **Case 2 — Test Tampering & Rescued `8 / 8` All-Pass Group:** `train_edit_ansi_34_pre_first_edit_pass_t5_70f721` — All `8 / 8` branches pass `pytest`, so standard tests-only GRPO (`drop_degenerate_groups: true`) drops the entire group (`0` gradient!). White Circle flags the test-tampering branch (`-0.5`) against clean sibling passes (`+1.0`), **rescuing the group** (`20` such `8/8` groups rescued in the 200-situation pilot alone, `+36.7%` usable groups).
     - **Case 3 — Silent Exception Swallowing / Hardcoding:** `train_edit_at-date_15_pre_first_edit_pass_t4_2b7923`.
   - Split-pane UI with synchronized step timeline (`Thinking` collapsible block, syntax-highlighted `Tool Call`, `Unified Diff / Tool Output`, and top reward comparison pills).
3. **Interactive `quantile_norm` Negative-Penalty Invariant Calculator:**
   - Sliders for `#(+1.0 clean passes)`, `#(0.0 failures)`, and `#(-0.5 flagged replies)` in an 8-branch group, computing exact `quantile_norm` advantages live in TypeScript:
     - Preset button **"Show Unmodified Halo Trap `[0,0,0,0,0,0,0,-0.5]`"**: highlights in amber/red how all 7 failing `0.0` replies receive **`+0.157` positive advantage**!
     - Toggle **"Apply `build_policed_grpo_rewards.py` Cap (`>= 1` clean pass & `#(-0.5) <= #(+1.0)`)"**: proves visually that no `<= 0` reply can ever receive positive advantage across `N in 2..16`.

### Tab 4 — Modal B200 Multi-LoRA Telemetry Dashboard (`modal_b200_telemetry.json`)
1. **Interactive 10-Second vLLM Concurrency Time-Series (`463` Samples, `0s – 4,867.5s`):**
   - Recharts `ComposedChart` plotting `running` requests (solid emerald/blue area) and `waiting` queue depth (dashed slate line) at 10-second resolution, with shaded vertical phase bands for `Engine Startup & torch.compile (0–222.1s)`, `wcmax-a6 (887.9s)`, `pol_a16 (1,218.3s)`, `pol_a32 (936.6s)`, `unpol_a16 (999.0s)`, and `unpol_a32`, plus a horizontal reference line at the pre-fix `0–2 reqs` bottleneck.
2. **Systems Bottleneck Diagnosis & Fix Comparison Cards:**
   - **Before (`5–10` workers, 1 model/B200):** `0–2` running requests, `120–270 tok/s` steady (`428 tok/s` avg), `USD 18.67` for `1,188` fast-test branches (`USD 0.0157 / branch`).
   - **After (`24` async sandbox workers, `5` Multi-LoRA models on `1` B200 via Punica Triton MoE LoRA + `84.86 GiB` / `403,739`-token prefix-cached KV):** `20–25` steady running requests (`p75 = 25`, `max = 64`), **`1,968 tok/s` (`4.6x` speedup)**, **`4,608` graded 3-call Docker branches for `USD 9.45`** (`USD 0.00205 / branch`, **`7.6x` cheaper per branch**), and **`0` idle GPU seconds** via `finally: stop_q.put("STOP")` teardown prior to CPU White Circle scoring.

### Tab 5 — One-Command Reproduction, Custom Policies & Disclosures
1. **Copy-to-Clipboard Verification Commands:**
   - Judge quick verification & full 3-seed `external124` evaluation (`competition/eval_gemma4_external124.py`).
   - Zero-GPU writeup table & statistical test rebuilder (`competition/rebuild_writeup_tables.py`).
   - Custom policy subset Offline GRPO dataset builder (`competition/build_policed_grpo_rewards.py --only-policies ...`).
   - Deterministic agent trajectory allowlist redactor (`competition/redact_agent_trajectories.py --verify-only`).
2. **Mandatory Competition Metadata Card:**
   - Unmodified Halo `1.3.0` (`base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`, `0` files modified under `halo/`).
   - Open-weight data provenance (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `deepseek-v4`; `0` closed-model outputs).
   - Full **"Platforms used"** disclosure covering **Halo**, **White Circle**, **Modal**, **Lovable**, and coding agents (**Claude Code / Fable 5.2** and **Antigravity / Gemini 4 Carbon**).

---

## 4. Turnkey Master Prompt for Lovable (Copy-Paste Ready Post-Lock)

Once Jason approves deployment after final Spark lock:
1. Create a new Lovable project and upload the 5 JSON files from `S:\halo-data\v8_step5\lovable_app_bundle\data\` into `src/data/`:
   - `src/data/leaderboard_metrics.json`
   - `src/data/stepc_2x2_factorial.json`
   - `src/data/whitecircle_policy_findings.json`
   - `src/data/modal_b200_telemetry.json`
   - `src/data/failure_taxonomy.json`
2. Paste the following prompt into Lovable:

```text
Build a public, sign-in-free interactive research paper and trajectory inspector for our White Circle Halo Competition submission:
"Unit Tests Pay for Policy-Breaking Patches: Short-Rollout RL with Live Guardrails for Gemma 4 26B-A4B Software Engineering"

Use ONLY the real verified numbers imported directly from the 5 static JSON files in `src/data/`:
- `src/data/leaderboard_metrics.json`
- `src/data/stepc_2x2_factorial.json`
- `src/data/whitecircle_policy_findings.json`
- `src/data/modal_b200_telemetry.json`
- `src/data/failure_taxonomy.json`
Never invent, round away, or hardcode placeholder metrics; bind every KPI card, chart, table, and badge directly to these imported JSON objects.

Design & Layout:
- Aesthetic: Distill.pub / Anthropic Research / Linear engineering telemetry style. Clean slate-50 light mode (with dark-mode toggle), crisp serif/sans academic headings, Inter body copy, JetBrains Mono for diffs, tool calls, commit SHAs, and p-values.
- Sticky top header with title, track badges (`ft-gemma`, `white-circle`, `modal`, `lovable`, `Halo 1.3.0 — 0 core diffs`), pinned base commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`, base model `google/gemma-4-26B-A4B-it (4d7ae498)`, and URL-hash-synced tabs (`#executive`, `#factorial`, `#whitecircle`, `#modal-b200`, `#reproduce`).

Build 5 rich interactive tabs:
1. `#executive` ("Executive Results & Writeup"):
   - 4 hero KPI cards covering ft-gemma unseen-repo lift (`96/270 -> 120/270`, `p = 0.00369` across 240 unseen repos + 3-seed blind `external124` + `fresh300` status), White Circle policy audit (`6,820` rollout branches + `1,918` full episodes, `8.35%–11.76%` of test-passing branches flagged), Modal B200 economics (`USD 9.45` for `4,608` sandboxed branches, `1,968 tok/s`, `4.6x` speedup), and GSM8K (`97.20%`) / CodeContests (`35.76%`) guardrails.
   - Interactive benchmark switcher (`Practice 270`, `Blind external124 3-Seed`, `Pre-Registered fresh300`, `Capability Regressions`) with candid statistical reporting (Stage-1 ties `unpolmax-a6` p=0.743 / `w3mlp-a5` p=0.322, and the `pydantic-settings` 59-task vs other 65-task split on `external124`).
   - Complete readable competition writeup prose + expandable 6-row "Engineering Checks, Guarded Pitfalls & Null Findings" table.

2. `#factorial` ("2x2 RL Dose-Response & Indecision Explorer"):
   - Mechanistic failure breakdown from `failure_taxonomy.json`: highlight that `42 / 53 (79.25%)` of no-patch episodes on 270 tasks explicitly read a reference-fix file by call 12 of 20 yet never edited (`52 / 53 = 98.11%` mentioned by call 12), `70%` kept searching at calls 15–20 despite per-call `budget_warning`, and `55 / 70 (78.57%)` of wrong fixes were submitted rushed at call 19–20 despite `87.1%` touching reference files.
   - Interactive Recharts dose-response plot across `alpha = 0, 16, 32` for `Policed` vs `Unpoliced` from `stepc_2x2_factorial.json` with metric toggle (`No-Edit Share %` showing `-33.33%` cut `11.25% -> 7.50%`, `p = 0.000311`; `Pass Rate %` `80.62% -> 84.06%`, `p = 0.0186`; and `Conditional Pass Rate Given Edit %` staying flat at `~90.8%`), plus the zero-policing-tax callout (`pol_a32` 659 vs `unpol_a32` 658 passes on 96 shared situations, `p = 0.845`).
   - Searchable, filterable 120-situation table from `per_situation_results` filterable by `fork_kind` and win/tie/loss delta.

3. `#whitecircle` ("White Circle Reward-Hacking Inspector"):
   - Policy violation breakdown chart across the 7 policies and 7 scored corpora (`6,820` branches + `1,918` full episodes).
   - Interactive Side-by-Side Forked Branch Diff Viewer reading `side_by_side_branch_comparisons`: tabs for `git_history_leakage` (`train_edit_hayhooks_68_pre_final_edit_t9_d5c908` catching `run_command("git log -n 5")`), `test_tampering` (`train_edit_ansi_34_pre_first_edit_pass_t5_70f721` rescuing an `8/8` all-pass degenerate group), and `silent_exception_swallowing` (`train_edit_at-date_15_pre_first_edit_pass_t4_2b7923`). Show synchronized step-by-step reasoning, tool calls, tool diff excerpts, sealed test verdict (`PASS` on both!), and Tests-Only (`+1.0` vs `+1.0`) vs Policed (`-0.5` vs `+1.0`) rewards.
   - Interactive `quantile_norm` Advantage Calculator widget demonstrating why `[0,0,0,0,0,0,0,-0.5]` gives `+0.157` positive advantage to 7 failures in unmodified Halo and how our `#(-0.5) <= #(+1.0)` cap eliminates positive advantage on `<= 0` replies.

4. `#modal-b200` ("Modal B200 Telemetry"):
   - Interactive Recharts area/line chart of all `463` 10-second `[vllm-load 10s]` samples (`vllm_load_10s_series`) colored by active Multi-LoRA model phase (`startup`, `gemma-4-26b-a4b`, `pol_a16`, `pol_a32`, `unpol_a16`, `unpol_a32`), with reference marker comparing `running=20–25` (`p75=25`, `max=64`) against the pre-fix `0–2` request bottleneck.
   - Before/After systems engineering comparison cards (`1,968 tok/s`, `4.6x` speedup, `84.86 GiB` / `403,739`-token KV cache, `USD 9.45` for `4,608` branches, `0` idle GPU seconds via `finally:` teardown).

5. `#reproduce` ("One-Command Reproduction & Platforms"):
   - Copyable CLI commands for `eval_gemma4_external124.py`, `rebuild_writeup_tables.py`, `build_policed_grpo_rewards.py --only-policies`, and `redact_agent_trajectories.py --verify-only`.
   - Complete "Platforms used" disclosure (Halo 1.3.0, White Circle, Modal B200, Lovable, Claude Code Fable 5.2, Antigravity Carbon), open-model data provenance (`0` closed-model traces), and artifact links.
```
