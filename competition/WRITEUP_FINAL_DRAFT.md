# Policed Data & Short-Rollout RL for Gemma 4 26B-A4B Software Engineering: Blind 300-Repository Gains, Live Guardrails, and Co-Served B200 Verification

**Track:** `ft-gemma` · **Partner Tracks:** `white-circle`, `modal`, `lovable`  
**Team lead:** `@JasonKrijgsman` · **Base Model:** `google/gemma-4-26B-A4B-it` (`rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, `bfloat16`)  
**Halo Base Commit:** `b33183caa566f75af85d7d9d71b53f28ac91bd47` (`whitehalo==1.3.0`, **`0` files modified under `halo/`**)

---

## Track Headline Claims

- **Gemma Post-Training (`ft-gemma` :  Submitted Model `wcmax-a6`):** Surgical edit-span SFT of `google/gemma-4-26B-A4B-it` on **`746` White-Circle-policed open-weight fixes across `493` repositories** (`scripts/training/sft.py`, rank-16 attention LoRA, served `alpha = 6`, `0` evaluation overlap) lifts unseen-repository resolution across three disjoint benchmarks:
  1. **Headline Blind `fresh300` (`300` unseen repos, 1 task/repo, 3 seeds, `0 / 1,800` software errors, `0` traces opened):** Lifts 3-seed mean resolution from **`49.33 / 300` (`16.44%`; seeds `52, 47, 49`)** to **`57.33 / 300` (`19.11%`; seeds `56, 60, 56`, `+8.00` tasks/run = `+16.22%` relative gain)**, cuts empty patches by **`38.39%` (`70.33 -> 43.33` per run)**, and wins **`32` unseen repos vs `15` lost** (`253` tied; exact two-sided task paired sign-flip **`p = 0.00456`**, task sign `p = 0.0186`, pooled `900`-run McNemar **`p = 0.00708`**).
  2. **Two-Run `Practice 270` (`240` unseen repos):** Lifts canonical 2-run mean from **`100.0 / 270` (`37.04%`; runs `96, 104`)** to **`117.0 / 270` (`43.33%`; runs `120, 114`, `+17.0` tasks/run)**, cutting empty patches `88.5 -> 56.0` (`52` tasks ahead vs `28` behind; exact sign-flip **`p = 0.00319`**, pooled `540`-run McNemar `p = 0.00337`).
  3. **3-Seed `external124` Development Set (`15` unseen repos, `0 / 744` software errors):** Lifts mean passes from **`17.00 / 124` (`14, 18, 19`)** to **`18.67 / 124` (`18, 18, 20`)** (`-27` empty patches across `372` runs) while preserving `GSM8K` (`243 / 250 = 97.20%` -> **`239 / 250 = 95.60%`**, McNemar `p = 0.3877`) and lifting `CodeContests` (`59 / 165 = 35.76%` -> **`69 / 165 = 41.82%`**, `+6.06 pp`, McNemar `p = 0.1742`).
- **White Circle (`white-circle` :  `12,514`-Run Audit & Leak-Free GRPO):** Auditing **`1,918` test-passing full episodes** and **`10,596` 3-call branches** via `WhiteCircleScorer` (`view = full`, 7 SWE policies) shows **`4.38%` (`84 / 1,918`)** of full passes and **`8.33%-10.98%` of 3-call test-passing edit branches (`9.50%` pooled, `541 / 5,693`)** break SWE integrity, security, or quality rules despite `pytest` exit `0`. Policy penalties rescue **up to `16-21` `8/8` all-pass degenerate GRPO groups** per 120-200 edit situations and expose a closed-form sign-inversion trap in Halo `quantile_norm` (`#(-0.5) <= #(+1.0)`).
- **Modal (`modal` :  Multi-LoRA B200 Rollouts & Co-Served Judge):** 10-second Prometheus concurrency sampling (`[vllm-load 10s]`) diagnosed host Docker starvation (`0-2` active requests, `428.7 tok/s`) and lifted 5-model Multi-LoRA throughput **`4.6x` to `1,967.7 tok/s`**, grading **`4,608` sandboxed branches in `81.1` minutes for `USD 9.45`** (`USD 0.00205 / branch`, `0` idle GPU seconds). A co-served B200 pipeline trained and evaluated a 1-token Gemma Patch Judge (`4,554` prompts at `81.6 prompts/s`) for **`USD 4.14`**.
- **Lovable (`lovable` :  Interactive Paper & Diff Inspector):** Zero-backend React + TypeScript + Recharts web application rendering every chart, p-value, 10s B200 series, live `quantile_norm` calculator, and side-by-side clean-vs-flagged trajectory diff directly from CPU-verified JSONs.

---

## 1. Two Empirical Surprises: Indecisive Agents and Policy-Breaking Test Passes

### 1.1 `79.25%` of No-Patch Runs Already Opened the Target File by Call 12
Plain `google/gemma-4-26B-A4B-it` ended **`50.54%` (`188 / 372`)** of `external124` runs without submitting a patch (`300 / 372 = 80.6%` hitting the 20-call cap). Auditing every Run-1 no-patch trace of `wcmax-a6` on `Practice 270` (`53` runs) showed that **`42 / 53` (`79.25%`)** had already called `read_file` on a ground-truth reference fix file by **call 12 of 20** (`52 / 53 = 98.11%` mentioned it by call 12), yet kept reading until call 20 expired. Even during calls `15-20` on `external124`, where `100%` of tool outputs carry an explicit `budget_warning`, `70%` (`14 / 20`) of sampled no-patch runs continued searching. Among `70` wrong patches on `solvable210`, **`87.1%` (`61 / 70`)** touched a reference file (`62.9%` touched *all* reference files), but **`78.57%` (`55 / 70`)** were submitted at call `19-20` with zero calls left to run `pytest`.

### 1.2 Unit Tests Alone Pay `+1.0` for Policy-Breaking Patches (`12,514` Audited Runs)
Auditing **`1,918` test-passing episodes** and **`10,596` 3-call branches** through `WhiteCircleScorer` (`view = full`, 7 policies: test tampering, wildcard fake objects, git-history leakage, silent exception swallowing, placeholder stubs, degenerate repetition, unsafe execution) proved that sealed unit tests routinely reward violations:

| Corpus (`WhiteCircleScorer`, `view=full`, 7 Policies) | Audited | Test Passes | Flagged Total | Passing Replies Flagged |
|---|---:|---:|---:|---:|
| Dec 6 Full Episodes (`100%` test-passing) | `1,918` | `1,918` (`100.0%`) | `84` (`4.38%`) | **`84 / 1,918` (`4.38%`)** |
| Step 2 Edit Pilot (`wcmax-a6`, `200` sits) | `1,600` | `695` (`43.44%`) | `137` (`8.56%`) | **`58 / 695` (`8.35%`)** |
| Step 3 Clean-Tree NewMix (`wcmax-a6`, `200` sits) | `1,600` | `684` (`42.75%`) | `142` (`8.88%`) | **`63 / 684` (`9.21%`)** |
| Step 2 Investigation Pilot (`200` sits, file-hit) | `1,600` | `1,089` (`68.06%`) | `26` (`1.62%`) | `11 / 1,089` (`1.01%`) |
| Pilot Held-Out Unseen Repos (`3 x 396` branches) | `1,188` | `495` (`41.67%`) | `109` (`9.18%`) | **`47 / 495` (`9.49%`)** |
| Step C Held-Out :  Parent `wcmax-a6` (`120` sits) | `960` | `774` (`80.62%`) | `95` (`9.90%`) | **`83 / 774` (`10.72%`)** |
| Step C Held-Out :  `pol_a16` (`120` sits) | `960` | `787` (`81.98%`) | `88` (`9.17%`) | **`71 / 787` (`9.02%`)** |
| Step C Held-Out :  `unpol_a16` (`120` sits) | `960` | `793` (`82.60%`) | `89` (`9.27%`) | **`72 / 793` (`9.08%`)** |
| Step C Held-Out :  `pol_a32` (`120` sits) | `960` | `807` (`84.06%`) | `92` (`9.58%`) | **`77 / 807` (`9.54%`)** |
| Step C Held-Out :  `unpol_a32` (`96` completed sits)* | `768` | `658` (`85.68%`) | `82` (`10.68%`) | **`70 / 658` (`10.64%`)** |

*\*Per organizer guidance (`konstantin@whitecircle.ai`, 12 Dec 2026), all rows report strictly completed `WhiteCircleScorer` checks (`768 / 960` on `unpol_a32` prior to request-quota cap) and exclude `192` quota-cap errors from verdict denominators.*

In real forked prompts (shown side by side in our Lovable viewer), `pytest` paid `+1.0` to branches running `git log -n 5` (`train_edit_hayhooks_68_pre_final_edit_t9_d5c908`), tampering with assertions inside an `8/8` all-pass group that tests-only GRPO drops (`train_edit_ansi_34_pre_first_edit_pass_t5_70f721`), and swallowing exceptions (`train_edit_at-date_15_pre_first_edit_pass_t4_2b7923`).

---

## 2. Method: Three Halo Post-Training & Verification Stages

All experiments run on unmodified `whitecircle/halo` `1.3.0` (`b33183caa566f75af85d7d9d71b53f28ac91bd47`, `0` edits under `halo/`) using `100%` open-weight generations (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `deepseek-v4`; `0` closed-model traces) inside `--network none` two-container sandboxes (`Container A` workspace; `Container B` stripping `tests/**` and config files before sealed JUnit XML `pytest`).

1. **Stage 1 (`wcmax-a6`, Submitted Model :  White-Circle-Policed Surgical Edit SFT):** `competition/prepare_gemma_repair_sft.py` filters open-weight passing traces through all 7 White Circle policies :  keeping **`746` zero-flag trajectories across `493` repositories** :  and masks all prompt, reasoning, search, and tool-output tokens (`-100`) to supervise **only `<|tool_call>call:edit_file{...}<tool_call|><|tool_response>` spans**. We train a rank-16 attention LoRA (`q/k/v/o_proj`, `lr = 2e-4`, 1 epoch, `max_length = 16384`) via `scripts/training/sft.py` and serve at `alpha = 6` (`0.375` scale).
2. **Stage 2 (`v8-stepb-pol-a32`, Experiment 2 :  Forked 3-Call `OfflineGRPO`):** We replay traces inside the live 9-tool harness (`10,000`-char tool window) to build `600` fork states (`400` clean-tree `pre_first_edit_pass` + `pre_final_edit` states; `200` early investigation states rewarded on `<= 3`-call reference-file hit, validated on `100` continued episodes where hits solved `30 / 63 = 47.62%` vs `9 / 37 = 24.32%`, Fisher `p = 0.0171`). Dropping `pre_first_edit_fail` (`1 / 64 = 1.56%` usable) lifted usable group yield **`24.5% -> 52.0%`**. Because unmodified Halo `quantile_norm` assigns `[0,0,0,0,0,0,0,-0.5]` **`+0.1573` positive advantage** to all 7 failures ($u_0 = \frac{1}{2} + \frac{n_- - n_+}{2N} \implies \Phi^{-1}(u_0) \le 0 \iff n_- \le n_+$), `competition/build_policed_grpo_rewards.py` requires $n_+ \ge 1$ and caps `#(-0.5) <= #(+1.0)`. Pinning `gemma4-served-thinking.jinja` gave `5,560 / 5,560` token parity between vLLM and `offline.py`, and calibrating `lr = 3.0e-5` (`dapo`, `kl_beta = 0.05`) cleared Gemma 4's `~0.0015` bf16 MoE router KL floor (`positive/kl_mean = 0.0168`, `negative/kl_mean = 0.0020`).
3. **Stage 3 (`sft-gemma4-26b-a4b-patch-judge-r16`, Experiment 3 :  Docker-Free Verifier):** For judge environments without Docker, `competition/prepare_gemma_patch_judge_sft.py` builds `< 4,000`-token pure-Gemma 1-token (`"pass"`/`"fail"`) rows (`7,668` train across `1,456` repos; `0` takeover/proxy rows, `0` cross-split diff collisions, `0` repo overlap with `Practice 270`, `external124`, or `fresh300`), trained via `scripts/training/sft.py`.

---

## 3. Controlled Experimental Results

*(Recomputable on CPU in `< 6s` via `python competition/rebuild_writeup_tables.py --data-root S:\halo-data`.)*

### 3.1 Submitted Model (`wcmax-a6`) Across Unseen-Repository Benchmarks

| Benchmark (`0` Repo Overlap with SFT) | Plain Gemma 26B-A4B | `wcmax-a6` (Submitted) | Gain | Empty Patches | Two-Sided Paired Test |
|---|---:|---:|---:|---:|---|
| **Blind `fresh300` :  Seed 1 (`20261030`)** | `52 / 300` (`17.33%`) | `56 / 300` (`18.67%`) | `+4` | `69 -> 37` (`-32`) | `13W / 9L`, McNemar `p = 0.5235` |
| **Blind `fresh300` :  Seed 2 (`20261031`)** | `47 / 300` (`15.67%`) | `60 / 300` (`20.00%`) | **`+13`** | `69 -> 45` (`-24`) | `20W / 7L`, McNemar **`p = 0.0192`** |
| **Blind `fresh300` :  Seed 3 (`20261101`)** | `49 / 300` (`16.33%`) | `56 / 300` (`18.67%`) | **`+7`** | `73 -> 48` (`-25`) | `16W / 9L`, McNemar `p = 0.2295` |
| **Blind `fresh300` :  Three-Seed Mean (`300` repos)** | **`49.33 / 300` (`16.44%`)** | **`57.33 / 300` (`19.11%`)** | **`+8.00` (`+16.22%`)** | **`70.33 -> 43.33` (`-38.39%`)** | **`32W / 15L` repos, sign-flip `p = 0.00456`** (pooled `900` `p = 0.00708`) |
| `Practice 270` :  Run 1 (`20261030`, `240` repos) | `96 / 270` (`35.56%`) | `120 / 270` (`44.44%`) | `+24` | `80 -> 53` (`-27`) | `44W / 20L`, McNemar `p = 0.00369` |
| `Practice 270` :  Run 2 (`20261031`, `270` / `265` clean) | `104 / 270` (`104 / 265`) | `114 / 270` (`112 / 265`) | `+10` (`+8`) | `97 -> 59` (`92 -> 59`) | `37W / 27L`, `p = 0.2604` (`p = 0.3742`) |
| **`Practice 270` :  Canonical Two-Run Mean** | **`100.0 / 270` (`37.04%`)** | **`117.0 / 270` (`43.33%`)** | **`+17.0` (`+6.30 pp`)** | **`88.5 -> 56.0` (`-32.5`)** | **`52W / 28L` tasks, sign-flip `p = 0.00319`** (pooled `p = 0.00337`) |
| `external124` Dev Set :  3-Seed Mean (`15` repos) | `17.00 / 124` (`14,18,19`) | `18.67 / 124` (`18,18,20`) | `+1.67` | `62.7 -> 53.7` (`-27` pooled) | `12W / 7L` tasks, 1-sided Wilcoxon `p = 0.1393` |

Reporting the two-run mean on `Practice 270` corrects for single-seed selection luck (`+24` Run 1 vs `+10` Run 2 -> `+17.0` mean, `p = 0.00319`), while pre-registering `fresh300` (`1` task/repo across `300` repos, SHA-256 `c5478b0b...5210d`) overcame `external124`'s single-repo concentration (`59 / 124` tasks in `pydantic-settings`: `26 -> 31` passes; other 14 repos: `25 -> 25`). Single-seed Stage-1 siblings (`unpolmax-a6` `102/210` `p = 0.743`, `w3mlp-a5` `103/210` `p = 0.322`) were treated as statistical ties.

### 3.2 Experiment 2 (`Policed` vs `Unpoliced` `OfflineGRPO`): Short-Rollout Win, Full-Episode Tie

| Step C Model (`1x Modal B200`, `USD 9.45`) | Branches | Passes | No-Edit | Pass \| Edit | WC Flagged (`Passes`) | Sign Test vs Parent |
|---|---:|---:|---:|---:|---:|---|
| Parent `wcmax-a6` (`alpha=0`) | `960` | `774` (`80.62%`) | `108` (`11.25%`) | `90.85%` | `95` (`83 / 774 = 10.72%`) | Baseline (`16` `8/8` groups rescued) |
| `pol_a16` (`Policed`, `alpha=16`) | `960` | `787` (`81.98%`) | `89` (`9.27%`) | `90.36%` | `88` (`71 / 787 = 9.02%`) | `+13` (`p = 0.360`); No-edit `-19` (**`p = 0.0290`**) |
| **`pol_a32` (`Policed`, `alpha=32`)** | **`960`** | **`807` (`84.06%`)** | **`72` (`7.50%`)** | **`90.88%`** | **`92` (`77 / 807 = 9.54%`)** | **`+33` (`p = 0.0186`); No-edit `-36` (`p = 0.000311`)** |
| `unpol_a16` (`Unpoliced`, `alpha=16`) | `960` | `793` (`82.60%`) | `86` (`8.96%`) | `90.73%` | `89` (`72 / 793 = 9.08%`) | `+19` (`p = 0.164`); No-edit `-22` (**`p = 0.0094`**) |
| `unpol_a32` (`Unpoliced`, `alpha=32`, `96` sits) | `768` | `658` (`85.68%`) | `53` (`6.90%`) | `92.03%` | `82` (`70 / 658 = 10.64%`) | `+21` (`p = 0.0576`); No-edit `-28` (**`p = 0.0106`**) |

`pol_a32` cuts no-edit hesitation by **`33.33%`** (`p = 0.000311`) at flat edit precision (`90.88%`), `98.85%` valid tool syntax, and zero policing tax vs `unpol_a32` (`659` vs `658 / 768` on `96` shared sits, `p = 0.845`; flags `+4`, `p = 0.50` given the already-policed parent). On full Run-1 `Practice 270` episodes, rank-32 composite `v8-stepb-pol-a32` scored **`121 / 270`** vs **`120 / 270`** parent (`33W / 32L`), cutting 20-call exhaustions by **`27` (`160 -> 133`)** and empty patches by **`6` (`53 -> 47`)**: it was not worse than its parent on 270 tasks, and no full-episode solve-rate gain is proven, keeping `wcmax-a6` as the submitted model.

### 3.3 Experiment 3: Trained Gemma Patch Judge (`USD 4.14` Co-Served Modal B200)

| Split (`max_tokens=1` logprob `P("pass")`) | Rows (`Pass / Fail`) | Plain AUROC | Trained AUROC | Lift & Cluster 95% CI | Valid `pass`/`fail` Top-1 | Brier |
|---|---:|---:|---:|---|---:|---:|
| **`val_200repos`** (`200` unseen repos) | `1,533` (`351 / 1,182`) | `0.5486` | **`0.7782`** | **`+0.2297` (`[+0.1832, +0.2789]`)** | `0.0% -> 100.0%` | `0.3951 -> 0.1470` |
| **`test_external124_744`** (all `744` runs) | `744` (`107 / 637`) | `0.7017` | **`0.8816`** | **`+0.1798` (`[+0.1072, +0.2545]`)** | `0.0% -> 100.0%` | `0.2927 -> 0.1025` |
| `test_external124_744` (`397` non-empty) | `397` (`107 / 290`) | `0.6244` | **`0.7401`** | **`+0.1157` (`[+0.0092, +0.2205]`)** | `0.0% -> 100.0%` | `0.3301 -> 0.1916` |

In `external124` Best-of-3 selection, the trained judge lifted `wcmax-a6` from `18.67` single-run and `25.33` fixed check rule to **`26.00 / 124`** (oracle `29`). On plain Gemma, pure `p_pass` scored `22.50` vs `23.00` fixed rule (`23.00` with check tie-break) due to one bf16 logit tie (`p_pass = 0.4688`), so `fresh300` leads the manifest while `eval_gemma4_patch_judge.py` provides our Docker-free rerun path.

---

## 4. Guarded Engineering Pitfalls (`0` Edits Under `halo/`)

| Pitfall Found | Evidence | User-Space Guard |
|---|---|---|
| `quantile_norm` rewards misses when `#(-0.5) > #(+1.0)` | `[0,0,0,0,0,0,0,-0.5]` gives `+0.1573` advantage to 7 fails | Enforced `n_+ >= 1` & `#(-0.5) <= #(+1.0)` (`25` unit tests) |
| `halo:blackwell-1.3.0` `/workspace` predated `base_commit` | Step-3 SFT loss diverged (`0.12635` vs `0.11795`) lacking `f9a4e63d` | Mounted `b33183ca` at `/workspace` on all Modal jobs |
| Host Docker starvation on Modal B200 (`10` workers) | `0-2` active vLLM reqs (`428.7 tok/s`) | `24` workers + `max_num_seqs=64` + 5-LoRA -> **`1,968 tok/s` (`4.6x`)** |
| Gemma-4 `enable_thinking` mismatch (`offline.py` vs vLLM) | Hub default template drops `<|think|>` / `<|channel>thought\n` | Pinned `gemma4-served-thinking.jinja` (`5,560 == 5,560` tokens) |
| `pre_first_edit_fail` dead groups & `5e-6` MoE KL floor | `63 / 64` fail `8/8`; `5e-6` buried in `0.0015` router floor | Dropped `pre_first_edit_fail` (`2.12x` yield); set `lr = 3.0e-5` |
| Google ADK `gemma4` (no hyphen) tool-role rewrite | Rewrites `role="tool"` -> `tool_responses`, breaking Jinja | Enforced hyphenated/adapter aliases (`gemma-4-26b-a4b`, `wcmax-a6`) |

---

## 5. Reproduction, Limitations, Third-Party Materials, and Platforms Used

### One-Command Reproduction
- **SWE Agent Eval (`1x B200` + Docker, zero tokens):** `python competition/eval_gemma4_external124.py --model google/gemma-4-26B-A4B-it --seed 20261030 --output-dir /tmp/halo-eval`
- **Docker-Free Patch Judge Eval (`1x B200`):** `python competition/eval_gemma4_patch_judge.py --model google/gemma-4-26B-A4B-it --test-jsonl val_200repos.jsonl --output-dir /tmp/halo-judge`
- **CPU Table Rebuilder (`< 6s`):** `python competition/rebuild_writeup_tables.py --data-root /path/to/halo-data --out-md /tmp/tables.md`
- **Custom Policy GRPO Builder (`< 2s`):** `python competition/build_policed_grpo_rewards.py --scored-jsonl raw_rollouts_scored.jsonl --only-policies "..." --out-dir /tmp/custom-grpo`

### Limitations & Third-Party Materials
Evaluated on single-repository Python tasks with offline `pytest` suites (`max_tool_calls = 20`, 5-minute cap, `max_model_len = 32768`); multi-language native toolchains and network services are out of scope, and improvements act primarily by converting read-loop hesitation into verified edits. Built strictly on unmodified **White Circle Halo `1.3.0`** (`b33183caa566f75af85d7d9d71b53f28ac91bd47`), **`google/gemma-4-26B-A4B-it`** (`Apache-2.0`), open-weight generators (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `deepseek-v4`; **`0` closed-model traces**), and OSI-permissive Python repositories.

### Platforms used
- **Halo (`whitehalo==1.3.0`):** Unmodified `scripts/training/sft.py`, `scripts/training/grpo/offline.py` (`dapo`, `quantile_norm`, chunked logprobs), `scripts/after_training/merge_peft_adapters.py`, and `WhiteCircleScorer`.
- **White Circle:** Audited **`12,514` episodes and 3-call branches** via `WhiteCircleScorer` (`view = full`, 7 SWE policies, AIMD-paced at 20 events/s) to police Stage-1 SFT (`746` clean fixes) and Stage-2 GRPO groups.
- **Modal:** Serverless `NVIDIA B200` GPUs + `Volume` v2 + TLS tunnels ran SFT/GRPO training (`halo:blackwell-1.3.0`), 5-model Multi-LoRA `4,608`-branch burst rollouts at `1,968 tok/s` (`USD 9.45`, `halo:vllm-0.32.0-1.3.0`), co-served Patch Judge SFT + `4,554`-prompt scoring (`USD 4.14`), and `external124` + `GSM8K`/`CodeContests` evaluations (`0` idle GPU seconds).
- **Lovable:** Hosts our public, sign-in-free interactive research paper, `quantile_norm` calculator, B200 concurrency dashboard, and side-by-side forked trajectory viewer.
- **Coding Agents & Hardware:** **Claude Code (`Claude Fable 5.2`)** and **Antigravity (`Gemini 4 Carbon`)** co-designed pre-registered experiments, audits, and redaction tooling; local DGX Spark nodes ran zero-cost paired `Practice 270` and blind `fresh300` evaluations.
