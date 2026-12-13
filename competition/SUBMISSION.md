# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `firecrawl`, `nebius`
- Team lead: @JasonKrijgsman
- Branch of the public fork that holds the final code: `ft-ministral-docproof`

## What changed and why

Technical documentation assistants must cite exact supporting spans for answered claims and abstain when evidence is absent.
Unmodified `mistralai/Ministral-3-8B-Instruct-2512-BF16` reaches `472/654` (`72.17%`) pooled joint grounded accuracy across three seeds on unseen Python libraries and fabricates claims on `12/207` (`5.80%`) `insufficient_evidence` queries.

We extracted `203` official documentation pages across `16` permissively licensed Python libraries (`10` train, `2` dev, `4` unseen test) into structured Markdown using Firecrawl `/v2/scrape` with `onlyMainContent=true`.
Across `200` matched URLs segmented to at most `18` blocks per page, Firecrawl yielded `13.635` code-identifier spans per page compared with `10.97` from stdlib `HTMLParser` plain-text extraction (`1.243x`).
We then generated `546` training rows (`371` `supported`, `172` `insufficient_evidence`, `3` `deprecated_or_incompatible`) through Nebius Token Factory, pairing `Qwen/Qwen3-30B-A3B-Instruct-2507` synthesis with `openai/gpt-oss-120b` verification and deterministic span checks.
We also built a matched `546`-row deterministic template-control split on the same `10` training libraries.
We trained a rank-16 language-tower LoRA with `44,564,480` trainable parameters and `0` vision or projector adapter keys for `2` epochs of `68` steps at seed `20261212` via unmodified Halo `scripts/training/sft.py`.

## Result

We evaluated unmodified base, the deterministic template-control LoRA, and the submitted Nebius-enabled synthesis LoRA on one NVIDIA `B200` GPU at `batch_size=8`, `max_length=4096`, and `max_new_tokens=160`.
Each arm ran across three locked seeds (`20261212`, `20261213`, `20261214`) with `temperature=0.2` and `top_p=0.95`.
All `218` evaluation items (`148` `supported`, `69` `insufficient_evidence`, `1` `deprecated_or_incompatible`, totaling `654` pooled evaluations) come from four strictly unseen libraries: `pandas`, `aiohttp`, `rich`, and `alembic`.

- Pooled unseen-library joint grounded accuracy rose from `472/654` (`72.17%`) on base to `545/654` (`83.33%`) on the submitted adapter, an unrounded gain of `+73/654` or `+11.16` percentage points. Page-clustered paired bootstrap across `2,000` draws gave a mean gain of `+11.09` percentage points with 95% CI `[+6.41, +16.14]` percentage points and `0/2,000` nonpositive bootstrap differences (`two-sided add-one p < 0.001`); `docproof_eval_summary.json` recorded `83.34%` because it averaged the rounded per-seed percentages `83.03%`, `83.49%`, and `83.49%`.
- Per-seed exact counts moved from `159/218` (`72.94%`), `158/218` (`72.48%`), and `155/218` (`71.10%`) on base to `181/218` (`83.03%`), `182/218` (`83.49%`), and `182/218` (`83.49%`) on the submitted adapter, while the trivial always-abstain baseline scores `69/218` (`31.65%`).
- Non-abstain verbatim proof-span accuracy rose from `387/447` (`86.58%`) to `409/447` (`91.50%`), status Macro-F1 rose from `98.26%` to `98.94%`, and abstention hallucination errors dropped from `12/207` (`5.80%`) to `6/207` (`2.90%`).
- The Nebius-enabled synthesis recipe outperformed our matched deterministic template-control recipe on the identical Firecrawl corpus by `+132/654` or `+20.18` percentage points, scoring `545/654` (`83.33%`) versus `413/654` (`63.15%`) with page-clustered bootstrap mean `+20.21` percentage points (95% CI `[+14.58, +26.45]` pp, `0/2,000` nonpositive bootstrap differences, `two-sided add-one p < 0.001`). Deterministic templates reduced abstention hallucinations to `6/207` (`2.90%`) while overfitting rigid question phrasing, which lowered overall joint accuracy below unmodified base (`63.15%` vs `72.17%`).
- On `test_general_regression_128` at greedy `max_new_tokens=24`, base scored `23/128` (`17.97%`) and both trained adapters scored `21/128` (`16.41%`), a difference of `-1.56` percentage points.

| Recipe | Data-generation mechanism | Train rows | Pooled joint accuracy (`654` evals) | Per-seed counts (`of 218`) | Non-abstain span (`of 447`) | Abstain hallucination (`of 207`) | Status Macro-F1 | General 128 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Base | No post-training | `0` | `472/654` (`72.17%`) | `159, 158, 155` | `387/447` (`86.58%`) | `12/207` (`5.80%`) | `98.26%` | `17.97%` |
| Template control | Deterministic regex templates on Firecrawl spans | `546` | `413/654` (`63.15%`) | `134, 141, 138` | `378/447` (`84.56%`) | `6/207` (`2.90%`) | `98.24%` | `16.41%` |
| Submitted adapter | Nebius-enabled dual-model synthesis on Firecrawl spans | `546` | `545/654` (`83.33%`) | `181, 182, 182` | `409/447` (`91.50%`) | `6/207` (`2.90%`) | `98.94%` | `16.41%` |

## How to reproduce

```bash
python competition/projects/docproof/evaluate.py --protocol competition/locks/docproof.json --side both --output-dir /tmp/halo-docproof-eval
```

This command runs inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` GPU in about 10 minutes, or `620.99` seconds when `--template-control-adapter` is also scored.
It uses ambient Hugging Face cache or credentials when present and falls back to anonymous `token=False` downloads for public Hub repositories.

## Platforms used

- Halo 1.3.0: Unmodified `scripts/training/sft.py` at `b33183caa566f75af85d7d9d71b53f28ac91bd47` with `0` edits under `halo/` trained both the submitted Nebius-synthesized language-tower LoRA (`68` steps, `301.7` seconds) and the matched `546`-row deterministic template-control LoRA.
- Firecrawl: Extracted `203` official Python documentation URLs (`133` train, `24` dev, `46` unseen test) via `/v2/scrape` with `onlyMainContent=true`, consuming `200` logged scrape credits in `docproof_build_receipt.json` alongside `3` pre-cached smoke-test pages.
- Nebius Token Factory: Executed `1,428` chat-completion requests totaling `2,401,184` prompt tokens, `237,319` completion tokens, and `USD 1.07` (`USD 1.0659` in `docproof_build_receipt.json`) across `Qwen/Qwen3-30B-A3B-Instruct-2507` for grounded question and abstention synthesis and `openai/gpt-oss-120b` for independent verification.
- Tavily: Executed `36` domain-restricted documentation discovery queries consuming `36` credits in `docproof_build_receipt.json`.
- Modal: One NVIDIA `B200` container ran both SFT jobs and 3-seed paired evaluation across `1,402.35` B200 seconds at `USD 3.27` conservative compute cost; the Modal partner track is not nominated on this branch.
- Hugging Face: Hosts the LoRA checkpoint (`JasonKrijgsman/ministral-3-8b-halo-docproof`), training dataset (`JasonKrijgsman/halo-ministral3-docproof-data`), evaluation suite (`JasonKrijgsman/halo-ministral3-docproof-eval`), and static Space writeup (`JasonKrijgsman/halo-ministral3-docproof-writeup`).

## What it builds on

Nothing outside Halo 1.3.0, `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Firecrawl Markdown extraction, Nebius Token Factory completions, Tavily URL discovery, and permissively licensed Python library documentation.

## Limits

Evaluation covers single-passage English technical documentation excerpts up to `4,096` context tokens; multi-document retrieval across whole repositories was not tested.
In the `200`-URL Firecrawl comparison (`firecrawl_vs_raw_html_ablation.json`), raw HTML pages were not cached to disk and stdlib `HTMLParser` stripped `<code>` tags without converting them to Markdown backticks.
Although the `13.635` versus `10.97` code-identifier span count matches plain-text function calls (`fn(...)`) and keyword assignments (`key=val`), backtick-delimited single-token identifiers also contribute to that regex, and raw backtick delimiter counts are omitted because backticks and HTML tags are different surface encodings.

## Acknowledgment

- Rules read and accepted by: @JasonKrijgsman, 2026-12-06
