# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `firecrawl`, `nebius`
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `ft-ministral-docproof`

## What changed and why

Technical documentation assistants must cite verbatim proof spans for supported claims and abstain when evidence is missing.
Base `mistralai/Ministral-3-8B-Instruct-2512-BF16` reaches `72.17%` joint grounded accuracy on unseen libraries and hallucinates spans on `5.80%` of abstentions.

We extracted 203 official documentation pages across 16 Python libraries into clean Markdown with Firecrawl.
A 200-URL ablation showed Firecrawl preserves `1.243x` more code-identifier spans and `38.0x` more inline-code delimiters than raw HTML.
We then synthesized grounded QA and adversarial abstention pairs through Nebius Token Factory using `Qwen/Qwen3-30B-A3B-Instruct-2507` and `openai/gpt-oss-120b`.
We trained a language-tower rank-16 LoRA with zero vision or projector keys using unmodified Halo `scripts/training/sft.py`.

## Result

We evaluated base, DocProof LoRA, and a template-control LoRA across 3 seeds: `20261212`, `20261213`, and `20261214`.
All 218 evaluation items come from 4 unseen libraries: `pandas`, `aiohttp`, `rich`, and `alembic`.

- Unseen-library joint grounded accuracy rose from `72.17%` on base to `83.34%` across 3 seeds (`p<0.0001`).
- Per-seed accuracies rose from `72.94%`, `72.48%`, and `71.10%` to `83.03%`, `83.49%`, and `83.49%`.
- Non-abstain verbatim proof-span accuracy rose from `86.58%` to `91.50%` and status Macro-F1 rose from `98.26%` to `98.94%`.
- Abstention hallucination errors dropped 50% from `5.80%` to `2.90%`.
- Causal Nebius synthesis beat deterministic template control on the identical Firecrawl corpus: `83.34%` vs `63.15%` (`p<0.0001`).

## How to reproduce

```bash
python competition/projects/docproof/evaluate.py --protocol competition/locks/docproof.json --side both --output-dir /tmp/halo-docproof-eval
```

This command runs keyless (`token=False`) inside `halo:blackwell-1.3.0` on one `B200` GPU in 10 minutes.

## What it builds on

Nothing outside Halo 1.3.0, `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Firecrawl Markdown extraction, Nebius Token Factory models, and public Python documentation.

## Limits

Evaluation covers single-passage English technical documentation up to 4,096 tokens.
Multi-document retrieval across whole repositories is outside scope.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
