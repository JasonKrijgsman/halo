#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluator for Ministral-3-8B DocProof Span-Grounded QA (`ft-mistral` + `firecrawl` + `nebius`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU. Uses ambient Hugging Face cache
or credentials when present and falls back cleanly to anonymous `token=False` downloads.
Loads `mistralai/Ministral-3-8B-Instruct-2512-BF16` as `Mistral3ForConditionalGeneration` in bfloat16, evaluates the
unmodified base model (`with model.disable_adapter():`) and the Halo-trained language-tower LoRA adapter across 3
locked evaluation seeds (`20261212`, `20261213`, `20261214`, `temperature=0.2`, `top_p=0.95`) on:
  1. `test_unseen_libs.jsonl`: unseen Python libraries (`pandas`, `aiohttp`, `rich`, `alembic`) strictly excluded from
     training and dev. Scores:
       - Primary headline metric: Joint Grounded Verification Accuracy (`%`) computed from unrounded pooled exact counts,
         requiring exact `status` match AND exact `evidence_span` ID match AND normalized `answer` symbol match (or null/null
         on `insufficient_evidence`).
       - 3-Class Status Macro-F1 (`supported`, `deprecated_or_incompatible`, `insufficient_evidence`).
       - Abstain Hallucination Rate (`%` of `insufficient_evidence` items where the model fabricates a claim).
       - Trivial always-abstain baseline proving non-degenerate calibration.
       - Optional matched template-control comparison (`--template-control-adapter`) comparing the Nebius-enabled synthesis
         recipe against deterministic template training on the same 10 train libraries.
  2. `test_general_regression_128.jsonl`: 128 general math, algebra, and Python trace items.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from huggingface_hub import snapshot_download
from peft import PeftModel
import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration


STATUS_CLASSES = ("supported", "deprecated_or_incompatible", "insufficient_evidence")


def normalize_symbol(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    s = s.strip("`'\" ")
    return re.sub(r"\s+", " ", s).lower()


def parse_docproof_prediction(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    cand = m_fence.group(1) if m_fence else txt
    if not m_fence:
        b1 = cand.find("{")
        b2 = cand.rfind("}")
        if b1 >= 0 and b2 > b1:
            cand = cand[b1 : b2 + 1]
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            st = str(obj.get("status") or "").strip().lower()
            ans = obj.get("answer")
            sp = obj.get("evidence_span")
            sp_norm = str(sp).strip().upper().strip("[]") if sp is not None and str(sp).strip() else None
            if sp_norm in ("NONE", "NULL", ""):
                sp_norm = None
            if ans is not None and str(ans).strip().lower() in ("null", ""):
                ans = None
            return {"valid_json": True, "status": st, "answer": ans, "evidence_span": sp_norm}
    except Exception:
        pass
    return {"valid_json": False, "status": "invalid", "answer": None, "evidence_span": None}


def is_joint_grounded_exact(row: dict[str, Any], pred: dict[str, Any]) -> bool:
    gold_st = str(row["status"]).strip().lower()
    if not pred["valid_json"] or pred["status"] != gold_st:
        return False
    if gold_st == "insufficient_evidence":
        return pred["evidence_span"] is None and (pred["answer"] is None or normalize_symbol(pred["answer"]) in ("", "none", "null"))

    gold_sp = str(row["gold_span"] or "").strip().upper()
    if pred["evidence_span"] != gold_sp:
        return False

    g_ans = normalize_symbol(row["gold_answer"])
    p_ans = normalize_symbol(pred["answer"])
    if not p_ans:
        return False
    if g_ans == p_ans:
        return True
    # Accept exact identifier match when wrapped with harmless trailing parens or module prefix (e.g. `BaseModel.model_dump` vs `model_dump()`)
    g_core = g_ans.rstrip("()")
    p_core = p_ans.rstrip("()")
    if len(g_core) >= 3 and (p_core == g_core or p_core.endswith("." + g_core) or g_core.endswith("." + p_core)):
        return True
    return False


def compute_macro_f1(golds: list[str], preds: list[str]) -> float:
    f1s: list[float] = []
    for cls in STATUS_CLASSES:
        tp = sum(1 for g, p in zip(golds, preds) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(golds, preds) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(golds, preds) if g == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(100.0 * sum(f1s) / len(f1s), 2)


def cluster_bootstrap_joint_acc_diff(
    rows: list[dict[str, Any]],
    base_hits_mean: list[float],
    trained_hits_mean: list[float],
    draws: int = 2000,
    seed: int = 20261212,
) -> dict[str, float]:
    by_page: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_page[str(r.get("source_url") or r.get("library") or idx)].append(idx)
    pages = sorted(by_page.keys())
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(draws):
        sampled = [pages[rng.randrange(len(pages))] for _ in range(len(pages))]
        idxs = [i for pg in sampled for i in by_page[pg]]
        if not idxs:
            continue
        b_acc = 100.0 * sum(base_hits_mean[i] for i in idxs) / len(idxs)
        t_acc = 100.0 * sum(trained_hits_mean[i] for i in idxs) / len(idxs)
        diffs.append(t_acc - b_acc)
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    le_zero = sum(1 for d in diffs if d <= 0.0) / len(diffs)
    ge_zero = sum(1 for d in diffs if d >= 0.0) / len(diffs)
    p_two = min(1.0, 2.0 * min(le_zero, ge_zero))
    return {
        "mean_diff_pp": round(sum(diffs) / len(diffs), 2),
        "ci95_low_pp": round(lo, 2),
        "ci95_high_pp": round(hi, 2),
        "p_two_sided": round(p_two, 5),
    }


@torch.no_grad()
def evaluate_docproof_split(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    seeds: list[int],
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts: list[str] = []
    for r in rows:
        user_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
        prompts.append(tokenizer.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True))

    device = next(model.parameters()).device
    per_seed_exact_counts: list[int] = []
    per_seed_acc: list[float] = []
    per_seed_f1: list[float] = []
    per_seed_span_hits: list[int] = []
    per_seed_abstain_halluc_counts: list[int] = []
    total_non_abstain_evals = 0
    total_abstain_evals = 0
    per_item_hit_sum = [0.0] * len(rows)

    for sd in seeds:
        torch.manual_seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)
        preds: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            b_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length - max_new_tokens,
            ).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                top_p=top_p if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_toks = gen[:, enc["input_ids"].shape[1] :]
            txts = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
            for t in txts:
                preds.append(parse_docproof_prediction(t))

        exact_hits = 0
        span_hits = 0
        non_abstain_total = 0
        abstain_total = 0
        abstain_halluc = 0
        g_statuses: list[str] = []
        p_statuses: list[str] = []

        for idx, (r, pr) in enumerate(zip(rows, preds)):
            gst = str(r["status"]).strip().lower()
            g_statuses.append(gst)
            p_statuses.append(pr["status"])
            hit = is_joint_grounded_exact(r, pr)
            if hit:
                exact_hits += 1
                per_item_hit_sum[idx] += 1.0
            if gst == "insufficient_evidence":
                abstain_total += 1
                if pr["status"] in ("supported", "deprecated_or_incompatible"):
                    abstain_halluc += 1
            else:
                non_abstain_total += 1
                if pr["evidence_span"] == str(r["gold_span"] or "").strip().upper():
                    span_hits += 1

        per_seed_exact_counts.append(exact_hits)
        per_seed_acc.append(round(100.0 * exact_hits / max(1, len(rows)), 2))
        per_seed_f1.append(compute_macro_f1(g_statuses, p_statuses))
        per_seed_span_hits.append(span_hits)
        per_seed_abstain_halluc_counts.append(abstain_halluc)
        total_non_abstain_evals += non_abstain_total
        total_abstain_evals += abstain_total

    per_item_hit_mean = [h / len(seeds) for h in per_item_hit_sum]
    always_abstain_acc = round(
        100.0 * sum(1 for r in rows if r["status"] == "insufficient_evidence") / max(1, len(rows)), 2
    )
    total_evals = max(1, len(seeds) * len(rows))
    return {
        "count": len(rows),
        "libraries": sorted({r["library"] for r in rows}),
        "joint_grounded_exact_counts_seeds": per_seed_exact_counts,
        "joint_grounded_total_correct": sum(per_seed_exact_counts),
        "joint_grounded_total_evaluations": len(seeds) * len(rows),
        "joint_grounded_accuracy_seeds_pct": per_seed_acc,
        "joint_grounded_accuracy_mean_pct": round(100.0 * sum(per_seed_exact_counts) / total_evals, 2),
        "status_macro_f1_seeds_pct": per_seed_f1,
        "status_macro_f1_mean_pct": round(sum(per_seed_f1) / len(per_seed_f1), 2),
        "non_abstain_span_accuracy_mean_pct": round(
            100.0 * sum(per_seed_span_hits) / max(1, total_non_abstain_evals), 2
        ),
        "abstain_hallucination_rate_mean_pct": round(
            100.0 * sum(per_seed_abstain_halluc_counts) / max(1, total_abstain_evals), 2
        ),
        "trivial_always_abstain_baseline_pct": always_abstain_acc,
        "_per_item_hit_mean": per_item_hit_mean,
    }


@torch.no_grad()
def score_general_regression(model: Any, tokenizer: Any, items: list[dict[str, Any]], batch_size: int = 16) -> float:
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Answer accurately and concisely."},
                {"role": "user", "content": it["prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in items
    ]
    device = next(model.parameters()).device
    correct = 0
    for start in range(0, len(prompts), batch_size):
        b_prompts = prompts[start : start + batch_size]
        b_items = items[start : start + batch_size]
        enc = tokenizer(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        outs = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
        for txt, it in zip(outs, b_items):
            clean_txt = txt.replace(",", "")
            nums = re.findall(r"-?\d+", clean_txt)
            pred = nums[-1] if nums else clean_txt.strip()
            if pred == str(it["expected"]).strip():
                correct += 1
    return round(100.0 * correct / max(1, len(items)), 2)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit else rows


def _call_hub_with_fallback(fn: Any, *args: Any, force_anonymous: bool = False, **kwargs: Any) -> Any:
    """Allow ambient Hugging Face cache/token when present and fall back cleanly to anonymous `token=False`."""
    if force_anonymous:
        return fn(*args, token=False, **kwargs)
    try:
        return fn(*args, token=None, **kwargs)
    except Exception:
        return fn(*args, token=False, **kwargs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--side", choices=("base", "trained", "both"), default="both")
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--trained-adapter", type=str, default=None)
    ap.add_argument("--template-control-adapter", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--use-hf-auth", action="store_true", help="Allow ambient HF_TOKEN (enabled by default with anonymous fallback).")
    ap.add_argument("--no-hf-auth", action="store_true", help="Force anonymous Hub requests with token=False.")
    args = ap.parse_args()

    t0 = time.monotonic()
    proto = json.loads(args.protocol.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    force_anon = bool(args.no_hf_auth and not args.use_hf_auth)

    if args.eval_dir and args.eval_dir.is_dir():
        eval_root = args.eval_dir
    else:
        dl = _call_hub_with_fallback(
            snapshot_download,
            repo_id=proto["eval_dataset"],
            repo_type="dataset",
            force_anonymous=force_anon,
        )
        eval_root = Path(dl)

    unseen_rows = load_jsonl(eval_root / proto["primary_split"], args.limit)
    reg128 = load_jsonl(eval_root / proto["regression_split"], args.limit)

    base_id = proto["base_model"]
    trained_id = args.trained_adapter or proto["trained_checkpoint"]
    seeds = list(proto["seeds"])
    temp = float(proto["temperature"])
    top_p = float(proto["top_p"])
    max_new = int(proto["max_new_tokens"])
    max_len = int(proto["max_length"])
    bs = int(proto["batch_size"])

    print(f"Loading tokenizer and Mistral3ForConditionalGeneration {base_id}...", flush=True)
    tokenizer = _call_hub_with_fallback(AutoTokenizer.from_pretrained, base_id, force_anonymous=force_anon)
    base_model = _call_hub_with_fallback(
        Mistral3ForConditionalGeneration.from_pretrained,
        base_id,
        force_anonymous=force_anon,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    base_model.eval()

    model = base_model
    has_peft = False
    if args.side in ("trained", "both"):
        print(f"Attaching trained DocProof LoRA adapter {trained_id}...", flush=True)
        model = _call_hub_with_fallback(
            PeftModel.from_pretrained,
            base_model,
            trained_id,
            force_anonymous=force_anon,
            adapter_name="nebius_docproof",
        )
        if args.template_control_adapter:
            print(f"Attaching template-control LoRA adapter {args.template_control_adapter}...", flush=True)
            _call_hub_with_fallback(
                model.load_adapter,
                args.template_control_adapter,
                force_anonymous=force_anon,
                adapter_name="template_control",
            )
        model.eval()
        has_peft = True

    results: dict[str, Any] = {
        "protocol": proto["protocol_id"],
        "base_model": base_id,
        "trained_checkpoint": trained_id,
        "seeds": seeds,
        "sides": {},
    }

    hit_vectors: dict[str, list[float]] = {}

    def _run_side(label: str) -> dict[str, Any]:
        print(f"Evaluating side={label} on unseen libraries + 128 regression items...", flush=True)
        sp_out = evaluate_docproof_split(model, tokenizer, unseen_rows, seeds, temp, top_p, max_new, max_len, bs)
        reg_acc = score_general_regression(model, tokenizer, reg128)
        hit_vectors[label] = sp_out.pop("_per_item_hit_mean")
        sp_out["general_regression_128_accuracy_pct"] = reg_acc
        return sp_out

    if args.side in ("base", "both"):
        if has_peft:
            with model.disable_adapter():
                results["sides"]["base"] = _run_side("base")
        else:
            results["sides"]["base"] = _run_side("base")

    if args.side in ("trained", "both"):
        model.set_adapter("nebius_docproof")
        results["sides"]["trained"] = _run_side("trained")
        if args.template_control_adapter:
            model.set_adapter("template_control")
            results["sides"]["template_control_ablation"] = _run_side("template_control")

    if "base" in hit_vectors and "trained" in hit_vectors:
        results["paired_bootstrap_trained_vs_base"] = cluster_bootstrap_joint_acc_diff(
            unseen_rows,
            hit_vectors["base"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )

    if "template_control" in hit_vectors and "trained" in hit_vectors:
        results["causal_nebius_ablation_vs_template_control"] = cluster_bootstrap_joint_acc_diff(
            unseen_rows,
            hit_vectors["template_control"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )

    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_file = args.output_dir / "docproof_eval_summary.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("DOCPROOF_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
