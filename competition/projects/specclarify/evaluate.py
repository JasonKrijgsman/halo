#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluator for GPT-OSS 20B SpecClarify Triage (`ft-gpt-oss` + `baseten`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU. Uses ambient Hugging Face cache
or credentials when present and falls back cleanly to anonymous `token=False` downloads.
Loads `openai/gpt-oss-20b` dequantized to bfloat16 (`Mxfp4Config(dequantize=True)`) with live frozen attention sinks,
applies `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja`, and evaluates the unmodified base model (`disable_adapter()`)
and the Halo-trained attention LoRA adapter across 3 locked evaluation seeds on:
  1. `test_unseen_domains.jsonl`: 300 solver-verified engineering tickets across 2 completely unseen domains
     (`envoy_circuit_breaker` and `clickhouse_mergetree`).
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
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

STATUS_CLASSES = ("actionable", "needs_clarification", "contradictory")


def parse_specclarify_json(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    for stop_tok in ("<|return|>", "<|end|>", "<|start|>"):
        if stop_tok in txt:
            txt = txt.split(stop_tok, 1)[0].strip()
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
            mp = obj.get("missing_parameter")
            mp_norm = str(mp).strip() if mp is not None and str(mp).strip().lower() not in ("", "null", "none") else None
            cp = obj.get("conflicting_parameters")
            cp_norm = sorted(str(x).strip() for x in cp if str(x).strip()) if isinstance(cp, list) else []
            rc = obj.get("resolved_config")
            rc_norm: dict[str, int] | None = None
            if isinstance(rc, dict) and rc:
                rc_norm = {}
                for k, v in rc.items():
                    try:
                        rc_norm[str(k).strip()] = int(v)
                    except (TypeError, ValueError):
                        rc_norm[str(k).strip()] = -999999
            return {
                "valid_json": True,
                "status": st,
                "missing_parameter": mp_norm,
                "conflicting_parameters": cp_norm,
                "resolved_config": rc_norm,
            }
    except Exception:
        pass
    return {
        "valid_json": False,
        "status": "invalid",
        "missing_parameter": None,
        "conflicting_parameters": [],
        "resolved_config": None,
    }


def is_joint_exact_spec(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    gst = str(gold["status"]).strip().lower()
    if not pred["valid_json"] or pred["status"] != gst:
        return False
    if gst == "actionable":
        return (
            pred["missing_parameter"] is None
            and pred["conflicting_parameters"] == []
            and isinstance(pred["resolved_config"], dict)
            and pred["resolved_config"] == {str(k): int(v) for k, v in gold["resolved_config"].items()}
        )
    if gst == "needs_clarification":
        return (
            pred["missing_parameter"] == str(gold["missing_parameter"]).strip()
            and pred["conflicting_parameters"] == []
            and pred["resolved_config"] is None
        )
    if gst == "contradictory":
        return (
            pred["missing_parameter"] is None
            and pred["conflicting_parameters"] == sorted(str(x).strip() for x in gold["conflicting_parameters"])
            and pred["resolved_config"] is None
        )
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


def paired_bootstrap_diff(
    base_hits: list[float],
    trained_hits: list[float],
    draws: int = 2000,
    seed: int = 20261212,
) -> dict[str, float]:
    n = len(base_hits)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_acc = 100.0 * sum(base_hits[i] for i in idxs) / max(1, n)
        t_acc = 100.0 * sum(trained_hits[i] for i in idxs) / max(1, n)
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


def resolve_eos_ids(tokenizer: Any) -> list[int]:
    ids: set[int] = set()
    if isinstance(tokenizer.eos_token_id, int):
        ids.add(tokenizer.eos_token_id)
    elif isinstance(tokenizer.eos_token_id, list):
        ids.update(int(x) for x in tokenizer.eos_token_id)
    for tok_str in ("<|return|>", "<|end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return sorted(ids)


@torch.no_grad()
def evaluate_spec_split(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    seeds: list[int],
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    max_length: int,
    batch_size: int,
    eos_ids: list[int],
) -> dict[str, Any]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_ids[0]

    prompts = [
        tokenizer.apply_chat_template(
            [m for m in r["messages"] if m["role"] != "assistant"],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    device = next(model.parameters()).device

    seed_joint_counts: list[int] = []
    seed_joint_accs: list[float] = []
    seed_f1s: list[float] = []
    seed_missing_accs: list[float] = []
    seed_conflict_accs: list[float] = []
    seed_config_accs: list[float] = []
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
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_toks = gen[:, enc["input_ids"].shape[1] :]
            txts = tokenizer.batch_decode(new_toks, skip_special_tokens=False)
            for t in txts:
                preds.append(parse_specclarify_json(t))

        joint_hits = 0
        act_tot = act_hits = 0
        clar_tot = clar_hits = 0
        conf_tot = conf_hits = 0
        g_st: list[str] = []
        p_st: list[str] = []

        for idx, (r, pr) in enumerate(zip(rows, preds)):
            gold = r["gold_target"]
            gst = str(gold["status"]).strip().lower()
            g_st.append(gst)
            p_st.append(pr["status"])
            hit = is_joint_exact_spec(gold, pr)
            if hit:
                joint_hits += 1
                per_item_hit_sum[idx] += 1.0
            if gst == "actionable":
                act_tot += 1
                act_hits += int(hit)
            elif gst == "needs_clarification":
                clar_tot += 1
                clar_hits += int(hit)
            elif gst == "contradictory":
                conf_tot += 1
                conf_hits += int(hit)

        seed_joint_counts.append(joint_hits)
        seed_joint_accs.append(round(100.0 * joint_hits / max(1, len(rows)), 2))
        seed_f1s.append(compute_macro_f1(g_st, p_st))
        seed_config_accs.append(round(100.0 * act_hits / max(1, act_tot), 2))
        seed_missing_accs.append(round(100.0 * clar_hits / max(1, clar_tot), 2))
        seed_conflict_accs.append(round(100.0 * conf_hits / max(1, conf_tot), 2))

    total_evals = max(1, len(seeds) * len(rows))
    return {
        "count": len(rows),
        "domains": sorted({r["domain"] for r in rows}),
        "joint_exact_spec_triage_counts_seeds": seed_joint_counts,
        "joint_exact_spec_triage_total_correct": sum(seed_joint_counts),
        "joint_exact_spec_triage_total_evaluations": len(seeds) * len(rows),
        "joint_exact_spec_triage_accuracy_seeds_pct": seed_joint_accs,
        "joint_exact_spec_triage_accuracy_mean_pct": round(100.0 * sum(seed_joint_counts) / total_evals, 2),
        "status_macro_f1_seeds_pct": seed_f1s,
        "status_macro_f1_mean_pct": round(sum(seed_f1s) / len(seed_f1s), 2),
        "actionable_config_exact_mean_pct": round(sum(seed_config_accs) / len(seed_config_accs), 2),
        "missing_param_localization_mean_pct": round(sum(seed_missing_accs) / len(seed_missing_accs), 2),
        "conflict_pair_localization_mean_pct": round(sum(seed_conflict_accs) / len(seed_conflict_accs), 2),
        "_per_item_hit_mean": [h / len(seeds) for h in per_item_hit_sum],
    }


@torch.no_grad()
def score_general_regression(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    eos_ids: list[int],
    batch_size: int = 16,
) -> float:
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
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
            max_new_tokens=96,
            do_sample=False,
            eos_token_id=eos_ids,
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

    repo_root = args.protocol.resolve().parents[2]
    jinja_path = repo_root / proto["chat_template_path"]

    print(f"Loading tokenizer and GPT-OSS 20B ({base_id}) dequantized to bfloat16...", flush=True)
    tokenizer = _call_hub_with_fallback(AutoTokenizer.from_pretrained, base_id, force_anonymous=force_anon)
    tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    eos_ids = resolve_eos_ids(tokenizer)

    base_model = _call_hub_with_fallback(
        AutoModelForCausalLM.from_pretrained,
        base_id,
        force_anonymous=force_anon,
        quantization_config=Mxfp4Config(dequantize=True),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    base_model.eval()

    model = base_model
    has_peft = False
    if args.side in ("trained", "both"):
        print(f"Attaching trained SpecClarify LoRA adapter {trained_id}...", flush=True)
        model = _call_hub_with_fallback(
            PeftModel.from_pretrained,
            base_model,
            trained_id,
            force_anonymous=force_anon,
            adapter_name="baseten_specclarify",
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
        print(f"Evaluating side={label} on unseen domains + 128 regression items...", flush=True)
        sp_out = evaluate_spec_split(model, tokenizer, unseen_rows, seeds, temp, top_p, max_new, max_len, bs, eos_ids)
        reg_acc = score_general_regression(model, tokenizer, reg128, eos_ids)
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
        model.set_adapter("baseten_specclarify")
        results["sides"]["trained"] = _run_side("trained")
        if args.template_control_adapter:
            model.set_adapter("template_control")
            results["sides"]["template_control_ablation"] = _run_side("template_control")

    if "base" in hit_vectors and "trained" in hit_vectors:
        results["paired_bootstrap_trained_vs_base"] = paired_bootstrap_diff(
            hit_vectors["base"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )
    if "template_control" in hit_vectors and "trained" in hit_vectors:
        results["causal_baseten_ablation_vs_template_control"] = paired_bootstrap_diff(
            hit_vectors["template_control"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )

    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_file = args.output_dir / "specclarify_eval_summary.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("SPECCLARIFY_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
