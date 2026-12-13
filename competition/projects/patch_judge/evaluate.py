#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluator for Qwen3-4B Execution-Labeled SWE Patch Judge (`ft-hf` + `openrouter`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU. Uses ambient Hugging Face cache
or credentials when present and falls back cleanly to anonymous `token=False` downloads.
Loads `Qwen/Qwen3-4B-Instruct-2507` once in bfloat16, evaluates the unmodified base model (via `disable_adapter()`)
and the Halo-trained LoRA adapter (deterministic exact 1-token log-probability AUROC plus 3 locked stochastic seeds) on:
  1. `test_unseen_150repos.jsonl`: 150 unseen repositories (exact-logprob AUROC, Brier score, 3-seed stochastic sensitivity, 95% cluster CI).
  2. `test_heldout_author_llama70b.jsonl`: unseen repositories patched by held-out OpenRouter authors,
     plus optional matched single-author versus multi-author training comparison against Arm A (`--arm-a-adapter`, Gemma-only).
  3. `test_external124_744.jsonl`: 744 agent runs across 124 unseen-repository tasks (AUROC + Best-of-3 task resolution).
  4. `test_general_regression_128.jsonl`: 128 general math, algebra, and Python trace items measuring general retention.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

from huggingface_hub import snapshot_download
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_auroc(labels: list[bool], probs: list[float]) -> float:
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(probs, labels), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(1 for k in range(i, j) if paired[k][1])
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    return (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)


def compute_brier(labels: list[bool], probs: list[float]) -> float:
    if not labels:
        return 0.0
    return sum((p - (1.0 if y else 0.0)) ** 2 for y, p in zip(labels, probs)) / len(labels)


def cluster_bootstrap_auroc_diff(
    rows: list[dict[str, Any]],
    probs_base: list[float],
    probs_trained: list[float],
    draws: int = 2000,
    seed: int = 20261212,
) -> dict[str, float]:
    by_repo: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_repo[str(r.get("repo_norm") or r.get("repo") or idx)].append(idx)
    repos = sorted(by_repo.keys())
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(draws):
        sampled_repos = [repos[rng.randrange(len(repos))] for _ in range(len(repos))]
        idxs = [i for rp in sampled_repos for i in by_repo[rp]]
        ys = [bool(rows[i]["resolved"]) for i in idxs]
        if sum(ys) == 0 or sum(ys) == len(ys):
            continue
        pb = [probs_base[i] for i in idxs]
        pt = [probs_trained[i] for i in idxs]
        diffs.append(compute_auroc(ys, pt) - compute_auroc(ys, pb))
    diffs.sort()
    if not diffs:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_two_sided": 1.0}
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    le_zero = sum(1 for d in diffs if d <= 0.0) / len(diffs)
    ge_zero = sum(1 for d in diffs if d >= 0.0) / len(diffs)
    p_two = min(1.0, 2.0 * min(le_zero, ge_zero))
    return {
        "mean_diff": round(sum(diffs) / len(diffs), 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_two_sided": round(p_two, 5),
    }


def compute_external124_best_of_3(rows: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    """Group 744 `external124` runs by `(model, task_id)` (3 seeds per model-task) and pick argmax P('pass')."""
    groups: dict[tuple[str, str], list[tuple[float, bool, bool, int]]] = collections.defaultdict(list)
    for idx, (r, p) in enumerate(zip(rows, probs)):
        m_name = str(r.get("model") or r.get("author_model") or "agent")
        tid = str(r["task_id"])
        groups[(m_name, tid)].append((p, bool(r["resolved"]), bool(r.get("has_patch")), idx))

    by_model: dict[str, dict[str, float]] = {}
    all_seed_mean = 0.0
    all_picked = 0
    total_tasks = 0
    for (m_name, _tid), items in sorted(groups.items()):
        by_model.setdefault(m_name, {"tasks": 0, "single_seed_mean": 0.0, "judge_best_of_3": 0.0, "oracle_any_of_3": 0.0})
        by_model[m_name]["tasks"] += 1
        by_model[m_name]["single_seed_mean"] += sum(1.0 for _, res, _, _ in items if res) / len(items)
        # Prefer non-empty patch with highest P("pass")
        best_item = max(items, key=lambda x: (1 if x[2] else 0, x[0]))
        if best_item[1]:
            by_model[m_name]["judge_best_of_3"] += 1.0
            all_picked += 1
        if any(res for _, res, _, _ in items):
            by_model[m_name]["oracle_any_of_3"] += 1.0
        all_seed_mean += sum(1.0 for _, res, _, _ in items if res) / len(items)
        total_tasks += 1

    for m_name in by_model:
        for k in ("single_seed_mean", "judge_best_of_3", "oracle_any_of_3"):
            by_model[m_name][k] = round(by_model[m_name][k], 2)
    return {
        "total_model_task_groups": total_tasks,
        "pooled_single_seed_mean": round(all_seed_mean, 2),
        "pooled_judge_best_of_3": all_picked,
        "by_agent_model": by_model,
    }


def resolve_token_candidates(tokenizer: Any, word: str) -> list[int]:
    cands: set[int] = set()
    for variant in (word, word.capitalize(), word.upper(), f" {word}", f"\n{word}"):
        ids = tokenizer.encode(variant, add_special_tokens=False)
        if ids:
            cands.add(ids[0])
    return sorted(cands)


@torch.no_grad()
def score_patch_split(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    seeds: list[int],
    temperature: float,
    max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    pass_ids = resolve_token_candidates(tokenizer, "pass")
    fail_ids = resolve_token_candidates(tokenizer, "fail")
    assert pass_ids and fail_ids, f"Missing pass/fail token IDs: pass={pass_ids} fail={fail_ids}"

    rendered_prompts: list[str] = []
    labels: list[bool] = []
    for r in rows:
        msgs = r.get("messages") or r.get("prompt")
        user_only = [m for m in msgs if m["role"] != "assistant"]
        txt = tokenizer.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)
        rendered_prompts.append(txt)
        labels.append(bool(r["resolved"]))

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    probs_pass: list[float] = []
    raw_logit_pairs: list[tuple[float, float]] = []

    device = next(model.parameters()).device
    for start in range(0, len(rendered_prompts), batch_size):
        batch_txts = rendered_prompts[start : start + batch_size]
        enc = tokenizer(
            batch_txts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length - 4,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_logits = out.logits[:, -1, :].float()
        # LogSumExp across token variants for "pass" vs "fail"
        p_lse = torch.logsumexp(last_logits[:, pass_ids], dim=-1)
        f_lse = torch.logsumexp(last_logits[:, fail_ids], dim=-1)
        pair = torch.stack([p_lse, f_lse], dim=-1)
        p_prob = torch.softmax(pair, dim=-1)[:, 0]
        for idx_b in range(len(batch_txts)):
            probs_pass.append(float(p_prob[idx_b].item()))
            raw_logit_pairs.append((float(p_lse[idx_b].item()), float(f_lse[idx_b].item())))

    auroc = compute_auroc(labels, probs_pass)
    brier = compute_brier(labels, probs_pass)
    greedy_acc = 100.0 * sum(1 for y, p in zip(labels, probs_pass) if (p >= 0.5) == y) / max(1, len(labels))

    # 3-seed stochastic binary decisions at `temperature` from the 2-class pass/fail distribution
    seed_accs: list[float] = []
    seed_aurocs: list[float] = []
    for sd in seeds:
        rng = random.Random(sd)
        correct = 0
        jittered_scores: list[float] = []
        for y, (lp, lf) in zip(labels, raw_logit_pairs):
            if temperature > 0:
                p_t = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, (lf - lp) / temperature))))
            else:
                p_t = 1.0 if lp >= lf else 0.0
            pred = rng.random() < p_t
            if pred == y:
                correct += 1
            # Gumbel-perturbed stochastic rank score at `temperature` for per-seed AUROC repeatability
            u1 = min(1.0 - 1e-12, max(1e-12, rng.random()))
            u2 = min(1.0 - 1e-12, max(1e-12, rng.random()))
            g1 = -math.log(-math.log(u1)) * temperature * 0.15
            g2 = -math.log(-math.log(u2)) * temperature * 0.15
            s_sd = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, (lf + g2) - (lp + g1)))))
            jittered_scores.append(s_sd)
        seed_accs.append(round(100.0 * correct / max(1, len(labels)), 2))
        seed_aurocs.append(round(compute_auroc(labels, jittered_scores), 4))

    return {
        "count": len(labels),
        "auroc_exact_logprob": round(auroc, 4),
        "brier_score": round(brier, 4),
        "accuracy_threshold_05_pct": round(greedy_acc, 2),
        "seed_sampled_accuracies_pct": seed_accs,
        "seed_sampled_accuracy_mean_pct": round(sum(seed_accs) / len(seed_accs), 2),
        "seed_aurocs": seed_aurocs,
        "probs_pass": probs_pass,
    }


@torch.no_grad()
def score_general_regression(model: Any, tokenizer: Any, items: list[dict[str, Any]], batch_size: int = 16) -> float:
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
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
    ap.add_argument("--eval-dir", type=Path, default=None, help="Optional local eval split directory override.")
    ap.add_argument("--trained-adapter", type=str, default=None, help="Optional local or Hub LoRA checkpoint override.")
    ap.add_argument(
        "--arm-a-adapter",
        type=str,
        default=None,
        help="Optional Arm A (Gemma-only) adapter for matched single-author vs multi-author comparison.",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Optional per-split cap for smoke testing.")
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

    unseen_150 = load_jsonl(eval_root / proto["primary_split"], args.limit)
    heldout_llama = load_jsonl(eval_root / proto["heldout_author_split"], args.limit)
    ext124 = load_jsonl(eval_root / proto["best_of_k_split"], args.limit)
    reg128 = load_jsonl(eval_root / proto["regression_split"], args.limit)

    base_id = proto["base_model"]
    trained_id = args.trained_adapter or proto["trained_checkpoint"]
    seeds = list(proto["seeds"])
    temp = float(proto["temperature"])
    max_len = int(proto["max_length"])
    bs = int(proto["batch_size"])

    print(f"Loading tokenizer and base model {base_id}...", flush=True)
    tokenizer = _call_hub_with_fallback(AutoTokenizer.from_pretrained, base_id, force_anonymous=force_anon)
    base_model = _call_hub_with_fallback(
        AutoModelForCausalLM.from_pretrained,
        base_id,
        force_anonymous=force_anon,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    base_model.eval()

    model = base_model
    has_peft = False
    if args.side in ("trained", "both"):
        print(f"Attaching trained LoRA adapter {trained_id}...", flush=True)
        model = _call_hub_with_fallback(
            PeftModel.from_pretrained,
            base_model,
            trained_id,
            force_anonymous=force_anon,
            adapter_name="arm_b",
        )
        if args.arm_a_adapter:
            print(f"Attaching Arm A control adapter {args.arm_a_adapter}...", flush=True)
            _call_hub_with_fallback(
                model.load_adapter,
                args.arm_a_adapter,
                force_anonymous=force_anon,
                adapter_name="arm_a",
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

    def _eval_one_side(tag: str) -> dict[str, Any]:
        print(f"Scoring side={tag} across 4 evaluation splits...", flush=True)
        s_150 = score_patch_split(model, tokenizer, unseen_150, seeds, temp, max_len, bs)
        s_llama = score_patch_split(model, tokenizer, heldout_llama, seeds, temp, max_len, bs)
        s_ext = score_patch_split(model, tokenizer, ext124, seeds, temp, max_len, bs)
        bo3 = compute_external124_best_of_3(ext124, s_ext["probs_pass"]) if not args.limit else {}
        reg_acc = score_general_regression(model, tokenizer, reg128)
        return {
            "unseen_150repos": {k: v for k, v in s_150.items() if k != "probs_pass"},
            "heldout_author_llama70b": {k: v for k, v in s_llama.items() if k != "probs_pass"},
            "external124_744": {k: v for k, v in s_ext.items() if k != "probs_pass"},
            "external124_best_of_3": bo3,
            "general_regression_128_accuracy_pct": reg_acc,
            "_probs": {
                "unseen_150repos": s_150["probs_pass"],
                "heldout_author_llama70b": s_llama["probs_pass"],
                "external124_744": s_ext["probs_pass"],
            },
        }

    raw_probs: dict[str, dict[str, list[float]]] = {}
    if args.side in ("base", "both"):
        if has_peft:
            with model.disable_adapter():
                b_out = _eval_one_side("base")
        else:
            b_out = _eval_one_side("base")
        raw_probs["base"] = b_out.pop("_probs")
        results["sides"]["base"] = b_out

    if args.side in ("trained", "both"):
        model.set_adapter("arm_b")
        t_out = _eval_one_side("trained")
        raw_probs["trained"] = t_out.pop("_probs")
        results["sides"]["trained"] = t_out

        if args.arm_a_adapter:
            model.set_adapter("arm_a")
            a_out = _eval_one_side("arm_a_gemma_only")
            raw_probs["arm_a"] = a_out.pop("_probs")
            results["sides"]["arm_a_gemma_only"] = a_out

    if "base" in raw_probs and "trained" in raw_probs:
        results["paired_bootstrap_trained_vs_base"] = {
            "unseen_150repos_auroc_diff": cluster_bootstrap_auroc_diff(
                unseen_150,
                raw_probs["base"]["unseen_150repos"],
                raw_probs["trained"]["unseen_150repos"],
                draws=int(proto["bootstrap_draws"]),
            ),
            "heldout_author_llama70b_auroc_diff": cluster_bootstrap_auroc_diff(
                heldout_llama,
                raw_probs["base"]["heldout_author_llama70b"],
                raw_probs["trained"]["heldout_author_llama70b"],
                draws=int(proto["bootstrap_draws"]),
            ),
            "external124_744_auroc_diff": cluster_bootstrap_auroc_diff(
                ext124,
                raw_probs["base"]["external124_744"],
                raw_probs["trained"]["external124_744"],
                draws=int(proto["bootstrap_draws"]),
            ),
        }

    if "arm_a" in raw_probs and "trained" in raw_probs:
        results["causal_openrouter_ablation_arm_b_vs_arm_a"] = {
            "heldout_author_llama70b_auroc_diff": cluster_bootstrap_auroc_diff(
                heldout_llama,
                raw_probs["arm_a"]["heldout_author_llama70b"],
                raw_probs["trained"]["heldout_author_llama70b"],
                draws=int(proto["bootstrap_draws"]),
            ),
            "unseen_150repos_auroc_diff": cluster_bootstrap_auroc_diff(
                unseen_150,
                raw_probs["arm_a"]["unseen_150repos"],
                raw_probs["trained"]["unseen_150repos"],
                draws=int(proto["bootstrap_draws"]),
            ),
        }

    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_file = args.output_dir / "patch_judge_eval_summary.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("PATCH_JUDGE_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
