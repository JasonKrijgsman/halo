#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Docker-free evaluator and paired gate tester for the Gemma 4 26B-A4B Patch Judge.

Scores `[task + last check + final patch]` rows by `P("pass")` - the binary normalized probability
assigned to token `"pass"` (id 4373) vs `"fail"` (id 33955) immediately after `<|turn>model\\n`.

Supports two execution modes so it runs anywhere the public Halo image runs with ZERO Docker:
  1. Direct PyTorch / Transformers (`--model google/gemma-4-26B-A4B-it` or a PEFT/merged directory
     or public HuggingFace repo id; requires no vLLM, no Docker, and no HF_TOKEN on public repos).
  2. OpenAI-compatible vLLM endpoint (`--base-url http://127.0.0.1:8000/v1 --model <served_name>`),
     using `/v1/completions` with `max_tokens=1, temperature=0.0, logprobs=20` for high-throughput
     concurrent prefill scoring on a single GPU.

Also provides `--compare` mode to evaluate the pre-registered 10 Dec 2026 gates (paired bootstrap
95% CIs of `trained - plain` on `val_200repos` and `test_external124_744`, plus best-of-3 patch
selection on `external124` against the `25.33` / `23.00` fixed check-after-last-edit rule).
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
from typing import Any
import urllib.error
import urllib.request

PASS_STRINGS = frozenset({"pass", "▁pass"})
FAIL_STRINGS = frozenset({"fail", "▁fail"})
PASS_TOKEN_ID = 4373
FAIL_TOKEN_ID = 33955
BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PUBLIC_EVAL_HF_REPO = "JasonKrijgsman/halo-gemma4-swe-posttrain"
PUBLIC_EVAL_HF_SUBDIR = "patch_judge_v8"


def render_gemma4_judge_prompt(messages: list[dict[str, str]]) -> str:
    """Render single-turn user message with Gemma 4's stock non-thinking template (`enable_thinking=False`)."""
    user_msg = ""
    for m in messages:
        if m.get("role") == "user":
            user_msg = (m.get("content") or "").strip()
            break
    if not user_msg:
        raise ValueError("Row prompt contains no user message.")
    return f"<bos><|turn>user\n{user_msg}<turn|>\n<|turn>model\n"


def binary_prob_from_logprobs(lp_pass: float | None, lp_fail: float | None, floor_lp: float = -25.0) -> float:
    """Compute `P('pass') = sigmoid(lp_pass - lp_fail)` with safe floor when one token falls outside top-k."""
    a = lp_pass if lp_pass is not None else floor_lp
    b = lp_fail if lp_fail is not None else floor_lp
    diff = max(-60.0, min(60.0, a - b))
    return 1.0 / (1.0 + math.exp(-diff))


def extract_pass_fail_from_vllm_top_logprobs(top_logprobs: dict[str, float]) -> tuple[float | None, float | None, str]:
    """Extract logprobs for `pass` and `fail` from vLLM `/v1/completions` `top_logprobs[0]` dict."""
    lp_pass: float | None = None
    lp_fail: float | None = None
    top1_tok = ""
    best_lp = -1e30
    for tok_str, lp in top_logprobs.items():
        val = float(lp)
        if val > best_lp:
            best_lp = val
            top1_tok = tok_str
        norm = tok_str.strip().lower()
        if tok_str in PASS_STRINGS or norm == "pass":
            if lp_pass is None or val > lp_pass:
                lp_pass = val
        elif tok_str in FAIL_STRINGS or norm == "fail":
            if lp_fail is None or val > lp_fail:
                lp_fail = val
    floor_lp = (min(float(v) for v in top_logprobs.values()) - 1.0) if top_logprobs else -25.0
    if lp_pass is None and lp_fail is not None:
        lp_pass = min(floor_lp, lp_fail - 1.0)
    elif lp_fail is None and lp_pass is not None:
        lp_fail = min(floor_lp, lp_pass - 1.0)
    return lp_pass, lp_fail, top1_tok


def load_eval_jsonl(dataset_arg: str) -> list[dict[str, Any]]:
    """Load JSONL from local path, falling back to token-free public HuggingFace HTTPS if absent."""
    p = Path(dataset_arg)
    if p.is_file():
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Public token-free HTTPS fetch (`repo_id::filename.jsonl` or filename inside PUBLIC_EVAL_HF_REPO)
    if "::" in dataset_arg:
        repo_id, filename = dataset_arg.split("::", 1)
    else:
        rel_name = dataset_arg.lstrip("/") if "/" in dataset_arg else f"{PUBLIC_EVAL_HF_SUBDIR}/{p.name}"
        repo_id, filename = PUBLIC_EVAL_HF_REPO, rel_name
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "halo-patch-judge-eval/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def score_via_vllm(
    rows: list[dict[str, Any]],
    base_url: str,
    served_model: str,
    workers: int = 24,
    api_key: str = "EMPTY",
) -> list[dict[str, Any]]:
    endpoint = base_url.rstrip("/") + "/completions"

    def score_one(idx_row: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, row = idx_row
        rendered = render_gemma4_judge_prompt(row["prompt"])
        # Note: vLLM adds BOS unless add_special_tokens=False is passed; passing add_special_tokens=False
        # preserves our exact `<bos><|turn>user...` token sequence bit-for-bit with Halo SFT!
        payload = {
            "model": served_model,
            "prompt": rendered,
            "add_special_tokens": False,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                choice = obj["choices"][0]
                top_lp = (choice.get("logprobs") or {}).get("top_logprobs", [{}])[0] or {}
                lp_pass, lp_fail, top1_tok = extract_pass_fail_from_vllm_top_logprobs(top_lp)
                p_pass = binary_prob_from_logprobs(lp_pass, lp_fail)
                out = {k: v for k, v in row.items() if k != "prompt"}
                out.update(
                    {
                        "scored_model": served_model,
                        "lp_pass": lp_pass,
                        "lp_fail": lp_fail,
                        "p_pass": p_pass,
                        "top1_token": top1_tok,
                        "valid_binary_top1": top1_tok.strip().lower() in ("pass", "fail"),
                    }
                )
                return idx, out
            except Exception as exc:  # pragma: no cover - transient network retry
                last_err = exc
                import time
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed scoring row {row.get('row_id')} after 4 attempts: {last_err}")

    results: list[dict[str, Any] | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(score_one, (i, r)) for i, r in enumerate(rows)]
        for fut in as_completed(futs):
            idx, scored = fut.result()
            results[idx] = scored
    return [r for r in results if r is not None]


def _from_pretrained_with_fallback(loader: Any, model_id: str, **kwargs: Any) -> Any:
    """Load HF artifacts preferring local cache, then ambient HF token, then anonymous `token=False`."""
    if Path(model_id).exists() or "local_files_only" in kwargs or "token" in kwargs:
        return loader(model_id, **kwargs)
    for extra in ({"local_files_only": True}, {"token": None}, {"token": False}):
        try:
            return loader(model_id, **kwargs, **extra)
        except Exception as exc:
            if extra == {"token": False}:
                raise exc
    return loader(model_id, **kwargs)


def score_via_transformers(
    rows: list[dict[str, Any]],
    model_name_or_path: str,
    adapter_path: str | None = None,
    revision: str | None = None,
) -> list[dict[str, Any]]:
    """Direct single-GPU PyTorch prefill scoring (runs natively on `halo:blackwell-1.3.0`, zero vLLM/Docker)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    # Auto-detect PEFT adapter directory / repo
    resolved_base = model_name_or_path
    resolved_adapter = adapter_path
    p_cand = Path(model_name_or_path)
    if resolved_adapter is None and p_cand.is_dir() and (p_cand / "adapter_config.json").is_file():
        acfg = json.loads((p_cand / "adapter_config.json").read_text(encoding="utf-8"))
        resolved_base = acfg.get("base_model_name_or_path") or BASE_MODEL_ID
        resolved_adapter = model_name_or_path

    rev = revision or (BASE_MODEL_REVISION if resolved_base == BASE_MODEL_ID else None)
    tok = _from_pretrained_with_fallback(AutoTokenizer.from_pretrained, resolved_base, revision=rev)
    cfg = _from_pretrained_with_fallback(AutoConfig.from_pretrained, resolved_base, revision=rev)

    # Gemma 4 checkpoints load via AutoModelForImageTextToText or AutoModelForCausalLM depending on transformers version
    try:
        from transformers import AutoModelForImageTextToText
        model = _from_pretrained_with_fallback(
            AutoModelForImageTextToText.from_pretrained,
            resolved_base,
            revision=rev,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
    except Exception:
        model = _from_pretrained_with_fallback(
            AutoModelForCausalLM.from_pretrained,
            resolved_base,
            revision=rev,
            config=cfg,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )

    if resolved_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resolved_adapter)
    model.eval()

    pass_ids = tok.encode("pass", add_special_tokens=False)
    fail_ids = tok.encode("fail", add_special_tokens=False)
    if len(pass_ids) != 1 or len(fail_ids) != 1:
        raise RuntimeError(f"Expected single-token 'pass'/'fail', got {pass_ids} / {fail_ids}")
    pid, fid = pass_ids[0], fail_ids[0]

    scored_rows: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for row in rows:
            rendered = render_gemma4_judge_prompt(row["prompt"])
            ids = tok.encode(rendered, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0, -1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            lp_pass = float(log_probs[pid].item())
            lp_fail = float(log_probs[fid].item())
            top1_id = int(torch.argmax(logits).item())
            top1_tok = tok.decode([top1_id])
            p_pass = binary_prob_from_logprobs(lp_pass, lp_fail)
            out = {k: v for k, v in row.items() if k != "prompt"}
            out.update(
                {
                    "scored_model": resolved_adapter or model_name_or_path,
                    "lp_pass": lp_pass,
                    "lp_fail": lp_fail,
                    "p_pass": p_pass,
                    "top1_token": top1_tok,
                    "valid_binary_top1": top1_tok.strip().lower() in ("pass", "fail"),
                }
            )
            scored_rows.append(out)
    return scored_rows


def compute_auroc(labels: list[bool], scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC with tie handling (0.5 credit on exact ties)."""
    pos = sorted(s for y, s in zip(labels, scores) if y)
    neg = sorted(s for y, s in zip(labels, scores) if not y)
    if not pos or not neg:
        return 0.5
    import bisect
    wins = 0.0
    for sp in pos:
        lo = bisect.bisect_left(neg, sp)
        hi = bisect.bisect_right(neg, sp)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def compute_classification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    labels = [bool(r["resolved"]) for r in rows]
    scores = [float(r["p_pass"]) for r in rows]
    n = len(rows)
    eps = 1e-7
    brier = sum((p - (1.0 if y else 0.0)) ** 2 for y, p in zip(labels, scores)) / n
    logloss = -sum(
        math.log(max(eps, p)) if y else math.log(max(eps, 1.0 - p))
        for y, p in zip(labels, scores)
    ) / n
    acc = sum((p >= 0.5) == y for y, p in zip(labels, scores)) / n
    valid_top1 = sum(1 for r in rows if r.get("valid_binary_top1")) / n
    return {
        "n": n,
        "passes": sum(labels),
        "fails": n - sum(labels),
        "auroc": round(compute_auroc(labels, scores), 6),
        "brier": round(brier, 6),
        "logloss": round(logloss, 6),
        "accuracy_at_0p5": round(acc, 6),
        "valid_binary_top1_rate": round(valid_top1, 6),
        "mean_p_pass_on_pos": round(sum(p for y, p in zip(labels, scores) if y) / max(1, sum(labels)), 6),
        "mean_p_pass_on_neg": round(sum(p for y, p in zip(labels, scores) if not y) / max(1, n - sum(labels)), 6),
    }


def evaluate_external124_best_of_3(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact best-of-3 expected passes on external124 (`plain` & `wcmax-a6`), matching `parta.py`."""
    by_model_task: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in scored_rows:
        by_model_task[r["model"]][r["task_id"]].append(r)

    report: dict[str, Any] = {}
    rank_map = {"passed": 2, "none": 1, "failed": 0, "err": 1}

    for model_name, tasks_dict in sorted(by_model_task.items()):
        def ev(score_fn) -> float:
            tot = 0.0
            for _tid, runs in tasks_dict.items():
                ne = [x for x in runs if x.get("has_patch")]
                if not ne:
                    continue
                vals = [score_fn(x) for x in ne]
                qual = [(x, v) for x, v in zip(ne, vals) if v is not None]
                if qual:
                    best = max(v for _, v in qual)
                    pool = [x for x, v in qual if v == best]
                else:
                    pool = ne
                tot += sum(1.0 for x in pool if x["resolved"]) / len(pool)
            return tot

        seeds = sorted({x["seed"] for runs in tasks_dict.values() for x in runs})
        per_seed = [
            sum(1 for runs in tasks_dict.values() for x in runs if x["seed"] == sd and x["resolved"])
            for sd in seeds
        ]
        report[model_name] = {
            "tasks": len(tasks_dict),
            "passes_per_seed": per_seed,
            "single_run_mean": round(sum(per_seed) / max(1, len(per_seed)), 4),
            "random_nonempty": round(ev(lambda _x: 0.0), 4),
            "fixed_rule_check_passed_first": round(ev(lambda x: 1.0 if x.get("check_signal") == "passed" else None), 4),
            "fixed_rule_rank_passed_none_failed": round(ev(lambda x: float(rank_map.get(x.get("check_signal", "none"), 1))), 4),
            "judge_p_pass": round(ev(lambda x: round(float(x["p_pass"]), 8)), 4),
            "judge_plus_check_tiebreak": round(
                ev(lambda x: (round(float(x["p_pass"]), 6), rank_map.get(x.get("check_signal", "none"), 1))), 4
            ),
            "oracle_any_pass": sum(1 for runs in tasks_dict.values() if any(x["resolved"] for x in runs)),
        }
    return report


def paired_cluster_bootstrap_auroc_diff(
    plain_rows: list[dict[str, Any]],
    trained_rows: list[dict[str, Any]],
    cluster_key: str,
    n_boot: int = 5000,
    seed: int = 20261210,
) -> dict[str, float]:
    """Paired cluster bootstrap 95% CI of `AUROC(trained) - AUROC(plain)` and `(-Brier_trained) - (-Brier_plain)`."""
    p_by_id = {r["row_id"]: r for r in plain_rows}
    t_by_id = {r["row_id"]: r for r in trained_rows}
    shared_ids = sorted(set(p_by_id) & set(t_by_id))
    if len(shared_ids) != len(plain_rows) or len(shared_ids) != len(trained_rows):
        raise ValueError(f"Mismatched row_ids in paired comparison: plain={len(plain_rows)}, trained={len(trained_rows)}, shared={len(shared_ids)}")

    clusters: dict[str, list[tuple[bool, float, float]]] = collections.defaultdict(list)
    for rid in shared_ids:
        pr = p_by_id[rid]
        tr = t_by_id[rid]
        ck = str(pr.get(cluster_key) or rid)
        clusters[ck].append((bool(pr["resolved"]), float(pr["p_pass"]), float(tr["p_pass"])))

    cluster_keys = sorted(clusters.keys())
    k = len(cluster_keys)
    all_y = [item[0] for ck in cluster_keys for item in clusters[ck]]
    all_p = [item[1] for ck in cluster_keys for item in clusters[ck]]
    all_t = [item[2] for ck in cluster_keys for item in clusters[ck]]

    point_auroc_plain = compute_auroc(all_y, all_p)
    point_auroc_trained = compute_auroc(all_y, all_t)
    point_diff = point_auroc_trained - point_auroc_plain

    rng = random.Random(seed)
    diffs: list[float] = []
    brier_gains: list[float] = []
    for _ in range(n_boot):
        sampled_cks = [cluster_keys[rng.randrange(k)] for _ in range(k)]
        ys: list[bool] = []
        ps: list[float] = []
        ts: list[float] = []
        for ck in sampled_cks:
            for y, p_sc, t_sc in clusters[ck]:
                ys.append(y)
                ps.append(p_sc)
                ts.append(t_sc)
        if not any(ys) or all(ys):
            continue
        diffs.append(compute_auroc(ys, ts) - compute_auroc(ys, ps))
        n_s = len(ys)
        bp = sum((p_sc - (1.0 if y else 0.0)) ** 2 for y, p_sc in zip(ys, ps)) / n_s
        bt = sum((t_sc - (1.0 if y else 0.0)) ** 2 for y, t_sc in zip(ys, ts)) / n_s
        brier_gains.append(bp - bt)

    diffs.sort()
    brier_gains.sort()
    lo_idx = max(0, int(0.025 * len(diffs)))
    hi_idx = min(len(diffs) - 1, int(0.975 * len(diffs)))
    return {
        "clusters": k,
        "rows": len(shared_ids),
        "auroc_plain": round(point_auroc_plain, 6),
        "auroc_trained": round(point_auroc_trained, 6),
        "auroc_diff_trained_minus_plain": round(point_diff, 6),
        "auroc_diff_ci95_low": round(diffs[lo_idx], 6),
        "auroc_diff_ci95_high": round(diffs[hi_idx], 6),
        "brier_reduction_ci95_low": round(brier_gains[lo_idx], 6),
        "brier_reduction_ci95_high": round(brier_gains[hi_idx], 6),
    }


def evaluate_full_gate(
    plain_val_rows: list[dict[str, Any]],
    trained_val_rows: list[dict[str, Any]],
    plain_ext_rows: list[dict[str, Any]],
    trained_ext_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all pre-registered 10 Dec 2026 (08:25 CET) Patch Judge gates."""
    val_boot_repo = paired_cluster_bootstrap_auroc_diff(plain_val_rows, trained_val_rows, cluster_key="repo_norm")
    val_boot_row = paired_cluster_bootstrap_auroc_diff(plain_val_rows, trained_val_rows, cluster_key="row_id")

    ext_boot_task = paired_cluster_bootstrap_auroc_diff(plain_ext_rows, trained_ext_rows, cluster_key="task_id")
    ext_boot_row = paired_cluster_bootstrap_auroc_diff(plain_ext_rows, trained_ext_rows, cluster_key="row_id")

    plain_ext_ne = [r for r in plain_ext_rows if r.get("has_patch")]
    trained_ext_ne = [r for r in trained_ext_rows if r.get("has_patch")]
    ext_ne_boot_task = paired_cluster_bootstrap_auroc_diff(plain_ext_ne, trained_ext_ne, cluster_key="task_id")

    bo3_plain_judge = evaluate_external124_best_of_3(plain_ext_rows)
    bo3_trained_judge = evaluate_external124_best_of_3(trained_ext_rows)

    wcmax_fixed = bo3_trained_judge["wcmax-a6"]["fixed_rule_check_passed_first"]
    plain_fixed = bo3_trained_judge["plain"]["fixed_rule_check_passed_first"]
    wcmax_trained_bo3 = bo3_trained_judge["wcmax-a6"]["judge_p_pass"]
    plain_trained_bo3 = bo3_trained_judge["plain"]["judge_p_pass"]

    gate1_val = val_boot_repo["auroc_diff_ci95_low"] > 0.0
    gate1_ext744 = ext_boot_task["auroc_diff_ci95_low"] > 0.0
    gate2_wcmax_bo3 = wcmax_trained_bo3 >= (wcmax_fixed - 1e-6)
    gate2_plain_bo3 = plain_trained_bo3 >= (plain_fixed - 1e-6)
    overall_passed = bool(gate1_val and gate1_ext744 and gate2_wcmax_bo3 and gate2_plain_bo3)

    return {
        "gate_passed": overall_passed,
        "gate_checks": {
            "val_200repos_ci95_low_gt_0": gate1_val,
            "ext124_744_ci95_low_gt_0": gate1_ext744,
            "bo3_wcmax_ge_fixed_rule": gate2_wcmax_bo3,
            "bo3_plain_ge_fixed_rule": gate2_plain_bo3,
        },
        "val_200repos": {
            "plain_metrics": compute_classification_metrics(plain_val_rows),
            "trained_metrics": compute_classification_metrics(trained_val_rows),
            "paired_repo_cluster_bootstrap": val_boot_repo,
            "paired_row_bootstrap": val_boot_row,
        },
        "test_external124_744": {
            "plain_metrics_all744": compute_classification_metrics(plain_ext_rows),
            "trained_metrics_all744": compute_classification_metrics(trained_ext_rows),
            "plain_metrics_nonempty397": compute_classification_metrics(plain_ext_ne),
            "trained_metrics_nonempty397": compute_classification_metrics(trained_ext_ne),
            "paired_task_cluster_bootstrap_all744": ext_boot_task,
            "paired_row_bootstrap_all744": ext_boot_row,
            "paired_task_cluster_bootstrap_nonempty397": ext_ne_boot_task,
        },
        "external124_best_of_3": {
            "plain_gemma_as_judge": bo3_plain_judge,
            "trained_patch_judge": bo3_trained_judge,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score or gate-test Gemma 4 26B-A4B Patch Judge.")
    parser.add_argument("--model", type=str, default=BASE_MODEL_ID, help="HF model id, local dir, or served vLLM model name.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT adapter dir for Transformers mode.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional vLLM OpenAI-compatible /v1 URL.")
    parser.add_argument("--dataset", type=str, default="val_200repos.jsonl", help="Local JSONL path or public HF dataset file.")
    parser.add_argument("--workers", type=int, default=24, help="Concurrency for vLLM HTTP scoring.")
    parser.add_argument("--output-preds", type=Path, default=None, help="Optional JSONL path to save per-row predictions.")
    parser.add_argument("--output-summary", type=Path, default=None, help="Optional JSON path to save summary metrics.")
    parser.add_argument("--seed", type=int, default=20261210, help="Deterministic seed (accepted for 3-seed eval_command compatibility).")

    # Full gate comparison mode
    parser.add_argument("--compare-gate", action="store_true", help="Run paired gate check on saved plain & trained prediction JSONLs.")
    parser.add_argument("--plain-val", type=Path, default=None)
    parser.add_argument("--trained-val", type=Path, default=None)
    parser.add_argument("--plain-ext", type=Path, default=None)
    parser.add_argument("--trained-ext", type=Path, default=None)
    args = parser.parse_args()

    if args.compare_gate:
        for req in (args.plain_val, args.trained_val, args.plain_ext, args.trained_ext):
            if req is None or not req.is_file():
                raise ValueError("All four --plain-val, --trained-val, --plain-ext, --trained-ext files are required for --compare-gate.")
        read_j = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        verdict = evaluate_full_gate(read_j(args.plain_val), read_j(args.trained_val), read_j(args.plain_ext), read_j(args.trained_ext))
        if args.output_summary:
            args.output_summary.parent.mkdir(parents=True, exist_ok=True)
            args.output_summary.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(verdict, indent=2))
        return

    rows = load_eval_jsonl(args.dataset)
    if args.base_url:
        scored = score_via_vllm(rows, base_url=args.base_url, served_model=args.model, workers=args.workers)
    else:
        scored = score_via_transformers(rows, model_name_or_path=args.model, adapter_path=args.adapter)

    if args.output_preds:
        args.output_preds.parent.mkdir(parents=True, exist_ok=True)
        with args.output_preds.open("w", encoding="utf-8", newline="\n") as fo:
            for r in scored:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = compute_classification_metrics(scored)
    summary: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "dataset": str(args.dataset),
        "seed": args.seed,
        "metrics": metrics,
    }
    if scored and "seed" in scored[0] and scored[0].get("split") == "test_external124_744":
        summary["external124_best_of_3"] = evaluate_external124_best_of_3(scored)

    if args.output_summary:
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print primary metric prominently for Halo eval_command reviewers
    print(json.dumps(summary, indent=2))
    print(f"FINAL_SCORE_AUROC={metrics.get('auroc', 0.0):.6f}")


if __name__ == "__main__":
    main()
