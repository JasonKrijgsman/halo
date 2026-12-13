#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluator for Nemotron-3.5-Lightning-30B-A3B DepSolve (`ft-nemotron`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU with zero external servers, using
ambient Hugging Face cache or credentials when present and falling back to anonymous `token=False`.
Initializes single-process NCCL so Halo's `load_ep_model_lazy` loads `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
with `EPNemotronHMoELayer` (`use_grouped_gemm=True`) and `apply_nemotron_h_patches()`, then evaluates both the
unmodified base model (`disable_adapter()`) and the Halo-trained Attention+Mamba LoRA adapter across 3 locked seeds on:
  1. `test_unseen_ecosystems.jsonl`: 300 solver-verified dependency manifests across 2 completely unseen ecosystems
     (`conda_cuda_nvshmem_stack` and `debian_apt_multiarch_pin`).
  2. `test_general_regression_128.jsonl`: 128 general math, algebra, and Python trace items verifying zero capability loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import socket
import sys
import time
from typing import Any

from huggingface_hub import snapshot_download
from peft import PeftModel
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoTokenizer, NemotronHForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.distributed.expert_parallel.config import EPConfig  # noqa: E402
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402
from halo.model_loading.parallel.ep import load_ep_model_lazy  # noqa: E402
from halo.models.families.nemotron_h import apply_nemotron_h_patches  # noqa: E402

STATUS_CLASSES = ("satisfiable", "unsatisfiable")


def _ensure_single_rank_pg() -> bool:
    if dist.is_initialized():
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    return True


def parse_depsolve_json(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    if "</think>" in txt:
        after = txt.rsplit("</think>", 1)[-1].strip()
        if "{" in after:
            txt = after
    for stop_tok in ("<|im_end|>", "<|endoftext|>", "<eos>"):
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
            rv = obj.get("resolved_versions")
            rv_norm: dict[str, int] | None = None
            if isinstance(rv, dict) and rv:
                rv_norm = {}
                for k, v in rv.items():
                    try:
                        rv_norm[str(k).strip()] = int(v)
                    except (TypeError, ValueError):
                        rv_norm[str(k).strip()] = -999999
            cc = obj.get("conflict_core")
            cc_norm: list[str] = []
            if isinstance(cc, list):
                cleaned = [str(x).strip().upper() for x in cc if str(x).strip()]
                cc_norm = sorted(
                    set(cleaned),
                    key=lambda s: int(s.split("_")[1]) if "_" in s and s.split("_")[1].isdigit() else 9999,
                )
            return {
                "valid_json": True,
                "status": st,
                "resolved_versions": rv_norm,
                "conflict_core": cc_norm,
            }
    except Exception:
        pass
    return {
        "valid_json": False,
        "status": "invalid",
        "resolved_versions": None,
        "conflict_core": [],
    }


def is_joint_exact_depsolve(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    gst = str(gold["status"]).strip().lower()
    if not pred["valid_json"] or pred["status"] != gst:
        return False
    if gst == "satisfiable":
        return (
            pred["conflict_core"] == []
            and isinstance(pred["resolved_versions"], dict)
            and pred["resolved_versions"] == {str(k): int(v) for k, v in gold["resolved_versions"].items()}
        )
    if gst == "unsatisfiable":
        gold_core = sorted(
            [str(x).strip().upper() for x in gold["conflict_core"]],
            key=lambda s: int(s.split("_")[1]),
        )
        return pred["resolved_versions"] is None and pred["conflict_core"] == gold_core
    return False


def compute_status_f1(golds: list[str], preds: list[str]) -> float:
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
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            ids.add(tid)
    return sorted(ids)


@torch.no_grad()
def evaluate_depsolve_split(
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
    prompts = [
        tokenizer.apply_chat_template(
            [m for m in r["messages"] if m["role"] != "assistant"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    device = next(model.parameters()).device

    seed_joint_accs: list[float] = []
    seed_f1s: list[float] = []
    seed_sat_accs: list[float] = []
    seed_muc_accs: list[float] = []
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
                preds.append(parse_depsolve_json(t))

        joint_hits = 0
        sat_tot = sat_hits = 0
        unsat_tot = muc_hits = 0
        g_s: list[str] = []
        p_s: list[str] = []

        for idx, (r, pr) in enumerate(zip(rows, preds)):
            gold = r["gold_target"]
            gst = str(gold["status"]).strip().lower()
            g_s.append(gst)
            p_s.append(pr["status"])
            hit = is_joint_exact_depsolve(gold, pr)
            if hit:
                joint_hits += 1
                per_item_hit_sum[idx] += 1.0
            if gst == "satisfiable":
                sat_tot += 1
                sat_hits += int(hit)
            elif gst == "unsatisfiable":
                unsat_tot += 1
                muc_hits += int(hit)

        seed_joint_accs.append(round(100.0 * joint_hits / max(1, len(rows)), 2))
        seed_f1s.append(compute_status_f1(g_s, p_s))
        seed_sat_accs.append(round(100.0 * sat_hits / max(1, sat_tot), 2))
        seed_muc_accs.append(round(100.0 * muc_hits / max(1, unsat_tot), 2))

    return {
        "count": len(rows),
        "ecosystems": sorted({r["ecosystem"] for r in rows}),
        "joint_exact_depsolve_accuracy_seeds_pct": seed_joint_accs,
        "joint_exact_depsolve_accuracy_mean_pct": round(sum(seed_joint_accs) / len(seed_joint_accs), 2),
        "status_macro_f1_seeds_pct": seed_f1s,
        "status_macro_f1_mean_pct": round(sum(seed_f1s) / len(seed_f1s), 2),
        "satisfiable_exact_assignment_mean_pct": round(sum(seed_sat_accs) / len(seed_sat_accs), 2),
        "unsat_minimal_core_exact_mean_pct": round(sum(seed_muc_accs) / len(seed_muc_accs), 2),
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
            enable_thinking=False,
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
            max_new_tokens=384,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        outs = tokenizer.batch_decode(new_toks, skip_special_tokens=False)
        for txt, it in zip(outs, b_items):
            if "</think>" in txt:
                txt = txt.rsplit("</think>", 1)[-1]
            for stop_tok in ("<|im_end|>", "<|endoftext|>"):
                if stop_tok in txt:
                    txt = txt.split(stop_tok, 1)[0]
            clean_txt = txt.replace(",", "")
            nums = re.findall(r"-?\d+", clean_txt)
            pred = nums[-1] if nums else clean_txt.strip()
            if pred == str(it["expected"]).strip():
                correct += 1
    return round(100.0 * correct / max(1, len(items)), 2)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit else rows


def _load_hf(fn: Any, *args: Any, tok_pref: bool | None = None, **kwargs: Any) -> Any:
    """Use ambient HF cache or token when present, falling back to anonymous token=False and offline cache."""
    attempts: list[dict[str, Any]] = [{"token": tok_pref}]
    if tok_pref is None:
        attempts.append({"token": False})
    attempts.append({"token": False, "local_files_only": True})
    last_exc: Exception | None = None
    for extra_kw in attempts:
        try:
            return fn(*args, **kwargs, **extra_kw)
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--side", choices=("base", "trained", "both"), default="both")
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--base-snapshot", type=str, default=None)
    ap.add_argument("--trained-adapter", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--use-hf-auth", action="store_true", help="Prefer ambient Hugging Face cache/token (default).")
    ap.add_argument("--no-hf-auth", action="store_true", help="Force anonymous token=False Hub requests.")
    args = ap.parse_args()

    t0 = time.monotonic()
    proto = json.loads(args.protocol.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok_pref: bool | None = False if args.no_hf_auth else None

    if args.eval_dir and args.eval_dir.is_dir():
        eval_root = args.eval_dir
    else:
        dl = _load_hf(snapshot_download, repo_id=proto["eval_dataset"], repo_type="dataset", tok_pref=tok_pref)
        eval_root = Path(dl)

    unseen_rows = load_jsonl(eval_root / proto["primary_split"], args.limit)
    reg128 = load_jsonl(eval_root / proto["regression_split"], args.limit)

    base_id = proto["base_model"]
    base_rev = proto.get("base_revision")
    snap_dir = args.base_snapshot or _load_hf(snapshot_download, repo_id=base_id, revision=base_rev, tok_pref=tok_pref)
    trained_id = args.trained_adapter or proto["trained_checkpoint"]
    seeds = list(proto["seeds"])
    temp = float(proto["temperature"])
    top_p = float(proto["top_p"])
    max_new = int(proto["max_new_tokens"])
    max_len = int(proto["max_length"])
    bs = int(proto["batch_size"])

    created_pg = _ensure_single_rank_pg()
    try:
        apply_nemotron_h_patches()
        print(f"Loading Nemotron-3.5-Lightning-30B-A3B ({base_id}) via EP=1 grouped-GEMM lazy loader...", flush=True)
        tokenizer = _load_hf(AutoTokenizer.from_pretrained, snap_dir, tok_pref=tok_pref)
        tokenizer.pad_token = "<unk>"
        eos_ids = resolve_eos_ids(tokenizer)

        cfg = _load_hf(AutoConfig.from_pretrained, snap_dir, tok_pref=tok_pref)
        ep_cfg = EPConfig(
            ep_size=1,
            stage_world_size=1,
            nvlink_domain_size=1,
            experts_fsdp_managed=True,
            fp32_experts=False,
            use_grouped_gemm=True,
        )
        base_model = load_ep_model_lazy(
            snap_dir,
            ep_cfg,
            cfg,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            model_class=NemotronHForCausalLM,
        ).to("cuda")
        finalize_loaded_model(base_model)
        base_model.eval()

        model = base_model
        has_peft = False
        if args.side in ("trained", "both"):
            print(f"Attaching trained DepSolve LoRA adapter {trained_id}...", flush=True)
            model = _load_hf(PeftModel.from_pretrained, base_model, trained_id, adapter_name="depsolve", tok_pref=tok_pref)
            model.eval()
            has_peft = True

        results: dict[str, Any] = {
            "protocol": proto["protocol_id"],
            "base_model": base_id,
            "base_revision": base_rev,
            "trained_checkpoint": trained_id,
            "seeds": seeds,
            "sides": {},
        }
        hit_vectors: dict[str, list[float]] = {}

        def _run_side(label: str) -> dict[str, Any]:
            print(f"Evaluating side={label} on unseen ecosystems + 128 regression items...", flush=True)
            sp_out = evaluate_depsolve_split(
                model, tokenizer, unseen_rows, seeds, temp, top_p, max_new, max_len, bs, eos_ids
            )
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
            model.set_adapter("depsolve")
            results["sides"]["trained"] = _run_side("trained")

        if "base" in hit_vectors and "trained" in hit_vectors:
            results["paired_bootstrap_trained_vs_base"] = paired_bootstrap_diff(
                hit_vectors["base"],
                hit_vectors["trained"],
                draws=int(proto["bootstrap_draws"]),
            )

        results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        out_file = args.output_dir / "depsolve_eval_summary.json"
        out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print("DEPSOLVE_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
        return 0
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
