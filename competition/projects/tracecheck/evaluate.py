#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired evaluator for Inkling-2-Mini TraceCheck (`ft-inkling`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU with zero external servers, using
ambient Hugging Face cache or credentials when present and falling back to anonymous `token=False`.
Loads `thinkingmachines/Inkling-2-Mini` dequantized to bfloat16 with Halo's `apply_inkling2_patches()` active,
and evaluates the unmodified base model (`disable_adapter()`) and the Halo-trained attention LoRA adapter
across 3 locked evaluation seeds (`20261212, 20261213, 20261214`) on:
  1. `test_unseen_protocols.jsonl`: 300 state-machine-verified execution traces across 2 completely unseen
     protocols (`etcd_mvcc_watch_stream` and `github_merge_queue_speculative_ci`).
  2. `test_general_regression_128.jsonl`: 128 general math, algebra, and Python trace items verifying zero capability loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

from huggingface_hub import snapshot_download
from peft import PeftModel
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402
from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: E402

VERDICT_CLASSES = ("valid", "violated")
VALID_INVARIANTS = ("INV_1", "INV_2", "INV_3", "INV_4")


def parse_tracecheck_json(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    # Strip optional thinking segment if present (`<|end_message|>` or `</think>`)
    for think_end in ("<|end_message|>", "</think>"):
        if think_end in txt:
            after = txt.rsplit(think_end, 1)[-1].strip()
            if "{" in after:
                txt = after
    for stop_tok in (
        "<|content_model_end_sampling|>",
        "<|end_message|>",
        "<|end_of_turn|>",
        "<|endoftext|>",
        "<|turn_end|>",
        "<|eot|>",
    ):
        if stop_tok in txt:
            txt = txt.split(stop_tok, 1)[0].strip()

    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    cand = m_fence.group(1) if m_fence else txt
    if not m_fence:
        # Take the last JSON object block if reasoning preceded it
        matches = re.findall(r"\{[^{}]*\}", cand, re.DOTALL)
        if matches:
            cand = matches[-1]
        else:
            b1 = cand.find("{")
            b2 = cand.rfind("}")
            if b1 >= 0 and b2 > b1:
                cand = cand[b1 : b2 + 1]
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            verd = str(obj.get("verdict") or "").strip().lower()
            inv = obj.get("violated_invariant")
            inv_norm = (
                str(inv).strip().upper()
                if inv is not None and str(inv).strip().lower() not in ("", "null", "none")
                else None
            )
            rcs = obj.get("root_cause_step")
            rcs_norm: int | None = None
            if rcs is not None and str(rcs).strip().lower() not in ("", "null", "none"):
                try:
                    rcs_norm = int(rcs)
                except (TypeError, ValueError):
                    rcs_norm = -999
            cbf = obj.get("committed_before_fault")
            cbf_norm = -999
            try:
                cbf_norm = int(cbf)
            except (TypeError, ValueError):
                cbf_norm = -999
            return {
                "valid_json": True,
                "verdict": verd,
                "violated_invariant": inv_norm,
                "root_cause_step": rcs_norm,
                "committed_before_fault": cbf_norm,
            }
    except Exception:
        pass
    return {
        "valid_json": False,
        "verdict": "invalid",
        "violated_invariant": None,
        "root_cause_step": None,
        "committed_before_fault": -999,
    }


def is_joint_exact_trace(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    gv = str(gold["verdict"]).strip().lower()
    if not pred["valid_json"] or pred["verdict"] != gv:
        return False
    if pred["committed_before_fault"] != int(gold["committed_before_fault"]):
        return False
    if gv == "valid":
        return pred["violated_invariant"] is None and pred["root_cause_step"] is None
    if gv == "violated":
        return (
            pred["violated_invariant"] == str(gold["violated_invariant"]).strip().upper()
            and pred["root_cause_step"] == int(gold["root_cause_step"])
        )
    return False


def compute_verdict_f1(golds: list[str], preds: list[str]) -> float:
    f1s: list[float] = []
    for cls in VERDICT_CLASSES:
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
    for tok_str in (
        "<|content_model_end_sampling|>",
        "<|end_message|>",
        "<|end_of_turn|>",
        "<|endoftext|>",
        "<|turn_end|>",
        "<|eot|>",
    ):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            ids.add(tid)
    return sorted(ids)


def format_inkling_prompt(tokenizer: Any, msgs: list[dict[str, Any]]) -> str:
    rendered = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    if not rendered.endswith("<|message_model|>") and not rendered.endswith("<|content_text|>"):
        rendered = rendered + "<|message_model|><|content_text|>"
    return rendered


@torch.no_grad()
def evaluate_trace_split(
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
        format_inkling_prompt(tokenizer, [m for m in r["messages"] if m["role"] != "assistant"])
        for r in rows
    ]
    device = model.get_input_embeddings().weight.device

    seed_joint_accs: list[float] = []
    seed_f1s: list[float] = []
    seed_root_step_accs: list[float] = []
    seed_commit_count_accs: list[float] = []
    per_item_hit_sum = [0.0] * len(rows)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    sorted_prompts = [prompts[i] for i in order]

    for sd in seeds:
        torch.manual_seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)
        preds_sorted: list[dict[str, Any]] = []
        num_batches = (len(sorted_prompts) + batch_size - 1) // batch_size
        for b_idx, start in enumerate(range(0, len(sorted_prompts), batch_size), start=1):
            t_b = time.monotonic()
            b_prompts = sorted_prompts[start : start + batch_size]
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
                prefill_chunk_size=128,
                logits_to_keep=1,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                top_p=top_p if temperature > 0.0 else None,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_toks = gen[:, enc["input_ids"].shape[1] :]
            txts = tokenizer.batch_decode(new_toks, skip_special_tokens=False)
            for t in txts:
                preds_sorted.append(parse_tracecheck_json(t))
            del enc, gen, new_toks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            free_gib = (torch.cuda.mem_get_info(0)[0] / (1024**3)) if torch.cuda.is_available() else 0.0
            print(
                f"  [seed={sd} batch={b_idx}/{num_batches}] n={len(b_prompts)} dt={time.monotonic()-t_b:.1f}s free_vram={free_gib:.2f}GiB",
                flush=True,
            )

        preds = [None] * len(rows)  # type: ignore[list-item]
        for orig_i, pr_obj in zip(order, preds_sorted):
            preds[orig_i] = pr_obj

        joint_hits = 0
        viol_tot = viol_step_hits = 0
        commit_hits = 0
        g_v: list[str] = []
        p_v: list[str] = []

        for idx, (r, pr) in enumerate(zip(rows, preds)):
            gold = r["gold_target"]
            gv = str(gold["verdict"]).strip().lower()
            g_v.append(gv)
            p_v.append(pr["verdict"])
            hit = is_joint_exact_trace(gold, pr)
            if hit:
                joint_hits += 1
                per_item_hit_sum[idx] += 1.0
            if pr["committed_before_fault"] == int(gold["committed_before_fault"]):
                commit_hits += 1
            if gv == "violated":
                viol_tot += 1
                if (
                    pr["verdict"] == "violated"
                    and pr["violated_invariant"] == str(gold["violated_invariant"]).upper()
                    and pr["root_cause_step"] == int(gold["root_cause_step"])
                ):
                    viol_step_hits += 1

        seed_joint_accs.append(round(100.0 * joint_hits / max(1, len(rows)), 2))
        seed_f1s.append(compute_verdict_f1(g_v, p_v))
        seed_root_step_accs.append(round(100.0 * viol_step_hits / max(1, viol_tot), 2))
        seed_commit_count_accs.append(round(100.0 * commit_hits / max(1, len(rows)), 2))

    return {
        "count": len(rows),
        "protocols": sorted({r["protocol"] for r in rows}),
        "joint_exact_trace_audit_accuracy_seeds_pct": seed_joint_accs,
        "joint_exact_trace_audit_accuracy_mean_pct": round(sum(seed_joint_accs) / len(seed_joint_accs), 2),
        "verdict_macro_f1_seeds_pct": seed_f1s,
        "verdict_macro_f1_mean_pct": round(sum(seed_f1s) / len(seed_f1s), 2),
        "fault_invariant_and_step_localization_mean_pct": round(sum(seed_root_step_accs) / len(seed_root_step_accs), 2),
        "committed_count_exact_mean_pct": round(sum(seed_commit_count_accs) / len(seed_commit_count_accs), 2),
        "_per_item_hit_mean": [h / len(seeds) for h in per_item_hit_sum],
    }


@torch.no_grad()
def score_general_regression(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    eos_ids: list[int],
    batch_size: int = 32,
) -> float:
    tokenizer.padding_side = "left"
    prompts = [
        format_inkling_prompt(tokenizer, [{"role": "user", "content": it["prompt"]}])
        for it in items
    ]
    device = model.get_input_embeddings().weight.device
    correct = 0
    for start in range(0, len(prompts), batch_size):
        b_prompts = prompts[start : start + batch_size]
        b_items = items[start : start + batch_size]
        enc = tokenizer(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=32,
            prefill_chunk_size=128,
            logits_to_keep=1,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        outs = tokenizer.batch_decode(new_toks, skip_special_tokens=False)
        del enc, gen, new_toks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for txt, it in zip(outs, b_items):
            for think_end in ("<|end_message|>", "</think>"):
                if think_end in txt and "<|content_thinking|>" in txt:
                    txt = txt.rsplit(think_end, 1)[-1]
            for stop_tok in (
                "<|content_model_end_sampling|>",
                "<|end_message|>",
                "<|end_of_turn|>",
                "<|endoftext|>",
                "<|turn_end|>",
                "<|eot|>",
            ):
                if stop_tok in txt:
                    txt = txt.split(stop_tok, 1)[0]
            clean_txt = txt.replace(",", "")
            nums = re.findall(r"-?\d+", clean_txt)
            pred = nums[-1] if nums else clean_txt.strip()
            if pred == str(it["expected"]).strip():
                correct += 1
    return round(100.0 * correct / max(1, len(items)), 2)


def install_pinned_expert_streamer(
    model: Any,
    has_peft: bool,
    resident_loop_layers: int = 5,
    max_pinned_layers: int = 16,
) -> None:
    """Keep all non-expert weights + resident 3-pass looped experts on cuda:0 and stream remaining experts via pinned PCIe DMA."""
    outer = model.base_model.model if has_peft else model
    inner = outer.model
    lm = inner.language_model

    resident_set = set(range(6, 6 + resident_loop_layers))
    cpu_banks: dict[int, tuple[torch.Tensor, torch.Tensor, bool]] = {}
    sample_gu: torch.Tensor | None = None
    sample_dn: torch.Tensor | None = None

    for idx, layer in enumerate(lm.layers):
        layer.mlp.experts.config._experts_implementation = "eager"
        if idx in resident_set:
            continue
        exp = layer.mlp.experts
        c_gu = exp.gate_up_proj.detach().cpu().contiguous()
        c_dn = exp.down_proj.detach().cpu().contiguous()
        if sample_gu is None:
            sample_gu, sample_dn = c_gu, c_dn
        cpu_banks[idx] = (c_gu, c_dn, False)
        exp._parameters["gate_up_proj"] = None
        exp._parameters["down_proj"] = None

    # Keep unused vision_tower and mtp modules on CPU to save VRAM
    vis = getattr(inner, "vision_tower", None)
    mtp_outer = getattr(outer, "mtp", None)
    mtp_inner = getattr(inner, "mtp", None)
    if vis is not None:
        inner.vision_tower = None
    if mtp_outer is not None:
        outer.mtp = None
    if mtp_inner is not None:
        inner.mtp = None
    outer.to("cuda:0")
    if vis is not None:
        inner.vision_tower = vis
    if mtp_outer is not None:
        outer.mtp = mtp_outer
    if mtp_inner is not None:
        inner.mtp = mtp_inner

    assert sample_gu is not None and sample_dn is not None
    buf_gu = torch.nn.Parameter(torch.empty(sample_gu.shape, dtype=sample_gu.dtype, device="cuda:0"), requires_grad=False)
    buf_dn = torch.nn.Parameter(torch.empty(sample_dn.shape, dtype=sample_dn.dtype, device="cuda:0"), requires_grad=False)

    # Pin remaining 3-pass looped layers (6..17) first, then outer 1-pass layers, up to max_pinned_layers
    priority_order = sorted(cpu_banks.keys(), key=lambda i: (0 if 6 <= i < 18 else 1, i))
    pinned_count = 0
    for idx in priority_order:
        if pinned_count >= max_pinned_layers:
            break
        c_gu, c_dn, _ = cpu_banks[idx]
        try:
            p_gu = c_gu.pin_memory()
            p_dn = c_dn.pin_memory()
            cpu_banks[idx] = (p_gu, p_dn, True)
            pinned_count += 1
        except RuntimeError:
            break

    def _bind_stream(exp_mod: Any, cpu_gu: torch.Tensor, cpu_dn: torch.Tensor, is_pinned: bool) -> None:
        orig_fwd = exp_mod.forward

        def _stream_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            buf_gu.data.copy_(cpu_gu, non_blocking=is_pinned)
            buf_dn.data.copy_(cpu_dn, non_blocking=is_pinned)
            exp_mod._parameters["gate_up_proj"] = buf_gu
            exp_mod._parameters["down_proj"] = buf_dn
            try:
                return orig_fwd(hidden_states, top_k_index, top_k_weights)
            finally:
                exp_mod._parameters["gate_up_proj"] = None
                exp_mod._parameters["down_proj"] = None

        exp_mod.forward = _stream_fwd

    for idx, (c_gu, c_dn, is_pin) in cpu_banks.items():
        _bind_stream(lm.layers[idx].mlp.experts, c_gu, c_dn, is_pin)

    free_b, tot_b = torch.cuda.mem_get_info(0)
    print(
        f"PCIe expert streamer active: {len(resident_set)} looped layers resident on GPU, "
        f"{pinned_count}/{len(cpu_banks)} streamed layers pinned ({free_b / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB VRAM free).",
        flush=True,
    )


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
    ap.add_argument("--base-model-path", type=str, default=None)
    ap.add_argument("--trained-adapter", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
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

    base_id = args.base_model_path or proto["base_model"]
    base_rev = None if args.base_model_path else proto.get("base_revision")
    trained_id = args.trained_adapter or proto["trained_checkpoint"]
    seeds = list(proto["seeds"])
    temp = float(proto["temperature"])
    top_p = float(proto["top_p"])
    max_new = int(proto["max_new_tokens"])
    max_len = int(proto["max_length"])
    bs = int(args.batch_size or proto["batch_size"])

    apply_inkling2_patches()
    vram_bytes = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    use_expert_streamer = torch.cuda.is_available() and vram_bytes < 56 * (1024**3)
    dev_map: Any = "cpu" if use_expert_streamer else "cuda"
    print(
        f"Loading Inkling-2-Mini ({base_id}) dequantized to bfloat16 (device_map={dev_map}, streamer={use_expert_streamer})...",
        flush=True,
    )
    tokenizer = _load_hf(AutoTokenizer.from_pretrained, base_id, revision=base_rev, tok_pref=tok_pref)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    eos_ids = resolve_eos_ids(tokenizer)

    cfg = _load_hf(AutoConfig.from_pretrained, base_id, revision=base_rev, tok_pref=tok_pref)
    if use_expert_streamer:
        cfg._experts_implementation = "eager"
        if hasattr(cfg, "text_config"):
            cfg.text_config._experts_implementation = "eager"
    base_model = _load_hf(
        AutoModelForImageTextToText.from_pretrained,
        base_id,
        revision=base_rev,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map=dev_map,
        attn_implementation="eager",
        tok_pref=tok_pref,
    )
    finalize_loaded_model(base_model)
    base_model.eval()

    model = base_model
    has_peft = False
    if args.side in ("trained", "both"):
        print(f"Attaching trained TraceCheck LoRA adapter {trained_id}...", flush=True)
        model = _load_hf(PeftModel.from_pretrained, base_model, trained_id, adapter_name="tracecheck", tok_pref=tok_pref)
        model.eval()
        has_peft = True

    if use_expert_streamer:
        install_pinned_expert_streamer(model, has_peft=has_peft, resident_loop_layers=5, max_pinned_layers=16)

    results: dict[str, Any] = {
        "protocol": proto["protocol_id"],
        "base_model": proto["base_model"],
        "base_revision": proto.get("base_revision"),
        "trained_checkpoint": trained_id,
        "seeds": seeds,
        "sides": {},
    }
    hit_vectors: dict[str, list[float]] = {}

    def _run_side(label: str) -> dict[str, Any]:
        print(f"Evaluating side={label} on unseen protocols + 128 regression items...", flush=True)
        sp_out = evaluate_trace_split(model, tokenizer, unseen_rows, seeds, temp, top_p, max_new, max_len, bs, eos_ids)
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
        model.set_adapter("tracecheck")
        results["sides"]["trained"] = _run_side("trained")

    if "base" in hit_vectors and "trained" in hit_vectors:
        results["paired_bootstrap_trained_vs_base"] = paired_bootstrap_diff(
            hit_vectors["base"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )

    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_file = args.output_dir / "tracecheck_eval_summary.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("TRACECHECK_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
