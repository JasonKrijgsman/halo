#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command paired multimodal VLM evaluator for Muse-Glimmer-30B ChartProof (`ft-meta`).

Runs natively inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1 GPU with zero external servers, using
ambient Hugging Face cache or credentials when present and falling back to anonymous `token=False`.
Loads `meta-models/Muse-Glimmer-30B` (`MuseGlimmerForConditionalGeneration`) in bfloat16 with Halo's deterministic
`muse-glimmer-reasoning-effort.jinja` chat template, and evaluates both the unmodified base model (`disable_adapter()`)
and the Halo-trained multimodal ChartProof LoRA adapter across 3 locked evaluation seeds (`20261212, 20261213, 20261214`) on:
  1. `test_unseen_charts.jsonl`: 300 336x224 RGB PNG systems-telemetry charts across 2 completely unseen domains
     (`triton_autotune_reg_spill` and `bwrap_sandbox_rss_headroom`), scoring joint 4-field exact accuracy (`verdict`,
     `breaching_series`, `first_breach_step`, `max_zone`), verdict macro-F1, breach localization, and max-zone accuracy.
  2. `trained_blank_image_ablation`: 1-seed causal visual-grounding ablation replacing every test chart with a uniform
     white 336x224 RGB image to test dependence on visual input through Muse Glimmer's vision tower.
  3. `test_general_regression_128.jsonl`: 128 text math, algebra, and Python trace items measuring general-domain retention.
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
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402

VERDICT_CLASSES = ("pass", "transient_spike", "sustained_breach")


def parse_chartproof_json(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    if "to=user<|message|>" in txt:
        txt = txt.rsplit("to=user<|message|>", 1)[-1].strip()
    elif "<|eom|>" in txt:
        after = txt.rsplit("<|eom|>", 1)[-1].strip()
        if "{" in after:
            txt = after
        if "<|message|>" in txt:
            txt = txt.rsplit("<|message|>", 1)[-1].strip()
    elif "<|message|>" in txt:
        txt = txt.rsplit("<|message|>", 1)[-1].strip()

    for stop_tok in ("<|eot|>", "<|end_of_text|>", "<|endoftext|>", "<|eom|>"):
        if stop_tok in txt:
            txt = txt.split(stop_tok, 1)[0].strip()

    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    cand = m_fence.group(1) if m_fence else txt
    if not m_fence:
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
            bs = obj.get("breaching_series")
            bs_norm = (
                str(bs).strip()
                if bs is not None and str(bs).strip().lower() not in ("", "null", "none")
                else None
            )
            fbs = obj.get("first_breach_step")
            fbs_norm = (
                str(fbs).strip().upper()
                if fbs is not None and str(fbs).strip().lower() not in ("", "null", "none")
                else None
            )
            mz = str(obj.get("max_zone") or "").strip().upper()
            return {
                "valid_json": True,
                "verdict": verd,
                "breaching_series": bs_norm,
                "first_breach_step": fbs_norm,
                "max_zone": mz,
            }
    except Exception:
        pass
    return {
        "valid_json": False,
        "verdict": "invalid",
        "breaching_series": None,
        "first_breach_step": None,
        "max_zone": "INVALID",
    }


def is_joint_exact_chart(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    gv = str(gold["verdict"]).strip().lower()
    if not pred["valid_json"] or pred["verdict"] != gv:
        return False
    if pred["max_zone"] != str(gold["max_zone"]).strip().upper():
        return False
    if gv == "pass":
        return pred["breaching_series"] is None and pred["first_breach_step"] is None
    return (
        pred["breaching_series"] == str(gold["breaching_series"]).strip()
        and pred["first_breach_step"] == str(gold["first_breach_step"]).strip().upper()
    )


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


def resolve_glimmer_eos_ids(tokenizer: Any) -> list[int]:
    """Stop on turn-closing `<|eot|>` and tokenizer EOS only (never `<|eom|>`, which closes internal `to=self` steps)."""
    eom_id = tokenizer.convert_tokens_to_ids("<|eom|>")
    ids: set[int] = set()
    if isinstance(tokenizer.eos_token_id, int):
        ids.add(tokenizer.eos_token_id)
    elif isinstance(tokenizer.eos_token_id, list):
        ids.update(int(x) for x in tokenizer.eos_token_id)
    for tok_str in ("<|eot|>", "<|end_of_text|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            ids.add(tid)
    if isinstance(eom_id, int):
        ids.discard(eom_id)
    return sorted(ids)


def _move_vlm_batch(batch: Any, device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                out[k] = v.to(device=device, dtype=torch.bfloat16)
            else:
                out[k] = v.to(device=device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_chart_split(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    images: list[Image.Image],
    seeds: list[int],
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int,
    eos_ids: list[int],
) -> dict[str, Any]:
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    prompts = [
        processor.apply_chat_template(
            [m for m in r["messages"] if m["role"] != "assistant"],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    device = next(model.parameters()).device

    seed_joint_accs: list[float] = []
    seed_f1s: list[float] = []
    seed_breach_loc_accs: list[float] = []
    seed_max_zone_accs: list[float] = []
    per_item_hit_sum = [0.0] * len(rows)

    for sd in seeds:
        torch.manual_seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)
        preds: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            b_prompts = prompts[start : start + batch_size]
            b_imgs = [[im] for im in images[start : start + batch_size]]
            raw_enc = processor(
                text=b_prompts,
                images=b_imgs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            enc = _move_vlm_batch(raw_enc, device)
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
                preds.append(parse_chartproof_json(t))

        joint_hits = 0
        breach_tot = breach_loc_hits = 0
        zone_hits = 0
        g_v: list[str] = []
        p_v: list[str] = []

        for idx, (r, pr) in enumerate(zip(rows, preds)):
            gold = r["gold_target"]
            gv = str(gold["verdict"]).strip().lower()
            g_v.append(gv)
            p_v.append(pr["verdict"])
            if is_joint_exact_chart(gold, pr):
                joint_hits += 1
                per_item_hit_sum[idx] += 1.0
            if pr["max_zone"] == str(gold["max_zone"]).strip().upper():
                zone_hits += 1
            if gv != "pass":
                breach_tot += 1
                if (
                    pr["breaching_series"] == str(gold["breaching_series"]).strip()
                    and pr["first_breach_step"] == str(gold["first_breach_step"]).strip().upper()
                ):
                    breach_loc_hits += 1

        seed_joint_accs.append(round(100.0 * joint_hits / max(1, len(rows)), 2))
        seed_f1s.append(compute_verdict_f1(g_v, p_v))
        seed_breach_loc_accs.append(round(100.0 * breach_loc_hits / max(1, breach_tot), 2))
        seed_max_zone_accs.append(round(100.0 * zone_hits / max(1, len(rows)), 2))

    return {
        "count": len(rows),
        "domains": sorted({r["domain"] for r in rows}),
        "joint_exact_chart_audit_accuracy_seeds_pct": seed_joint_accs,
        "joint_exact_chart_audit_accuracy_mean_pct": round(sum(seed_joint_accs) / len(seed_joint_accs), 2),
        "verdict_macro_f1_seeds_pct": seed_f1s,
        "verdict_macro_f1_mean_pct": round(sum(seed_f1s) / len(seed_f1s), 2),
        "breach_series_and_step_localization_mean_pct": round(
            sum(seed_breach_loc_accs) / len(seed_breach_loc_accs), 2
        ),
        "max_zone_exact_mean_pct": round(sum(seed_max_zone_accs) / len(seed_max_zone_accs), 2),
        "_per_item_hit_mean": [h / len(seeds) for h in per_item_hit_sum],
    }


@torch.no_grad()
def score_general_regression(
    model: Any,
    processor: Any,
    items: list[dict[str, Any]],
    eos_ids: list[int],
    batch_size: int = 8,
) -> float:
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    prompts = [
        processor.apply_chat_template(
            [
                {"role": "system", "content": "Answer concisely. Reasoning strength: low."},
                {"role": "user", "content": [{"type": "text", "text": it["prompt"]}]},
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
        enc = tokenizer(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        outs = tokenizer.batch_decode(new_toks, skip_special_tokens=False)
        for txt, it in zip(outs, b_items):
            if "to=user<|message|>" in txt:
                txt = txt.rsplit("to=user<|message|>", 1)[-1]
            elif "<|eom|>" in txt:
                txt = txt.rsplit("<|eom|>", 1)[-1]
            for stop_tok in ("<|eot|>", "<|end_of_text|>", "<|endoftext|>"):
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
    ap.add_argument("--base-model-path", type=str, default=None)
    ap.add_argument("--trained-adapter", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-blank-ablation", action="store_true")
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
    chart_images: list[Image.Image] = []
    for r in unseen_rows:
        with Image.open(eval_root / r["image_relpath"]) as im:
            chart_images.append(im.convert("RGB").copy())

    base_id = args.base_model_path or proto["base_model"]
    base_rev = None if args.base_model_path else proto.get("base_revision")
    trained_id = args.trained_adapter or proto["trained_checkpoint"]
    seeds = list(proto["seeds"])
    temp = float(proto["temperature"])
    top_p = float(proto["top_p"])
    max_new = int(proto["max_new_tokens"])
    bs = int(proto["batch_size"])

    print(f"Loading Muse-Glimmer-30B ({base_id}) in bfloat16...", flush=True)
    processor = _load_hf(AutoProcessor.from_pretrained, base_id, revision=base_rev, tok_pref=tok_pref)
    tmpl_path = REPO_ROOT / proto["chat_template_path"]
    tmpl_txt = tmpl_path.read_text(encoding="utf-8")
    processor.chat_template = tmpl_txt
    processor.tokenizer.chat_template = tmpl_txt
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    eos_ids = resolve_glimmer_eos_ids(processor.tokenizer)

    base_model = _load_hf(
        AutoModelForImageTextToText.from_pretrained,
        base_id,
        revision=base_rev,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        tok_pref=tok_pref,
    )
    finalize_loaded_model(base_model)
    base_model.eval()

    model = base_model
    has_peft = False
    if args.side in ("trained", "both"):
        print(f"Attaching trained ChartProof LoRA adapter {trained_id}...", flush=True)
        model = _load_hf(PeftModel.from_pretrained, base_model, trained_id, adapter_name="chartproof", tok_pref=tok_pref)
        model.eval()
        has_peft = True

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
        print(f"Evaluating side={label} on 300 unseen PNG charts + 128 regression items...", flush=True)
        sp_out = evaluate_chart_split(
            model, processor, unseen_rows, chart_images, seeds, temp, top_p, max_new, bs, eos_ids
        )
        reg_acc = score_general_regression(model, processor, reg128, eos_ids, batch_size=bs)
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
        model.set_adapter("chartproof")
        results["sides"]["trained"] = _run_side("trained")
        if not args.skip_blank_ablation:
            print("Running causal blank-image visual-grounding ablation on trained model...", flush=True)
            w_px, h_px = proto.get("image_resolution_px", [336, 224])
            blank_imgs = [Image.new("RGB", (int(w_px), int(h_px)), (255, 255, 255)) for _ in unseen_rows]
            blank_out = evaluate_chart_split(
                model, processor, unseen_rows, blank_imgs, [seeds[0]], temp, top_p, max_new, bs, eos_ids
            )
            blank_hits = blank_out.pop("_per_item_hit_mean")
            results["causal_visual_grounding_ablation"] = {
                "description": "Trained model evaluated with every 336x224 PNG chart replaced by a uniform white 336x224 image.",
                "trained_real_chart_accuracy_mean_pct": results["sides"]["trained"][
                    "joint_exact_chart_audit_accuracy_mean_pct"
                ],
                "trained_blank_image_accuracy_pct": blank_out["joint_exact_chart_audit_accuracy_mean_pct"],
                "visual_grounding_drop_pp": round(
                    results["sides"]["trained"]["joint_exact_chart_audit_accuracy_mean_pct"]
                    - blank_out["joint_exact_chart_audit_accuracy_mean_pct"],
                    2,
                ),
                "paired_bootstrap_real_vs_blank": paired_bootstrap_diff(
                    blank_hits,
                    hit_vectors["trained"],
                    draws=int(proto["bootstrap_draws"]),
                ),
                "blank_metrics": blank_out,
            }

    if "base" in hit_vectors and "trained" in hit_vectors:
        results["paired_bootstrap_trained_vs_base"] = paired_bootstrap_diff(
            hit_vectors["base"],
            hit_vectors["trained"],
            draws=int(proto["bootstrap_draws"]),
        )

    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_file = args.output_dir / "chartproof_eval_summary.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("CHARTPROOF_EVAL_COMPLETE:", json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
