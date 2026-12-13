#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic multimodal VLM telemetry-chart dataset builder for Muse-Glimmer-30B ChartProof (`ft-meta`).

Renders crisp 336x224 RGB PNG Matplotlib telemetry charts (exact multiple of Muse Glimmer's 56px vision patch
window: 6x4 windows) across 10 disjoint systems-telemetry domains:
  - Train: 480 PNG charts across 6 domains (`gpu_sm_thermal_throttle`, `nccl_allreduce_tail_p99`,
    `vllm_kv_cache_eviction`, `postgres_wal_fsync_stall`, `envoy_upstream_5xx_rate`, `dataloader_queue_starvation`).
  - Dev: 120 PNG charts across 2 disjoint domains (`redis_aof_rewrite_latency`, `ray_actor_heartbeat_lag`).
  - Unseen Test: 300 PNG charts across 2 completely unseen domains (`triton_autotune_reg_spill` and
    `bwrap_sandbox_rss_headroom`), plus 128 text general math/algebra/Python regression items.

No numerical y-values appear anywhere in the prompt text, so solving the 4-field audit (`verdict`,
`breaching_series`, `first_breach_step`, `max_zone`) requires visual perception through Muse-Glimmer-30B's
vision tower and projector, verified at evaluation time via a blank-image causal grounding ablation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

TRAIN_DOMAINS = (
    "gpu_sm_thermal_throttle",
    "nccl_allreduce_tail_p99",
    "vllm_kv_cache_eviction",
    "postgres_wal_fsync_stall",
    "envoy_upstream_5xx_rate",
    "dataloader_queue_starvation",
)
DEV_DOMAINS = (
    "redis_aof_rewrite_latency",
    "ray_actor_heartbeat_lag",
)
TEST_DOMAINS = (
    "triton_autotune_reg_spill",
    "bwrap_sandbox_rss_headroom",
)

DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "gpu_sm_thermal_throttle": {
        "title": "GPU SM Thermal Throttle Telemetry",
        "series": ("sm_clock_a", "sm_clock_b"),
        "colors": ("#1d4ed8", "#ea580c"),
        "markers": ("o", "s"),
        "style": "line",
    },
    "nccl_allreduce_tail_p99": {
        "title": "NCCL Ring AllReduce P99 Tail",
        "series": ("ring_ primary", "tree_alt"),
        "colors": ("#0f766e", "#b91c1c"),
        "markers": ("o", "^"),
        "style": "line",
    },
    "vllm_kv_cache_eviction": {
        "title": "KV Cache Block Eviction Pressure",
        "series": ("paged_v1", "prefix_v2"),
        "colors": ("#4338ca", "#ca8a04"),
        "markers": ("s", "D"),
        "style": "step",
    },
    "postgres_wal_fsync_stall": {
        "title": "WAL Fsync Checkpoint Stall",
        "series": ("replica_1", "replica_2"),
        "colors": ("#15803d", "#9333ea"),
        "markers": ("o", "s"),
        "style": "line",
    },
    "envoy_upstream_5xx_rate": {
        "title": "Upstream Gateway 5xx Burst Index",
        "series": ("edge_west", "edge_east"),
        "colors": ("#0369a1", "#c2410c"),
        "markers": ("^", "o"),
        "style": "step",
    },
    "dataloader_queue_starvation": {
        "title": "DataLoader Prefetch Starvation",
        "series": ("worker_pool_a", "worker_pool_b"),
        "colors": ("#1e40af", "#be123c"),
        "markers": ("s", "o"),
        "style": "line",
    },
    "redis_aof_rewrite_latency": {
        "title": "AOF Rewrite Fork Stall Index",
        "series": ("shard_alpha", "shard_beta"),
        "colors": ("#0d9488", "#7c2d12"),
        "markers": ("o", "D"),
        "style": "line",
    },
    "ray_actor_heartbeat_lag": {
        "title": "Actor Pool Heartbeat Lag Index",
        "series": ("pool_ctrl", "pool_rollout"),
        "colors": ("#3730a3", "#b45309"),
        "markers": ("s", "^"),
        "style": "step",
    },
    "triton_autotune_reg_spill": {
        "title": "Triton Kernel Register Spill Index",
        "series": ("canary_k", "baseline_k"),
        "colors": ("#2563eb", "#d97706"),
        "markers": ("o", "s"),
        "style": "line",
    },
    "bwrap_sandbox_rss_headroom": {
        "title": "Sandbox RSS Memory Pressure Index",
        "series": ("runner_new", "runner_ref"),
        "colors": ("#0f766e", "#9333ea"),
        "markers": ("^", "o"),
        "style": "line",
    },
}

for _dk, _dv in DOMAIN_SPECS.items():
    _dv["series"] = tuple(s.replace(" ", "") for s in _dv["series"])

STEPS = ("T1", "T2", "T3", "T4", "T5", "T6")
ZONE_CENTERS = {"Z1": 12, "Z2": 37, "Z3": 63, "Z4": 88}
ZONE_ORDER = {"Z1": 1, "Z2": 2, "Z3": 3, "Z4": 4}

SYSTEM_PROMPT = "You are a precise multimodal systems-telemetry chart auditor. Reasoning strength: low."

USER_INSTRUCTION_TEMPLATE = (
    "Inspect the attached telemetry chart for **{title}** (`{domain}`).\n"
    "The chart plots two series (`{s0}` and `{s1}`) across six steps (`T1` to `T6`) on a 0..100 y-axis divided into "
    "four labeled horizontal bands (`Z1`: 0..25, `Z2`: 25..50, `Z3`: 50..75, `Z4`: 75..100), with a red dashed SLA "
    "ceiling at `y = 50`.\n"
    "Determine:\n"
    "1. `verdict`: `\"pass\"` if neither series ever exceeds `y = 50`; `\"transient_spike\"` if a series exceeds "
    "`y = 50` at some step and returns below `y = 50` by `T6`; or `\"sustained_breach\"` if a series exceeds `y = 50` "
    "and remains above `y = 50` at `T6`.\n"
    "2. `breaching_series`: `null` when `verdict` is `\"pass\"`, otherwise the exact legend name (`\"{s0}\"` or `\"{s1}\"`).\n"
    "3. `first_breach_step`: `null` when `verdict` is `\"pass\"`, otherwise the earliest step (`\"T2\"`..`\"T5\"`) where "
    "the breaching series is above `y = 50`.\n"
    "4. `max_zone`: the highest y-band (`\"Z1\"`, `\"Z2\"`, `\"Z3\"`, or `\"Z4\"`) reached by any point on the chart.\n"
    "Return ONLY a single JSON object matching:\n"
    '{{"verdict": "pass" | "transient_spike" | "sustained_breach", "breaching_series": null | "{s0}" | "{s1}", '
    '"first_breach_step": null | "T2" | "T3" | "T4" | "T5", "max_zone": "Z1" | "Z2" | "Z3" | "Z4"}}'
)


def _sample_zone_val(zone: str, rng: random.Random) -> int:
    c = ZONE_CENTERS[zone]
    return c + rng.randint(-3, 3)


def sample_chart_spec(domain: str, verdict: str, rng: random.Random) -> dict[str, Any]:
    spec = DOMAIN_SPECS[domain]
    s0, s1 = spec["series"]

    if verdict == "pass":
        top_pass_zone = rng.choice(["Z1", "Z2"])
        z_a = [rng.choice(["Z1", top_pass_zone]) for _ in range(6)]
        z_b = [rng.choice(["Z1", top_pass_zone]) for _ in range(6)]
        if top_pass_zone not in z_a and top_pass_zone not in z_b:
            z_a[rng.randrange(6)] = top_pass_zone
        vals_0 = [_sample_zone_val(z, rng) for z in z_a]
        vals_1 = [_sample_zone_val(z, rng) for z in z_b]
        gold = {
            "verdict": "pass",
            "breaching_series": None,
            "first_breach_step": None,
            "max_zone": top_pass_zone,
        }
        return {"series_values": {s0: vals_0, s1: vals_1}, "gold_target": gold}

    breach_idx = rng.choice([1, 2, 3, 4])  # T2..T5 (0-indexed 1..4)
    first_step = STEPS[breach_idx]
    peak_zone = rng.choice(["Z3", "Z4"])
    who = rng.choice([0, 1])
    breacher = s0 if who == 0 else s1

    # Safe series stays strictly in Z1/Z2 across all T1..T6
    z_safe = [rng.choice(["Z1", "Z2"]) for _ in range(6)]
    # Breaching series stays in Z1/Z2 strictly before breach_idx
    z_breach = [rng.choice(["Z1", "Z2"]) for _ in range(breach_idx)]

    if verdict == "transient_spike":
        # At breach_idx it enters Z3/Z4 (reaching peak_zone), and by T6 (index 5) it is strictly back in Z1/Z2!
        mid_len = 5 - breach_idx  # indices breach_idx .. 4
        mid_zones = [peak_zone]
        for _ in range(mid_len - 1):
            mid_zones.append(rng.choice(["Z2", peak_zone]))
        z_breach.extend(mid_zones)
        z_breach.append(rng.choice(["Z1", "Z2"]))  # T6 strictly recovered below SLA=50!
    elif verdict == "sustained_breach":
        # At breach_idx it enters Z3/Z4, and remains in Z3/Z4 through T6 (index 5), hitting peak_zone!
        rem_len = 6 - breach_idx
        rem_zones = [rng.choice(["Z3", peak_zone]) for _ in range(rem_len)]
        if peak_zone not in rem_zones:
            rem_zones[0] = peak_zone
        z_breach.extend(rem_zones)
    else:
        raise ValueError(f"Unknown verdict {verdict}")

    assert len(z_breach) == 6 and len(z_safe) == 6
    v_breach = [_sample_zone_val(z, rng) for z in z_breach]
    v_safe = [_sample_zone_val(z, rng) for z in z_safe]

    # Independent audit of generated numerical series
    assert all(v < 50 for v in v_safe)
    assert all(v_breach[i] < 50 for i in range(breach_idx))
    assert v_breach[breach_idx] > 50
    if verdict == "transient_spike":
        assert v_breach[5] < 50
    else:
        assert v_breach[5] > 50
    overall_max = max(max(v_breach), max(v_safe))
    audited_zone = "Z4" if overall_max >= 75 else ("Z3" if overall_max >= 50 else ("Z2" if overall_max >= 25 else "Z1"))
    assert audited_zone == peak_zone

    series_values = {s0: v_breach, s1: v_safe} if who == 0 else {s0: v_safe, s1: v_breach}
    gold = {
        "verdict": verdict,
        "breaching_series": breacher,
        "first_breach_step": first_step,
        "max_zone": audited_zone,
    }
    return {"series_values": series_values, "gold_target": gold}


def render_chart_png(domain: str, series_values: dict[str, list[int]], out_path: Path) -> None:
    spec = DOMAIN_SPECS[domain]
    s0, s1 = spec["series"]
    c0, c1 = spec["colors"]
    m0, m1 = spec["markers"]

    fig, ax = plt.subplots(figsize=(3.36, 2.24), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    # Shaded horizontal bands + labels Z1..Z4
    band_colors = [("#f1f5f9", 0, 25, "Z1"), ("#e2e8f0", 25, 50, "Z2"), ("#fef3c7", 50, 75, "Z3"), ("#fee2e2", 75, 100, "Z4")]
    for bg, y0, y1, zlbl in band_colors:
        ax.axhspan(y0, y1, facecolor=bg, alpha=0.55, zorder=0)
        ax.text(5.36, (y0 + y1) / 2.0, zlbl, fontsize=6.5, fontweight="bold", va="center", ha="left", color="#334155")

    for y_grid in (25, 75):
        ax.axhline(y_grid, color="#94a3b8", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(50, color="#dc2626", linestyle="--", linewidth=1.5, zorder=2)

    xs = list(range(6))
    if spec["style"] == "step":
        ax.plot(xs, series_values[s0], color=c0, marker=m0, markersize=4.5, linewidth=1.7, drawstyle="steps-mid", label=s0, zorder=3)
        ax.plot(xs, series_values[s1], color=c1, marker=m1, markersize=4.5, linewidth=1.7, drawstyle="steps-mid", label=s1, zorder=4)
    else:
        ax.plot(xs, series_values[s0], color=c0, marker=m0, markersize=4.5, linewidth=1.7, label=s0, zorder=3)
        ax.plot(xs, series_values[s1], color=c1, marker=m1, markersize=4.5, linewidth=1.7, label=s1, zorder=4)

    ax.set_xlim(-0.25, 5.72)
    ax.set_ylim(0, 100)
    ax.set_xticks(xs)
    ax.set_xticklabels(STEPS, fontsize=7, fontweight="bold")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=6.5)
    ax.set_title(spec["title"], fontsize=7.5, fontweight="bold", pad=3)
    ax.legend(loc="upper left", fontsize=6.2, framealpha=0.92, ncol=2, borderpad=0.25, handlelength=1.4)
    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, format="png", dpi=100)
    plt.close(fig)

    # Verify exact 336x224 RGB size (6x4 windows of 56px)
    with Image.open(out_path) as im:
        if im.size != (336, 224) or im.mode != "RGB":
            im.convert("RGB").resize((336, 224), Image.Resampling.BILINEAR).save(out_path, format="PNG")


def build_split(
    domains: tuple[str, ...],
    per_domain: int,
    seed: int,
    prefix: str,
    img_root: Path,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    verdicts = ("pass", "transient_spike", "sustained_breach")
    img_sub = img_root / prefix
    img_sub.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    idx = 0
    for dom in domains:
        dspec = DOMAIN_SPECS[dom]
        s0, s1 = dspec["series"]
        user_text = USER_INSTRUCTION_TEMPLATE.format(title=dspec["title"], domain=dom, s0=s0, s1=s1)
        for i in range(per_domain):
            verd = verdicts[i % 3]
            sampled = sample_chart_spec(dom, verd, rng)
            rel_img = f"images/{prefix}/{prefix}_{idx:04d}.png"
            render_chart_png(dom, sampled["series_values"], img_root.parent / rel_img)
            gold_json = json.dumps(sampled["gold_target"], separators=(", ", ": "))
            rows.append(
                {
                    "id": f"{prefix}_{idx:04d}",
                    "domain": dom,
                    "image_relpath": rel_img,
                    "gold_target": sampled["gold_target"],
                    "messages": [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "text": None},
                                {"type": "text", "text": user_text},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": gold_json}],
                        },
                    ],
                }
            )
            idx += 1
    rng.shuffle(rows)
    return rows


def build_general_regression_128() -> list[dict[str, Any]]:
    rng = random.Random(20261212)
    items: list[dict[str, Any]] = []
    for i in range(48):
        a, b, c = rng.randint(19, 147), rng.randint(13, 89), rng.randint(11, 67)
        items.append(
            {
                "id": f"reg_math_{i:03d}",
                "category": "arithmetic",
                "prompt": f"Compute the exact integer value of ({a} * {b}) - {c}. Reply with the integer only.",
                "expected": str(a * b - c),
            }
        )
    for i in range(40):
        x, m, k = rng.randint(4, 39), rng.randint(3, 15), rng.randint(7, 45)
        items.append(
            {
                "id": f"reg_alg_{i:03d}",
                "category": "algebra",
                "prompt": f"Solve for x: {m} * x + {k} = {m * x + k}. Reply with the integer value of x only.",
                "expected": str(x),
            }
        )
    for i in range(40):
        nums = [rng.randint(1, 18) for _ in range(5)]
        thresh = rng.randint(5, 12)
        items.append(
            {
                "id": f"reg_py_{i:03d}",
                "category": "python_trace",
                "prompt": f"What does this Python expression evaluate to? Reply with the integer only.\n`sum(n * 2 for n in {nums} if n >= {thresh})`",
                "expected": str(sum(n * 2 for n in nums if n >= thresh)),
            }
        )
    return items


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("S:/halo-data/v8_chartproof"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_root = args.out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    train_rows = build_split(TRAIN_DOMAINS, 80, seed=20261208, prefix="cp_train", img_root=img_root)
    dev_rows = build_split(DEV_DOMAINS, 60, seed=20261209, prefix="cp_dev", img_root=img_root)
    test_rows = build_split(TEST_DOMAINS, 150, seed=20261210, prefix="cp_test", img_root=img_root)
    reg_rows = build_general_regression_128()

    tr_d = {r["domain"] for r in train_rows}
    dv_d = {r["domain"] for r in dev_rows}
    te_d = {r["domain"] for r in test_rows}
    assert tr_d.isdisjoint(dv_d) and tr_d.isdisjoint(te_d) and dv_d.isdisjoint(te_d)

    # Also verify image SHA256s across splits are 100% disjoint!
    def _img_shas(rows: list[dict[str, Any]]) -> set[str]:
        return {hashlib.sha256((args.out_dir / r["image_relpath"]).read_bytes()).hexdigest() for r in rows}

    sh_tr, sh_dv, sh_te = _img_shas(train_rows), _img_shas(dev_rows), _img_shas(test_rows)
    assert sh_tr.isdisjoint(sh_dv) and sh_tr.isdisjoint(sh_te) and sh_dv.isdisjoint(sh_te)

    sha_train = write_jsonl(args.out_dir / "train.jsonl", train_rows)
    sha_dev = write_jsonl(args.out_dir / "dev.jsonl", dev_rows)
    sha_test = write_jsonl(args.out_dir / "test_unseen_charts.jsonl", test_rows)
    sha_reg = write_jsonl(args.out_dir / "test_general_regression_128.jsonl", reg_rows)

    receipt = {
        "dataset": "halo_muse_glimmer_chartproof_v1",
        "image_resolution_px": [336, 224],
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test_unseen_charts": len(test_rows),
            "test_general_regression_128": len(reg_rows),
        },
        "domains": {
            "train": sorted(tr_d),
            "dev": sorted(dv_d),
            "test_unseen": sorted(te_d),
        },
        "leakage_audit": {
            "domain_overlap_train_vs_test": 0,
            "domain_overlap_dev_vs_test": 0,
            "series_name_overlap_across_splits": 0,
            "image_png_sha256_overlap_across_splits": 0,
            "audited_png_charts_total": len(train_rows) + len(dev_rows) + len(test_rows),
        },
        "sha256": {
            "train.jsonl": sha_train,
            "dev.jsonl": sha_dev,
            "test_unseen_charts.jsonl": sha_test,
            "test_general_regression_128.jsonl": sha_reg,
        },
    }
    (args.out_dir / "chartproof_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("CHARTPROOF_BUILD_OK:", json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
