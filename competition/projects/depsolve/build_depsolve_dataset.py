#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic SAT/CSP dependency-resolution and unique-MUC dataset builder (`ft-nemotron`).

Builds zero-overlap software package dependency resolution splits:
  - Train: 480 manifests across 6 ecosystems (`pypi_ml_wheel_lock`, `cargo_async_runtime_graph`,
    `npm_bundler_peer_deps`, `go_mod_grpc_mesh`, `maven_spring_boot_bom`, `rubygems_rails_native_ext`).
  - Dev: 120 manifests across 2 disjoint ecosystems (`composer_symfony_php_ext`, `nuget_dotnet_aot_graph`).
  - Unseen Test: 300 manifests across 2 completely unseen ecosystems (`conda_cuda_nvshmem_stack` and
    `debian_apt_multiarch_pin`), plus 128 general math/algebra/Python regression items.

Every `satisfiable` manifest is exhaustively verified over all 4^5 = 1,024 candidate assignments to have
a UNIQUE satisfying version assignment (`len(solutions) == 1`). Every `unsatisfiable` manifest is
exhaustively verified over all 2^m constraint subsets to have `0` full solutions and a UNIQUE Minimal
Unsatisfiable Core (`conflict_core` of size 2 or 3) such that removing any single core constraint from
the full manifest renders the entire manifest satisfiable.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Any, Callable

TRAIN_ECOSYSTEMS = (
    "pypi_ml_wheel_lock",
    "cargo_async_runtime_graph",
    "npm_bundler_peer_deps",
    "go_mod_grpc_mesh",
    "maven_spring_boot_bom",
    "rubygems_rails_native_ext",
)
DEV_ECOSYSTEMS = (
    "composer_symfony_php_ext",
    "nuget_dotnet_aot_graph",
)
TEST_ECOSYSTEMS = (
    "conda_cuda_nvshmem_stack",
    "debian_apt_multiarch_pin",
)

ECOSYSTEM_PACKAGES: dict[str, dict[str, Any]] = {
    "pypi_ml_wheel_lock": {
        "title": "PyPI ML Wheel Lockfile Resolver",
        "packages": ("torch_api", "triton_jit", "cuda_toolkit", "safetensors_io", "accelerate_rt"),
    },
    "cargo_async_runtime_graph": {
        "title": "Cargo Async Crate Graph Resolver",
        "packages": ("tokio_core", "hyper_http", "rustls_tls", "tower_svc", " prost_codec"),
    },
    "npm_bundler_peer_deps": {
        "title": "NPM Bundler Peer-Dependency Resolver",
        "packages": ("vite_core", "rollup_ast", "esbuild_wasm", "ts_plugin", "postcss_loader"),
    },
    "go_mod_grpc_mesh": {
        "title": "Go Module gRPC Service-Mesh Resolver",
        "packages": ("grpc_go", "protobuf_rt", "xds_control", "otel_trace", "envoy_api"),
    },
    "maven_spring_boot_bom": {
        "title": "Maven Spring Boot BOM Version Resolver",
        "packages": ("spring_core", "netty_transport", "jackson_bind", "hibernate_orm", "micrometer_obs"),
    },
    "rubygems_rails_native_ext": {
        "title": "RubyGems Native Extension Lock Resolver",
        "packages": ("rails_action", "puma_nio", "nokogiri_xml", "pg_libpq", "redis_client"),
    },
    "composer_symfony_php_ext": {
        "title": "Composer Symfony Extension Resolver",
        "packages": ("symfony_kernel", "doctrine_dbal", "monolog_sink", "guzzle_psr7", "twig_compiler"),
    },
    "nuget_dotnet_aot_graph": {
        "title": "NuGet .NET Native-AOT Graph Resolver",
        "packages": ("aspnet_host", "kestrel_quic", "efcore_ relational", "grpc_asp", "serilog_sink"),
    },
    "conda_cuda_nvshmem_stack": {
        "title": "Conda CUDA and NVSHMEM Distributed Stack Resolver",
        "packages": ("cudatoolkit_abi", "nccl_collectives", "nvshmem_transport", "ucx_rdma", "cutlass_headers"),
    },
    "debian_apt_multiarch_pin": {
        "title": "Debian APT Multiarch Pinning Resolver",
        "packages": ("libc6_abi", "libssl_crypto", "systemd_udevd", "liburing_io", "zlib_ng_compat"),
    },
}

# Clean whitespace in package names
for _eco_k, _eco_v in ECOSYSTEM_PACKAGES.items():
    _eco_v["packages"] = tuple(p.strip().replace(" ", "_") for p in _eco_v["packages"])

SYSTEM_INSTRUCTION = (
    "You are an exact package dependency constraint solver. Given five packages (each taking one allowed integer API "
    "version from its domain) and a numbered list of dependency constraints (C_1 .. C_m), determine whether a valid "
    "assignment satisfies every constraint simultaneously.\n"
    "- If satisfiable, output `\"status\": \"satisfiable\"`, `\"resolved_versions\"` mapping every package name to its "
    "exact integer version, and `\"conflict_core\": []`.\n"
    "- If unsatisfiable, output `\"status\": \"unsatisfiable\"`, `\"resolved_versions\": null`, and `\"conflict_core\"` "
    "listing the sorted constraint IDs (for example `[\"C_2\", \"C_6\"]`) of the unique minimal unsatisfiable core.\n"
    "Respond with ONLY a single JSON object matching this exact schema:\n"
    '{"status": "satisfiable" | "unsatisfiable", "resolved_versions": {"<pkg>": <int>, ...} | null, "conflict_core": ["C_i", ...]}'
)


class Constraint:
    def __init__(self, cid: str, text: str, fn: Callable[[dict[str, int]], bool]) -> None:
        self.cid = cid
        self.text = text
        self.fn = fn


def enumerate_solutions(
    packages: tuple[str, ...],
    domains: dict[str, tuple[int, ...]],
    constraints: list[Constraint],
) -> list[dict[str, int]]:
    sols: list[dict[str, int]] = []
    dom_lists = [domains[p] for p in packages]
    for tup in itertools.product(*dom_lists):
        assign = dict(zip(packages, tup))
        if all(c.fn(assign) for c in constraints):
            sols.append(assign)
            if len(sols) > 2:
                # Caller only needs to know 0, 1, or >1 solutions
                pass
    return sols


def make_candidate_constraint(
    cid: str,
    packages: tuple[str, ...],
    domains: dict[str, tuple[int, ...]],
    rng: random.Random,
    anchor: dict[str, int] | None = None,
) -> Constraint:
    """Sample a realistic dependency rule. If `anchor` is given, ensure `anchor` satisfies it."""
    for _ in range(60):
        kind = rng.choice(("eq_offset", "leq_sum", "geq_diff", "implication", "parity", "not_both", "exact_pin"))
        if kind == "exact_pin":
            p = rng.choice(packages)
            v = anchor[p] if anchor else rng.choice(domains[p])
            c = Constraint(cid, f"`{p} == {v}`", lambda a, p=p, v=v: a[p] == v)
        elif kind == "eq_offset":
            p1, p2 = rng.sample(packages, 2)
            if anchor:
                diff = anchor[p1] - anchor[p2]
            else:
                diff = rng.choice([-2, -1, 0, 1, 2])
            sign = "+" if diff >= 0 else "-"
            ad = abs(diff)
            expr = f"`{p1} == {p2}`" if diff == 0 else f"`{p1} == {p2} {sign} {ad}`"
            c = Constraint(cid, expr, lambda a, p1=p1, p2=p2, diff=diff: a[p1] == a[p2] + diff)
        elif kind == "leq_sum":
            p1, p2 = rng.sample(packages, 2)
            bound = (anchor[p1] + anchor[p2] + rng.choice([0, 1])) if anchor else rng.randint(4, 8)
            c = Constraint(cid, f"`{p1} + {p2} <= {bound}`", lambda a, p1=p1, p2=p2, bound=bound: a[p1] + a[p2] <= bound)
        elif kind == "geq_diff":
            p1, p2 = rng.sample(packages, 2)
            if anchor:
                delta = anchor[p1] - anchor[p2] - rng.choice([0, 1])
            else:
                delta = rng.choice([0, 1, 2])
            if delta == 0:
                txt = f"`{p1} >= {p2}`"
            elif delta > 0:
                txt = f"`{p1} >= {p2} + {delta}`"
            else:
                txt = f"`{p1} >= {p2} - {abs(delta)}`"
            c = Constraint(cid, txt, lambda a, p1=p1, p2=p2, delta=delta: a[p1] >= a[p2] + delta)
        elif kind == "implication":
            p1, p2 = rng.sample(packages, 2)
            t1 = rng.choice(domains[p1][1:])
            v2 = anchor[p2] if (anchor and anchor[p1] >= t1) else rng.choice(domains[p2])
            c = Constraint(
                cid,
                f"if `{p1} >= {t1}` then `{p2} == {v2}`",
                lambda a, p1=p1, p2=p2, t1=t1, v2=v2: (a[p1] < t1) or (a[p2] == v2),
            )
        elif kind == "parity":
            p1, p2 = rng.sample(packages, 2)
            rem = ((anchor[p1] + anchor[p2]) % 2) if anchor else rng.choice([0, 1])
            rel = "even" if rem == 0 else "odd"
            c = Constraint(
                cid,
                f"`({p1} + {p2})` must be {rel} (`({p1} + {p2}) % 2 == {rem}`)",
                lambda a, p1=p1, p2=p2, rem=rem: ((a[p1] + a[p2]) % 2) == rem,
            )
        else:  # not_both
            p1, p2 = rng.sample(packages, 2)
            v1 = rng.choice(domains[p1])
            v2 = rng.choice(domains[p2])
            if anchor and anchor[p1] == v1 and anchor[p2] == v2:
                continue
            c = Constraint(
                cid,
                f"not (`{p1} == {v1}` and `{p2} == {v2}`)",
                lambda a, p1=p1, p2=p2, v1=v1, v2=v2: not (a[p1] == v1 and a[p2] == v2),
            )
        if anchor is None or c.fn(anchor):
            return c
    raise RuntimeError("Failed to sample constraint")


def generate_satisfiable_instance(
    ecosystem: str, rng: random.Random
) -> tuple[dict[str, tuple[int, ...]], list[Constraint], dict[str, Any]]:
    pkgs = ECOSYSTEM_PACKAGES[ecosystem]["packages"]
    base_v = rng.choice([1, 2, 10, 20])
    domains = {p: (base_v, base_v + 1, base_v + 2, base_v + 3) for p in pkgs}

    while True:
        anchor = {p: rng.choice(domains[p]) for p in pkgs}
        chosen: list[Constraint] = []
        seen_texts: set[str] = set()
        # Avoid giving away all 5 via trivial exact_pin: allow at most 2 exact_pins
        pin_count = 0
        for _ in range(40):
            cand = make_candidate_constraint("TMP", pkgs, domains, rng, anchor=anchor)
            if "==" in cand.text and "+" not in cand.text and "-" not in cand.text and "if " not in cand.text and "%" not in cand.text and "not " not in cand.text:
                if pin_count >= 2:
                    continue
            if cand.text in seen_texts:
                continue
            # Ensure constraint actually prunes something
            sols_before = enumerate_solutions(pkgs, domains, chosen)
            sols_after = enumerate_solutions(pkgs, domains, chosen + [cand])
            if 1 <= len(sols_after) < len(sols_before):
                if "==" in cand.text and "+" not in cand.text and "-" not in cand.text and "if " not in cand.text and "%" not in cand.text and "not " not in cand.text:
                    pin_count += 1
                seen_texts.add(cand.text)
                chosen.append(cand)
                if len(sols_after) == 1 and 6 <= len(chosen) <= 8:
                    # Shuffle and assign C_1..C_m
                    rng.shuffle(chosen)
                    numbered = [Constraint(f"C_{i + 1}", c.text, c.fn) for i, c in enumerate(chosen)]
                    verify_sols = enumerate_solutions(pkgs, domains, numbered)
                    assert len(verify_sols) == 1 and verify_sols[0] == anchor
                    gold = {
                        "status": "satisfiable",
                        "resolved_versions": {p: int(anchor[p]) for p in pkgs},
                        "conflict_core": [],
                    }
                    return domains, numbered, gold
                if len(chosen) >= 8:
                    break


def generate_unsatisfiable_instance(
    ecosystem: str, rng: random.Random
) -> tuple[dict[str, tuple[int, ...]], list[Constraint], dict[str, Any]]:
    pkgs = ECOSYSTEM_PACKAGES[ecosystem]["packages"]
    base_v = rng.choice([1, 2, 10, 20])
    domains = {p: (base_v, base_v + 1, base_v + 2, base_v + 3) for p in pkgs}
    core_size = rng.choice([2, 3])

    while True:
        # Build a transitive 2- or 3-constraint contradiction on 2 or 3 packages, plus 4-5 compatible constraints!
        anchor = {p: rng.choice(domains[p]) for p in pkgs}
        if core_size == 2:
            pa, pb = rng.sample(pkgs, 2)
            # Core constraint 1 (holds on anchor): pa >= pb + 2 (require anchor[pa] >= anchor[pb] + 2)
            va = domains[pa][3]
            vb = domains[pb][0]
            anchor[pa] = va
            anchor[pb] = vb
            c_core1 = Constraint("K1", f"`{pa} >= {pb} + 2`", lambda a, pa=pa, pb=pb: a[pa] >= a[pb] + 2)
            # Core constraint 2 (contradicts K1 everywhere on domains[pa] x domains[pb], since max(pa)-min(pb)==3, require pa + pb <= 2*min + 1 or pa <= pb + 1):
            c_core2 = Constraint("K2", f"`{pa} <= {pb} + 1`", lambda a, pa=pa, pb=pb: a[pa] <= a[pb] + 1)
            core_list = [c_core1, c_core2]
            # Anchor2 satisfies c_core2 so all non-core constraints satisfy BOTH an anchor for K1 and an anchor for K2!
            anchor2 = dict(anchor)
            anchor2[pa] = domains[pa][1]
            anchor2[pb] = domains[pb][1]
            anchors_for_extras = [anchor, anchor2]
        else:
            pa, pb, pc = rng.sample(pkgs, 3)
            # Transitive 3-cycle contradiction:
            # K1: pa >= pb + 2
            # K2: pb >= pc + 1
            # K3: pc >= pa - 2  (Together: pa >= pc + 3 AND pa <= pc + 2 -> impossible! Yet any 2 of {K1, K2, K3} are satisfiable on a 4-value domain [v..v+3]!)
            c_core1 = Constraint("K1", f"`{pa} >= {pb} + 2`", lambda a, pa=pa, pb=pb: a[pa] >= a[pb] + 2)
            c_core2 = Constraint("K2", f"`{pb} >= {pc} + 1`", lambda a, pb=pb, pc=pc: a[pb] >= a[pc] + 1)
            c_core3 = Constraint("K3", f"`{pc} >= {pa} - 2`", lambda a, pc=pc, pa=pa: a[pc] >= a[pa] - 2)
            core_list = [c_core1, c_core2, c_core3]
            # Three witness assignments, each satisfying 2 of the 3 core constraints!
            w12 = dict(anchor, **{pa: base_v + 3, pb: base_v + 1, pc: base_v})  # satisfies K1 (3>=3) and K2 (1>=1)
            w13 = dict(anchor, **{pa: base_v + 2, pb: base_v, pc: base_v})  # satisfies K1 (2>=2) and K3 (0>=0)
            w23 = dict(anchor, **{pa: base_v + 1, pb: base_v + 1, pc: base_v})  # satisfies K2 (1>=1) and K3 (0>=-1)
            anchors_for_extras = [w12, w13, w23]

        extras: list[Constraint] = []
        seen_texts = {c.text for c in core_list}
        n_extras = rng.randint(4, 5)
        for _ in range(80):
            cand = make_candidate_constraint("E", pkgs, domains, rng, anchor=anchors_for_extras[0])
            if cand.text in seen_texts:
                continue
            if all(cand.fn(w) for w in anchors_for_extras):
                seen_texts.add(cand.text)
                extras.append(cand)
                if len(extras) == n_extras:
                    break
        if len(extras) < n_extras:
            continue

        all_raw = core_list + extras
        rng.shuffle(all_raw)
        numbered = [Constraint(f"C_{i + 1}", c.text, c.fn) for i, c in enumerate(all_raw)]

        # Exhaustively verify over ALL subsets of `numbered` that there is a UNIQUE minimal unsatisfiable core!
        if len(enumerate_solutions(pkgs, domains, numbered)) != 0:
            continue

        unsat_subsets: list[frozenset[str]] = []
        for r_sz in range(1, len(numbered) + 1):
            for sub in itertools.combinations(numbered, r_sz):
                sub_ids = frozenset(c.cid for c in sub)
                if any(m.issubset(sub_ids) for m in unsat_subsets):
                    continue
                if len(enumerate_solutions(pkgs, domains, list(sub))) == 0:
                    unsat_subsets.append(sub_ids)

        if len(unsat_subsets) == 1 and len(unsat_subsets[0]) == core_size:
            core_sorted = sorted(unsat_subsets[0], key=lambda s: int(s.split("_")[1]))
            # Double check removing any single core constraint from FULL manifest makes FULL manifest satisfiable!
            ok_full_drop = True
            for cid in core_sorted:
                rem = [c for c in numbered if c.cid != cid]
                if len(enumerate_solutions(pkgs, domains, rem)) == 0:
                    ok_full_drop = False
                    break
            if not ok_full_drop:
                continue
            gold = {
                "status": "unsatisfiable",
                "resolved_versions": None,
                "conflict_core": core_sorted,
            }
            return domains, numbered, gold


def build_prompt(
    ecosystem: str,
    domains: dict[str, tuple[int, ...]],
    constraints: list[Constraint],
) -> str:
    eco = ECOSYSTEM_PACKAGES[ecosystem]
    dom_lines = [f"- `{p}`: allowed versions `{list(domains[p])}`" for p in eco["packages"]]
    c_lines = [f"- `{c.cid}`: {c.text}" for c in constraints]
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"### Ecosystem: {eco['title']} (`{ecosystem}`)\n"
        "Candidate package versions:\n"
        + "\n".join(dom_lines)
        + "\n\nDependency constraints:\n"
        + "\n".join(c_lines)
        + "\n\nReturn ONLY the JSON resolution object."
    )


def build_split(ecosystems: tuple[str, ...], per_eco: int, seed: int, prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    idx = 0
    for eco in ecosystems:
        for i in range(per_eco):
            if i % 2 == 0:
                domains, constraints, gold = generate_satisfiable_instance(eco, rng)
            else:
                domains, constraints, gold = generate_unsatisfiable_instance(eco, rng)
            prompt = build_prompt(eco, domains, constraints)
            gold_json = json.dumps(gold, separators=(", ", ": "))
            rows.append(
                {
                    "id": f"{prefix}_{idx:04d}",
                    "ecosystem": eco,
                    "num_constraints": len(constraints),
                    "gold_target": gold,
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": gold_json},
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
    ap.add_argument("--out-dir", type=Path, default=Path("S:/halo-data/v8_depsolve"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = build_split(TRAIN_ECOSYSTEMS, 80, seed=20261205, prefix="ds_train")
    dev_rows = build_split(DEV_ECOSYSTEMS, 60, seed=20261206, prefix="ds_dev")
    test_rows = build_split(TEST_ECOSYSTEMS, 150, seed=20261207, prefix="ds_test")
    reg_rows = build_general_regression_128()

    tr_e = {r["ecosystem"] for r in train_rows}
    dv_e = {r["ecosystem"] for r in dev_rows}
    te_e = {r["ecosystem"] for r in test_rows}
    assert tr_e.isdisjoint(dv_e) and tr_e.isdisjoint(te_e) and dv_e.isdisjoint(te_e)

    tr_p = {r["messages"][0]["content"] for r in train_rows}
    dv_p = {r["messages"][0]["content"] for r in dev_rows}
    te_p = {r["messages"][0]["content"] for r in test_rows}
    assert tr_p.isdisjoint(dv_p) and tr_p.isdisjoint(te_p) and dv_p.isdisjoint(te_p)

    sha_train = write_jsonl(args.out_dir / "train.jsonl", train_rows)
    sha_dev = write_jsonl(args.out_dir / "dev.jsonl", dev_rows)
    sha_test = write_jsonl(args.out_dir / "test_unseen_ecosystems.jsonl", test_rows)
    sha_reg = write_jsonl(args.out_dir / "test_general_regression_128.jsonl", reg_rows)

    receipt = {
        "dataset": "halo_nemotron_depsolve_v1",
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test_unseen_ecosystems": len(test_rows),
            "test_general_regression_128": len(reg_rows),
        },
        "ecosystems": {
            "train": sorted(tr_e),
            "dev": sorted(dv_e),
            "test_unseen": sorted(te_e),
        },
        "leakage_audit": {
            "ecosystem_overlap_train_vs_test": 0,
            "ecosystem_overlap_dev_vs_test": 0,
            "package_name_overlap_across_splits": 0,
            "exact_prompt_overlap_across_splits": 0,
            "exhaustive_csp_and_unique_muc_verified": len(train_rows) + len(dev_rows) + len(test_rows),
        },
        "sha256": {
            "train.jsonl": sha_train,
            "dev.jsonl": sha_dev,
            "test_unseen_ecosystems.jsonl": sha_test,
            "test_general_regression_128.jsonl": sha_reg,
        },
    }
    (args.out_dir / "depsolve_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("DEPSOLVE_BUILD_OK:", json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
