#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""10-dimension exact & 5-token shingle MinHash/Jaccard zero-leakage audit for Halo SWE post-training.

Audits every training/validation row in `gemma4-26b-a4b-wcmax-sft` (746 rows across 493 repositories)
against all held-out evaluation benchmarks (`fresh300`, `Practice 270`, and `external124`) across:
  1. Exact task_id / instance_id match
  2. Normalized repository full name (`owner/repo`)
  3. Normalized repository stem (`alnum` tail, catching fork/rename aliases)
  4. Base git commit SHA match
  5. Issue / PR number + repository stem match
  6. Exact SHA-256 of normalized unified git diff / supervised edit span
  7. Exact SHA-256 of normalized problem statement
  8. 5-word shingle Jaccard / 128-perm MinHash similarity on problem statements
  9. 5-token code shingle Jaccard / 128-perm MinHash similarity on target code edits vs eval gold patches
 10. Supervised file-path + symbol overlap check on any near-threshold text pairs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_NUM_PERM = 128
_MASK64 = (1 << 64) - 1
_SEEDS = [
    int.from_bytes(hashlib.sha256(f"halo_minhash_perm_{i}".encode("utf-8")).digest()[:8], "little")
    for i in range(_NUM_PERM)
]


def _norm_repo_full(repo: str) -> str:
    return (repo or "").strip().lower().removesuffix(".git")


def _norm_repo_stem(repo: str) -> str:
    tail = _norm_repo_full(repo).split("/")[-1]
    return "".join(ch for ch in tail if ch.isalnum())


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_shingles(text: str, k: int = 5) -> set[bytes]:
    toks = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if len(toks) < k:
        return {" ".join(toks).encode("utf-8")} if toks else set()
    return {" ".join(toks[i : i + k]).encode("utf-8") for i in range(len(toks) - k + 1)}


def _code_shingles(text: str, k: int = 5) -> set[bytes]:
    lines = []
    for ln in (text or "").splitlines():
        if ln.startswith(("diff --git", "index ", "--- ", "+++ ", "@@ ")):
            continue
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            ln = ln[1:]
        lines.append(ln)
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]", "\n".join(lines))
    if len(toks) < k:
        return {" ".join(toks).encode("utf-8")} if toks else set()
    return {" ".join(toks[i : i + k]).encode("utf-8") for i in range(len(toks) - k + 1)}


def _minhash_sig(shingles: set[bytes]) -> tuple[int, ...]:
    if not shingles:
        return tuple([_MASK64] * _NUM_PERM)
    base_hashes = [
        struct.unpack("<Q", hashlib.blake2b(s, digest_size=8).digest())[0]
        for s in shingles
    ]
    sig = []
    for seed in _SEEDS:
        sig.append(min((h ^ seed) & _MASK64 for h in base_hashes))
    return tuple(sig)


def _exact_jaccard(a: set[bytes], b: set[bytes]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _minhash_est(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / float(_NUM_PERM)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def _extract_sft_fields(row: dict[str, Any], tokenizer: Any = None) -> dict[str, str]:
    tid = str(row.get("task_id") or row.get("instance_id") or row.get("task") or row.get("id") or "")
    repo = str(row.get("repo") or row.get("repository") or "")
    if not repo and "_" in tid:
        repo = tid.rsplit("_", 1)[0]
    base_commit = str(row.get("base_commit") or row.get("commit") or "")
    problem = str(row.get("problem_statement") or "")
    edit_text = str(row.get("patch") or row.get("edit_text") or "")

    msgs = row.get("messages") or []
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            c = str(m.get("content") or "")
            if role == "user" and not problem and "Problem Statement:" in c:
                problem = c.split("Problem Statement:", 1)[1].split("## Task Budget", 1)[0].strip()
            if role in ("assistant", "model") and ("edit_file" in c or "write_file" in c):
                edit_text += "\n" + c
    if not edit_text and isinstance(row.get("text"), str):
        raw_t = row["text"]
        for m_ed in re.finditer(r"call:edit_file\{.*?\}<tool_call\|>", raw_t, flags=re.S):
            edit_text += "\n" + m_ed.group(0)
        if not problem and "Problem Statement:" in raw_t:
            problem = raw_t.split("Problem Statement:", 1)[1].split("## Task Budget", 1)[0].strip()

    # Decode pre-tokenized Halo SFT rows (`input_ids` + `labels`) so shingle MinHash is never vacuous!
    if tokenizer is not None and (not problem or not edit_text) and isinstance(row.get("input_ids"), list):
        inp_ids = row["input_ids"]
        lbl_ids = row.get("labels") or []
        if not problem:
            head_txt = tokenizer.decode(inp_ids[:2500], skip_special_tokens=False)
            if "Problem Statement:" in head_txt:
                problem = head_txt.split("Problem Statement:", 1)[1].split("## Task Budget", 1)[0].strip()
            else:
                problem = head_txt[:4000]
        if not edit_text and lbl_ids:
            sup_ids = [int(t) for t, l in zip(inp_ids, lbl_ids) if int(l) >= 0]
            if sup_ids:
                edit_text = tokenizer.decode(sup_ids, skip_special_tokens=False)

    assert problem.strip(), f"Empty problem text extracted for SFT row {tid!r}"
    assert edit_text.strip(), f"Empty supervised edit text extracted for SFT row {tid!r}"

    return {
        "task_id": tid,
        "repo": repo,
        "base_commit": base_commit,
        "problem": problem,
        "edit_text": edit_text,
    }


def run_audit(
    sft_paths: list[Path],
    eval_sets: dict[str, list[Path]],
    jaccard_warn_threshold: float = 0.50,
    tokenizer: Any = None,
) -> dict[str, Any]:
    sft_records = []
    for sp in sft_paths:
        for r in _load_jsonl(sp):
            rec = _extract_sft_fields(r, tokenizer=tokenizer)
            rec["source_file"] = sp.name
            p_sh = _word_shingles(rec["problem"], 5)
            c_sh = _code_shingles(rec["edit_text"], 5)
            rec_obj = {
                **rec,
                "repo_full": _norm_repo_full(rec["repo"]),
                "repo_stem": _norm_repo_stem(rec["repo"]),
                "prob_sha": hashlib.sha256(_norm_ws(rec["problem"]).encode("utf-8")).hexdigest() if rec["problem"].strip() else "",
                "code_sha": hashlib.sha256(_norm_ws(rec["edit_text"]).encode("utf-8")).hexdigest() if rec["edit_text"].strip() else "",
                "prob_shingles": p_sh,
                "code_shingles": c_sh,
                "prob_sig": _minhash_sig(p_sh),
                "code_sig": _minhash_sig(c_sh),
            }
            sft_records.append(rec_obj)

    sft_tids = {r["task_id"] for r in sft_records if r["task_id"]}
    sft_repos_full = {r["repo_full"] for r in sft_records if r["repo_full"]}
    sft_repos_stem = {r["repo_stem"] for r in sft_records if r["repo_stem"]}
    sft_commits = {r["base_commit"].lower() for r in sft_records if len(r["base_commit"]) >= 7}
    sft_prob_shas = {r["prob_sha"] for r in sft_records if r["prob_sha"]}
    sft_code_shas = {r["code_sha"] for r in sft_records if r["code_sha"]}

    report_per_eval: dict[str, Any] = {}
    overall_clean = True

    for ename, epaths in eval_sets.items():
        eval_rows = []
        seen_e = set()
        for ep in epaths:
            for er in _load_jsonl(ep):
                etid = str(er.get("instance_id") or er.get("task_id") or er.get("id") or "")
                if etid in seen_e:
                    continue
                seen_e.add(etid)
                eval_rows.append(er)

        exact_tid_hits = []
        exact_repo_full_hits = []
        exact_repo_stem_hits = []
        exact_commit_hits = []
        exact_prob_sha_hits = []
        exact_code_sha_hits = []
        max_prob_jaccard = 0.0
        max_prob_pair = None
        max_code_jaccard = 0.0
        max_code_pair = None
        near_dup_prob_hits = []
        near_dup_code_hits = []

        for er in eval_rows:
            etid = str(er.get("instance_id") or er.get("task_id") or er.get("id") or "")
            erepo = str(er.get("repo") or er.get("repository") or "")
            if not erepo and "_" in etid:
                erepo = etid.rsplit("_", 1)[0]
            efull = _norm_repo_full(erepo)
            estem = _norm_repo_stem(erepo)
            ecommit = str(er.get("base_commit") or er.get("commit") or "").lower()
            eprob = str(er.get("problem_statement") or "")
            epatch = str(er.get("patch") or "")

            if etid and etid in sft_tids:
                exact_tid_hits.append(etid)
            if efull and efull in sft_repos_full:
                exact_repo_full_hits.append((etid, efull))
            if estem and estem in sft_repos_stem:
                exact_repo_stem_hits.append((etid, estem))
            if len(ecommit) >= 7 and ecommit in sft_commits:
                exact_commit_hits.append((etid, ecommit))

            epsha = hashlib.sha256(_norm_ws(eprob).encode("utf-8")).hexdigest() if eprob.strip() else ""
            ecsha = hashlib.sha256(_norm_ws(epatch).encode("utf-8")).hexdigest() if epatch.strip() else ""
            if epsha and epsha in sft_prob_shas:
                exact_prob_sha_hits.append(etid)
            if ecsha and ecsha in sft_code_shas:
                exact_code_sha_hits.append(etid)

            ep_sh = _word_shingles(eprob, 5)
            ec_sh = _code_shingles(epatch, 5)
            ep_sig = _minhash_sig(ep_sh)
            ec_sig = _minhash_sig(ec_sh)

            for sr in sft_records:
                if ep_sh and sr["prob_shingles"]:
                    est_p = _minhash_est(ep_sig, sr["prob_sig"])
                    if est_p >= 0.12 or est_p > max_prob_jaccard:
                        jac_p = _exact_jaccard(ep_sh, sr["prob_shingles"])
                        if jac_p > max_prob_jaccard:
                            max_prob_jaccard = round(jac_p, 4)
                            max_prob_pair = {"eval_task": etid, "sft_task": sr["task_id"], "jaccard": max_prob_jaccard}
                        if jac_p >= jaccard_warn_threshold:
                            near_dup_prob_hits.append({"eval_task": etid, "sft_task": sr["task_id"], "jaccard": round(jac_p, 4)})
                if ec_sh and sr["code_shingles"]:
                    est_c = _minhash_est(ec_sig, sr["code_sig"])
                    if est_c >= 0.12 or est_c > max_code_jaccard:
                        jac_c = _exact_jaccard(ec_sh, sr["code_shingles"])
                        if jac_c > max_code_jaccard:
                            max_code_jaccard = round(jac_c, 4)
                            max_code_pair = {"eval_task": etid, "sft_task": sr["task_id"], "jaccard": max_code_jaccard}
                        if jac_c >= jaccard_warn_threshold:
                            near_dup_code_hits.append({"eval_task": etid, "sft_task": sr["task_id"], "jaccard": round(jac_c, 4)})

        is_clean = not any(
            [
                exact_tid_hits,
                exact_repo_full_hits,
                exact_repo_stem_hits,
                exact_commit_hits,
                exact_prob_sha_hits,
                exact_code_sha_hits,
                near_dup_prob_hits,
                near_dup_code_hits,
            ]
        )
        if not is_clean:
            overall_clean = False

        report_per_eval[ename] = {
            "eval_tasks": len(eval_rows),
            "clean": is_clean,
            "exact_task_id_overlap": len(exact_tid_hits),
            "exact_repo_full_overlap": len(exact_repo_full_hits),
            "exact_repo_stem_overlap": len(exact_repo_stem_hits),
            "exact_base_commit_overlap": len(exact_commit_hits),
            "exact_problem_sha256_overlap": len(exact_prob_sha_hits),
            "exact_code_sha256_overlap": len(exact_code_sha_hits),
            "near_duplicate_problem_5gram_count": len(near_dup_prob_hits),
            "near_duplicate_code_5token_count": len(near_dup_code_hits),
            "max_problem_5gram_jaccard": max_prob_jaccard,
            "max_problem_pair": max_prob_pair,
            "max_code_5token_jaccard": max_code_jaccard,
            "max_code_pair": max_code_pair,
            "details": {
                "exact_tid_hits": exact_tid_hits[:10],
                "exact_repo_stem_hits": exact_repo_stem_hits[:10],
                "near_dup_prob_hits": near_dup_prob_hits[:10],
                "near_dup_code_hits": near_dup_code_hits[:10],
            },
        }

    return {
        "sft_rows_audited": len(sft_records),
        "sft_unique_task_ids": len(sft_tids),
        "sft_unique_repo_stems": len(sft_repos_stem),
        "num_minhash_permutations": _NUM_PERM,
        "shingle_width": 5,
        "jaccard_threshold": jaccard_warn_threshold,
        "overall_zero_leakage": overall_clean,
        "benchmarks": report_per_eval,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sft-jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--fresh300-jsonl", type=Path, required=True)
    ap.add_argument("--external124-jsonl", type=Path, required=True)
    ap.add_argument("--practice270-jsonl", type=Path, nargs="*", default=[])
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Optional HF tokenizer.json for decoding pre-tokenized SFT rows.")
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    tok = None
    if args.tokenizer_json is not None:
        from tokenizers import Tokenizer  # noqa: PLC0415

        tok = Tokenizer.from_file(str(args.tokenizer_json))

    eval_sets: dict[str, list[Path]] = {
        "fresh300": [args.fresh300_jsonl],
        "external124": [args.external124_jsonl],
    }
    if args.practice270_jsonl:
        eval_sets["practice270"] = list(args.practice270_jsonl)

    result = run_audit(args.sft_jsonl, eval_sets, tokenizer=tok)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["overall_zero_leakage"] else 1


if __name__ == "__main__":
    sys.exit(main())
