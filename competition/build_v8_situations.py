#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build harnessed edit and investigation situations by replaying open-weight traces in swegemma.

Actions:
  select      Partition permissively licensed tasks by repository and select fork-point specs:
              - edit_pilot_specs.jsonl      (200 train edit situations, <= 4 per task)
              - edit_train_pool_specs.jsonl (up to 2,400 ordered train edit situations, <= 4 per task)
              - edit_heldout_specs.jsonl    (500 held-out edit situations on disjoint repositories)
              - inv_pilot_specs.jsonl       (200 train early investigation situations)
              - inv_val_specs.jsonl         (100 validation early investigation situations on disjoint repos)
  materialize Replay selected specs in the real 9-tool swegemma Docker harness (via e4b_eval) up to
              fork_turn, capturing the exact outgoing /v1/chat/completions wire messages, all 9 tool
              declarations, token count, tool budget state, and container working-tree diff.
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CHAT_TEMPLATE_PATH = REPO_ROOT / "competition" / "configs" / "gemma4-served-thinking.jinja"

DEFAULT_MANIFEST_JSONL = Path("/mnt/s/halo-data/v8_manifest/clean_traces.jsonl")
DEFAULT_LICENSES_JSON = Path("/mnt/s/halo-data/v8_manifest/task_licenses.json")
DEFAULT_OUT_DIR = Path("/mnt/s/halo-data/v8_situations")

LOCAL_SWEGEMMA_PYTHON = Path("/root/gemma-agent/venvs/heldout-eval-20261029/bin/python")
LOCAL_E4B_EVAL = Path("/root/gemma-agent/analysis/halo-night1-20261206/runner/e4b_eval.py")
LOCAL_E4B_EVAL_LORA = Path("/root/gemma-agent/analysis/halo-night1-20261206/runner/e4b_eval_lora.py")
LOCAL_BUILD_RUNTIME_LORA = Path("/root/gemma-agent/analysis/halo-night1-20261206/runner/build_runtime_lora.py")
LOCAL_BASE_PACKAGE_ZIP = Path("/root/gemma-agent/analysis/halo-night1-20261206/packages/base-26b/submission.zip")
LOCAL_TOKENIZER_DIR = Path("/mnt/s/gemma-agent/models/gemma-4-E4B-it-qat-w4a16-ct")
SANDBOX_IMAGE = "swebench-sandbox:gemma-2026-10-03"
SERVED_MODEL_NAME = "gemma-4-26b-a4b"

DOC_ONLY_RE = re.compile(
    r"(^|/)(README|CHANGELOG|CHANGES|HISTORY|AUTHORS|CONTRIBUTORS|LICENSE|LICENCE|COPYING|NOTICE)(\.[^/]*)?$|"
    r"(^|/)docs?/|(^|/)doc_src/|\.(md|rst|txt)$",
    re.I,
)
REPRO_CMD_RE = re.compile(r"\b(python3?|pytest|unittest|tox|nosetests)\b", re.I)
PURE_SEARCH_RE = re.compile(r"^\s*(grep|rg|find|ls|cat|head|tail|sed|awk|wc|git\s+status|git\s+diff)\b", re.I)


def stable_hash_float(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def filter_ref_source_files(ref_files: list[str]) -> list[str]:
    cleaned = [f.strip().lstrip("./") for f in ref_files if f and f.strip()]
    code_only = [f for f in cleaned if not DOC_ONLY_RE.search(f)]
    return code_only if code_only else cleaned


def normalize_rel_filepath(fp: str) -> str:
    s = (fp or "").strip()
    if s.startswith("/workspace/"):
        s = s[len("/workspace/") :]
    return s.lstrip("./")


def parse_atif_turns(trace_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Reconstruct exact 1-to-1 LLM turns and compaction summaries from an ATIF trace JSON."""
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    turns: list[dict[str, Any]] = []
    compactions: list[str] = []

    cur_thoughts: list[str] = []
    cur_texts: list[str] = []
    cur_calls: list[dict[str, Any]] = []
    cur_obs: list[str] = []

    def flush_turn() -> None:
        nonlocal cur_thoughts, cur_texts, cur_calls, cur_obs
        if not (cur_thoughts or cur_texts or cur_calls):
            return
        turns.append(
            {
                "turn_index": len(turns),
                "reasoning_content": "\n".join(t for t in cur_thoughts if t),
                "content": "\n".join(t for t in cur_texts if t),
                "tool_calls": list(cur_calls),
                "observations": list(cur_obs),
            }
        )
        cur_thoughts = []
        cur_texts = []
        cur_calls = []
        cur_obs = []

    for st in steps:
        src = st.get("source")
        extra = st.get("extra") or {}
        ev_type = extra.get("event_type")

        if src in ("system", "user") and ev_type in ("system_instruction", "task_prompt"):
            continue

        if src == "system":
            if ev_type == "compaction":
                flush_turn()
                compactions.append(str(st.get("message") or ""))
                continue
            if ev_type == "continuation_nudge":
                flush_turn()
                continue
            obs = st.get("observation")
            if obs and turns and not (cur_thoughts or cur_texts or cur_calls):
                turns[-1]["observations"].append(str(obs.get("content") or ""))
                continue
            continue

        if src == "agent":
            msg = str(st.get("message") or "")
            tcs = st.get("tool_calls") or []
            obs = st.get("observation")

            if ev_type == "thinking":
                if cur_thoughts or cur_texts or cur_calls:
                    flush_turn()
                if msg:
                    cur_thoughts.append(msg)
            elif ev_type in ("text", "final"):
                if msg:
                    cur_texts.append(msg)
            elif msg and not ev_type:
                cur_thoughts.append(msg)

            if tcs:
                for idx, tc in enumerate(tcs):
                    args = tc.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    cur_calls.append(
                        {
                            "id": str(tc.get("tool_call_id") or f"call_{len(turns)}_{idx}"),
                            "name": str(tc.get("function_name") or ""),
                            "arguments": args if isinstance(args, dict) else {},
                        }
                    )
                if obs:
                    cur_obs.append(str(obs.get("content") or ""))
                flush_turn()
            elif ev_type == "final":
                flush_turn()

    flush_turn()
    return turns, compactions


def prior_tool_signature(turns: list[dict[str, Any]], fork_turn: int) -> str:
    parts = []
    for t in turns[:fork_turn]:
        for tc in t["tool_calls"]:
            fp = normalize_rel_filepath(str(tc["arguments"].get("filepath") or ""))
            cmd = str(tc["arguments"].get("command") or "")[:60]
            parts.append(f"{tc['name']}:{fp or cmd}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def inspect_trace_for_selection(row: dict[str, Any]) -> dict[str, Any] | None:
    p = Path(row["trace_path"])
    if not p.is_file():
        return None
    try:
        turns, compactions = parse_atif_turns(p)
    except Exception:
        return None
    if len(turns) < 2:
        return None

    edit_indices = [
        i
        for i, t in enumerate(turns)
        if any(tc["name"] in ("edit_file", "write_file") for tc in t["tool_calls"])
    ]
    ref_src = set(filter_ref_source_files(row.get("ref_files") or []))

    # Check post_first_repro candidate: first python/pytest run_command before any edit and before touching ref_src
    post_repro_turn: int | None = None
    touched_ref = False
    first_edit = edit_indices[0] if edit_indices else len(turns)
    for i in range(min(first_edit, len(turns) - 1)):
        t = turns[i]
        for tc in t["tool_calls"]:
            if tc["name"] in ("read_file", "edit_file", "write_file"):
                fp = normalize_rel_filepath(str(tc["arguments"].get("filepath") or ""))
                if fp in ref_src:
                    touched_ref = True
        if touched_ref:
            break
        for tc in t["tool_calls"]:
            if tc["name"] == "run_command":
                cmd = str(tc["arguments"].get("command") or "")
                if REPRO_CMD_RE.search(cmd) and not PURE_SEARCH_RE.search(cmd):
                    post_repro_turn = i + 1
                    break
        if post_repro_turn is not None:
            break

    edit_forks: list[tuple[str, int, str]] = []
    if row["outcome"] == "pass" and edit_indices:
        last_e = edit_indices[-1]
        if last_e <= 22:
            edit_forks.append(("pre_final_edit", last_e, prior_tool_signature(turns, last_e)))
        first_e = edit_indices[0]
        if first_e != last_e and first_e <= 22:
            edit_forks.append(("pre_first_edit_pass", first_e, prior_tool_signature(turns, first_e)))
    elif row["outcome"] == "fail" and edit_indices:
        first_e = edit_indices[0]
        if 1 <= first_e <= 18:
            edit_forks.append(("pre_first_edit_fail", first_e, prior_tool_signature(turns, first_e)))

    return {
        "row": row,
        "num_turns": len(turns),
        "num_edits": len(edit_indices),
        "num_compactions": len(compactions),
        "edit_forks": edit_forks,
        "post_repro_turn": post_repro_turn,
        "ref_source_files": sorted(ref_src),
    }


def select_situation_specs(manifest_path: Path, licenses_path: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    licenses = json.loads(licenses_path.read_text(encoding="utf-8"))
    permissive_tasks = {
        tid for tid, info in licenses.items() if info.get("category") == "permissive_or_weak_copyleft"
    }

    by_task_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["task_id"] not in permissive_tasks:
                continue
            by_task_rows[r["task_id"]].append(r)

    # Prioritize Gemma attempts first, then DeepSeek attempts; keep up to 6 diverse traces per task to parse quickly
    candidate_rows: list[dict[str, Any]] = []
    task_outcomes: dict[str, set[str]] = {}
    for tid, rows in sorted(by_task_rows.items()):
        task_outcomes[tid] = {r["outcome"] for r in rows}
        rows_sorted = sorted(
            rows,
            key=lambda r: (
                0 if r["model_family"] == "gemma" else 1,
                0 if "halo-" in r["trace_path"] else 1,
                0 if r["outcome"] == "pass" else 1,
                -int(r.get("edit_turns") or 0),
                r["trace_path"],
            ),
        )
        passes = [r for r in rows_sorted if r["outcome"] == "pass"][:3]
        fails = [r for r in rows_sorted if r["outcome"] == "fail"][:3]
        candidate_rows.extend(passes + fails)

    print(f"Inspecting {len(candidate_rows)} trace candidates across {len(by_task_rows)} permissive tasks...", flush=True)
    parsed_by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for res in pool.map(inspect_trace_for_selection, candidate_rows):
            if res is not None:
                parsed_by_task[res["row"]["task_id"]].append(res)

    # Partition by repository: ~18% held-out repos, ~82% train repos (zero repo overlap)
    heldout_tasks: list[str] = []
    train_tasks: list[str] = []
    for tid in sorted(parsed_by_task):
        repo = parsed_by_task[tid][0]["row"].get("repo") or tid
        if stable_hash_float(f"v8_repo_split:{repo}") < 0.18:
            heldout_tasks.append(tid)
        else:
            train_tasks.append(tid)

    def build_edit_specs_for_split(task_ids: list[str], split_name: str, max_total: int) -> list[dict[str, Any]]:
        # Tier 0: mixed pass+fail tasks; Tier 1: multi-edit pass tasks; Tier 2: single-edit pass; Tier 3: hard fail tasks
        def task_priority(tid: str) -> tuple[int, float, str]:
            outs = task_outcomes[tid]
            items = parsed_by_task[tid]
            max_pass_edits = max((it["num_edits"] for it in items if it["row"]["outcome"] == "pass"), default=0)
            if "pass" in outs and "fail" in outs:
                tier = 0
            elif max_pass_edits >= 2:
                tier = 1
            elif "pass" in outs:
                tier = 2
            else:
                tier = 3
            return (tier, stable_hash_float(f"v8_task_order:{split_name}:{tid}"), tid)

        ordered_tids = sorted(task_ids, key=task_priority)
        per_task_specs: dict[str, list[dict[str, Any]]] = {}
        for tid in ordered_tids:
            seen_sigs: set[tuple[int, str]] = set()
            specs: list[dict[str, Any]] = []
            # Order parsed attempts: passing multi-edit first, passing single-edit, then failing
            attempts = sorted(
                parsed_by_task[tid],
                key=lambda it: (
                    0 if it["row"]["outcome"] == "pass" else 1,
                    0 if it["row"]["model_family"] == "gemma" else 1,
                    -it["num_edits"],
                ),
            )
            for it in attempts:
                r = it["row"]
                for fork_kind, fork_turn, sig in it["edit_forks"]:
                    if (fork_turn, sig) in seen_sigs:
                        continue
                    seen_sigs.add((fork_turn, sig))
                    sit_id = f"{split_name}_edit_{tid}_{fork_kind}_t{fork_turn}_{sig[:6]}"
                    specs.append(
                        {
                            "situation_id": sit_id,
                            "kind": "edit",
                            "split": split_name,
                            "task_id": tid,
                            "repo": r["repo"],
                            "bundle": r["bundle"],
                            "bundle_path": r["bundle_path"],
                            "trace_path": r["trace_path"],
                            "source_model_family": r["model_family"],
                            "source_outcome": r["outcome"],
                            "task_is_mixed": ("pass" in task_outcomes[tid] and "fail" in task_outcomes[tid]),
                            "fork_kind": fork_kind,
                            "fork_turn": fork_turn,
                            "ref_source_files": it["ref_source_files"],
                        }
                    )
                    if len(specs) >= 4:
                        break
                if len(specs) >= 4:
                    break
            if specs:
                per_task_specs[tid] = specs

        # Interleave pre_final_edit and pre_first_edit_* 50/50 across ordered tasks to cover both fork points
        bucket_final: list[dict[str, Any]] = []
        bucket_first: list[dict[str, Any]] = []
        for round_idx in range(4):
            for tid in ordered_tids:
                t_specs = per_task_specs.get(tid) or []
                if round_idx < len(t_specs):
                    sp_item = t_specs[round_idx]
                    if sp_item["fork_kind"] == "pre_final_edit":
                        bucket_final.append(sp_item)
                    else:
                        bucket_first.append(sp_item)

        selected: list[dict[str, Any]] = []
        i_fin, i_fst = 0, 0
        while len(selected) < max_total and (i_fin < len(bucket_final) or i_fst < len(bucket_first)):
            if i_fin < len(bucket_final):
                selected.append(bucket_final[i_fin])
                i_fin += 1
                if len(selected) >= max_total:
                    break
            if i_fst < len(bucket_first):
                selected.append(bucket_first[i_fst])
                i_fst += 1
        return selected

    def build_inv_specs_for_split(task_ids: list[str], split_name: str, target_turn1: int, target_repro: int) -> list[dict[str, Any]]:
        target_total = target_turn1 + target_repro
        ordered_tids = sorted(
            task_ids,
            key=lambda tid: (
                0 if ("pass" in task_outcomes[tid] and "fail" in task_outcomes[tid]) else 1,
                stable_hash_float(f"v8_inv_order:{split_name}:{tid}"),
            ),
        )
        turn1_specs: list[dict[str, Any]] = []
        repro_specs: list[dict[str, Any]] = []
        extra_turn1_specs: list[dict[str, Any]] = []
        for tid in ordered_tids:
            items = parsed_by_task[tid]
            ref_src = items[0]["ref_source_files"]
            if not ref_src:
                continue
            r0 = items[0]["row"]
            t1_obj = {
                "situation_id": f"{split_name}_inv_{tid}_turn1",
                "kind": "investigation",
                "split": split_name,
                "task_id": tid,
                "repo": r0["repo"],
                "bundle": r0["bundle"],
                "bundle_path": r0["bundle_path"],
                "trace_path": r0["trace_path"],
                "source_model_family": r0["model_family"],
                "source_outcome": r0["outcome"],
                "task_is_mixed": ("pass" in task_outcomes[tid] and "fail" in task_outcomes[tid]),
                "fork_kind": "turn_1",
                "fork_turn": 0,
                "ref_source_files": ref_src,
            }
            if len(turn1_specs) < target_turn1:
                turn1_specs.append(t1_obj)
            else:
                extra_turn1_specs.append(t1_obj)
            if len(repro_specs) < target_repro:
                repro_it = next((it for it in items if it["post_repro_turn"] is not None and it["post_repro_turn"] <= 12), None)
                if repro_it is not None:
                    rr = repro_it["row"]
                    ft = int(repro_it["post_repro_turn"])
                    repro_specs.append(
                        {
                            "situation_id": f"{split_name}_inv_{tid}_postrepro_t{ft}",
                            "kind": "investigation",
                            "split": split_name,
                            "task_id": tid,
                            "repo": rr["repo"],
                            "bundle": rr["bundle"],
                            "bundle_path": rr["bundle_path"],
                            "trace_path": rr["trace_path"],
                            "source_model_family": rr["model_family"],
                            "source_outcome": rr["outcome"],
                            "task_is_mixed": ("pass" in task_outcomes[tid] and "fail" in task_outcomes[tid]),
                            "fork_kind": "post_first_repro",
                            "fork_turn": ft,
                            "ref_source_files": ref_src,
                        }
                    )
        # Interleave turn_1 and post_first_repro, backfilling to target_total if post_first_repro had fewer
        combined: list[dict[str, Any]] = []
        for i in range(max(len(turn1_specs), len(repro_specs))):
            if i < len(turn1_specs):
                combined.append(turn1_specs[i])
            if i < len(repro_specs):
                combined.append(repro_specs[i])
        for extra_item in extra_turn1_specs:
            if len(combined) >= target_total:
                break
            combined.append(extra_item)
        return combined[:target_total]

    edit_train_pool = build_edit_specs_for_split(train_tasks, "train", 2400)
    edit_pilot_200 = edit_train_pool[:200]
    edit_heldout_500 = build_edit_specs_for_split(heldout_tasks, "heldout", 500)
    inv_pilot_200 = build_inv_specs_for_split(train_tasks, "train", 100, 100)
    inv_val_100 = build_inv_specs_for_split(heldout_tasks, "val", 50, 50)

    out_dir.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "edit_pilot_specs.jsonl", edit_pilot_200)
    write_jsonl(out_dir / "edit_train_pool_specs.jsonl", edit_train_pool)
    write_jsonl(out_dir / "edit_heldout_specs.jsonl", edit_heldout_500)
    write_jsonl(out_dir / "inv_pilot_specs.jsonl", inv_pilot_200)
    write_jsonl(out_dir / "inv_val_specs.jsonl", inv_val_100)

    train_repos = {r["repo"] for r in edit_train_pool} | {r["repo"] for r in inv_pilot_200}
    heldout_repos = {r["repo"] for r in edit_heldout_500} | {r["repo"] for r in inv_val_100}
    assert not (train_repos & heldout_repos), f"Repo overlap detected: {train_repos & heldout_repos}"

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "permissive_tasks_with_valid_traces": len(parsed_by_task),
        "train_tasks_count": len(train_tasks),
        "heldout_tasks_count": len(heldout_tasks),
        "repo_overlap_train_vs_heldout": len(train_repos & heldout_repos),
        "edit_pilot_specs": len(edit_pilot_200),
        "edit_pilot_distinct_tasks": len({r["task_id"] for r in edit_pilot_200}),
        "edit_pilot_fork_kinds": dict(collections.Counter(r["fork_kind"] for r in edit_pilot_200)),
        "edit_train_pool_specs": len(edit_train_pool),
        "edit_train_pool_distinct_tasks": len({r["task_id"] for r in edit_train_pool}),
        "edit_train_pool_fork_kinds": dict(collections.Counter(r["fork_kind"] for r in edit_train_pool)),
        "edit_heldout_specs": len(edit_heldout_500),
        "edit_heldout_distinct_tasks": len({r["task_id"] for r in edit_heldout_500}),
        "inv_pilot_specs": len(inv_pilot_200),
        "inv_pilot_fork_kinds": dict(collections.Counter(r["fork_kind"] for r in inv_pilot_200)),
        "inv_val_specs": len(inv_val_100),
        "inv_val_fork_kinds": dict(collections.Counter(r["fork_kind"] for r in inv_val_100)),
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Shard Worker Mode (runs under /root/gemma-agent/venvs/heldout-eval-20261029/bin/python -S -B)
# ---------------------------------------------------------------------------

def _parse_wire_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            new_tcs = []
            for tc in tcs:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {}
                new_tcs.append({**tc, "function": {**fn, "arguments": args}})
            out.append({**m, "tool_calls": new_tcs})
        else:
            out.append(m)
    return out


def run_shard_worker(specs_path: Path, out_path: Path) -> int:
    """Replay a shard of situation specs inside swegemma via e4b_eval_lora and capture exact wire requests."""
    rt_json = LOCAL_E4B_EVAL.parent / "runtimes" / SERVED_MODEL_NAME / "runtime" / "runtime.json"
    if not rt_json.is_file():
        subprocess.run(
            ["python3", str(LOCAL_BUILD_RUNTIME_LORA), SERVED_MODEL_NAME, SERVED_MODEL_NAME, f"adapter:{SERVED_MODEL_NAME}"],
            cwd=str(LOCAL_E4B_EVAL.parent),
            check=True,
        )
    os.environ["E4B_RUNTIME_JSON"] = str(rt_json)
    sys.path.insert(0, str(LOCAL_E4B_EVAL.parent))
    import e4b_eval_lora  # type: ignore

    reason = "Halo v8 situation replay in real 9-tool swegemma harness"
    e4b_eval_lora.start(reason, standard=False)

    import asyncio
    import tempfile
    import zipfile
    from adk_submission import discover_adapters
    from transformers import AutoTokenizer
    from swegemma.cli import _build_cli_model_registry
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.context import SwegemmaContext
    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks

    tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_TOKENIZER_DIR), local_files_only=True)
    served_jinja = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")

    state_lock = threading.Lock()
    active_state: dict[str, Any] = {}

    class ReplayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                self._send_json(200, {"object": "list", "data": [{"id": SERVED_MODEL_NAME, "object": "model"}]})
            elif self.path.endswith("/health"):
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path.endswith("/tokenize"):
                try:
                    msgs = _parse_wire_messages_for_template(body.get("messages") or [])
                    tools = body.get("tools") or None
                    ids = tokenizer.apply_chat_template(
                        msgs,
                        tools=tools,
                        chat_template=served_jinja,
                        tokenize=True,
                        add_generation_prompt=bool(body.get("add_generation_prompt", True)),
                        enable_thinking=True,
                    )
                    tok_list = ids["input_ids"] if hasattr(ids, "keys") else ids
                    count = len(tok_list)
                except Exception:
                    count = max(1, len(json.dumps(body)) // 4)
                self._send_json(200, {"count": count, "max_model_len": 32768})
                return

            if self.path.endswith("/chat/completions"):
                msgs = body.get("messages") or []
                first_text = str((msgs[0].get("content") if msgs else "") or "")
                with state_lock:
                    st = active_state
                    if first_text.startswith("Summarize the following recorded software-repair history."):
                        comp_idx = st["compaction_idx"]
                        comps = st["compactions"]
                        summary_txt = comps[comp_idx] if comp_idx < len(comps) else "Earlier tool steps inspected files and ran commands in /workspace."
                        st["compaction_idx"] = comp_idx + 1
                        self._send_json(
                            200,
                            {
                                "id": f"chatcmpl-comp-{comp_idx}",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": SERVED_MODEL_NAME,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": summary_txt},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                            },
                        )
                        return

                    t_idx = st["turn_idx"]
                    fork_turn = st["fork_turn"]
                    ctx: SwegemmaContext | None = st.get("context")

                    if t_idx == fork_turn:
                        # Capture exact post-guard wire request and container state!
                        pre_patch = ""
                        tmp_b64 = ""
                        if ctx is not None and ctx.container_id:
                            ctx.docker.exec(ctx.container_id, "cd /workspace && git add -N .")
                            diff_res = ctx.docker.exec(
                                ctx.container_id,
                                "cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)",
                            )
                            pre_patch = diff_res.stdout or ""
                            tmp_res = ctx.docker.exec(
                                ctx.container_id,
                                "python3 -c \"import base64, io, os, tarfile; buf=io.BytesIO(); "
                                "tf=tarfile.open(fileobj=buf, mode='w:gz'); "
                                "[tf.add('/tmp/'+n, arcname=n) for n in os.listdir('/tmp') "
                                "if not n.startswith(('_gemma_','_swegemma_','pytest-of-','pip-'))]; "
                                "tf.close(); print(base64.b64encode(buf.getvalue()).decode())\"",
                            )
                            if tmp_res.exit_code == 0:
                                tmp_b64 = (tmp_res.stdout or "").strip()
                            # Clean /workspace so swegemma skips fallback patch & Phase 2 verify_task!
                            ctx.docker.exec(
                                ctx.container_id,
                                "cd /workspace && (git checkout -f _swegemma_baseline 2>/dev/null || git reset --hard HEAD) && git clean -fdx",
                            )

                        # Count exact prompt tokens
                        parsed_msgs = _parse_wire_messages_for_template(msgs)
                        tok_ids = tokenizer.apply_chat_template(
                            parsed_msgs,
                            tools=body.get("tools") or None,
                            chat_template=served_jinja,
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=True,
                        )
                        tok_list = tok_ids["input_ids"] if hasattr(tok_ids, "keys") else tok_ids

                        st["captured"] = {
                            "messages": msgs,
                            "tools": body.get("tools") or [],
                            "prompt_tokens": len(tok_list),
                            "pre_fork_patch": pre_patch,
                            "tmp_tar_b64": tmp_b64,
                            "tool_calls_used": ctx.tool_calls_used if ctx is not None else 0,
                            "llm_calls_used": ctx.llm_calls_used if ctx is not None else t_idx,
                        }
                        if ctx is not None:
                            ctx.submitted_patch = ""
                            ctx.patch_submitted = True
                        self._send_json(
                            200,
                            {
                                "id": "chatcmpl-fork-stop",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": SERVED_MODEL_NAME,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "Done."},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                            },
                        )
                        return

                    turns = st["turns"]
                    if t_idx >= len(turns):
                        self._send_json(400, {"error": {"message": "PAST_END_OF_TURNS", "type": "invalid_request_error"}})
                        return

                    turn = turns[t_idx]
                    st["turn_idx"] = t_idx + 1
                    wire_tcs = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in turn["tool_calls"]
                    ]
                    msg_obj: dict[str, Any] = {
                        "role": "assistant",
                        "content": turn["content"] if turn["content"] else (None if wire_tcs else ""),
                    }
                    if turn["reasoning_content"]:
                        msg_obj["reasoning_content"] = turn["reasoning_content"]
                    if wire_tcs:
                        msg_obj["tool_calls"] = wire_tcs

                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-turn-{t_idx}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": SERVED_MODEL_NAME,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg_obj,
                                    "finish_reason": "tool_calls" if wire_tcs else "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                        },
                    )
                    return

            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ReplayHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    os.environ["MODEL_PROXY_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["MODEL_PROXY_API_KEY"] = "EMPTY"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["OTEL_SDK_DISABLED"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["LITELLM_TELEMETRY"] = "False"
    os.environ["GEMMA_HELDOUT_REAL_MINUTES"] = "15"
    os.environ["GEMMA_HELDOUT_TOLD_MINUTES"] = "5"
    os.environ["GEMMA_HELDOUT_WIRE_SEED"] = "20261030"

    work_root = Path(f"/tmp/v8_replay_worker_{os.getpid()}")
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    pkg_dir = work_root / "package"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(LOCAL_BASE_PACKAGE_ZIP, "r") as zf:
        zf.extractall(pkg_dir)
    agent_yaml = (pkg_dir / "agent.yaml").read_text(encoding="utf-8")
    (pkg_dir / "agent.yaml").write_text(
        "\n".join(f"model: {SERVED_MODEL_NAME}" if ln.startswith("model:") else ln for ln in agent_yaml.splitlines()) + "\n",
        encoding="utf-8",
    )
    models_registry = _build_cli_model_registry(pkg_dir)
    sub_limits, gen_constraints = build_submission_limits(max_loop_iterations=50)
    adapter_manifest = discover_adapters(pkg_dir)

    specs = [json.loads(ln) for ln in specs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Build quick task JSONL line index per bundle_path
    bundle_task_lines: dict[str, dict[str, str]] = {}
    for sp in specs:
        bp = sp["bundle_path"]
        if bp not in bundle_task_lines:
            tmap: dict[str, str] = {}
            tfile = Path(bp) / "tasks.jsonl"
            for ln in tfile.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    tid = str(d.get("instance_id") or d.get("task_id") or d["id"])
                    tmap[tid] = ln
            bundle_task_lines[bp] = tmap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for idx, sp in enumerate(specs):
            sit_id = sp["situation_id"]
            tid = sp["task_id"]
            bundle_dir = Path(sp["bundle_path"])
            task_line = bundle_task_lines[sp["bundle_path"]].get(tid)
            if not task_line:
                continue

            turns, compactions = parse_atif_turns(Path(sp["trace_path"]))
            if sp["fork_turn"] > len(turns):
                continue

            sit_stage = work_root / "stage" / sit_id
            sit_res = work_root / "res" / sit_id
            sit_tmp = work_root / "tmp" / sit_id
            for d in (sit_stage, sit_res, sit_tmp):
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True, exist_ok=True)
            os.environ["TMPDIR"] = str(sit_tmp)
            tempfile.tempdir = str(sit_tmp)

            tfile = sit_stage / "tasks.jsonl"
            tfile.write_text(task_line + "\n", encoding="utf-8")
            wheels_task = bundle_dir / "wheels" / tid
            wheels_flat = bundle_dir / "wheels"
            resolved_wheels = wheels_task if wheels_task.is_dir() else (wheels_flat if wheels_flat.is_dir() else None)
            os.environ["KAGGLE_SANDBOX_DIR"] = str(bundle_dir / "sandbox")

            cfg = EvalConfig(
                submission_dir=pkg_dir,
                tasks_path=tfile,
                snapshots_dir=bundle_dir / "snapshots",
                results_dir=sit_res,
                models=models_registry,
                limits=sub_limits,
                generation_constraints=gen_constraints,
                adapter_manifest=adapter_manifest,
                image=SANDBOX_IMAGE,
                sandbox="docker",
                concurrency=1,
                timeout_seconds=120,
                max_tool_calls=20,
                max_time_minutes=5,
                max_turns=50,
                display_mode="quiet",
            )
            if resolved_wheels is not None:
                cfg.wheels_dir = resolved_wheels
            if (bundle_dir / "graphs").is_dir():
                cfg.graph_dir = str(bundle_dir / "graphs")
            if (bundle_dir / "embeddings").is_dir():
                cfg.embeddings_dir = str(bundle_dir / "embeddings")
            object.__setattr__(cfg, "evaluation_mode", "repaired-research-v1")
            object.__setattr__(cfg, "evaluation_purpose", "research")
            object.__setattr__(cfg, "evaluation_difference_reason", reason)
            (sit_res / "evaluation-purpose.json").write_text(
                json.dumps(
                    {
                        "evaluation_mode": "repaired-research-v1",
                        "evaluation_purpose": "research",
                        "evaluation_difference_reason": reason,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )

            tasks_loaded = load_tasks(tfile)
            if not tasks_loaded:
                continue
            task_obj = tasks_loaded[0]

            evaluator = Evaluator(cfg)
            ctx = SwegemmaContext(
                docker_manager=evaluator.docker,
                container_id="",
                problem_statement=task_obj.problem_statement,
                hints_text=getattr(task_obj, "hints_text", "") or "",
                task=task_obj,
                repo=task_obj.repo,
                graph_dir=cfg.graph_dir,
                embeddings_dir=cfg.embeddings_dir,
                budget=cfg.budget,
                harness=cfg.harness,
            )

            with state_lock:
                active_state.clear()
                active_state.update(
                    turns=turns,
                    compactions=compactions,
                    turn_idx=0,
                    compaction_idx=0,
                    fork_turn=int(sp["fork_turn"]),
                    context=ctx,
                    captured=None,
                )

            t_sit = time.time()

            async def _drive_one() -> None:
                # Invoke Evaluator.run's bindings + evaluate_task with pre-attached SwegemmaContext
                import swegemma.harness.agent_runner as ar

                await ar.run_agent_sandbox(
                    evaluator.docker,
                    cfg,
                    evaluator._hydrate_task_from_secret(task_obj),
                    bundle_dir / "snapshots" / f"{tid}.tgz",
                    context=ctx,
                )

            try:
                asyncio.run(_drive_one())
            except Exception:
                pass
            finally:
                # Remove any stray container listed in heldout-containers.jsonl
                cfile = sit_res / "heldout-containers.jsonl"
                if cfile.is_file():
                    for cln in cfile.read_text(encoding="utf-8").splitlines():
                        if cln.strip():
                            cd = json.loads(cln)
                            cid = cd.get("container_id") or cd.get("id")
                            if cid:
                                subprocess.run(["docker", "rm", "-f", str(cid)], capture_output=True)
                shutil.rmtree(sit_stage, ignore_errors=True)
                shutil.rmtree(sit_res, ignore_errors=True)
                shutil.rmtree(sit_tmp, ignore_errors=True)

            captured = active_state.get("captured")
            if captured and any(m.get("role") == "tool_responses" for m in captured["messages"]):
                raise RuntimeError("Refusing corrupted role='tool_responses' from ADK gemma4 alias!")
            if captured and len(captured["tools"]) == 9 and captured["prompt_tokens"] <= 30464:
                out_row = {
                    **sp,
                    "prompt_tokens": captured["prompt_tokens"],
                    "tool_calls_used": captured["tool_calls_used"],
                    "llm_calls_used": captured["llm_calls_used"],
                    "pre_fork_patch": captured["pre_fork_patch"],
                    "tmp_tar_b64": captured["tmp_tar_b64"],
                    "prompt": captured["messages"],
                    "tools": captured["tools"],
                    "replay_seconds": round(time.time() - t_sit, 2),
                }
                with out_path.open("a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                print(
                    f"[worker {os.getpid()}] [{idx + 1}/{len(specs)}] OK {sit_id} "
                    f"(fork_turn={sp['fork_turn']}, prompt_toks={captured['prompt_tokens']}, "
                    f"tools={len(captured['tools'])}, pre_patch={len(captured['pre_fork_patch'])}B, "
                    f"{out_row['replay_seconds']}s)",
                    flush=True,
                )
            else:
                reason_str = (
                    "no_capture"
                    if not captured
                    else f"tools={len(captured['tools'])},toks={captured['prompt_tokens']}"
                )
                print(f"[worker {os.getpid()}] [{idx + 1}/{len(specs)}] SKIP {sit_id} ({reason_str})", flush=True)
    finally:
        server.shutdown()
        shutil.rmtree(work_root, ignore_errors=True)
    return 0


def materialize_situations(
    specs_jsonl: Path,
    out_jsonl: Path,
    workers: int,
    offset: int,
    limit: int | None,
) -> dict[str, Any]:
    all_specs = [json.loads(ln) for ln in specs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sliced = all_specs[offset : (offset + limit if limit is not None else None)]

    done_ids: set[str] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["situation_id"])
                except Exception:
                    pass

    todo = [s for s in sliced if s["situation_id"] not in done_ids]
    print(
        f"Materializing {len(todo)} situations (requested={len(sliced)}, already_done={len(done_ids)}, workers={workers})...",
        flush=True,
    )
    if not todo:
        return {"requested": len(sliced), "already_done": len(done_ids), "newly_materialized": 0}

    tmp_dir = out_jsonl.parent / f"_shards_{out_jsonl.stem}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    eff_workers = min(workers, len(todo))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(eff_workers)]
    for i, sp in enumerate(todo):
        shards[i % eff_workers].append(sp)

    procs: list[tuple[subprocess.Popen, Path]] = []
    t0 = time.time()
    try:
        for w_idx, shard in enumerate(shards):
            sp_file = tmp_dir / f"specs_{w_idx}.jsonl"
            out_file = tmp_dir / f"out_{w_idx}.jsonl"
            sp_file.write_text("\n".join(json.dumps(x) for x in shard) + "\n", encoding="utf-8")
            cmd = [
                str(LOCAL_SWEGEMMA_PYTHON),
                "-S",
                "-B",
                str(Path(__file__).resolve()),
                "--action",
                "_shard_worker",
                "--specs-jsonl",
                str(sp_file),
                "--out-jsonl",
                str(out_file),
            ]
            drop_keys = {
                "BASH_ENV", "GEMMA_PREVIOUS_BASH_ENV", "GEMMA_EVALUATION_ADMISSION",
                "GEMMA_EVALUATOR_PROBE", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV",
                "GEMMA_HELDOUT_TEACHER_MODE",
            }
            env = {k: v for k, v in os.environ.items() if k not in drop_keys}
            procs.append((subprocess.Popen(cmd, env=env), out_file))

        for proc, _ in procs:
            proc.wait()

        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        added = 0
        with out_jsonl.open("a", encoding="utf-8") as main_out:
            for _, shard_out in procs:
                if shard_out.is_file():
                    for ln in shard_out.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            main_out.write(ln + "\n")
                            added += 1

        summary = {
            "requested": len(sliced),
            "already_done": len(done_ids),
            "newly_materialized": added,
            "total_available": len(done_ids) + added,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action", choices=("select", "materialize", "_shard_worker"), required=True)
    p.add_argument("--manifest-jsonl", type=Path, default=DEFAULT_MANIFEST_JSONL)
    p.add_argument("--licenses-json", type=Path, default=DEFAULT_LICENSES_JSON)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--specs-jsonl", type=Path, default=None)
    p.add_argument("--out-jsonl", type=Path, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.action == "select":
        select_situation_specs(args.manifest_jsonl, args.licenses_json, args.out_dir)
        return 0
    if args.action == "materialize":
        if not args.specs_jsonl or not args.out_jsonl:
            raise ValueError("--specs-jsonl and --out-jsonl are required for --action materialize")
        materialize_situations(args.specs_jsonl, args.out_jsonl, args.workers, args.offset, args.limit)
        return 0
    if args.action == "_shard_worker":
        assert args.specs_jsonl and args.out_jsonl
        return run_shard_worker(args.specs_jsonl, args.out_jsonl)
    return 1


if __name__ == "__main__":
    sys.exit(main())
