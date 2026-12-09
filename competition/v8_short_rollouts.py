#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parallel 3-tool-call short rollout and verification engine for Halo Action Plan v8.

For each materialized situation (edit or early investigation):
  1. Sets up one SWE-bench sandbox container (Container A) at the exact pre-fork working-tree state.
  2. Samples N=8 diverse first replies from the served vLLM model (single batched n=8 prefill,
     thinking_token_budget=1024, enable_thinking=True).
  3. Resets Container A to the exact pre-fork working tree before each branch and runs up to
     max_tool_calls (default: 3; or 20 in --continue-to-end validation mode) real tool calls.
  4. For edit situations (or --continue-to-end): extracts the working-tree unified diff, strips
     protected test/config files, deduplicates distinct non-empty patches across the 8 branches,
     and grades each unique patch in a clean verification container (Container B) via verify_task.
  5. For investigation situations: computes file_hit = 1 if the branch explicitly read or edited
     any file in ref_source_files within its first 3 tool calls, else 0.
  6. Writes raw_rollouts.jsonl with:
     - prompt & tools (uniform schema ready for Halo OfflineGRPO)
     - first_reply (the 1st assistant reply ONLY; tool outputs never sit inside completions)
     - branch_messages (full 3-call assistant+tool trajectory for Halo WhiteCircleScorer view=full)
     - resolved / file_hit / patch_bytes / branch_tool_calls
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import site
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_SWEGEMMA_PYTHON = Path("/root/gemma-agent/venvs/heldout-eval-20261029/bin/python")
LOCAL_SWEGEMMA_SITE = Path("/root/gemma-agent/venvs/heldout-eval-20261029/lib/python3.12/site-packages")
LOCAL_RUNNER_DIR = Path("/root/gemma-agent/analysis/halo-night1-20261206/runner")
LOCAL_BASE_PACKAGE_ZIP = Path("/root/gemma-agent/analysis/halo-night1-20261206/packages/base-26b/submission.zip")
SANDBOX_IMAGE = "swebench-sandbox:gemma-2026-10-03"


def wire_seed(seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest(), 16) % (2**31)


def normalize_rel_filepath(fp: str) -> str:
    s = (fp or "").strip()
    if s.startswith("/workspace/"):
        s = s[len("/workspace/") :]
    return s.lstrip("./")


def normalize_message_for_halo(msg: dict[str, Any]) -> dict[str, Any]:
    """Uniform message struct so HuggingFace datasets/PyArrow loads prompt & completions cleanly
    and gemma4-served-thinking.jinja renders bit-identical tokens."""
    norm_tcs = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {}, ensure_ascii=False)
        norm_tcs.append(
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": args,
                },
            }
        )
    role = str(msg.get("role") or "assistant")
    if role == "tool_responses":
        role = "tool"
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return {
        "role": role,
        "content": str(content or ""),
        "reasoning_content": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        "tool_call_id": str(msg.get("tool_call_id") or ""),
        "name": str(msg.get("name") or ""),
        "tool_calls": norm_tcs,
    }


def choice_message_to_wire(choice_msg: dict[str, Any], turn_tag: str) -> dict[str, Any]:
    """Convert a vLLM /v1/chat/completions choice['message'] into clean OpenAI wire format."""
    raw_tcs = choice_msg.get("tool_calls") or []
    wire_tcs = []
    for idx, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {}, ensure_ascii=False)
        wire_tcs.append(
            {
                "id": str(tc.get("id") or f"call_{turn_tag}_{idx}"),
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": args,
                },
            }
        )
    reasoning = str(choice_msg.get("reasoning_content") or choice_msg.get("reasoning") or "")
    content = choice_msg.get("content")
    out: dict[str, Any] = {
        "role": "assistant",
        "content": content if (content is not None and str(content) != "") else (None if wire_tcs else ""),
    }
    if reasoning:
        out["reasoning_content"] = reasoning
    if wire_tcs:
        out["tool_calls"] = wire_tcs
    return out


# ---------------------------------------------------------------------------
# Shard Worker (runs under LOCAL_SWEGEMMA_PYTHON -S -B)
# ---------------------------------------------------------------------------

def _install_heldout_task_source_if_present(docker: Any, container_id: str, bundle_dir: Path, task_id: str, repo: str, scratch_dir: Path) -> None:
    modules_file = bundle_dir / "modules.json"
    payload = LOCAL_RUNNER_DIR / "runtime" / "heldout_task_source.py"
    if not modules_file.is_file() or not payload.is_file():
        return
    table = json.loads(modules_file.read_text(encoding="utf-8"))
    entry = table.get(task_id)
    if not entry or not entry.get("module"):
        return
    cfg_file = scratch_dir / "_heldout_task_modules.json"
    cfg_file.write_text(
        json.dumps(
            {
                "variant": "heldout-modules-json-v1",
                "instance_id": task_id,
                "modules": str(modules_file),
                "repo_modules": {repo: entry["module"]},
            }
        ),
        encoding="utf-8",
    )
    docker.copy_to(container_id, payload, "/tmp/_gemma_task_source_install.py")
    docker.copy_to(container_id, cfg_file, "/tmp/_gemma_heldout_task_modules.json")
    docker.exec(
        container_id,
        f"python3 -S /tmp/_gemma_task_source_install.py /workspace {shlex.quote(repo)} /tmp/_gemma_heldout_task_modules.json && rm -f /tmp/_gemma_heldout_task_modules.json",
    )


def _reset_container_to_fork_state(
    docker: Any,
    container_id: str,
    pre_fork_patch: str,
    tmp_tar_b64: str,
    scratch_dir: Path,
) -> None:
    docker.exec(
        container_id,
        "cd /workspace && (git checkout -f _swegemma_baseline 2>/dev/null || git reset --hard HEAD) && git clean -fdx",
    )
    docker.exec(
        container_id,
        "python3 -c \"import os, shutil; [shutil.rmtree('/tmp/'+n, ignore_errors=True) if os.path.isdir('/tmp/'+n) else os.unlink('/tmp/'+n) "
        "for n in os.listdir('/tmp') if not n.startswith(('_gemma_','_swegemma_'))]\"",
    )
    if pre_fork_patch and pre_fork_patch.strip():
        patch_file = scratch_dir / "_pre_fork.patch"
        patch_file.write_text(
            pre_fork_patch if pre_fork_patch.endswith("\n") else pre_fork_patch + "\n",
            encoding="utf-8",
        )
        docker.copy_to(container_id, patch_file, "/tmp/_v8_pre_fork.patch")
        res = docker.exec(
            container_id,
            "cd /workspace && (git apply --binary --whitespace=nowarn /tmp/_v8_pre_fork.patch || patch -p1 --batch --forward < /tmp/_v8_pre_fork.patch) && rm -f /tmp/_v8_pre_fork.patch",
        )
        if res.exit_code != 0:
            raise RuntimeError(f"Failed applying pre_fork_patch: {res.stderr or res.stdout}")
    if tmp_tar_b64 and tmp_tar_b64.strip():
        b64_file = scratch_dir / "_tmp_tar.b64"
        b64_file.write_text(tmp_tar_b64, encoding="utf-8")
        docker.copy_to(container_id, b64_file, "/tmp/_v8_tmp.b64")
        docker.exec(
            container_id,
            "python3 -c \"import base64, io, os, tarfile; raw=base64.b64decode(open('/tmp/_v8_tmp.b64').read()); "
            "os.unlink('/tmp/_v8_tmp.b64'); tf=tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz'); tf.extractall('/tmp'); tf.close()\"",
        )


def run_rollout_shard_worker(args: argparse.Namespace) -> int:
    site.addsitedir(str(LOCAL_SWEGEMMA_SITE))
    import httpx
    from adk_submission import ModelRegistry
    from swegemma.budget import EvaluationBudget, HarnessLimits
    from swegemma.config import EvalConfig
    from swegemma.context import SwegemmaContext
    from swegemma.evaluate import Evaluator
    from swegemma.harness.container_setup import (
        extract_snapshot,
        install_editable_package,
        install_test_dependencies,
        setup_baseline_commit,
        setup_container_wheels,
        setup_git_exclude,
        setup_workspace_test_config,
    )
    from swegemma.harness.verification import strip_protected_files_from_patch, verify_task
    from swegemma.models import extract_test_files_from_patch, load_tasks
    from swegemma.sandbox import ContainerConfig, ContainerManager, sandbox_start, sandbox_stop

    situations = [json.loads(ln) for ln in args.situations_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
    base_url = args.base_url.rstrip("/")
    tokenize_url = base_url.removesuffix("/v1") + "/tokenize"
    chat_url = base_url + "/chat/completions"

    bundle_task_lines: dict[str, dict[str, str]] = {}
    for sit in situations:
        bp = sit["bundle_path"]
        if bp not in bundle_task_lines:
            tmap: dict[str, str] = {}
            for ln in (Path(bp) / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    tid = str(d.get("instance_id") or d.get("task_id") or d["id"])
                    tmap[tid] = ln
            bundle_task_lines[bp] = tmap

    work_root = Path(f"/tmp/v8_rollout_worker_{os.getpid()}")
    work_root.mkdir(parents=True, exist_ok=True)
    docker = ContainerManager(ContainerConfig(image=SANDBOX_IMAGE, timeout_seconds=90))

    async def call_tokenize(client: httpx.AsyncClient, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
        try:
            resp = await client.post(
                tokenize_url,
                json={"model": args.model, "messages": messages, "tools": tools, "add_generation_prompt": True},
                timeout=30.0,
            )
            if resp.status_code == 200:
                return int(resp.json().get("count") or 8192)
        except Exception:
            pass
        return max(1024, len(json.dumps(messages)) // 3)

    async def call_chat(
        client: httpx.AsyncClient,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        n: int,
        temperature: float,
        seed_val: int,
    ) -> list[dict[str, Any]]:
        ptoks = await call_tokenize(client, messages, tools)
        avail = 32768 - ptoks
        if avail < 256:
            return []
        max_out = min(4096, avail)
        payload = {
            "model": args.model,
            "messages": messages,
            "tools": tools,
            "n": n,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_out,
            "seed": seed_val,
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_token_budget": args.thinking_budget,
        }
        for attempt in range(3):
            try:
                resp = await client.post(chat_url, json=payload, timeout=240.0)
                if resp.status_code == 200:
                    choices = sorted(resp.json().get("choices") or [], key=lambda c: int(c.get("index") or 0))
                    return [c.get("message") or {} for c in choices]
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))
        return []

    async def process_situation(client: httpx.AsyncClient, idx: int, sit: dict[str, Any]) -> None:
        t0 = time.time()
        sit_id = sit["situation_id"]
        tid = sit["task_id"]
        kind = sit.get("kind", "edit")
        bundle_dir = Path(sit["bundle_path"])
        task_line = bundle_task_lines[sit["bundle_path"]].get(tid)
        if not task_line:
            return

        sit_dir = work_root / sit_id
        sit_tmp = sit_dir / "tmp"
        sit_res = sit_dir / "res"
        for d in (sit_dir, sit_tmp, sit_res):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(sit_tmp)
        tempfile.tempdir = str(sit_tmp)
        os.environ["KAGGLE_SANDBOX_DIR"] = str(bundle_dir / "sandbox")

        tfile = sit_dir / "tasks.jsonl"
        tfile.write_text(task_line + "\n", encoding="utf-8")
        wheels_task = bundle_dir / "wheels" / tid
        wheels_flat = bundle_dir / "wheels"
        resolved_wheels = wheels_task if wheels_task.is_dir() else (wheels_flat if wheels_flat.is_dir() else None)

        cfg = EvalConfig(
            tasks_path=tfile,
            snapshots_dir=bundle_dir / "snapshots",
            results_dir=sit_res,
            submission_dir=sit_dir,
            models=ModelRegistry(),
            image=SANDBOX_IMAGE,
            sandbox="docker",
            wheels_dir=resolved_wheels,
            graph_dir=str(bundle_dir / "graphs") if (bundle_dir / "graphs").is_dir() else "data/graphs",
            embeddings_dir=str(bundle_dir / "embeddings") if (bundle_dir / "embeddings").is_dir() else "data/embeddings",
            timeout_seconds=90,
            verification_timeout_seconds=180,
            max_tool_calls=20,
            max_time_minutes=5,
            max_turns=50,
            display_mode="quiet",
        )
        evaluator = Evaluator(cfg)
        raw_tasks = load_tasks(tfile)
        if not raw_tasks:
            shutil.rmtree(sit_dir, ignore_errors=True)
            return
        task_obj = evaluator._hydrate_task_from_secret(raw_tasks[0])
        snapshot_path = bundle_dir / "snapshots" / f"{tid}.tgz"
        target_test_files = (
            list(task_obj.test_files)
            if task_obj.test_files
            else extract_test_files_from_patch(task_obj.test_patch)
        )
        ref_set = set(sit.get("ref_source_files") or [])

        container_id = await sandbox_start(docker)
        try:
            # 1. Sample N first replies in ONE batched request while setting up Container A concurrently!
            async def _setup_container_a() -> None:
                await asyncio.to_thread(setup_container_wheels, docker, container_id, cfg)
                await asyncio.to_thread(extract_snapshot, docker, container_id, snapshot_path)
                await asyncio.to_thread(setup_git_exclude, docker, container_id)
                await asyncio.to_thread(install_editable_package, docker, container_id)
                await asyncio.to_thread(install_test_dependencies, docker, container_id, task_obj.repo, config=cfg)
                await asyncio.to_thread(setup_workspace_test_config, docker, container_id, repo=task_obj.repo)
                await asyncio.to_thread(
                    _install_heldout_task_source_if_present,
                    docker,
                    container_id,
                    bundle_dir,
                    tid,
                    task_obj.repo,
                    sit_dir,
                )
                await asyncio.to_thread(setup_baseline_commit, docker, container_id, "baseline")

            first_choices, _ = await asyncio.gather(
                call_chat(
                    client,
                    sit["prompt"],
                    sit["tools"],
                    n=args.num_branches,
                    temperature=args.first_turn_temperature,
                    seed_val=wire_seed(args.seed, sit_id),
                ),
                _setup_container_a(),
            )
            if len(first_choices) < args.num_branches:
                print(f"[worker {os.getpid()}] SKIP {sit_id}: got {len(first_choices)}/{args.num_branches} choices", flush=True)
                return

            prior_calls_used = int(sit.get("tool_calls_used") or 0)
            rem_budget = max(0, 20 - prior_calls_used)
            if rem_budget <= 0:
                print(f"[worker {os.getpid()}] SKIP {sit_id}: prior tool_calls_used={prior_calls_used} >= 20", flush=True)
                return
            max_branch_calls = rem_budget if args.continue_to_end else min(args.max_branch_tool_calls, rem_budget)
            branches_data: list[dict[str, Any]] = []

            for b_idx, choice0 in enumerate(first_choices):
                await asyncio.to_thread(
                    _reset_container_to_fork_state,
                    docker,
                    container_id,
                    sit.get("pre_fork_patch") or "",
                    sit.get("tmp_tar_b64") or "",
                    sit_dir,
                )
                ctx = SwegemmaContext(
                    docker_manager=docker,
                    container_id=container_id,
                    problem_statement=task_obj.problem_statement,
                    hints_text=getattr(task_obj, "hints_text", "") or "",
                    task=task_obj,
                    repo=task_obj.repo,
                    graph_dir=cfg.graph_dir,
                    embeddings_dir=cfg.embeddings_dir,
                    budget=EvaluationBudget(time_minutes=5, tool_calls=20, turns=50),
                    harness=HarnessLimits(
                        command_timeout_seconds=60,
                        max_stdout_chars=cfg.harness.max_stdout_chars,
                        max_file_lines=cfg.harness.max_file_lines,
                        max_file_chars=cfg.harness.max_file_chars,
                        verification_timeout_seconds=180,
                    ),
                )
                ctx.tool_calls_used = int(sit.get("tool_calls_used") or 0)
                ctx.llm_calls_used = int(sit.get("llm_calls_used") or 0)
                ctx.start_agent_session()
                tools_map = ctx.create_tools()

                first_wire = choice_message_to_wire(choice0, f"b{b_idx}_c0")
                branch_msgs: list[dict[str, Any]] = []
                touched_first3: set[str] = set()
                calls_executed = 0
                cur_reply = first_wire

                while True:
                    branch_msgs.append(cur_reply)
                    ctx.record_llm_call()
                    tcs = cur_reply.get("tool_calls") or []
                    if not tcs:
                        break

                    for tc in tcs:
                        fn = tc["function"]
                        fn_name = fn["name"]
                        try:
                            fn_args = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                            if not isinstance(fn_args, dict):
                                fn_args = {}
                        except ValueError:
                            fn_args = {}

                        is_free_call = fn_name in ("submit_patch", "get_status")
                        if not is_free_call and calls_executed >= max_branch_calls:
                            break

                        if fn_name in ("read_file", "edit_file", "write_file") and calls_executed < 3:
                            fp = normalize_rel_filepath(str(fn_args.get("filepath") or ""))
                            if fp:
                                touched_first3.add(fp)

                        tool_fn = tools_map.get(fn_name)
                        if tool_fn is None:
                            resp_dict = {"status": "error", "error_type": "UnknownTool", "error": f"Unknown tool: {fn_name}"}
                        else:
                            try:
                                resp_dict = await asyncio.to_thread(tool_fn, **fn_args)
                            except Exception as exc:
                                resp_dict = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}

                        if not is_free_call:
                            calls_executed += 1

                        branch_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": fn_name,
                                "content": json.dumps(resp_dict, ensure_ascii=False),
                            }
                        )

                    if ctx.patch_submitted or calls_executed >= max_branch_calls:
                        break

                    next_choices = await call_chat(
                        client,
                        list(sit["prompt"]) + branch_msgs,
                        sit["tools"],
                        n=1,
                        temperature=args.continuation_temperature,
                        seed_val=wire_seed(args.seed, f"{sit_id}:b{b_idx}:c{calls_executed}"),
                    )
                    if not next_choices:
                        break
                    cur_reply = choice_message_to_wire(next_choices[0], f"b{b_idx}_c{calls_executed}")

                ctx.stop_agent_session()

                # Also check modified files in /workspace for file_hit (if calls_executed <= 3)
                if calls_executed <= 3:
                    mod_res = await asyncio.to_thread(
                        docker.exec,
                        container_id,
                        "cd /workspace && (git diff --name-only _swegemma_baseline 2>/dev/null; git ls-files --others --exclude-standard 2>/dev/null) || true",
                    )
                    for ln in (mod_res.stdout or "").splitlines():
                        fp = normalize_rel_filepath(ln)
                        if fp:
                            touched_first3.add(fp)

                # Extract patch identically to swegemma agent_runner
                raw_patch = (ctx.submitted_patch if ctx.patch_submitted else "") or ""
                if not ctx.patch_submitted:
                    await asyncio.to_thread(docker.exec, container_id, "cd /workspace && git add -N .")
                    diff_res = await asyncio.to_thread(
                        docker.exec,
                        container_id,
                        "cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)",
                    )
                    raw_patch = diff_res.stdout or ""
                eff_patch = (
                    strip_protected_files_from_patch(raw_patch, extra_protected_paths=target_test_files)
                    if raw_patch.strip()
                    else ""
                )

                branches_data.append(
                    {
                        "branch_index": b_idx,
                        "first_reply": normalize_message_for_halo(first_wire),
                        "branch_messages": [normalize_message_for_halo(m) for m in branch_msgs],
                        "branch_tool_calls": calls_executed,
                        "patch_submitted": bool(ctx.patch_submitted),
                        "effective_patch": eff_patch,
                        "patch_bytes": len(eff_patch),
                        "touched_files_first3": sorted(touched_first3),
                        "file_hit": bool(touched_first3 & ref_set) if ref_set else False,
                    }
                )
        finally:
            await sandbox_stop(docker, container_id)

        # 2. Grade distinct non-empty patches via unmodified verify_task (Container B) when needed!
        need_test_grading = (kind == "edit") or args.continue_to_end
        patch_verdicts: dict[str, tuple[bool, int, str | None]] = {"": (False, -1, "empty_patch")}
        if need_test_grading:
            unique_patches: dict[str, str] = {}
            for bd in branches_data:
                ep = bd["effective_patch"]
                if ep.strip():
                    ph = hashlib.sha256(ep.encode("utf-8")).hexdigest()
                    unique_patches[ph] = ep

            async def _grade_patch(ph: str, patch_text: str) -> None:
                vres = await verify_task(
                    docker,
                    cfg,
                    task_obj,
                    snapshot_path,
                    agent_patch=patch_text,
                    start_time=time.perf_counter(),
                )
                patch_verdicts[ph] = (bool(vres.resolved), int(vres.test_exit_code), vres.error)

            # Grade unique patches concurrently (up to 4 at once per worker)
            sem_v = asyncio.Semaphore(4)

            async def _guarded_grade(ph: str, pt: str) -> None:
                async with sem_v:
                    await _grade_patch(ph, pt)

            await asyncio.gather(*(_guarded_grade(ph, pt) for ph, pt in unique_patches.items()))

        for bd in branches_data:
            ep = bd.pop("effective_patch")
            if not need_test_grading:
                bd["resolved"] = False
                bd["test_exit_code"] = None
                bd["grade_error"] = None
            elif not ep.strip():
                bd["resolved"] = False
                bd["test_exit_code"] = -1
                bd["grade_error"] = "empty_patch"
            else:
                ph = hashlib.sha256(ep.encode("utf-8")).hexdigest()
                res_ok, t_rc, g_err = patch_verdicts.get(ph, (False, -1, "missing_verdict"))
                bd["resolved"] = res_ok
                bd["test_exit_code"] = t_rc
                bd["grade_error"] = str(g_err)[:300] if g_err else None
                bd["patch_sha256"] = ph[:16]

        shutil.rmtree(sit_dir, ignore_errors=True)

        pass_cnt = sum(1 for bd in branches_data if bd["resolved"])
        hit_cnt = sum(1 for bd in branches_data if bd["file_hit"])
        out_record = {
            "situation_id": sit_id,
            "kind": kind,
            "split": sit.get("split", "train"),
            "task_id": tid,
            "repo": sit["repo"],
            "fork_kind": sit["fork_kind"],
            "fork_turn": sit["fork_turn"],
            "served_model": args.model,
            "seed": args.seed,
            "prompt_tokens": sit["prompt_tokens"],
            "ref_source_files": sit.get("ref_source_files") or [],
            "prompt": [normalize_message_for_halo(m) for m in sit["prompt"]],
            "tools": json.dumps(sit["tools"], ensure_ascii=False),
            "branches": branches_data,
            "pass_count": pass_cnt,
            "file_hit_count": hit_cnt,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        with args.out_jsonl.open("a", encoding="utf-8") as out_f:
            out_f.write(json.dumps(out_record, ensure_ascii=True) + "\n")
        print(
            f"[worker {os.getpid()}] [{idx + 1}/{len(situations)}] {sit_id}: "
            f"passes={pass_cnt}/{len(branches_data)}, file_hits={hit_cnt}/{len(branches_data)} ({out_record['elapsed_seconds']}s)",
            flush=True,
        )

    async def driver() -> None:
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
        async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
            for i, sit in enumerate(situations):
                await process_situation(client, i, sit)

    try:
        asyncio.run(driver())
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def run_coordinator(args: argparse.Namespace) -> int:
    all_sits = [json.loads(ln) for ln in args.situations_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
    sliced = all_sits[args.offset : (args.offset + args.limit if args.limit is not None else None)]

    done_ids: set[str] = set()
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["situation_id"])
                except Exception:
                    pass

    todo = [s for s in sliced if s["situation_id"] not in done_ids]
    print(
        f"Running 3-call short rollouts on {len(todo)} situations "
        f"(requested={len(sliced)}, already_done={len(done_ids)}, model={args.model}, branches={args.num_branches}, workers={args.workers})...",
        flush=True,
    )
    if not todo:
        return 0

    tmp_dir = Path(f"/tmp/v8_rollout_shards_{os.getpid()}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    eff_workers = min(args.workers, len(todo))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(eff_workers)]
    for i, s in enumerate(todo):
        shards[i % eff_workers].append(s)

    procs: list[tuple[subprocess.Popen, Path]] = []
    merged_shards = False
    t0 = time.time()

    def _merge_available_shards() -> int:
        nonlocal merged_shards
        if merged_shards:
            return 0
        merged_shards = True
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing = set(done_ids)
        if args.out_jsonl.is_file():
            for ln in args.out_jsonl.read_text(encoding="utf-8").split("\n"):
                if ln.strip():
                    try:
                        existing.add(json.loads(ln)["situation_id"])
                    except Exception:
                        pass
        newly = 0
        with args.out_jsonl.open("a", encoding="utf-8") as main_out:
            for _, out_p in procs:
                if out_p.is_file():
                    for ln in out_p.read_text(encoding="utf-8").split("\n"):
                        if ln.strip():
                            try:
                                sid = json.loads(ln)["situation_id"]
                            except Exception:
                                continue
                            if sid not in existing:
                                main_out.write(ln + "\n")
                                existing.add(sid)
                                newly += 1
        return newly

    try:
        for w_idx, shard in enumerate(shards):
            in_p = tmp_dir / f"in_{w_idx}.jsonl"
            out_p = tmp_dir / f"out_{w_idx}.jsonl"
            in_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in shard) + "\n", encoding="utf-8")
            cmd = [
                str(LOCAL_SWEGEMMA_PYTHON),
                "-S",
                "-B",
                str(Path(__file__).resolve()),
                "--_worker",
                "--situations-jsonl",
                str(in_p),
                "--out-jsonl",
                str(out_p),
                "--base-url",
                args.base_url,
                "--model",
                args.model,
                "--seed",
                str(args.seed),
                "--num-branches",
                str(args.num_branches),
                "--max-branch-tool-calls",
                str(args.max_branch_tool_calls),
                "--first-turn-temperature",
                str(args.first_turn_temperature),
                "--continuation-temperature",
                str(args.continuation_temperature),
                "--thinking-budget",
                str(args.thinking_budget),
            ]
            if args.continue_to_end:
                cmd.append("--continue-to-end")
            procs.append((subprocess.Popen(cmd), out_p))

        for proc, _ in procs:
            proc.wait()

        added = _merge_available_shards()

        all_out = [json.loads(ln) for ln in args.out_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
        tot_branches = sum(len(r["branches"]) for r in all_out)
        tot_passes = sum(r["pass_count"] for r in all_out)
        tot_hits = sum(r["file_hit_count"] for r in all_out)
        non_degen_pass = sum(1 for r in all_out if 0 < r["pass_count"] < len(r["branches"]))
        non_degen_hit = sum(1 for r in all_out if 0 < r["file_hit_count"] < len(r["branches"]))

        summary = {
            "model": args.model,
            "seed": args.seed,
            "situations_total": len(all_out),
            "newly_added": added,
            "branches_total": tot_branches,
            "passes_total": tot_passes,
            "branch_pass_rate_pct": round(100.0 * tot_passes / max(1, tot_branches), 2),
            "file_hits_total": tot_hits,
            "branch_file_hit_rate_pct": round(100.0 * tot_hits / max(1, tot_branches), 2),
            "non_degenerate_pass_groups": non_degen_pass,
            "non_degenerate_file_hit_groups": non_degen_hit,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        if args.continue_to_end:
            hit_pass = sum(1 for r in all_out for b in r["branches"] if b["file_hit"] and b["resolved"])
            hit_tot = sum(1 for r in all_out for b in r["branches"] if b["file_hit"])
            miss_pass = sum(1 for r in all_out for b in r["branches"] if (not b["file_hit"]) and b["resolved"])
            miss_tot = sum(1 for r in all_out for b in r["branches"] if not b["file_hit"])
            summary["investigation_continuation_validation"] = {
                "file_hit_branches": hit_tot,
                "file_hit_passes": hit_pass,
                "pass_rate_given_hit_pct": round(100.0 * hit_pass / max(1, hit_tot), 2),
                "file_miss_branches": miss_tot,
                "file_miss_passes": miss_pass,
                "pass_rate_given_miss_pct": round(100.0 * miss_pass / max(1, miss_tot), 2),
            }
        sum_path = args.out_jsonl.with_suffix(".summary.json")
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if len(all_out) >= max(1, int(0.95 * len(sliced))) else 1
    finally:
        for proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in procs:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        try:
            _merge_available_shards()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--situations-jsonl", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument("--num-branches", type=int, default=8)
    p.add_argument("--max-branch-tool-calls", type=int, default=3)
    p.add_argument("--first-turn-temperature", type=float, default=0.8)
    p.add_argument("--continuation-temperature", type=float, default=0.2)
    p.add_argument("--thinking-budget", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--continue-to-end", action="store_true", help="Continue up to 20 tool calls and grade pass rate (for 100-branch investigation validation).")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args._worker:
        return run_rollout_shard_worker(args)
    return run_coordinator(args)


if __name__ == "__main__":
    sys.exit(main())
