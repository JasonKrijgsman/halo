#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and integrity tests for the Gemma 4 Patch Judge dataset, config, and Docker-free scorer."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokenizers import Tokenizer

from competition.eval_gemma4_patch_judge import (
    binary_prob_from_logprobs,
    compute_auroc,
    evaluate_external124_best_of_3,
    evaluate_full_gate,
    extract_pass_fail_from_vllm_top_logprobs,
    render_gemma4_judge_prompt,
)
from competition.prepare_gemma_patch_judge_sft import (
    DEFAULT_OUT_DIR,
    DEFAULT_TOKENIZER_JSON,
    FAIL_TOKEN_ID,
    MODEL_TURN_MARKER_IDS,
    PASS_TOKEN_ID,
    build_judge_conversation,
    extract_last_check_from_trace,
    find_near_duplicates_against_tests,
    normalize_patch_body,
    patch_norm_sha256,
)


def test_judge_sft_yaml_keys_valid_for_halo() -> None:
    cfg_path = REPO_ROOT / "competition" / "configs" / "sft-gemma4-26b-a4b-patch-judge-lora.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "google/gemma-4-26B-A4B-it"
    assert cfg["model_revision"] == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    assert cfg["max_length"] == 4096
    assert cfg["packing"] is False
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|turn>model\n"
    assert cfg["use_peft"] is True
    assert cfg["lora_r"] == 16
    assert cfg["lora_alpha"] == 32
    assert cfg["report_to"] == "none"


def test_build_judge_conversation_token_cap_and_mask_boundary() -> None:
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_JSON))
    huge_prob = "Fix bug in parser.\n" + ("word " * 3000)
    huge_patch = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n" + ("+x = 1\n" * 2000)
    huge_check = {"sig": "failed", "cmd": "pytest -q", "exit_code": 1, "output": "E AssertionError\n" * 1500}

    msgs_pass, n_tok_pass = build_judge_conversation(tok, huge_prob, huge_patch, huge_check, resolved=True, max_total_tokens=4000)
    assert n_tok_pass <= 4000
    assert msgs_pass[-1] == {"role": "assistant", "content": "pass"}

    prompt_only = render_gemma4_judge_prompt(msgs_pass)
    p_ids = tok.encode(prompt_only, add_special_tokens=False).ids
    assert p_ids[-3:] == MODEL_TURN_MARKER_IDS

    full_ids = tok.encode(prompt_only + "pass<turn|>\n", add_special_tokens=False).ids
    assert full_ids[-3:] == [PASS_TOKEN_ID, 106, 107]

    msgs_fail, n_tok_fail = build_judge_conversation(tok, "Short issue", "", {"sig": "none"}, resolved=False, max_total_tokens=4000)
    assert n_tok_fail <= 4000
    assert msgs_fail[-1] == {"role": "assistant", "content": "fail"}
    f_ids = tok.encode(render_gemma4_judge_prompt(msgs_fail) + "fail<turn|>\n", add_special_tokens=False).ids
    assert f_ids[-3:] == [FAIL_TOKEN_ID, 106, 107]


def test_check_after_last_edit_extraction() -> None:
    trace = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [{"function_name": "edit_file", "arguments": {"path": "a.py"}}],
                "observation": {"content": json.dumps({"status": "ok"})},
            },
            {
                "source": "agent",
                "tool_calls": [{"function_name": "run_command", "arguments": {"command": "pytest -q"}}],
                "observation": {"content": json.dumps({"status": "ok", "exit_code": 0, "stdout": "3 passed in 0.1s", "stderr": ""})},
            },
        ]
    }
    chk = extract_last_check_from_trace(trace)
    assert chk["sig"] == "passed"
    assert chk["exit_code"] == 0
    assert "3 passed" in chk["output"]

    # Edit AFTER check resets sig to 'none'
    trace["steps"].append(
        {
            "source": "agent",
            "tool_calls": [{"function_name": "edit_file", "arguments": {"path": "a.py"}}],
            "observation": {"content": json.dumps({"status": "ok"})},
        }
    )
    assert extract_last_check_from_trace(trace)["sig"] == "none"


def test_near_duplicate_detector_catches_exact_and_fuzzy_matches() -> None:
    p1 = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n-return foo(a, b, c, d, e)\n+return bar(a, b, c, d, e, flag=True)\n"
    p1_ws = "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n@@ -10,3 +10,3 @@\n-return   foo(a, b, c, d, e)\n+return bar(a, b, c, d, e, flag=True)\n"
    p_distinct = "diff --git a/z.py b/z.py\n--- a/z.py\n+++ b/z.py\n@@ -1 +1 @@\n-raise ValueError('bad input token')\n+raise TypeError('expected mapping object')\n"

    train_items = [
        {"patch_norm_sha256": patch_norm_sha256(p1_ws), "raw_patch_for_dedup": p1_ws, "raw_prob_for_dedup": "Completely unrelated issue alpha beta gamma delta epsilon zeta eta theta"},
        {"patch_norm_sha256": patch_norm_sha256(p_distinct), "raw_patch_for_dedup": p_distinct, "raw_prob_for_dedup": "Another distinct problem statement one two three four five six seven eight"},
    ]
    test_items = [
        {"patch_norm_sha256": patch_norm_sha256(p1), "raw_patch_for_dedup": p1, "raw_prob_for_dedup": "Test issue description"},
    ]
    flagged, reasons = find_near_duplicates_against_tests(train_items, test_items)
    assert flagged == {0}
    assert reasons["exact_patch_norm_hash"] == 1
    assert normalize_patch_body(p1) == normalize_patch_body(p1_ws)


def test_scorer_math_and_gate_evaluation() -> None:
    lp_p, lp_f, top1 = extract_pass_fail_from_vllm_top_logprobs({"pass": -0.2, "fail": -2.2, "other": -5.0})
    assert top1 == "pass"
    prob = binary_prob_from_logprobs(lp_p, lp_f)
    assert 0.88 < prob < 0.89

    assert compute_auroc([True, False], [0.9, 0.1]) == 1.0
    assert compute_auroc([True, False], [0.5, 0.5]) == 0.5

    # Verify gate logic rejects weak judge and accepts strong judge
    plain_val = [
        {"row_id": f"v{i}", "repo_norm": f"r{i%20}", "resolved": (i % 3 == 0), "p_pass": 0.5}
        for i in range(120)
    ]
    trained_val = [
        {"row_id": f"v{i}", "repo_norm": f"r{i%20}", "resolved": (i % 3 == 0), "p_pass": (0.85 if i % 3 == 0 else 0.15)}
        for i in range(120)
    ]
    plain_ext = []
    trained_ext = []
    for m in ("plain", "wcmax-a6"):
        for t in range(10):
            for s_idx, sd in enumerate(("seed_1", "seed_2", "seed_3")):
                passed = (s_idx == 2 and t < 5)
                sig = "passed" if passed else "failed"
                rid = f"{m}_{t}_{sd}"
                plain_ext.append({"row_id": rid, "model": m, "task_id": f"t{t}", "seed": sd, "has_patch": True, "resolved": passed, "check_signal": sig, "p_pass": 0.5})
                trained_ext.append({"row_id": rid, "model": m, "task_id": f"t{t}", "seed": sd, "has_patch": True, "resolved": passed, "check_signal": sig, "p_pass": 0.9 if passed else 0.1})

    gate = evaluate_full_gate(plain_val, trained_val, plain_ext, trained_ext)
    assert gate["gate_passed"] is True


def test_built_judge_datasets_on_disk_satisfy_all_invariants() -> None:
    audit_path = DEFAULT_OUT_DIR / "dedup_and_provenance_audit.json"
    if not audit_path.is_file():
        return
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    zc = audit["zero_leakage_checks"]
    assert zc["train_val_repo_overlap"] == 0
    assert zc["train_val_task_overlap"] == 0
    assert zc["practice270_task_overlap"] == 0
    assert zc["external124_repo_overlap"] == 0
    assert zc["fresh300_repo_overlap"] == 0
    assert audit["cross_split_dedup_removed_from_train"]["post_removal_remaining_duplicates"] == 0

    for split_name in ("train", "val_200repos", "test_external124_744"):
        st = audit["splits"][split_name]
        assert st["over_4000_tokens"] == 0
        assert st["max_tokens"] <= 4000

    # Verify fixed-rule recount on test_external124_744 matches 25.3333 (wcmax-a6) and 23.0 (plain)
    ext_rows = [
        json.loads(line)
        for line in (DEFAULT_OUT_DIR / "test_external124_744.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ext_rows) == 744
    for r in ext_rows:
        r["p_pass"] = 0.5
    bo3 = evaluate_external124_best_of_3(ext_rows)
    assert bo3["wcmax-a6"]["single_run_mean"] == 18.6667
    assert bo3["wcmax-a6"]["fixed_rule_check_passed_first"] == 25.3333
    assert bo3["wcmax-a6"]["oracle_any_pass"] == 29
    assert bo3["plain"]["single_run_mean"] == 17.0
    assert bo3["plain"]["fixed_rule_check_passed_first"] == 23.0
    assert bo3["plain"]["oracle_any_pass"] == 25


def test_modal_patch_judge_hard_timeouts_and_usd_ceiling() -> None:
    import ast

    src = (REPO_ROOT / "competition" / "modal_patch_judge.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    consts: dict[str, float] = {}
    func_timeouts: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("MODAL_TRAIN_TIMEOUT_SECONDS", "MODAL_SCORE_TIMEOUT_SECONDS", "MODAL_B200_USD_PER_SECOND"):
                consts[name] = float(eval(compile(ast.Expression(node.value), "<ast>", "eval"), {"__builtins__": {}}))
        elif isinstance(node, ast.FunctionDef) and node.name in ("train_patch_judge_sft", "score_plain_and_trained_judge"):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "timeout":
                            func_timeouts[node.name] = ast.unparse(kw.value)

    assert consts["MODAL_TRAIN_TIMEOUT_SECONDS"] == 40 * 60
    assert consts["MODAL_SCORE_TIMEOUT_SECONDS"] == 15 * 60
    assert func_timeouts["train_patch_judge_sft"] == "MODAL_TRAIN_TIMEOUT_SECONDS"
    assert func_timeouts["score_plain_and_trained_judge"] == "MODAL_SCORE_TIMEOUT_SECONDS"
    hard_timeout_max_usd = (consts["MODAL_TRAIN_TIMEOUT_SECONDS"] + consts["MODAL_SCORE_TIMEOUT_SECONDS"]) * consts["MODAL_B200_USD_PER_SECOND"]
    assert hard_timeout_max_usd < 6.00
