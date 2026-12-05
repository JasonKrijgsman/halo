#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify Halo config parsing, overlap guards, and surgical edit-span collation."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from trl import SFTConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.prepare_gemma_repair_sft import (
    KAGGLE_BLOCKED_NORMS,
    KAGGLE_BLOCKED_REPOS,
    _extract_supervised_spans,
    _normalize_teacher,
    _validate_and_sanitize_split,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments


class _StubTokenizer:
    def __init__(self) -> None:
        self._map = {
            2: "<bos>",
            10: "<|turn>user\nFix bug<turn|>\n<|turn>model\n<|channel>thought\nplan\n<channel|>",
            20: "<|tool_call>call:edit_file{filepath:\"a.py\"}<tool_call|>",
            50: "<|tool_response>",
            30: "response:edit_file{ok:true}<tool_response|>",
            106: "<turn|>",
            99: "plain text without tool call",
        }

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._map.get(i, f"<{i}>") for i in ids)


def _valid_stub_row(row_id: str = "r1", task: str = "pkg_1", repo: str = "org/pkg") -> dict:
    return {
        "id": row_id,
        "task": task,
        "repo": repo,
        "teacher": "api-deepseek-takeover",
        "task_source_kind": "pool",
        "input_ids": [2, 10, 20, 50, 30, 106],
        "labels": [-100, -100, 20, 50, -100, -100],
    }


def test_kaggle_repositories_and_competition_source_are_rejected() -> None:
    tok = _StubTokenizer()
    eos = frozenset({1, 50, 106})

    comp_row = _valid_stub_row()
    comp_row["task_source_kind"] = "competition"
    with pytest.raises(ValueError, match="Kaggle data is forbidden"):
        _validate_and_sanitize_split(
            [comp_row],
            "train",
            tokenizer=tok,
            tool_response_id=50,
            eos_token_ids=eos,
            max_length=16384,
            forbidden_tasks=set(),
            forbidden_repos=set(KAGGLE_BLOCKED_REPOS),
            forbidden_norms=set(KAGGLE_BLOCKED_NORMS),
        )

    fastapi_row = _valid_stub_row(repo="tiangolo/fastapi")
    with pytest.raises(ValueError, match="overlaps a forbidden"):
        _validate_and_sanitize_split(
            [fastapi_row],
            "train",
            tokenizer=tok,
            tool_response_id=50,
            eos_token_ids=eos,
            max_length=16384,
            forbidden_tasks=set(),
            forbidden_repos=set(KAGGLE_BLOCKED_REPOS),
            forbidden_norms=set(KAGGLE_BLOCKED_NORMS),
        )


def test_span_and_teacher_guards_reject_malformed_supervision() -> None:
    with pytest.raises(ValueError, match="disallowed or non-open-weight teacher"):
        _normalize_teacher("openai-gpt5")

    with pytest.raises(ValueError, match="zero supervised tokens"):
        _extract_supervised_spans([2, 10, 20], [-100, -100, -100], "bad_zero")

    with pytest.raises(ValueError, match="position 0 label"):
        _extract_supervised_spans([2, 10, 20], [2, -100, -100], "bad_pos0")

    tok = _StubTokenizer()
    eos = frozenset({1, 50, 106})
    non_edit = _valid_stub_row()
    non_edit["input_ids"] = [2, 10, 99, 50]
    non_edit["labels"] = [-100, -100, 99, 50]
    with pytest.raises(ValueError, match="starts with"):
        _validate_and_sanitize_split(
            [non_edit],
            "train",
            tokenizer=tok,
            tool_response_id=50,
            eos_token_ids=eos,
            max_length=16384,
            forbidden_tasks=set(),
            forbidden_repos=set(),
            forbidden_norms=set(),
        )


@pytest.mark.parametrize(
    "cfg_name",
    [
        "sft-gemma4-26b-a4b-repair-lora.yaml",
        "sft-gemma4-26b-a4b-repair-ep2-expert-lora.yaml",
    ],
)
def test_stage1_halo_configs_parse_cleanly(cfg_name: str) -> None:
    cfg_path = REPO_ROOT / "competition" / "configs" / cfg_name
    assert cfg_path.is_file()
    parser = HaloArgumentParser((ModelArguments, SFTScriptArguments, SFTConfig, ParallelismArguments))
    model_args, script_args, sft_cfg, par_args = parser.parse_yaml_file(str(cfg_path))
    assert model_args.model_name_or_path == "google/gemma-4-26B-A4B-it"
    assert model_args.use_peft is True
    assert model_args.lora_r == 64
    assert model_args.lora_alpha == 128
    assert model_args.use_rslora is True
    assert script_args.moe_balancing == "none"
    assert script_args.train_on_completions_only is True
    assert script_args.assistant_message_template == "<|turn>model\n"
    assert script_args.pad_token == "<pad>"
    assert sft_cfg.max_length == 16384
    assert sft_cfg.packing is False
    assert par_args.expert_parallel_size in (1, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
