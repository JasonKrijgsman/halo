#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export and verify surgical edit-span SFT datasets for Gemma 4 26B-A4B in Halo."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from transformers import AutoConfig, AutoTokenizer

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    load_preprocessed_metadata,
    verify_preprocessed_dataset,
)
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_setup import record_special_token_id

KAGGLE_BLOCKED_REPOS = frozenset(
    {
        "encode/httpx",
        "fastapi/fastapi",
        "psf/requests",
        "textualize/rich",
    }
)
KAGGLE_BLOCKED_NORMS = frozenset({"httpx", "fastapi", "requests", "rich"})
PERMITTED_TEACHER_PREFIXES = ("api-deepseek", "deepseek", "api-mistral", "glm", "gemma")
REQUIRED_EDIT_PREFIX = "<|tool_call>call:edit_file{"
GEMMA4_TOOL_RESPONSE_TOKEN = "<|tool_response>"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _norm_repo(repo: str) -> str:
    tail = repo.strip().lower().split("/")[-1]
    return "".join(ch for ch in tail if ch.isalnum())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"Input JSONL {path} contains zero rows.")
    return rows


def _load_forbidden_index(paths: list[Path]) -> tuple[set[str], set[str], set[str], list[dict[str, Any]]]:
    task_ids: set[str] = set()
    repos_lower: set[str] = set(KAGGLE_BLOCKED_REPOS)
    repo_norms: set[str] = set(KAGGLE_BLOCKED_NORMS)
    receipts: list[dict[str, Any]] = []

    for path in paths:
        rows = _load_jsonl(path)
        file_tasks: set[str] = set()
        file_repos: set[str] = set()
        for row in rows:
            tid = row.get("task_id") or row.get("instance_id") or row.get("task") or row.get("id")
            if tid:
                tid_str = str(tid).strip()
                task_ids.add(tid_str)
                file_tasks.add(tid_str)
            repo = row.get("repo") or row.get("repository")
            if repo:
                repo_str = str(repo).strip().lower()
                repos_lower.add(repo_str)
                file_repos.add(repo_str)
                repo_norms.add(_norm_repo(repo_str))
        receipts.append(
            {
                "path": path.name,
                "sha256": _sha256_file(path),
                "tasks": len(file_tasks),
                "repos": len(file_repos),
            }
        )
    return task_ids, repos_lower, repo_norms, receipts


def _extract_supervised_spans(input_ids: list[int], labels: list[int], row_id: str) -> list[tuple[int, int]]:
    if len(input_ids) != len(labels):
        raise ValueError(f"Row {row_id}: input_ids length ({len(input_ids)}) != labels length ({len(labels)}).")
    if not input_ids:
        raise ValueError(f"Row {row_id}: empty input_ids.")
    if labels[0] != LABEL_IGNORE_INDEX:
        raise ValueError(f"Row {row_id}: position 0 label must be {LABEL_IGNORE_INDEX}, got {labels[0]}.")

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, (tok_id, lbl_id) in enumerate(zip(input_ids, labels)):
        if lbl_id != LABEL_IGNORE_INDEX:
            if lbl_id != tok_id:
                raise ValueError(
                    f"Row {row_id} at token {idx}: unmasked label {lbl_id} does not match input_id {tok_id}."
                )
            if start is None:
                start = idx
        elif start is not None:
            spans.append((start, idx - 1))
            start = None
    if start is not None:
        spans.append((start, len(input_ids) - 1))

    if not spans:
        raise ValueError(f"Row {row_id}: zero supervised tokens in labels.")
    return spans


def _normalize_teacher(raw_teacher: str) -> str:
    lowered = raw_teacher.strip().lower()
    if not any(lowered.startswith(prefix) for prefix in PERMITTED_TEACHER_PREFIXES):
        raise ValueError(
            f"Row uses disallowed or non-open-weight teacher {raw_teacher!r}; "
            f"permitted prefixes: {PERMITTED_TEACHER_PREFIXES}."
        )
    if "deepseek" in lowered:
        return "deepseek"
    if "mistral" in lowered or "glm" in lowered:
        return "glm"
    return lowered


def _validate_and_sanitize_split(
    rows: list[dict[str, Any]],
    split_name: str,
    *,
    tokenizer: Any,
    tool_response_id: int,
    eos_token_ids: frozenset[int],
    max_length: int,
    forbidden_tasks: set[str],
    forbidden_repos: set[str],
    forbidden_norms: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    tasks: set[str] = set()
    repos: set[str] = set()
    total_tokens = 0
    supervised_tokens = 0
    span_total = 0

    for row in rows:
        row_id = str(row["id"])
        if row_id in seen_ids:
            raise ValueError(f"Duplicate row id {row_id!r} in {split_name} split.")
        seen_ids.add(row_id)

        if row.get("task_source_kind") == "competition":
            raise ValueError(f"Row {row_id} carries competition task_source_kind; Kaggle data is forbidden.")

        task = str(row["task"]).strip()
        repo = str(row["repo"]).strip()
        repo_lower = repo.lower()
        repo_norm = _norm_repo(repo_lower)

        if task in forbidden_tasks:
            raise ValueError(f"Row {row_id} task {task!r} overlaps a forbidden or held-out evaluation task.")
        if repo_lower in forbidden_repos or repo_norm in forbidden_norms:
            raise ValueError(f"Row {row_id} repo {repo!r} overlaps a forbidden or held-out evaluation repository.")

        teacher_norm = _normalize_teacher(str(row["teacher"]))
        input_ids = [int(x) for x in row["input_ids"]]
        labels = [int(x) for x in row["labels"]]

        if len(input_ids) > max_length:
            raise ValueError(
                f"Row {row_id} length {len(input_ids)} exceeds max_length={max_length}; refusing silent truncation."
            )

        spans = _extract_supervised_spans(input_ids, labels, row_id)
        decoded_calls: list[str] = []
        for span_start, span_end in spans:
            end_id = input_ids[span_end]
            if end_id != tool_response_id or end_id not in eos_token_ids:
                raise ValueError(
                    f"Row {row_id} span [{span_start}, {span_end}] ends with token {end_id} "
                    f"({tokenizer.decode([end_id])!r}), expected {tool_response_id} ({GEMMA4_TOOL_RESPONSE_TOKEN!r})."
                )
            span_text = tokenizer.decode(input_ids[span_start : span_end + 1], skip_special_tokens=False)
            if not span_text.startswith(REQUIRED_EDIT_PREFIX):
                raise ValueError(
                    f"Row {row_id} span [{span_start}, {span_end}] starts with {span_text[:40]!r}, "
                    f"expected {REQUIRED_EDIT_PREFIX!r}."
                )
            decoded_calls.append(span_text)

        row_sup = sum(end - start + 1 for start, end in spans)
        tasks.add(task)
        repos.add(repo_lower)
        total_tokens += len(input_ids)
        supervised_tokens += row_sup
        span_total += len(spans)

        source_sha = str(
            row.get("source_row_sha256")
            or hashlib.sha256(json.dumps(input_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
        )

        sanitized.append(
            {
                "id": row_id,
                "task": task,
                "repo": repo,
                "teacher": teacher_norm,
                "loss": "surgical_edit_spans",
                "total_tokens": len(input_ids),
                "supervised_tokens": row_sup,
                "supervised_span_count": len(spans),
                "supervised_spans": [[s, e] for s, e in spans],
                "supervised_edit_calls": decoded_calls,
                "source_row_sha256": source_sha,
                "input_ids": input_ids,
                "labels": labels,
            }
        )

    stats = {
        "rows": len(sanitized),
        "unique_tasks": len(tasks),
        "unique_repos": len(repos),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "supervised_pct": round(100.0 * supervised_tokens / total_tokens, 3),
        "supervised_spans": span_total,
        "max_row_tokens": max(r["total_tokens"] for r in sanitized),
        "min_supervised_tokens": min(r["supervised_tokens"] for r in sanitized),
    }
    return sanitized, stats


def _build_arrow_split(rows: list[dict[str, Any]]) -> Dataset:
    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "attention_mask": Sequence(Value("int64")),
            "labels": Sequence(Value("int64")),
        }
    )
    return Dataset.from_dict(
        {
            "input_ids": [r["input_ids"] for r in rows],
            "attention_mask": [[1] * len(r["input_ids"]) for r in rows],
            "labels": [r["labels"] for r in rows],
        },
        features=features,
    )


def _from_pretrained_with_fallback(loader: Any, source: str, local_only: bool) -> Any:
    """Load HF config/tokenizer preferring local cache, then ambient HF token, then anonymous `token=False`."""
    if local_only or Path(source).exists():
        return loader(source, local_files_only=local_only)
    for kwargs in ({"local_files_only": True}, {"token": None}, {"token": False}):
        try:
            return loader(source, **kwargs)
        except Exception as exc:
            if kwargs == {"token": False}:
                raise exc
    return loader(source)


def _load_model_artifacts(model_name_or_path: str, model_artifacts_dir: str | None) -> tuple[Any, Any, Any]:
    source = model_artifacts_dir or model_name_or_path
    local_only = model_artifacts_dir is not None
    tokenizer = _from_pretrained_with_fallback(AutoTokenizer.from_pretrained, source, local_only=local_only)
    hf_config = _from_pretrained_with_fallback(AutoConfig.from_pretrained, source, local_only=local_only)
    generation_config = find_generation_config(source)
    return tokenizer, hf_config, generation_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Input training JSONL file.")
    parser.add_argument("--eval-jsonl", type=Path, required=True, help="Input evaluation JSONL file.")
    parser.add_argument(
        "--forbidden-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Task JSONL files whose tasks and repositories must have zero overlap with train and test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory outside the git repository tree.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="google/gemma-4-26B-A4B-it",
        help="Target Halo model checkpoint identifier.",
    )
    parser.add_argument(
        "--model-artifacts-dir",
        type=str,
        default=None,
        help="Optional local checkpoint directory holding identical Gemma 4 tokenizer and configs.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=16384,
        help="Maximum sequence length stamped into Halo PreprocessedDatasetMetadata.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(REPO_ROOT)
        in_repo = True
    except ValueError:
        in_repo = False
    if in_repo:
        raise ValueError(
            f"Refusing to write dataset artifacts inside git repository {REPO_ROOT}: "
            f"choose an --output-dir outside the repository tree."
        )

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory {output_dir} already exists; pass --overwrite to replace it.")
        shutil.rmtree(output_dir)

    prep_config = PreprocessingConfig(
        model_name_or_path=args.model_name_or_path,
        max_length=args.max_length,
        mode="chat",
        train_on_completions_only=True,
        assistant_message_template="<|turn>model\n",
        pad_token="<pad>",
        pack_sequences=False,
        num_shards=1,
    )

    tokenizer, hf_config, generation_config = _load_model_artifacts(
        args.model_name_or_path, args.model_artifacts_dir
    )
    tokenizer.pad_token = prep_config.pad_token
    if prep_config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)

    eos_token_ids = resolve_eos_token_ids(tokenizer, hf_config, generation_config)
    tool_response_id = tokenizer.convert_tokens_to_ids(GEMMA4_TOOL_RESPONSE_TOKEN)
    if not isinstance(tool_response_id, int) or tool_response_id not in eos_token_ids:
        raise ValueError(
            f"Tokenizer {args.model_name_or_path} did not resolve {GEMMA4_TOOL_RESPONSE_TOKEN!r} "
            f"inside eos_token_ids={sorted(eos_token_ids)}."
        )

    forbidden_tasks, forbidden_repos, forbidden_norms, forbidden_receipts = _load_forbidden_index(
        args.forbidden_jsonl
    )

    raw_train = _load_jsonl(args.train_jsonl)
    raw_eval = _load_jsonl(args.eval_jsonl)

    clean_train, train_stats = _validate_and_sanitize_split(
        raw_train,
        "train",
        tokenizer=tokenizer,
        tool_response_id=tool_response_id,
        eos_token_ids=eos_token_ids,
        max_length=args.max_length,
        forbidden_tasks=forbidden_tasks,
        forbidden_repos=forbidden_repos,
        forbidden_norms=forbidden_norms,
    )
    clean_eval, eval_stats = _validate_and_sanitize_split(
        raw_eval,
        "test",
        tokenizer=tokenizer,
        tool_response_id=tool_response_id,
        eos_token_ids=eos_token_ids,
        max_length=args.max_length,
        forbidden_tasks=forbidden_tasks,
        forbidden_repos=forbidden_repos,
        forbidden_norms=forbidden_norms,
    )

    train_task_set = {r["task"] for r in clean_train}
    eval_task_set = {r["task"] for r in clean_eval}
    overlap_train_eval = sorted(train_task_set & eval_task_set)
    if overlap_train_eval:
        raise ValueError(f"Train and test splits share tasks: {overlap_train_eval}")

    source_dir = output_dir / "source_jsonl"
    preprocessed_dir = output_dir / "preprocessed"
    source_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    for split_file, split_rows in (("train.jsonl", clean_train), ("test.jsonl", clean_eval)):
        out_file = source_dir / split_file
        with out_file.open("w", encoding="utf-8") as handle:
            for item in split_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    ds_dict = DatasetDict(
        {
            "train": _build_arrow_split(clean_train),
            "test": _build_arrow_split(clean_eval),
        }
    )
    ds_dict.save_to_disk(str(preprocessed_dir))

    metadata = PreprocessedDatasetMetadata(
        model_name=prep_config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=tokenizer.chat_template,
        eos_token_ids=sorted(eos_token_ids),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos_token_ids, template_owner=tokenizer),
        max_length=prep_config.max_length,
        packed=False,
        packing_strategy=None,
        train_on_completions_only=True,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=len(clean_train),
        total_test_examples=len(clean_eval),
        config=asdict(prep_config),
    )
    write_stamped_sidecar(os.path.join(preprocessed_dir, METADATA_FILE), metadata)

    reloaded_meta = load_preprocessed_metadata(str(preprocessed_dir))
    verify_preprocessed_dataset(
        reloaded_meta,
        required_max_length=prep_config.max_length,
        required_model=prep_config.model_name_or_path,
        required_train_on_completions_only=True,
        render_args=prep_config,
        required_packing=False,
        run_processing_class=tokenizer,
        required_eos_token_ids=eos_token_ids,
    )

    manifest = {
        "schema": "halo-gemma4-surgical-edit-sft-v1",
        "model_name_or_path": args.model_name_or_path,
        "tokenizer_vocab_size": len(tokenizer),
        "eos_token_ids": sorted(eos_token_ids),
        "final_turn_closer_ids": metadata.final_turn_closer_ids,
        "max_length": args.max_length,
        "input_sha256": {
            "train_jsonl": _sha256_file(args.train_jsonl),
            "eval_jsonl": _sha256_file(args.eval_jsonl),
        },
        "forbidden_checks": {
            "kaggle_hardcoded_repos_blocked": sorted(KAGGLE_BLOCKED_REPOS),
            "checked_files": forbidden_receipts,
            "total_forbidden_tasks_checked": len(forbidden_tasks),
            "total_forbidden_repos_checked": len(forbidden_repos),
            "task_overlap_count": 0,
            "repo_overlap_count": 0,
            "train_test_task_overlap_count": 0,
        },
        "splits": {
            "train": {
                **train_stats,
                "source_jsonl_sha256": _sha256_file(source_dir / "train.jsonl"),
            },
            "test": {
                **eval_stats,
                "source_jsonl_sha256": _sha256_file(source_dir / "test.jsonl"),
            },
        },
        "halo_preprocessed_verified": True,
    }
    manifest_path = source_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
