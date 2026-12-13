#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for token-free public HuggingFace fallback and offline bundle layouts in eval_gemma4_external124.py."""

from __future__ import annotations

import builtins
import io
import json
from pathlib import Path
import sys
import tarfile
import types
from typing import Any
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import competition.eval_gemma4_external124 as eval_harness
import competition.standalone_swe_runner as standalone_runner


def _write_tar_gz(archive_path: Path, files: dict[str, bytes]) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_name, payload in files.items():
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_snapshot_download_fallback_uses_token_false_and_cache_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When /root/gemma-agent is absent, resolve_eval_bundle_and_runner must fetch --eval-hf-repo with token=False into --cache-dir and select standalone mode."""
    calls: list[dict[str, Any]] = []

    def fake_snapshot_download(*, repo_id: str, repo_type: str, local_dir: str, token: Any) -> str:
        calls.append({"repo_id": repo_id, "repo_type": repo_type, "local_dir": local_dir, "token": token})
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "tasks.unseen-repositories.jsonl").write_text(
            json.dumps({"instance_id": "demo_repo_1", "repo": "org/demo"}) + "\n",
            encoding="utf-8",
        )
        _write_tar_gz(dst / "snapshots.tar.gz", {"snapshots/demo_repo_1.tgz": b"fake-tgz"})
        _write_tar_gz(
            dst / "wheels.tar.gz",
            {"wheels/demo_repo_1/pkg_a-1.0.0-py3-none-any.whl": b"fake-wheel"},
        )
        return local_dir

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setenv("HF_TOKEN", "hf_should_never_be_used")

    missing_agent_root = tmp_path / "nonexistent_gemma_agent"
    cache_dir = tmp_path / "judge_cache"

    bundle_dir, tasks_jsonl, use_standalone, use_ext_setup, _ = eval_harness.resolve_eval_bundle_and_runner(
        bundle_dir=None,
        tasks_file="tasks.unseen-repositories.jsonl",
        smoke_dev2=False,
        eval_hf_repo="JasonKrijgsman/halo-gemma4-external124-eval",
        cache_dir=cache_dir,
        force_standalone=False,
        local_agent_root=missing_agent_root,
    )

    assert len(calls) == 1
    assert calls[0]["repo_id"] == "JasonKrijgsman/halo-gemma4-external124-eval"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["token"] is False
    assert use_standalone is True
    assert use_ext_setup is False
    assert tasks_jsonl == bundle_dir / "tasks.unseen-repositories.jsonl"
    assert tasks_jsonl.is_file()

    snap, wheels_dir = standalone_runner.resolve_task_snapshot_and_wheels(bundle_dir, "demo_repo_1", tmp_path / "t1")
    assert snap == bundle_dir / "snapshots" / "demo_repo_1.tgz"
    assert wheels_dir == bundle_dir / "wheels" / "demo_repo_1"

    # Second resolution hits cache_dir directly without another network call
    bundle_dir2, _, use_standalone2, _, _ = eval_harness.resolve_eval_bundle_and_runner(
        bundle_dir=None,
        tasks_file="tasks.unseen-repositories.jsonl",
        smoke_dev2=False,
        eval_hf_repo="JasonKrijgsman/halo-gemma4-external124-eval",
        cache_dir=cache_dir,
        force_standalone=False,
        local_agent_root=missing_agent_root,
    )
    assert bundle_dir2 == bundle_dir
    assert use_standalone2 is True
    assert len(calls) == 1


def test_stdlib_http_fallback_when_huggingface_hub_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If huggingface_hub is absent, ensure_public_eval_bundle downloads anonymously via urllib without Authorization headers."""
    orig_import = builtins.__import__

    def blocked_hf_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError("No module named 'huggingface_hub'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_hf_import)

    seen_requests: list[tuple[str, dict[str, str]]] = []
    task_payload = (json.dumps({"instance_id": "task_alpha_7", "repo": "org/alpha"}) + "\n").encode("utf-8")
    snap_payload = b"tgz-bytes"

    class FakeHTTPResponse(io.BytesIO):
        status = 200

        def __enter__(self) -> "FakeHTTPResponse":
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

    def fake_urlopen(req: Any, timeout: float = 60) -> FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        hdrs = dict(req.header_items()) if hasattr(req, "header_items") else {}
        seen_requests.append((url, hdrs))
        if "/api/datasets/" in url:
            listing = [
                {"type": "file", "path": "tasks.jsonl", "size": len(task_payload)},
                {"type": "file", "path": "snapshots/task_alpha_7.tar.gz", "size": len(snap_payload)},
            ]
            return FakeHTTPResponse(json.dumps(listing).encode("utf-8"))
        if url.endswith("/tasks.jsonl"):
            return FakeHTTPResponse(task_payload)
        if url.endswith("/snapshots/task_alpha_7.tar.gz"):
            return FakeHTTPResponse(snap_payload)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(standalone_runner.urllib.request, "urlopen", fake_urlopen)

    resolved = standalone_runner.ensure_public_eval_bundle(
        bundle_dir=None,
        tasks_file="tasks.unseen-repositories.jsonl",
        eval_hf_repo="JasonKrijgsman/halo-gemma4-external124-eval",
        cache_dir=tmp_path / "stdlib_cache",
    )
    # Alias tasks.jsonl -> tasks.unseen-repositories.jsonl normalized automatically
    assert (resolved / "tasks.unseen-repositories.jsonl").is_file()
    snap, whl = standalone_runner.resolve_task_snapshot_and_wheels(resolved, "task_alpha_7", tmp_path / "tmp_a7")
    assert snap.name == "task_alpha_7.tar.gz"
    assert whl is None
    assert len(seen_requests) == 3
    for _, hdrs in seen_requests:
        assert not any(k.lower() == "authorization" for k in hdrs)


def test_offline_wheel_layouts_per_task_archive_manifest_and_flat(tmp_path: Path) -> None:
    """Verify per-task wheel archive, deduplicated wheels_manifest.json + wheels_pool, and flat wheels layouts."""
    # 1. Deduplicated wheels_pool + wheels_manifest.json
    b_manifest = tmp_path / "bundle_manifest"
    (b_manifest / "snapshots").mkdir(parents=True)
    (b_manifest / "snapshots" / "t_pool.tgz").write_bytes(b"snap")
    (b_manifest / "wheels_pool").mkdir(parents=True)
    (b_manifest / "wheels_pool" / "dep-2.0-py3-none-any.whl").write_bytes(b"whl-bytes")
    (b_manifest / "wheels_manifest.json").write_text(
        json.dumps({"t_pool": ["dep-2.0-py3-none-any.whl"]}),
        encoding="utf-8",
    )
    _, w_pool = standalone_runner.resolve_task_snapshot_and_wheels(b_manifest, "t_pool", tmp_path / "work_pool")
    assert w_pool is not None and (w_pool / "dep-2.0-py3-none-any.whl").is_file()

    # 2. Per-task wheel tarball wheels/<tid>.tgz
    b_tar = tmp_path / "bundle_tar"
    (b_tar / "snapshots").mkdir(parents=True)
    (b_tar / "snapshots" / "t_arc.tgz").write_bytes(b"snap")
    _write_tar_gz(b_tar / "wheels" / "t_arc.tgz", {"click-8.1.7-py3-none-any.whl": b"click-whl"})
    _, w_arc = standalone_runner.resolve_task_snapshot_and_wheels(b_tar, "t_arc", tmp_path / "work_arc")
    assert w_arc is not None and (w_arc / "click-8.1.7-py3-none-any.whl").is_file()

    # 3. Flat wheels/*.whl
    b_flat = tmp_path / "bundle_flat"
    (b_flat / "snapshots").mkdir(parents=True)
    (b_flat / "snapshots" / "t_flat.tgz").write_bytes(b"snap")
    (b_flat / "wheels").mkdir(parents=True)
    (b_flat / "wheels" / "rich-13.0.0-py3-none-any.whl").write_bytes(b"rich-whl")
    _, w_flat = standalone_runner.resolve_task_snapshot_and_wheels(b_flat, "t_flat", tmp_path / "work_flat")
    assert w_flat == b_flat / "wheels"


def test_archive_extraction_blocks_path_traversal(tmp_path: Path) -> None:
    evil_tar = tmp_path / "evil.tar.gz"
    _write_tar_gz(evil_tar, {"../escaped.txt": b"nope"})
    with pytest.raises(ValueError):
        standalone_runner._safe_extract_archive(evil_tar, tmp_path / "dest_tar")

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escaped_zip.txt", "nope")
    with pytest.raises(ValueError):
        standalone_runner._safe_extract_archive(evil_zip, tmp_path / "dest_zip")


def test_rejects_cache_dir_and_output_dir_inside_repo() -> None:
    inside = REPO_ROOT / "competition" / "_illegal_eval_out"
    with pytest.raises(ValueError, match="outside the repository tree"):
        eval_harness.reject_inside_repo(inside)
    with pytest.raises(ValueError, match="outside the repository tree"):
        standalone_runner.reject_inside_repo(inside)


def test_resolve_model_and_adapter_auto_detects_peft_repo_token_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Base model passes straight through with zero Hub calls
    assert eval_harness.resolve_model_and_adapter("google/gemma-4-26B-A4B-it", None, tmp_path) == (
        "google/gemma-4-26B-A4B-it",
        None,
    )

    # 2. Local PEFT directory passed via --model promotes automatically to (base_model, local_adapter)
    local_peft = tmp_path / "local_wcmax_a6"
    local_peft.mkdir()
    (local_peft / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "google/gemma-4-26B-A4B-it", "r": 16, "lora_alpha": 6}),
        encoding="utf-8",
    )
    assert eval_harness.resolve_model_and_adapter(str(local_peft), None, tmp_path) == (
        "google/gemma-4-26B-A4B-it",
        str(local_peft.resolve()),
    )

    # 3. Remote HF PEFT adapter repo passed via --model downloads with token=False
    hf_calls: list[dict[str, Any]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str, repo_type: str, local_dir: str, token: Any) -> str:
        hf_calls.append({"fn": "hf_hub_download", "repo_id": repo_id, "filename": filename, "token": token})
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"base_model_name_or_path": "google/gemma-4-26B-A4B-it"}), encoding="utf-8")
        return str(p)

    def fake_snapshot_download(*, repo_id: str, repo_type: str, local_dir: str, token: Any) -> str:
        hf_calls.append({"fn": "snapshot_download", "repo_id": repo_id, "repo_type": repo_type, "token": token})
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "google/gemma-4-26B-A4B-it"}),
            encoding="utf-8",
        )
        (dst / "adapter_model.safetensors").write_bytes(b"safetensors-stub")
        return local_dir

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = fake_hf_hub_download  # type: ignore[attr-defined]
    fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    base_m, resolved_ad = eval_harness.resolve_model_and_adapter(
        "JasonKrijgsman/gemma-4-26b-a4b-halo-swe-pol-a32",
        None,
        cache_dir=tmp_path / "mcache",
    )
    assert base_m == "google/gemma-4-26B-A4B-it"
    assert resolved_ad is not None and (Path(resolved_ad) / "adapter_config.json").is_file()
    assert all(c["token"] is False for c in hf_calls)


def test_main_end_to_end_judge_flow_without_local_gemma_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a clean judge host (no /root/gemma-agent) running eval_gemma4_external124.main() -> standalone runner -> summary.json."""
    monkeypatch.setenv("HALO_LOCAL_GEMMA_AGENT_ROOT", str(tmp_path / "absent_local_root"))

    def fake_snapshot_download(*, repo_id: str, repo_type: str, local_dir: str, token: Any) -> str:
        assert token is False
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        rows = [
            json.dumps({"instance_id": "judge_task_1", "repo": "org/r1"}),
            json.dumps({"instance_id": "judge_task_2", "repo": "org/r2"}),
        ]
        (dst / "tasks.unseen-repositories.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return local_dir

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    monkeypatch.setattr(eval_harness, "verify_server_serves_model", lambda base_url, name: [name])

    def fake_run_single_task_standalone(
        *,
        task_id: str,
        task_line: str,
        bundle_dir: Path,
        output_dir: Path,
        native_stage_root: Path,
        base_url: str,
        served_model: str,
        seed: int,
        real_minutes: float = 15.0,
    ) -> dict[str, Any]:
        passed = task_id == "judge_task_1"
        row = {
            "task_id": task_id,
            "outcome": "pass" if passed else "no_patch",
            "ended_by": "finished" if passed else "call_limit",
            "graded": True,
            "resolved": passed,
            "patch_bytes": 240 if passed else 0,
            "tool_calls": 9 if passed else 20,
            "llm_calls": 10 if passed else 20,
            "test_exit_code": 0 if passed else 1,
            "wire_seed": 123,
            "wall_seconds": 12.5,
            "process_exit": 0,
            "removed_containers": 2,
            "error": None,
            "finished_utc": "2026-12-09T21:00:00Z",
        }
        with (output_dir / "results.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    monkeypatch.setattr(standalone_runner, "run_single_task_standalone", fake_run_single_task_standalone)

    out_dir = tmp_path / "judge_eval_out"
    cache_dir = tmp_path / "judge_eval_cache"
    rc = eval_harness.main(
        [
            "--model",
            "gemma-4-26b-a4b",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--seed",
            "20261030",
            "--workers",
            "2",
            "--eval-hf-repo",
            "JasonKrijgsman/halo-gemma4-external124-eval",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["planned"] == 2
    assert summary["recorded"] == 2
    assert summary["passed"] == 1
    assert summary["submitted_patches"] == 1
    assert summary["runs_without_patch"] == 1
    assert summary["runs_at_20_tool_calls"] == 1
    assert summary["software_errors"] == 0


def test_probe_upstream_base_model_access_hierarchy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream base-model loading prefers local cache, then ambient token, then anonymous token=False."""
    seen: list[dict[str, Any]] = []

    def fake_dl_cached(*, repo_id: str, filename: str, revision: str | None = None, **kw: Any) -> str:
        seen.append(kw)
        if kw.get("local_files_only") is True:
            return "/cached/config.json"
        raise RuntimeError("unexpected network call")

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = fake_dl_cached  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    assert eval_harness.probe_upstream_base_model_access("google/gemma-4-26B-A4B-it", "4d7ae498") == "local_cache"
    assert seen == [{"local_files_only": True}]

    seen.clear()

    def fake_dl_ambient(*, repo_id: str, filename: str, revision: str | None = None, **kw: Any) -> str:
        seen.append(kw)
        if kw.get("local_files_only") is True:
            raise FileNotFoundError("not cached")
        if "token" in kw and kw["token"] is None:
            return "/ambient/config.json"
        raise RuntimeError("gated without token")

    fake_hf.hf_hub_download = fake_dl_ambient  # type: ignore[attr-defined]
    assert eval_harness.probe_upstream_base_model_access("google/gemma-4-26B-A4B-it", "4d7ae498") == "ambient_or_default"
    assert seen == [{"local_files_only": True}, {"token": None}]

    seen.clear()

    def fake_dl_anon(*, repo_id: str, filename: str, revision: str | None = None, **kw: Any) -> str:
        seen.append(kw)
        if kw.get("token") is False:
            return "/anon/config.json"
        raise RuntimeError("stale token or cache miss")

    fake_hf.hf_hub_download = fake_dl_anon  # type: ignore[attr-defined]
    assert eval_harness.probe_upstream_base_model_access("google/gemma-4-26B-A4B-it", "4d7ae498") == "anonymous_token_false"
    assert seen == [{"local_files_only": True}, {"token": None}, {"token": False}]
