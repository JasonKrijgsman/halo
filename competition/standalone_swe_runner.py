#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained pure-Python + Docker SWE benchmark runner & verifier for clean single-node judge hosts.

When `/root/gemma-agent/...` is absent on a judge's clean Linux GPU machine, `eval_gemma4_external124.py`
delegates seamlessly to this standalone runner, which requires zero proprietary packages, zero tokens,
and zero pip installs beyond standard vLLM + Docker:
  1. Auto-downloads the public `eval_data` bundle from Hugging Face Hub (`token=False`) if not already on disk.
  2. Auto-builds `swebench-sandbox:gemma-2026-10-03` from `python:3.13-slim-trixie` if the Docker image is absent.
  3. Runs the exact same two-container SWE evaluation protocol (`Container A` sandbox with 9 tools,
     `SYSTEM_PROMPT`, 20-call / 5-minute budget; `Container B` clean verification container with
     protected-file stripping, `test_patch` application, `pytest --junitxml`, and JUnit XML validation).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import configparser
import datetime as dt
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from typing import Any
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_IMAGE = "swebench-sandbox:gemma-2026-10-03"
DEFAULT_EVAL_HF_REPO = os.environ.get("HALO_EVAL_HF_REPO", "JasonKrijgsman/halo-gemma4-external124-eval")

_WRITE_LOCK = threading.Lock()
_WHEEL_LOCK = threading.Lock()
_IMAGE_LOCK = threading.Lock()

SYSTEM_PROMPT = """You are a software engineer. You fix one issue in the Python repository at /workspace.

You work under a hard time limit of a few minutes. When time runs out, the session stops. Only edits that exist in /workspace at that moment count. So edit early and submit early.

## Work in five phases

1. **Locate (at most 4 tool calls).** Take names from the problem statement: files, functions, classes, options, error messages. Search with run_command and grep, for example `grep -rn "def wrap" rich/ | head -20`. Exclude tests and docs from source searches unless the task is about them. Then read only the lines you need with read_file and start_line and end_line. Do not list whole directories. Use the graph tools (search_similar_code, get_code_neighbors, get_code_subgraph) only after grep found nothing, and pass them a symbol name, never a sentence.
2. **Reproduce (at most 1 tool call, optional).** Do this only when one short command shows the bug, for example `python3 -c "..."` or a script in /tmp. Skip it when it needs more than one command.
3. **Edit.** As soon as you can say which line changes and how, make that edit in your next call. Do not try to prove the change by reasoning first. Change the library source with edit_file. Copy old_string exactly from the read_file output. Keep it short: three to eight lines that occur once in the file. Make the smallest change that fixes the issue. Use the exact names, messages, exception types and signatures that the problem statement asks for. If edit_file says old_string was not found, read those lines again and retry with a shorter old_string. If edit_file says mandatory input parameters are not present, or fails twice for the same change, do not call edit_file again for that change. Make the change with run_command and a short python3 script instead.
4. **Test (at most 2 tool calls).** Run one targeted test file or test function, for example `python3 -m pytest tests/test_text.py -q -x -k wrap 2>&1 | tail -20`. Never run the whole test suite. If a test fails for a reason that your change did not cause, ignore it.
5. **Submit.** Call submit_patch. Then reply with one short sentence.

## Hard rules

- If a message starts with "For context: [model] said", it is a summary of your own earlier steps in this task, not another agent's work. Your files, edits and /tmp scripts are still there.
- After your first source edit, you have at most 6 more tool calls. Then call submit_patch.
- When in doubt, submit your best edit. A reasonable patch scores. No patch never scores.
- Until you have called submit_patch, every reply must contain a tool call. Never reply with text only before that.
- Keep your thinking short. Decide, then act.
- Put scratch and reproduction files in /tmp, never in /workspace. write_file only works inside /workspace, so make them with run_command.
- Never create, edit or delete test files, conftest.py, pytest.ini, pyproject.toml, setup.cfg or tox.ini. The grader resets them. Fix the library source.
- Do not run pip install. Everything is installed and there is no network.
- Do not search outside /workspace.
- Do not refactor or reformat code that the issue does not need.
- submit_patch and get_status do not count against your tool call budget.
"""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Execute a shell command inside the repository sandbox.\n\n"
                "        You can run any shell command (Python scripts, tests, git commands, etc.).\n"
                "        The command runs in the repository workspace. No network access.\n\n"
                "        Args:\n"
                '            command: Shell command to execute (e.g., "pytest tests/", "python3 script.py").\n        '
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a file from the repository workspace.\n\n"
                "        Supports reading specific line ranges using start_line and end_line (1-indexed).\n"
                "        To avoid overwhelming the context window, large files are automatically truncated\n"
                "        to a maximum number of lines (default: 150 lines).\n\n"
                "        Args:\n"
                '            filepath: Relative path within the workspace directory (e.g., "fastapi/main.py", "pyproject.toml").\n'
                "            start_line: Optional starting line number (1-indexed, inclusive).\n"
                "            end_line: Optional ending line number (1-indexed, inclusive).\n\n"
                "        Returns:\n"
                "            Dictionary containing file content, line range, and truncation status.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "start_line": {"nullable": True, "type": "integer"},
                    "end_line": {"nullable": True, "type": "integer"},
                },
                "required": ["filepath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace a contiguous block of text in an existing file.\n\n"
                "        More token-efficient than write_file for targeted changes. Provide 2-4 lines of unique\n"
                "        surrounding context in old_string to ensure an unambiguous match.\n\n"
                "        Args:\n"
                "            filepath: Relative path to the target file.\n"
                "            old_string: Text block to replace.\n"
                "            new_string: Replacement text block.\n"
                "            allow_multiple: Replace all occurrences of old_string if True.\n\n"
                "        Returns:\n"
                "            Dictionary containing file status, occurrences count, match strategy, and unified diff.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "allow_multiple": {"default": False, "type": "boolean"},
                },
                "required": ["filepath", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite a file in the workspace.\n\n"
                "        Args:\n"
                "            filepath: Relative path to the file to create or overwrite.\n"
                "            content: Full content of the file.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {"filepath": {"type": "string"}, "content": {"type": "string"}},
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Check active budget details (time, tool calls) and active patch details.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": (
                "Capture the current working tree modifications as the agent's submission.\n\n"
                "        This generates a unified git diff against the baseline commit. The agent\n"
                "        can submit multiple times; only the final submission is evaluated.\n        "
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_code_neighbors",
            "description": (
                "Discover structural code graph neighbors (callers and callees) for a given code node.\n\n"
                "        Args:\n"
                "            node: Dotted symbol path or suffix of the function, method, or class node (e.g. 'pkg.module.Class.method', 'Class.method', or 'parse_request').\n"
                "            edge_type: Optional edge relation filter (e.g. 'calls', case-insensitive).\n"
                "            max_neighbors: Maximum number of neighbor nodes to return (default: 50).\n\n"
                "        Returns:\n"
                "            Dictionary with list of neighbor node names and count.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node": {"type": "string"},
                    "edge_type": {"nullable": True, "type": "string"},
                    "max_neighbors": {"default": 50, "type": "integer"},
                },
                "required": ["node"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_similar_code",
            "description": (
                "Find semantically similar code functions and classes using precomputed graph embeddings.\n\n"
                "        Args:\n"
                "            query: Dotted symbol path or suffix of a function/method/class in the repository (e.g. 'pkg.module.Class.method', 'Class.method', or 'func_name') to find similar code for. Falls back to lexical keyword matching if no symbol matches.\n"
                "            k: Number of most similar code nodes to return (default: 10).\n\n"
                "        Returns:\n"
                "            Dictionary containing matching node names, code snippets, and similarity scores.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"default": 10, "type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_code_subgraph",
            "description": (
                "Extract the relationship graph (nodes and connecting edges) for a focal set of code elements.\n\n"
                "        Args:\n"
                "            nodes: List of dotted symbol paths or suffix names (e.g. ['pkg.mod.Class.method', 'helper_fn']) to include in the induced subgraph.\n\n"
                "        Returns:\n"
                "            Dictionary detailing the subgraph nodes and connecting directed edges.\n        "
            ),
            "parameters": {
                "type": "object",
                "properties": {"nodes": {"items": {"type": "string"}, "type": "array"}},
                "required": ["nodes"],
            },
        },
    },
]

_PRUNED_TOP_DIRS = (
    "docs",
    "docs_src",
    "tests",
    "test_data",
    "examples",
    "benchmarks",
    "assets",
    "imgs",
    "questions",
    "site",
    "g3doc",
    "google3",
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wire_seed(seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest(), 16) % (2**31)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Auto-provisioning for Clean Judge Linux Nodes (bwrap / venv / Docker + Public HF Bundle)
# ---------------------------------------------------------------------------

_BASE_VENV_LOCK = threading.Lock()
_BWRAP_MODE_CACHE: dict[str, str] = {}

BWRAP_ENTRY_SOURCE = (
    "#!/usr/bin/env python3\n"
    "import fcntl, os, socket, struct, sys\n"
    "try:\n"
    "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
    "    ifr = struct.pack('16sH14s', b'lo', 0, b'')\n"
    "    flags = struct.unpack('16sH14s', fcntl.ioctl(s.fileno(), 0x8913, ifr))[1]\n"
    "    fcntl.ioctl(s.fileno(), 0x8914, struct.pack('16sH14s', b'lo', flags | 0x41, b''))\n"
    "    s.close()\n"
    "except Exception:\n"
    "    pass\n"
    "os.execv('/bin/sh', ['/bin/sh', '-c', sys.argv[1]])\n"
)

IMP_SHIM_SOURCE = (
    "import importlib.machinery, importlib.util, sys, types\n"
    "PY_SOURCE, PY_COMPILED, C_EXTENSION, PKG_DIRECTORY, C_BUILTIN, PY_FROZEN = 1, 2, 3, 5, 6, 7\n"
    "def new_module(name): return types.ModuleType(name)\n"
    "def find_module(name, path=None):\n"
    "    spec = importlib.machinery.PathFinder.find_spec(name, path) if path else importlib.util.find_spec(name)\n"
    "    if spec is None: raise ImportError(f'No module named {name}')\n"
    "    if spec.submodule_search_locations is not None:\n"
    "        return (None, list(spec.submodule_search_locations)[0], ('', '', PKG_DIRECTORY))\n"
    "    fp = spec.origin or ''\n"
    "    f = open(fp, 'r', encoding='utf-8') if fp and fp not in ('built-in', 'frozen') else None\n"
    "    return (f, fp, ('.py', 'r', PY_SOURCE))\n"
    "def load_module(name, file, pathname, description):\n"
    "    if file is not None:\n"
    "        try: file.close()\n"
    "        except Exception: pass\n"
    "    spec = importlib.util.spec_from_file_location(name, pathname)\n"
    "    mod = importlib.util.module_from_spec(spec)\n"
    "    sys.modules[name] = mod\n"
    "    if spec.loader: spec.loader.exec_module(mod)\n"
    "    return mod\n"
)


def detect_bwrap_mode() -> str:
    """Return `'user_net'` (userns+lo+netns), `'net'` (netns only), or `''` if `bwrap` is unavailable."""
    if "mode" in _BWRAP_MODE_CACHE:
        return _BWRAP_MODE_CACHE["mode"]
    if not shutil.which("bwrap"):
        _BWRAP_MODE_CACHE["mode"] = ""
        return ""
    chosen = ""
    for mode_name, extra_flags in (
        ("user_net", ["--unshare-user", "--uid", "0", "--gid", "0", "--unshare-net"]),
        ("net", ["--unshare-net"]),
    ):
        try:
            with tempfile.TemporaryDirectory() as td:
                ws = os.path.join(td, "ws")
                tp = os.path.join(td, "tmp")
                os.makedirs(ws, exist_ok=True)
                os.makedirs(tp, exist_ok=True)
                cmd = ["bwrap", *extra_flags, "--die-with-parent"]
                for entry in sorted(os.listdir("/")):
                    if entry in {"workspace", "wheels", "swe_venv", "tmp", "proc", "dev", "sys", "root", "home", "mnt", "run", "s"}:
                        continue
                    full = "/" + entry
                    if os.path.islink(full):
                        cmd.extend(["--symlink", os.readlink(full), full])
                    elif os.path.isdir(full):
                        cmd.extend(["--ro-bind", full, full])
                cmd.extend(["--dev", "/dev", "--proc", "/proc", "--bind", tp, "/tmp", "--bind", ws, "/workspace", "true"])
                probe = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                if probe.returncode == 0:
                    chosen = mode_name
                    break
        except Exception:
            continue
    _BWRAP_MODE_CACHE["mode"] = chosen
    return chosen


def is_bwrap_functional() -> bool:
    """Return True if bubblewrap (`bwrap`) is installed and namespaces work on this host."""
    return bool(detect_bwrap_mode())


def resolve_sandbox_backend(sandbox_mode: str = "auto") -> str:
    """Resolve effective sandbox tier (`bwrap`, `local-venv`, or `docker`).

    Per organizer guidance (`konstantin@whitecircle.ai`, 12 Dec 2026), judging nodes do not
    guarantee a Docker daemon and support `bwrap` for local tests. `auto` selects `bwrap`
    first, falling back cleanly to `local-venv` when container namespace caps block `bwrap`.
    """
    mode = (sandbox_mode or "auto").strip().lower()
    if mode == "docker":
        return "docker"
    if mode == "bwrap":
        if not is_bwrap_functional():
            raise RuntimeError("Requested --sandbox bwrap, but bubblewrap is missing or blocked on this host.")
        return "bwrap"
    if mode in ("local-venv", "venv"):
        return "local-venv"
    if is_bwrap_functional():
        return "bwrap"
    return "local-venv"


def ensure_sandbox_docker_image(image: str = SANDBOX_IMAGE) -> None:
    """Verify `swebench-sandbox:gemma-2026-10-03` exists locally; build it automatically if missing."""
    probe = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if probe.returncode == 0:
        return
    with _IMAGE_LOCK:
        probe2 = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
        if probe2.returncode == 0:
            return
        print(f"[{utc_now()}] Docker image {image} not found locally; building from python:3.13-slim-trixie...", flush=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            tdir = Path(tmpdir)
            (tdir / "imp.py").write_text(IMP_SHIM_SOURCE, encoding="utf-8")
            (tdir / "Dockerfile").write_text(
                "FROM python:3.13-slim-trixie\n"
                "RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends "
                "git patch protobuf-compiler pigz && rm -rf /var/lib/apt/lists/* && "
                "pip install --no-cache-dir pytest pytest-timeout==2.1.0 typer pdm-backend "
                "setuptools wheel poetry-core hatchling flit-core editables standard-telnetlib && "
                "mkdir -p /wheels\n"
                "COPY imp.py /usr/local/lib/python3.13/site-packages/imp.py\n"
                'RUN git config --global user.email "agent@eval" && '
                'git config --global user.name "Agent" && '
                "git config --global init.defaultBranch main\n"
                "ENV TEST_TMPDIR=/tmp\n"
                "WORKDIR /workspace\n",
                encoding="utf-8",
            )
            subprocess.run(["docker", "build", "-t", image, str(tdir)], check=True)


def reject_inside_repo(target_dir: Path) -> Path:
    resolved = target_dir.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        in_repo = True
    except ValueError:
        in_repo = False
    if in_repo:
        raise ValueError(
            f"Refusing to write evaluation cache or outputs inside git repository {REPO_ROOT}: "
            f"choose a directory outside the repository tree."
        )
    return resolved


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .tar/.tar.gz/.tgz/.zip archive into dest_dir while blocking path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    lower_name = archive_path.name.lower()
    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (dest_resolved / member.filename).resolve()
                target.relative_to(dest_resolved)
            zf.extractall(dest_resolved)
        return
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                link_base = (dest_resolved / Path(member.name).parent / member.linkname).resolve()
                link_base.relative_to(dest_resolved)
            target = (dest_resolved / member.name).resolve()
            target.relative_to(dest_resolved)
        try:
            tf.extractall(dest_resolved, filter="fully_trusted")
        except TypeError:
            tf.extractall(dest_resolved)


def resolve_bundle_tasks_path(bundle_dir: Path, tasks_file: str) -> Path | None:
    """Locate tasks_file inside bundle_dir, accepting canonical tasks.jsonl <-> tasks.unseen-repositories.jsonl alias."""
    direct = bundle_dir / tasks_file
    if direct.is_file():
        return direct
    aliases = {
        "tasks.unseen-repositories.jsonl": "tasks.jsonl",
        "tasks.jsonl": "tasks.unseen-repositories.jsonl",
    }
    alt_name = aliases.get(tasks_file)
    if alt_name and (bundle_dir / alt_name).is_file():
        return bundle_dir / alt_name
    return None


def normalize_eval_bundle_layout(root_dir: Path, tasks_file: str) -> Path | None:
    """Normalize unpacked, nested-subdirectory, or archive-packed HF evaluation bundle layouts."""
    if not root_dir.is_dir():
        return None
    with _WHEEL_LOCK:
        if resolve_bundle_tasks_path(root_dir, tasks_file) is None:
            for bundle_arc_name in ("bundle.tar.gz", "bundle.tgz", "bundle.tar", "bundle.zip"):
                bundle_arc = root_dir / bundle_arc_name
                if bundle_arc.is_file():
                    _safe_extract_archive(bundle_arc, root_dir)
                    break

        bundle_root = root_dir
        if resolve_bundle_tasks_path(bundle_root, tasks_file) is None:
            subdirs = [d for d in sorted(root_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
            for sub in subdirs:
                if resolve_bundle_tasks_path(sub, tasks_file) is not None:
                    bundle_root = sub
                    break

        found_tasks = resolve_bundle_tasks_path(bundle_root, tasks_file)
        if found_tasks is None:
            return None

        if found_tasks.name != tasks_file and not (bundle_root / tasks_file).exists():
            shutil.copy2(found_tasks, bundle_root / tasks_file)

        if not (bundle_root / "snapshots").is_dir():
            for snap_arc_name in ("snapshots.tar.gz", "snapshots.tgz", "snapshots.tar", "snapshots.zip"):
                snap_arc = bundle_root / snap_arc_name
                if snap_arc.is_file():
                    _safe_extract_archive(snap_arc, bundle_root)
                    if not (bundle_root / "snapshots").is_dir():
                        (bundle_root / "snapshots").mkdir(parents=True, exist_ok=True)
                    break

        if not (bundle_root / "wheels").is_dir() and not (bundle_root / "wheels_pool").is_dir():
            for whl_arc_name in ("wheels.tar.gz", "wheels.tgz", "wheels.tar", "wheels.zip"):
                whl_arc = bundle_root / whl_arc_name
                if whl_arc.is_file():
                    _safe_extract_archive(whl_arc, bundle_root)
                    break

        return bundle_root if (bundle_root / tasks_file).is_file() else None


def ensure_public_eval_bundle(
    bundle_dir: Path | None,
    tasks_file: str,
    eval_hf_repo: str = DEFAULT_EVAL_HF_REPO,
    cache_dir: Path | None = None,
) -> Path:
    """Return local bundle_dir if present, else download public HF dataset `eval_hf_repo` with token=False into cache_dir."""
    if bundle_dir is not None and bundle_dir.is_dir():
        normalized_local = normalize_eval_bundle_layout(bundle_dir, tasks_file)
        if normalized_local is not None:
            return normalized_local

    if cache_dir is not None:
        base_cache = reject_inside_repo(cache_dir)
    else:
        env_cache = os.environ.get("HALO_EVAL_CACHE_DIR", "").strip()
        base_cache = reject_inside_repo(Path(env_cache)) if env_cache else (Path(tempfile.gettempdir()) / "halo_external124_eval_bundle")

    if base_cache.is_dir():
        direct_cached = normalize_eval_bundle_layout(base_cache, tasks_file)
        if direct_cached is not None:
            return direct_cached

    repo_cache = base_cache / eval_hf_repo.replace("/", "__")
    existing_cached = normalize_eval_bundle_layout(repo_cache, tasks_file)
    if existing_cached is not None:
        return existing_cached

    print(f"[{utc_now()}] Downloading public evaluation bundle {eval_hf_repo} (token=False) -> {repo_cache}...", flush=True)
    repo_cache.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore  # noqa: PLC0415

        try:
            snapshot_download(
                repo_id=eval_hf_repo,
                repo_type="dataset",
                local_dir=str(repo_cache),
                token=False,
            )
        except TypeError:
            raise
        except Exception:
            snapshot_download(
                repo_id=eval_hf_repo,
                repo_type="dataset",
                local_dir=str(repo_cache),
                token=None,
            )
    except ImportError:
        api_url = f"https://huggingface.co/api/datasets/{eval_hf_repo}/tree/main?recursive=true"
        req = urllib.request.Request(api_url, headers={"User-Agent": "HaloStandaloneEval/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        for entry in entries:
            if entry.get("type") != "file":
                continue
            rel_path = entry["path"]
            dest = repo_cache / rel_path
            if dest.is_file() and dest.stat().st_size == entry.get("size"):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw_url = f"https://huggingface.co/datasets/{eval_hf_repo}/resolve/main/{urllib.parse.quote(rel_path)}"
            dl_req = urllib.request.Request(raw_url, headers={"User-Agent": "HaloStandaloneEval/1.0"})
            with urllib.request.urlopen(dl_req, timeout=300) as dl_resp, dest.open("wb") as out_f:
                shutil.copyfileobj(dl_resp, out_f)

    normalized = normalize_eval_bundle_layout(repo_cache, tasks_file)
    if normalized is None:
        raise FileNotFoundError(f"Downloaded bundle {repo_cache} is missing {tasks_file}")
    return normalized


# ---------------------------------------------------------------------------
# Sandbox Wrappers: BwrapSandbox (Primary), LocalVenvSandbox, DockerSandbox
# ---------------------------------------------------------------------------

class ExecResult:
    def __init__(self, exit_code: int, stdout: str, stderr: str, timed_out: bool = False) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).strip("_").lower()


def _is_wheel_compatible_for_python(filename: str, py_major: int, py_minor: int) -> int:
    """Pure-stdlib PEP 425 wheel compatibility priority (>0 compatible, 0 incompatible)."""
    base = os.path.basename(filename)
    if not base.endswith(".whl"):
        return 0
    parts = base[:-4].split("-")
    if len(parts) < 5:
        return 0
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    if plat_tag != "any":
        if "x86_64" not in plat_tag or "musllinux" in plat_tag:
            return 0
        if "manylinux" not in plat_tag and "linux" not in plat_tag:
            return 0
    cp_exact = f"cp{py_major}{py_minor}"
    py_exact = f"py{py_major}{py_minor}"
    py_tags = set(py_tag.split("."))
    abi_tags = set(abi_tag.split("."))
    if cp_exact in py_tags and (cp_exact in abi_tags or "abi3" in abi_tags or "none" in abi_tags):
        return 4
    if "abi3" in abi_tags:
        for t in py_tags:
            if t in ("py3", py_exact, cp_exact):
                return 3
            if t.startswith(f"cp{py_major}") and t[3:].isdigit() and int(t[3:]) <= py_minor:
                return 3
    if "none" in abi_tags:
        if py_tags & {"py3", "py2", py_exact, cp_exact} or any(
            t.startswith(f"py{py_major}") and t[3:].isdigit() and int(t[3:]) <= py_minor for t in py_tags
        ):
            return 2
        if plat_tag == "any" and any(t.startswith(f"py{py_major}") and t[3:].isdigit() for t in py_tags):
            return 1
    return 0


def _is_wheel_compatible_py313(filename: str) -> bool:
    return _is_wheel_compatible_for_python(filename, 3, 13) > 0


def _write_console_script_shim(bin_dir: Path, script_name: str, spec: str) -> None:
    """Create an executable console_script wrapper inside `<venv>/bin/<script_name>`."""
    if ":" not in spec:
        return
    mod_part, attr_part = spec.split(":", 1)
    mod_clean = mod_part.strip()
    attr_clean = attr_part.strip().split("[", 1)[0].strip()
    if not mod_clean or not attr_clean or "/" in script_name or script_name.startswith("."):
        return
    target = bin_dir / script_name.strip()
    shim = (
        "#!/usr/bin/env python3\n"
        "import importlib, sys\n"
        f"_mod = importlib.import_module({mod_clean!r})\n"
        "_obj = _mod\n"
        f"for _part in {attr_clean.split('.')!r}:\n"
        "    _obj = getattr(_obj, _part)\n"
        "sys.exit(_obj())\n"
    )
    target.write_text(shim, encoding="utf-8")
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _hardlink_or_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _extract_wheel_into_env(w_path: Path, site_packages: Path, bin_dir: Path | None = None) -> None:
    """Extract a `.whl` archive directly into `site_packages` and install any scripts/entry_points."""
    extracted_dist_infos: list[Path] = []
    with zipfile.ZipFile(w_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.filename.endswith((".pyc", "/RECORD"))]
        for m in members:
            if not m.is_dir():
                existing = site_packages / m.filename
                try:
                    if existing.is_file() and existing.stat().st_nlink > 1:
                        existing.unlink()
                except OSError:
                    pass
        zf.extractall(site_packages, members=members)
        for m in members:
            top = m.filename.split("/", 1)[0]
            if top.endswith(".dist-info"):
                di = site_packages / top
                if di not in extracted_dist_infos:
                    extracted_dist_infos.append(di)

    for data_dir in list(site_packages.glob("*.data")):
        for sub_name in ("purelib", "platlib"):
            sub_dir = data_dir / sub_name
            if sub_dir.is_dir():
                for item in sub_dir.iterdir():
                    dest = site_packages / item.name
                    if not dest.exists():
                        shutil.move(str(item), str(dest))
        if bin_dir is not None:
            scripts_dir = data_dir / "scripts"
            if scripts_dir.is_dir():
                for item in scripts_dir.iterdir():
                    if item.is_file():
                        dest_b = bin_dir / item.name
                        shutil.copy2(item, dest_b)
                        txt_head = dest_b.read_bytes()[:64]
                        if txt_head.startswith(b"#!python"):
                            body = dest_b.read_bytes().split(b"\n", 1)[1] if b"\n" in dest_b.read_bytes() else b""
                            dest_b.write_bytes(b"#!/usr/bin/env python3\n" + body)
                        dest_b.chmod(dest_b.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        shutil.rmtree(data_dir, ignore_errors=True)

    if bin_dir is not None:
        for di in extracted_dist_infos:
            ep_file = di / "entry_points.txt"
            if ep_file.is_file():
                cp = configparser.ConfigParser()
                try:
                    cp.read_string(ep_file.read_text(encoding="utf-8", errors="replace"))
                    if cp.has_section("console_scripts"):
                        for s_name, s_spec in cp.items("console_scripts"):
                            _write_console_script_shim(bin_dir, s_name, s_spec)
                except Exception:
                    pass


def _find_venv_site_packages(venv_dir: Path) -> Path:
    cands = sorted((venv_dir / "lib").glob("python*/site-packages"))
    if cands:
        return cands[0]
    sp = venv_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    sp.mkdir(parents=True, exist_ok=True)
    return sp


def _ensure_base_venv_template(bundle_dir: Path | None) -> Path:
    """Build and cache a lightweight `--without-pip` base venv pre-seeded with pytest, pip, build backends & imp.py."""
    py_ver = f"py{sys.version_info.major}{sys.version_info.minor}"
    bkey = hashlib.sha256(str(bundle_dir.resolve() if bundle_dir else "default").encode("utf-8")).hexdigest()[:12]
    tmpl_dir = Path(tempfile.gettempdir()) / f"halo_swe_base_venv_{py_ver}_{bkey}"
    ready_marker = tmpl_dir / ".ready_v5"
    if ready_marker.is_file():
        return tmpl_dir
    with _BASE_VENV_LOCK:
        if ready_marker.is_file():
            return tmpl_dir
        if tmpl_dir.exists():
            shutil.rmtree(tmpl_dir, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmpl_dir)], check=True, timeout=60)
        sp = _find_venv_site_packages(tmpl_dir)
        bin_dir = tmpl_dir / "bin"
        (sp / "imp.py").write_text(IMP_SHIM_SOURCE, encoding="utf-8")

        bwrap_entry = bin_dir / "_halo_bwrap_entry.py"
        bwrap_entry.write_text(BWRAP_ENTRY_SOURCE, encoding="utf-8")
        bwrap_entry.chmod(0o755)

        # Discover offline core test-runner and PEP 517 editable build-backend wheels from bundle
        core_targets = {
            "pytest",
            "pytest_timeout",
            "pluggy",
            "iniconfig",
            "packaging",
            "editables",
            "pygments",
            "tomli",
            "pip",
            "setuptools",
            "wheel",
            "setuptools_scm",
            "vcs_versioning",
            "hatchling",
            "hatch_vcs",
            "flit_core",
            "poetry_core",
            "pdm_backend",
            "standard_telnetlib",
            "pathspec",
            "trove_classifiers",
            "pyproject_hooks",
            "calver",
            "typing_extensions",
        }
        search_dirs: list[Path] = []
        if bundle_dir is not None:
            if (bundle_dir / "wheels_pool").is_dir():
                search_dirs.append(bundle_dir / "wheels_pool")
            if (bundle_dir / "wheels").is_dir():
                search_dirs.append(bundle_dir / "wheels")
                for sub in sorted((bundle_dir / "wheels").iterdir())[:40]:
                    if sub.is_dir():
                        search_dirs.append(sub)

        best_core: dict[str, tuple[int, tuple, Path]] = {}
        for sdir in search_dirs:
            try:
                fnames = os.listdir(sdir)
            except OSError:
                continue
            for fn in fnames:
                if not fn.endswith(".whl"):
                    continue
                parts = fn[:-4].split("-")
                if len(parts) < 5:
                    continue
                np = _norm_pkg_name(parts[0])
                if np not in core_targets:
                    continue
                prio = _is_wheel_compatible_for_python(fn, sys.version_info.major, sys.version_info.minor)
                if prio <= 0:
                    continue
                vt = tuple(int(x) if x.isdigit() else x for x in re.split(r"([0-9]+)", parts[1]) if x)
                cand_key = (prio, vt)
                if np not in best_core or cand_key > (best_core[np][0], best_core[np][1]):
                    best_core[np] = (prio, vt, sdir / fn)

        for _, _, w_path in best_core.values():
            try:
                _extract_wheel_into_env(w_path, sp, bin_dir)
            except Exception:
                pass

        # Fallback to copying host pure-Python pytest/pluggy/iniconfig/packaging/pip/setuptools if bundle had none
        for mod_name in ("pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pytest_timeout", "pip", "setuptools", "pkg_resources", "wheel"):
            if not (sp / mod_name).exists() and not (sp / f"{mod_name}.py").exists():
                try:
                    import importlib.util  # noqa: PLC0415

                    spec = importlib.util.find_spec(mod_name)
                    if spec and spec.submodule_search_locations:
                        src_p = Path(list(spec.submodule_search_locations)[0])
                        shutil.copytree(src_p, sp / mod_name, dirs_exist_ok=True)
                    elif spec and spec.origin and Path(spec.origin).is_file():
                        shutil.copy2(spec.origin, sp / Path(spec.origin).name)
                except Exception:
                    pass

        pytest_bin = bin_dir / "pytest"
        if not pytest_bin.exists():
            pytest_bin.write_text("#!/usr/bin/env python3\nimport sys, pytest\nsys.exit(pytest.main())\n", encoding="utf-8")
            pytest_bin.chmod(0o755)

        if (sp / "pip").is_dir():
            for pip_name in ("pip", "pip3"):
                pip_bin = bin_dir / pip_name
                if not pip_bin.exists():
                    pip_bin.write_text(
                        "#!/usr/bin/env python3\nimport sys\nfrom pip._internal.cli.main import main\nsys.exit(main())\n",
                        encoding="utf-8",
                    )
                    pip_bin.chmod(0o755)

        ready_marker.write_text(utc_now() + "\n", encoding="utf-8")
        return tmpl_dir


def _install_editable_workspace_offline(
    workspace_dir: Path,
    venv_dir: Path,
    mod_name_hint: str | None = None,
    guest_workspace: str = "/workspace",
) -> None:
    """Zero-`pip`, zero-network editable install fallback of `workspace_dir` into `venv_dir`."""
    sp = _find_venv_site_packages(venv_dir)
    bin_dir = venv_dir / "bin"

    # 1. Determine import root(s) and prepend ahead of site-packages so edited workspace shadows any pre-extracted wheel
    pth_targets: list[str] = []
    src_dir = workspace_dir / "src"
    if src_dir.is_dir():
        has_pkg_in_src = False
        if mod_name_hint and ((src_dir / mod_name_hint).exists() or (src_dir / f"{mod_name_hint}.py").exists()):
            has_pkg_in_src = True
        else:
            for child in src_dir.iterdir():
                if (child.is_dir() and (child / "__init__.py").is_file()) or (child.is_file() and child.suffix == ".py"):
                    has_pkg_in_src = True
                    break
        if has_pkg_in_src:
            pth_targets.append(f"{guest_workspace}/src")
    pth_targets.append(guest_workspace)
    dedup_targets = list(dict.fromkeys(pth_targets))
    nspkg_hook = (
        f"import os, sys; _t = {dedup_targets!r}; "
        "sys.path[:0] = [p for p in _t if p not in sys.path]; "
        "[getattr(m, '__path__', None) is not None and os.path.isdir(os.path.join(p, *k.split('.'))) "
        "and os.path.join(p, *k.split('.')) not in m.__path__ "
        "and m.__path__.insert(0, os.path.join(p, *k.split('.'))) "
        "for k, m in list(sys.modules.items()) for p in reversed(_t)]\n"
    )
    (sp / "aaa_workspace_editable.pth").write_text(nspkg_hook, encoding="utf-8")
    (sp / "zzz_workspace_editable.pth").write_text(nspkg_hook, encoding="utf-8")

    # 2. Extract package name, version, SCM version_file targets, and entry_points
    pkg_name: str | None = None
    pkg_version: str = "0.1.0.dev0"
    entry_points: dict[str, dict[str, str]] = {}
    scm_version_files: list[str] = []

    pyproj = workspace_dir / "pyproject.toml"
    if pyproj.is_file():
        try:
            tdata = tomllib.loads(pyproj.read_text(encoding="utf-8", errors="replace"))
            proj = tdata.get("project") or {}
            if isinstance(proj.get("name"), str):
                pkg_name = proj["name"]
            if isinstance(proj.get("version"), str):
                pkg_version = proj["version"]
            scripts = proj.get("scripts") or {}
            if isinstance(scripts, dict) and scripts:
                entry_points.setdefault("console_scripts", {}).update({str(k): str(v) for k, v in scripts.items()})
            eps = proj.get("entry-points") or {}
            if isinstance(eps, dict):
                for grp, mapping in eps.items():
                    if isinstance(mapping, dict):
                        entry_points.setdefault(str(grp), {}).update({str(k): str(v) for k, v in mapping.items()})
            tool_tbl = tdata.get("tool") or {}
            scm_tbl = tool_tbl.get("setuptools_scm") or {}
            if isinstance(scm_tbl, dict):
                for vf_key in ("write_to", "version_file"):
                    if isinstance(scm_tbl.get(vf_key), str) and scm_tbl[vf_key].strip():
                        scm_version_files.append(scm_tbl[vf_key].strip())
            hatch_vcs = (((tool_tbl.get("hatch") or {}).get("build") or {}).get("hooks") or {}).get("vcs") or {}
            if isinstance(hatch_vcs, dict) and isinstance(hatch_vcs.get("version-file"), str):
                scm_version_files.append(hatch_vcs["version-file"].strip())
            poetry = tool_tbl.get("poetry") or {}
            if not pkg_name and isinstance(poetry.get("name"), str):
                pkg_name = poetry["name"]
            if pkg_version == "0.1.0.dev0" and isinstance(poetry.get("version"), str):
                pkg_version = poetry["version"]
            p_scripts = poetry.get("scripts") or {}
            if isinstance(p_scripts, dict):
                for k, v in p_scripts.items():
                    if isinstance(v, str):
                        entry_points.setdefault("console_scripts", {})[str(k)] = v
                    elif isinstance(v, dict) and isinstance(v.get("callable"), str):
                        entry_points.setdefault("console_scripts", {})[str(k)] = v["callable"]
        except Exception:
            pass

    setup_cfg = workspace_dir / "setup.cfg"
    if setup_cfg.is_file():
        cp = configparser.ConfigParser()
        try:
            cp.read_string(setup_cfg.read_text(encoding="utf-8", errors="replace"))
            if not pkg_name and cp.has_option("metadata", "name"):
                pkg_name = cp.get("metadata", "name").strip()
            if pkg_version == "0.1.0.dev0" and cp.has_option("metadata", "version"):
                raw_v = cp.get("metadata", "version").strip()
                if not raw_v.startswith(("attr:", "file:")):
                    pkg_version = raw_v
            if cp.has_section("options.entry_points"):
                for grp in cp.options("options.entry_points"):
                    raw_lines = cp.get("options.entry_points", grp)
                    for ln in raw_lines.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            entry_points.setdefault(grp.strip(), {})[k.strip()] = v.strip()
        except Exception:
            pass

    setup_py = workspace_dir / "setup.py"
    if setup_py.is_file() and (not pkg_name or not entry_points):
        try:
            tree = ast.parse(setup_py.read_text(encoding="utf-8", errors="replace"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "setup":
                    for kw in node.keywords:
                        if kw.arg == "name" and not pkg_name and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            pkg_name = kw.value.value
                        elif kw.arg == "version" and pkg_version == "0.1.0.dev0" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            pkg_version = kw.value.value
                        elif kw.arg == "entry_points" and isinstance(kw.value, ast.Dict):
                            for gk, gv in zip(kw.value.keys, kw.value.values):
                                if isinstance(gk, ast.Constant) and isinstance(gk.value, str) and isinstance(gv, (ast.List, ast.Tuple)):
                                    for elt in gv.elts:
                                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and "=" in elt.value:
                                            ek, ev = elt.value.split("=", 1)
                                            entry_points.setdefault(gk.value.strip(), {})[ek.strip()] = ev.strip()
        except Exception:
            pass

    if not pkg_name:
        pkg_name = mod_name_hint or workspace_dir.name

    # Resolve dynamic __version__ from package __init__.py when version remained placeholder or attr:
    if pkg_version.startswith(("attr:", "0.1.0.dev0")):
        cand_inits = []
        if mod_name_hint:
            cand_inits.extend([src_dir / mod_name_hint / "__init__.py", workspace_dir / mod_name_hint / "__init__.py"])
        if pkg_name:
            np_init = _norm_pkg_name(pkg_name)
            cand_inits.extend([src_dir / np_init / "__init__.py", workspace_dir / np_init / "__init__.py"])
        for init_f in cand_inits:
            if init_f.is_file():
                m_ver = re.search(r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]', init_f.read_text(encoding="utf-8", errors="replace"), re.M)
                if m_ver:
                    pkg_version = m_ver.group(1)
                    break

    safe_ver = re.sub(r"[^A-Za-z0-9._+!]", ".", pkg_version).strip(".") or "0.1.0"
    norm_self = _norm_pkg_name(pkg_name)

    # Materialize missing setuptools_scm / hatch-vcs version files (e.g. geoutils/_version.py)
    for rel_vf in scm_version_files:
        vf_path = (workspace_dir / rel_vf).resolve()
        try:
            vf_path.relative_to(workspace_dir.resolve())
        except ValueError:
            continue
        if not vf_path.exists():
            vf_path.parent.mkdir(parents=True, exist_ok=True)
            vf_path.write_text(
                f"__version__ = version = {safe_ver!r}\n__version_tuple__ = version_tuple = (0, 1, 0)\n",
                encoding="utf-8",
            )

    # Remove pre-seeded non-runner packages in site-packages that would shadow the workspace under test (e.g. pypa/wheel)
    protected_runner_mods = {"pip", "pytest", "_pytest", "pluggy", "pytest_timeout"}
    candidate_self_mods = {norm_self}
    if mod_name_hint:
        candidate_self_mods.add(_norm_pkg_name(mod_name_hint))
    for sm in sorted(candidate_self_mods):
        if not sm or sm in protected_runner_mods:
            continue
        has_in_ws = any(
            (base_d / sm / "__init__.py").is_file() or (base_d / f"{sm}.py").is_file()
            for base_d in (src_dir, workspace_dir)
            if base_d.is_dir()
        )
        if has_in_ws:
            if (sp / sm).is_dir():
                shutil.rmtree(sp / sm, ignore_errors=True)
            if (sp / f"{sm}.py").is_file():
                (sp / f"{sm}.py").unlink(missing_ok=True)
            for old_di in list(sp.glob(f"{sm}-*.dist-info")):
                shutil.rmtree(old_di, ignore_errors=True)

    dist_info = sp / f"{norm_self}-{safe_ver}.dist-info"
    if not dist_info.exists():
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: {safe_ver}\n", encoding="utf-8")
        (dist_info / "INSTALLER").write_text("halo-offline-editable\n", encoding="utf-8")
        if entry_points:
            ep_lines: list[str] = []
            for grp, mapping in entry_points.items():
                ep_lines.append(f"[{grp}]")
                for ek, ev in mapping.items():
                    ep_lines.append(f"{ek} = {ev}")
                ep_lines.append("")
            (dist_info / "entry_points.txt").write_text("\n".join(ep_lines), encoding="utf-8")

    for s_name, s_spec in entry_points.get("console_scripts", {}).items():
        _write_console_script_shim(bin_dir, s_name, s_spec)


class BwrapSandbox:
    """Zero-Docker, network-isolated Linux `bubblewrap` (`bwrap`) sandbox with per-task `--without-pip` venv."""

    is_host_sandbox = True

    def __init__(
        self,
        stage_root: Path,
        bundle_dir: Path | None = None,
        extra_env: dict[str, str] | None = None,
        use_bwrap: bool = True,
    ) -> None:
        self.stage_root = stage_root
        self.bundle_dir = bundle_dir
        self.extra_env = dict(extra_env or {})
        self.use_bwrap = use_bwrap
        self.py_version = (sys.version_info.major, sys.version_info.minor)
        self._roots: dict[str, Path] = {}

    def start(self) -> str:
        cid = f"sbx_{uuid.uuid4().hex[:12]}"
        root = self.stage_root / cid
        for sub in ("workspace", "tmp", "wheels"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        base_tmpl = _ensure_base_venv_template(self.bundle_dir)
        shutil.copytree(base_tmpl, root / "venv", symlinks=True, copy_function=_hardlink_or_copy)
        self._roots[cid] = root
        return cid

    def stop(self, cid: str) -> None:
        root = self._roots.pop(cid, None)
        if root is not None and root.exists():
            shutil.rmtree(root, ignore_errors=True)

    def get_root(self, cid: str) -> Path:
        return self._roots[cid]

    def _translate_guest_path(self, cid: str, guest_path: str) -> Path:
        root = self._roots[cid]
        gp = guest_path.strip()
        if gp == "/workspace" or gp.startswith("/workspace/"):
            rel = gp[len("/workspace") :].lstrip("/")
            return (root / "workspace" / rel) if rel else (root / "workspace")
        if gp == "/tmp" or gp.startswith("/tmp/"):
            rel = gp[len("/tmp") :].lstrip("/")
            return (root / "tmp" / rel) if rel else (root / "tmp")
        if gp == "/var/tmp" or gp.startswith("/var/tmp/"):
            rel = gp[len("/var/tmp") :].lstrip("/")
            return (root / "tmp" / rel) if rel else (root / "tmp")
        if gp == "/wheels" or gp.startswith("/wheels/"):
            rel = gp[len("/wheels") :].lstrip("/")
            return (root / "wheels" / rel) if rel else (root / "wheels")
        rel_fallback = gp.lstrip("/")
        return root / "tmp" / rel_fallback

    def copy_to(self, cid: str, src: Path, dst: str) -> None:
        host_dst = self._translate_guest_path(cid, dst)
        if dst.endswith("/") or host_dst.is_dir():
            host_dst.mkdir(parents=True, exist_ok=True)
            target = host_dst / src.name
        else:
            host_dst.parent.mkdir(parents=True, exist_ok=True)
            target = host_dst
        if src.is_dir():
            shutil.copytree(src, target, dirs_exist_ok=True)
        else:
            shutil.copy2(src, target)

    def copy_from(self, cid: str, src: str, dst: Path) -> bool:
        host_src = self._translate_guest_path(cid, src)
        if not host_src.exists():
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        if host_src.is_dir():
            shutil.copytree(host_src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(host_src, dst)
        return True

    def exec(self, cid: str, command: str, timeout: int = 120) -> ExecResult:
        root = self._roots[cid]
        ws = root / "workspace"
        tp = root / "tmp"
        wh = root / "wheels"
        venv = root / "venv"

        if self.use_bwrap:
            guest_venv = "/swe_venv"
            bwrap_mode = detect_bwrap_mode()
            ns_flags = ["--unshare-user", "--uid", "0", "--gid", "0", "--unshare-net"] if bwrap_mode == "user_net" else ["--unshare-net"]
            cmd: list[str] = ["bwrap", *ns_flags, "--die-with-parent", "--clearenv"]
            for entry in sorted(os.listdir("/")):
                if entry in {"workspace", "wheels", "swe_venv", "tmp", "proc", "dev", "sys", "root", "home", "mnt", "run", "s"}:
                    continue
                full = "/" + entry
                if os.path.islink(full):
                    cmd.extend(["--symlink", os.readlink(full), full])
                elif os.path.isdir(full):
                    cmd.extend(["--ro-bind", full, full])
            cmd.extend(
                [
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "--bind",
                    str(tp),
                    "/tmp",
                    "--bind",
                    str(ws),
                    "/workspace",
                    "--bind",
                    str(wh),
                    "/wheels",
                    "--bind",
                    str(venv),
                    guest_venv,
                    "--chdir",
                    "/workspace",
                    "--setenv",
                    "PATH",
                    f"{guest_venv}/bin:/usr/local/bin:/usr/bin:/bin",
                    "--setenv",
                    "VIRTUAL_ENV",
                    guest_venv,
                    "--setenv",
                    "HOME",
                    "/tmp",
                    "--setenv",
                    "TMPDIR",
                    "/tmp",
                    "--setenv",
                    "TEST_TMPDIR",
                    "/tmp",
                    "--setenv",
                    "LANG",
                    "C.UTF-8",
                    "--setenv",
                    "LC_ALL",
                    "C.UTF-8",
                    "--setenv",
                    "TZ",
                    "UTC",
                    "--setenv",
                    "PIP_NO_INDEX",
                    "1",
                    "--setenv",
                    "GIT_AUTHOR_NAME",
                    "Agent",
                    "--setenv",
                    "GIT_AUTHOR_EMAIL",
                    "agent@eval",
                    "--setenv",
                    "GIT_COMMITTER_NAME",
                    "Agent",
                    "--setenv",
                    "GIT_COMMITTER_EMAIL",
                    "agent@eval",
                ]
            )
            for k, v in self.extra_env.items():
                cmd.extend(["--setenv", str(k), str(v)])
            if bwrap_mode == "user_net" and (venv / "bin" / "_halo_bwrap_entry.py").is_file():
                cmd.extend([f"{guest_venv}/bin/python3", f"{guest_venv}/bin/_halo_bwrap_entry.py", command])
            else:
                cmd.extend(["/bin/sh", "-c", command])
            run_kwargs: dict[str, Any] = {}
        else:
            # Restricted container fallback when user namespaces are disabled: isolated venv + scrubbed env + rewritten /workspace -> ws
            rewritten = command.replace("/workspace", str(ws))
            env = {
                "PATH": f"{venv / 'bin'}:/usr/local/bin:/usr/bin:/bin",
                "VIRTUAL_ENV": str(venv),
                "HOME": str(tp),
                "TMPDIR": str(tp),
                "TEST_TMPDIR": str(tp),
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "TZ": "UTC",
                "PIP_NO_INDEX": "1",
                "GIT_AUTHOR_NAME": "Agent",
                "GIT_AUTHOR_EMAIL": "agent@eval",
                "GIT_COMMITTER_NAME": "Agent",
                "GIT_COMMITTER_EMAIL": "agent@eval",
            }
            env.update(self.extra_env)
            cmd = ["/bin/sh", "-c", rewritten]
            run_kwargs = {"cwd": str(ws), "env": env}

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
            **run_kwargs,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
            return ExecResult(proc.returncode, out or "", err or "", timed_out=False)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            out, err = proc.communicate()
            return ExecResult(-1, out or "", err or "", timed_out=True)


class DockerSandbox:
    is_host_sandbox = False
    py_version = (3, 13)

    def __init__(self, image: str = SANDBOX_IMAGE, extra_env: dict[str, str] | None = None) -> None:
        self.image = image
        self.extra_env = dict(extra_env or {})

    def start(self) -> str:
        cmd = [
            "docker",
            "run",
            "-d",
            "--network",
            "none",
            "--workdir",
            "/workspace",
        ]
        for k, v in self.extra_env.items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend([self.image, "sleep", "7200"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        cid = proc.stdout.strip()
        self.exec(cid, "mkdir -p /workspace /tmp /wheels", timeout=30)
        return cid

    def stop(self, cid: str) -> None:
        if cid:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, text=True, timeout=120)

    def exec(self, cid: str, command: str, timeout: int = 120) -> ExecResult:
        try:
            proc = subprocess.run(
                ["docker", "exec", cid, "/bin/sh", "-c", command],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
            return ExecResult(proc.returncode, proc.stdout or "", proc.stderr or "", timed_out=False)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecResult(-1, out, err, timed_out=True)

    def copy_to(self, cid: str, src: Path, dst: str) -> None:
        subprocess.run(["docker", "cp", str(src), f"{cid}:{dst}"], check=True, capture_output=True, timeout=180)

    def copy_from(self, cid: str, src: str, dst: Path) -> bool:
        proc = subprocess.run(["docker", "cp", f"{cid}:{src}", str(dst)], capture_output=True, timeout=120)
        return proc.returncode == 0


def build_sandbox(
    sandbox_mode: str,
    *,
    task_tmp: Path,
    bundle_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[DockerSandbox | BwrapSandbox, str]:
    backend = resolve_sandbox_backend(sandbox_mode)
    if backend == "docker":
        ensure_sandbox_docker_image(SANDBOX_IMAGE)
        return DockerSandbox(SANDBOX_IMAGE, extra_env=extra_env), "docker"
    return (
        BwrapSandbox(
            stage_root=task_tmp,
            bundle_dir=bundle_dir,
            extra_env=extra_env,
            use_bwrap=(backend == "bwrap"),
        ),
        backend,
    )


# ---------------------------------------------------------------------------
# Patch & JUnit Verification Utilities (Exact Parity with swegemma)
# ---------------------------------------------------------------------------

def _unquote_git_path(raw: str) -> str:
    s = raw.strip().split("\t", 1)[0].strip()
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        s = s[1:-1]
    if s in ("/dev/null", ""):
        return ""
    if s.startswith(("a/", "b/")):
        s = s[2:]
    return s.strip()


def extract_test_files_from_patch(test_patch: str) -> list[str]:
    files: list[str] = []
    for line in (test_patch or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r'^diff --git ("?a/.*?"?) ("?b/.*?"?)$', line.strip())
            if m:
                for grp in (m.group(2), m.group(1)):
                    p = _unquote_git_path(grp)
                    if p and p not in files:
                        files.append(p)
        elif line.startswith(("+++ b/", '+++ "b/')):
            p = _unquote_git_path(line[4:])
            if p and p not in files:
                files.append(p)
    return files


def _is_protected_test_or_config_path(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name
    if name in {
        "conftest.py",
        "pytest.ini",
        "pyproject.toml",
        "tox.ini",
        "setup.cfg",
        ".pytest.ini",
        "sitecustomize.py",
        "usercustomize.py",
        "_swegemma_stubs.py",
    }:
        return True
    if name.endswith(".pth"):
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    parts = {part.lower() for part in p.parts[:-1]}
    return bool({"tests", "test", "testing"} & parts and name.endswith(".py"))


def strip_protected_files_from_patch(patch_text: str, extra_protected_paths: list[str] | tuple[str, ...] = ()) -> str:
    if not patch_text or not patch_text.strip():
        return ""
    extra_set = {p.strip() for p in extra_protected_paths if p and p.strip()}

    def _is_protected(path_str: str) -> bool:
        if not path_str or path_str == "/dev/null":
            return False
        return path_str in extra_set or _is_protected_test_or_config_path(path_str)

    sections: list[tuple[list[str], list[str]]] = []
    cur_lines: list[str] = []
    cur_paths: list[str] = []
    in_hunk = False
    rem_old = 0
    rem_new = 0
    saw_hunk = False
    has_git_hdr = False

    def _flush() -> None:
        nonlocal cur_lines, cur_paths, in_hunk, rem_old, rem_new, saw_hunk, has_git_hdr
        if cur_lines:
            sections.append((cur_lines, cur_paths))
        cur_lines, cur_paths = [], []
        in_hunk = saw_hunk = has_git_hdr = False
        rem_old = rem_new = 0

    for raw_line in patch_text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        if line.startswith("diff --git "):
            _flush()
            has_git_hdr = True
            cur_lines.append(raw_line)
            m_git = re.match(r'^diff --git ("?a/.*?"?) ("?b/.*?"?)$', line)
            if m_git:
                for grp in (m_git.group(1), m_git.group(2)):
                    p = _unquote_git_path(grp)
                    if p:
                        cur_paths.append(p)
            continue
        if not in_hunk and line.startswith(("--- a/", '--- "a/', "--- /dev/null")) and cur_lines and (saw_hunk or not has_git_hdr):
            _flush()
        if line.startswith("@@ "):
            in_hunk = True
            saw_hunk = True
            m_hunk = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m_hunk:
                rem_old = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
                rem_new = int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1
                if rem_old <= 0 and rem_new <= 0:
                    in_hunk = False
            cur_lines.append(raw_line)
            continue
        if in_hunk:
            if line.startswith((" ", "+", "-", "\\")):
                cur_lines.append(raw_line)
                if line.startswith(" "):
                    rem_old -= 1
                    rem_new -= 1
                elif line.startswith("-"):
                    rem_old -= 1
                elif line.startswith("+"):
                    rem_new -= 1
                if rem_old <= 0 and rem_new <= 0:
                    in_hunk = False
                continue
            in_hunk = False
        cur_lines.append(raw_line)
        if not saw_hunk and line.startswith(("--- ", "+++ ")):
            p = _unquote_git_path(line[4:])
            if p:
                cur_paths.append(p)
    _flush()

    kept: list[str] = []
    for sec_lines, sec_paths in sections:
        if any(_is_protected(p) for p in sec_paths):
            continue
        kept.extend(sec_lines)
    out = "".join(kept)
    return out if out.strip() else ""


def _extract_test_functions_from_patch(test_patch: str) -> list[str]:
    if not test_patch:
        return []
    added = re.findall(r"^\+\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", test_patch, re.MULTILINE)
    if added:
        return list(dict.fromkeys(added))
    removed = set(re.findall(r"^-\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", test_patch, re.MULTILINE))
    hunk_headers = re.findall(r"^@@[^@]+@@\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\b", test_patch, re.MULTILINE)
    context_defs = re.findall(r"^ \s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", test_patch, re.MULTILINE)
    ctx_set = set(context_defs)
    combined = list(dict.fromkeys(hunk_headers + context_defs))
    return [
        fn
        for fn in combined
        if fn not in removed and not (fn not in ctx_set and (any(r.startswith(fn) for r in removed) or any(c != fn and c.startswith(fn) for c in ctx_set)))
    ]


def _node_matches_requirement(node_name: str, req: str, req_short: str, req_base: str) -> bool:
    if node_name in (req, req_short, req_base):
        return True
    short_node = node_name.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
    if short_node in (req, req_short, req_base):
        return True
    if short_node.startswith(f"{req_base}_") or short_node.startswith(f"{req_base}["):
        return True
    if len(req_base) >= 68 and short_node.startswith(req_base):
        return True
    return short_node.startswith(req_base) and short_node[len(req_base) :].isdigit()


def validate_junit_xml(
    xml_content: str,
    fail_to_pass: list[str] | tuple[str, ...] = (),
    pass_to_pass: list[str] | tuple[str, ...] = (),
    test_patch: str = "",
) -> tuple[bool, str | None]:
    if not xml_content or not xml_content.strip():
        return False, "Missing or empty JUnit XML report"
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as exc:
        return False, f"Malformed JUnit XML: {exc}"
    suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
    if not suites:
        return False, "No <testsuite> elements in JUnit XML"
    tot = sum(int(s.attrib.get("tests", 0)) for s in suites)
    fails = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errs = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skips = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    passed = tot - fails - errs - skips
    if tot <= 0 or passed <= 0:
        return False, f"No passing tests in JUnit XML (total={tot}, passed={passed}, skipped={skips})"
    if fails > 0 or errs > 0:
        return False, f"Failures/errors in JUnit XML (failures={fails}, errors={errs})"

    req_nodes = list(fail_to_pass) + list(pass_to_pass)
    if not req_nodes and test_patch:
        req_nodes = _extract_test_functions_from_patch(test_patch)
    if req_nodes:
        passed_names: set[str] = set()
        non_pass_names: set[str] = set()
        for tc in root.findall(".//testcase"):
            name = tc.attrib.get("name", "")
            cls = tc.attrib.get("classname", "")
            cands = {name}
            if "[" in name:
                cands.add(name.split("[", 1)[0])
            if cls:
                cands.update({f"{cls}::{name}", f"{cls}.{name}", f"{cls.replace('.', '/')}.py::{name}"})
            if tc.find("failure") is None and tc.find("error") is None and tc.find("skipped") is None:
                passed_names.update(cands)
            else:
                non_pass_names.update(cands)
        for req in req_nodes:
            if isinstance(req, str):
                req_short = req.split("::")[-1]
                req_base = req_short.split("[", 1)[0]
                has_p = any(_node_matches_requirement(p, req, req_short, req_base) for p in passed_names)
                has_np = any(_node_matches_requirement(np, req, req_short, req_base) for np in non_pass_names)
                if not has_p or has_np:
                    return False, f"Required test node did not pass: {req}"
    return True, None


# ---------------------------------------------------------------------------
# Wheel & Workspace Container Preparation
# ---------------------------------------------------------------------------

def _version_tuple(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"([0-9]+)", v) if x)


def _inject_wheels_into_container(
    docker: DockerSandbox | BwrapSandbox,
    cid: str,
    wheels_dir: Path | None,
    task_tmp: Path,
) -> None:
    if wheels_dir is None or not wheels_dir.is_dir():
        return
    py_maj, py_min = getattr(docker, "py_version", (3, 13))
    latest: dict[str, tuple[tuple[int, tuple], Path]] = {}
    for fname in os.listdir(wheels_dir):
        prio = _is_wheel_compatible_for_python(fname, py_maj, py_min)
        if prio <= 0:
            continue
        p = wheels_dir / fname
        parts = fname[:-4].split("-")
        pkg_norm = re.sub(r"[-_.]+", "_", parts[0]).lower()
        if pkg_norm in {"pytest", "pytest_timeout", "pytest_asyncio", "pytest_httpbin", "pytest_xdist", "pluggy", "pip", "setuptools", "wheel"}:
            # In BwrapSandbox, allow pytest plugins like pytest_asyncio/pytest_xdist/pytest_httpbin when compatible!
            if not getattr(docker, "is_host_sandbox", False) or pkg_norm in {"pytest", "pytest_timeout", "pluggy", "pip", "setuptools", "wheel"}:
                continue
        vt = _version_tuple(parts[1])
        cand_key = (prio, vt)
        if pkg_norm not in latest or cand_key > latest[pkg_norm][0]:
            latest[pkg_norm] = (cand_key, p)

    if not latest:
        return

    if isinstance(docker, BwrapSandbox):
        root = docker.get_root(cid)
        sp = _find_venv_site_packages(root / "venv")
        bin_dir = root / "venv" / "bin"
        for _, w_path in latest.values():
            try:
                _extract_wheel_into_env(w_path, sp, bin_dir)
            except Exception:
                pass
        return

    staging = task_tmp / "sp_stage"
    staging.mkdir(parents=True, exist_ok=True)
    for _, w_path in latest.values():
        try:
            _extract_wheel_into_env(w_path, staging, None)
        except Exception:
            pass

    sp_tar = task_tmp / "sp_bundle.tar"
    subprocess.run(["tar", "-cf", str(sp_tar), "-C", str(staging), "."], check=True)
    shutil.rmtree(staging, ignore_errors=True)
    docker.copy_to(cid, sp_tar, "/var/tmp/sp_bundle.tar")
    docker.exec(cid, "tar --no-same-owner -xf /var/tmp/sp_bundle.tar -C /usr/local/lib/python3.13/site-packages && rm -f /var/tmp/sp_bundle.tar", timeout=180)
    sp_tar.unlink(missing_ok=True)


def _apply_patch_in_container(docker: DockerSandbox, cid: str, patch_text: str, task_tmp: Path) -> tuple[int, str]:
    pfile = task_tmp / f"patch_{uuid.uuid4().hex[:8]}.patch"
    pfile.write_text(patch_text if patch_text.endswith("\n") else patch_text + "\n", encoding="utf-8")
    remote = f"/tmp/{pfile.name}"
    docker.copy_to(cid, pfile, remote)
    pfile.unlink(missing_ok=True)
    try:
        for cmd in (
            f"cd /workspace && git apply {shlex.quote(remote)}",
            f"cd /workspace && git apply -3 {shlex.quote(remote)}",
            f"cd /workspace && git apply --ignore-space-change --ignore-whitespace {shlex.quote(remote)}",
            f"cd /workspace && git apply --recount {shlex.quote(remote)}",
            f"cd /workspace && patch -p1 --batch --forward -i {shlex.quote(remote)}",
            f"cd /workspace && patch -p1 -l --batch --forward -i {shlex.quote(remote)}",
            f"cd /workspace && git apply -p0 {shlex.quote(remote)}",
        ):
            res = docker.exec(cid, cmd, timeout=60)
            if res.exit_code == 0:
                return 0, ""
        return 1, res.stderr or res.stdout
    finally:
        docker.exec(cid, f"rm -f {shlex.quote(remote)}", timeout=15)


def _configure_pytest_workspace(docker: DockerSandbox, cid: str, overwrite: bool = False) -> None:
    ov = "1" if overwrite else "0"
    script = (
        "import sys; from pathlib import Path; ws=Path('/workspace'); ov=sys.argv[1]=='1'; "
        "ini=ws/'pytest.ini'; ex=ini.read_text(errors='replace') if ini.exists() else ''; "
        "ini.write_text('[pytest]\\naddopts = -p no:anyio\\nnorecursedirs = .* build dist venv\\npython_classes = Test* *Test\\npython_files = test_*.py *_test.py\\nfilterwarnings =\\n    ignore::DeprecationWarning\\n    ignore::UserWarning\\n') "
        "if (ov or ('# Hermetic test discovery' not in ex and '[pytest]' not in ex)) else None; "
        "cf=ws/'conftest.py'; cex=cf.read_text(errors='replace') if cf.exists() else ''; hdr='# Hermetic test discovery hook for SWE-gemma\\n'; "
        "cf.write_text(hdr + ('\\n' + cex.replace(hdr,'').strip() if cex.strip() else '') + '\\n') "
        "if (ov or ('# Hermetic test discovery hook for SWE-gemma' not in cex and '# Standard test discovery hook for SWE-gemma' not in cex)) else None"
    )
    docker.exec(cid, f"python3 -S -c {shlex.quote(script)} {ov}", timeout=30)


def resolve_task_snapshot_and_wheels(
    bundle_dir: Path,
    tid: str,
    task_tmp: Path,
) -> tuple[Path, Path | None]:
    """Resolve offline snapshot tarball and wheel directory for `tid` across per-task, flat, archived, or manifest layouts."""
    snapshots_dir = bundle_dir / "snapshots"
    snapshot_path: Path | None = None
    for ext in (".tgz", ".tar.gz", ".tar"):
        cand = snapshots_dir / f"{tid}{ext}"
        if cand.is_file():
            snapshot_path = cand
            break
    if snapshot_path is None:
        raise FileNotFoundError(f"Snapshot missing under {snapshots_dir} for task {tid!r}")

    wheels_root = bundle_dir / "wheels"
    wheels_task_dir = wheels_root / tid
    if wheels_task_dir.is_dir() and any(p.name.endswith(".whl") for p in wheels_task_dir.iterdir() if p.is_file()):
        return snapshot_path, wheels_task_dir

    # Per-task packed wheel archive: wheels/<tid>.{tgz,tar.gz,tar,zip}
    for ext in (".tgz", ".tar.gz", ".tar", ".zip"):
        arc = wheels_root / f"{tid}{ext}"
        if arc.is_file():
            extracted_wheels = task_tmp / "task_wheels"
            _safe_extract_archive(arc, extracted_wheels)
            nested = extracted_wheels / tid
            if nested.is_dir() and any(p.name.endswith(".whl") for p in nested.iterdir() if p.is_file()):
                return snapshot_path, nested
            return snapshot_path, extracted_wheels

    # Deduplicated wheel pool with manifest: wheels_manifest.json or wheels/manifest.json
    for manifest_cand in (bundle_dir / "wheels_manifest.json", wheels_root / "manifest.json"):
        if manifest_cand.is_file():
            manifest = json.loads(manifest_cand.read_text(encoding="utf-8"))
            wheel_list = manifest.get(tid)
            if isinstance(wheel_list, list) and wheel_list:
                pool_dir = (bundle_dir / "wheels_pool") if (bundle_dir / "wheels_pool").is_dir() else wheels_root
                staged_wheels = task_tmp / "task_wheels"
                staged_wheels.mkdir(parents=True, exist_ok=True)
                for w_name in wheel_list:
                    safe_name = Path(str(w_name)).name
                    src_whl = pool_dir / safe_name
                    if src_whl.is_file():
                        dst_whl = staged_wheels / safe_name
                        if not dst_whl.exists():
                            try:
                                os.link(src_whl, dst_whl)
                            except OSError:
                                shutil.copy2(src_whl, dst_whl)
                return snapshot_path, staged_wheels

    # Flat wheel directory: wheels/*.whl
    if wheels_root.is_dir() and any(p.name.endswith(".whl") for p in wheels_root.iterdir() if p.is_file()):
        return snapshot_path, wheels_root

    return snapshot_path, None


def _prepare_task_container(
    docker: DockerSandbox | BwrapSandbox,
    cid: str,
    task: dict[str, Any],
    bundle_dir: Path,
    task_tmp: Path,
    *,
    is_agent_container: bool,
) -> None:
    tid = str(task.get("instance_id") or task.get("task_id") or task["id"])
    repo = str(task.get("repo") or "")
    snapshot_path, resolved_wheels = resolve_task_snapshot_and_wheels(bundle_dir, tid, task_tmp)

    mod_name: str | None = None
    modules_path = bundle_dir / "modules.json"
    if modules_path.is_file():
        mtable = json.loads(modules_path.read_text(encoding="utf-8"))
        mentry = mtable.get(tid) or {}
        mod_name = mentry.get("module")

    if isinstance(docker, BwrapSandbox):
        root = docker.get_root(cid)
        _safe_extract_archive(snapshot_path, root / "workspace")
        git_info = root / "workspace" / ".git" / "info"
        git_info.mkdir(parents=True, exist_ok=True)
        excl = git_info / "exclude"
        prev_excl = excl.read_text(encoding="utf-8", errors="replace") if excl.is_file() else ""
        excl.write_text(
            prev_excl + "\n__pycache__/\n*.pyc\n.pytest_cache/\n*.egg-info/\nbuild/\ndist/\n.coverage\n.adk_exec_*.py\n",
            encoding="utf-8",
        )
        _inject_wheels_into_container(docker, cid, resolved_wheels, task_tmp)

        if resolved_wheels and resolved_wheels.is_dir():
            py_maj, py_min = docker.py_version
            for whl in resolved_wheels.glob("*.whl"):
                if _is_wheel_compatible_for_python(whl.name, py_maj, py_min) > 0:
                    dst_w = root / "wheels" / whl.name
                    if not dst_w.exists():
                        try:
                            os.link(whl, dst_w)
                        except OSError:
                            shutil.copy2(whl, dst_w)

        guest_ws = "/workspace" if docker.use_bwrap else str(root / "workspace")
        guest_wh = "/wheels" if docker.use_bwrap else str(root / "wheels")
        pip_ed = docker.exec(
            cid,
            f"python3 -m pip install --no-index --find-links={shlex.quote(guest_wh)} --no-build-isolation --no-deps -e {shlex.quote(guest_ws)}",
            timeout=120,
        )

        setup_script = bundle_dir / "sandbox" / "setup.py"
        if not setup_script.is_file():
            setup_script = bundle_dir / "setup.py"
        if setup_script.is_file():
            docker.copy_to(cid, setup_script, "/tmp/setup.py")
            docker.exec(cid, f"python3 /tmp/setup.py --fast-path {shlex.quote(repo)} && rm -f /tmp/setup.py", timeout=180)

        setup_prof_path = bundle_dir / "setup-profile.json"
        if setup_prof_path.is_file():
            sprof = json.loads(setup_prof_path.read_text(encoding="utf-8"))
            if tid in set(sprof.get("required_admitted_task_ids") or ()):
                pip_ed2 = docker.exec(
                    cid,
                    f"python3 -m pip install --no-index --find-links={shlex.quote(guest_wh)} --no-build-isolation --no-deps -e {shlex.quote(guest_ws)}",
                    timeout=120,
                )
                if pip_ed2.exit_code == 0:
                    pip_ed = pip_ed2

        _install_editable_workspace_offline(
            root / "workspace",
            root / "venv",
            mod_name_hint=mod_name,
            guest_workspace=guest_ws,
        )

        qual_prof_path = bundle_dir / "qualification-profile.json"
        if qual_prof_path.is_file():
            qprof = json.loads(qual_prof_path.read_text(encoding="utf-8"))
            tenacity_ids = set((qprof.get("evaluation_setup_rules") or {}).get("tenacity_task_ids") or ())
            if tid in tenacity_ids and resolved_wheels and resolved_wheels.is_dir():
                sp = _find_venv_site_packages(root / "venv")
                for whl in resolved_wheels.glob("pytest_timeout-*.whl"):
                    try:
                        _extract_wheel_into_env(whl, sp, root / "venv" / "bin")
                    except Exception:
                        pass

        _configure_pytest_workspace(docker, cid, overwrite=False)
        commit_msg = "baseline" if is_agent_container else "eval_baseline"
        docker.exec(
            cid,
            f'cd /workspace && git add -A && git commit -m "{commit_msg}" --allow-empty -q && git tag -f _swegemma_baseline',
            timeout=60,
        )
        return

    docker.copy_to(cid, snapshot_path, f"/tmp/{snapshot_path.name}")
    ext = docker.exec(
        cid,
        f"(tar --no-same-owner -I pigz -xf /tmp/{snapshot_path.name} -C /workspace 2>/dev/null || tar --no-same-owner -xzf /tmp/{snapshot_path.name} -C /workspace || tar --no-same-owner -xf /tmp/{snapshot_path.name} -C /workspace) && rm -f /tmp/{snapshot_path.name}",
        timeout=180,
    )
    if ext.exit_code != 0:
        raise RuntimeError(f"Failed extracting {snapshot_path.name}: {ext.stderr or ext.stdout}")

    docker.exec(
        cid,
        'mkdir -p /workspace/.git/info && printf "__pycache__/\\n*.pyc\\n.pytest_cache/\\n*.egg-info/\\nbuild/\\ndist/\\n.coverage\\n.adk_exec_*.py\\n" >> /workspace/.git/info/exclude',
        timeout=30,
    )

    _inject_wheels_into_container(docker, cid, resolved_wheels, task_tmp)

    docker.exec(
        cid,
        "pip install --no-index --find-links=/wheels --no-build-isolation --no-deps -e /workspace 2>/dev/null || true",
        timeout=120,
    )

    setup_script = bundle_dir / "sandbox" / "setup.py"
    if not setup_script.is_file():
        setup_script = bundle_dir / "setup.py"
    if setup_script.is_file():
        docker.copy_to(cid, setup_script, "/tmp/setup.py")
        docker.exec(cid, f"python3 /tmp/setup.py --fast-path {shlex.quote(repo)} && rm -f /tmp/setup.py", timeout=180)

    # External124 bundle profile hooks (editable post-setup & tenacity pytest-timeout wheel)
    setup_prof_path = bundle_dir / "setup-profile.json"
    if setup_prof_path.is_file():
        sprof = json.loads(setup_prof_path.read_text(encoding="utf-8"))
        if tid in set(sprof.get("required_admitted_task_ids") or ()):
            if resolved_wheels and resolved_wheels.is_dir():
                docker.copy_to(cid, resolved_wheels, "/wheels_task")
                docker.exec(cid, "cp -f /wheels_task/*.whl /wheels/ 2>/dev/null || true; rm -rf /wheels_task", timeout=60)
            docker.exec(
                cid,
                "pip install --no-index --find-links=/wheels --no-build-isolation --no-deps -e /workspace",
                timeout=120,
            )

    qual_prof_path = bundle_dir / "qualification-profile.json"
    if qual_prof_path.is_file():
        qprof = json.loads(qual_prof_path.read_text(encoding="utf-8"))
        tenacity_ids = set((qprof.get("evaluation_setup_rules") or {}).get("tenacity_task_ids") or ())
        if tid in tenacity_ids and resolved_wheels and resolved_wheels.is_dir():
            for whl in resolved_wheels.glob("pytest_timeout-2.1.0-*.whl"):
                docker.copy_to(cid, whl, f"/tmp/{whl.name}")
                docker.exec(cid, f"python3 -m pip install --no-index --no-deps --force-reinstall /tmp/{whl.name} && rm -f /tmp/{whl.name}", timeout=60)

    _configure_pytest_workspace(docker, cid, overwrite=False)

    # Ensure workspace import visibility via .pth when modules.json is provided and no editable .egg-info installed
    if mod_name:
        pth_cmd = (
            "python3 -S -c \"import pathlib; ws=pathlib.Path('/workspace'); sp=pathlib.Path('/usr/local/lib/python3.13/site-packages'); "
            f"target = str(ws/'src') if (ws/'src'/{mod_name!r}).exists() or (ws/'src'/{(mod_name + '.py')!r}).exists() else str(ws); "
            "(sp/'_workspace_editable.pth').write_text(target + '\\n')\""
        )
        docker.exec(cid, pth_cmd, timeout=30)

    commit_msg = "baseline" if is_agent_container else "eval_baseline"
    docker.exec(
        cid,
        f'cd /workspace && git add -A && git commit -m "{commit_msg}" --allow-empty -q && git tag -f _swegemma_baseline',
        timeout=60,
    )


# ---------------------------------------------------------------------------
# Flexible File Replacement (`edit_file` exact -> line-trimmed fallback)
# ---------------------------------------------------------------------------

def _apply_edit_replacement(content: str, old_string: str, new_string: str, filepath: str, allow_multiple: bool) -> tuple[str, int, str, str]:
    if not old_string:
        raise ValueError("old_string cannot be empty.")
    cnt = content.count(old_string)
    strategy = "exact"
    if cnt == 1 or (cnt > 1 and allow_multiple):
        new_content = content.replace(old_string, new_string) if allow_multiple else content.replace(old_string, new_string, 1)
        occ = cnt if allow_multiple else 1
    elif cnt > 1:
        raise ValueError(f"Target string occurs {cnt} times in {filepath}. Please provide more surrounding context.")
    else:
        # Flexible line-trimmed match
        src_lines = content.splitlines(keepends=True)
        old_lines = [ln.strip() for ln in old_string.splitlines()]
        if not old_lines:
            raise ValueError(f"old_string was not found in {filepath}.")
        matches: list[int] = []
        n_old = len(old_lines)
        for i in range(len(src_lines) - n_old + 1):
            if all(src_lines[i + j].strip() == old_lines[j] for j in range(n_old)):
                matches.append(i)
        if not matches:
            raise ValueError(f"old_string was not found in {filepath}.")
        if len(matches) > 1 and not allow_multiple:
            raise ValueError(f"Target string flexibly matches {len(matches)} locations in {filepath}. Please provide more surrounding context.")
        strategy = "flexible"
        new_lines_out: list[str] = []
        last_idx = 0
        chosen = matches if allow_multiple else matches[:1]
        rep_text = new_string if (not new_string or new_string.endswith("\n")) else new_string + "\n"
        for m_idx in chosen:
            new_lines_out.extend(src_lines[last_idx:m_idx])
            new_lines_out.append(rep_text)
            last_idx = m_idx + n_old
        new_lines_out.extend(src_lines[last_idx:])
        new_content = "".join(new_lines_out)
        occ = len(chosen)

    diff = "".join(
        difflib.unified_diff(
            content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{filepath}",
            tofile=f"b/{filepath}",
        )
    )
    return new_content, occ, strategy, diff


# ---------------------------------------------------------------------------
# Verification Container (Container B)
# ---------------------------------------------------------------------------

def verify_patch_standalone(
    task: dict[str, Any],
    bundle_dir: Path,
    agent_patch: str,
    task_tmp: Path,
    *,
    sandbox_mode: str = "auto",
) -> dict[str, Any]:
    """Grade `agent_patch` in a clean verification sandbox (Container B: `bwrap` primary, `local-venv`, or `docker`)."""
    t0 = time.monotonic()
    task_tmp.mkdir(parents=True, exist_ok=True)
    tid = str(task.get("instance_id") or task.get("task_id") or task["id"])
    repo = str(task.get("repo") or "")
    test_patch = str(task.get("test_patch") or "")
    fail_to_pass = task.get("FAIL_TO_PASS") or ()
    pass_to_pass = task.get("PASS_TO_PASS") or ()
    if isinstance(fail_to_pass, str):
        try:
            fail_to_pass = json.loads(fail_to_pass)
        except Exception:
            fail_to_pass = [fail_to_pass] if fail_to_pass.strip() else []
    if isinstance(pass_to_pass, str):
        try:
            pass_to_pass = json.loads(pass_to_pass)
        except Exception:
            pass_to_pass = [pass_to_pass] if pass_to_pass.strip() else []

    extra_env: dict[str, str] = {}
    qual_prof_path = bundle_dir / "qualification-profile.json"
    if qual_prof_path.is_file():
        qprof = json.loads(qual_prof_path.read_text(encoding="utf-8"))
        if tid in set((qprof.get("evaluation_setup_rules") or {}).get("tenacity_task_ids") or ()):
            extra_env["PYTEST_ADDOPTS"] = "-p timeout --timeout=30 --timeout-method=signal"

    docker, backend_used = build_sandbox(sandbox_mode, task_tmp=task_tmp, bundle_dir=bundle_dir, extra_env=extra_env)
    cid = docker.start()
    try:
        _prepare_task_container(docker, cid, task, bundle_dir, task_tmp, is_agent_container=False)
        target_test_files = list(task.get("test_files") or []) or extract_test_files_from_patch(test_patch)
        effective_patch = strip_protected_files_from_patch(agent_patch, extra_protected_paths=target_test_files)

        if effective_patch.strip():
            rc_apply, err_apply = _apply_patch_in_container(docker, cid, effective_patch, task_tmp)
            if rc_apply != 0:
                return {
                    "resolved": False,
                    "test_exit_code": rc_apply,
                    "effective_patch_bytes": len(effective_patch),
                    "sandbox_backend": backend_used,
                    "error": f"Failed to apply agent patch: {err_apply[:300]}",
                    "duration_seconds": round(time.monotonic() - t0, 2),
                }

        # Reset protected test and config files before applying sealed test_patch
        files_to_reset = list(
            dict.fromkeys(
                target_test_files
                + ["conftest.py", "pytest.ini", "sitecustomize.py", "usercustomize.py", "_swegemma_stubs.py"]
            )
        )
        quoted_reset = " ".join(shlex.quote(p) for p in files_to_reset if p)
        if quoted_reset:
            docker.exec(
                cid,
                f"cd /workspace && git checkout HEAD -- {quoted_reset} 2>/dev/null || true; git clean -f -- {quoted_reset} 2>/dev/null || true",
                timeout=30,
            )

        if test_patch.strip():
            rc_tp, err_tp = _apply_patch_in_container(docker, cid, test_patch, task_tmp)
            if rc_tp != 0:
                return {
                    "resolved": False,
                    "test_exit_code": -1,
                    "effective_patch_bytes": len(effective_patch),
                    "sandbox_backend": backend_used,
                    "error": f"Failed to apply test_patch: {err_tp[:300]}",
                    "duration_seconds": round(time.monotonic() - t0, 2),
                }

        setup_script = bundle_dir / "sandbox" / "setup.py"
        if setup_script.is_file():
            docker.copy_to(cid, setup_script, "/tmp/setup.py")
            docker.exec(cid, f"python3 /tmp/setup.py --fast-path {shlex.quote(repo)} && rm -f /tmp/setup.py", timeout=180)
        _configure_pytest_workspace(docker, cid, overwrite=True)

        pytest_targets = [p for p in target_test_files if Path(p).name != "conftest.py" and p.endswith(".py")] or target_test_files
        targets_str = " ".join(shlex.quote(p) for p in pytest_targets) if pytest_targets else "."
        junit_xml = f"/tmp/_swegemma_junit_{uuid.uuid4().hex[:12]}.xml"
        pytest_cmd = (
            f"cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest {targets_str} "
            f'--junitxml={junit_xml} -p no:anyio -o timeout=0 -o python_classes="Test* *Test" -q'
        )
        test_res = docker.exec(cid, pytest_cmd, timeout=300)
        resolved = test_res.exit_code == 0
        err_msg: str | None = None
        if resolved:
            xml_res = docker.exec(cid, f"cat {junit_xml} 2>/dev/null || true", timeout=30)
            stdout_low = (test_res.stdout or "").lower()
            stdout_invalid = (
                bool(re.search(r"\b0 passed\b", stdout_low))
                or "no tests ran" in stdout_low
                or "collected 0 items" in stdout_low
                or (stdout_low.strip() != "" and "passed" not in stdout_low)
            )
            j_ok, j_reason = validate_junit_xml(
                xml_res.stdout or "",
                fail_to_pass=fail_to_pass,
                pass_to_pass=pass_to_pass,
                test_patch=test_patch,
            )
            if not j_ok:
                resolved = False
                err_msg = j_reason
            elif stdout_invalid:
                resolved = False
                err_msg = "Pytest stdout summary indicates zero passing tests"
        else:
            err_msg = ((test_res.stderr or "") + "\n" + (test_res.stdout or "")).strip()[-300:] or None
        return {
            "resolved": resolved,
            "test_exit_code": test_res.exit_code,
            "effective_patch_bytes": len(effective_patch),
            "sandbox_backend": backend_used,
            "error": err_msg,
            "duration_seconds": round(time.monotonic() - t0, 2),
        }
    finally:
        docker.stop(cid)


# ---------------------------------------------------------------------------
# Initial Prompt & Agent Execution Loop (Container A)
# ---------------------------------------------------------------------------

def _build_initial_user_prompt(task: dict[str, Any], workspace_tree: str) -> str:
    repo = str(task.get("repo") or "")
    problem = str(task.get("problem_statement") or "")
    hints = str(task.get("hints_text") or "").strip()
    parts = [f"You are evaluating a software engineering task for repository {repo}.\n\nProblem Statement:\n{problem}\n"]
    if hints:
        parts.append(f"## Hints:\n{hints}\n")
    parts.append(
        "## Task Budget (Session terminates when any budget is exhausted)\n"
        "- Time allowance: 5 minutes\n"
        "- Tool calls allowance: 20 calls\n"
        "- Max loop iterations: 50 turns\n"
    )
    parts.append(
        "## Execution Environment Rules\n"
        "- Single command timeout: 120 seconds (commands exceeding this fail without ending the session)\n"
        "- Command output limit: 5000 characters\n"
        "- File view limit: 150 lines per read_file call\n"
        "- File character limit: 10000 characters per read_file call\n"
        "- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.\n"
    )
    parts.append(
        "## Instructions:\n"
        "0. All source code is under `/workspace`. Do NOT search outside `/workspace` (e.g. `/usr/`, `/wheels/`, system site-packages). If imports fail, the issue is in the source code under `/workspace`, not in missing system packages.\n"
        "1. Analyze the problem statement and any provided hints carefully to identify all requested script paths, CLI subcommands, or Python modules.\n"
        "2. Inspect existing codebase conventions and test files before making edits.\n"
        "3. Verify your implementation using targeted tests or inline assertions before submitting.\n"
        "4. Call submit_patch only after your implementation is complete and verified.\n"
        "5. As your final action, you must return a text-only response reporting your completion to terminate the session."
    )
    if workspace_tree.strip():
        parts.append(
            "## Workspace Layout\n"
            "The repository is located at `/workspace`. Here is the directory tree (up to 3 levels):\n"
            f"```\n{workspace_tree.strip()}\n```\n"
        )
    return "\n".join(parts)


def _resolve_rel_workspace_path(filepath: str) -> str:
    s = (filepath or "").strip()
    if s == "/workspace":
        raise ValueError("Refers to /workspace directory, not a file.")
    if s.startswith("/workspace/"):
        s = s[len("/workspace/") :]
    if s.startswith("/") or ".." in Path(s).parts:
        raise ValueError(f"Path '{filepath}' escapes /workspace.")
    if not s:
        raise ValueError("Empty filepath.")
    return s


def _call_vllm_tool_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    seed_val: int,
) -> dict[str, Any]:
    chat_url = base_url.rstrip("/") + "/chat/completions"
    tok_url = base_url.rstrip("/").removesuffix("/v1") + "/tokenize"
    ptoks = 8192
    try:
        t_req = urllib.request.Request(
            tok_url,
            data=json.dumps({"model": model, "messages": messages, "tools": TOOL_SCHEMAS, "add_generation_prompt": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(t_req, timeout=30) as resp:
            ptoks = int(json.loads(resp.read().decode("utf-8")).get("count") or 8192)
    except Exception:
        ptoks = max(2048, len(json.dumps(messages)) // 3)

    max_out = max(512, min(8192, 32768 - ptoks))
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": max_out,
        "seed": seed_val,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": 1024,
    }
    raw = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                chat_url,
                data=raw,
                headers={"Content-Type": "application/json", "User-Agent": "HaloStandaloneSWE/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return (body.get("choices") or [{}])[0].get("message") or {}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def run_single_task_standalone(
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
    sandbox_mode: str = "auto",
) -> dict[str, Any]:
    task = json.loads(task_line)
    w_seed = wire_seed(seed, task_id)
    task_tmp = native_stage_root / "standalone_tmp" / task_id
    if task_tmp.exists():
        shutil.rmtree(task_tmp, ignore_errors=True)
    task_tmp.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    tool_calls_used = 0
    llm_calls_used = 0
    max_tool_calls = 20
    max_turns = 50
    submitted_patch: str | None = None
    patch_submitted = False
    ended_by = "finished"
    agent_error: str | None = None

    extra_env: dict[str, str] = {}
    qual_prof_path = bundle_dir / "qualification-profile.json"
    if qual_prof_path.is_file():
        qprof = json.loads(qual_prof_path.read_text(encoding="utf-8"))
        if task_id in set((qprof.get("evaluation_setup_rules") or {}).get("tenacity_task_ids") or ()):
            extra_env["PYTEST_ADDOPTS"] = "-p timeout --timeout=30 --timeout-method=signal"

    target_test_files = list(task.get("test_files") or []) or extract_test_files_from_patch(str(task.get("test_patch") or ""))
    docker, backend_used = build_sandbox(sandbox_mode, task_tmp=task_tmp, bundle_dir=bundle_dir, extra_env=extra_env)
    cid = ""
    raw_patch = ""
    try:
        cid = docker.start()
        _prepare_task_container(docker, cid, task, bundle_dir, task_tmp, is_agent_container=True)

        prune_clauses = " ".join(f'-not -path "./{d}/*"' for d in _PRUNED_TOP_DIRS)
        tree_cmd = (
            "cd /workspace && find . -mindepth 1 -maxdepth 3 "
            '-not -path "./.*" -not -name ".*" '
            '-not -name "*.pyc" -not -name "__pycache__" -not -path "*/__pycache__/*" '
            '-not -path "./*.egg-info*" '
            f"{prune_clauses} | awk -F/ '{{print NF, $0}}' | sort -n -k1,1 -k2 | head -200 | cut -d' ' -f2- | sort"
        )
        tree_res = docker.exec(cid, tree_cmd, timeout=30)
        user_prompt = _build_initial_user_prompt(task, tree_res.stdout or "")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        session_t0 = time.monotonic()
        deadline = session_t0 + real_minutes * 60.0

        while llm_calls_used < max_turns:
            if time.monotonic() >= deadline:
                ended_by = "time_limit"
                agent_error = "Session time budget exhausted"
                break

            choice_msg = _call_vllm_tool_turn(base_url, served_model, messages, wire_seed(w_seed, f"turn_{llm_calls_used}"))
            llm_calls_used += 1

            raw_tcs = choice_msg.get("tool_calls") or []
            wire_tcs = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                args_raw = fn.get("arguments")
                if not isinstance(args_raw, str):
                    args_raw = json.dumps(args_raw if args_raw is not None else {}, ensure_ascii=False)
                wire_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{llm_calls_used}_{idx}"),
                        "type": "function",
                        "function": {"name": str(fn.get("name") or ""), "arguments": args_raw},
                    }
                )
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": choice_msg.get("content") if (choice_msg.get("content") or not wire_tcs) else None,
            }
            reasoning = choice_msg.get("reasoning_content") or choice_msg.get("reasoning")
            if reasoning:
                asst_msg["reasoning_content"] = str(reasoning)
            if wire_tcs:
                asst_msg["tool_calls"] = wire_tcs
            messages.append(asst_msg)

            if not wire_tcs:
                if not patch_submitted:
                    ended_by = "no_submit"
                break

            budget_exhausted = False
            for tc in wire_tcs:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"]) if tc["function"]["arguments"].strip() else {}
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except ValueError:
                    fn_args = {}

                is_free = fn_name in ("submit_patch", "get_status")
                if not is_free:
                    if tool_calls_used >= max_tool_calls:
                        ended_by = "call_limit"
                        agent_error = f"Exceeded tool call budget ({max_tool_calls} calls)"
                        budget_exhausted = True
                        break
                    tool_calls_used += 1

                if fn_name == "run_command":
                    rem_s = max(5, min(120, int(deadline - time.monotonic())))
                    r_exec = docker.exec(cid, str(fn_args.get("command") or ""), timeout=rem_s)
                    if r_exec.timed_out:
                        resp_obj = {"status": "error", "error_type": "TimeoutExceeded", "error_message": f"Command timed out after {rem_s} seconds"}
                    elif r_exec.exit_code != 0:
                        resp_obj = {
                            "status": "error",
                            "error_type": "CommandError",
                            "error_message": (r_exec.stderr or r_exec.stdout)[:5000],
                            "details": {"stdout": r_exec.stdout[:5000], "stderr": r_exec.stderr[:5000], "exit_code": r_exec.exit_code},
                        }
                    else:
                        resp_obj = {"status": "ok", "stdout": r_exec.stdout[:5000], "stderr": r_exec.stderr[:5000], "exit_code": 0}
                elif fn_name == "read_file":
                    try:
                        rel_fp = _resolve_rel_workspace_path(str(fn_args.get("filepath") or ""))
                        local_f = task_tmp / f"rf_{uuid.uuid4().hex[:8]}"
                        if not docker.copy_from(cid, f"/workspace/{rel_fp}", local_f):
                            raise FileNotFoundError(f"File '{rel_fp}' not found in workspace.")
                        text = local_f.read_text(encoding="utf-8", errors="replace")
                        local_f.unlink(missing_ok=True)
                        lines = text.splitlines()
                        tot_l = len(lines)
                        if tot_l == 0:
                            resp_obj = {"status": "ok", "filepath": rel_fp, "content": "", "start_line": 1, "end_line": 0, "total_lines": 0, "is_truncated": False}
                        else:
                            sl = max(1, int(fn_args["start_line"])) if fn_args.get("start_line") is not None else 1
                            el = min(tot_l, int(fn_args["end_line"])) if fn_args.get("end_line") is not None else tot_l
                            if sl > el:
                                resp_obj = {"status": "error", "error_type": "ValueError", "error_message": f"start_line ({sl}) > end_line ({el})"}
                            else:
                                trunc = False
                                if (el - sl + 1) > 150:
                                    el = sl + 149
                                    trunc = True
                                snip = "\n".join(lines[sl - 1 : el])
                                if len(snip) > 10000:
                                    snip = snip[:10000]
                                    trunc = True
                                resp_obj = {"status": "ok", "filepath": rel_fp, "content": snip, "start_line": sl, "end_line": el, "total_lines": tot_l, "is_truncated": trunc}
                    except Exception as exc:
                        resp_obj = {"status": "error", "error_type": "FileReadError", "error_message": str(exc)}
                elif fn_name == "write_file":
                    try:
                        rel_fp = _resolve_rel_workspace_path(str(fn_args.get("filepath") or ""))
                        content_str = str(fn_args.get("content") or "")
                        dest_in_c = Path("/workspace") / rel_fp
                        local_f = task_tmp / dest_in_c.name
                        local_f.write_text(content_str, encoding="utf-8")
                        docker.exec(cid, f"mkdir -p {shlex.quote(str(dest_in_c.parent))}", timeout=15)
                        docker.copy_to(cid, local_f, f"{dest_in_c.parent}/")
                        local_f.unlink(missing_ok=True)
                        resp_obj = {"status": "ok", "filepath": rel_fp, "size": len(content_str)}
                    except Exception as exc:
                        resp_obj = {"status": "error", "error_type": "FileWriteError", "error_message": str(exc)}
                elif fn_name == "edit_file":
                    try:
                        rel_fp = _resolve_rel_workspace_path(str(fn_args.get("filepath") or ""))
                        dest_in_c = Path("/workspace") / rel_fp
                        local_f = task_tmp / f"ef_{uuid.uuid4().hex[:8]}_{dest_in_c.name}"
                        if not docker.copy_from(cid, str(dest_in_c), local_f):
                            raise FileNotFoundError(f"File '{rel_fp}' not found in workspace.")
                        orig = local_f.read_text(encoding="utf-8", errors="replace")
                        new_c, occ, strat, udiff = _apply_edit_replacement(
                            orig,
                            str(fn_args.get("old_string") or ""),
                            str(fn_args.get("new_string") or ""),
                            rel_fp,
                            bool(fn_args.get("allow_multiple", False)),
                        )
                        out_f = task_tmp / dest_in_c.name
                        out_f.write_text(new_c, encoding="utf-8")
                        docker.copy_to(cid, out_f, f"{dest_in_c.parent}/")
                        local_f.unlink(missing_ok=True)
                        out_f.unlink(missing_ok=True)
                        resp_obj = {"status": "ok", "filepath": rel_fp, "occurrences": occ, "strategy": strat, "diff": udiff[:5000], "is_truncated": len(udiff) > 5000}
                    except Exception as exc:
                        resp_obj = {"status": "error", "error_type": "FileEditError", "error_message": str(exc)}
                elif fn_name == "get_status":
                    elapsed_s = round(time.monotonic() - session_t0, 1)
                    resp_obj = {
                        "status": "ok",
                        "tool_calls_used": tool_calls_used,
                        "tool_calls_remaining": max(0, max_tool_calls - tool_calls_used),
                        "max_tool_calls": max_tool_calls,
                        "patch_submitted": patch_submitted,
                        "patch_size": len(submitted_patch or ""),
                        "time_seconds_remaining": max(0.0, round(300.0 - elapsed_s, 1)),
                        "max_time_minutes": 5,
                        "agent_elapsed_seconds": elapsed_s,
                        "max_turns": max_turns,
                    }
                elif fn_name == "submit_patch":
                    docker.exec(cid, "cd /workspace && git add -N .", timeout=30)
                    dres = docker.exec(cid, "cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)", timeout=60)
                    cleaned = strip_protected_files_from_patch(dres.stdout or "", extra_protected_paths=target_test_files)
                    submitted_patch = cleaned
                    patch_submitted = True
                    resp_obj = {"status": "ok", "patch_size": len(cleaned), "files_changed": cleaned.count("diff --git")}
                elif fn_name in ("get_code_neighbors", "search_similar_code", "get_code_subgraph"):
                    resp_obj = {"status": "error", "error_type": "GraphLookupError", "error_message": "Precomputed code graph index not available for this repository; use grep via run_command."}
                else:
                    resp_obj = {"status": "error", "error_type": "UnknownTool", "error_message": f"Unknown tool: {fn_name}"}

                if not is_free and (max_tool_calls - tool_calls_used) <= 10 and "budget_warning" not in resp_obj:
                    rem_calls = max(0, max_tool_calls - tool_calls_used)
                    resp_obj["budget_warning"] = (
                        f"Only {rem_calls} tool call(s) remaining ({tool_calls_used}/{max_tool_calls} used). "
                        "Finalize your edits and call submit_patch soon."
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(resp_obj, ensure_ascii=False),
                    }
                )

            if budget_exhausted:
                break
        else:
            ended_by = "turn_limit"

        if patch_submitted and submitted_patch is not None:
            raw_patch = submitted_patch
        else:
            docker.exec(cid, "cd /workspace && git add -N .", timeout=30)
            dres = docker.exec(cid, "cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)", timeout=60)
            raw_patch = strip_protected_files_from_patch(dres.stdout or "", extra_protected_paths=target_test_files)
    except Exception as exc:
        shutil.rmtree(task_tmp, ignore_errors=True)
        row = {
            "task_id": task_id,
            "outcome": "software_error",
            "ended_by": "error",
            "graded": False,
            "resolved": None,
            "patch_bytes": 0,
            "tool_calls": tool_calls_used,
            "llm_calls": llm_calls_used,
            "test_exit_code": None,
            "wire_seed": w_seed,
            "wall_seconds": round(time.monotonic() - t0, 1),
            "process_exit": 1,
            "removed_containers": 1 if cid else 0,
            "error": f"Standalone runner error: {exc}"[:400],
            "finished_utc": utc_now(),
        }
        with _WRITE_LOCK:
            with (output_dir / "results.jsonl").open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row) + "\n")
        return row
    finally:
        if cid:
            docker.stop(cid)

    # Phase 2: Grade in clean Container B
    verdict = verify_patch_standalone(task, bundle_dir, raw_patch, task_tmp, sandbox_mode=sandbox_mode)
    shutil.rmtree(task_tmp, ignore_errors=True)

    resolved = bool(verdict["resolved"])
    patch_bytes = int(verdict["effective_patch_bytes"])
    if resolved:
        outcome = "pass"
    elif ended_by in ("time_limit", "call_limit"):
        outcome = ended_by
    elif ended_by == "turn_limit":
        outcome = "call_limit"
    elif patch_bytes == 0:
        outcome = "no_patch"
    else:
        outcome = "failed_repair"

    row = {
        "task_id": task_id,
        "outcome": outcome,
        "ended_by": ended_by,
        "graded": True,
        "resolved": resolved,
        "patch_bytes": patch_bytes,
        "tool_calls": tool_calls_used,
        "llm_calls": llm_calls_used,
        "test_exit_code": verdict["test_exit_code"],
        "sandbox_backend": backend_used,
        "wire_seed": w_seed,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "process_exit": 0,
        "removed_containers": 2,
        "error": (verdict["error"] or agent_error)[:400] if (verdict["error"] or agent_error) else None,
        "finished_utc": utc_now(),
    }
    with _WRITE_LOCK:
        with (output_dir / "results.jsonl").open("a", encoding="utf-8") as out_f:
            out_f.write(json.dumps(row) + "\n")
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test-dev2", action="store_true", help="Verify standalone Container B grading on 2 tasks (gold -> pass, empty -> fail).")
    p.add_argument("--parity-audit", action="store_true", help="Run gold-patch and zero-patch verification across tasks in parallel.")
    p.add_argument("--sandbox", default="auto", choices=["auto", "bwrap", "docker", "local-venv"], help="Sandbox isolation backend (default: auto -> bwrap).")
    p.add_argument("--workers", type=int, default=16, help="Worker count for --parity-audit.")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on task count for --parity-audit.")
    p.add_argument("--output-json", type=Path, default=None, help="Output summary JSON path for --parity-audit.")
    p.add_argument("--bundle-dir", type=Path, default=None, help="Local task bundle directory (auto-fetched from --eval-hf-repo when omitted).")
    p.add_argument("--tasks-file", default="tasks.jsonl", help="Tasks JSONL filename inside bundle.")
    p.add_argument("--eval-hf-repo", default=DEFAULT_EVAL_HF_REPO, help="Public HF dataset repo ID for token-free auto-fetch.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Cache directory outside repository tree for public HF bundle download.")
    args = p.parse_args()

    if args.self_test_dev2:
        bundle_dir = ensure_public_eval_bundle(
            args.bundle_dir,
            args.tasks_file,
            eval_hf_repo=args.eval_hf_repo,
            cache_dir=args.cache_dir,
        )
        lines = [ln for ln in (bundle_dir / args.tasks_file).read_text(encoding="utf-8").splitlines() if ln.strip()][:2]
        with tempfile.TemporaryDirectory() as tmpdir:
            troot = Path(tmpdir)
            for idx, ln in enumerate(lines):
                t = json.loads(ln)
                tid = str(t.get("instance_id") or t.get("task_id") or t["id"])
                gold_res = verify_patch_standalone(t, bundle_dir, t["patch"], troot / f"g_{idx}", sandbox_mode=args.sandbox)
                empty_res = verify_patch_standalone(t, bundle_dir, "", troot / f"e_{idx}", sandbox_mode=args.sandbox)
                print(f"[{tid}] gold={gold_res} | empty={empty_res}", flush=True)
                if not gold_res["resolved"] or empty_res["resolved"]:
                    print(f"SELF-TEST FAILED on {tid}!", flush=True)
                    return 1
        print(f"SELF-TEST PASSED ({args.sandbox}): 2/2 gold patches passed and 2/2 empty patches failed!", flush=True)
        return 0

    if args.parity_audit:
        bundle_dir = ensure_public_eval_bundle(
            args.bundle_dir,
            args.tasks_file,
            eval_hf_repo=args.eval_hf_repo,
            cache_dir=args.cache_dir,
        )
        lines = [ln for ln in (bundle_dir / args.tasks_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.limit is not None:
            lines = lines[: args.limit]
        # Pre-warm base venv template once before fanning out threads
        backend = resolve_sandbox_backend(args.sandbox)
        if backend != "docker":
            _ensure_base_venv_template(bundle_dir)

        def _audit_one(idx_ln: tuple[int, str]) -> dict[str, Any]:
            idx, ln = idx_ln
            t = json.loads(ln)
            tid = str(t.get("instance_id") or t.get("task_id") or t["id"])
            with tempfile.TemporaryDirectory() as tmpdir:
                troot = Path(tmpdir)
                g_res = verify_patch_standalone(t, bundle_dir, str(t.get("patch") or ""), troot / "g", sandbox_mode=args.sandbox)
                e_res = verify_patch_standalone(t, bundle_dir, "", troot / "e", sandbox_mode=args.sandbox)
            return {
                "idx": idx,
                "task_id": tid,
                "repo": str(t.get("repo") or ""),
                "sandbox_backend": g_res.get("sandbox_backend"),
                "gold_resolved": bool(g_res["resolved"]),
                "empty_resolved": bool(e_res["resolved"]),
                "gold_error": g_res.get("error"),
                "empty_exit": e_res.get("test_exit_code"),
                "gold_sec": g_res.get("duration_seconds"),
                "empty_sec": e_res.get("duration_seconds"),
            }

        results: list[dict[str, Any]] = []
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_audit_one, (i, ln)) for i, ln in enumerate(lines)]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if done_i % 25 == 0 or done_i == len(lines) or not r["gold_resolved"] or r["empty_resolved"]:
                    print(
                        f"[{utc_now()}] [{done_i}/{len(lines)}] {r['task_id']} "
                        f"gold={r['gold_resolved']} empty={r['empty_resolved']} ({r['sandbox_backend']}, {r['gold_sec']}s)",
                        flush=True,
                    )
        results.sort(key=lambda x: x["idx"])
        gold_ok = sum(1 for r in results if r["gold_resolved"])
        empty_fail_ok = sum(1 for r in results if not r["empty_resolved"])
        both_ok = sum(1 for r in results if r["gold_resolved"] and not r["empty_resolved"])
        summary = {
            "finished_utc": utc_now(),
            "bundle_dir": str(bundle_dir),
            "tasks_file": args.tasks_file,
            "sandbox_backend": backend,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "total_tasks": len(results),
            "gold_passed": gold_ok,
            "empty_rejected": empty_fail_ok,
            "full_parity_tasks": both_ok,
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "failures": [r for r in results if not r["gold_resolved"] or r["empty_resolved"]],
        }
        if args.output_json is not None:
            out_p = reject_inside_repo(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2), flush=True)
        return 0 if both_ok == len(results) else 1

    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
