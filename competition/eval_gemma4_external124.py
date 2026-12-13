#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command evaluation harness for Gemma 4 26B-A4B on the 124-task unseen-repository SWE benchmark.

Usage (single GPU node, launches vLLM automatically, zero tokens, zero installs, outputs outside repo):
    python competition/eval_gemma4_external124.py \
        --model google/gemma-4-26B-A4B-it \
        --seed 20261030 \
        --output-dir /tmp/halo-gemma4-external124-s1

Usage against an active OpenAI-compatible vLLM endpoint (e.g. Modal B200 tunnel):
    python competition/eval_gemma4_external124.py \
        --model gemma-4-26b-a4b \
        --base-url https://<tunnel>.modal.host/v1 \
        --seed 20261030 \
        --output-dir /tmp/halo-gemma4-external124-s1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
CHAT_TEMPLATE_PATH = REPO_ROOT / "competition" / "configs" / "gemma4-served-thinking.jinja"
BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DEFAULT_EVAL_HF_REPO = "JasonKrijgsman/halo-gemma4-external124-eval"
SANDBOX_IMAGE = "swebench-sandbox:gemma-2026-10-03"


def _optional_local_agent_paths(agent_root: Path | None = None) -> dict[str, Path]:
    """Optional legacy local-host paths; unused on clean external judge machines where standalone runner executes."""
    root = agent_root if agent_root is not None else Path(os.environ.get("HALO_LOCAL_GEMMA_AGENT_ROOT", "/root/gemma-agent"))
    return {
        "root": root,
        "external124_bundle": root / "heldout/external125-20261115/test-set-source-qualified-completed-20261116-v3",
        "dev60_bundle": root / "analysis/halo-night1-20261206/sources/dev60",
        "swegemma_python": root / "venvs/heldout-eval-20261029/bin/python",
        "e4b_eval": root / "analysis/halo-night1-20261206/runner/e4b_eval.py",
        "build_runtime_lora": root / "analysis/halo-night1-20261206/runner/build_runtime_lora.py",
        "external_setup_dir": root / "analysis/external125-model-runner-integration-20261117/smoke-source/app/tools/heldout",
        "base_package_zip": root / "analysis/halo-night1-20261206/packages/base-26b/submission.zip",
    }

SESSION_TIMEOUT = re.compile(r"session timeout|session time budget exhausted", re.I)
CALL_LIMIT = re.compile(r"exceeded tool call budget|tool call budget", re.I)
TURN_LIMIT = re.compile(r"exceeded turns budget|maximum allowed llm turns", re.I)
NO_SUBMIT = re.compile(r"without calling submit_patch", re.I)

_WRITE_LOCK = threading.Lock()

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


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wire_seed(seed: int, task_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).hexdigest(), 16) % (2**31)


def reject_inside_repo(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        in_repo = True
    except ValueError:
        in_repo = False
    if in_repo:
        raise ValueError(
            f"Refusing to write evaluation outputs inside git repository {REPO_ROOT}: "
            f"choose an --output-dir outside the repository tree."
        )
    return resolved


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def classify_outcome(row: dict) -> tuple[str, str, bool]:
    error = str(row.get("error") or "")
    graded = row.get("resolved") is True or row.get("test_exit_code") not in (None, -1)
    if SESSION_TIMEOUT.search(error):
        ended = "time_limit"
    elif CALL_LIMIT.search(error):
        ended = "call_limit"
    elif TURN_LIMIT.search(error):
        ended = "turn_limit"
    elif NO_SUBMIT.search(error):
        ended = "no_submit"
    elif error:
        ended = "error"
    else:
        ended = "finished"

    if row.get("process_timeout") or "resolved" not in row:
        return "software_error", ended, graded
    if row.get("resolved") is True:
        return "pass", ended, True
    if ended in ("time_limit", "call_limit"):
        return ended, ended, graded
    if ended == "turn_limit":
        return "call_limit", ended, graded
    if ended == "error" and not graded:
        return "software_error", ended, graded
    if not row.get("agent_patch_size"):
        return "no_patch", ended, graded
    if graded:
        return "failed_repair", ended, graded
    return "software_error", ended, graded


def build_package_dir(dest: Path, served_model_name: str, local_paths: dict[str, Path] | None = None) -> Path:
    """Create the unpacked swegemma agent package directory declaring served_model_name."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    lp = local_paths or _optional_local_agent_paths()
    base_pkg_zip = lp["base_package_zip"]

    if base_pkg_zip.is_file():
        with zipfile.ZipFile(base_pkg_zip, "r") as zf:
            zf.extractall(dest)
        agent_yaml = (dest / "agent.yaml").read_text(encoding="utf-8")
        lines = [
            f"model: {served_model_name}" if ln.startswith("model:") else ln
            for ln in agent_yaml.splitlines()
        ]
        (dest / "agent.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dest

    (dest / "prompts").mkdir(parents=True, exist_ok=True)
    (dest / "configs").mkdir(parents=True, exist_ok=True)
    (dest / "prompts" / "system.md").write_text(SYSTEM_PROMPT, encoding="utf-8")
    (dest / "configs" / "sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\n"
        "thinking_config:\n  thinking_budget: 1024\n  include_thoughts: true\n",
        encoding="utf-8",
    )
    (dest / "eval_config.yaml").write_text(
        "evaluation:\n  timeout_seconds: 300\n  max_tool_calls: 20\n"
        "  max_time_minutes: 5\n  max_turns: 50\n",
        encoding="utf-8",
    )
    (dest / "agent.yaml").write_text(
        f"name: swe_c1_agent\nmodel: {served_model_name}\n"
        "instruction: !include prompts/system.md\n"
        "tools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n"
        "  - get_status\n  - submit_patch\n  - get_code_neighbors\n"
        "  - search_similar_code\n  - get_code_subgraph\n"
        "generate_content_config: !include configs/sampling.yaml\n",
        encoding="utf-8",
    )
    return dest


def reject_adk_gemma4_alias(served_model_name: str) -> None:
    """Google ADK's LiteLlm emits role='tool_responses' (for Ollama) whenever 'gemma4' (no hyphen) is in the model name,
    which breaks OpenAI/vLLM Gemma 4 Jinja templates expecting role='tool'. Always use 'gemma-4-*' or adapter names."""
    if "gemma4" in served_model_name.lower():
        raise ValueError(
            f"Refusing served model name {served_model_name!r}: Google ADK replaces role='tool' with "
            f"role='tool_responses' when 'gemma4' (without a hyphen) appears in the model ID. Use 'gemma-4-26b-a4b'."
        )


def _is_public_release_repo(repo_id: str) -> bool:
    return repo_id.startswith("JasonKrijgsman/")


def _download_public_hf_model_snapshot(repo_id: str, cache_dir: Path | None) -> Path:
    """Download a HuggingFace model/adapter repository into cache_dir.

    Released public artifacts (`JasonKrijgsman/*`) try `token=False` first and fall back to ambient
    HF credentials only if gated/private; upstream models try local cache, then ambient token, then `token=False`.
    """
    base_cache = reject_inside_repo(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "halo_external124_eval_bundle")
    target_dir = base_cache / "models" / repo_id.replace("/", "__")
    if (target_dir / "adapter_config.json").is_file() or (target_dir / "config.json").is_file():
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore  # noqa: PLC0415

        if _is_public_release_repo(repo_id):
            try:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    local_dir=str(target_dir),
                    token=False,
                )
            except TypeError:
                raise
            except Exception:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    local_dir=str(target_dir),
                    token=None,
                )
        else:
            for attempt_kwargs in (
                {"local_files_only": True},
                {"token": None},
                {"token": False},
            ):
                try:
                    snapshot_download(
                        repo_id=repo_id,
                        repo_type="model",
                        local_dir=str(target_dir),
                        **attempt_kwargs,
                    )
                    break
                except Exception as exc:
                    if attempt_kwargs == {"token": False}:
                        raise exc
    except ImportError:
        api_url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
        req = urllib.request.Request(api_url, headers={"User-Agent": "HaloExternal124Eval/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        for entry in entries:
            if entry.get("type") != "file":
                continue
            rel_path = entry["path"]
            dest = target_dir / rel_path
            if dest.is_file() and dest.stat().st_size == entry.get("size"):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw_url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rel_path)}"
            dl_req = urllib.request.Request(raw_url, headers={"User-Agent": "HaloExternal124Eval/1.0"})
            with urllib.request.urlopen(dl_req, timeout=300) as dl_resp, dest.open("wb") as out_f:
                shutil.copyfileobj(dl_resp, out_f)
    return target_dir


def probe_upstream_base_model_access(model_id: str, revision: str | None = None) -> str:
    """Determine whether upstream `model_id` resolves via local cache, ambient HF token, or anonymous `token=False`."""
    if Path(model_id).exists():
        return "local_path"
    try:
        from huggingface_hub import hf_hub_download  # type: ignore  # noqa: PLC0415
    except ImportError:
        return "ambient_or_default"

    try:
        hf_hub_download(repo_id=model_id, filename="config.json", revision=revision, local_files_only=True)
        return "local_cache"
    except Exception:
        pass

    try:
        hf_hub_download(repo_id=model_id, filename="config.json", revision=revision, token=None)
        return "ambient_or_default"
    except Exception:
        pass

    try:
        hf_hub_download(repo_id=model_id, filename="config.json", revision=revision, token=False)
        return "anonymous_token_false"
    except Exception:
        return "ambient_or_default"


def resolve_model_and_adapter(
    model: str,
    adapter: str | None,
    cache_dir: Path | None = None,
) -> tuple[str, str | None]:
    """Resolve `(base_model, adapter_dir_or_none)` when `--model` or `--adapter` is a base model or PEFT repo."""
    if adapter:
        adapter_path = Path(adapter)
        if adapter_path.is_dir():
            return model, str(adapter_path.resolve())
        if "/" in adapter and not adapter_path.exists():
            dl_dir = _download_public_hf_model_snapshot(adapter, cache_dir)
            return model, str(dl_dir)
        return model, adapter

    model_path = Path(model)
    if model_path.is_dir():
        if (model_path / "adapter_config.json").is_file() and not (model_path / "config.json").is_file():
            acfg = json.loads((model_path / "adapter_config.json").read_text(encoding="utf-8"))
            base_id = str(acfg.get("base_model_name_or_path") or BASE_MODEL_ID)
            return base_id, str(model_path.resolve())
        return str(model_path.resolve()), None

    if model != BASE_MODEL_ID and not model.startswith("google/") and "/" in model:
        # Check anonymously (token=False) first if the Hub model ID is a public PEFT LoRA adapter repo
        is_peft_repo = False
        try:
            from huggingface_hub import hf_hub_download  # type: ignore  # noqa: PLC0415

            base_cache = reject_inside_repo(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "halo_external124_eval_bundle")
            probe_dir = base_cache / "models" / model.replace("/", "__")
            probe_dir.mkdir(parents=True, exist_ok=True)
            try:
                hf_hub_download(
                    repo_id=model,
                    filename="adapter_config.json",
                    repo_type="model",
                    local_dir=str(probe_dir),
                    token=False,
                )
            except TypeError:
                raise
            except Exception:
                if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
                    hf_hub_download(
                        repo_id=model,
                        filename="adapter_config.json",
                        repo_type="model",
                        local_dir=str(probe_dir),
                        token=None,
                    )
            is_peft_repo = (probe_dir / "adapter_config.json").is_file()
        except ImportError:
            probe_url = f"https://huggingface.co/{model}/resolve/main/adapter_config.json"
            try:
                req = urllib.request.Request(probe_url, headers={"User-Agent": "HaloExternal124Eval/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    is_peft_repo = resp.status == 200
            except Exception:
                is_peft_repo = False
        except Exception:
            is_peft_repo = False

        if is_peft_repo:
            dl_dir = _download_public_hf_model_snapshot(model, cache_dir)
            acfg = json.loads((dl_dir / "adapter_config.json").read_text(encoding="utf-8"))
            base_id = str(acfg.get("base_model_name_or_path") or BASE_MODEL_ID)
            return base_id, str(dl_dir)

    return model, None


def start_local_vllm(
    model: str,
    adapter: str | None,
    port: int,
    log_path: Path,
    cache_dir: Path | None = None,
) -> tuple[subprocess.Popen, str]:
    """Start a local vLLM server for single-node judge execution when --base-url is omitted."""
    resolved_model, resolved_adapter = resolve_model_and_adapter(model, adapter, cache_dir=cache_dir)
    base_rev = BASE_MODEL_REVISION if resolved_model == BASE_MODEL_ID else None
    access_mode = probe_upstream_base_model_access(resolved_model, revision=base_rev)
    served_name = "candidate" if resolved_adapter else "gemma-4-26b-a4b"
    cmd = [
        "vllm",
        "serve",
        resolved_model,
        "--served-model-name",
        "gemma-4-26b-a4b",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "16",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        str(CHAT_TEMPLATE_PATH),
    ]
    if base_rev is not None:
        cmd.extend(["--revision", base_rev])
    if resolved_adapter:
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"candidate={resolved_adapter}"])

    env = dict(os.environ)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["VLLM_SERVER_DEV_MODE"] = "0"
    env["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"
    if access_mode == "anonymous_token_false":
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if cache_dir is not None:
        safe_cache = reject_inside_repo(cache_dir)
        default_hf_dir = Path.home() / ".cache" / "huggingface"
        default_token = default_hf_dir / "token"
        if access_mode != "anonymous_token_false" and default_token.is_file():
            env.setdefault("HF_TOKEN_PATH", str(default_token))
        if access_mode != "local_cache" and "HF_HUB_CACHE" not in env and not (default_hf_dir / "hub").is_dir():
            env.setdefault("HF_HOME", str(safe_cache / "hf_home"))

    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return proc, served_name
        except Exception:
            pass
        time.sleep(3)
    os.killpg(proc.pid, signal.SIGTERM)
    raise TimeoutError(f"Timed out waiting for local vLLM server on {health_url}; see {log_path}")


def verify_server_serves_model(base_url: str, served_model_name: str) -> list[str]:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"User-Agent": "HaloExternal124Eval/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        models = [m.get("id", "") for m in json.loads(resp.read().decode("utf-8")).get("data", [])]
    if served_model_name not in models:
        raise RuntimeError(f"Server at {base_url} serves {models}, missing requested model {served_model_name!r}")
    return models


def remove_task_containers(results_dir: Path) -> list[str]:
    removed = []
    for row in read_jsonl(results_dir / "heldout-containers.jsonl"):
        for key in ("container_id", "id"):
            cid = row.get(key)
            if isinstance(cid, str) and cid:
                probe = subprocess.run(["docker", "inspect", "--format", "{{.Id}}", cid], capture_output=True, text=True)
                if probe.returncode == 0 and probe.stdout.strip().startswith(cid[:12]):
                    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, text=True, timeout=120)
                    removed.append(cid)
    return removed


def ensure_runtime_json_for_model(served_model_name: str, local_paths: dict[str, Path] | None = None) -> str | None:
    """Return None if runner/bundle already allows served_model_name, else build an isolated runner/runtimes/<tag>."""
    lp = local_paths or _optional_local_agent_paths()
    e4b_eval = lp["e4b_eval"]
    build_rt = lp["build_runtime_lora"]
    readiness_path = e4b_eval.parent / "bundle" / "readiness.json"
    if readiness_path.is_file():
        readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
        for prof in readiness.get("profiles", []):
            if prof.get("default") and served_model_name in prof.get("model_names", []):
                return None
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "-", served_model_name).strip("-") or "custom"
    rt_json = e4b_eval.parent / "runtimes" / safe_tag / "runtime" / "runtime.json"
    if not rt_json.is_file():
        subprocess.run(
            ["python3", str(build_rt), safe_tag, served_model_name, f"adapter:{served_model_name}"],
            cwd=str(e4b_eval.parent),
            check=True,
        )
    return str(rt_json)


def write_external_worker_driver(
    driver_path: Path,
    use_lora_runtime: bool = False,
    local_paths: dict[str, Path] | None = None,
) -> None:
    """Write the per-task worker wrapper activating e4b_eval(+_lora) + external_setup when running external124."""
    lp = local_paths or _optional_local_agent_paths()
    eval_mod = "e4b_eval_lora" if use_lora_runtime else "e4b_eval"
    code = f"""#!/usr/bin/env python3
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, {str(lp["e4b_eval"].parent)!r})
sys.path.insert(0, {str(lp["external_setup_dir"])!r})

REASON = "Halo Competition blind external124 evaluation against vLLM B200 server"

def main():
    argv = sys.argv[1:]
    use_external_setup = "--use-external-setup" in argv
    bundle_dir = None
    task_id = None
    evidence_dir = None
    i = 0
    rest = []
    while i < len(argv):
        if argv[i] == "--use-external-setup":
            i += 1
        elif argv[i] == "--bundle-dir":
            bundle_dir = argv[i + 1]
            i += 2
        elif argv[i] == "--evidence-dir":
            evidence_dir = argv[i + 1]
            i += 2
        elif argv[i] == "--":
            rest = argv[i + 1:]
            break
        else:
            i += 1
    for j, tok in enumerate(rest):
        if tok == "--task-ids" and j + 1 < len(rest):
            task_id = rest[j + 1]
            break

    import {eval_mod} as _eval_entry
    _eval_entry.start(REASON, standard=False)

    if use_external_setup:
        import external_setup
        binding = external_setup.bind(
            bundle_dir,
            [task_id],
            external_setup.PROFILE,
            evaluation_only=True,
            mode="repaired-research-v1",
            purpose="research",
            reason=REASON,
        )
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)
        external_setup.install(binding, evidence_dir)

    sys.argv = ["swegemma"] + rest
    runpy.run_module("swegemma", run_name="__main__", alter_sys=True)

if __name__ == "__main__":
    main()
"""
    driver_path.write_text(code, encoding="utf-8")


def run_single_task_swegemma(
    *,
    task_id: str,
    task_line: str,
    bundle_dir: Path,
    use_external_setup: bool,
    package_dir: Path,
    driver_path: Path,
    swegemma_python: Path,
    runtime_json: str | None,
    output_dir: Path,
    native_stage_root: Path,
    base_url: str,
    seed: int,
    real_minutes: float,
) -> dict:
    stage = native_stage_root / "stage" / task_id
    task_tmp = native_stage_root / "tmp" / task_id
    results = output_dir / "tasks" / task_id
    evidence = output_dir / "evidence" / task_id
    log_file = output_dir / "logs" / f"{task_id}.log"

    if (output_dir / "stop").exists():
        return {"task_id": task_id, "outcome": "stopped"}

    for d in (stage, task_tmp, results, evidence):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    (stage / "tasks.jsonl").write_text(task_line + "\n", encoding="utf-8")
    wheels_task = bundle_dir / "wheels" / task_id
    wheels_flat = bundle_dir / "wheels"
    if wheels_task.is_dir():
        (stage / "wheels").symlink_to(wheels_task, target_is_directory=True)
    elif wheels_flat.is_dir():
        (stage / "wheels").symlink_to(wheels_flat, target_is_directory=True)

    cmd = [
        str(swegemma_python),
        "-S",
        "-B",
        str(driver_path),
        "--bundle-dir",
        str(bundle_dir),
        "--evidence-dir",
        str(evidence),
    ]
    if use_external_setup:
        cmd.append("--use-external-setup")
    cmd.extend(
        [
            "--",
            "eval",
            "--tasks",
            str(stage / "tasks.jsonl"),
            "--snapshots-dir",
            str(bundle_dir / "snapshots"),
            "--image",
            SANDBOX_IMAGE,
            "--task-ids",
            task_id,
            "--submission-dir",
            str(package_dir),
            "--results-dir",
            str(results),
            "--sandbox",
            "docker",
            "--concurrency",
            "1",
            "--display",
            "quiet",
            "--timeout-seconds",
            "300",
            "--max-tool-calls",
            "20",
            "--max-time-minutes",
            "5",
            "--max-turns",
            "50",
        ]
    )

    w_seed = wire_seed(seed, task_id)
    drop_keys = {
        "BASH_ENV", "GEMMA_PREVIOUS_BASH_ENV", "GEMMA_EVALUATION_ADMISSION",
        "GEMMA_EVALUATOR_PROBE", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV",
        "KAGGLE_SANDBOX_DIR", "LITELLM_API_BASE", "LITELLM_API_KEY",
        "LOCAL_INFERENCE_URL", "LOCAL_API_KEY", "OPENAI_BASE_URL",
        "OPENAI_API_KEY", "GEMMA_HELDOUT_TEACHER_MODE",
        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "WHITECIRCLE_API_KEY",
    }
    env = {k: v for k, v in os.environ.items() if k not in drop_keys}
    env.update(
        MODEL_PROXY_URL=base_url,
        MODEL_PROXY_API_KEY="EMPTY",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        OTEL_SDK_DISABLED="true",
        HF_HUB_OFFLINE="1",
        LITELLM_TELEMETRY="False",
        KAGGLE_SANDBOX_DIR=str(bundle_dir / "sandbox"),
        PYTHONUNBUFFERED="1",
        TMPDIR=str(task_tmp),
        GEMMA_HELDOUT_REAL_MINUTES=f"{real_minutes:g}",
        GEMMA_HELDOUT_TOLD_MINUTES="5",
        GEMMA_HELDOUT_WIRE_SEED=str(w_seed),
    )
    if runtime_json:
        env["E4B_RUNTIME_JSON"] = runtime_json

    t0 = time.monotonic()
    timed_out = False
    with log_file.open("w", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
        stream.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(stage),
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=(real_minutes + 10) * 60)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            rc = proc.returncode

    wall_s = round(time.monotonic() - t0, 1)
    removed = remove_task_containers(results)
    shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(task_tmp, ignore_errors=True)

    native_rows = read_jsonl(results / "task_results.jsonl")
    native = native_rows[-1] if native_rows else {}
    merged = dict(native, process_timeout=timed_out, process_exit=rc)
    outcome, ended, graded = classify_outcome(merged)

    row = {
        "task_id": task_id,
        "outcome": outcome,
        "ended_by": ended,
        "graded": bool(graded),
        "resolved": native.get("resolved") if native else None,
        "patch_bytes": native.get("agent_patch_size"),
        "tool_calls": native.get("tool_calls"),
        "llm_calls": native.get("total_llm_calls"),
        "test_exit_code": native.get("test_exit_code"),
        "wire_seed": w_seed,
        "wall_seconds": wall_s,
        "process_exit": rc,
        "removed_containers": len(removed),
        "error": str(native.get("error"))[:400] if native.get("error") else None,
        "finished_utc": utc_now(),
    }
    with _WRITE_LOCK:
        with (output_dir / "results.jsonl").open("a", encoding="utf-8") as out_f:
            out_f.write(json.dumps(row) + "\n")
    return row


def resolve_eval_bundle_and_runner(
    *,
    bundle_dir: Path | None,
    tasks_file: str,
    smoke_dev2: bool,
    eval_hf_repo: str,
    cache_dir: Path | None,
    force_standalone: bool,
    local_agent_root: Path | None = None,
) -> tuple[Path, Path, bool, bool, dict[str, Path]]:
    """Resolve `(bundle_dir, tasks_jsonl, use_standalone, use_external_setup, local_paths)` without requiring /root/gemma-agent."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from competition.standalone_swe_runner import (  # noqa: PLC0415
        ensure_public_eval_bundle,
        normalize_eval_bundle_layout,
    )

    local_paths = _optional_local_agent_paths(local_agent_root)
    target_tasks_name = "tasks.jsonl" if smoke_dev2 else tasks_file

    resolved_bundle: Path | None = None
    if bundle_dir is not None and bundle_dir.is_dir():
        resolved_bundle = normalize_eval_bundle_layout(bundle_dir, target_tasks_name)

    if resolved_bundle is None and not force_standalone:
        cand_local = local_paths["dev60_bundle"] if smoke_dev2 else local_paths["external124_bundle"]
        if cand_local.is_dir() and (cand_local / target_tasks_name).is_file():
            resolved_bundle = cand_local

    fetched_from_public_hf = False
    if resolved_bundle is None:
        resolved_bundle = ensure_public_eval_bundle(
            bundle_dir,
            target_tasks_name,
            eval_hf_repo=eval_hf_repo,
            cache_dir=cache_dir,
        )
        fetched_from_public_hf = True

    tasks_jsonl = resolved_bundle / target_tasks_name
    if not tasks_jsonl.is_file():
        raise FileNotFoundError(f"Benchmark tasks JSONL not found: {tasks_jsonl}")

    use_external_setup = (not smoke_dev2) and (resolved_bundle / "setup-profile.json").is_file()
    local_runner_ready = (
        local_paths["swegemma_python"].is_file()
        and local_paths["e4b_eval"].is_file()
        and (not use_external_setup or local_paths["external_setup_dir"].is_dir())
    )
    use_standalone = bool(force_standalone or fetched_from_public_hf or not local_runner_ready)
    return resolved_bundle, tasks_jsonl, use_standalone, use_external_setup, local_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF Hub model ID or served vLLM model name.")
    p.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path or HF Hub ID.")
    p.add_argument("--seed", type=int, required=True, help="Evaluation seed.")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory outside repository tree.")
    p.add_argument("--base-url", default=None, help="Optional existing OpenAI-compatible /v1 endpoint.")
    p.add_argument("--port", type=int, default=8000, help="Local vLLM port when --base-url is omitted.")
    p.add_argument("--workers", type=int, default=8, help="Concurrent task evaluation workers.")
    p.add_argument("--real-minutes", type=float, default=15.0, help="Hard per-task wall-clock session cap.")
    p.add_argument("--bundle-dir", type=Path, default=None, help="Task bundle directory (auto-fetched when omitted).")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory outside repository tree for token-free HuggingFace bundle/adapter downloads.",
    )
    p.add_argument(
        "--tasks-file",
        default="tasks.unseen-repositories.jsonl",
        help="JSONL filename inside --bundle-dir (default: 124 unseen-repository tasks).",
    )
    p.add_argument("--limit", type=int, default=None, help="Optional cap on task count for non-blind smoke checks.")
    p.add_argument("--smoke-dev2", action="store_true", help="Run 2 smoke tasks instead of full external124 to verify pipeline.")
    p.add_argument(
        "--eval-hf-repo",
        default=os.environ.get("HALO_EVAL_HF_REPO", DEFAULT_EVAL_HF_REPO),
        help="Public Hugging Face dataset ID auto-fetched (token=False) when local bundle is absent on judge hosts.",
    )
    p.add_argument(
        "--force-standalone",
        action="store_true",
        help="Force the zero-dependency pure-Python standalone runner even when local swegemma is present.",
    )
    p.add_argument(
        "--sandbox",
        default="auto",
        choices=["auto", "bwrap", "docker", "local-venv"],
        help="Sandbox isolation backend for standalone execution (default: auto -> bwrap primary).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = reject_inside_repo(args.output_dir)
    if args.cache_dir is not None:
        reject_inside_repo(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle_dir, tasks_jsonl, use_standalone, use_external_setup, local_paths = resolve_eval_bundle_and_runner(
        bundle_dir=args.bundle_dir,
        tasks_file=args.tasks_file,
        smoke_dev2=args.smoke_dev2,
        eval_hf_repo=args.eval_hf_repo,
        cache_dir=args.cache_dir,
        force_standalone=args.force_standalone,
    )

    raw_lines = [ln for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.smoke_dev2:
        raw_lines = raw_lines[:2]
    elif args.limit is not None:
        raw_lines = raw_lines[: args.limit]

    tasks_ordered: list[tuple[str, str]] = []
    for ln in raw_lines:
        d = json.loads(ln)
        tid = str(d.get("instance_id") or d.get("task_id") or d["id"])
        tasks_ordered.append((tid, ln))

    vllm_proc: subprocess.Popen | None = None
    native_stage_root = Path(tempfile.gettempdir()) / f"halo_gemma4_stage_{os.getpid()}"
    native_stage_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.base_url:
            base_url = args.base_url.rstrip("/")
            served_name = args.model
        else:
            vllm_proc, served_name = start_local_vllm(
                args.model,
                args.adapter,
                args.port,
                output_dir / "vllm_server.log",
                cache_dir=args.cache_dir,
            )
            base_url = f"http://127.0.0.1:{args.port}/v1"

        served_list = verify_server_serves_model(base_url, served_name)
        reject_adk_gemma4_alias(served_name)
        runtime_json: str | None = None
        package_dir = native_stage_root / "_package"
        driver_path = native_stage_root / "_worker_driver.py"
        if not use_standalone:
            runtime_json = ensure_runtime_json_for_model(served_name, local_paths=local_paths)
            package_dir = build_package_dir(package_dir, served_name, local_paths=local_paths)
            shutil.copytree(package_dir, output_dir / "package", dirs_exist_ok=True)
            write_external_worker_driver(driver_path, use_lora_runtime=bool(runtime_json), local_paths=local_paths)
        else:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from competition.standalone_swe_runner import run_single_task_standalone  # noqa: PLC0415

        done_rows = {r["task_id"]: r for r in read_jsonl(output_dir / "results.jsonl") if r.get("outcome") != "software_error"}
        todo = [(tid, ln) for tid, ln in tasks_ordered if tid not in done_rows]
        print(
            f"[{utc_now()}] Evaluating {served_name} on {len(tasks_ordered)} tasks "
            f"(seed={args.seed}, already_done={len(done_rows)}, todo={len(todo)}, workers={args.workers}, "
            f"standalone={use_standalone}, external_setup={use_external_setup}, server_models={served_list})",
            flush=True,
        )

        t_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            if use_standalone:
                extra_sbx_kw = {"sandbox_mode": args.sandbox} if args.sandbox != "auto" else {}
                futs = [
                    pool.submit(
                        run_single_task_standalone,
                        task_id=tid,
                        task_line=ln,
                        bundle_dir=bundle_dir,
                        output_dir=output_dir,
                        native_stage_root=native_stage_root,
                        base_url=base_url,
                        served_model=served_name,
                        seed=args.seed,
                        real_minutes=args.real_minutes,
                        **extra_sbx_kw,
                    )
                    for tid, ln in todo
                ]
            else:
                futs = [
                    pool.submit(
                        run_single_task_swegemma,
                        task_id=tid,
                        task_line=ln,
                        bundle_dir=bundle_dir,
                        use_external_setup=use_external_setup,
                        package_dir=package_dir,
                        driver_path=driver_path,
                        swegemma_python=local_paths["swegemma_python"],
                        runtime_json=runtime_json,
                        output_dir=output_dir,
                        native_stage_root=native_stage_root,
                        base_url=base_url,
                        seed=args.seed,
                        real_minutes=args.real_minutes,
                    )
                    for tid, ln in todo
                ]
            completed_now = 0
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                completed_now += 1
                print(
                    f"[{utc_now()}] [{len(done_rows) + completed_now}/{len(tasks_ordered)}] "
                    f"{row['task_id']}: {row['outcome']} (patch={row.get('patch_bytes')}, "
                    f"calls={row.get('tool_calls')}, {row.get('wall_seconds')}s)",
                    flush=True,
                )

        # Deduplicate keeping latest non-error verdict per task
        final_map: dict[str, dict] = {}
        for r in read_jsonl(output_dir / "results.jsonl"):
            final_map[r["task_id"]] = r
        final_rows = [final_map[tid] for tid, _ in tasks_ordered if tid in final_map]

        passes = sum(1 for r in final_rows if r["outcome"] == "pass")
        patches = sum(1 for r in final_rows if (r.get("patch_bytes") or 0) > 0)
        no_patch = sum(1 for r in final_rows if (r.get("patch_bytes") or 0) == 0)
        at_20_calls = sum(
            1
            for r in final_rows
            if int(r.get("tool_calls") or 0) >= 20 or r.get("ended_by") == "call_limit" or r.get("outcome") == "call_limit"
        )
        mean_calls = round(sum(float(r.get("tool_calls") or 0.0) for r in final_rows) / max(1, len(final_rows)), 3)
        sw_errors = sum(1 for r in final_rows if r["outcome"] == "software_error")
        summary = {
            "finished_utc": utc_now(),
            "model": args.model,
            "adapter": args.adapter,
            "served_model": served_name,
            "seed": args.seed,
            "tasks_file": str(tasks_jsonl),
            "tasks_sha256": sha256_file(tasks_jsonl),
            "planned": len(tasks_ordered),
            "recorded": len(final_rows),
            "passed": passes,
            "pass_rate_pct": round(100.0 * passes / max(1, len(tasks_ordered)), 2),
            "submitted_patches": patches,
            "runs_without_patch": no_patch,
            "runs_at_20_tool_calls": at_20_calls,
            "mean_tool_calls": mean_calls,
            "patch_precision_pct": round(100.0 * passes / max(1, patches), 2) if patches else 0.0,
            "software_errors": sw_errors,
            "elapsed_seconds": round(time.monotonic() - t_start, 1),
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if len(final_rows) == len(tasks_ordered) and sw_errors == 0 else 1
    finally:
        shutil.rmtree(native_stage_root, ignore_errors=True)
        if vllm_proc is not None and vllm_proc.poll() is None:
            os.killpg(vllm_proc.pid, signal.SIGTERM)
            try:
                vllm_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(vllm_proc.pid, signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
