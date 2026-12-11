#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the strict allowlist trajectory redaction pipeline (`redact_agent_trajectories.py`).

Uses 100% synthetic test fixtures (zero real user data).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.redact_agent_trajectories import (  # noqa: E402
    REDACTED_NON_PROJECT,
    RedactionStats,
    find_allowlist_violations,
    is_allowed_filesystem_path,
    redact_antigravity_transcript_rows,
    redact_claude_session_rows,
    run_quarantine_pipeline,
    scrub_pii_and_secrets,
    strip_structural_blocks,
    verify_redacted_directory,
)


@pytest.mark.parametrize(
    "allowed_path",
    [
        r"C:\Users\synthetic_user\CodingProjects\halo-competition",
        r"C:\Users\synthetic_user\CodingProjects\halo-competition\competition\modal_stage2_rl.py",
        r"S:\halo-data",
        r"S:\halo-data\v8_step3\stepc_heldout_120\stepc_sign_test_report.json",
        "/mnt/s/halo-data/v8_situations/edit_heldout_active_120.jsonl",
        "/mnt/halo/checkpoints/merged-gemma4-26b-a4b-wcmax-a6",
        "/root/gemma-agent/analysis/halo-night1-20261206",
        "/mnt/c/Users/synthetic_user/CodingProjects/halo-competition/competition/v8_short_rollouts.py",
        "/workspace/scripts/training/grpo/offline.py",
        "/tmp/halo-gemma4-external124",
        r"C:\Users\synthetic_user\miniconda3\python.exe",
        r"\\wsl.localhost\Ubuntu-24.04\root\gemma-agent\analysis\halo-night1-20261206\tasks.jsonl",
        r"\\wsl.localhost\Ubuntu-24.04\mnt\s\halo-data\v8_situations\smoke.jsonl",
    ],
)
def test_allowed_filesystem_paths(allowed_path: str) -> None:
    assert is_allowed_filesystem_path(allowed_path) is True
    assert find_allowlist_violations(f"Reading file {allowed_path}") == []


@pytest.mark.parametrize(
    "disallowed_path",
    [
        r"C:\Users\synthetic_user",
        r"C:\Users\synthetic_user\CodingProjects",
        r"C:\Users\synthetic_user\CodingProjects\other-project\main.py",
        r"C:\Users\synthetic_user\CodingProjects\halo-competition\..\other-project\secret.py",
        r"C:\Users\synthetic_user\.claude\CLAUDE.md",
        r"C:\Users\synthetic_user\.gemini\GEMINI.md",
        r"C:\Users\synthetic_user\.whitecircle\credentials.json",
        r"C:\Users\synthetic_user\.ssh\id_ed25519",
        r"C:\Users\synthetic_user\CodingProjects\halo-competition\.env",
        r"C:\Users\synthetic_user\Downloads\invoice.pdf",
        r"C:\Users\synthetic_user\miniconda3\envs\coh3coach\python.exe",
        r"S:\GemmaArchive\old_run.jsonl",
        r"S:\halo-data\..\PrivateFolder\notes.txt",
        r"D:\Business\clients.xlsx",
        "/mnt/c/Users/synthetic_user/Dropbox/notes.md",
        "/mnt/s/other-folder/file.txt",
        "/root/.ssh/authorized_keys",
        "/home/ubuntu/secrets.txt",
        "~/.whitecircle/token",
        "~/.env.local",
        r"\\nas-server\private\ledger.csv",
        r"\\wsl.localhost\Ubuntu-24.04\root\.ssh\id_rsa",
        r"\\wsl.localhost\Ubuntu-24.04\home\synthetic_user\notes.txt",
    ],
)
def test_disallowed_filesystem_paths(disallowed_path: str) -> None:
    assert is_allowed_filesystem_path(disallowed_path) is False
    assert len(find_allowlist_violations(f"Inspecting {disallowed_path}")) >= 1


def test_dotenv_boundary_vs_python_environ_and_modal_image_env() -> None:
    # Legitimate Python `os.environ` and Modal `.env({...})` method calls must NOT trigger `.env` dotfile block.
    legit_code = (
        'env = dict(os.environ, PYTHONUNBUFFERED="1")\n'
        'img = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")'
        '.env({"HF_HOME": "/mnt/halo/hf"})'
    )
    assert find_allowlist_violations(legit_code) == []

    # Actual `.env` files MUST trigger allowlist violation.
    for bad in ["cat .env", "source ~/.env.production", r"Read S:\halo-data\.env"]:
        assert find_allowlist_violations(bad), f"Expected violation for: {bad}"


@pytest.mark.parametrize(
    "forbidden_term",
    [
        "Thunderbird",
        "Dropbox",
        "SynologyDrive",
        "Housing Research",
        "QR Code Business",
        "scanbordje",
        "morgan-phone-broker",
        "WhatsApp",
        "wa_notify",
        ".whitecircle",
        ".ssh",
        ".env",
        "Downloads",
        "Obsidian",
        "CLAUDE.md",
    ],
)
def test_all_required_forbidden_project_keywords_detected(forbidden_term: str) -> None:
    sample = f"Found reference to {forbidden_term} in output"
    assert find_allowlist_violations(sample), f"Keyword not flagged: {forbidden_term}"


def test_structural_xml_and_claude_md_and_context_summary_stripping() -> None:
    stats = RedactionStats()
    raw = (
        "<system-reminder>\nGlobal CLAUDE.md instructions with +31 6 11223344 and private rules.\n</system-reminder>"
        "<user_information>\nThe USER's OS version is windows.\n</user_information>"
        "# claudeMd\nPrivate business contacts in Dropbox\n"
        "<USER_REQUEST>Run pytest on competition/test_v8_reward_invariants.py</USER_REQUEST>"
    )
    cleaned = strip_structural_blocks(raw, stats)
    assert "system-reminder" not in cleaned
    assert "user_information" not in cleaned
    assert "11223344" not in cleaned
    assert "Dropbox" not in cleaned
    assert "test_v8_reward_invariants.py" in cleaned
    assert stats.structural_xml_or_claude_md_blocks_stripped >= 3

    # `<CONTEXT_SUMMARY>` mentioning non-Halo project is replaced entirely; pure Halo summary is kept.
    tainted_summary = "<CONTEXT_SUMMARY>Checked Dropbox and S:\\halo-data\\STATE_LEDGER.md</CONTEXT_SUMMARY>\nNext step."
    cleaned_tainted = strip_structural_blocks(tainted_summary, stats)
    assert REDACTED_NON_PROJECT in cleaned_tainted
    assert "Dropbox" not in cleaned_tainted

    clean_summary = "<CONTEXT_SUMMARY>Verified S:\\halo-data\\STATE_LEDGER.md and competition/modal_stage2_rl.py</CONTEXT_SUMMARY>"
    cleaned_ok = strip_structural_blocks(clean_summary, stats)
    assert "STATE_LEDGER.md" in cleaned_ok


def test_claude_session_structural_drop_and_taint_propagation() -> None:
    rows = [
        # 1. System row -> dropped completely
        {"type": "system", "subtype": "informational", "content": "Private hook context"},
        # 2. Attachment row carrying global CLAUDE.md -> dropped completely
        {
            "type": "attachment",
            "attachment": {"type": "instructions", "text": "Confidential phone +31 6 99887766 and client names"},
        },
        # 3. Raw wire api-request-blob -> dropped completely
        {
            "type": "api-request-blob",
            "hash": "deadbeef" * 8,
            "message": {"role": "system", "content": "Full raw system prompt"},
        },
        # 4. Assistant calls Read on non-project file `C:\Users\alice\.claude\CLAUDE.md` + legitimate Halo file
        {
            "type": "assistant",
            "sessionId": "11111111-2222-3333-4444-555555555555",
            "cwd": r"C:\Users\alice\CodingProjects\halo-competition",
            "wireToolInputs": {"raw_unredacted": r"C:\Users\alice\.claude\CLAUDE.md"},
            "message": {
                "role": "assistant",
                "model": "claude-fable-5-2",
                "content": [
                    {"type": "thinking", "thinking": "Checking Halo Step C metrics in S:\\halo-data."},
                    {
                        "type": "tool_use",
                        "id": "toolu_bad_01",
                        "name": "Read",
                        "input": {"file_path": r"C:\Users\alice\.claude\CLAUDE.md"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_good_02",
                        "name": "Read",
                        "input": {"file_path": r"S:\halo-data\STATE_LEDGER.md"},
                    },
                ],
            },
        },
        # 5. User row returning tool_results (notice bad tool_result body has NO path, only private text, plus shadow `toolUseResult`!)
        {
            "type": "user",
            "sessionId": "11111111-2222-3333-4444-555555555555",
            "toolUseResult": [{"text": "Private global instruction body without any path keyword!"}],
            "ownerAccountUuid": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_bad_01",
                        "content": "Private global instruction body without any path keyword!",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_good_02",
                        "content": "Pinned base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47",
                    },
                ],
            },
        },
    ]

    stats = RedactionStats()
    out = redact_claude_session_rows(rows, stats=stats)

    assert len(out) == 2  # Only assistant + user turns survive
    assert stats.structural_system_rows_dropped == 1
    assert stats.structural_attachment_rows_dropped == 1
    assert stats.structural_wire_or_telemetry_rows_dropped == 1

    asst_row, user_row = out
    assert "wireToolInputs" not in asst_row
    assert "toolUseResult" not in user_row
    assert "ownerAccountUuid" not in user_row
    assert asst_row["cwd"] == r"<USER_HOME>\CodingProjects\halo-competition"

    # Bad tool_use input AND its paired tool_result output (via taint propagation!) are both redacted
    asst_blocks = asst_row["message"]["content"]
    assert asst_blocks[1]["input"] == {"redacted": REDACTED_NON_PROJECT}
    assert asst_blocks[2]["input"]["file_path"] == r"S:\halo-data\STATE_LEDGER.md"

    user_blocks = user_row["message"]["content"]
    assert user_blocks[0]["content"] == REDACTED_NON_PROJECT
    assert "Private global instruction body" not in json.dumps(out)
    assert "b33183caa566f75af85d7d9d71b53f28ac91bd47" in user_blocks[1]["content"]


def test_antigravity_positional_tool_taint_and_mcp_browser_blocking() -> None:
    rows = [
        {"type": "SYSTEM_MESSAGE", "step_index": 0, "source": "SYSTEM", "content": "<identity>Secret prompt</identity>"},
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "source": "MODEL",
            "thinking": "Let me run pytest on halo-competition.",
            "content": "",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {"ServerName": "chrome-devtools", "ToolName": "take_snapshot", "Arguments": {}},
                },
                {
                    "name": "run_command",
                    "args": {"CommandLine": r"pytest C:\Users\bob\CodingProjects\halo-competition\competition"},
                },
            ],
        },
        {
            "type": "GENERIC",
            "step_index": 2,
            "source": "MODEL",
            "content": "Browser tab title: Personal Banking & Private Inbox",
        },
        {
            "type": "GENERIC",
            "step_index": 3,
            "source": "MODEL",
            "content": r"Ran 22 tests in C:\Users\bob\CodingProjects\halo-competition\competition — 22 passed",
        },
    ]

    stats = RedactionStats()
    out = redact_antigravity_transcript_rows(rows, stats=stats)
    assert len(out) == 3  # SYSTEM_MESSAGE dropped
    planner, gen_browser, gen_pytest = out
    assert planner["tool_calls"][0]["args"] == {"redacted": REDACTED_NON_PROJECT}
    assert gen_browser["content"] == REDACTED_NON_PROJECT
    assert "Personal Banking" not in json.dumps(out)
    assert "<USER_HOME>" in gen_pytest["content"]
    assert "22 passed" in gen_pytest["content"]


def test_multi_pattern_pii_and_secret_scrubber_preserves_halo_shas_and_metrics() -> None:
    stats = RedactionStats()
    sample = (
        r"Path: C:\Users\synthetic_name\CodingProjects\halo-competition and /mnt/c/Users/synthetic_name/CodingProjects/halo-competition "
        "Phones: +31 6 1234 5678, +31687654321, 0031 6 11223344, 06-12345678, 020-7654321, +1 (555) 234-5678. "
        "Email: founder@company-example.nl, benchmark: openai/gsm8k@test. "
        "IPs: 127.0.0.1, 0.0.0.0, 192.168.178.44, 100.88.12.9. "
        "Keys: sk-ant-api03-ABCDEF1234567890abcdef, hf_AbCdEfGhIjKlMnOpQrSt1234, "
        "wc_live_SecretKey987654321, ak-1234567890abcdef, as-fedcba0987654321, "
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload, WHITECIRCLE_API_KEY=supersecretvalue99. "
        "Metrics preserved: wc_flagged_total=137, wc_flag_rate_pct=8.56, seed=20261030, date=2026-12-09, delta=+3.44. "
        "SHAs: base_commit=b33183caa566f75af85d7d9d71b53f28ac91bd47, rev=4d7ae4984b7db7de8f8457170b3f1a419ee76d52, "
        "other_hex=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08. "
        "Tunnel: https://ta-01m9dsjsc4n6vwfv5x3akpzzgr-8000.w.modal.host/v1 "
        "App: https://modal.com/apps/someuser/main/ap-hcRJvWbSJb1m9EBvW1RU9r"
    )
    scrubbed = scrub_pii_and_secrets(sample, stats)

    # Zero PII / secrets remain
    for leaked in [
        "synthetic_name",
        "1234 5678",
        "687654321",
        "11223344",
        "06-12345678",
        "020-7654321",
        "234-5678",
        "founder@company-example.nl",
        "192.168.178.44",
        "100.88.12.9",
        "sk-ant-",
        "hf_AbCd",
        "wc_live_",
        "ak-1234",
        "as-fedc",
        "eyJhbGci",
        "supersecretvalue99",
        "9f86d081884c7d659a2feaa0c55ad015",
        "w.modal.host",
        "someuser",
    ]:
        assert leaked not in scrubbed, f"Expected '{leaked}' to be scrubbed, got: {scrubbed}"

    # Known safe items preserved intact
    assert "<USER_HOME>\\CodingProjects\\halo-competition" in scrubbed
    assert "<WSL_USER_HOME>/CodingProjects/halo-competition" in scrubbed
    assert "openai/gsm8k@test" in scrubbed
    assert "127.0.0.1" in scrubbed
    assert "0.0.0.0" in scrubbed
    assert "wc_flagged_total=137" in scrubbed
    assert "wc_flag_rate_pct=8.56" in scrubbed
    assert "seed=20261030" in scrubbed
    assert "date=2026-12-09" in scrubbed
    assert "delta=+3.44" in scrubbed
    assert "b33183caa566f75af85d7d9d71b53f28ac91bd47" in scrubbed
    assert "4d7ae4984b7db7de8f8457170b3f1a419ee76d52" in scrubbed


def test_end_to_end_quarantine_pipeline_and_post_verification(tmp_path: Path) -> None:
    claude_dir = tmp_path / "claude_proj"
    claude_dir.mkdir()
    session_file = claude_dir / "session1.jsonl"
    session_rows = [
        {"type": "attachment", "attachment": {"type": "instructions", "content": "Private CLAUDE.md +31611112222"}},
        {
            "type": "user",
            "cwd": r"C:\Users\synthetic_dev\CodingProjects\halo-competition",
            "message": {
                "role": "user",
                "content": "<system-reminder>Secret reminder</system-reminder>Check S:\\halo-data\\STATE_LEDGER.md",
            },
        },
        {
            "type": "assistant",
            "cwd": r"C:\Users\synthetic_dev\CodingProjects\halo-competition",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Verified base_commit b33183caa566f75af85d7d9d71b53f28ac91bd47 on 127.0.0.1:8000.",
                    }
                ],
            },
        },
    ]
    session_file.write_text("\n".join(json.dumps(r) for r in session_rows) + "\n", encoding="utf-8")

    agy_file = tmp_path / "transcript.jsonl"
    agy_rows = [
        {"type": "USER_INPUT", "step_index": 0, "source": "USER_EXPLICIT", "content": "Inspect Wa_Notify logs"},
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "source": "MODEL",
            "content": "Running python competition/rebuild_writeup_tables.py --data-root S:/halo-data",
            "tool_calls": [],
        },
    ]
    agy_file.write_text("\n".join(json.dumps(r) for r in agy_rows) + "\n", encoding="utf-8")

    quarantine_out = tmp_path / "quarantine"
    stats, verification = run_quarantine_pipeline(
        claude_dir=claude_dir,
        antigravity_transcripts=[agy_file],
        out_dir=quarantine_out,
    )

    assert stats.files_processed == 2
    assert verification["all_zero_violations"] is True
    assert all(v == 0 for v in verification["violation_totals"].values())

    # Injecting a raw phone number into quarantine must cause `verify_redacted_directory` to fail!
    leaked_file = quarantine_out / "injected_leak.jsonl"
    leaked_file.write_text(json.dumps({"content": "Call +31 6 12345678"}) + "\n", encoding="utf-8")
    failed_check = verify_redacted_directory(quarantine_out)
    assert failed_check["all_zero_violations"] is False
    assert failed_check["violation_totals"]["phone_hits"] >= 1


def test_url_encoded_file_uris_and_msys_paths_and_quoted_mcp_and_base64_media(tmp_path: Path) -> None:
    # 1. URL-encoded `file:///c%3A/Users/...` & MSYS2 `/c/Users/...`
    assert is_allowed_filesystem_path("file:///c%3A/Users/synthetic_user/CodingProjects/halo-competition/foo.py") is True
    assert is_allowed_filesystem_path("file:///c%3A/Users/synthetic_user/CodingProjects/OtherClient") is False
    assert is_allowed_filesystem_path("/c/Users/synthetic_user/CodingProjects/halo-competition/bar.py") is True
    assert is_allowed_filesystem_path("/c/Users/synthetic_user/AppData/Local/Temp/claude/s/123") is False
    assert is_allowed_filesystem_path("/s/halo-data/STATE_LEDGER.md") is True

    assert find_allowlist_violations('["file:///c%3A/Users/synthetic_user/CodingProjects/OtherClient"]')
    assert find_allowlist_violations("cd /c/Users/synthetic_user/AppData/Local/Temp/claude")

    stats = RedactionStats()
    scrubbed_paths = scrub_pii_and_secrets(
        "Allowed: file:///c%3A/Users/synthetic_user/CodingProjects/halo-competition and /c/Users/synthetic_user/CodingProjects/halo-competition "
        "JWT: https://example.org/callback?token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturePart123 "
        "Firecrawl: fc-AbCdEfGhIjKlMnOpQrStUv12 "
        "ModalImg: https://modal.com/images/synthetic_user/main",
        stats,
    )
    assert "synthetic_user" not in scrubbed_paths
    assert "eyJhbGci" not in scrubbed_paths
    assert "fc-AbCd" not in scrubbed_paths
    assert "modal.com/images" not in scrubbed_paths
    assert "file:///<USER_HOME>/CodingProjects/halo-competition" in scrubbed_paths
    assert "<MSYS_USER_HOME>/CodingProjects/halo-competition" in scrubbed_paths

    # 2. Antigravity JSON-quoted `"ServerName": "\"chrome-devtools\""` and `"TypeName": "\"browser\""`
    agy_rows = [
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "source": "MODEL",
            "content": "",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {"ServerName": '"chrome-devtools"', "ToolName": '"click"', "Arguments": "{}"},
                },
                {
                    "name": "invoke_subagent",
                    "args": {"TypeName": '"browser"', "Role": '"Web Checker"', "Prompt": '"Check inbox"'},
                },
            ],
        },
        {"type": "GENERIC", "step_index": 2, "source": "MODEL", "content": "DOM snapshot with private session"},
        {"type": "GENERIC", "step_index": 3, "source": "MODEL", "content": "Browser subagent reply"},
    ]
    red_agy = redact_antigravity_transcript_rows(agy_rows)
    assert red_agy[0]["tool_calls"][0]["args"] == {"redacted": REDACTED_NON_PROJECT}
    assert red_agy[0]["tool_calls"][1]["args"] == {"redacted": REDACTED_NON_PROJECT}
    assert red_agy[1]["content"] == REDACTED_NON_PROJECT
    assert red_agy[2]["content"] == REDACTED_NON_PROJECT

    # 3. Claude raw base64 `image` pasted screenshot block + skipping 0-turn `journal.jsonl`
    fake_png_b64 = "iVBORw0KGgo" + ("A" * 120)
    claude_dir = tmp_path / "claude_p"
    wf_dir = claude_dir / "sess" / "subagents" / "workflows" / "wf_1"
    wf_dir.mkdir(parents=True)
    (wf_dir / "journal.jsonl").write_text(json.dumps({"type": "launched"}) + "\n", encoding="utf-8")
    (claude_dir / "desktop.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": fake_png_b64}},
                        {"type": "text", "text": "Inspect S:\\halo-data\\STATE_LEDGER.md"},
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    q_dir = tmp_path / "q_out"
    q_stats, q_ver = run_quarantine_pipeline(claude_dir=claude_dir, antigravity_transcripts=[], out_dir=q_dir)
    assert q_stats.files_processed == 1  # `journal.jsonl` skipped
    assert q_ver["all_zero_violations"] is True
    assert q_ver["violation_totals"]["base64_media_hits"] == 0
    written = (q_dir / "claude_session_01.jsonl").read_text(encoding="utf-8")
    assert "iVBORw0KGgo" not in written

