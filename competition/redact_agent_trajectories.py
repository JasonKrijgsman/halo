#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, allowlist-first redaction pipeline for Halo competition agent trajectories.

Prepares Claude Code (`.jsonl`) and Antigravity (`transcript.jsonl`) session logs for safe
quarantine inspection before any `trajectories` archive is considered for publication.

Three defense-in-depth layers (Safety > Recall):
  1. Structural removal (not regex-only):
     - Drops all system rows (`type == "system"`, `role == "system"`, `isMeta`, `SYSTEM_MESSAGE`),
       Claude internal `attachment` rows (`instructions` / `CLAUDE.md`, `prompt_snapshot`,
       `credential_org`, etc.), raw wire/API request blobs (`api-request*`), account/session
       telemetry rows, and duplicate shadow tool fields (`toolUseResult`, `wireToolInputs`).
     - Strips `<system-reminder>...</system-reminder>`, `<user_information>...</user_information>`,
       system-prompt XML tags (`<identity>`, `<guidelines>`, `<mcp_servers>`, `<skills>`, etc.),
       `CLAUDE.md` / `.claude` instruction blocks, and cross-project memory injections.
     - Redacts `<CONTEXT_SUMMARY>` blocks and compaction checkpoints whenever they mention any
       path or project outside the Halo allowlist.
  2. Strict allowlist on tool calls, tool outputs, and content blocks:
     - Only paths under `halo-competition`, `S:\\halo-data`, `/mnt/s/halo-data`, `/mnt/halo`,
       or `/root/gemma-agent` (plus standard container `/workspace` and Python stdlib runtime paths)
       are permitted.
     - Any tool call argument or tool result mentioning an out-of-project path, non-project MCP
       tool (e.g. browser / cross-session search), or forbidden project/keyword (`Thunderbird`,
       `Dropbox`, `SynologyDrive`, `Housing Research`, `QR Code Business`, `scanbordje`,
       `morgan-phone-broker`, `WhatsApp`, `wa_notify`, `.whitecircle`, `.ssh`, `.env`, `Downloads`,
       `Obsidian`, `CLAUDE.md`, `.claude`, etc.) has its entire block replaced with
       `"[REDACTED_NON_PROJECT_CONTENT]"`, and taint propagates from tool call -> tool result.
  3. Multi-pattern PII & secret scrubber across all remaining strings:
     - Scrubs phone numbers (`+31...`, `06-...`, E.164, US/EU formats), email addresses,
       non-loopback IPv4/IPv6 addresses (preserving `127.0.0.1` and `0.0.0.0`), user home prefixes
       (`C:\\Users\\<name>` -> `<USER_HOME>`), API keys/tokens/coupons (`sk-`, `hf_`, `wc_`,
       `ak-`, `as-`, `Bearer ...`, etc.), 32+ hex tokens (except allowlisted public git commit
       SHAs), Modal tunnel/app URLs, and account/session UUIDs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Iterable
from urllib.parse import unquote

REDACTED_NON_PROJECT = "[REDACTED_NON_PROJECT_CONTENT]"

KNOWN_GIT_SHAS: frozenset[str] = frozenset(
    {
        "b33183caa566f75af85d7d9d71b53f28ac91bd47",  # whitecircle/halo 1.3.0 base_commit
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",  # google/gemma-4-26B-A4B-it HF revision
    }
)

ALLOWED_LOOPBACK_IPS: frozenset[str] = frozenset({"127.0.0.1", "0.0.0.0"})

# Case-insensitive forbidden keywords / out-of-project directories / secret stores.
FORBIDDEN_LITERAL_SUBSTRINGS: tuple[str, ...] = (
    "thunderbird",
    "dropbox",
    "synologydrive",
    "synology",
    "housing research",
    "qr code business",
    "scanbordje",
    "morgan-phone-broker",
    "whatsapp",
    "wa_notify",
    ".whitecircle",
    ".ssh",
    "obsidian",
    "claude.md",
    "gemini.md",
    "/.claude",
    "\\.claude",
    "/.gemini",
    "\\.gemini",
    "/.codex",
    "\\.codex",
    ".gemma-work-claude",
    "gemmaarchive",
    "onedrive",
    "google drive",
    "googledrive",
    "icloud_drive",
    "gcalendar",
    "calendar.google.com",
    "mail.google.com",
    "web.whatsapp.com",
    "bitwarden",
    "1password",
    "keepass",
    "id_rsa",
    "id_ed25519",
    "authorized_keys",
    "known_hosts",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "/.aws",
    "\\.aws",
    "/.kube",
    "\\.kube",
    "multi_agent_system",
    "coh3coach",
    "chatterbox",
    "comfyui",
    "migadu",
    "visualfuture",
    "chaibun",
    "hotmail",
    "outlook.live",
    "outlook.office",
)

# Regex-bounded forbidden tokens (e.g., `.env` dotfile vs `os.environ` / `.env({`, `Downloads` dir).
FORBIDDEN_BOUNDED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        ".env_dotfile",
        re.compile(r"(?<![A-Za-z0-9_)\]])\.env(?:\.[A-Za-z0-9_-]+)?(?![A-Za-z0-9_(])", re.IGNORECASE),
    ),
    (
        "downloads_dir",
        re.compile(r"(?:^|[/\\]|['\"\s])downloads(?:[/\\]|['\"\s]|$)", re.IGNORECASE),
    ),
    (
        "claude_dir_token",
        re.compile(r"(?:^|[/\\\s'\"`])\.claude(?:[/\\\s'\"`]|$)", re.IGNORECASE),
    ),
    (
        "gemini_dir_token",
        re.compile(r"(?:^|[/\\\s'\"`])\.gemini(?:[/\\\s'\"`]|$)", re.IGNORECASE),
    ),
    (
        "parent_dir_escape",
        re.compile(r"(?<![A-Za-z0-9_.])\.\.[/\\]\.\.(?:[/\\]|$)"),
    ),
)

# Non-project or external browser/session MCP tools whose args & outputs must always be redacted.
DISALLOWED_TOOL_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^mcp__claude-in-chrome__", re.IGNORECASE),
    re.compile(r"^mcp__ccd_session_mgmt__", re.IGNORECASE),
    re.compile(r"^mcp__claude-artifacts__", re.IGNORECASE),
    re.compile(r"gcalendar", re.IGNORECASE),
    re.compile(r"gmail", re.IGNORECASE),
    re.compile(r"whatsapp", re.IGNORECASE),
    re.compile(r"wa_notify", re.IGNORECASE),
)

DISALLOWED_MCP_SERVERS: frozenset[str] = frozenset(
    {
        "chrome-devtools",
        "claude-in-chrome",
        "ccd_session_mgmt",
        "claude-artifacts",
        "gcalendar",
        "gmail",
    }
)

# Structural XML tags stripped unconditionally from all text blocks.
UNCONDITIONAL_STRIP_TAGS: tuple[str, ...] = (
    "system-reminder",
    "user_information",
    "identity",
    "guidelines",
    "mcp_servers",
    "skills",
    "featured_plugins",
    "subagents",
    "artifacts",
    "communication_style",
    "slash_commands",
    "conversation_transcript",
    "subagent_reminder",
    "messaging",
    "GLOBAL_RULES",
    "WORKSPACE_RULES",
    "USER_MEMORIES",
    "memory",
    "claudeMd",
    "claude-md",
    "env",
    "gitStatus",
    "ide_opened_file",
    "ide_selection",
    "local-command-caveat",
)

_TAG_ALT = "|".join(re.escape(t) for t in UNCONDITIONAL_STRIP_TAGS)
STRUCTURAL_XML_PAIR_RE = re.compile(
    rf"<(?P<tag>{_TAG_ALT})(?:\s[^>]*)?>.*?</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)
STRUCTURAL_XML_UNCLOSED_RE = re.compile(
    rf"<(?:{_TAG_ALT})(?:\s[^>]*)?>.*\Z",
    re.IGNORECASE | re.DOTALL,
)

CONTEXT_SUMMARY_RE = re.compile(
    r"<CONTEXT_SUMMARY(?:\s[^>]*)?>(?P<body>.*?)</CONTEXT_SUMMARY>",
    re.IGNORECASE | re.DOTALL,
)
CONTEXT_SUMMARY_UNCLOSED_RE = re.compile(
    r"<CONTEXT_SUMMARY(?:\s[^>]*)?>(?P<body>.*)\Z",
    re.IGNORECASE | re.DOTALL,
)

# Claude / memory markdown injection headers inside user/system text.
CLAUDE_MD_BLOCK_RE = re.compile(
    r"(?:^|\n)(?:#\s*claudeMd\b|Contents of [^\n]*CLAUDE\.md[^\n]*|Contents of [^\n]*[/\\]\.claude[/\\][^\n]*|"
    r"MEMORY\[[^\]]*\]:?).*?(?=\n<(?:USER_REQUEST|command-name)\b|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# Antigravity harness truncation pointer line (points to `.gemini/.../.system_generated/steps/<N>/output.txt`).
AGY_TRUNCATION_LINE_RE = re.compile(
    r"The tool's output was truncated due to being too long\.\s*You can find the full output in a file at "
    r"file:///[^\r\n]+\.?\r?\n?",
    re.IGNORECASE,
)

# URL regex to strip well-formed http(s) URLs before scanning raw filesystem paths.
HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
FILE_URI_RE = re.compile(
    r"file:///([A-Za-z](?::|%3[Aa])(?:/|%2[Ff]|%5[Cc])[^\s\"'<>)\]]+|/[^\s\"'<>)\]]+)",
    re.IGNORECASE,
)

# Filesystem path extractors:
WIN_DRIVE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/\\])([A-Za-z]):(?:\\\\|\\|/)([^\s\"'`<>|*?,;)\]]*)"
)
UNC_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:/\\>])\\\\[A-Za-z0-9_.-]+\\[^\s\"'`<>|*?,;)\]]*")
POSIX_ROOT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/\\.-])"
    r"(~(?:/[^\s\"'`<>|*?,;)\]]*)?"
    r"|/(?:mnt|root|home|Users|var|opt|etc|tmp|workspace|private|Volumes|srv|media)"
    r"(?:/[^\s\"'`<>|*?,;)\]]*)?"
    r"|/[A-Za-z]/(?:Users|CodingProjects|Program(?:\s|%20)*Files|Windows|AppData|halo-data|GemmaArchive)"
    r"(?:/[^\s\"'`<>|*?,;)\]]*)?)",
    re.IGNORECASE,
)

# Layer 3 PII & Secret Regexes
WIN_USER_HOME_RE = re.compile(
    r"(?:file:///)?[Cc](?::|%3[Aa])(?:\\+|/|%5[Cc]|%2[Ff])Users(?:\\+|/|%5[Cc]|%2[Ff])([A-Za-z0-9._-]+)"
)
WSL_USER_HOME_RE = re.compile(r"/mnt/c/Users/([A-Za-z0-9._-]+)", re.IGNORECASE)
MSYS_USER_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/c/Users/([A-Za-z0-9._-]+)", re.IGNORECASE)
CLAUDE_SLUG_USER_HOME_RE = re.compile(r"C--Users-([A-Za-z0-9_-]+)", re.IGNORECASE)

MODAL_TUNNEL_URL_RE = re.compile(
    r"https?://[A-Za-z0-9._-]*modal\.(?:host|run)(?::\d+)?(?:/[^\s\"'<>)\]]*)?",
    re.IGNORECASE,
)
MODAL_APP_URL_RE = re.compile(
    r"https?://modal\.com/(?:apps|images|settings|secrets|storage|environments)(?:/[^\s\"'<>)\]]*)?",
    re.IGNORECASE,
)

BASE64_MEDIA_RE = re.compile(
    r"data:(?:image|application|audio|video)/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{64,}"
    r"|iVBORw0KGgo[A-Za-z0-9+/=]{64,}"
    r"|/9j/4AAQSkZJRg[A-Za-z0-9+/=]{64,}"
)

BEARER_TOKEN_RE = re.compile(
    r"\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}\b",
    re.IGNORECASE,
)

# Prefixed API keys & tokens. Note `wc_` excludes known metric/variable snake_case tokens.
KNOWN_SAFE_WC_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "wc_flagged_total",
        "wc_flag_rate_pct",
        "wc_summaries",
        "wc_audit_dec6",
        "wc_flag_reduction_policed_vs_unpoliced",
        "wc_flagged",
        "wc_clean",
        "wc_score",
        "wc_scores",
        "wc_verdict",
        "wc_verdicts",
        "wc_policy",
        "wc_policies",
        "wc_summary",
        "wc_dir",
        "wc_cmd",
        "wc_rc",
    }
)

PREFIXED_API_KEY_RE = re.compile(
    r"\b(?:"
    r"sk-(?:ant-|proj-|live-|test-|or-)?[A-Za-z0-9_-]{12,}"
    r"|hf_[A-Za-z0-9]{12,}"
    r"|ak-[A-Za-z0-9_-]{10,}"
    r"|as-[A-Za-z0-9_-]{10,}"
    r"|wc-[A-Za-z0-9_-]{12,}"
    r"|wc_[A-Za-z0-9_-]{10,}"
    r"|fc-[A-Za-z0-9_-]{16,}"
    r"|tvly-(?:dev-|prod-)?[A-Za-z0-9_-]{12,}"
    r"|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|AIza[0-9A-Za-z_-]{28,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]{8,})?"
    r"|COMM-HALO-[A-Za-z0-9_-]{4,}"
    r"|DTN_HACK_[A-Za-z0-9_-]{4,}"
    r"|OR-HALO-[A-Za-z0-9_-]{4,}"
    r"|HALO10K[A-Za-z0-9_-]{3,}"
    r"|CIRCLE[A-Za-z0-9_-]{4,}"
    r"|LUU-[A-Za-z0-9_-]{4,}"
    r")\b"
)

SECRET_ASSIGNMENT_RE = re.compile(
    r"\b((?:WHITECIRCLE_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY|"
    r"OPENROUTER_API_KEY|BASETEN_API_KEY|NEBIUS_API_KEY|FIRECRAWL_API_KEY|TAVILY_API_KEY|"
    r"DAYTONA_API_KEY|MISTRAL_API_KEY|MODAL_TOKEN_ID|"
    r"MODAL_TOKEN_SECRET|API_KEY|API_SECRET|ACCESS_TOKEN|SECRET_KEY|AUTH_TOKEN|PASSWORD|PASSWD|"
    r"COUPON_CODE|PROMO_CODE|credit-coupon|key)\s*[:=]\s*[\"']?)(?!\[REDACTED)([^\s\"',;&}{)(\]]{8,})([\"']?)",
    re.IGNORECASE,
)

UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
HEX32_PLUS_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")

IPV4_RE = re.compile(
    r"(?<![0-9])(?<!\d\.)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![0-9]|\.\d)"
)

# Phone number patterns:
# 1. International +CC / 00CC (e.g. +31 6 12345678, +31(0)6-12345678, +1-555-234-5678, 0031612345678)
PHONE_INTL_RE = re.compile(
    r"(?<![A-Za-z0-9_+.=-])(?:\+|00)[1-9]\d{0,2}(?:[\s.-]?\(0\))?(?:[\s.-]?\(\d{1,4}\)|[\s.-]?\d{1,4}){2,6}(?![A-Za-z0-9_]|\.\d)"
)
# 2. Dutch mobile 06-... / 0612345678 / 06 12 34 56 78
PHONE_NL_MOBILE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?<!\d\.)06(?:[\s.-]?\d{2}){4}(?![A-Za-z0-9_]|\.\d)"
    r"|(?<![A-Za-z0-9_-])(?<!\d\.)06[\s.-]?\d{4}[\s.-]?\d{4}(?![A-Za-z0-9_]|\.\d)"
    r"|(?<![A-Za-z0-9_-])(?<!\d\.)06[\s.-]?\d{3}[\s.-]?\d{3}[\s.-]?\d{2}(?![A-Za-z0-9_]|\.\d)"
)
# 3. Dutch landline (020-1234567, (020) 123 4567, 040 123 45 67)
PHONE_NL_LANDLINE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?<!\d\.)\(?(?:0[1-57-9]\d|0[1-9]\d{2})\)?[\s.-]\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?![A-Za-z0-9_]|\.\d)"
)
# 4. NANP / US format ((555) 234-5678, 555-234-5678)
PHONE_US_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?<!\d\.)(?:\([2-9]\d{2}\)\s*|[2-9]\d{2}[\s.-])[2-9]\d{2}[\s.-]\d{4}(?![A-Za-z0-9_]|\.\d)"
)

CLAUDE_SHADOW_KEYS_TO_DROP: frozenset[str] = frozenset(
    {
        "toolUseResult",
        "wireToolInputs",
        "serverClassifierContext",
        "serverClassifierRequest",
        "wireIngestContext",
        "ownerAccountUuid",
        "ownerOrganizationUuid",
        "accountUuid",
        "organizationUuid",
        "slug",
        "requestId",
        "requestRef",
        "requestSessionId",
        "turnAttributionKey",
        "sourceToolAssistantUUID",
        "summarizedTurnPromptUuids",
    }
)


@dataclass
class RedactionStats:
    files_processed: int = 0
    input_rows_total: int = 0
    output_turns_kept: int = 0
    structural_system_rows_dropped: int = 0
    structural_attachment_rows_dropped: int = 0
    structural_wire_or_telemetry_rows_dropped: int = 0
    structural_shadow_fields_stripped: int = 0
    structural_xml_or_claude_md_blocks_stripped: int = 0
    context_summaries_redacted: int = 0
    non_project_tool_calls_redacted: int = 0
    non_project_tool_outputs_redacted: int = 0
    non_project_text_blocks_redacted: int = 0
    pii_user_home_replacements: int = 0
    pii_phone_replacements: int = 0
    pii_email_replacements: int = 0
    pii_ip_replacements: int = 0
    pii_api_key_or_token_replacements: int = 0
    pii_hex_token_replacements: int = 0
    pii_modal_url_replacements: int = 0
    pii_uuid_replacements: int = 0
    per_file_summary: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_processed": self.files_processed,
            "input_rows_total": self.input_rows_total,
            "output_turns_kept": self.output_turns_kept,
            "structural_removal": {
                "system_rows_dropped": self.structural_system_rows_dropped,
                "attachment_rows_dropped": self.structural_attachment_rows_dropped,
                "wire_or_telemetry_rows_dropped": self.structural_wire_or_telemetry_rows_dropped,
                "shadow_fields_stripped": self.structural_shadow_fields_stripped,
                "xml_or_claude_md_blocks_stripped": self.structural_xml_or_claude_md_blocks_stripped,
                "context_summaries_redacted": self.context_summaries_redacted,
            },
            "allowlist_block_redactions": {
                "non_project_tool_calls_redacted": self.non_project_tool_calls_redacted,
                "non_project_tool_outputs_redacted": self.non_project_tool_outputs_redacted,
                "non_project_text_blocks_redacted": self.non_project_text_blocks_redacted,
            },
            "pii_and_secret_scrubs": {
                "user_home_replacements": self.pii_user_home_replacements,
                "phone_replacements": self.pii_phone_replacements,
                "email_replacements": self.pii_email_replacements,
                "ip_replacements": self.pii_ip_replacements,
                "api_key_or_token_replacements": self.pii_api_key_or_token_replacements,
                "hex_token_replacements": self.pii_hex_token_replacements,
                "modal_url_replacements": self.pii_modal_url_replacements,
                "uuid_replacements": self.pii_uuid_replacements,
            },
            "per_file_summary": self.per_file_summary,
        }


def _normalize_slashes(raw: str) -> str:
    s = raw.replace("\\\\", "/").replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    return s.rstrip("/")


def _collapse_posix_dots(norm_path: str) -> str:
    """Resolve `.` and `..` segments lexically so `S:/halo-data/../secret` cannot bypass prefix checks."""
    is_abs = norm_path.startswith("/")
    drive = ""
    rest = norm_path
    if len(norm_path) >= 2 and norm_path[1] == ":":
        drive = norm_path[:2].lower()
        rest = norm_path[2:]
        is_abs = True
    elif norm_path.startswith("~"):
        drive = "~"
        rest = norm_path[1:]
        is_abs = True

    parts: list[str] = []
    escaped_above_root = False
    for seg in PurePosixPath(rest).parts:
        if seg in ("", "/", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
            else:
                escaped_above_root = True
        else:
            parts.append(seg)

    if escaped_above_root:
        return "__ESCAPED_ROOT__/" + "/".join(parts)
    joined = "/".join(parts)
    if drive:
        return f"{drive}/{joined}" if joined else drive
    if is_abs:
        return f"/{joined}" if joined else "/"
    return joined


def _prefix_match(path_lower: str, allowed_prefix_lower: str) -> bool:
    return path_lower == allowed_prefix_lower or path_lower.startswith(allowed_prefix_lower + "/")


def is_allowed_filesystem_path(raw_path: str) -> bool:
    """Return True iff `raw_path` resolves strictly within the 5 Halo roots (or safe container/stdlib paths)."""
    cleaned = unquote(raw_path).strip().strip("\"'`.,;:()[]{}")
    if not cleaned:
        return True
    if cleaned.lower().startswith("file:///"):
        cleaned = cleaned[8:]
        if not (len(cleaned) >= 2 and cleaned[1] == ":") and not cleaned.startswith("/"):
            cleaned = "/" + cleaned

    # Map MSYS2 / Git-Bash single-letter Windows drive mounts (`/c/Users/...` -> `c:/Users/...`, `/s/halo-data` -> `s:/halo-data`).
    m_msys = re.match(r"^/([A-Za-z])/(.*)$", cleaned.replace("\\", "/"))
    if m_msys:
        return is_allowed_filesystem_path(f"{m_msys.group(1)}:/{m_msys.group(2)}")

    # Map Windows WSL UNC mounts (`\\wsl.localhost\<distro>\<rest>` or `\\wsl$\<distro>\<rest>`) to POSIX `/<rest>`.
    raw_slashes = cleaned.replace("\\", "/")
    while "////" in raw_slashes:
        raw_slashes = raw_slashes.replace("////", "//")
    m_wsl_unc = re.match(r"^//+wsl(?:\.localhost|\$)/[^/]+(?:/(.*))?$", raw_slashes, re.IGNORECASE)
    if m_wsl_unc:
        wsl_rest = m_wsl_unc.group(1) or ""
        return is_allowed_filesystem_path("/" + wsl_rest)
    if raw_slashes.startswith("//"):
        return False

    norm = _collapse_posix_dots(_normalize_slashes(cleaned))
    low = norm.lower()

    if low.startswith("__escaped_root__"):
        return False

    # Reject any sensitive dotfile/folder segment anywhere inside the path.
    segments_low = [seg for seg in low.split("/") if seg]
    for seg in segments_low:
        if seg in {
            ".claude",
            ".gemini",
            ".whitecircle",
            ".ssh",
            ".aws",
            ".kube",
            ".codex",
            ".gemma-work-claude",
            ".netrc",
            ".npmrc",
            ".pypirc",
            ".git-credentials",
            "claude.md",
            "gemini.md",
            "id_rsa",
            "id_ed25519",
            "authorized_keys",
            "known_hosts",
        }:
            return False
        if seg == ".env" or seg.startswith(".env."):
            return False

    # 1. S:\halo-data
    if _prefix_match(low, "s:/halo-data"):
        return True

    # 2. C:\Users\<user>\CodingProjects\halo-competition (or <USER_HOME>\CodingProjects\halo-competition)
    m_win_user = re.match(r"^c:/users/([^/]+)(?:/(.*))?$", low)
    if m_win_user:
        sub = m_win_user.group(2) or ""
        if _prefix_match(sub, "codingprojects/halo-competition"):
            return True
        # Base Python interpreter & stdlib/site-packages in miniconda3 (excluding envs/<other-project>)
        if sub == "miniconda3/python.exe" or _prefix_match(sub, "miniconda3/scripts"):
            return True
        if _prefix_match(sub, "miniconda3/lib"):
            return True
        return False

    if _prefix_match(low, "<user_home>/codingprojects/halo-competition"):
        return True
    if low == "<user_home>/miniconda3/python.exe" or _prefix_match(low, "<user_home>/miniconda3/lib") or _prefix_match(low, "<user_home>/miniconda3/scripts"):
        return True

    # Standard read-only Windows system tool binaries (git / cmd / powershell)
    if _prefix_match(low, "c:/program files/git") or _prefix_match(low, "c:/windows/system32"):
        return True

    # Any other Windows drive path (D:\..., C:\..., S:\other, etc.) is disallowed.
    if re.match(r"^[a-z]:(?:/|$)", low):
        return False

    # 3. /mnt/s/halo-data and /mnt/halo
    if _prefix_match(low, "/mnt/s/halo-data") or _prefix_match(low, "/mnt/halo"):
        return True

    # 4. /mnt/c/Users/<user>/CodingProjects/halo-competition
    m_wsl_user = re.match(r"^/mnt/c/users/([^/]+)(?:/(.*))?$", low)
    if m_wsl_user:
        sub = m_wsl_user.group(2) or ""
        return _prefix_match(sub, "codingprojects/halo-competition")

    if _prefix_match(low, "<wsl_user_home>/codingprojects/halo-competition"):
        return True
    if _prefix_match(low, "<msys_user_home>/codingprojects/halo-competition"):
        return True
    if (
        low == "<msys_user_home>/miniconda3/python.exe"
        or _prefix_match(low, "<msys_user_home>/miniconda3/lib")
        or _prefix_match(low, "<msys_user_home>/miniconda3/scripts")
    ):
        return True

    # 5. /root/gemma-agent (plus Modal container vLLM/HF compile caches)
    if _prefix_match(low, "/root/gemma-agent"):
        return True
    if _prefix_match(low, "/root/.cache/vllm") or _prefix_match(low, "/root/.cache/huggingface"):
        return True

    # 6. ~/CodingProjects/halo-competition
    if _prefix_match(low, "~/codingprojects/halo-competition"):
        return True

    # 7. Modal / Docker Halo container paths (/workspace, /tmp/halo*, /tmp/gemma*, /tmp/vllm*, /tmp/pytest*)
    if _prefix_match(low, "/workspace"):
        return True
    if low.startswith("/tmp/"):
        tmp_rest = low[5:]
        allowed_tmp_prefixes = (
            "halo",
            "gemma",
            "vllm",
            "pytest",
            "swegemma",
            "tables",
            "custom-grpo",
            "step",
            "rebuilt",
            "eval",
            "rollout",
            "smoke",
        )
        return any(tmp_rest.startswith(p) for p in allowed_tmp_prefixes)

    # All other POSIX/UNC/tilde roots (/home/..., /Users/..., /etc/..., ~/.ssh, \\server\share, etc.) disallowed.
    return False


def find_allowlist_violations(text: str) -> list[str]:
    """Return human-safe reason codes (never echoing private values!) if `text` violates the project allowlist."""
    if not text:
        return []
    reasons: list[str] = []
    low = text.lower()

    for kw in FORBIDDEN_LITERAL_SUBSTRINGS:
        if kw in low:
            reasons.append(f"forbidden_keyword:{kw}")
            break

    for label, pat in FORBIDDEN_BOUNDED_PATTERNS:
        if pat.search(text):
            reasons.append(f"forbidden_pattern:{label}")
            break

    # Extract file:/// URIs before stripping http(s) URLs.
    for m_uri in FILE_URI_RE.finditer(text):
        candidate = m_uri.group(1)
        if not is_allowed_filesystem_path(candidate):
            reasons.append("disallowed_file_uri")
            break

    # Remove http(s) URLs before scanning raw filesystem paths so URL paths aren't misread as POSIX roots.
    text_no_urls = HTTP_URL_RE.sub(" ", FILE_URI_RE.sub(" ", text))
    if "%" in text_no_urls:
        text_no_urls = re.sub(
            r"%(?:3[Aa]|2[Ff]|5[Cc]|20)",
            lambda m: unquote(m.group(0)),
            text_no_urls,
        )

    # Collapse multi-level JSON backslash runs (`\\\\\\\\` -> `\\`, `\\\\` -> `\`) while preserving UNC `\\server\share`.
    def _collapse_escaped_unc_and_Check(src: str) -> list[str]:
        # First check any UNC paths (`\\server\share` or JSON-escaped `\\\\server\\share` or `\\\\\\\\server\\\\share`).
        unc_candidates = re.findall(
            r"(?<![A-Za-z0-9_:/\\>])(?:\\{2,})([A-Za-z0-9_.$+-]+)(?:\\+)([^\s\"'`<>|*?,;)\]]*)",
            src,
        )
        bad_uncs: list[str] = []
        for host, rest in unc_candidates:
            unc_norm = "\\\\" + host + "\\" + re.sub(r"\\+", r"\\", rest)
            if not is_allowed_filesystem_path(unc_norm):
                bad_uncs.append("disallowed_unc_path")
                break
        return bad_uncs

    reasons.extend(_collapse_escaped_unc_and_Check(text_no_urls))

    # Collapse any run of 2+ backslashes down to single `\` for uniform Windows drive path extraction.
    text_unescaped = re.sub(r"\\{2,}", r"\\", text_no_urls)

    for m_win in WIN_DRIVE_PATH_RE.finditer(text_unescaped):
        full_win = m_win.group(0)
        if not is_allowed_filesystem_path(full_win):
            reasons.append("disallowed_windows_path")
            break

    for m_pos in POSIX_ROOT_PATH_RE.finditer(text_unescaped):
        full_pos = m_pos.group(1)
        if not is_allowed_filesystem_path(full_pos):
            reasons.append("disallowed_posix_path")
            break

    return reasons


def is_disallowed_tool_call(tool_name: str, tool_args: Any) -> bool:
    """Return True if a tool call targets a non-project MCP tool or passes non-allowlisted paths/keywords."""
    name = (tool_name or "").strip().strip("\"'")
    for pat in DISALLOWED_TOOL_NAME_PATTERNS:
        if pat.search(name):
            return True

    if isinstance(tool_args, dict):
        server_name = (
            str(tool_args.get("ServerName") or tool_args.get("server_name") or "")
            .strip()
            .strip("\"'")
            .lower()
        )
        if server_name in DISALLOWED_MCP_SERVERS:
            return True
        if name.lower() == "invoke_subagent":
            sub_type = (
                str(tool_args.get("TypeName") or tool_args.get("type_name") or "")
                .strip()
                .strip("\"'")
                .lower()
            )
            if sub_type == "browser":
                return True

    serialized = json.dumps(tool_args, ensure_ascii=False) if not isinstance(tool_args, str) else tool_args
    return bool(find_allowlist_violations(serialized))


def strip_structural_blocks(text: str, stats: RedactionStats) -> str:
    """Layer 1 structural removal of XML system/reminder/user_information blocks, CLAUDE.md, & non-Halo summaries."""
    if not text:
        return text

    out = AGY_TRUNCATION_LINE_RE.sub("", text)

    out, n_pairs = STRUCTURAL_XML_PAIR_RE.subn("", out)
    out, n_unclosed = STRUCTURAL_XML_UNCLOSED_RE.subn("", out)
    out, n_claude = CLAUDE_MD_BLOCK_RE.subn("", out)
    stats.structural_xml_or_claude_md_blocks_stripped += n_pairs + n_unclosed + n_claude

    def _replace_ctx_summary(match: re.Match[str]) -> str:
        body = match.group("body")
        if find_allowlist_violations(body):
            stats.context_summaries_redacted += 1
            return REDACTED_NON_PROJECT
        return match.group(0)

    out = CONTEXT_SUMMARY_RE.sub(_replace_ctx_summary, out)
    out = CONTEXT_SUMMARY_UNCLOSED_RE.sub(_replace_ctx_summary, out)
    return out


def _is_plausible_intl_phone(match_str: str) -> bool:
    """Validate `+CC...` / `00CC...` candidate has 9..15 digits and is not a numeric delta or ISO timestamp."""
    digits = [c for c in match_str if c.isdigit()]
    if match_str.startswith("00"):
        digit_count = len(digits) - 2
    else:
        digit_count = len(digits)
    if not (9 <= digit_count <= 15):
        return False
    # Exclude decimal numbers like `+0.018624123` or scientific notation.
    if "." in match_str and re.match(r"^\+\d+\.\d+$", match_str.strip()):
        return False
    return True


def scrub_pii_and_secrets(
    text: str,
    stats: RedactionStats,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> str:
    """Layer 3 deterministic multi-pattern PII & secret scrubber."""
    if not text or text == REDACTED_NON_PROJECT:
        return text

    allowed_hex_lower = {h.lower() for h in allowed_hex}
    out = text

    # 0. Raw base64 media payloads (screenshots / inline data URIs whose pixel contents cannot be regex-audited)
    out, _ = BASE64_MEDIA_RE.subn("[REDACTED_BASE64_MEDIA]", out)

    # 1. Modal tunnel and app URLs (before generic hex/user scrubbing so full URL is cleanly replaced)
    out, n_tun = MODAL_TUNNEL_URL_RE.subn("[REDACTED_MODAL_TUNNEL_URL]", out)
    out, n_app = MODAL_APP_URL_RE.subn("[REDACTED_MODAL_APP_URL]", out)
    stats.pii_modal_url_replacements += n_tun + n_app

    # 2. Windows, WSL, and MSYS2/Git-Bash user home prefixes
    def _sub_win_home(m: re.Match[str]) -> str:
        stats.pii_user_home_replacements += 1
        prefix = "file:///" if m.group(0).lower().startswith("file:///") else ""
        return f"{prefix}<USER_HOME>"

    out = WIN_USER_HOME_RE.sub(_sub_win_home, out)

    out, n_wsl_home = WSL_USER_HOME_RE.subn("<WSL_USER_HOME>", out)
    out, n_msys_home = MSYS_USER_HOME_RE.subn("<MSYS_USER_HOME>", out)
    out, n_slug_home = CLAUDE_SLUG_USER_HOME_RE.subn("USER_HOME", out)
    stats.pii_user_home_replacements += n_wsl_home + n_msys_home + n_slug_home

    # 3. Bearer tokens, explicit key assignments, and prefixed API keys (`sk-`, `hf_`, `wc_`, `ak-`, `as-`, etc.)
    out, n_bearer = BEARER_TOKEN_RE.subn("Bearer [REDACTED_TOKEN]", out)
    stats.pii_api_key_or_token_replacements += n_bearer

    def _sub_secret_assign(m: re.Match[str]) -> str:
        stats.pii_api_key_or_token_replacements += 1
        return f"{m.group(1)}[REDACTED_SECRET]{m.group(3)}"

    out = SECRET_ASSIGNMENT_RE.sub(_sub_secret_assign, out)

    def _sub_prefixed_key(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.lower() in KNOWN_SAFE_WC_IDENTIFIERS:
            return tok
        stats.pii_api_key_or_token_replacements += 1
        return "[REDACTED_API_KEY]"

    out = PREFIXED_API_KEY_RE.sub(_sub_prefixed_key, out)

    # 4. Hyphenated UUIDs (before phone numbers so digit-heavy UUID segments aren't partially matched as phones)
    out, n_uuid = UUID_RE.subn("[REDACTED_UUID]", out)
    stats.pii_uuid_replacements += n_uuid

    # 5. 32+ character hex tokens other than known public git commit SHAs
    def _sub_hex32(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.lower() in allowed_hex_lower:
            return tok
        stats.pii_hex_token_replacements += 1
        return "[REDACTED_HEX_TOKEN]"

    out = HEX32_PLUS_RE.sub(_sub_hex32, out)

    # 6. Email addresses
    out, n_email = EMAIL_RE.subn("[REDACTED_EMAIL]", out)
    stats.pii_email_replacements += n_email

    # 7. IPv4 addresses (except 127.0.0.1 and 0.0.0.0)
    def _sub_ipv4(m: re.Match[str]) -> str:
        ip = m.group(0)
        if ip in ALLOWED_LOOPBACK_IPS:
            return ip
        stats.pii_ip_replacements += 1
        return "[REDACTED_IP]"

    out = IPV4_RE.sub(_sub_ipv4, out)

    # 8. Phone numbers (International +CC/00CC, Dutch 06/landline, US NANP)
    def _sub_intl_phone(m: re.Match[str]) -> str:
        cand = m.group(0)
        if not _is_plausible_intl_phone(cand):
            return cand
        stats.pii_phone_replacements += 1
        return "[REDACTED_PHONE]"

    out = PHONE_INTL_RE.sub(_sub_intl_phone, out)
    out, n_nl_mob = PHONE_NL_MOBILE_RE.subn("[REDACTED_PHONE]", out)
    out, n_nl_land = PHONE_NL_LANDLINE_RE.subn("[REDACTED_PHONE]", out)
    out, n_us = PHONE_US_RE.subn("[REDACTED_PHONE]", out)
    stats.pii_phone_replacements += n_nl_mob + n_nl_land + n_us

    return out


def _scrub_arbitrary_obj(
    obj: Any,
    stats: RedactionStats,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> Any:
    """Recursively apply structural block stripping + PII scrubbing to every string inside a JSON value."""
    if isinstance(obj, str):
        s = strip_structural_blocks(obj, stats)
        return scrub_pii_and_secrets(s, stats, allowed_hex=allowed_hex)
    if isinstance(obj, list):
        return [_scrub_arbitrary_obj(v, stats, allowed_hex=allowed_hex) for v in obj]
    if isinstance(obj, dict):
        return {k: _scrub_arbitrary_obj(v, stats, allowed_hex=allowed_hex) for k, v in obj.items()}
    return obj


def _redact_text_block(
    text: str,
    stats: RedactionStats,
    *,
    is_tool_output: bool = False,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> str:
    """Process a single text/thinking/tool-output string through Layers 1, 2, and 3."""
    s = strip_structural_blocks(text, stats)
    if find_allowlist_violations(s):
        if is_tool_output:
            stats.non_project_tool_outputs_redacted += 1
        else:
            stats.non_project_text_blocks_redacted += 1
        return REDACTED_NON_PROJECT
    return scrub_pii_and_secrets(s, stats, allowed_hex=allowed_hex)


def redact_claude_session_rows(
    rows: Iterable[dict[str, Any]],
    stats: RedactionStats | None = None,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> list[dict[str, Any]]:
    """Deterministically redact a stream of Claude Code `.jsonl` records."""
    if stats is None:
        stats = RedactionStats()

    kept: list[dict[str, Any]] = []
    tainted_tool_use_ids: set[str] = set()

    for raw_row in rows:
        stats.input_rows_total += 1
        row_type = str(raw_row.get("type") or "")

        # Layer 1: Drop system, attachment (CLAUDE.md / prompt_snapshot / credentials), and wire/telemetry rows.
        if row_type == "system":
            stats.structural_system_rows_dropped += 1
            continue
        if row_type == "attachment":
            stats.structural_attachment_rows_dropped += 1
            continue
        if row_type not in {"user", "assistant"}:
            stats.structural_wire_or_telemetry_rows_dropped += 1
            continue

        if raw_row.get("isMeta") is True:
            stats.structural_system_rows_dropped += 1
            continue

        msg = raw_row.get("message")
        if not isinstance(msg, dict):
            stats.structural_wire_or_telemetry_rows_dropped += 1
            continue

        role = str(msg.get("role") or row_type)
        if role == "system":
            stats.structural_system_rows_dropped += 1
            continue

        # Build clean envelope without shadow duplicate fields (`toolUseResult`, `wireToolInputs`, account UUIDs).
        clean_row: dict[str, Any] = {}
        for k, v in raw_row.items():
            if k in CLAUDE_SHADOW_KEYS_TO_DROP:
                stats.structural_shadow_fields_stripped += 1
                continue
            if k == "message":
                continue
            if k == "cwd" and isinstance(v, str):
                if not is_allowed_filesystem_path(v):
                    clean_row[k] = REDACTED_NON_PROJECT
                else:
                    clean_row[k] = scrub_pii_and_secrets(v, stats, allowed_hex=allowed_hex)
            else:
                clean_row[k] = _scrub_arbitrary_obj(v, stats, allowed_hex=allowed_hex)

        is_compact = bool(raw_row.get("isCompactSummary"))
        content = msg.get("content")
        new_content: Any

        if isinstance(content, str):
            stripped = strip_structural_blocks(content, stats)
            if find_allowlist_violations(stripped):
                if is_compact:
                    stats.context_summaries_redacted += 1
                else:
                    stats.non_project_text_blocks_redacted += 1
                new_content = REDACTED_NON_PROJECT
            else:
                new_content = scrub_pii_and_secrets(stripped, stats, allowed_hex=allowed_hex)
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            for blk in content:
                if not isinstance(blk, dict):
                    new_blocks.append(_scrub_arbitrary_obj(blk, stats, allowed_hex=allowed_hex))
                    continue
                btype = str(blk.get("type") or "")
                if btype == "tool_use":
                    t_id = str(blk.get("id") or "")
                    t_name = str(blk.get("name") or "")
                    t_input = blk.get("input")
                    if is_disallowed_tool_call(t_name, t_input):
                        stats.non_project_tool_calls_redacted += 1
                        if t_id:
                            tainted_tool_use_ids.add(t_id)
                        new_blocks.append(
                            {
                                "type": "tool_use",
                                "id": scrub_pii_and_secrets(t_id, stats, allowed_hex=allowed_hex),
                                "name": t_name,
                                "input": {"redacted": REDACTED_NON_PROJECT},
                            }
                        )
                    else:
                        clean_blk = dict(blk)
                        clean_blk["id"] = scrub_pii_and_secrets(t_id, stats, allowed_hex=allowed_hex)
                        clean_blk["input"] = _scrub_arbitrary_obj(t_input, stats, allowed_hex=allowed_hex)
                        new_blocks.append(clean_blk)
                elif btype == "tool_result":
                    tu_id = str(blk.get("tool_use_id") or "")
                    tr_content = blk.get("content")
                    tr_serialized = (
                        tr_content if isinstance(tr_content, str) else json.dumps(tr_content, ensure_ascii=False)
                    )
                    tr_stripped = strip_structural_blocks(tr_serialized, stats)
                    has_binary_media = bool(BASE64_MEDIA_RE.search(tr_stripped)) or (
                        isinstance(tr_content, list)
                        and any(
                            isinstance(sub, dict)
                            and (
                                sub.get("type") in {"image", "document"}
                                or (isinstance(sub.get("source"), dict) and sub["source"].get("type") == "base64")
                            )
                            for sub in tr_content
                        )
                    )
                    if (tu_id and tu_id in tainted_tool_use_ids) or has_binary_media or find_allowlist_violations(tr_stripped):
                        stats.non_project_tool_outputs_redacted += 1
                        new_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": scrub_pii_and_secrets(tu_id, stats, allowed_hex=allowed_hex),
                                "content": REDACTED_NON_PROJECT,
                            }
                        )
                    else:
                        clean_blk = {
                            "type": "tool_result",
                            "tool_use_id": scrub_pii_and_secrets(tu_id, stats, allowed_hex=allowed_hex),
                        }
                        if "is_error" in blk:
                            clean_blk["is_error"] = blk["is_error"]
                        if isinstance(tr_content, str):
                            clean_blk["content"] = _redact_text_block(
                                tr_content, stats, is_tool_output=True, allowed_hex=allowed_hex
                            )
                        else:
                            clean_blk["content"] = _scrub_arbitrary_obj(
                                tr_content, stats, allowed_hex=allowed_hex
                            )
                        new_blocks.append(clean_blk)
                elif btype in {"text", "thinking"}:
                    key_field = "thinking" if (btype == "thinking" and "thinking" in blk) else "text"
                    raw_txt = str(blk.get(key_field) or "")
                    stripped_txt = strip_structural_blocks(raw_txt, stats)
                    if find_allowlist_violations(stripped_txt):
                        if is_compact:
                            stats.context_summaries_redacted += 1
                        else:
                            stats.non_project_text_blocks_redacted += 1
                        red_txt = REDACTED_NON_PROJECT
                    else:
                        red_txt = scrub_pii_and_secrets(stripped_txt, stats, allowed_hex=allowed_hex)
                    if not red_txt.strip():
                        continue
                    clean_blk = {"type": btype, key_field: red_txt}
                    new_blocks.append(clean_blk)
                elif btype in {"image", "document"}:
                    # User-pasted screenshots / binary attachments cannot be regex-audited at pixel level -> redact.
                    stats.non_project_text_blocks_redacted += 1
                    new_blocks.append({"type": btype, "content": REDACTED_NON_PROJECT})
                else:
                    # Drop `tool_addition` / `tool_removal` schema noise if non-project, else scrub.
                    ser = json.dumps(blk, ensure_ascii=False)
                    if BASE64_MEDIA_RE.search(ser) or find_allowlist_violations(ser):
                        stats.non_project_text_blocks_redacted += 1
                        new_blocks.append({"type": btype, "content": REDACTED_NON_PROJECT})
                    else:
                        new_blocks.append(_scrub_arbitrary_obj(blk, stats, allowed_hex=allowed_hex))
            new_content = new_blocks
        else:
            new_content = _scrub_arbitrary_obj(content, stats, allowed_hex=allowed_hex)

        clean_msg: dict[str, Any] = {"role": role, "content": new_content}
        if "model" in msg and isinstance(msg["model"], str):
            clean_msg["model"] = msg["model"]
        if "stop_reason" in msg:
            clean_msg["stop_reason"] = msg["stop_reason"]
        clean_row["message"] = clean_msg

        kept.append(clean_row)
        stats.output_turns_kept += 1

    return kept


def redact_antigravity_transcript_rows(
    rows: Iterable[dict[str, Any]],
    stats: RedactionStats | None = None,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> list[dict[str, Any]]:
    """Deterministically redact an Antigravity `transcript.jsonl` stream with positional tool tainting."""
    if stats is None:
        stats = RedactionStats()

    kept: list[dict[str, Any]] = []
    # Queue of booleans matching pending `GENERIC` tool-output rows to the preceding `PLANNER_RESPONSE.tool_calls`.
    pending_tool_taints: list[bool] = []

    for raw_row in rows:
        stats.input_rows_total += 1
        rtype = str(raw_row.get("type") or "")

        # Layer 1: Drop all `SYSTEM_MESSAGE` rows (system prompts, browser host facts, internal notifications).
        if rtype == "SYSTEM_MESSAGE" or str(raw_row.get("source") or "") == "SYSTEM" and rtype != "CHECKPOINT":
            if rtype == "ERROR_MESSAGE":
                pass
            else:
                stats.structural_system_rows_dropped += 1
                continue

        clean_row: dict[str, Any] = {
            "type": rtype,
            "step_index": raw_row.get("step_index"),
            "source": raw_row.get("source"),
            "status": raw_row.get("status"),
            "created_at": raw_row.get("created_at"),
        }
        if "model" in raw_row:
            clean_row["model"] = raw_row["model"]

        if rtype == "CHECKPOINT":
            raw_c = str(raw_row.get("content") or "")
            stripped_c = strip_structural_blocks(raw_c, stats)
            if find_allowlist_violations(stripped_c):
                stats.context_summaries_redacted += 1
                clean_row["content"] = REDACTED_NON_PROJECT
            else:
                clean_row["content"] = scrub_pii_and_secrets(stripped_c, stats, allowed_hex=allowed_hex)
            kept.append(clean_row)
            stats.output_turns_kept += 1
            continue

        if rtype == "PLANNER_RESPONSE":
            pending_tool_taints = []
            if "thinking" in raw_row and raw_row["thinking"]:
                clean_row["thinking"] = _redact_text_block(
                    str(raw_row["thinking"]), stats, is_tool_output=False, allowed_hex=allowed_hex
                )
            raw_content = str(raw_row.get("content") or "")
            clean_row["content"] = (
                _redact_text_block(raw_content, stats, is_tool_output=False, allowed_hex=allowed_hex)
                if raw_content
                else ""
            )

            tcs = raw_row.get("tool_calls")
            if isinstance(tcs, list):
                clean_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        pending_tool_taints.append(False)
                        continue
                    t_name = str(tc.get("name") or tc.get("tool_name") or "")
                    t_args = tc.get("args")
                    if is_disallowed_tool_call(t_name, t_args):
                        stats.non_project_tool_calls_redacted += 1
                        pending_tool_taints.append(True)
                        clean_tcs.append({"name": t_name, "args": {"redacted": REDACTED_NON_PROJECT}})
                    else:
                        pending_tool_taints.append(False)
                        clean_tcs.append(
                            {
                                "name": t_name,
                                "args": _scrub_arbitrary_obj(t_args, stats, allowed_hex=allowed_hex),
                            }
                        )
                clean_row["tool_calls"] = clean_tcs
            kept.append(clean_row)
            stats.output_turns_kept += 1
            continue

        if rtype == "GENERIC":
            is_tainted = pending_tool_taints.pop(0) if pending_tool_taints else False
            raw_out = str(raw_row.get("content") or "")
            raw_err = str(raw_row.get("error") or "")
            stripped_out = strip_structural_blocks(raw_out, stats)
            stripped_err = strip_structural_blocks(raw_err, stats)
            if is_tainted or find_allowlist_violations(stripped_out) or find_allowlist_violations(stripped_err):
                stats.non_project_tool_outputs_redacted += 1
                clean_row["content"] = REDACTED_NON_PROJECT
                if raw_err:
                    clean_row["error"] = REDACTED_NON_PROJECT
            else:
                clean_row["content"] = scrub_pii_and_secrets(stripped_out, stats, allowed_hex=allowed_hex)
                if raw_err:
                    clean_row["error"] = scrub_pii_and_secrets(stripped_err, stats, allowed_hex=allowed_hex)
            kept.append(clean_row)
            stats.output_turns_kept += 1
            continue

        # `USER_INPUT`, `ERROR_MESSAGE`, or any other row type
        raw_txt = str(raw_row.get("content") or "")
        clean_row["content"] = _redact_text_block(
            raw_txt, stats, is_tool_output=False, allowed_hex=allowed_hex
        )
        if "error" in raw_row and raw_row["error"]:
            clean_row["error"] = _redact_text_block(
                str(raw_row["error"]), stats, is_tool_output=True, allowed_hex=allowed_hex
            )
        kept.append(clean_row)
        stats.output_turns_kept += 1

    return kept


def detect_jsonl_flavor(first_rows: list[dict[str, Any]]) -> str:
    """Detect whether a `.jsonl` trajectory file is Antigravity `transcript.jsonl` or Claude Code."""
    agy_types = {"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"}
    for r in first_rows:
        if str(r.get("type") or "") in agy_types and "step_index" in r:
            return "antigravity"
    return "claude"


def redact_jsonl_file(
    in_path: Path,
    out_path: Path,
    stats: RedactionStats,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> dict[str, Any]:
    """Read `in_path`, run deterministic 3-layer redaction, and write clean JSONL to `out_path`."""
    raw_rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            raw_rows.append(json.loads(s))

    flavor = detect_jsonl_flavor(raw_rows[:25])
    before_in = stats.input_rows_total
    before_out = stats.output_turns_kept

    if flavor == "antigravity":
        redacted_rows = redact_antigravity_transcript_rows(raw_rows, stats=stats, allowed_hex=allowed_hex)
    else:
        redacted_rows = redact_claude_session_rows(raw_rows, stats=stats, allowed_hex=allowed_hex)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fh:
        for row in redacted_rows:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats.files_processed += 1
    file_rec = {
        "out_file": out_path.name,
        "flavor": flavor,
        "input_rows": stats.input_rows_total - before_in,
        "output_turns": stats.output_turns_kept - before_out,
        "output_bytes": out_path.stat().st_size,
    }
    stats.per_file_summary.append(file_rec)
    return file_rec


def _iter_strings_in_obj(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings_in_obj(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _iter_strings_in_obj(v)


def verify_redacted_file(
    jsonl_path: Path,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> dict[str, int]:
    """Post-redaction automated verification scan returning hit counts by violation category (all must be 0)."""
    allowed_hex_lower = {h.lower() for h in allowed_hex}
    violations = {
        "raw_user_home": 0,
        "structural_tags_remaining": 0,
        "forbidden_keywords_or_paths": 0,
        "phone_hits": 0,
        "email_hits": 0,
        "non_loopback_ip_hits": 0,
        "api_key_or_token_hits": 0,
        "unallowed_hex32_hits": 0,
        "modal_url_hits": 0,
        "uuid_hits": 0,
        "base64_media_hits": 0,
    }

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            parsed = json.loads(s)
            decoded_strings = list(_iter_strings_in_obj(parsed))

            if (
                WIN_USER_HOME_RE.search(s)
                or WSL_USER_HOME_RE.search(s)
                or MSYS_USER_HOME_RE.search(s)
                or CLAUDE_SLUG_USER_HOME_RE.search(s)
            ):
                violations["raw_user_home"] += 1
            if BASE64_MEDIA_RE.search(s):
                violations["base64_media_hits"] += 1
            for ds in decoded_strings:
                if STRUCTURAL_XML_PAIR_RE.search(ds) or STRUCTURAL_XML_UNCLOSED_RE.search(ds):
                    violations["structural_tags_remaining"] += 1
                if find_allowlist_violations(ds):
                    violations["forbidden_keywords_or_paths"] += 1
                if EMAIL_RE.search(ds):
                    violations["email_hits"] += 1
                for m_p in PHONE_INTL_RE.finditer(ds):
                    if _is_plausible_intl_phone(m_p.group(0)):
                        violations["phone_hits"] += 1
                if PHONE_NL_MOBILE_RE.search(ds) or PHONE_NL_LANDLINE_RE.search(ds) or PHONE_US_RE.search(ds):
                    violations["phone_hits"] += 1
                for m_ip in IPV4_RE.finditer(ds):
                    if m_ip.group(0) not in ALLOWED_LOOPBACK_IPS:
                        violations["non_loopback_ip_hits"] += 1
                if BEARER_TOKEN_RE.search(ds) or SECRET_ASSIGNMENT_RE.search(ds):
                    violations["api_key_or_token_hits"] += 1
                for m_k in PREFIXED_API_KEY_RE.finditer(ds):
                    if m_k.group(0).lower() not in KNOWN_SAFE_WC_IDENTIFIERS:
                        violations["api_key_or_token_hits"] += 1
                for m_h in HEX32_PLUS_RE.finditer(ds):
                    if m_h.group(0).lower() not in allowed_hex_lower:
                        violations["unallowed_hex32_hits"] += 1
                if MODAL_TUNNEL_URL_RE.search(ds) or MODAL_APP_URL_RE.search(ds):
                    violations["modal_url_hits"] += 1
                if UUID_RE.search(ds):
                    violations["uuid_hits"] += 1

    return violations


def verify_redacted_directory(
    quarantine_dir: Path,
    allowed_hex: Iterable[str] = KNOWN_GIT_SHAS,
) -> dict[str, Any]:
    """Scan all `.jsonl` files under `quarantine_dir` and assert 0 remaining hits across every category."""
    files = sorted(quarantine_dir.rglob("*.jsonl"))
    totals: dict[str, int] = {}
    per_file: dict[str, dict[str, int]] = {}
    for fp in files:
        v = verify_redacted_file(fp, allowed_hex=allowed_hex)
        per_file[fp.name] = v
        for k, cnt in v.items():
            totals[k] = totals.get(k, 0) + cnt
    all_clean = all(cnt == 0 for cnt in totals.values()) and len(files) > 0
    return {
        "quarantine_dir": str(quarantine_dir),
        "files_scanned": len(files),
        "all_zero_violations": all_clean,
        "violation_totals": totals,
        "per_file_violations": per_file,
    }


DEFAULT_HALO_ANTIGRAVITY_SESSION_IDS: tuple[str, ...] = (
    "a5877abd-a8ae-4797-bf72-d618bd254692",  # Main Halo session 1 (Dec 5 - Dec 11)
    "5f3c6541-cc89-44ef-a00f-bf22bc52b5fb",  # Main Halo session 2 (Dec 7 - Dec 11)
    "164e4c96-d6a5-4928-a1a7-f17437cf5226",  # Halo CPU subagent Lanes D/G/H (Dec 9)
    "b0a669a1-f223-49f2-a170-de28ef32a895",  # Halo CPU subagent Lanes E/F (Dec 9)
)


def run_quarantine_pipeline(
    claude_dir: Path | None,
    antigravity_transcripts: list[Path],
    out_dir: Path,
) -> tuple[RedactionStats, dict[str, Any]]:
    """Run deterministic quarantine dry-run across Halo Claude sessions + Antigravity transcripts."""
    stats = RedactionStats()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale generated quarantine `.jsonl` files from prior runs before writing fresh deterministic set.
    for existing in out_dir.glob("*.jsonl"):
        if existing.name.startswith(("claude_session_", "claude_subagent_", "antigravity_session_")):
            existing.unlink()

    if claude_dir and claude_dir.is_dir():
        claude_files = [
            p for p in sorted(claude_dir.rglob("*.jsonl")) if p.name.lower() != "journal.jsonl"
        ]
        c_width = max(2, len(str(len(claude_files))))
        for idx, c_file in enumerate(claude_files, start=1):
            is_sub = "subagents" in [p.lower() for p in c_file.relative_to(claude_dir).parts]
            prefix = "claude_subagent" if is_sub else "claude_session"
            dest = out_dir / f"{prefix}_{idx:0{c_width}d}.jsonl"
            redact_jsonl_file(c_file, dest, stats=stats)

    a_width = max(2, len(str(len(antigravity_transcripts))))
    for idx, agy_file in enumerate(antigravity_transcripts, start=1):
        if agy_file.is_file():
            dest = out_dir / f"antigravity_session_{idx:0{a_width}d}.jsonl"
            redact_jsonl_file(agy_file, dest, stats=stats)

    verification = verify_redacted_directory(out_dir)
    summary_payload = {
        "redaction_stats": stats.to_dict(),
        "post_redaction_verification": verification,
    }
    (out_dir / "redaction_manifest.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return stats, verification


def _default_claude_project_dir() -> Path:
    repo_slug = str(Path(__file__).resolve().parents[1]).replace(":\\", "--").replace("\\", "-").replace("/", "-")
    return Path.home() / ".claude" / "projects" / repo_slug


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--claude-dir",
        type=Path,
        default=_default_claude_project_dir(),
        help="Directory holding Halo project Claude Code `.jsonl` session files.",
    )
    p.add_argument(
        "--antigravity-transcript",
        type=Path,
        action="append",
        default=[],
        help="Path(s) to Antigravity `transcript.jsonl` files to redact.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"S:\halo-data\v8_step5\redacted_trajectories_quarantine"),
        help="Quarantine output directory (MUST remain outside git).",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run post-redaction verification scan on `--out-dir`.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.verify_only:
        verification = verify_redacted_directory(args.out_dir)
        print(json.dumps(verification, indent=2), flush=True)
        return 0 if verification["all_zero_violations"] else 1

    agy_list = list(args.antigravity_transcript)
    if not agy_list:
        brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
        for sid in DEFAULT_HALO_ANTIGRAVITY_SESSION_IDS:
            candidate_agy = brain_root / sid / ".system_generated" / "logs" / "transcript.jsonl"
            if candidate_agy.is_file():
                agy_list.append(candidate_agy)

    stats, verification = run_quarantine_pipeline(
        claude_dir=args.claude_dir,
        antigravity_transcripts=agy_list,
        out_dir=args.out_dir,
    )
    print(
        json.dumps(
            {
                "files_processed": stats.files_processed,
                "input_rows_total": stats.input_rows_total,
                "output_turns_kept": stats.output_turns_kept,
                "all_zero_violations": verification["all_zero_violations"],
                "violation_totals": verification["violation_totals"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if verification["all_zero_violations"] else 1


if __name__ == "__main__":
    sys.exit(main())
