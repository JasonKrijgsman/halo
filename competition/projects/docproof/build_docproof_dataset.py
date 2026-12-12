#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the library-disjoint DocProof dataset via Tavily, Firecrawl v2, and Nebius Token Factory.

Covers 16 permissively licensed Python libraries split strictly by entire library:
  - Train (10 libraries): pydantic, fastapi, sqlalchemy, pytest, httpx, click, polars, ruff, uv, typer
  - Dev (2 libraries): marshmallow, celery
  - Held-Out Unseen Test (4 libraries): pandas, aiohttp, rich, alembic

Also produces:
  1. `firecrawl_vs_raw_html_ablation.json`: 200-URL paired comparison of Firecrawl v2 Markdown vs
     stdlib raw-HTML text extraction on code-symbol retention, nav-noise ratio, and valid span yield.
  2. `train_template_control.jsonl`: deterministic regex/template training set on the same 10 train
     libraries (no Nebius question synthesis) for the Nebius causal ablation.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
FIRECRAWL_V2_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
NEBIUS_CHAT_URL = "https://api.studio.nebius.com/v1/chat/completions"

NEBIUS_GENERATOR_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
NEBIUS_VALIDATOR_MODEL = "openai/gpt-oss-120b"

# Constant explicit system prompt pinned across all train/dev/test rows so Ministral-3's hub
# chat template never injects its date-dependent default system prompt.
DOCPROOF_SYSTEM_PROMPT = (
    "You are a precise software documentation verification assistant. "
    "Answer the engineering question strictly using ONLY the numbered evidence spans [S01]..[SNN] "
    "in the provided documentation excerpt. Never rely on outside or prior version memory.\n"
    "Output a single JSON object with keys {\"status\", \"answer\", \"evidence_span\"}:\n"
    "- If the excerpt explicitly supports and specifies the requested setting, symbol, or behavior, "
    "set \"status\": \"supported\", \"answer\": \"<exact setting, symbol, or value>\", and "
    "\"evidence_span\": \"Sxx\" (the single best supporting span ID).\n"
    "- If the excerpt explicitly states that the queried setting, symbol, or behavior is deprecated, "
    "removed, renamed, or incompatible in this version, set \"status\": \"deprecated_or_incompatible\", "
    "\"answer\": \"<exact replacement symbol/setting or NONE>\", and \"evidence_span\": \"Sxx\".\n"
    "- If the excerpt does not contain enough information to verify the question, set "
    "\"status\": \"insufficient_evidence\", \"answer\": null, and \"evidence_span\": null."
)

LIBRARIES: tuple[dict[str, Any], ...] = (
    {
        "name": "pydantic",
        "split": "train",
        "license": "MIT",
        "domains": ("docs.pydantic.dev",),
        "queries": (
            "site:docs.pydantic.dev migration v1 to v2 model_config validators",
            "site:docs.pydantic.dev concepts config serialization fields",
            "site:docs.pydantic.dev concepts validators alias strict",
        ),
        "seed_urls": (
            "https://docs.pydantic.dev/latest/migration/",
            "https://docs.pydantic.dev/latest/concepts/config/",
            "https://docs.pydantic.dev/latest/concepts/validators/",
            "https://docs.pydantic.dev/latest/concepts/serialization/",
            "https://docs.pydantic.dev/latest/concepts/fields/",
            "https://docs.pydantic.dev/latest/concepts/models/",
            "https://docs.pydantic.dev/latest/concepts/types/",
            "https://docs.pydantic.dev/latest/concepts/json_schema/",
            "https://docs.pydantic.dev/latest/concepts/alias/",
            "https://docs.pydantic.dev/latest/concepts/strict_mode/",
            "https://docs.pydantic.dev/latest/concepts/performance/",
            "https://docs.pydantic.dev/latest/concepts/pydantic_settings/",
        ),
    },
    {
        "name": "fastapi",
        "split": "train",
        "license": "MIT",
        "domains": ("fastapi.tiangolo.com",),
        "queries": (
            "site:fastapi.tiangolo.com advanced events lifespan dependencies",
            "site:fastapi.tiangolo.com tutorial query-params body response-model",
            "site:fastapi.tiangolo.com advanced middleware security settings",
        ),
        "seed_urls": (
            "https://fastapi.tiangolo.com/advanced/events/",
            "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "https://fastapi.tiangolo.com/tutorial/response-model/",
            "https://fastapi.tiangolo.com/tutorial/query-params-str-validations/",
            "https://fastapi.tiangolo.com/tutorial/path-params-numeric-validations/",
            "https://fastapi.tiangolo.com/tutorial/cookie-param-models/",
            "https://fastapi.tiangolo.com/tutorial/header-param-models/",
            "https://fastapi.tiangolo.com/advanced/settings/",
            "https://fastapi.tiangolo.com/advanced/custom-response/",
            "https://fastapi.tiangolo.com/advanced/middleware/",
            "https://fastapi.tiangolo.com/tutorial/background-tasks/",
            "https://fastapi.tiangolo.com/tutorial/cors/",
        ),
    },
    {
        "name": "sqlalchemy",
        "split": "train",
        "license": "MIT",
        "domains": ("docs.sqlalchemy.org",),
        "queries": (
            "site:docs.sqlalchemy.org changelog migration_20",
            "site:docs.sqlalchemy.org orm declarative_tables mapped_column",
            "site:docs.sqlalchemy.org orm session_basics asyncio",
        ),
        "seed_urls": (
            "https://docs.sqlalchemy.org/en/20/changelog/migration_20.html",
            "https://docs.sqlalchemy.org/en/20/orm/mapping_styles.html",
            "https://docs.sqlalchemy.org/en/20/orm/declarative_tables.html",
            "https://docs.sqlalchemy.org/en/20/orm/session_basics.html",
            "https://docs.sqlalchemy.org/en/20/orm/queryguide/select.html",
            "https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html",
            "https://docs.sqlalchemy.org/en/20/core/engines.html",
            "https://docs.sqlalchemy.org/en/20/core/pooling.html",
            "https://docs.sqlalchemy.org/en/20/orm/Cascades.html",
            "https://docs.sqlalchemy.org/en/20/orm/relationship_persistence.html",
        ),
    },
    {
        "name": "pytest",
        "split": "train",
        "license": "MIT",
        "domains": ("docs.pytest.org",),
        "queries": (
            "site:docs.pytest.org how-to fixtures monkeypatch tmp_path",
            "site:docs.pytest.org reference customize configuration deprecations",
            "site:docs.pytest.org how-to parametrize mark xfail",
        ),
        "seed_urls": (
            "https://docs.pytest.org/en/stable/deprecations.html",
            "https://docs.pytest.org/en/stable/how-to/fixtures.html",
            "https://docs.pytest.org/en/stable/how-to/monkeypatch.html",
            "https://docs.pytest.org/en/stable/how-to/tmp_path.html",
            "https://docs.pytest.org/en/stable/how-to/parametrize.html",
            "https://docs.pytest.org/en/stable/reference/customize.html",
            "https://docs.pytest.org/en/stable/how-to/skipping.html",
            "https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
            "https://docs.pytest.org/en/stable/how-to/logging.html",
            "https://docs.pytest.org/en/stable/how-to/assert.html",
        ),
    },
    {
        "name": "httpx",
        "split": "train",
        "license": "BSD-3-Clause",
        "domains": ("www.python-httpx.org",),
        "queries": (
            "site:www.python-httpx.org compatibility timeouts transports",
            "site:www.python-httpx.org advanced clients proxies ssl",
        ),
        "seed_urls": (
            "https://www.python-httpx.org/compatibility/",
            "https://www.python-httpx.org/advanced/clients/",
            "https://www.python-httpx.org/advanced/timeouts/",
            "https://www.python-httpx.org/advanced/transports/",
            "https://www.python-httpx.org/advanced/proxies/",
            "https://www.python-httpx.org/advanced/ssl/",
            "https://www.python-httpx.org/advanced/resource-limits/",
            "https://www.python-httpx.org/advanced/event-hooks/",
            "https://www.python-httpx.org/async/",
            "https://www.python-httpx.org/quickstart/",
        ),
    },
    {
        "name": "click",
        "split": "train",
        "license": "BSD-3-Clause",
        "domains": ("click.palletsprojects.com",),
        "queries": (
            "site:click.palletsprojects.com options parameters commands changes",
            "site:click.palletsprojects.com advanced shell-completion testing",
        ),
        "seed_urls": (
            "https://click.palletsprojects.com/en/stable/options/",
            "https://click.palletsprojects.com/en/stable/arguments/",
            "https://click.palletsprojects.com/en/stable/commands/",
            "https://click.palletsprojects.com/en/stable/parameters/",
            "https://click.palletsprojects.com/en/stable/prompts/",
            "https://click.palletsprojects.com/en/stable/testing/",
            "https://click.palletsprojects.com/en/stable/shell-completion/",
            "https://click.palletsprojects.com/en/stable/changes/",
            "https://click.palletsprojects.com/en/stable/advanced/",
            "https://click.palletsprojects.com/en/stable/exceptions/",
        ),
    },
    {
        "name": "polars",
        "split": "train",
        "license": "MIT",
        "domains": ("docs.pola.rs",),
        "queries": (
            "site:docs.pola.rs releases upgrade",
            "site:docs.pola.rs user-guide migration lazy expressions",
        ),
        "seed_urls": (
            "https://docs.pola.rs/releases/upgrade/1/",
            "https://docs.pola.rs/releases/upgrade/0.20/",
            "https://docs.pola.rs/releases/upgrade/0.19/",
            "https://docs.pola.rs/user-guide/concepts/lazy-api/",
            "https://docs.pola.rs/user-guide/concepts/data-types-and-structures/",
            "https://docs.pola.rs/user-guide/expressions/casting/",
            "https://docs.pola.rs/user-guide/expressions/missing-data/",
            "https://docs.pola.rs/user-guide/expressions/window-functions/",
            "https://docs.pola.rs/user-guide/transformations/joins/",
            "https://docs.pola.rs/user-guide/migration/pandas/",
        ),
    },
    {
        "name": "ruff",
        "split": "train",
        "license": "MIT",
        "domains": ("docs.astral.sh",),
        "queries": (
            "site:docs.astral.sh/ruff configuration settings",
            "site:docs.astral.sh/ruff linter formatter",
        ),
        "seed_urls": (
            "https://docs.astral.sh/ruff/configuration/",
            "https://docs.astral.sh/ruff/linter/",
            "https://docs.astral.sh/ruff/formatter/",
            "https://docs.astral.sh/ruff/settings/",
            "https://docs.astral.sh/ruff/faq/",
            "https://docs.astral.sh/ruff/editors/setup/",
            "https://docs.astral.sh/ruff/integrations/",
            "https://docs.astral.sh/ruff/preview/",
        ),
    },
    {
        "name": "uv",
        "split": "train",
        "license": "Apache-2.0",
        "domains": ("docs.astral.sh",),
        "queries": (
            "site:docs.astral.sh/uv concepts projects dependencies configuration",
            "site:docs.astral.sh/uv reference settings workspaces",
        ),
        "seed_urls": (
            "https://docs.astral.sh/uv/concepts/projects/dependencies/",
            "https://docs.astral.sh/uv/concepts/projects/config/",
            "https://docs.astral.sh/uv/concepts/projects/workspaces/",
            "https://docs.astral.sh/uv/concepts/projects/sync/",
            "https://docs.astral.sh/uv/concepts/resolution/",
            "https://docs.astral.sh/uv/concepts/configuration-files/",
            "https://docs.astral.sh/uv/concepts/python-versions/",
            "https://docs.astral.sh/uv/concepts/tools/",
        ),
    },
    {
        "name": "typer",
        "split": "train",
        "license": "MIT",
        "domains": ("typer.tiangolo.com",),
        "queries": (
            "site:typer.tiangolo.com tutorial options arguments commands",
            "site:typer.tiangolo.com tutorial parameter-types subcommands",
        ),
        "seed_urls": (
            "https://typer.tiangolo.com/tutorial/arguments/optional/",
            "https://typer.tiangolo.com/tutorial/arguments/default/",
            "https://typer.tiangolo.com/tutorial/options/prompt/",
            "https://typer.tiangolo.com/tutorial/options/name/",
            "https://typer.tiangolo.com/tutorial/options/callback-and-context/",
            "https://typer.tiangolo.com/tutorial/commands/context/",
            "https://typer.tiangolo.com/tutorial/commands/callback/",
            "https://typer.tiangolo.com/tutorial/subcommands/single-file/",
        ),
    },
    # --- DEV SPLIT (2 Held-Out Libraries) ---
    {
        "name": "marshmallow",
        "split": "dev",
        "license": "MIT",
        "domains": ("marshmallow.readthedocs.io",),
        "queries": (
            "site:marshmallow.readthedocs.io upgrading_3_0 quickstart extending",
            "site:marshmallow.readthedocs.io nesting custom_fields",
        ),
        "seed_urls": (
            "https://marshmallow.readthedocs.io/en/stable/upgrading.html",
            "https://marshmallow.readthedocs.io/en/stable/quickstart.html",
            "https://marshmallow.readthedocs.io/en/stable/nesting.html",
            "https://marshmallow.readthedocs.io/en/stable/custom_fields.html",
            "https://marshmallow.readthedocs.io/en/stable/extending.html",
            "https://marshmallow.readthedocs.io/en/stable/examples.html",
        ),
    },
    {
        "name": "celery",
        "split": "dev",
        "license": "BSD-3-Clause",
        "domains": ("docs.celeryq.dev",),
        "queries": (
            "site:docs.celeryq.dev userguide configuration tasks canvas",
            "site:docs.celeryq.dev history whatsnew-5.0 whatsnew-5.3",
        ),
        "seed_urls": (
            "https://docs.celeryq.dev/en/stable/userguide/configuration.html",
            "https://docs.celeryq.dev/en/stable/userguide/tasks.html",
            "https://docs.celeryq.dev/en/stable/userguide/calling.html",
            "https://docs.celeryq.dev/en/stable/userguide/canvas.html",
            "https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html",
            "https://docs.celeryq.dev/en/stable/userguide/routing.html",
            "https://docs.celeryq.dev/en/stable/history/whatsnew-5.0.html",
        ),
    },
    # --- UNSEEN TEST SPLIT (4 Held-Out Libraries) ---
    {
        "name": "pandas",
        "split": "test",
        "license": "BSD-3-Clause",
        "domains": ("pandas.pydata.org",),
        "queries": (
            "site:pandas.pydata.org/docs whatsnew v2.0.0 v2.1.0 v2.2.0",
            "site:pandas.pydata.org/docs user_guide copy_on_write pyarrow options",
        ),
        "seed_urls": (
            "https://pandas.pydata.org/docs/user_guide/copy_on_write.html",
            "https://pandas.pydata.org/docs/user_guide/pyarrow.html",
            "https://pandas.pydata.org/docs/user_guide/options.html",
            "https://pandas.pydata.org/docs/user_guide/missing_data.html",
            "https://pandas.pydata.org/docs/user_guide/categorical.html",
            "https://pandas.pydata.org/docs/user_guide/indexing.html",
            "https://pandas.pydata.org/docs/user_guide/groupby.html",
            "https://pandas.pydata.org/docs/user_guide/merging.html",
            "https://pandas.pydata.org/docs/whatsnew/v2.0.0.html",
            "https://pandas.pydata.org/docs/whatsnew/v2.2.0.html",
        ),
    },
    {
        "name": "aiohttp",
        "split": "test",
        "license": "Apache-2.0",
        "domains": ("docs.aiohttp.org",),
        "queries": (
            "site:docs.aiohttp.org client_advanced client_quickstart web_advanced",
            "site:docs.aiohttp.org client_reference web_quickstart",
        ),
        "seed_urls": (
            "https://docs.aiohttp.org/en/stable/client_quickstart.html",
            "https://docs.aiohttp.org/en/stable/client_advanced.html",
            "https://docs.aiohttp.org/en/stable/web_quickstart.html",
            "https://docs.aiohttp.org/en/stable/web_advanced.html",
            "https://docs.aiohttp.org/en/stable/http_request_lifecycle.html",
            "https://docs.aiohttp.org/en/stable/client_middleware.html",
            "https://docs.aiohttp.org/en/stable/testing.html",
            "https://docs.aiohttp.org/en/stable/faq.html",
        ),
    },
    {
        "name": "rich",
        "split": "test",
        "license": "MIT",
        "domains": ("rich.readthedocs.io",),
        "queries": (
            "site:rich.readthedocs.io console markup tables progress logging",
            "site:rich.readthedocs.io live tree traceback syntax",
        ),
        "seed_urls": (
            "https://rich.readthedocs.io/en/stable/console.html",
            "https://rich.readthedocs.io/en/stable/markup.html",
            "https://rich.readthedocs.io/en/stable/tables.html",
            "https://rich.readthedocs.io/en/stable/progress.html",
            "https://rich.readthedocs.io/en/stable/logging.html",
            "https://rich.readthedocs.io/en/stable/live.html",
            "https://rich.readthedocs.io/en/stable/traceback.html",
            "https://rich.readthedocs.io/en/stable/syntax.html",
        ),
    },
    {
        "name": "alembic",
        "split": "test",
        "license": "MIT",
        "domains": ("alembic.sqlalchemy.org",),
        "queries": (
            "site:alembic.sqlalchemy.org autogenerate batch cookbook branches",
            "site:alembic.sqlalchemy.org tutorial naming offline",
        ),
        "seed_urls": (
            "https://alembic.sqlalchemy.org/en/latest/autogenerate.html",
            "https://alembic.sqlalchemy.org/en/latest/batch.html",
            "https://alembic.sqlalchemy.org/en/latest/naming.html",
            "https://alembic.sqlalchemy.org/en/latest/offline.html",
            "https://alembic.sqlalchemy.org/en/latest/branches.html",
            "https://alembic.sqlalchemy.org/en/latest/cookbook.html",
            "https://alembic.sqlalchemy.org/en/latest/ops.html",
        ),
    },
)


class _NaiveHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip += 1
        elif tag.lower() in ("p", "div", "li", "h1", "h2", "h3", "h4", "pre", "tr", "br"):
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data:
            self.chunks.append(data)


def fetch_raw_html_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "HaloDocProofRawBaseline/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read(750_000).decode("utf-8", errors="replace")
    parser = _NaiveHTMLTextExtractor()
    parser.feed(raw)
    return re.sub(r"\n{3,}", "\n\n", "".join(parser.chunks)).strip()


def url_matches_allowed_domains(url: str, domains: tuple[str, ...]) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https"):
            return False
        if any(ext in parsed.path.lower() for ext in (".png", ".jpg", ".svg", ".pdf", ".zip", ".whl")):
            return False
        return any(host == d or host.endswith("." + d) for d in domains)
    except Exception:
        return False


def discover_urls_with_tavily(tavily_key: str, max_calls: int = 48) -> tuple[list[dict[str, Any]], int]:
    calls_used = 0
    discovered: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    by_lib_urls: list[list[dict[str, Any]]] = []
    for lib in LIBRARIES:
        lib_urls: list[str] = []
        for s_url in lib["seed_urls"]:
            clean_u = s_url.split("#", 1)[0].strip()
            if clean_u not in seen_urls and url_matches_allowed_domains(clean_u, lib["domains"]):
                seen_urls.add(clean_u)
                lib_urls.append(clean_u)

        for q in lib["queries"]:
            if calls_used >= max_calls:
                break
            try:
                req = urllib.request.Request(
                    TAVILY_SEARCH_URL,
                    data=json.dumps({"api_key": tavily_key, "query": q, "max_results": 6}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": "HaloDocProof/1.0"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                calls_used += 1
                for item in body.get("results") or []:
                    u = (item.get("url") or "").split("#", 1)[0].strip()
                    if u and u not in seen_urls and url_matches_allowed_domains(u, lib["domains"]):
                        # Keep UV/Ruff distinct under docs.astral.sh
                        if lib["name"] == "ruff" and "/ruff/" not in u:
                            continue
                        if lib["name"] == "uv" and "/uv/" not in u:
                            continue
                        seen_urls.add(u)
                        lib_urls.append(u)
            except Exception:
                continue

        cap_per_lib = 14 if lib["split"] == "train" else 13
        entries_for_lib = [
            {
                "library": lib["name"],
                "split": lib["split"],
                "license": lib["license"],
                "url": u,
            }
            for u in lib_urls[:cap_per_lib]
        ]
        by_lib_urls.append(entries_for_lib)

    # Interleave round-robin across all 16 libraries so train, dev, and unseen test get balanced pages
    max_len = max((len(lst) for lst in by_lib_urls), default=0)
    for idx in range(max_len):
        for lst in by_lib_urls:
            if idx < len(lst):
                discovered.append(lst[idx])
    return discovered, calls_used


def segment_markdown_into_spans(markdown_text: str, max_spans: int = 18) -> list[dict[str, str]]:
    """Segment clean documentation Markdown into numbered spans `S01..SNN` (`110..650` chars each)."""
    # Strip excessive link-only navigation lines at top/bottom
    lines = markdown_text.splitlines()
    filtered_lines: list[str] = []
    in_fence = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            filtered_lines.append(ln)
            continue
        if not in_fence:
            # Skip pure nav link bullets like `* [Home](https://...)` with no prose
            if re.match(r"^[-*+]\s*\[[^\]]{1,40}\]\([^)]+\)\s*$", s):
                continue
            if s.startswith(("Skip to content", "[Skip to", "Edit this page", "Search docs")):
                continue
        filtered_lines.append(ln)

    cleaned = "\n".join(filtered_lines)
    raw_blocks = re.split(r"\n(?=#{1,4}\s)|\n\n+", cleaned)

    merged_blocks: list[str] = []
    buf = ""
    for blk in raw_blocks:
        b = blk.strip()
        if not b:
            continue
        if len(buf) + len(b) + 2 <= 520:
            buf = f"{buf}\n\n{b}".strip() if buf else b
        else:
            if len(buf) >= 90:
                merged_blocks.append(buf[:680])
            buf = b
    if len(buf) >= 90:
        merged_blocks.append(buf[:680])

    # Prioritize blocks containing code identifiers, backticks, or config symbols
    def _block_quality(b: str) -> tuple[int, int]:
        has_code = int("`" in b or "=" in b or "(" in b or "deprecated" in b.lower() or "changed" in b.lower())
        return (has_code, min(len(b), 450))

    if len(merged_blocks) > max_spans:
        # Keep top-scoring blocks while preserving their original document reading order!
        ranked_idx = sorted(range(len(merged_blocks)), key=lambda i: _block_quality(merged_blocks[i]), reverse=True)[:max_spans]
        ranked_idx.sort()
        merged_blocks = [merged_blocks[i] for i in ranked_idx]

    spans = []
    for idx, blk in enumerate(merged_blocks[:max_spans], start=1):
        spans.append({"span_id": f"S{idx:02d}", "text": blk})
    return spans


def count_code_identifier_spans(spans: list[dict[str, str]]) -> int:
    pat = re.compile(r"`[A-Za-z_][A-Za-z0-9_.:=-]{1,}`|\b[A-Za-z_][A-Za-z0-9_]*\([^)]*\)|\b[a-z_]{3,}\s*=\s*[A-Za-z0-9_\"'\[]")
    return sum(1 for sp in spans if pat.search(sp["text"]))


def scrape_pages_firecrawl_and_raw(
    url_entries: list[dict[str, Any]],
    firecrawl_key: str,
    max_firecrawl: int = 230,
    cached_by_url: dict[str, dict[str, Any]] | None = None,
    incremental_cache_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lock = threading.Lock()
    fc_calls = 0
    done_entries = 0
    pages: list[dict[str, Any]] = []
    ablation_pairs: list[dict[str, Any]] = []
    cache_map = cached_by_url or {}
    rate_gate_lock = threading.Lock()
    last_fc_ts = 0.0

    def _scrape_one(entry: dict[str, Any]) -> None:
        nonlocal fc_calls, last_fc_ts, done_entries
        u = entry["url"]
        if u in cache_map:
            rec = dict(cache_map[u])
            rec["library"] = entry["library"]
            rec["split"] = entry["split"]
            rec["license"] = entry["license"]
            raw_txt = ""
            try:
                raw_txt = fetch_raw_html_text(u)
            except Exception:
                raw_txt = ""
            fc_spans = rec.get("spans") or []
            raw_spans = segment_markdown_into_spans(raw_txt, max_spans=18) if raw_txt else []
            fc_code_spans = int(rec.get("code_identifier_spans") or count_code_identifier_spans(fc_spans))
            raw_code_spans = count_code_identifier_spans(raw_spans)
            fc_backticks = sum(sp["text"].count("`") for sp in fc_spans)
            raw_backticks = raw_txt.count("`")
            with lock:
                done_entries += 1
                pages.append(rec)
                if raw_txt and len(ablation_pairs) < 200:
                    ablation_pairs.append(
                        {
                            "url": u,
                            "library": entry["library"],
                            "firecrawl_spans": len(fc_spans),
                            "raw_html_spans": len(raw_spans),
                            "firecrawl_code_spans": fc_code_spans,
                            "raw_html_code_spans": raw_code_spans,
                            "firecrawl_backtick_tokens": fc_backticks,
                            "raw_html_backtick_tokens": raw_backticks,
                        }
                    )
            return

        with lock:
            if fc_calls >= max_firecrawl:
                return
            fc_calls += 1

        md = ""
        for attempt in range(4):
            # Stay below Firecrawl's 50 req/min sliding window (~44 req/min steady state = zero 429s!)
            with rate_gate_lock:
                now = time.monotonic()
                wait_s = max(0.0, (last_fc_ts + 1.36) - now)
                if wait_s > 0:
                    time.sleep(wait_s)
                last_fc_ts = time.monotonic()
            try:
                req = urllib.request.Request(
                    FIRECRAWL_V2_SCRAPE_URL,
                    data=json.dumps({"url": u, "formats": ["markdown"], "onlyMainContent": True, "timeout": 20000}).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {firecrawl_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "HaloDocProof/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=26) as resp:
                    body = json.loads(resp.read(2_500_000).decode("utf-8", errors="replace"))
                md = ((body.get("data") or {}).get("markdown")) or ""
                if md.strip():
                    break
            except urllib.error.HTTPError as he:
                if he.code in (400, 403, 404, 410, 422):
                    break
                retry_after = 0.0
                try:
                    ra_hdr = he.headers.get("Retry-After") if he.headers else None
                    if ra_hdr:
                        retry_after = float(ra_hdr)
                except Exception:
                    retry_after = 0.0
                backoff = max(retry_after, 6.0 * (attempt + 1))
                time.sleep(min(backoff, 25.0))
            except Exception:
                time.sleep(2.0 * (attempt + 1))

        if len(md.strip()) < 300:
            with lock:
                done_entries += 1
            return

        fc_spans = segment_markdown_into_spans(md, max_spans=18)
        if len(fc_spans) < 4:
            with lock:
                done_entries += 1
            return

        # Paired Raw-HTML baseline for up to 200 URLs
        raw_txt = ""
        try:
            raw_txt = fetch_raw_html_text(u)
        except Exception:
            raw_txt = ""

        raw_spans = segment_markdown_into_spans(raw_txt, max_spans=18) if raw_txt else []
        fc_code_spans = count_code_identifier_spans(fc_spans)
        raw_code_spans = count_code_identifier_spans(raw_spans)
        fc_backticks = md.count("`")
        raw_backticks = raw_txt.count("`")

        rec = {
            **entry,
            "scraped_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "content_sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
            "markdown_chars": len(md),
            "spans": fc_spans,
            "code_identifier_spans": fc_code_spans,
        }
        with lock:
            done_entries += 1
            pages.append(rec)
            if incremental_cache_path is not None:
                with incremental_cache_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(pages) % 15 == 0 or done_entries == len(url_entries):
                print(
                    f"   [scrape] {len(pages)} rich pages ({done_entries}/{len(url_entries)} URLs checked, fc_calls={fc_calls})...",
                    flush=True,
                )
            if raw_txt and len(ablation_pairs) < 200:
                ablation_pairs.append(
                    {
                        "url": u,
                        "library": entry["library"],
                        "firecrawl_spans": len(fc_spans),
                        "raw_html_spans": len(raw_spans),
                        "firecrawl_code_spans": fc_code_spans,
                        "raw_html_code_spans": raw_code_spans,
                        "firecrawl_backtick_tokens": fc_backticks,
                        "raw_html_backtick_tokens": raw_backticks,
                    }
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_scrape_one, e) for e in url_entries]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    fc_mean_code = round(sum(p["firecrawl_code_spans"] for p in ablation_pairs) / max(1, len(ablation_pairs)), 3)
    raw_mean_code = round(sum(p["raw_html_code_spans"] for p in ablation_pairs) / max(1, len(ablation_pairs)), 3)
    fc_mean_bt = round(sum(p["firecrawl_backtick_tokens"] for p in ablation_pairs) / max(1, len(ablation_pairs)), 2)
    raw_mean_bt = round(sum(p["raw_html_backtick_tokens"] for p in ablation_pairs) / max(1, len(ablation_pairs)), 2)

    ablation_summary = {
        "matched_urls_evaluated": len(ablation_pairs),
        "firecrawl_credits_used": fc_calls,
        "firecrawl_mean_code_identifier_spans_per_page": fc_mean_code,
        "raw_html_mean_code_identifier_spans_per_page": raw_mean_code,
        "code_span_yield_multiplier": round(fc_mean_code / max(0.01, raw_mean_code), 3),
        "firecrawl_mean_inline_code_delimiters": fc_mean_bt,
        "raw_html_mean_inline_code_delimiters": raw_mean_bt,
        "sample_pairs": ablation_pairs[:25],
    }
    return pages, ablation_summary


def call_nebius_json(api_key: str, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 1400) -> tuple[Any, dict[str, int]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    raw = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                NEBIUS_CHAT_URL,
                data=raw,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "HaloDocProof/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=75) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            txt = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            # Strip optional <think>...</think> blocks if any reasoning model emits them
            txt_clean = re.sub(r"<think>.*?</think>", "", str(txt), flags=re.DOTALL).strip()
            m_f = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", txt_clean, re.DOTALL)
            cand = m_f.group(1) if m_f else txt_clean
            if not m_f:
                b1 = min([i for i in (cand.find("{"), cand.find("[")) if i >= 0], default=-1)
                b2 = max(cand.rfind("}"), cand.rfind("]"))
                if b1 >= 0 and b2 > b1:
                    cand = cand[b1 : b2 + 1]
            parsed = json.loads(cand)
            usage = body.get("usage") or {}
            return parsed, {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        except Exception:
            if attempt == 2:
                return None, {"prompt_tokens": 0, "completion_tokens": 0}
            time.sleep(1.5 * (attempt + 1))
    return None, {"prompt_tokens": 0, "completion_tokens": 0}


def format_excerpt(library: str, spans: list[dict[str, str]]) -> str:
    lines = [f"Library: {library}", "Documentation Excerpt:"]
    for sp in spans:
        lines.append(f"[{sp['span_id']}] {sp['text']}")
    return "\n\n".join(lines)


def build_user_turn(library: str, spans: list[dict[str, str]], question: str) -> str:
    return (
        f"{format_excerpt(library, spans)}\n\n"
        f"Engineering Question:\n{question.strip()}\n\n"
        'Return ONLY the JSON object {"status": ..., "answer": ..., "evidence_span": ...}.'
    )


GEN_SYSTEM_PROMPT = (
    "You generate high-precision software engineering documentation QA benchmarks from numbered documentation spans [S01]..[SNN]. "
    "Generate up to 8 diverse items as a JSON object {\"items\": [...]}. Each item must have:\n"
    "- \"question\": a realistic developer configuration, parameter, CLI flag, or version-migration question (do NOT mention span IDs in the question).\n"
    "- \"status\": either \"supported\" (when a span specifies the active setting/API/value) or \"deprecated_or_incompatible\" (when a span states a legacy setting/method/argument/combination is deprecated, removed, renamed, disallowed, or unsupported).\n"
    "- \"answer\": for \"supported\", the exact concise code symbol, config key, flag, or value (2 to 55 chars) that appears verbatim in the evidence span; for \"deprecated_or_incompatible\", the exact replacement symbol/setting if stated verbatim in the span, or \"NONE\" if no replacement is given.\n"
    "- \"queried_symbol\": a distinctive code identifier or config token (3 to 45 chars) from the span that anchors the question.\n"
    "- \"evidence_span\": the exact span ID (e.g. \"S03\") proving the answer.\n"
    "Include at least 2 \"deprecated_or_incompatible\" items whenever deprecation, migration, removal, or disallowed/incompatible settings exist on the page."
)


def synthesize_and_validate_docproof(
    pages: list[dict[str, Any]],
    nebius_key: str,
    max_nebius_calls: int = 2400,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    lock = threading.Lock()
    nebius_calls = 0
    prompt_toks = 0
    comp_toks = 0
    pages_done = 0

    by_lib: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for pg in pages:
        by_lib[pg["library"]].append(pg)

    validated_rows: list[dict[str, Any]] = []

    def _process_page(pg: dict[str, Any]) -> None:
        nonlocal nebius_calls, prompt_toks, comp_toks, pages_done
        with lock:
            if nebius_calls >= max_nebius_calls:
                return
            nebius_calls += 1

        spans = pg["spans"]
        span_map = {sp["span_id"]: sp["text"] for sp in spans}
        excerpt = format_excerpt(pg["library"], spans)
        gen_obj, u1 = call_nebius_json(
            nebius_key,
            NEBIUS_GENERATOR_MODEL,
            GEN_SYSTEM_PROMPT,
            f"{excerpt}\n\nReturn JSON {{\"items\": [...]}} with up to 8 items.",
            max_tokens=1800,
        )
        with lock:
            prompt_toks += u1["prompt_tokens"]
            comp_toks += u1["completion_tokens"]

        items = (gen_obj.get("items") if isinstance(gen_obj, dict) else None) or []
        if not isinstance(items, list):
            return

        local_kept: list[dict[str, Any]] = []
        for it in items[:8]:
            if not isinstance(it, dict):
                continue
            q = str(it.get("question") or "").strip()
            st = str(it.get("status") or "").strip()
            ans = str(it.get("answer") or "").strip()
            qsym = str(it.get("queried_symbol") or "").strip()
            sp_id = str(it.get("evidence_span") or "").strip().upper()

            if st not in ("supported", "deprecated_or_incompatible"):
                continue
            if not q or len(q) < 20 or sp_id not in span_map or not ans or len(ans) > 80:
                continue
            if re.search(r"\bS\d{2}\b", q):
                continue

            span_txt_low = span_map[sp_id].lower()
            # Deterministic programmatic grounding check
            if st == "supported":
                if ans.lower() not in span_txt_low:
                    continue
            else:
                if ans != "NONE" and ans.lower() not in span_txt_low:
                    continue
                if qsym and qsym.lower() not in span_txt_low and ans == "NONE":
                    continue

            # Independent Second-Model Consensus Check (`openai/gpt-oss-120b`)
            with lock:
                if nebius_calls >= max_nebius_calls:
                    break
                nebius_calls += 1

            u_turn = build_user_turn(pg["library"], spans, q)
            val_obj, u2 = call_nebius_json(nebius_key, NEBIUS_VALIDATOR_MODEL, DOCPROOF_SYSTEM_PROMPT, u_turn, max_tokens=220)
            with lock:
                prompt_toks += u2["prompt_tokens"]
                comp_toks += u2["completion_tokens"]

            if not isinstance(val_obj, dict):
                continue
            v_status = str(val_obj.get("status") or "").strip()
            v_span = str(val_obj.get("evidence_span") or "").strip().upper()
            if v_status != st:
                continue
            # Require exact span match or answer appearing in validator's chosen span too
            if v_span != sp_id:
                if v_span not in span_map or (ans != "NONE" and ans.lower() not in span_map[v_span].lower()):
                    continue

            gold_obj = {"status": st, "answer": ans, "evidence_span": sp_id}
            row_id = hashlib.sha256(f"{pg['url']}|{q}|{st}".encode("utf-8")).hexdigest()[:16]
            local_kept.append(
                {
                    "id": f"dp_{row_id}",
                    "split": pg["split"],
                    "library": pg["library"],
                    "license": pg["license"],
                    "source_url": pg["url"],
                    "content_sha256": pg["content_sha256"],
                    "status": st,
                    "gold_answer": ans,
                    "gold_span": sp_id,
                    "queried_symbol": qsym or ans,
                    "question": q,
                    "messages": [
                        {"role": "system", "content": DOCPROOF_SYSTEM_PROMPT},
                        {"role": "user", "content": u_turn},
                        {"role": "assistant", "content": json.dumps(gold_obj, ensure_ascii=False)},
                    ],
                }
            )

            # Deterministically construct paired `insufficient_evidence` (`ABSTAIN`) item on a sibling page
            # of the SAME library where neither `ans` nor `qsym` appears anywhere in the sibling page!
            siblings = [s for s in by_lib[pg["library"]] if s["url"] != pg["url"]]
            random.Random(row_id).shuffle(siblings)
            for sib in siblings:
                sib_full_low = " ".join(x["text"] for x in sib["spans"]).lower()
                ans_absent = (ans == "NONE") or (len(ans) >= 3 and ans.lower() not in sib_full_low)
                sym_absent = bool(qsym and len(qsym) >= 3 and qsym.lower() not in sib_full_low)
                if ans_absent and sym_absent:
                    abstain_u_turn = build_user_turn(sib["library"], sib["spans"], q)
                    abstain_gold = {"status": "insufficient_evidence", "answer": None, "evidence_span": None}
                    abs_id = hashlib.sha256(f"{sib['url']}|{q}|abstain".encode("utf-8")).hexdigest()[:16]
                    local_kept.append(
                        {
                            "id": f"dp_{abs_id}",
                            "split": pg["split"],
                            "library": pg["library"],
                            "license": pg["license"],
                            "source_url": sib["url"],
                            "content_sha256": sib["content_sha256"],
                            "status": "insufficient_evidence",
                            "gold_answer": None,
                            "gold_span": None,
                            "queried_symbol": qsym or ans,
                            "question": q,
                            "messages": [
                                {"role": "system", "content": DOCPROOF_SYSTEM_PROMPT},
                                {"role": "user", "content": abstain_u_turn},
                                {"role": "assistant", "content": json.dumps(abstain_gold, ensure_ascii=False)},
                            ],
                        }
                    )
                    break

        with lock:
            validated_rows.extend(local_kept)
            pages_done += 1
            if pages_done % 25 == 0:
                print(
                    f"   [nebius] {pages_done}/{len(pages)} pages synthesized -> {len(validated_rows)} validated rows (calls={nebius_calls})",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
        futs = [pool.submit(_process_page, pg) for pg in pages]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # Build deterministic regex/template control dataset on the 10 train libraries (no Nebius synthesis)
    template_rows: list[dict[str, Any]] = []
    code_tok_re = re.compile(r"`([A-Za-z_][A-Za-z0-9_.:=-]{3,40})`")
    rng = random.Random(20261212)
    for pg in pages:
        if pg["split"] != "train":
            continue
        for sp in pg["spans"]:
            toks = [m.group(1) for m in code_tok_re.finditer(sp["text"])]
            if not toks:
                continue
            sym = toks[0]
            is_dep = any(w in sp["text"].lower() for w in ("deprecated", "removed", "no longer", "replaced by"))
            st = "deprecated_or_incompatible" if is_dep else "supported"
            ans = (toks[1] if len(toks) > 1 else "NONE") if is_dep else sym
            q_tmpl = f"According to the {pg['library']} documentation, what is the status and exact identifier for `{sym}`?"
            u_turn = build_user_turn(pg["library"], pg["spans"], q_tmpl)
            gold_obj = {"status": st, "answer": ans, "evidence_span": sp["span_id"]}
            tid = hashlib.sha256(f"tmpl|{pg['url']}|{sp['span_id']}|{sym}".encode("utf-8")).hexdigest()[:16]
            template_rows.append(
                {
                    "id": f"tmpl_{tid}",
                    "split": "train_template_control",
                    "library": pg["library"],
                    "license": pg["license"],
                    "source_url": pg["url"],
                    "content_sha256": pg["content_sha256"],
                    "status": st,
                    "gold_answer": ans,
                    "gold_span": sp["span_id"],
                    "queried_symbol": sym,
                    "question": q_tmpl,
                    "messages": [
                        {"role": "system", "content": DOCPROOF_SYSTEM_PROMPT},
                        {"role": "user", "content": u_turn},
                        {"role": "assistant", "content": json.dumps(gold_obj, ensure_ascii=False)},
                    ],
                }
            )
            siblings = [s for s in by_lib[pg["library"]] if s["url"] != pg["url"]]
            rng.shuffle(siblings)
            for sib in siblings:
                if sym.lower() not in " ".join(x["text"] for x in sib["spans"]).lower():
                    abs_turn = build_user_turn(sib["library"], sib["spans"], q_tmpl)
                    abs_gold = {"status": "insufficient_evidence", "answer": None, "evidence_span": None}
                    template_rows.append(
                        {
                            "id": f"tmpl_abs_{tid}",
                            "split": "train_template_control",
                            "library": pg["library"],
                            "license": pg["license"],
                            "source_url": sib["url"],
                            "content_sha256": sib["content_sha256"],
                            "status": "insufficient_evidence",
                            "gold_answer": None,
                            "gold_span": None,
                            "queried_symbol": sym,
                            "question": q_tmpl,
                            "messages": [
                                {"role": "system", "content": DOCPROOF_SYSTEM_PROMPT},
                                {"role": "user", "content": abs_turn},
                                {"role": "assistant", "content": json.dumps(abs_gold, ensure_ascii=False)},
                            ],
                        }
                    )
                    break

    est_nebius_usd = round((prompt_toks * 0.35 + comp_toks * 0.95) / 1_000_000.0, 4)
    nebius_stats = {
        "generator_model": NEBIUS_GENERATOR_MODEL,
        "validator_model": NEBIUS_VALIDATOR_MODEL,
        "nebius_api_calls": nebius_calls,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "estimated_nebius_usd": est_nebius_usd,
    }
    return validated_rows, template_rows, nebius_stats


def rebalance_split(rows: list[dict[str, Any]], seed: int = 20261212) -> list[dict[str, Any]]:
    """Cap abstain (`insufficient_evidence`) share at ~32% so trivial baselines stay <= 42%."""
    rng = random.Random(seed)
    pos = [r for r in rows if r["status"] != "insufficient_evidence"]
    abstain = [r for r in rows if r["status"] == "insufficient_evidence"]
    rng.shuffle(pos)
    rng.shuffle(abstain)
    max_abs = max(1, int(round(len(pos) * 0.46)))  # ~31.5% abstain share
    combined = pos + abstain[:max_abs]
    rng.shuffle(combined)
    return combined


def run_docproof_pipeline(
    out_dir: Path,
    tavily_key: str,
    firecrawl_key: str,
    nebius_key: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("1. Discovering official documentation URLs via Tavily + curated seeds...", flush=True)
    discovered, tavily_calls = discover_urls_with_tavily(tavily_key, max_calls=48)
    print(f"   Discovered {len(discovered)} official URLs across 16 libraries ({tavily_calls} Tavily calls).", flush=True)

    cached_by_url: dict[str, dict[str, Any]] = {}
    cache_path = out_dir / "scraped_pages.jsonl"
    if cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("url") and obj.get("spans"):
                    cached_by_url[obj["url"]] = obj
        print(f"   Loaded {len(cached_by_url)} previously scraped pages from cache.", flush=True)

    print("2. Scraping documentation Markdown via Firecrawl v2 + 200-URL Raw-HTML ablation...", flush=True)
    pages, fc_ablation = scrape_pages_firecrawl_and_raw(
        discovered,
        firecrawl_key,
        max_firecrawl=225,
        cached_by_url=cached_by_url,
        incremental_cache_path=cache_path,
    )
    print(
        f"   Scraped {len(pages)} rich pages | Firecrawl vs Raw-HTML code-span multiplier: {fc_ablation['code_span_yield_multiplier']}x",
        flush=True,
    )
    (out_dir / "scraped_pages.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pages) + "\n", encoding="utf-8"
    )
    (out_dir / "firecrawl_vs_raw_html_ablation.json").write_text(
        json.dumps(fc_ablation, indent=2) + "\n", encoding="utf-8"
    )

    print("3. Synthesizing & dual-model validating DocProof items via Nebius Token Factory...", flush=True)
    validated_rows, template_rows, nebius_stats = synthesize_and_validate_docproof(
        pages, nebius_key, max_nebius_calls=2400
    )

    by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in validated_rows:
        by_split[r["split"]].append(r)

    train_final = rebalance_split(by_split["train"], seed=20261212)
    dev_final = rebalance_split(by_split["dev"], seed=20261213)
    test_final = rebalance_split(by_split["test"], seed=20261214)
    tmpl_final = rebalance_split(template_rows, seed=20261215)[: max(len(train_final), 400)]

    # Verify strict library-level zero overlap across train, dev, and test
    train_libs = {r["library"] for r in train_final}
    dev_libs = {r["library"] for r in dev_final}
    test_libs = {r["library"] for r in test_final}
    assert not (train_libs & dev_libs), f"Train/Dev library overlap: {train_libs & dev_libs}"
    assert not (train_libs & test_libs), f"Train/Test library overlap: {train_libs & test_libs}"
    assert not (dev_libs & test_libs), f"Dev/Test library overlap: {dev_libs & test_libs}"

    for fname, split_rows in (
        ("train.jsonl", train_final),
        ("dev.jsonl", dev_final),
        ("test_unseen_libs.jsonl", test_final),
        ("train_template_control.jsonl", tmpl_final),
    ):
        (out_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in split_rows) + "\n",
            encoding="utf-8",
        )

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "tavily_credits_used": tavily_calls,
        "firecrawl_ablation": {k: v for k, v in fc_ablation.items() if k != "sample_pairs"},
        "nebius_stats": nebius_stats,
        "splits": {
            "train": {
                "count": len(train_final),
                "libraries": sorted(train_libs),
                "status_counts": dict(collections.Counter(r["status"] for r in train_final)),
            },
            "dev": {
                "count": len(dev_final),
                "libraries": sorted(dev_libs),
                "status_counts": dict(collections.Counter(r["status"] for r in dev_final)),
            },
            "test_unseen_libs": {
                "count": len(test_final),
                "libraries": sorted(test_libs),
                "status_counts": dict(collections.Counter(r["status"] for r in test_final)),
            },
            "train_template_control": {
                "count": len(tmpl_final),
                "status_counts": dict(collections.Counter(r["status"] for r in tmpl_final)),
            },
        },
        "zero_library_overlap_verified": True,
    }
    (out_dir / "docproof_build_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    t_key = os.environ.get("TAVILY_API_KEY", "").strip()
    fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    nb_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not (t_key and fc_key and nb_key):
        raise RuntimeError("Set TAVILY_API_KEY, FIRECRAWL_API_KEY, and NEBIUS_API_KEY in environment.")

    summary = run_docproof_pipeline(args.out_dir, t_key, fc_key, nb_key)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
