"""Lexifina Global Law MCP client for awresearch.

Connects to the public, CC0, keyless Streamable HTTP MCP endpoint at
``https://global-law.lexifina.com/mcp`` (213 countries, 972 legislation and
case-law corpora tracked as dated Git histories — point-in-time statutes,
``who_wrote`` blame, ``compare_dates`` diffs, ``resolve_citations``, and
``case_check``).

Override the endpoint with ``GLOBAL_LAW_MCP_URL`` (e.g. a local clone running
``python3 tools/mcp_server.py``). Every function returns structured JSON-safe
dicts and never raises on transient network faults.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger("awresearch.global_law")

DEFAULT_MCP_URL = "https://global-law.lexifina.com/mcp"
DEFAULT_REST_BASE = "https://global-law.lexifina.com/v1"
USER_AGENT = "AitherOS-awresearch/1.0 (+https://aitherium.com)"

GLOBAL_LAW_TOOLS: tuple[str, ...] = (
    "list_jurisdictions",
    "find_provision",
    "read_law",
    "world_on_date",
    "who_wrote",
    "compare_dates",
    "provision_history",
    "laws_between",
    "upcoming_changes",
    "search_law",
    "changes_between",
    "list_provisions",
    "search_changes",
    "resolve_citations",
    "what_else_changes",
    "phrase_history",
    "case_check",
    "law_details",
)

_LEGAL_SIGNAL_RE = re.compile(
    r"\b("
    r"u\.?s\.?c\.?|c\.?f\.?r\.?|statute|statutory|regulation|regulatory|"
    r"section\s+\d+|§\s*\d+|art(?:icle)?\.?\s*\d+|act\s+of\s+\d{4}|"
    r"public\s+law|p\.?l\.?\s*\d|amendment|enacted|in[\s-]force|"
    r"jurisdiction|supreme\s+court|circuit\s+court|case\s*law|precedent|"
    r"plaintiff|defendant|indictment|felony|misdemeanor|tort|liability|"
    r"bankruptcy|tax\s+code|irc\s*§|gdpr|hipaa|ccpa|ferpa|foia|erisa|"
    r"bgb|stgb|code\s+civil|legislation|treaty|constitutional|"
    r"v\.\s+[A-Z][a-z]+|holding|overruled|superseded|repealed"
    r")\b",
    re.IGNORECASE,
)


def mcp_url() -> str:
    """Resolve the active Global Law MCP endpoint URL."""
    return (os.environ.get("GLOBAL_LAW_MCP_URL") or DEFAULT_MCP_URL).strip()


def looks_legal_question(question: str) -> bool:
    """Heuristic: True when a question involves statutes, regulations, or case law."""
    return bool(_LEGAL_SIGNAL_RE.search(question or ""))


def canonical_law_url(path: str, date: str = "") -> str:
    """Build a stable, publicly verifiable URL for a Global Law provision path."""
    clean = (path or "").strip().lstrip("/")
    if not clean:
        return "https://lexifina.com/law"
    qs = {"path": clean}
    if date and date.strip().lower() not in ("", "today"):
        qs["date"] = date.strip()
    return f"{DEFAULT_REST_BASE}/read_law?{urllib.parse.urlencode(qs)}"


def _extract_official_url(structured: Any, fallback_path: str = "", date: str = "") -> str:
    """Prefer the official publisher URL from structuredContent when available."""
    if isinstance(structured, dict):
        for key in ("official_url", "publisher_url", "source_url", "url"):
            v = structured.get(key)
            if isinstance(v, str) and v.startswith(("http://", "https://")):
                return v
        src = structured.get("source")
        if isinstance(src, dict):
            for key in ("url", "official_url"):
                v = src.get(key)
                if isinstance(v, str) and v.startswith(("http://", "https://")):
                    return v
    return canonical_law_url(fallback_path, date)


def call_tool_sync(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout: float = 20.0,
    url: str | None = None,
) -> dict[str, Any]:
    """Invoke a Lexifina Global Law MCP tool synchronously over Streamable HTTP.

    Returns ``{"ok": True, "tool": name, "text": ..., "structured": ..., "url": ...}``
    on success or ``{"ok": False, "tool": name, "error": ...}`` on failure.
    """
    if name not in GLOBAL_LAW_TOOLS:
        return {
            "ok": False,
            "tool": name,
            "error": f"unknown global-law tool {name!r}; expected one of {', '.join(GLOBAL_LAW_TOOLS)}",
        }
    target = (url or mcp_url()).strip()
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": {k: v for k, v in (arguments or {}).items() if v is not None},
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        target,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return {"ok": False, "tool": name, "error": f"HTTP {exc.code}: {detail or exc.reason}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}

    # Parse JSON or SSE ``data: {...}`` stream response.
    parsed: dict[str, Any] | None = None
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "tool": name, "error": f"invalid JSON response: {exc}"}
    else:
        for line in stripped.splitlines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk.startswith("{"):
                    try:
                        parsed = json.loads(chunk)
                    except Exception:
                        continue
    if not isinstance(parsed, dict):
        return {"ok": False, "tool": name, "error": "empty or unparseable MCP response"}
    if "error" in parsed and parsed["error"]:
        err = parsed["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        return {"ok": False, "tool": name, "error": msg}

    result = parsed.get("result") or {}
    is_error = bool(result.get("isError"))
    texts = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            t = str(item.get("text") or "").strip()
            if t:
                texts.append(t)
    text = "\n\n".join(texts).strip()
    structured = result.get("structuredContent")
    path_hint = str((arguments or {}).get("path") or "")
    date_hint = str((arguments or {}).get("date") or "")
    out_url = _extract_official_url(structured, path_hint, date_hint)

    if is_error:
        return {
            "ok": False,
            "tool": name,
            "error": text or "global-law tool returned isError=true",
            "structured": structured,
        }
    return {
        "ok": True,
        "tool": name,
        "text": text,
        "structured": structured,
        "url": out_url,
    }


async def call_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout: float = 20.0,
    url: str | None = None,
) -> dict[str, Any]:
    """Async wrapper for :func:`call_tool_sync` (runs in worker thread)."""
    return await asyncio.to_thread(call_tool_sync, name, arguments, timeout=timeout, url=url)


def extract_paths_from_result(result: dict[str, Any], limit: int = 8) -> list[str]:
    """Pull canonical provision file paths (``country/.../*.md``) out of a tool result."""
    paths: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        clean = (p or "").strip()
        if clean and clean.endswith(".md") and "/" in clean and clean not in seen:
            seen.add(clean)
            paths.append(clean)

    structured = result.get("structured")
    if isinstance(structured, dict):
        for key in ("matches", "results", "items", "provisions", "citations", "resolved"):
            rows = structured.get(key)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        for pk in ("path", "file", "provision_path"):
                            if isinstance(row.get(pk), str):
                                _add(row[pk])
                    elif isinstance(row, str):
                        _add(row)

    text = str(result.get("text") or "")
    for m in re.finditer(r"\b([a-z0-9-]+(?:/[a-z0-9._-]+)+\.md)\b", text):
        _add(m.group(1))
        if len(paths) >= limit:
            break
    return paths[:limit]


__all__ = [
    "DEFAULT_MCP_URL",
    "DEFAULT_REST_BASE",
    "GLOBAL_LAW_TOOLS",
    "call_tool",
    "call_tool_sync",
    "canonical_law_url",
    "extract_paths_from_result",
    "looks_legal_question",
    "mcp_url",
]
