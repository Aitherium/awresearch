"""Multi-Peer Research Harness (Hydra-class coordination without custom RL weights).

Combines:
  1. A structured shared ``PeerBoard`` (message board + open gaps + citation audit)
     so K parallel peers coordinate asynchronously like Perplexity's Hydra,
     using ANY off-the-shelf or $0 local LLM backend.
  2. Deterministic primary legal retrieval via Lexifina's CC0 Global Law MCP
     (``https://global-law.lexifina.com/mcp`` — 213 countries, 972 corpora,
     point-in-time statutes, ``who_wrote`` blame, ``compare_dates`` diffs,
     ``resolve_citations``, and ``case_check``).
  3. Keyless multi-engine web search (``AitherSearch`` / ``fetch_many``) +
     adversarial claim-vs-source refutation + rubric checklist verification.

DeepSeek & small-local-model safe BY CONSTRUCTION: every LLM call is a clean
``[Message(system), Message(user)]`` pair; all tool calls execute directly in
Python against registered tools + deterministic MCP endpoints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import global_law
from .deep_mode import _emit, _exec, _llm, _loads_loose, _loads_tool, _record_findings

logger = logging.getLogger("awresearch.peer_mode")

_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_TEMPORAL_RE = re.compile(
    r"\b(history|amend(?:ed|ment)?|change(?:d|s)?|diff|between|prior|before|after|"
    r"as of|in force on|who wrote|blame|repeal(?:ed)?|supersed(?:ed|es)|effective)\b",
    re.IGNORECASE,
)


@dataclass
class BoardPost:
    """One message posted to the shared PeerBoard."""

    ts: float
    sender: str
    recipient: str
    kind: str  # plan | finding | lead | citation_check | verify | synth
    content: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "sender": self.sender,
            "recipient": self.recipient,
            "kind": self.kind,
            "content": self.content,
            "meta": self.meta,
        }


class PeerBoard:
    """Shared coordination board for a multi-peer research team."""

    def __init__(self, question: str, *, mode: str, peers: int) -> None:
        self.question = question
        self.mode = mode
        self.peers = peers
        self.started_at = time.time()
        self.posts: list[BoardPost] = []
        self.rubric: list[str] = []
        self.open_gaps: list[str] = []
        self.citation_audit: dict[str, Any] = {}
        self.peer_stats: dict[str, dict[str, Any]] = {}

    def post(
        self,
        sender: str,
        kind: str,
        content: str,
        *,
        recipient: str = "all",
        meta: dict[str, Any] | None = None,
    ) -> BoardPost:
        entry = BoardPost(
            ts=time.time() - self.started_at,
            sender=sender,
            recipient=recipient,
            kind=kind,
            content=(content or "").strip(),
            meta=dict(meta or {}),
        )
        self.posts.append(entry)
        return entry

    def recent_summary(self, limit: int = 16) -> str:
        lines = []
        for p in self.posts[-limit:]:
            lines.append(f"[{p.ts:5.1f}s] {p.sender} -> {p.recipient} ({p.kind}): {p.content[:240]}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "peers": self.peers,
            "elapsed_s": round(time.time() - self.started_at, 2),
            "rubric": list(self.rubric),
            "open_gaps": list(self.open_gaps),
            "citation_audit": self.citation_audit,
            "peer_stats": self.peer_stats,
            "posts": [p.to_dict() for p in self.posts],
        }


def _cache_primary_law(
    session: Any,
    *,
    url: str,
    title: str,
    text: str,
) -> int:
    """Register a verified Global Law text in session._page_cache + session.sources."""
    clean_url = (url or "").strip()
    if not clean_url:
        return 0
    norm = clean_url.split("#", 1)[0].rstrip("/")
    session._page_cache[clean_url] = text
    session._page_cache[norm] = text
    cite_n = session.cite(title, clean_url)
    for src in session.sources:
        if src.get("url") == clean_url:
            src["tier"] = "primary_law"
            src["authority"] = 0.98
            src["freshness"] = 0.95
            src["trust"] = 0.97
            src["domain"] = "global-law.lexifina.com"
            break
    try:
        session.ledger.note_page_read(clean_url, len(text))
    except Exception:
        pass
    return cite_n


async def _gather_global_law_evidence(
    session: Any,
    mission: str,
    *,
    jurisdiction: str = "",
    date: str = "",
    peer_id: str,
    board: PeerBoard,
    on_event: Any,
    max_provisions: int = 3,
) -> list[dict[str, str]]:
    """Run deterministic Global Law MCP lookups for one peer mission.

    Returns ``[{"url": ..., "title": ..., "text": ...}, ...]`` of primary law
    documents cached onto ``session``.
    """
    docs: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    dates = list(dict.fromkeys(_DATE_RE.findall(mission)))
    target_date = date or (dates[0] if dates else "")
    wants_history = bool(_TEMPORAL_RE.search(mission)) or len(dates) >= 2

    # 1) Try resolve_citations directly on the mission text first (instant exact hit).
    await _emit(on_event, {
        "type": "tool", "name": "global_law:resolve_citations",
        "args": {"text": mission[:240], "jurisdiction": jurisdiction or None},
        "peer": peer_id,
    })
    res_cite = await global_law.call_tool(
        "resolve_citations",
        {"text": mission[:2000], **({"date": target_date} if target_date else {})},
    )
    if res_cite.get("ok"):
        for p in global_law.extract_paths_from_result(res_cite, limit=max_provisions):
            if p not in seen_paths:
                seen_paths.add(p)

    # 2) Run find_provision + search_law if we still need candidate provisions.
    query_seed = re.sub(r"[^\w\s§.\-/]", " ", mission).strip()
    short_query = " ".join(query_seed.split()[:10])
    if len(seen_paths) < max_provisions and short_query:
        find_args: dict[str, Any] = {"query": short_query, "max_results": max_provisions + 2}
        if jurisdiction:
            find_args["jurisdiction"] = jurisdiction
        await _emit(on_event, {
            "type": "tool", "name": "global_law:find_provision",
            "args": find_args, "peer": peer_id,
        })
        res_find = await global_law.call_tool("find_provision", find_args)
        if res_find.get("ok"):
            for p in global_law.extract_paths_from_result(res_find, limit=max_provisions):
                if p not in seen_paths:
                    seen_paths.add(p)

    if len(seen_paths) < max_provisions and short_query:
        search_args: dict[str, Any] = {"query": short_query, "max_results": max_provisions + 2}
        if jurisdiction:
            search_args["jurisdiction"] = jurisdiction
        if target_date:
            search_args["date"] = target_date
        await _emit(on_event, {
            "type": "tool", "name": "global_law:search_law",
            "args": search_args, "peer": peer_id,
        })
        res_search = await global_law.call_tool("search_law", search_args)
        if res_search.get("ok"):
            for p in global_law.extract_paths_from_result(res_search, limit=max_provisions):
                if p not in seen_paths:
                    seen_paths.add(p)

    # 3) Read each resolved provision (plus diff/history/blame when temporal).
    for path in list(seen_paths)[:max_provisions]:
        read_args: dict[str, Any] = {"path": path, "max_chars": 8000}
        if target_date:
            read_args["date"] = target_date
        await _emit(on_event, {
            "type": "tool", "name": "global_law:read_law",
            "args": read_args, "peer": peer_id,
        })
        r_read = await global_law.call_tool("read_law", read_args)
        if not r_read.get("ok") or not r_read.get("text"):
            continue
        blocks = [f"PRIMARY LAW PATH: {path}\n{r_read['text']}"]

        if wants_history and len(dates) >= 2:
            r_read_b = await global_law.call_tool("read_law", {"path": path, "date": dates[1], "max_chars": 5000})
            if r_read_b.get("ok") and r_read_b.get("text"):
                blocks.append(f"TEXT AS OF {dates[1]}:\n{r_read_b['text'][:2500]}")
            r_diff = await global_law.call_tool(
                "compare_dates",
                {"path": path, "date_a": dates[0], "date_b": dates[1]},
            )
            if r_diff.get("ok") and r_diff.get("text"):
                blocks.append(f"EXACT DIFF ({dates[0]} -> {dates[1]}):\n{r_diff['text'][:3000]}")
        elif wants_history:
            r_hist = await global_law.call_tool("provision_history", {"path": path})
            if r_hist.get("ok") and r_hist.get("text"):
                blocks.append(f"AMENDMENT HISTORY:\n{r_hist['text'][:2000]}")

        combined = "\n\n".join(blocks)
        url = r_read.get("url") or global_law.canonical_law_url(path, target_date)
        title = f"Global Law: {path}" + (f" (as of {target_date})" if target_date else "")
        _cache_primary_law(session, url=url, title=title, text=combined)
        retrieved_list = getattr(session, "_retrieved_laws", None)
        if isinstance(retrieved_list, list):
            if not any(p0 == path and d0 == target_date for p0, _, d0 in retrieved_list):
                retrieved_list.append((path, r_read["text"], target_date))
        docs.append({"url": url, "title": title, "text": combined, "path": path})

    if docs:
        post = board.post(
            peer_id,
            "finding",
            f"Retrieved {len(docs)} primary law text(s): "
            + ", ".join(d["path"] for d in docs),
            meta={"paths": [d["path"] for d in docs]},
        )
        await _emit(on_event, {"type": "peer_board", **post.to_dict()})

    return docs


async def _run_peer_worker(
    agent: Any,
    session: Any,
    *,
    peer_idx: int,
    peer_total: int,
    role: str,
    mission: str,
    law_queries: list[str],
    use_global_law: bool,
    jurisdiction: str,
    date: str,
    board: PeerBoard,
    sem: asyncio.Semaphore,
    on_event: Any,
    max_urls: int,
) -> list[dict[str, Any]]:
    """Run one parallel research peer: primary law + web + claim extraction + board post."""
    peer_id = f"peer_{peer_idx}"
    t0 = time.time()
    async with sem:
        await _emit(on_event, {
            "type": "stage", "stage": "peer", "status": "start",
            "peer": peer_id, "role": role, "mission": mission,
            "index": peer_idx, "total": peer_total,
        })

        corpus_blocks: list[str] = []
        law_docs: list[dict[str, str]] = []

        # Lane A: Deterministic Lexifina Global Law primary sources
        if use_global_law:
            queries_to_run = law_queries[:2] if law_queries else [mission]
            for lq in queries_to_run:
                got = await _gather_global_law_evidence(
                    session, lq,
                    jurisdiction=jurisdiction, date=date,
                    peer_id=peer_id, board=board, on_event=on_event,
                    max_provisions=2,
                )
                law_docs.extend(got)
            for doc in law_docs:
                corpus_blocks.append(f"SOURCE_URL: {doc['url']}\n{doc['text'][:4500]}")

        # Lane B: Keyless multi-engine web search + main-text extraction
        web_pages_read = 0
        if max_urls > 0:
            search = _loads_tool(await _exec(
                agent, on_event, "web_search",
                {"query": mission, "limit": max(4, max_urls)},
            ))
            urls = [r["url"] for r in search.get("results", []) if r.get("url")][:max_urls]
            if urls:
                fetched = _loads_tool(await _exec(
                    agent, on_event, "fetch_many",
                    {"urls": urls, "max_chars": 3800},
                ))
                for p in fetched.get("pages", []) or []:
                    txt = (p.get("text") or "").strip()
                    if txt and not p.get("error"):
                        web_pages_read += 1
                        corpus_blocks.append(f"SOURCE_URL: {p.get('url', '')}\n{txt}")

        # Extract strictly source-backed claims + any unresolved leads for other peers
        findings: list[dict[str, Any]] = []
        leads: list[str] = []
        if corpus_blocks:
            corpus = "\n\n---\n\n".join(corpus_blocks)[:15000]
            extract_sys = (
                f"You are {peer_id} ({role}) on a multi-agent research team. "
                "Extract ONLY facts that directly answer your assigned mission and are "
                "explicitly stated in the provided sources. Preserve exact statutory "
                "citations, section numbers, dates, and legal holdings verbatim. "
                'Return ONLY JSON: {"findings": [{"claim": "...", "source_url": "..."}], '
                '"open_leads": ["any missing citation, exception, or cross-reference another peer should check"]}. '
                "Every claim MUST use an exact SOURCE_URL from the text below. Zero speculation."
            )
            extract_user = (
                f"Overall question: {board.question}\n"
                f"Your mission ({role}): {mission}\n\n"
                f"Sources:\n\n{corpus}\n\nReturn the JSON object now."
            )
            raw = await _llm(agent, extract_sys, extract_user, effort=2)
            parsed = _loads_loose(raw)
            raw_findings = parsed.get("findings") if isinstance(parsed, dict) else (
                parsed if isinstance(parsed, list) else []
            )
            if isinstance(raw_findings, list):
                for item in raw_findings:
                    if not isinstance(item, dict):
                        continue
                    claim = str(item.get("claim") or "").strip()
                    src = str(item.get("source_url") or "").strip()
                    if claim and src:
                        findings.append({
                            "claim": claim,
                            "source_url": src,
                            "subq": mission,
                            "peer": peer_id,
                            "role": role,
                        })
            if isinstance(parsed, dict) and isinstance(parsed.get("open_leads"), list):
                leads = [str(x).strip() for x in parsed["open_leads"] if str(x).strip()][:3]

        for f in findings:
            await _exec(
                agent, on_event, "save_finding",
                {"claim": f["claim"], "source_url": f["source_url"], "topic": mission},
            )

        for lead in leads:
            board.open_gaps.append(lead)
            post = board.post(peer_id, "lead", lead, recipient="peer_0")
            await _emit(on_event, {"type": "peer_board", **post.to_dict()})

        summary_msg = (
            f"[{role}] {len(findings)} sourced findings "
            f"({len(law_docs)} primary law, {web_pages_read} web pages)"
        )
        post = board.post(
            peer_id, "finding", summary_msg,
            meta={"findings": len(findings), "law_docs": len(law_docs), "web_pages": web_pages_read},
        )
        await _emit(on_event, {"type": "peer_board", **post.to_dict()})

        board.peer_stats[peer_id] = {
            "role": role,
            "mission": mission,
            "findings": len(findings),
            "law_docs": len(law_docs),
            "web_pages": web_pages_read,
            "elapsed_s": round(time.time() - t0, 2),
        }
        await _emit(on_event, {
            "type": "stage", "stage": "peer", "status": "done",
            "peer": peer_id, "role": role, "found": len(findings),
            "law_docs": len(law_docs), "index": peer_idx, "total": peer_total,
        })
        return findings


_DELEGATED_TERM_RE = re.compile(
    r'means\s+(?:a|an|the)\s+([a-z][a-z\s-]{3,42}?)(?:\.|,|;|\(|—|under\s+section)',
    re.IGNORECASE,
)


_CURRENCY_RE = re.compile(r"\$\d[\d,]*(?:\.\d+)?")


def _repair_quantized_numerals(draft: str, primary_texts: list[str]) -> str:
    """Deterministically repair low-bit leading-digit drops in currency literals."""
    if not draft or not primary_texts:
        return draft
    blob = "\n".join(primary_texts)
    truth_amounts = sorted(set(_CURRENCY_RE.findall(blob)), key=len, reverse=True)
    if not truth_amounts:
        return draft
    truth_set = set(truth_amounts)

    def _fix(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in truth_set:
            return tok
        tail = tok[1:]
        cands = [a for a in truth_amounts if len(a) > len(tok) and (a.endswith("," + tail) or a[1:].endswith(tail))]
        return cands[0] if len(cands) == 1 else tok

    return _CURRENCY_RE.sub(_fix, draft)


def _extract_focused_window(full_text: str, needle: str, *, window: int = 3200) -> str:
    if len(full_text) <= window:
        return full_text
    body_start = full_text.find("\n# ")
    off = body_start if body_start != -1 else 0
    low = full_text[off:].lower()
    n_low = (needle or "").strip().lower()
    rel = low.find(f'"{n_low}"') if n_low else -1
    if rel == -1 and n_low:
        rel = low.find(n_low)
    if rel == -1:
        return full_text[:window]
    pos = off + rel
    start = max(0, pos - 180)
    header = "\n".join(full_text.splitlines()[:8])
    return f"{header}\n...\n{full_text[start:start + window]}"


async def _follow_statutory_crossrefs(
    session: Any,
    retrieved_laws: list[tuple[str, str, str]],
    *,
    board: PeerBoard,
    on_event: Any,
    max_hops: int = 2,
) -> list[dict[str, str]]:
    """Round-2 deterministic cross-reference follower (delegated terms + what_else_changes)."""
    seen: set[str] = {p for p, _, _ in retrieved_laws}
    added: list[dict[str, str]] = []

    for src_path, src_text, target_date in retrieved_laws[:2]:
        corpus_prefix = src_path.rsplit("/", 1)[0] if "/" in src_path else ""
        terms: list[str] = []
        for m in _DELEGATED_TERM_RE.finditer(src_text):
            t = re.sub(r"\s+", " ", m.group(1)).strip()
            if 5 <= len(t) <= 40 and t.lower() not in ("person", "debtor", "entity", "individual", "corporation"):
                if t not in terms:
                    terms.append(t)

        for term in terms[:2]:
            if len(added) >= max_hops:
                break
            sr = await global_law.call_tool(
                "search_law",
                {
                    "query": f'"{term}"',
                    **({"jurisdiction": corpus_prefix} if corpus_prefix else {}),
                    **({"date": target_date} if target_date else {}),
                    "max_results": 3,
                },
            )
            if not sr.get("ok"):
                continue
            for cand_path in global_law.extract_paths_from_result(sr, limit=3):
                if cand_path in seen:
                    continue
                seen.add(cand_path)
                rr = await global_law.call_tool(
                    "read_law",
                    {"path": cand_path, "max_chars": 80000, **({"date": target_date} if target_date else {})},
                )
                if not rr.get("ok") or not rr.get("text"):
                    continue
                focused = _extract_focused_window(rr["text"], term, window=2600)
                url = rr.get("url") or global_law.canonical_law_url(cand_path, target_date)
                title = f"Global Law Cross-Ref ({term}): {cand_path}" + (f" (as of {target_date})" if target_date else "")
                _cache_primary_law(session, url=url, title=title, text=focused)
                added.append({"path": cand_path, "term": term, "url": url, "title": title, "text": focused})
                post = board.post(
                    "peer_0", "crossref",
                    f"Followed delegated term '{term}' from {src_path} -> {cand_path}",
                    meta={"source": src_path, "target": cand_path, "term": term},
                )
                await _emit(on_event, {"type": "peer_board", **post.to_dict()})
                break

        if len(added) < max_hops:
            wc = await global_law.call_tool(
                "what_else_changes",
                {"path": src_path, **({"date": target_date} if target_date else {})},
            )
            if wc.get("ok") and wc.get("text"):
                for cand_path in global_law.extract_paths_from_result(wc, limit=2):
                    if cand_path in seen:
                        continue
                    seen.add(cand_path)
                    rr = await global_law.call_tool(
                        "read_law",
                        {"path": cand_path, "max_chars": 6000, **({"date": target_date} if target_date else {})},
                    )
                    if not rr.get("ok") or not rr.get("text"):
                        continue
                    url = rr.get("url") or global_law.canonical_law_url(cand_path, target_date)
                    title = f"Global Law Citing Provision: {cand_path}" + (f" (as of {target_date})" if target_date else "")
                    body = f"CROSS-REFERENCE NOTE (what_else_changes):\n{wc['text'][:900]}\n\nTEXT:\n{rr['text'][:2400]}"
                    _cache_primary_law(session, url=url, title=title, text=body)
                    added.append({"path": cand_path, "term": "what_else_changes", "url": url, "title": title, "text": body})
                    post = board.post(
                        "peer_0", "crossref",
                        f"Linked dependent provision via what_else_changes: {cand_path}",
                        meta={"source": src_path, "target": cand_path},
                    )
                    await _emit(on_event, {"type": "peer_board", **post.to_dict()})
                    break
    return added


async def _run_citation_gate(
    session: Any,
    findings: list[dict[str, Any]],
    *,
    jurisdiction: str,
    board: PeerBoard,
    on_event: Any,
) -> dict[str, Any]:
    """Deterministic Lexifina Global Law citation audit across all peer findings."""
    combined_claims = "\n".join(f"- {f['claim']}" for f in findings)[:6000]
    if not combined_claims.strip():
        return {"checked": False, "reason": "no findings"}

    await _emit(on_event, {
        "type": "stage", "stage": "citation_gate", "status": "start",
        "claims": len(findings),
    })
    args: dict[str, Any] = {"text": combined_claims}
    res = await global_law.call_tool("resolve_citations", args)
    audit: dict[str, Any] = {
        "checked": bool(res.get("ok")),
        "resolved_paths": global_law.extract_paths_from_result(res, limit=12) if res.get("ok") else [],
        "summary": (res.get("text") or res.get("error") or "")[:1200],
    }
    board.citation_audit = audit
    post = board.post(
        "peer_0",
        "citation_check",
        f"Deterministic citation audit: {len(audit['resolved_paths'])} citation(s) verified against Global Law.",
        meta={"resolved_paths": audit["resolved_paths"]},
    )
    await _emit(on_event, {"type": "peer_board", **post.to_dict()})
    await _emit(on_event, {
        "type": "stage", "stage": "citation_gate", "status": "done",
        "resolved": len(audit["resolved_paths"]),
    })
    return audit


async def run_peer_research(
    agent: Any,
    session: Any,
    question: str,
    on_event: Any = None,
    *,
    peers: int = 4,
    legal_mode: bool | None = None,
    jurisdiction: str = "",
    date: str = "",
    max_sources: int = 12,
    fusion_preset: str = "sovereign",
    writing_style: str = "report",
    scout_llm: Any = None,
    verifier_llm: Any = None,
    closer_llm: Any = None,
) -> tuple[str, list[str]]:
    """Run the Fusion Multi-Peer Research & Writing Harness (zero custom RL model).

    Adapts Aither Fusion's multi-tier coding architecture to research & writing:
      - Tier 0 (Parallel Peer Scouts): local/$0 fast scouts run Lexifina Global Law
        MCP (213 countries, 972 corpora) + keyless web search, posting to ``PeerBoard``.
      - Tier 1 (Coordinator / Architect): decomposes into K missions + strict Rubric
        Checklist and synthesizes the structured report / legal memo / brief / essay.
      - Tier 2 (Ignis Verifier + Deterministic Citation Gate): ``global-law``
        ``resolve_citations`` + adversarial refutation against verbatim primary text.
      - Tier 3 (Surgical Writing Closer): runs only when ``fusion_preset`` is
        ``balanced``/``max`` (or ``closer_llm`` is provided) and Ignis flags dropped
        claims or rubric gaps, tightening prose & closing gaps without extra spend
        on clean sovereign runs.
    """
    k_peers = max(1, min(8, int(peers)))
    preset = (fusion_preset or "sovereign").strip().lower()
    if preset not in ("sovereign", "balanced", "max"):
        preset = "sovereign"
    style = (writing_style or "report").strip().lower()
    use_global_law = global_law.looks_legal_question(question) if legal_mode is None else bool(legal_mode)
    mode_label = "legal" if use_global_law else ("writing" if style in ("memo", "legal_memo", "brief", "essay") else "peer")
    board = PeerBoard(question, mode=mode_label, peers=k_peers)
    board.peer_stats["_fusion"] = {"preset": preset, "writing_style": style}
    session.peer_board = board
    session._retrieved_laws = []

    class _TierAgent:
        """Lightweight shim routing a specific Fusion tier to a dedicated LLM if provided."""
        def __init__(self, base_agent: Any, llm_override: Any) -> None:
            self._base = base_agent
            self.llm = llm_override or base_agent.llm
            self._tools = base_agent._tools

    scout_agent = _TierAgent(agent, scout_llm)
    verifier_agent = _TierAgent(agent, verifier_llm)
    closer_agent = _TierAgent(agent, closer_llm)

    # ── 1) COORDINATOR (Peer 0): Mission split + Rubric checklist ────────────
    await _emit(on_event, {"type": "stage", "stage": "decompose", "status": "start"})
    worker_count = max(1, k_peers)
    if use_global_law:
        coord_sys = (
            "You are Peer 0 (Research Coordinator) leading a multi-agent legal research team "
            "backed by Lexifina Global Law (exact point-in-time statutes & case law across 213 countries) "
            "and keyless web search. Produce:\n"
            f"1) Exactly {worker_count} distinct parallel peer missions (covering: primary statutory text, "
            "amendment/point-in-time history, controlling case law / exceptions, and agency guidance / synthesis).\n"
            "2) A strict rubric checklist of 4-8 mandatory elements the final answer MUST prove to pass.\n"
            'Return ONLY JSON: {"missions": [{"role": "statute_hunter|history_auditor|caselaw_analyst|guidance_scout", '
            '"mission": "...", "law_queries": ["short provision/statute query"]}], '
            '"rubric": ["mandatory element 1", ...]}'
        )
    else:
        coord_sys = (
            "You are Peer 0 (Research Coordinator) leading a parallel multi-agent research team. "
            f"Produce {worker_count} independent, non-overlapping investigative peer missions and a "
            "rubric checklist of 4-6 mandatory facts the final answer must prove.\n"
            'Return ONLY JSON: {"missions": [{"role": "scout|verifier|analyst|critic", '
            '"mission": "...", "law_queries": []}], "rubric": ["element 1", ...]}'
        )
    coord_user = question
    if jurisdiction:
        coord_user += f"\nJurisdiction focus: {jurisdiction}"
    if date:
        coord_user += f"\nTarget in-force date: {date}"

    raw_plan = await _llm(agent, coord_sys, coord_user, effort=2)
    plan = _loads_loose(raw_plan)
    missions: list[dict[str, Any]] = []
    if isinstance(plan, dict) and isinstance(plan.get("missions"), list):
        for m in plan["missions"]:
            if isinstance(m, dict) and str(m.get("mission") or "").strip():
                missions.append({
                    "role": str(m.get("role") or "researcher").strip(),
                    "mission": str(m["mission"]).strip(),
                    "law_queries": [str(q).strip() for q in (m.get("law_queries") or []) if str(q).strip()],
                })
        if isinstance(plan.get("rubric"), list):
            board.rubric = [str(r).strip() for r in plan["rubric"] if str(r).strip()][:10]

    if not missions:
        default_roles = (
            [("statute_hunter", question), ("history_auditor", f"amendment history and effective dates: {question}"),
             ("caselaw_analyst", f"controlling case law and exceptions: {question}"), ("guidance_scout", f"regulatory guidance: {question}")]
            if use_global_law else [("analyst", question)]
        )
        missions = [
            {"role": r, "mission": m, "law_queries": [question] if use_global_law else []}
            for r, m in default_roles[:worker_count]
        ]
    missions = missions[:worker_count]
    if not board.rubric:
        board.rubric = [f"Directly answer: {question}", "Cite verified primary sources verbatim"]

    post = board.post(
        "peer_0", "plan",
        f"Assigned {len(missions)} peer(s) ({mode_label} mode) with {len(board.rubric)} rubric item(s).",
        meta={"missions": [m["mission"] for m in missions], "rubric": board.rubric},
    )
    await _emit(on_event, {"type": "peer_board", **post.to_dict()})
    await _emit(on_event, {
        "type": "stage", "stage": "decompose", "status": "done",
        "subquestions": [m["mission"] for m in missions],
        "rubric": board.rubric,
    })

    # ── 2) PARALLEL PEER WORKERS ─────────────────────────────────────────────
    sem = asyncio.Semaphore(min(4, len(missions)))
    per_peer_urls = max(1, min(3, max_sources // max(1, len(missions))))
    batches = await asyncio.gather(
        *[
            _run_peer_worker(
                scout_agent, session,
                peer_idx=idx + 1,
                peer_total=len(missions),
                role=m["role"],
                mission=m["mission"],
                law_queries=m["law_queries"],
                use_global_law=use_global_law,
                jurisdiction=jurisdiction,
                date=date,
                board=board,
                sem=sem,
                on_event=on_event,
                max_urls=per_peer_urls,
            )
            for idx, m in enumerate(missions)
        ],
        return_exceptions=True,
    )
    findings: list[dict[str, Any]] = []
    for batch in batches:
        if isinstance(batch, Exception):
            logger.debug("peer worker failed: %s", batch)
            continue
        findings.extend(batch)

    # ── 2a) ROUND-2 DETERMINISTIC STATUTORY CROSS-REFERENCE HOP ──────────────
    retrieved_laws = getattr(session, "_retrieved_laws", None) or []
    if use_global_law and retrieved_laws:
        xrefs = await _follow_statutory_crossrefs(
            session, retrieved_laws, board=board, on_event=on_event, max_hops=2,
        )
        for xr in xrefs:
            first_sig = " ".join(ln.strip() for ln in xr["text"].splitlines() if ln.strip())[:450]
            findings.append({
                "claim": f"Cross-reference {xr['path']} ({xr['term']}): {first_sig}",
                "source_url": xr["url"],
                "subq": question,
                "peer": "peer_0",
                "role": "crossref_follower",
            })

    # ── 2b) DETERMINISTIC GLOBAL LAW CITATION GATE ───────────────────────────
    if use_global_law and findings:
        await _run_citation_gate(
            session, findings, jurisdiction=jurisdiction, board=board, on_event=on_event,
        )

    # ── 3) ADVERSARIAL SOURCE & RUBRIC VERIFIER ──────────────────────────────
    await _emit(on_event, {"type": "stage", "stage": "verify", "status": "start", "count": len(findings)})
    verified: list[dict[str, Any]] = []
    dropped = 0
    if findings:
        def _excerpt(url: str) -> str:
            cache = session._page_cache
            for k in (url, url.rstrip("/"), url.split("#", 1)[0], url.split("#", 1)[0].rstrip("/")):
                t = cache.get(k)
                if t:
                    return t[:1400]
            return ""

        lines = []
        idx_map: dict[int, int] = {}
        auto_keep: list[dict[str, Any]] = []
        for fi, f in enumerate(findings):
            ex = _excerpt(f["source_url"])
            if not ex:
                auto_keep.append(f)
                continue
            li = len(lines)
            idx_map[li] = fi
            lines.append(
                f'[{li}] ({f.get("peer", "peer")}) CLAIM: {f["claim"]}\n'
                f'     SOURCE_URL: {f["source_url"]}\n'
                f"     SOURCE_TEXT: {ex}"
            )
        verdicts: dict[int, bool] = {}
        if lines:
            verify_sys = (
                "You are an adversarial legal & factual verifier. Try to REFUTE every claim "
                "using ONLY the quoted SOURCE_TEXT. Reject any claim that invents section numbers, "
                "misstates dates/effective windows, or goes beyond the source text. "
                'Return ONLY JSON: [{"index": <int>, "supported": <bool>, "reason": "..."}].'
            )
            parsed_v = _loads_loose(await _llm(verifier_agent, verify_sys, "\n\n".join(lines)[:16000], effort=2))
            if isinstance(parsed_v, list):
                for v in parsed_v:
                    if isinstance(v, dict) and "index" in v:
                        try:
                            verdicts[int(v["index"])] = bool(v.get("supported", True))
                        except Exception:
                            continue
        verified.extend(auto_keep)
        for li, fi in idx_map.items():
            if verdicts.get(li, True) if verdicts else True:
                verified.append(findings[fi])
            else:
                dropped += 1

    v_post = board.post(
        "peer_0", "verify",
        f"Adversarial verifier kept {len(verified)}/{len(findings)} claims ({dropped} refuted).",
    )
    await _emit(on_event, {"type": "peer_board", **v_post.to_dict()})
    await _emit(on_event, {
        "type": "stage", "stage": "verify", "status": "done",
        "supported": len(verified), "dropped": dropped,
    })

    # ── 4) SYNTHESIZE (Peer 0, rubric-complete & citation-pinned) ────────────
    _record_findings(session, verified)
    await _emit(on_event, {"type": "stage", "stage": "synthesize", "status": "start", "findings": len(verified)})

    block_lines: list[str] = []
    for f in verified:
        cite_n = session.cite("", f["source_url"]) if f.get("source_url") else 0
        tag = f"[{cite_n}]" if cite_n else "-"
        block_lines.append(f"{tag} ({f.get('peer', 'peer')}/{f.get('role', '')}) {f['claim']}")
    findings_block = "\n".join(block_lines) if block_lines else "(no verified findings)"
    rubric_block = "\n".join(f"- {r}" for r in board.rubric)
    audit_note = ""
    if board.citation_audit.get("checked"):
        audit_note = (
            "\n\nDeterministic Global Law Citation Audit:\n"
            + (board.citation_audit.get("summary") or "(checked)")[:1000]
        )

    style_instructions = {
        "legal_memo": (
            "Format as an authoritative legal research memorandum: Issue Presented, "
            "Short Answer, Governing Statutory & Regulatory Text (with exact sections "
            "and in-force dates), Amendment / Legislative History, Controlling Authorities "
            "& Exceptions, and Application / Conclusion."
        ),
        "brief": (
            "Format as an executive decision brief: Bottom Line Up Front, Key Verified "
            "Findings, Evidence & Trade-offs Table, Open Risks / Gaps, and Recommended Next Steps."
        ),
        "essay": (
            "Format as a cohesive, deeply researched long-form essay with clear section "
            "headings, crisp analytical prose, and inline [n] citations on every factual claim."
        ),
    }.get(style, "Format as a clear, structured research report addressing every rubric item.")

    synth_sys = (
        "You are Peer 0 (Fusion Research & Writing Architect) synthesizing your team's "
        f"verified findings into publication-grade prose. {style_instructions} "
        "Address EVERY item in the Rubric Checklist explicitly. "
        "Use inline [n] citations matching the exact numbers below — never renumber them and "
        "never invent citations, statutes, dates, or holdings. State gaps or jurisdictional "
        "limits plainly if primary text was unavailable."
    )
    primary_excerpts: list[str] = []
    for i, s in enumerate(getattr(session, "sources", []) or [], 1):
        if s.get("tier") == "primary_law":
            u = s.get("url", "")
            body = (session._page_cache.get(u) or session._page_cache.get(u.rstrip("/")) or "").strip()
            if body:
                primary_excerpts.append(f"[{i}] {s.get('title', u)}\n{body[:3800]}")
    primary_block = (
        "\n\nVerbatim Primary Law Texts & Diffs (authoritative — quote exact dates, Public Laws, and amounts):\n"
        + "\n\n---\n\n".join(primary_excerpts[:3])
        if primary_excerpts else ""
    )
    synth_user = (
        f"Question: {question}\n\n"
        f"Rubric Checklist:\n{rubric_block}\n\n"
        f"Verified Peer Findings (cite as [n]):\n{findings_block}"
        f"{primary_block}"
        f"{audit_note}\n\n"
        "Write the complete, structured answer now."
    )

    from adk.llm.base import Message

    answer = ""
    try:
        async for chunk in agent.llm.chat_stream(
            [Message(role="system", content=synth_sys), Message(role="user", content=synth_user)],
            effort=2,
        ):
            piece = getattr(chunk, "content", "") or ""
            if piece:
                answer += piece
                await _emit(on_event, {"type": "token", "text": piece})
    except Exception as exc:  # noqa: BLE001
        logger.debug("peer_mode synth stream failed: %s", exc)

    if not answer.strip():
        answer = await _llm(agent, synth_sys, synth_user, effort=2)
        if answer:
            await _emit(on_event, {"type": "token", "text": answer})

    # Surgical Writing Closer (Fusion balanced/max): fires only if Ignis refuted
    # claims, open gaps remain, or preset == "max". Never invents new citations.
    stages = ["decompose", "peer", "citation_gate", "verify", "synthesize"]
    needs_closer = (
        bool(answer.strip())
        and (preset == "max" or (preset == "balanced" and (dropped > 0 or bool(board.open_gaps))))
    )
    if needs_closer:
        await _emit(on_event, {"type": "stage", "stage": "closer", "status": "start", "preset": preset})
        closer_sys = (
            "You are the Fusion Editorial & Rubric Closer. Audit the draft against the "
            "Rubric Checklist and Verified Peer Findings. Tighten prose, ensure every "
            "rubric item is explicitly answered (or its evidentiary gap explicitly stated), "
            "and preserve all [n] citation numbers verbatim without introducing unsupported claims."
        )
        closer_user = (
            f"Question: {question}\n\nRubric:\n{rubric_block}\n\n"
            f"Verified findings:\n{findings_block}\n\nDraft:\n{answer}\n\n"
            "Return the polished final document."
        )
        polished = await _llm(closer_agent, closer_sys, closer_user, effort=2)
        if polished.strip():
            answer = polished.strip()
            c_post = board.post("closer", "synth", f"Fusion closer ({preset}) refined final draft ({len(answer)} chars).")
            await _emit(on_event, {"type": "peer_board", **c_post.to_dict()})
            stages.append("closer")
        await _emit(on_event, {"type": "stage", "stage": "closer", "status": "done"})

    if use_global_law and primary_excerpts:
        raw_primaries = [
            session._page_cache.get(s.get("url", ""), "")
            for s in (getattr(session, "sources", []) or [])
            if s.get("tier") == "primary_law"
        ]
        answer = _repair_quantized_numerals(answer, [t for t in raw_primaries if t])

    s_post = board.post("peer_0", "synth", f"Final synthesis complete ({len(answer)} chars).")
    await _emit(on_event, {"type": "peer_board", **s_post.to_dict()})
    await _emit(on_event, {"type": "stage", "stage": "synthesize", "status": "done"})

    return answer.strip(), stages


__all__ = ["BoardPost", "PeerBoard", "run_peer_research"]
