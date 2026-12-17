"""Unit tests for awresearch Lexifina Global Law client and Fusion Multi-Peer harness."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Ensure local awresearch package is importable even outside editable venv
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from awresearch import global_law
from awresearch.peer_mode import PeerBoard, run_peer_research


def test_legal_signal_detection_and_url():
    assert global_law.looks_legal_question("What changed in 11 U.S.C. § 1182 between 2022-05-01 and 2022-07-01?")
    assert global_law.looks_legal_question("Does § 823 Abs. 1 BGB cover pure economic loss?")
    assert not global_law.looks_legal_question("Compare the Voyager 1 and Voyager 2 launch dates.")
    url = global_law.canonical_law_url("united-states/federal/usc/title-11/1182.md", "2022-05-01")
    assert "global-law.lexifina.com/v1/read_law" in url
    assert "date=2022-05-01" in url


def test_extract_paths_from_result():
    sample = {
        "ok": True,
        "text": "united-states/federal/usc/title-11/1182.md  11 U.S.C. § 1182\n"
                "united-states/federal/usc/title-8/1182.md   8 U.S.C. § 1182",
        "structured": {"matches": [{"path": "united-states/federal/usc/title-11/1182.md"}]},
    }
    paths = global_law.extract_paths_from_result(sample)
    assert paths == [
        "united-states/federal/usc/title-11/1182.md",
        "united-states/federal/usc/title-8/1182.md",
    ]


def test_unknown_global_law_tool_fails_closed():
    res = global_law.call_tool_sync("not_a_real_tool", {})
    assert res["ok"] is False
    assert "unknown global-law tool" in res["error"]


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def chat(self, messages, effort=2):
        sys_p = messages[0].content
        usr_p = messages[1].content
        self.calls.append((sys_p[:60], usr_p[:60]))
        if "Research Coordinator" in sys_p:
            body = json.dumps({
                "missions": [
                    {"role": "statute_hunter", "mission": "Check 11 U.S.C. 1182 text", "law_queries": ["11 U.S.C. 1182"]},
                    {"role": "history_auditor", "mission": "Check 11 U.S.C. 1182 amendments 2022-05-01 to 2022-07-01", "law_queries": ["11 U.S.C. 1182"]},
                ],
                "rubric": [
                    "State exact debt limit under 11 U.S.C. § 1182 on 2022-05-01",
                    "Identify Public Law 117-151 amendment effective 2022-06-21",
                ],
            })
        elif "multi-agent research team" in sys_p:
            body = json.dumps({
                "findings": [
                    {
                        "claim": "11 U.S.C. § 1182(1)(A) sets the Subchapter V debt limit at $7,500,000 under Public Law 117-151.",
                        "source_url": "https://global-law.lexifina.com/v1/read_law?path=united-states%2Ffederal%2Fusc%2Ftitle-11%2F1182.md",
                    },
                    {
                        "claim": "Fabricated claim unsupported by text.",
                        "source_url": "https://global-law.lexifina.com/v1/read_law?path=united-states%2Ffederal%2Fusc%2Ftitle-11%2F1182.md",
                    },
                ],
                "open_leads": ["Check sunset date under Public Law 117-151"],
            })
        elif "adversarial legal & factual verifier" in sys_p:
            body = json.dumps([
                {"index": 0, "supported": True, "reason": "Explicitly stated in statute text."},
                {"index": 1, "supported": False, "reason": "Not present in primary text."},
            ])
        elif "Editorial & Rubric Closer" in sys_p:
            body = "## Legal Memorandum (Polished)\n\nUnder 11 U.S.C. § 1182 [1], the Subchapter V debt limit was restored to $7,500,000 by Pub. L. 117-151."
        else:
            body = "## Legal Memorandum\n\nUnder 11 U.S.C. § 1182 [1], the Subchapter V debt limit is $7,500,000."
        return SimpleNamespace(content=body)

    async def chat_stream(self, messages, effort=2):
        resp = await self.chat(messages, effort=effort)
        yield SimpleNamespace(content=resp.content)


class _FakeTools:
    async def execute(self, name: str, args: dict):
        if name == "web_search":
            return json.dumps({"results": []})
        if name == "fetch_many":
            return json.dumps({"pages": []})
        if name == "save_finding":
            return json.dumps({"saved": True})
        return json.dumps({})


class _FakeSession:
    def __init__(self) -> None:
        self._page_cache: dict[str, str] = {}
        self.sources: list[dict] = []
        self.findings: list[dict] = []
        self.ledger = SimpleNamespace(note_page_read=lambda u, n: None)

    def cite(self, title: str, url: str) -> int:
        for i, s in enumerate(self.sources):
            if s["url"] == url:
                return i + 1
        self.sources.append({"title": title, "url": url})
        return len(self.sources)


def test_run_peer_research_with_mocked_global_law_and_closer(monkeypatch):
    async def fake_call_tool(name: str, arguments=None, **_kw):
        path = "united-states/federal/usc/title-11/1182.md"
        url = global_law.canonical_law_url(path)
        if name == "resolve_citations":
            return {"ok": True, "tool": name, "text": f"{path} -> 11 U.S.C. § 1182", "structured": {"matches": [{"path": path}]}, "url": url}
        if name == "read_law":
            return {
                "ok": True,
                "tool": name,
                "text": "11 U.S.C. § 1182(1)(A): debtor with noncontingent liquidated debts not more than $7,500,000 (Pub. L. 117-151).",
                "structured": {},
                "url": url,
            }
        if name in ("compare_dates", "provision_history"):
            return {"ok": True, "tool": name, "text": "2022-06-21 Pub. L. 117-151 restored $7,500,000 limit.", "structured": {}, "url": url}
        return {"ok": True, "tool": name, "text": "", "structured": {}, "url": url}

    monkeypatch.setattr(global_law, "call_tool", fake_call_tool)
    llm = _FakeLLM()
    agent = SimpleNamespace(llm=llm, _tools=_FakeTools())
    session = _FakeSession()
    events: list[dict] = []

    answer, stages = asyncio.run(
        run_peer_research(
            agent,
            session,
            "What changed in 11 U.S.C. § 1182 between 2022-05-01 and 2022-07-01?",
            on_event=events.append,
            peers=2,
            legal_mode=True,
            jurisdiction="united-states",
            fusion_preset="balanced",
            writing_style="legal_memo",
        )
    )

    assert "11 U.S.C. § 1182" in answer
    assert "Polished" in answer
    assert "closer" in stages
    assert "citation_gate" in stages
    assert isinstance(session.peer_board, PeerBoard)
    assert session.peer_board.citation_audit["checked"] is True
    assert len(session.findings) >= 1
    assert any(e.get("type") == "peer_board" for e in events)
