"""Tests for FastMCP server tool registration and all 6 core service tools."""

from __future__ import annotations

import asyncio
from pathlib import Path

from mcp_server.server import ResearchMCPService, create_mcp_server
from src.config import get_settings


def _make_service(tmp_path: Path) -> ResearchMCPService:
    settings = get_settings(
        workspace_data_dir="",
        index_dir=str(tmp_path / "idx"),
        memory_db_path=str(tmp_path / "mem.sqlite3"),
        llm_provider="mock",
        embedding_provider="mock",
        arxiv_offline_mode=True,
    )
    svc = ResearchMCPService(settings=settings)
    svc.ensure_indexed()
    return svc


def test_fastmcp_registers_all_six_tools(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    server = create_mcp_server(svc)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    expected = {
        "list_projects",
        "search_project_rag",
        "query_memory",
        "upsert_memory",
        "search_arxiv",
        "verify_citation",
    }
    assert names == expected


def test_mcp_service_tools_end_to_end(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    projects = svc.list_projects()
    assert len(projects) == 2

    rag_hits = svc.search_project_rag(
        query="LLZO-Ta ionic conductivity",
        project_id="sdl_solid_state_electrolytes",
        top_k=3,
    )
    assert rag_hits
    assert rag_hits[0]["citation_tag"]

    up = svc.upsert_memory(
        {
            "project_id": "sdl_solid_state_electrolytes",
            "entity": "LLZO-Ta",
            "metric_or_topic": "ionic conductivity",
            "value": "1.18 mS/cm",
            "claim": "ELN-2026-041 measured 1.18 mS/cm.",
            "sources": ["ELN-2026-041"],
        }
    )
    assert up["action"] == "inserted"

    mem = svc.query_memory(query="LLZO-Ta", project_id="sdl_solid_state_electrolytes")
    assert len(mem) == 1

    papers = svc.search_arxiv("LLZO garnet solid-state electrolyte", max_results=2)
    assert len(papers) == 2
    assert papers[0]["source"] == "arxiv_offline_stub"

    ver_ok = svc.verify_citation("2601.08412")
    assert ver_ok["exists"] is True
    assert ver_ok["source"] == "offline_corpus"

    ver_missing = svc.verify_citation("Completely Nonexistent Paper XYZ 9999")
    assert ver_missing["exists"] is False
