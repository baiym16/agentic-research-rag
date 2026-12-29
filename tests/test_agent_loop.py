"""Tests for LangGraph closed-loop agent, Critic retries, Workflows A/B/C, and CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from mcp_server.server import ResearchMCPService
from src.agent.critic import evaluate_draft
from src.agent.graph import ResearchAgent
from src.cli import app
from src.config import get_settings
from src.llm.client import MockLLMProvider
from src.schemas import ResearchPlan
from src.workflows import (
    run_deep_dive_workflow,
    run_incremental_triage_workflow,
    run_report_synthesis_workflow,
)


def _setup(tmp_path: Path) -> tuple[ResearchMCPService, MockLLMProvider]:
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
    return svc, MockLLMProvider()


def test_critic_rejects_invalid_and_uncited_claims() -> None:
    evidence = [
        {
            "chunk_id": "proj:doc:c000",
            "doc_name": "doc.md",
            "page_or_section": "Section: Test",
            "text": "Measured ionic conductivity was 1.18 mS/cm.",
        }
    ]
    plan = ResearchPlan(objective="LLZO conductivity", sub_questions=["What is LLZO conductivity?"])
    bad_draft = (
        "- LLZO achieved 9.9 mS/cm. [fake.md | Page 1 | bogus:c999]\n"
        "- Uncited claim reported 5.0 mS/cm across devices."
    )
    verdict = evaluate_draft(bad_draft, evidence, plan, iteration=1)
    assert not verdict.passed
    assert verdict.valid_citation_rate == 0.0
    assert verdict.unsupported_claim_rate == 1.0


def test_agent_closed_loop_retries_and_improves(tmp_path: Path) -> None:
    svc, llm = _setup(tmp_path)
    agent = ResearchAgent(svc, llm, max_retries=2)
    state = agent.run(
        query="Compare LLZO-Ta ionic conductivity across lab synthesis and scaled characterization",
        project_id="sdl_solid_state_electrolytes",
        profile="scientific_sdl",
        top_k=4,
    )
    assert state["iteration"] >= 2
    assert state["first_pass_verdict"]["citation_coverage"] < state["critic_verdict"]["citation_coverage"]
    assert state["critic_verdict"]["passed"] is True
    assert state["episodic_run_id"]
    assert svc.memory_store.query_episodic_runs(query="LLZO-Ta")


def test_agent_respects_max_retries_zero(tmp_path: Path) -> None:
    svc, llm = _setup(tmp_path)
    agent = ResearchAgent(svc, llm, max_retries=0)
    state = agent.run(
        query="Compare LLZO-Ta ionic conductivity across lab synthesis and scaled characterization",
        project_id="sdl_solid_state_electrolytes",
        top_k=3,
    )
    assert state["iteration"] == 1
    assert state["max_retries_reached"] is True


def test_workflows_a_b_c_end_to_end(tmp_path: Path) -> None:
    svc, llm = _setup(tmp_path)

    # Workflow A: Deep-Dive & Contradiction Check
    res_a = run_deep_dive_workflow(
        svc, llm, project_id="sdl_solid_state_electrolytes", profile_name="scientific_sdl"
    )
    assert res_a.workflow == "deep_dive"
    assert len(res_a.structured_data["conflicts"]) >= 1
    assert len(res_a.structured_data["top_10_questions"]) == 10
    assert "Contradiction" in res_a.markdown

    # Workflow B: Structured Report Synthesis & Citation Audit
    res_b = run_report_synthesis_workflow(
        svc, llm, project_id="sdl_perovskite_photovoltaics", profile_name="scientific_sdl"
    )
    assert res_b.workflow == "report_synthesis"
    assert res_b.structured_data["audit"]["citation_integrity_rate"] == 1.0
    assert "Citation, Source-Tier, Cross-Chapter & Style Audit Summary" in res_b.markdown

    # Workflow C: Periodic Incremental Triage on Week-2 updates
    res_c = run_incremental_triage_workflow(svc)
    counts = res_c.structured_data["counts"]
    assert counts["inserted"] >= 2
    assert counts["deduplicated"] >= 1
    assert counts["conflict_flagged"] >= 1
    assert counts["filtered_out"] >= 1


def test_cli_index_and_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "mem.sqlite3"))
    monkeypatch.setenv("WORKSPACE_DATA_DIR", "")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")

    runner = CliRunner()
    res_idx = runner.invoke(app, ["index"])
    assert res_idx.exit_code == 0
    assert "Indexed workspace" in res_idx.output

    out_json = tmp_path / "fair.json"
    res_exp = runner.invoke(app, ["export-memory", "--output", str(out_json)])
    assert res_exp.exit_code == 0
    assert out_json.exists()
