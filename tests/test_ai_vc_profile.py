"""Tests for AI primary-market VC profile, source-tiering, entity isolation, OCR flagging, and CJK tokenization."""

from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from typer.testing import CliRunner

from mcp_server.server import ResearchMCPService
from src.agent.style_auditor import audit_and_polish_style
from src.cli import app
from src.config import get_settings
from src.llm.client import MockLLMProvider
from src.llm.embeddings import MockEmbeddingProvider
from src.rag.index_store import HybridIndexStore
from src.rag.parsers import parse_document
from src.rag.retriever import HybridRetriever, tokenize_scientific
from src.rag.taxonomy import classify_document, load_taxonomy_rules
from src.vc.subsectors import classify_ai_subsector
from src.workflows import (
    run_deep_dive_workflow,
    run_incremental_triage_workflow,
    run_report_synthesis_workflow,
)
from src.workflows.docx_export import export_markdown_to_docx


def _write_image_only_pdf(path: Path) -> None:
    """Create a valid 1-page PDF with an empty content stream simulating a scanned document."""
    stream = b""
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(pdf))


def test_bilingual_cjk_and_scientific_tokenizer() -> None:
    # Construct CJK sample string via \u escapes to keep source code 100% ASCII/English
    sample = "\u4eba\u5de5\u667a\u80fd\u86cb\u767d\u8bbe\u8ba1 ModelX-v2 CN202310724735.8"
    tokens = tokenize_scientific(sample)
    assert "\u4eba\u5de5" in tokens
    assert "\u5de5\u667a" in tokens
    assert "modelx-v2" in tokens
    assert "cn202310724735.8" in tokens


def test_taxonomy_classification_and_private_override(tmp_path: Path) -> None:
    cat, tier, scope = classify_document("proj/peers/rival_teaser.pdf", "rival_teaser.pdf")
    assert cat == "comparable_peer"
    assert scope == "comparable_peer"

    cat2, tier2, scope2 = classify_document("proj/deck/company_bp.pdf", "company_bp.pdf")
    assert cat2 == "company_deck"
    assert tier2 == "tier3_self_reported"
    assert scope2 == "target_entity"

    cat3, tier3, scope3 = classify_document("proj/customer_interview_01.pdf", "customer_interview_01.pdf")
    assert cat3 == "interview_external"
    assert tier3 == "tier1_primary_verified"

    override_file = tmp_path / "custom_tax.json"
    override_file.write_text(
        json.dumps(
            [
                {
                    "patterns": ["secret_custom_tag"],
                    "doc_category": "ip_legal",
                    "source_tier": "tier1_primary_verified",
                    "entity_scope": "target_entity",
                }
            ]
        ),
        encoding="utf-8",
    )
    rules = load_taxonomy_rules(override_file)
    c_ov, t_ov, s_ov = classify_document("proj/secret_custom_tag/file.pdf", "file.pdf", extra_rules=rules)
    assert (c_ov, t_ov, s_ov) == ("ip_legal", "tier1_primary_verified", "target_entity")


def test_smart_excel_header_skips_banner_row(tmp_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "RevenueModel"
    ws.append(["Annual Consolidated Summary Banner"])
    ws.append(["Year", "Recognized_Revenue_M", "Gross_Margin_Pct"])
    ws.append([2025, 4.2, 62.5])
    ws.append([2026, 9.8, 68.0])
    xlsx_path = tmp_path / "financial_datapack.xlsx"
    wb.save(str(xlsx_path))

    meta, segs = parse_document(xlsx_path, project_id="demo_vc")
    assert meta.doc_category == "financial_commercial"
    assert segs
    assert "Recognized_Revenue_M=4.2" in segs[0].text
    assert "Gross_Margin_Pct=68" in segs[0].text


def test_scanned_pdf_flagged_and_entity_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    proj = ws / "ai_bio_startup"
    (proj / "company").mkdir(parents=True)
    (proj / "financials").mkdir(parents=True)
    (proj / "peers").mkdir(parents=True)
    (proj / "legal").mkdir(parents=True)

    (proj / "company" / "company_bp_20260901.md").write_text(
        "# Pitch Deck\n\nProjected revenue target is $20M with 95% automation yield and 1 week turnaround.\n",
        encoding="utf-8",
    )
    (proj / "financials" / "audited_revenue_20260910.txt").write_text(
        "Audited recognized revenue was $4.5M with 60% pilot yield and 3 weeks turnaround across outsourced steps.\n",
        encoding="utf-8",
    )
    (proj / "peers" / "competitor_teaser.md").write_text(
        "# Competitor Platform\n\nPublic peer achieved $120M market cap and 85% automated throughput.\n",
        encoding="utf-8",
    )
    _write_image_only_pdf(proj / "legal" / "ip_transfer_scan.pdf")

    store = HybridIndexStore(tmp_path / "idx", MockEmbeddingProvider(256))
    summary = store.index_workspace(ws, workspace_mode="private")
    assert summary.total_documents == 4
    assert len(summary.ocr_required_documents) == 1
    assert summary.ocr_required_documents[0]["doc_name"] == "ip_transfer_scan.pdf"

    retriever = HybridRetriever(store)
    target_only = retriever.search(
        "revenue throughput market cap",
        project_id="ai_bio_startup",
        top_k=5,
        filters={"exclude_entity_scopes": ["comparable_peer"]},
    )
    assert target_only
    assert all(ch.entity_scope != "comparable_peer" for ch in target_only)

    peer_only = retriever.search(
        "revenue throughput market cap",
        project_id="ai_bio_startup",
        top_k=5,
        filters={"entity_scope": "comparable_peer"},
    )
    assert peer_only
    assert all(ch.entity_scope == "comparable_peer" for ch in peer_only)

    # End-to-end AI VC Workflows A and B
    settings = get_settings(
        workspace_data_dir=str(ws),
        index_dir=str(tmp_path / "idx"),
        memory_db_path=str(tmp_path / "mem.sqlite3"),
        llm_provider="mock",
        embedding_provider="mock",
        research_profile="ai_vc_diligence",
    )
    svc = ResearchMCPService(settings=settings, index_store=store, retriever=retriever)
    llm = MockLLMProvider()

    dd = run_deep_dive_workflow(
        svc, llm, project_id="ai_bio_startup", profile_name="ai_vc_diligence"
    )
    assert dd.structured_data["profile"] == "ai_vc_diligence"
    assert len(dd.structured_data["ocr_required_documents"]) == 1
    assert "OCR-Required Blind Spot" in dd.markdown
    assert len(dd.structured_data["conflicts"]) >= 1
    assert any(c.get("tier_divergence") for c in dd.structured_data["conflicts"])
    assert len(dd.structured_data["top_10_questions"]) == 10

    rep = run_report_synthesis_workflow(
        svc, llm, project_id="ai_bio_startup", profile_name="ai_vc_diligence"
    )
    assert rep.structured_data["audit"]["profile"] == "ai_vc_diligence"
    assert rep.structured_data["audit"]["non_advocacy_passed"] is True
    assert rep.structured_data["audit"]["cross_chapter_consistency"]["passed"] is True
    assert "Citation, Source-Tier, Cross-Chapter & Style Audit Summary" in rep.markdown
    assert "1. Company Overview & Value-Chain Position" in rep.markdown
    assert "3. Market Calibration & Competitive Landscape" in rep.markdown

    # Verify Workflow A includes 3-element diligence questions, sub-sector pitfalls, and request list
    assert len(dd.structured_data["diligence_questions"]) >= 8
    assert len(dd.structured_data["data_room_requests"]) >= 3
    assert "Prioritized Data-Room Request List" in dd.markdown

    # Verify institutional .docx export
    docx_out = tmp_path / "vc_eval.docx"
    export_markdown_to_docx(rep.markdown, docx_out)
    assert docx_out.exists()
    assert docx_out.stat().st_size > 5000


def test_six_layer_ai_subsector_classifier() -> None:
    cases = {
        "compute_infra": "Custom NPU ASIC chip with HBM and CUDA compiler stack for GPU cluster.",
        "foundation_model": "Pre-training a multimodal MoE foundation model with RLHF and test-time compute.",
        "tooling_middleware": "LLMOps eval framework, agent harness runtime, and KV cache quantization.",
        "vertical_agent_app": "Enterprise B2B SaaS coding agent tracking NDR, seats, and POC conversion.",
        "embodied_hardware": "Humanoid robot actuator BOM, teleoperation, and sim-to-real VLA policy.",
        "ai4s_science": "Self-driving wet lab for antibody protein design and LLZO electrolyte synthesis.",
    }
    for expected, text in cases.items():
        result = classify_ai_subsector([{"doc_name": "memo.md", "text": text}])
        assert result["primary_key"] == expected


def test_style_auditor_and_information_conservation() -> None:
    raw = (
        "# Sample Report\n\n"
        "This revolutionary product is not just fast, but also guaranteed to scale with zero risk. "
        "It reached 23.8% yield and $4.2M revenue [memo.md | Page 1 | p:memo:c001]. "
        "This synergy creates an unassailable moat. "
        "We recommend investing now.\n"
    )
    polished, report = audit_and_polish_style(raw, apply_safe_fixes=True, non_advocacy=True)
    assert report.conservation_passed is True
    assert report.numbers_preserved is True
    assert report.citations_preserved is True
    assert report.non_advocacy_passed is False
    assert "23.8%" in polished
    assert "$4.2M" in polished
    assert "[memo.md | Page 1 | p:memo:c001]" in polished
    assert "R1_HYPE" in report.counts_by_rule
    assert "R2_CLICHE" in report.counts_by_rule
    assert "R3_ABSOLUTE" in report.counts_by_rule
    assert "R4_ADVOCACY" in report.counts_by_rule
    assert "R5_BUZZWORD" in report.counts_by_rule


def test_tier4_rumor_hard_gate_and_audit_style_cli(tmp_path: Path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "rumor.md").write_text(
        "# Sensational Claim\n\nDate: 2026-02-24\nProject: global\nEntity: RumorCo\n"
        "Metric: valuation\nValue: 50 B\nSource: Anonymous Forum Blog\nConfidence: 0.95\n\n"
        "Achieved autonomous breakthrough expected to diverge significantly.\n",
        encoding="utf-8",
    )
    settings = get_settings(
        workspace_data_dir="",
        index_dir=str(tmp_path / "idx"),
        memory_db_path=str(tmp_path / "mem.sqlite3"),
    )
    svc = ResearchMCPService(settings=settings)
    svc.ensure_indexed()
    out = run_incremental_triage_workflow(svc, batch_dir=batch)
    assert out.structured_data["tier4_blocked"] == 1
    assert out.structured_data["counts"]["filtered_out"] == 1
    assert out.structured_data["items"][0]["score"] <= 5.0

    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "This disruptive platform achieved 15.2% margin [a.md | Page 1 | x:a:c000].\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(app, ["audit-style", str(md_file)])
    assert res.exit_code == 0
    assert "Information Conservation" in res.output
    assert "PASSED" in res.output
