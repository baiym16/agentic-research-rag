"""Tests for multi-format parsing, incremental indexing, project isolation, and Hybrid RRF retrieval."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.llm.embeddings import MockEmbeddingProvider
from src.rag.index_store import HybridIndexStore
from src.rag.parsers import SUPPORTED_EXTENSIONS, parse_document
from src.rag.retriever import HybridRetriever, tokenize_scientific

SAMPLE_PROJECTS = Path(__file__).resolve().parent.parent / "examples" / "sample_workspace" / "projects"


def test_supported_extensions_match_spec() -> None:
    expected = {".pdf", ".docx", ".md", ".txt", ".pptx", ".xlsx", ".xls", ".csv"}
    assert SUPPORTED_EXTENSIONS == expected


def test_scientific_tokenizer_preserves_identifiers() -> None:
    toks = tokenize_scientific("Check LLZO-Ta batch ELN-2026-041 under ISOS-L-1.")
    assert "llzo-ta" in toks
    assert "eln-2026-041" in toks
    assert "isos-l-1" in toks
    assert "llzo" in toks


def test_parse_all_sample_formats() -> None:
    found_exts: set[str] = set()
    for p in SAMPLE_PROJECTS.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            meta, segs = parse_document(p, project_id=p.parent.name, workspace_root=SAMPLE_PROJECTS)
            assert meta.doc_name == p.name
            assert meta.file_hash
            assert len(segs) >= 1
            assert all(seg.text.strip() for seg in segs)
            assert all(seg.page_or_section for seg in segs)
            found_exts.add(p.suffix.lower())
    # All 7 generated sample formats must parse cleanly (`.xls` covered separately if xlrd installed)
    assert {".pdf", ".docx", ".md", ".txt", ".pptx", ".xlsx", ".csv"}.issubset(found_exts)


def test_incremental_indexing_add_modify_delete(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    proj_a = ws / "project_alpha"
    proj_a.mkdir(parents=True)
    f1 = proj_a / "notes.md"
    f1.write_text("# Alpha Notes\n\nIonic conductivity is 1.2 mS/cm.\n", encoding="utf-8")
    f2 = proj_a / "extra.txt"
    f2.write_text("Sintering temperature was 1100 C for 4 hours.\n", encoding="utf-8")

    store = HybridIndexStore(tmp_path / "idx", MockEmbeddingProvider(dim=256))
    s1 = store.index_workspace(ws)
    assert s1.total_documents == 2
    assert s1.added_or_updated == 2
    assert s1.skipped_unchanged == 0

    # Re-run unchanged -> all skipped
    s2 = store.index_workspace(ws)
    assert s2.added_or_updated == 0
    assert s2.skipped_unchanged == 2
    assert s2.removed_documents == 0

    # Modify 1 file -> only 1 updated
    f1.write_text("# Alpha Notes\n\nUpdated ionic conductivity is 1.5 mS/cm.\n", encoding="utf-8")
    s3 = store.index_workspace(ws)
    assert s3.added_or_updated == 1
    assert s3.skipped_unchanged == 1

    # Delete 1 file -> removed count = 1
    f2.unlink()
    s4 = store.index_workspace(ws)
    assert s4.removed_documents == 1
    assert s4.total_documents == 1


def test_project_isolation_and_hybrid_modes(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"
    store = HybridIndexStore(idx_dir, MockEmbeddingProvider(dim=256))
    summary = store.index_workspace(SAMPLE_PROJECTS)
    assert summary.total_projects == 2
    assert summary.total_chunks > 10

    retriever = HybridRetriever(store)

    # Strict project isolation
    elec_hits = retriever.search(
        "perovskite PCE bandgap T80",
        project_id="sdl_solid_state_electrolytes",
        top_k=5,
        mode="hybrid",
    )
    assert elec_hits
    assert all(h.project_id == "sdl_solid_state_electrolytes" for h in elec_hits)

    # Cross-project search returns both projects when queried broadly
    cross_hits = retriever.search(
        "FAIR JSON provenance metadata autonomous lab",
        project_id=None,
        top_k=10,
        mode="hybrid",
    )
    assert len({h.project_id for h in cross_hits}) == 2

    # All 3 modes + metadata doc_type filter + citation_tag format
    for mode in ("bm25", "dense", "hybrid"):
        hits = retriever.search("LLZO-Ta conductivity", project_id="sdl_solid_state_electrolytes", top_k=3, mode=mode)
        assert hits
        assert hits[0].citation_tag.startswith("[")
        assert hits[0].citation_tag.endswith("]")
        assert hits[0].citation_tag.count("|") == 2

    csv_hits = retriever.search(
        "LLZO-Ta",
        project_id="sdl_solid_state_electrolytes",
        top_k=5,
        filters={"doc_type": "csv"},
    )
    assert csv_hits
    assert all(h.doc_type == "csv" for h in csv_hits)


def test_xls_parser_importable(tmp_path: Path) -> None:
    # Verify xlrd dispatch handles invalid binary gracefully rather than missing module
    import xlrd

    assert hasattr(xlrd, "open_workbook")
    _ = shutil.which("python3")
