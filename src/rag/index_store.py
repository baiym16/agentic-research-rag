"""Incremental BM25 + FAISS index store persisted locally."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.llm.embeddings import EmbeddingProvider
from src.rag.chunker import chunk_segments
from src.rag.parsers import SUPPORTED_EXTENSIONS, compute_file_hash, make_doc_id, parse_document
from src.rag.retriever import tokenize_scientific
from src.rag.taxonomy import classify_document
from src.schemas import DocumentMetadata, EvidenceChunk, IndexSummary

# Deterministic execution on Apple Silicon
if hasattr(faiss, "omp_set_num_threads"):
    faiss.omp_set_num_threads(1)


def _iter_workspace_files(workspace_dir: Path) -> list[tuple[str, Path]]:
    """Discover supported documents; top-level directories map to ``project_id``."""
    results: list[tuple[str, Path]] = []
    if not workspace_dir.exists():
        return results

    for entry in sorted(workspace_dir.iterdir()):
        if entry.name.startswith(".") or entry.name.startswith("~$"):
            continue
        if entry.is_dir():
            project_id = entry.name
            for file_path in sorted(entry.rglob("*")):
                if not file_path.is_file():
                    continue
                if any(part.startswith(".") or part.startswith("~$") for part in file_path.parts):
                    continue
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    results.append((project_id, file_path))
        elif entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            results.append(("default", entry))
    return results


class HybridIndexStore:
    """Manages incremental multi-project ingestion and BM25 + FAISS persistence."""

    def __init__(
        self,
        index_dir: Path,
        embedding_provider: EmbeddingProvider,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        extra_taxonomy_rules: list[dict[str, Any]] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_provider = embedding_provider
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.extra_taxonomy_rules = extra_taxonomy_rules or []

        self.manifest_path = self.index_dir / "manifest.json"
        self.chunks_path = self.index_dir / "chunks.json"
        self.faiss_path = self.index_dir / "faiss.index"
        self.bm25_path = self.index_dir / "bm25.pkl"

        self.manifest: dict[str, dict[str, Any]] = {}
        self.chunks: list[EvidenceChunk] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self.faiss_index: faiss.Index | None = None

        if self.chunks_path.exists() and self.manifest_path.exists():
            self.load()

    def index_workspace(
        self,
        workspace_dir: Path,
        force_rebuild: bool = False,
        workspace_mode: str = "public_sandbox",
    ) -> IndexSummary:
        """Incrementally index all supported files inside ``workspace_dir``."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        discovered = _iter_workspace_files(workspace_dir)

        old_manifest: dict[str, dict[str, Any]] = {} if force_rebuild else dict(self.manifest)
        chunks_by_rel: dict[str, list[EvidenceChunk]] = {}
        if not force_rebuild:
            for ch in self.chunks:
                rel = str(ch.metadata.get("relative_path", ""))
                chunks_by_rel.setdefault(rel, []).append(ch)

        new_manifest: dict[str, dict[str, Any]] = {}
        new_chunks: list[EvidenceChunk] = []
        added_or_updated = 0
        skipped_unchanged = 0
        seen_rels: set[str] = set()

        for project_id, file_path in discovered:
            try:
                rel_key = file_path.relative_to(workspace_dir).as_posix()
            except ValueError:
                rel_key = file_path.resolve().relative_to(workspace_dir.resolve()).as_posix()
            seen_rels.add(rel_key)
            stat = file_path.stat()
            prev = old_manifest.get(rel_key)

            # Fast skip if mtime matches or SHA-256 hash matches
            unchanged = False
            if prev is not None and rel_key in chunks_by_rel:
                if abs(prev.get("mtime", -1.0) - stat.st_mtime) < 1e-6 and prev.get("size_bytes") == stat.st_size:
                    unchanged = True
                else:
                    file_hash = compute_file_hash(file_path)
                    if prev.get("file_hash") == file_hash:
                        unchanged = True
                        prev = {**prev, "mtime": stat.st_mtime}

            if unchanged and prev is not None:
                new_manifest[rel_key] = prev
                new_chunks.extend(chunks_by_rel[rel_key])
                skipped_unchanged += 1
                continue

            try:
                meta, segments = parse_document(
                    file_path,
                    project_id=project_id,
                    workspace_root=workspace_dir,
                    extra_taxonomy_rules=self.extra_taxonomy_rules,
                )
            except Exception:
                doc_category, source_tier, entity_scope = classify_document(
                    relative_path=rel_key,
                    doc_name=file_path.name,
                    extra_rules=self.extra_taxonomy_rules,
                )
                meta = DocumentMetadata(
                    project_id=project_id,
                    doc_id=make_doc_id(project_id, rel_key),
                    doc_name=file_path.name,
                    relative_path=rel_key,
                    doc_type=file_path.suffix.lower().lstrip("."),
                    source_date="",
                    file_hash=compute_file_hash(file_path),
                    mtime=stat.st_mtime,
                    size_bytes=stat.st_size,
                    doc_category=doc_category,
                    source_tier=source_tier,  # type: ignore[arg-type]
                    entity_scope=entity_scope,  # type: ignore[arg-type]
                    extraction_status="error",
                )
                segments = []
            doc_chunks = chunk_segments(
                meta,
                segments,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            meta = meta.model_copy(update={"chunk_count": len(doc_chunks)})
            new_manifest[rel_key] = meta.model_dump()
            new_chunks.extend(doc_chunks)
            added_or_updated += 1

        removed_documents = len(set(old_manifest.keys()) - seen_rels)

        self.manifest = new_manifest
        self.chunks = new_chunks

        # Rebuild BM25 and FAISS only if changes occurred or index files are missing
        needs_write = (
            force_rebuild
            or added_or_updated > 0
            or removed_documents > 0
            or not self.faiss_path.exists()
            or not self.bm25_path.exists()
        )
        if needs_write:
            self._rebuild_indices()
            self.save()

        projects = self.list_projects()
        ocr_docs = self.list_ocr_required_documents()
        tier_breakdown = self.get_source_tier_breakdown()
        mode_literal = "private" if workspace_mode == "private" else "public_sandbox"
        return IndexSummary(
            workspace_mode=mode_literal,
            total_projects=len(projects),
            total_documents=len(self.manifest),
            added_or_updated=added_or_updated,
            skipped_unchanged=skipped_unchanged,
            removed_documents=removed_documents,
            total_chunks=len(self.chunks),
            ocr_required_documents=ocr_docs,
            source_tier_breakdown=tier_breakdown,
            projects=projects,
        )

    def _rebuild_indices(self) -> None:
        texts = [c.text for c in self.chunks]
        self.tokenized_corpus = [tokenize_scientific(t) for t in texts]
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

        dim = self.embedding_provider.dimension
        if texts:
            vectors = self.embedding_provider.embed_texts(texts)
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            dim = int(vectors.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)
            self.faiss_index = index
        else:
            self.faiss_index = faiss.IndexFlatIP(dim)

    def save(self) -> None:
        """Persist manifest, chunks, FAISS index, and BM25 corpus to ``index_dir``."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        self.chunks_path.write_text(
            json.dumps([c.model_dump() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(self.faiss_path))
        with self.bm25_path.open("wb") as fh:
            pickle.dump(
                {"tokenized_corpus": self.tokenized_corpus, "bm25": self.bm25},
                fh,
            )

    def load(self) -> None:
        """Load previously persisted indices from disk."""
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.chunks = [EvidenceChunk.model_validate(item) for item in raw_chunks]

        if self.faiss_path.exists():
            self.faiss_index = faiss.read_index(str(self.faiss_path))
        else:
            self.faiss_index = None

        if self.bm25_path.exists():
            with self.bm25_path.open("rb") as fh:
                payload = pickle.load(fh)
            self.tokenized_corpus = payload.get("tokenized_corpus", [])
            self.bm25 = payload.get("bm25")
        else:
            self.tokenized_corpus = []
            self.bm25 = None

    def list_projects(self) -> list[dict[str, Any]]:
        """Return project-level document counts, chunk counts, and file types."""
        by_project: dict[str, dict[str, Any]] = {}
        for meta_dict in self.manifest.values():
            meta = DocumentMetadata.model_validate(meta_dict)
            entry = by_project.setdefault(
                meta.project_id,
                {
                    "project_id": meta.project_id,
                    "doc_count": 0,
                    "chunk_count": 0,
                    "doc_types": set(),
                    "documents": [],
                },
            )
            entry["doc_count"] += 1
            entry["chunk_count"] += meta.chunk_count
            entry["doc_types"].add(meta.doc_type)
            entry["documents"].append(
                {
                    "doc_id": meta.doc_id,
                    "doc_name": meta.doc_name,
                    "relative_path": meta.relative_path,
                    "doc_type": meta.doc_type,
                    "source_date": meta.source_date,
                    "chunk_count": meta.chunk_count,
                    "doc_category": meta.doc_category,
                    "source_tier": meta.source_tier,
                    "entity_scope": meta.entity_scope,
                    "extraction_status": meta.extraction_status,
                    "page_count": meta.page_count,
                }
            )
        results: list[dict[str, Any]] = []
        for pid in sorted(by_project.keys()):
            item = by_project[pid]
            item["doc_types"] = sorted(item["doc_types"])
            item["documents"].sort(key=lambda d: d["doc_name"])
            item["ocr_required_count"] = sum(
                1 for d in item["documents"] if d["extraction_status"] == "ocr_required"
            )
            results.append(item)
        return results

    def list_ocr_required_documents(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """List documents requiring OCR/visual extraction (e.g., scanned legal or IP PDFs)."""
        flagged: list[dict[str, Any]] = []
        for meta_dict in self.manifest.values():
            meta = DocumentMetadata.model_validate(meta_dict)
            if project_id and meta.project_id != project_id:
                continue
            if meta.extraction_status == "ocr_required":
                flagged.append(
                    {
                        "project_id": meta.project_id,
                        "doc_name": meta.doc_name,
                        "relative_path": meta.relative_path,
                        "doc_category": meta.doc_category,
                        "page_count": meta.page_count,
                    }
                )
        return sorted(flagged, key=lambda d: (d["project_id"], d["doc_name"]))

    def get_source_tier_breakdown(self, project_id: str | None = None) -> dict[str, int]:
        """Count indexed documents grouped by evidence source tier."""
        counts: dict[str, int] = {}
        for meta_dict in self.manifest.values():
            meta = DocumentMetadata.model_validate(meta_dict)
            if project_id and meta.project_id != project_id:
                continue
            counts[meta.source_tier] = counts.get(meta.source_tier, 0) + 1
        return dict(sorted(counts.items()))

    def get_chunk_by_id(self, chunk_id: str) -> EvidenceChunk | None:
        """Look up a single chunk by its provenance ID."""
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
