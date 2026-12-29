"""Deterministic section-aware chunking with stable provenance chunk IDs."""

from __future__ import annotations

import re

from src.schemas import DocumentMetadata, EvidenceChunk, ParsedSegment

_DOC_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def _doc_slug(doc_name: str) -> str:
    stem = doc_name.rsplit(".", 1)[0]
    slug = _DOC_SLUG_RE.sub("_", stem).strip("_").lower()
    return slug[:40] or "doc"


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) <= chunk_size:
                    units.append(sent)
                else:
                    step = max(1, chunk_size - chunk_overlap)
                    for i in range(0, len(sent), step):
                        units.append(sent[i : i + chunk_size])

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current}\n{unit}"
        else:
            chunks.append(current)
            tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            if tail and len(tail) + 1 + len(unit) <= chunk_size:
                current = f"{tail}\n{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_segments(
    meta: DocumentMetadata,
    segments: list[ParsedSegment],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[EvidenceChunk]:
    """Convert parsed segments into deterministic, provenance-tagged ``EvidenceChunk`` objects."""
    slug = _doc_slug(meta.doc_name)
    emitted: list[EvidenceChunk] = []
    chunk_idx = 0

    for seg in segments:
        pieces = _split_text(seg.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            chunk_id = f"{meta.project_id}:{slug}:c{chunk_idx:03d}"
            emitted.append(
                EvidenceChunk(
                    chunk_id=chunk_id,
                    project_id=meta.project_id,
                    doc_id=meta.doc_id,
                    doc_name=meta.doc_name,
                    doc_type=meta.doc_type,
                    source_date=meta.source_date,
                    page_or_section=seg.page_or_section,
                    text=piece,
                    doc_category=meta.doc_category,
                    source_tier=meta.source_tier,
                    entity_scope=meta.entity_scope,
                    metadata={**seg.metadata, "relative_path": meta.relative_path},
                )
            )
            chunk_idx += 1

    return emitted
