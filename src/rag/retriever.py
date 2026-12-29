"""Hybrid BM25 + FAISS retriever with Reciprocal Rank Fusion and metadata filtering."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from src.schemas import EvidenceChunk

if TYPE_CHECKING:
    from src.rag.index_store import HybridIndexStore

# Preserve hyphenated/dotted chemical formulas, model names, and lab batch IDs
_SCI_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-./_][A-Za-z0-9]+)*")
# Pure-ASCII regex for CJK Unified Ideographs so source stays strictly English
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "what",
        "which",
        "when",
        "where",
        "how",
        "does",
        "did",
        "have",
        "has",
        "had",
        "into",
        "over",
        "under",
        "about",
        "across",
        "between",
        "their",
        "they",
        "them",
        "been",
        "being",
        "more",
        "than",
        "only",
    }
)


def tokenize_scientific(text: str) -> list[str]:
    """Tokenize bilingual scientific/financial text preserving compound IDs and CJK bigrams."""
    tokens: list[str] = []
    for match in _SCI_TOKEN_RE.findall(text):
        lowered = match.lower()
        if lowered in _STOPWORDS:
            continue
        if len(lowered) >= 2:
            tokens.append(lowered)
        # Also emit split sub-tokens for compound identifiers (e.g. llzo-ta -> llzo, ta)
        if any(sep in lowered for sep in ("-", "_", "/", ".")):
            for part in re.split(r"[-_/]", lowered):
                if len(part) >= 2 and part not in _STOPWORDS and part != lowered:
                    tokens.append(part)

    # Emit character bigrams (plus short unigrams) for CJK spans with zero external dependencies
    for span in _CJK_SPAN_RE.findall(text):
        if len(span) == 1:
            tokens.append(span)
        elif len(span) == 2:
            tokens.append(span)
        else:
            for i in range(len(span) - 1):
                tokens.append(span[i : i + 2])
    return tokens


def _to_lower_set(val: Any) -> set[str]:
    if isinstance(val, (list, tuple, set)):
        return {str(v).lower().strip() for v in val if v}
    return {str(val).lower().strip()} if val else set()


def _matches_filters(
    chunk: EvidenceChunk,
    project_id: str | None = None,
    project_ids: list[str] | None = None,
    filters: dict[str, Any] | None = None,
) -> bool:
    if project_id and chunk.project_id != project_id:
        return False
    if project_ids and chunk.project_id not in project_ids:
        return False
    if not filters:
        return True
    if "doc_type" in filters and filters["doc_type"]:
        expected = str(filters["doc_type"]).lower().lstrip(".")
        if chunk.doc_type.lower() != expected:
            return False
    if "date_from" in filters and filters["date_from"]:
        if chunk.source_date < str(filters["date_from"]):
            return False
    if "date_to" in filters and filters["date_to"]:
        if chunk.source_date > str(filters["date_to"]):
            return False
    if "doc_name_contains" in filters and filters["doc_name_contains"]:
        if str(filters["doc_name_contains"]).lower() not in chunk.doc_name.lower():
            return False
    if "doc_category" in filters and filters["doc_category"]:
        if chunk.doc_category.lower() not in _to_lower_set(filters["doc_category"]):
            return False
    if "source_tier" in filters and filters["source_tier"]:
        if chunk.source_tier.lower() not in _to_lower_set(filters["source_tier"]):
            return False
    if "entity_scope" in filters and filters["entity_scope"]:
        if chunk.entity_scope.lower() not in _to_lower_set(filters["entity_scope"]):
            return False
    if "exclude_entity_scopes" in filters and filters["exclude_entity_scopes"]:
        if chunk.entity_scope.lower() in _to_lower_set(filters["exclude_entity_scopes"]):
            return False
    return True


class HybridRetriever:
    """Project-scoped Hybrid Retriever fusing ``rank_bm25`` and ``FAISS`` via RRF."""

    def __init__(self, index_store: HybridIndexStore, rrf_k: int = 20) -> None:
        self.index_store = index_store
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        project_id: str | None = None,
        project_ids: list[str] | None = None,
        top_k: int = 5,
        mode: Literal["hybrid", "bm25", "dense"] = "hybrid",
        filters: dict[str, Any] | None = None,
    ) -> list[EvidenceChunk]:
        """Retrieve ranked, provenance-tagged ``EvidenceChunk`` items."""
        chunks = self.index_store.chunks
        if not chunks or top_k <= 0:
            return []

        eligible_indices = [
            idx
            for idx, chunk in enumerate(chunks)
            if _matches_filters(
                chunk,
                project_id=project_id,
                project_ids=project_ids,
                filters=filters,
            )
        ]
        if not eligible_indices:
            return []

        eligible_set = set(eligible_indices)
        bm25_scores: dict[int, float] = {}
        dense_scores: dict[int, float] = {}
        bm25_ranked: list[int] = []
        dense_ranked: list[int] = []

        # BM25 ranking
        if mode in ("bm25", "hybrid") and self.index_store.bm25 is not None:
            q_tokens = tokenize_scientific(query)
            if q_tokens:
                raw_scores = self.index_store.bm25.get_scores(q_tokens)
                scored = [(idx, float(raw_scores[idx])) for idx in eligible_indices]
                scored.sort(key=lambda x: x[1], reverse=True)
                bm25_scores = dict(scored)
                bm25_ranked = [idx for idx, _ in scored]
            else:
                bm25_ranked = list(eligible_indices)
                bm25_scores = {idx: 0.0 for idx in eligible_indices}

        # Dense FAISS ranking
        if mode in ("dense", "hybrid") and self.index_store.faiss_index is not None:
            q_vec = self.index_store.embedding_provider.embed_query(query)
            q_mat = np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32)
            fetch_k = min(len(chunks), max(top_k * 8, len(chunks)))
            sims, idxs = self.index_store.faiss_index.search(q_mat, fetch_k)
            scored_dense: list[tuple[int, float]] = []
            for sim, idx in zip(sims[0], idxs[0], strict=False):
                i = int(idx)
                if i >= 0 and i in eligible_set:
                    scored_dense.append((i, float(sim)))
            scored_dense.sort(key=lambda x: x[1], reverse=True)
            dense_scores = dict(scored_dense)
            dense_ranked = [idx for idx, _ in scored_dense]

        # Fuse or select single mode
        final_ranked: list[tuple[int, float]]
        if mode == "bm25":
            final_ranked = [(idx, bm25_scores.get(idx, 0.0)) for idx in bm25_ranked[:top_k]]
        elif mode == "dense":
            final_ranked = [(idx, dense_scores.get(idx, 0.0)) for idx in dense_ranked[:top_k]]
        else:
            rrf_totals: dict[int, float] = {}
            for rank, idx in enumerate(bm25_ranked, start=1):
                # Only accumulate positive-signal BM25 ranks to avoid tie-order noise
                if bm25_scores.get(idx, 0.0) > 0.0:
                    rrf_totals[idx] = rrf_totals.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, idx in enumerate(dense_ranked, start=1):
                # Only accumulate meaningful semantic matches above noise floor
                if dense_scores.get(idx, 0.0) > 0.05:
                    rrf_totals[idx] = rrf_totals.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
            if not rrf_totals:
                for rank, idx in enumerate(dense_ranked[:top_k], start=1):
                    rrf_totals[idx] = 1.0 / (self.rrf_k + rank)
            final_ranked = sorted(rrf_totals.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results: list[EvidenceChunk] = []
        for idx, fused_score in final_ranked:
            base = chunks[idx]
            results.append(
                base.model_copy(
                    update={
                        "score": round(float(fused_score), 6),
                        "bm25_score": round(bm25_scores[idx], 4) if idx in bm25_scores else None,
                        "dense_score": round(dense_scores[idx], 4) if idx in dense_scores else None,
                        "retrieval_mode": mode,
                    }
                )
            )
        return results
