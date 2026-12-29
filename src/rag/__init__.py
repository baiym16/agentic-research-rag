"""Project-scoped Hybrid RAG: multi-format parsing, incremental indexing, and RRF retrieval."""

from src.rag.chunker import chunk_segments
from src.rag.index_store import HybridIndexStore
from src.rag.parsers import SUPPORTED_EXTENSIONS, parse_document
from src.rag.retriever import HybridRetriever, tokenize_scientific
from src.rag.taxonomy import classify_document, load_taxonomy_rules

__all__ = [
    "HybridIndexStore",
    "HybridRetriever",
    "SUPPORTED_EXTENSIONS",
    "chunk_segments",
    "classify_document",
    "load_taxonomy_rules",
    "parse_document",
    "tokenize_scientific",
]
