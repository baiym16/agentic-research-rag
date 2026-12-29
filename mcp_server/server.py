"""FastMCP server exposing project-scoped Hybrid RAG, FAIR memory, and arXiv search tools."""

from __future__ import annotations

from typing import Any

try:
    # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]

from mcp_server.arxiv_client import ArxivClient
from src.config import Settings, get_settings
from src.llm.embeddings import build_embedding_provider
from src.memory.store import MemoryStore
from src.rag.index_store import HybridIndexStore
from src.rag.retriever import HybridRetriever
from src.rag.taxonomy import load_taxonomy_rules
from src.schemas import KnowledgeRecord


class ResearchMCPService:
    """Reusable service layer powering both the FastMCP stdio server and the LangGraph executor."""

    def __init__(
        self,
        settings: Settings | None = None,
        index_store: HybridIndexStore | None = None,
        retriever: HybridRetriever | None = None,
        memory_store: MemoryStore | None = None,
        arxiv_client: ArxivClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if index_store is None:
            embedder = build_embedding_provider(self.settings)
            extra_rules = load_taxonomy_rules(self.settings.resolved_taxonomy_file)
            index_store = HybridIndexStore(
                self.settings.resolved_index_dir,
                embedder,
                extra_taxonomy_rules=extra_rules,
            )
        self.index_store = index_store
        self.retriever = retriever or HybridRetriever(self.index_store)
        self.memory_store = memory_store or MemoryStore(self.settings.resolved_memory_db_path)
        self.arxiv_client = arxiv_client or ArxivClient(offline_mode=self.settings.arxiv_offline_mode)

    def ensure_indexed(self, force_rebuild: bool = False) -> dict[str, Any]:
        """Index configured workspace (private or public sandbox fallback)."""
        mode = "private" if self.settings.is_private_mode else "public_sandbox"
        summary = self.index_store.index_workspace(
            self.settings.resolved_workspace_dir,
            force_rebuild=force_rebuild,
            workspace_mode=mode,
        )
        return summary.model_dump()

    # ------------------------------------------------------------------
    # Core 5 MCP Tools
    # ------------------------------------------------------------------

    def list_projects(self) -> list[dict[str, Any]]:
        """List available projects and document counts in the active workspace."""
        if not self.index_store.manifest:
            self.ensure_indexed()
        return self.index_store.list_projects()

    def search_project_rag(
        self,
        query: str,
        project_id: str | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Run project-scoped or cross-project Hybrid RAG returning provenance-tagged chunks."""
        if not self.index_store.chunks:
            self.ensure_indexed()
        valid_mode = mode if mode in ("hybrid", "bm25", "dense") else "hybrid"
        chunks = self.retriever.search(
            query=query,
            project_id=project_id,
            top_k=top_k,
            mode=valid_mode,  # type: ignore[arg-type]
            filters=filters,
        )
        return [c.to_provenance_dict() for c in chunks]

    def query_memory(
        self,
        query: str = "",
        entity: str | None = None,
        project_id: str | None = None,
        include_conflicts_only: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Retrieve semantic knowledge records (and optional conflicts) from SQLite memory."""
        status = "conflict" if include_conflicts_only else None
        records = self.memory_store.query_semantic(
            query=query,
            entity=entity,
            project_id=project_id,
            status=status,
            limit=limit,
        )
        return [r.model_dump() for r in records]

    def upsert_memory(self, record: dict[str, Any]) -> dict[str, Any]:
        """Insert or update a structured semantic knowledge record with dedup & conflict flagging."""
        parsed = KnowledgeRecord.model_validate(record)
        outcome = self.memory_store.upsert_semantic(parsed)
        return outcome.model_dump()

    def search_arxiv(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Search scholarly papers via arXiv Atom API or deterministic offline corpus."""
        papers = self.arxiv_client.search(query=query, max_results=max_results)
        return [p.model_dump() for p in papers]

    def verify_citation(self, reference: str) -> dict[str, Any]:
        """Verify an external scholarly citation against offline corpus or CrossRef."""
        res = self.arxiv_client.verify_citation(reference)
        return res.model_dump()


def create_mcp_server(service: ResearchMCPService | None = None) -> FastMCP:
    """Create and configure the FastMCP server with all 6 core tools registered."""
    svc = service or ResearchMCPService()
    mcp = FastMCP("agentic-research-rag")

    @mcp.tool()
    def list_projects() -> list[dict[str, Any]]:
        """List available projects and document statistics in the active workspace."""
        return svc.list_projects()

    @mcp.tool()
    def search_project_rag(
        query: str,
        project_id: str | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Search project documents using BM25 + FAISS Hybrid RAG (RRF) with mandatory citations."""
        return svc.search_project_rag(
            query=query,
            project_id=project_id,
            top_k=top_k,
            filters=filters,
            mode=mode,
        )

    @mcp.tool()
    def query_memory(
        query: str = "",
        entity: str | None = None,
        project_id: str | None = None,
        include_conflicts_only: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query long-term SQLite semantic memory for prior facts and flagged conflicts."""
        return svc.query_memory(
            query=query,
            entity=entity,
            project_id=project_id,
            include_conflicts_only=include_conflicts_only,
            limit=limit,
        )

    @mcp.tool()
    def upsert_memory(record: dict[str, Any]) -> dict[str, Any]:
        """Upsert a structured KnowledgeRecord with automatic deduplication and conflict detection."""
        return svc.upsert_memory(record=record)

    @mcp.tool()
    def search_arxiv(query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Search arXiv papers for external scientific validation (offline stub or live API)."""
        return svc.search_arxiv(query=query, max_results=max_results)

    @mcp.tool()
    def verify_citation(reference: str) -> dict[str, Any]:
        """Verify whether an external paper ID, DOI, or title exists (offline corpus or CrossRef)."""
        return svc.verify_citation(reference=reference)

    return mcp


def main() -> None:
    """Run FastMCP stdio server entrypoint."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
