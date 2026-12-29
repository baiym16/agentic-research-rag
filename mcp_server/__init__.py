"""FastMCP server exposing Hybrid RAG, FAIR memory, and external literature search tools."""

from mcp_server.server import ResearchMCPService, create_mcp_server, main

__all__ = ["ResearchMCPService", "create_mcp_server", "main"]
