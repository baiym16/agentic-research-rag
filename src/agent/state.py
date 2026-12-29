"""Typed state schema for the LangGraph closed-loop research state machine."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Mutable state passed across Planner, Executor, Synthesizer, Critic, and MemoryUpdater nodes."""

    query: str
    workflow: str
    project_id: str | None
    profile: str
    output_language: str
    iteration: int
    max_retries: int
    top_k: int
    use_arxiv: bool
    use_memory: bool

    plan: dict[str, Any]
    pending_queries: list[str]
    executed_queries: list[str]
    tool_calls: list[dict[str, Any]]

    evidence: list[dict[str, Any]]
    peer_evidence: list[dict[str, Any]]
    memory_hits: list[dict[str, Any]]
    arxiv_hits: list[dict[str, Any]]

    draft_report: str
    draft_structured: dict[str, Any]

    critic_verdict: dict[str, Any]
    critic_history: list[dict[str, Any]]
    first_pass_draft: str
    first_pass_verdict: dict[str, Any]

    memory_updates: list[dict[str, Any]]
    episodic_run_id: str

    total_tokens: int
    first_pass_tokens: int
    latency_ms: float
    first_pass_latency_ms: float
    max_retries_reached: bool
