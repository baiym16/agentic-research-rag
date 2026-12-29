"""Strict Pydantic v2 schemas for RAG provenance, FAIR memory, agent loops, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id(prefix: str) -> str:
    """Generate a compact unique identifier with a domain prefix."""
    return f"{prefix}_{uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# RAG & Document Provenance Schemas
# ---------------------------------------------------------------------------


class DocumentMetadata(BaseModel):
    """Metadata attached to every ingested document."""

    project_id: str
    doc_id: str
    doc_name: str
    relative_path: str
    doc_type: str
    source_date: str
    file_hash: str
    mtime: float
    size_bytes: int
    segment_count: int = 0
    chunk_count: int = 0
    doc_category: str = "general"
    source_tier: Literal[
        "tier1_primary_verified",
        "tier2_independent_market",
        "tier3_self_reported",
        "tier4_unverified",
    ] = "tier2_independent_market"
    entity_scope: Literal["target_entity", "comparable_peer", "industry_macro"] = "target_entity"
    extraction_status: Literal["ok", "ocr_required", "empty", "error"] = "ok"
    page_count: int | None = None


class ParsedSegment(BaseModel):
    """Logical section/page/slide/sheet extracted by a document parser."""

    text: str
    page_or_section: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceChunk(BaseModel):
    """Retrievable text chunk with mandatory provenance metadata."""

    chunk_id: str
    project_id: str
    doc_id: str
    doc_name: str
    doc_type: str
    source_date: str
    page_or_section: str
    text: str
    score: float = 0.0
    bm25_score: float | None = None
    dense_score: float | None = None
    retrieval_mode: str = "hybrid"
    doc_category: str = "general"
    source_tier: str = "tier2_independent_market"
    entity_scope: str = "target_entity"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation_tag(self) -> str:
        """Canonical citation identifier enforced across prompts and audits."""
        return f"[{self.doc_name} | {self.page_or_section} | {self.chunk_id}]"

    @property
    def rich_provenance_label(self) -> str:
        """Extended citation label surfacing source-tier, entity-scope, and document category."""
        return (
            f"{self.citation_tag} "
            f"(tier={self.source_tier}, scope={self.entity_scope}, category={self.doc_category})"
        )

    def to_provenance_dict(self) -> dict[str, Any]:
        """Serialize chunk with explicit ``citation_tag`` and provenance labels for MCP / JSON outputs."""
        data = self.model_dump()
        data["citation_tag"] = self.citation_tag
        data["rich_provenance_label"] = self.rich_provenance_label
        return data


class IndexSummary(BaseModel):
    """Summary statistics produced after indexing a workspace."""

    workspace_mode: Literal["private", "public_sandbox"]
    total_projects: int
    total_documents: int
    added_or_updated: int
    skipped_unchanged: int
    removed_documents: int
    total_chunks: int
    ocr_required_documents: list[dict[str, Any]] = Field(default_factory=list)
    source_tier_breakdown: dict[str, int] = Field(default_factory=dict)
    projects: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Dual-Layer FAIR Memory Schemas
# ---------------------------------------------------------------------------


class KnowledgeRecord(BaseModel):
    """Structured semantic fact with versioning, provenance, and conflict tracking."""

    record_id: str = Field(default_factory=lambda: new_id("kn"))
    project_id: str = "global"
    entity: str
    metric_or_topic: str
    value: str
    numeric_value: float | None = None
    unit: str | None = None
    claim: str
    limitations: str = ""
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    version: int = 1
    status: Literal["active", "superseded", "conflict"] = "active"
    conflict_with: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class UpsertOutcome(BaseModel):
    """Result of inserting/deduplicating/flagging a semantic knowledge record."""

    action: Literal["inserted", "deduplicated", "conflict_flagged"]
    record: KnowledgeRecord
    matched_record_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class EpisodicRunRecord(BaseModel):
    """Execution trace stored for cross-run learning and auditing."""

    run_id: str = Field(default_factory=lambda: new_id("run"))
    workflow: str
    project_id: str | None = None
    query: str
    plan: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    critic_iterations: int = 1
    critic_passed: bool = True
    critic_reasons: list[str] = Field(default_factory=list)
    summary: str = ""
    total_tokens: int = 0
    latency_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class FairMemoryExport(BaseModel):
    """FAIR-aligned JSON export envelope for machine-readable interoperability."""

    schema_version: str = "1.0.0"
    standard: str = "FAIR-Research-Memory-JSON"
    exported_at: str = Field(default_factory=utc_now_iso)
    project_scope: str = "all"
    semantic_count: int = 0
    conflict_count: int = 0
    episodic_count: int = 0
    semantic_records: list[KnowledgeRecord] = Field(default_factory=list)
    episodic_runs: list[EpisodicRunRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent Loop, Critic & Literature Schemas
# ---------------------------------------------------------------------------


class HypothesisItem(BaseModel):
    """Testable investment or technical hypothesis tracked through evidence retrieval."""

    hypothesis: str
    expected_evidence: str
    falsification_signal: str
    status: Literal["unverified", "supported", "conflicted"] = "unverified"


class ResearchPlan(BaseModel):
    """Structured plan emitted by the Planner node."""

    objective: str
    ai_subsector: str | None = None
    hypotheses: list[HypothesisItem] = Field(default_factory=list)
    sub_questions: list[str] = Field(default_factory=list)
    retrieval_queries: list[str] = Field(default_factory=list)
    use_memory: bool = True
    use_arxiv: bool = True
    target_project_id: str | None = None


class DiligenceQuestion(BaseModel):
    """Three-element structured diligence question grounded in data-room provenance."""

    dimension: str
    category: Literal["team_discussion", "independent_verification"]
    question: str
    why_ask: str
    good_signal_vs_red_flag: str
    citations: list[str] = Field(default_factory=list)


class DataRoomRequestItem(BaseModel):
    """Prioritized supplemental document request generated from blind spots and conflicts."""

    priority: Literal["P0", "P1", "P2"]
    item: str
    rationale: str


class StyleIssue(BaseModel):
    """Single style, anti-AI-slop, tone, or non-advocacy finding."""

    rule_id: str
    risk_class: Literal["A", "B", "F", "H"]
    severity: Literal["high", "medium", "low"] = "medium"
    matched_text: str
    description: str
    suggestion: str = ""


class StyleAuditReport(BaseModel):
    """Quantitative style audit and information-conservation verification report."""

    word_count: int = 0
    total_issues: int = 0
    counts_by_class: dict[str, int] = Field(default_factory=dict)
    counts_by_rule: dict[str, int] = Field(default_factory=dict)
    em_dash_per_1k: float = 0.0
    semicolon_per_1k: float = 0.0
    parenthetical_per_1k: float = 0.0
    conservation_passed: bool = True
    numbers_preserved: bool = True
    citations_preserved: bool = True
    non_advocacy_passed: bool = True
    issues: list[StyleIssue] = Field(default_factory=list)
    applied_fixes: list[str] = Field(default_factory=list)


class CitationVerificationResult(BaseModel):
    """External scholarly reference verification result (offline corpus or CrossRef/OpenAlex)."""

    reference: str
    exists: bool
    confidence: float = Field(ge=0.0, le=1.0)
    matched_id: str | None = None
    matched_title: str | None = None
    source: Literal["offline_corpus", "crossref_live", "openalex_live", "unverified"] = "unverified"
    notes: str = ""


class CriticIssue(BaseModel):
    """Specific groundedness, provenance, or consistency issue raised by the Critic."""

    issue_type: Literal[
        "invalid_citation_id",
        "unsupported_claim",
        "insufficient_coverage",
        "contradiction",
        "tone_violation",
    ]
    severity: Literal["high", "medium", "low"] = "medium"
    description: str
    suggested_query: str | None = None


class CriticVerdict(BaseModel):
    """Structured evaluation emitted by the Critic node."""

    passed: bool
    iteration: int
    citation_coverage: float = Field(ge=0.0, le=1.0)
    valid_citation_rate: float = Field(ge=0.0, le=1.0)
    unsupported_claim_rate: float = Field(ge=0.0, le=1.0)
    sub_question_coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    contradiction_detected: bool = False
    issues: list[CriticIssue] = Field(default_factory=list)
    retry_queries: list[str] = Field(default_factory=list)
    summary: str = ""


class ArxivPaper(BaseModel):
    """External scholarly paper metadata returned by arXiv search or offline stub."""

    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    published: str
    summary: str
    url: str
    categories: list[str] = Field(default_factory=list)
    source: Literal["arxiv_live", "arxiv_offline_stub"] = "arxiv_offline_stub"


class WorkflowOutput(BaseModel):
    """Unified output container for Workflows A, B, and C."""

    workflow: str
    project_id: str | None = None
    title: str
    markdown: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    memory_updates: list[UpsertOutcome] = Field(default_factory=list)
    critic_verdict: CriticVerdict | None = None
    episodic_run_id: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Evaluation Benchmark Schemas
# ---------------------------------------------------------------------------


class RetrievalMetrics(BaseModel):
    """IR metrics for a single retriever mode."""

    mode: str
    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)


class GroundednessMetrics(BaseModel):
    """Citation fidelity and hallucination-control metrics."""

    num_tasks: int
    citation_coverage: float
    valid_citation_id_rate: float
    unsupported_claim_rate: float


class CriticAblationMetrics(BaseModel):
    """Iteration-1 single-pass vs. closed-loop Critic ablation comparison."""

    num_tasks: int
    iter1_citation_coverage: float
    final_citation_coverage: float
    iter1_unsupported_claim_rate: float
    final_unsupported_claim_rate: float
    iter1_contradiction_rate: float
    final_contradiction_rate: float
    gap_repair_rate: float
    avg_iterations: float
    avg_latency_ms_iter1: float
    avg_latency_ms_total: float
    avg_tokens_iter1: float
    avg_tokens_total: float


class LongitudinalMetrics(BaseModel):
    """Week-1 to Week-2 incremental ingestion, dedup, and conflict-flagging metrics."""

    total_items: int
    dedup_accuracy: float
    new_fact_accuracy: float
    conflict_precision: float
    conflict_recall: float
    conflict_accuracy: float
    low_signal_filter_accuracy: float
    overall_accuracy: float
    details: list[dict[str, Any]] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Full reproducible quantitative evaluation output."""

    generated_at: str = Field(default_factory=utc_now_iso)
    provider: str = "mock"
    retrieval: list[RetrievalMetrics] = Field(default_factory=list)
    groundedness: GroundednessMetrics
    critic_ablation: CriticAblationMetrics
    longitudinal: LongitudinalMetrics
    vc_governance: dict[str, Any] = Field(default_factory=dict)
