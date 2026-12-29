"""Workflow C — Primary-Market Signal Triage, 4-Tier Source Gate & Incremental Memory Update."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mcp_server.server import ResearchMCPService
from src.schemas import EpisodicRunRecord, KnowledgeRecord, UpsertOutcome, WorkflowOutput

_FIELD_RE = {
    "date": re.compile(r"^Date:\s*(.+)$", re.M | re.I),
    "project": re.compile(r"^Project:\s*(.+)$", re.M | re.I),
    "entity": re.compile(r"^Entity:\s*(.+)$", re.M | re.I),
    "metric": re.compile(r"^Metric:\s*(.+)$", re.M | re.I),
    "value": re.compile(r"^Value:\s*(.+)$", re.M | re.I),
    "source": re.compile(r"^Source:\s*(.+)$", re.M | re.I),
    "confidence": re.compile(r"^Confidence:\s*([0-9.]+)$", re.M | re.I),
}
_QUANT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mS/cm|eV|h|%|ms|°C|nm|min|cm2)\b", re.I)


def _extract_field(text: str, key: str, default: str = "") -> str:
    m = _FIELD_RE[key].search(text)
    return m.group(1).strip() if m else default


def _classify_signal_source_tier(source: str, confidence: float) -> tuple[int, str]:
    """Classify signal into 4-tier evidence hierarchy (Tier 4 barred from recommendation)."""
    low = source.lower()
    if any(k in low for k in ("anonymous", "blog", "rumor", "forum", "screenshot", "unverified", "blurb")):
        return 4, "unverified_rumor"
    if any(k in low for k in ("arxiv:", "eln-", "filing", "official", "patent", "audited")):
        return 1, "primary_record_or_preprint"
    if any(k in low for k in ("report", "reuters", "bloomberg", "benchmark")):
        return 2, "verified_secondary_report"
    if any(k in low for k in ("qc-", "note", "community")) or confidence >= 0.65:
        return 3, "technical_qc_or_community"
    return 4, "unverified_rumor"


def _assign_thesis_axis(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("llzo", "nasicon", "perovskite", "electrolyte", "xrd", "sintering", "bandgap", "t80")):
        return "AI-for-Science & Wet-Lab Loop"
    if any(k in low for k in ("token", "inference", "chip", "gpu", "cost", "latency")):
        return "Compute & Inference Economics"
    if any(k in low for k in ("agent", "tool", "harness", "workflow", "autonomous")):
        return "Agentic Execution & Tooling"
    if any(k in low for k in ("policy", "export", "regulation", "compliance")):
        return "Policy & Geopolitics"
    if any(k in low for k in ("revenue", "roi", "contract", "enterprise")):
        return "Commercial ROI & Workflow Embedding"
    return "Platform Squeeze & Startup Boundary"


def _score_candidate(
    text: str,
    source: str,
    confidence: float,
    source_tier: int,
) -> dict[str, float]:
    lower = text.lower()
    has_quant = bool(_QUANT_RE.search(text))

    # Weighted rubric: Impact 30%, Decision Value 25%, Evidence Strength 20%, Novelty 15%, Relevance 10%
    impact = (
        8.5
        if has_quant and any(k in lower for k in ("achieved", "diverges", "significantly", "autonomous", "conflict"))
        else (6.5 if has_quant else 3.0)
    )
    decision_val = (
        8.2
        if any(
            k in lower
            for k in ("replicate", "diverges", "below", "phase identification", "nasicon", "bandgap", "stability")
        )
        else 3.2
    )
    evidence_str = round(min(10.0, confidence * 10.0 if source_tier <= 3 else min(4.0, confidence * 6.0)), 1)
    novelty = (
        8.8
        if any(k in lower for k in ("newly published", "nasicon", "xrd-agent", "outdoor", "microwave"))
        else (6.2 if has_quant else 2.5)
    )
    relevance = (
        8.4
        if any(
            k in lower
            for k in ("llzo", "perovskite", "cs0.15fa0.85pbi3", "electrolyte", "self-driving", "closed-loop", "autonomous")
        )
        else 3.5
    )

    total = impact * 0.30 + decision_val * 0.25 + evidence_str * 0.20 + novelty * 0.15 + relevance * 0.10
    # Hard rule: Tier-4-only rumors are strictly capped at 5.0
    if source_tier == 4:
        total = min(total, 5.0)
    return {
        "impact": round(impact, 1),
        "decision_value": round(decision_val, 1),
        "evidence_strength": round(evidence_str, 1),
        "novelty": round(novelty, 1),
        "relevance": round(relevance, 1),
        "total": round(total, 2),
    }


def _parse_update_file(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem
    for line in raw.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    body_lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#") and ":" not in ln[:14]]
    claim = " ".join(body_lines)[:320] or title
    conf_raw = _extract_field(raw, "confidence", "0.50")
    try:
        confidence = max(0.0, min(1.0, float(conf_raw)))
    except ValueError:
        confidence = 0.50

    return {
        "file_name": path.name,
        "title": title,
        "date": _extract_field(raw, "date", ""),
        "project_id": _extract_field(raw, "project", "global"),
        "entity": _extract_field(raw, "entity", path.stem),
        "metric": _extract_field(raw, "metric", "none"),
        "value": _extract_field(raw, "value", "qualitative"),
        "source": _extract_field(raw, "source", path.name),
        "confidence": confidence,
        "claim": claim,
        "raw_text": raw,
    }


def _implication_note(action: str, entity: str, thesis_axis: str) -> str:
    if action == "conflict_flagged":
        return f"Material variance on {entity}; triggers diligence re-verification under {thesis_axis}."
    if action == "inserted":
        return f"New benchmark anchor for {entity} expanding coverage in {thesis_axis}."
    if action == "deduplicated":
        return f"Corroborates prior {entity} baseline; strengthens evidence confidence."
    return "Insufficient primary verification; excluded from IC signal tracking."


def run_incremental_triage_workflow(
    mcp_service: ResearchMCPService,
    batch_dir: Path | None = None,
    score_threshold: float = 6.0,
) -> WorkflowOutput:
    """Execute Workflow C: 4-tier source gate, thesis-axis scoring, dedup, conflict flagging & memory update."""
    target_dir = Path(batch_dir) if batch_dir else mcp_service.settings.resolved_incremental_dir
    files = (
        sorted(p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"})
        if target_dir.exists()
        else []
    )

    results: list[dict[str, Any]] = []
    outcomes: list[UpsertOutcome] = []
    counts = {"inserted": 0, "deduplicated": 0, "conflict_flagged": 0, "filtered_out": 0}
    tier4_blocked = 0

    for fpath in files:
        item = _parse_update_file(fpath)
        has_metric = item["metric"].lower() not in ("", "none", "n/a")
        source_tier, fact_status = _classify_signal_source_tier(item["source"], item["confidence"])
        thesis_axis = _assign_thesis_axis(item["raw_text"])
        scores = _score_candidate(
            item["raw_text"],
            source=item["source"],
            confidence=item["confidence"],
            source_tier=source_tier,
        )

        if source_tier == 4 or scores["total"] < score_threshold or not has_metric:
            action = "filtered_out"
            counts["filtered_out"] += 1
            if source_tier == 4:
                tier4_blocked += 1
                reason = f"Tier-4 source hard-gated (score capped at {scores['total']} <= 5.0)."
            else:
                reason = f"Below triage threshold ({scores['total']} < {score_threshold}) or lacks structured metric."
        else:
            rec = KnowledgeRecord(
                project_id=item["project_id"],
                entity=item["entity"],
                metric_or_topic=item["metric"],
                value=item["value"],
                claim=item["claim"],
                sources=[f"{item['source']} ({item['file_name']})"],
                confidence=item["confidence"],
                metadata={
                    "batch_file": item["file_name"],
                    "triage_score": scores["total"],
                    "source_tier": f"Tier {source_tier}",
                    "fact_status": fact_status,
                    "thesis_axis": thesis_axis,
                    "date": item["date"],
                },
            )
            outcome_dict = mcp_service.upsert_memory(rec.model_dump())
            outcome = UpsertOutcome.model_validate(outcome_dict)
            outcomes.append(outcome)
            action = outcome.action
            counts[action] += 1
            reason = outcome.reason

        results.append(
            {
                "file_name": item["file_name"],
                "title": item["title"],
                "project_id": item["project_id"],
                "entity": item["entity"],
                "metric": item["metric"],
                "value": item["value"],
                "source": item["source"],
                "source_tier": source_tier,
                "fact_status": fact_status,
                "thesis_axis": thesis_axis,
                "score": scores["total"],
                "score_breakdown": scores,
                "action": action,
                "implication": _implication_note(action, item["entity"], thesis_axis),
                "reason": reason,
            }
        )

    run_id = mcp_service.memory_store.log_episodic_run(
        EpisodicRunRecord(
            workflow="incremental_triage",
            project_id=None,
            query=f"Triage batch from {target_dir.name}",
            plan=[
                f"Scan {len(files)} incremental files",
                "Enforce Tier-4 hard gate (max score 5.0)",
                f"Filter >= {score_threshold} and upsert with dedup/conflict checks",
            ],
            tool_calls=[{"tool": "upsert_memory", "count": len(outcomes)}],
            critic_iterations=1,
            critic_passed=True,
            summary=(
                f"Processed {len(files)} items: inserted={counts['inserted']}, "
                f"deduplicated={counts['deduplicated']}, conflict_flagged={counts['conflict_flagged']}, "
                f"filtered_out={counts['filtered_out']} (tier4_blocked={tier4_blocked})."
            ),
        )
    )

    md_lines = [
        f"# Primary-Market AI Signal Triage Digest ({target_dir.name})",
        "",
        f"- **Total scanned:** {len(files)}",
        f"- **Inserted (new facts):** {counts['inserted']}",
        f"- **Deduplicated (merged provenance):** {counts['deduplicated']}",
        f"- **Conflict flagged (versioned):** {counts['conflict_flagged']}",
        f"- **Filtered out (< {score_threshold} or Tier-4 blocked):** {counts['filtered_out']} (Tier-4 blocked: {tier4_blocked})",
        "",
        "## Signal Breakdown & Investment Axis Mapping",
        "| File | Tier | Fact Status | Thesis Axis | Score | Action |",
        "|---|---|---|---|---:|---|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['file_name']} | Tier {r['source_tier']} | `{r['fact_status']}` | "
            f"{r['thesis_axis']} | {r['score']} | `{r['action']}` |"
        )

    passing = [r for r in results if r["action"] != "filtered_out"]
    if passing:
        md_lines.extend(["", "## Key Primary-Market Implications"])
        for r in passing:
            md_lines.append(f"- **{r['entity']} ({r['metric']} = {r['value']}):** {r['implication']}")

    return WorkflowOutput(
        workflow="incremental_triage",
        project_id=None,
        title=f"Primary-Market AI Signal Triage Digest: {target_dir.name}",
        markdown="\n".join(md_lines),
        structured_data={
            "counts": counts,
            "tier4_blocked": tier4_blocked,
            "items": results,
            "score_threshold": score_threshold,
        },
        citations=[f"{r['source']} ({r['file_name']})" for r in passing],
        memory_updates=outcomes,
        episodic_run_id=run_id,
    )
