"""Deterministic citation provenance, coverage, tone, and contradiction Critic."""

from __future__ import annotations

import re
from typing import Any

from src.schemas import CriticIssue, CriticVerdict, ResearchPlan

_CITATION_TAG_RE = re.compile(r"\[[^\[\]|]+\|\s*[^\[\]|]+\|\s*([^\[\]|]+?)\s*\]")
_NUMERIC_CLAIM_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mS/cm|mA/cm2|%|°C|C|eV|nm|h|min|um|ms|cm2|ppm|x|times)\b",
    re.IGNORECASE,
)
_ASSERTION_VERB_RE = re.compile(
    r"\b(achieved|reported|measured|reached|delivered|reduced|increased|maintained|"
    r"confirmed|demonstrated|requires|varied|contradicts|notes|shows|observed)\b",
    re.IGNORECASE,
)
_HYPE_TERMS = (
    "guaranteed",
    "revolutionary",
    "undeniable",
    "unbeatable",
    "game-changing",
    "always succeeds",
    "zero risk",
    "disruptive breakthrough",
)
_COND_VAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mS/cm", re.IGNORECASE)
_PCE_VAL_RE = re.compile(r"PCE[^.\n]{0,30}?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
_T80_VAL_RE = re.compile(r"T80[^.\n]{0,30}?(\d+(?:\.\d+)?)\s*h\b", re.IGNORECASE)
_YIELD_VAL_RE = re.compile(
    r"(?:(?:yield|margin|gross margin|accuracy)[^.\n]{0,28}?(\d+(?:\.\d+)?)\s*%"
    r"|(\d+(?:\.\d+)?)\s*%\s*(?:automation\s+|pilot\s+|batch\s+|roll-to-roll\s+|gross\s+)?(?:yield|margin|accuracy))",
    re.IGNORECASE,
)
_REVENUE_VAL_RE = re.compile(
    r"(?:(?:revenue|arr|orders?|backlog|valuation|market cap)[^.\n]{0,25}?\$?\s*(\d+(?:\.\d+)?)\s*(?:M|B|million|billion|USD|RMB|CNY)\b"
    r"|\$?\s*(\d+(?:\.\d+)?)\s*(?:M|B|million|billion)\s*(?:projected\s+|recognized\s+|audited\s+)?(?:revenue|arr|orders?|backlog|valuation))",
    re.IGNORECASE,
)
_TURNAROUND_RE = re.compile(
    r"(?:(?:cycle|turnaround|round|lead time)[^.\n]{0,25}?(\d+(?:\.\d+)?)\s*(days?|weeks?|hrs?|hours?)\b"
    r"|(\d+(?:\.\d+)?)\s*(days?|weeks?|hrs?|hours?)\s*(?:cycle|turnaround|lead time))",
    re.IGNORECASE,
)
_DISALLOWED_VERDICT_TERMS = (
    "recommend investing",
    "recommend to invest",
    "should invest",
    "strong buy",
    "do not invest",
    "avoid investing",
    "must invest",
)


def extract_cited_chunk_ids(text: str) -> list[str]:
    """Extract all chunk IDs appearing inside canonical ``[doc | section | chunk_id]`` tags."""
    return [m.group(1).strip() for m in _CITATION_TAG_RE.finditer(text)]


def _split_claim_lines(text: str) -> list[str]:
    """Return substantive factual lines excluding markdown headers and blank lines."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("|") or line.startswith("---"):
            continue
        # Strip leading bullet marker
        clean = re.sub(r"^[-*]\s+", "", line).strip()
        if len(clean) < 18:
            continue
        # Skip pure reference sections (memory/arXiv lines are tagged separately)
        if clean.startswith("Memory ") or clean.startswith("arXiv:"):
            continue
        if _NUMERIC_CLAIM_RE.search(clean) or _ASSERTION_VERB_RE.search(clean) or "[" in clean:
            lines.append(clean)
    return lines


def detect_metric_conflicts(
    evidence: list[dict[str, Any]],
    memory_hits: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect numerical & tier-divergence discrepancies across retrieved chunks and memory."""
    conflicts: list[dict[str, Any]] = []

    def check_series(label: str, pattern: re.Pattern[str], unit: str, rel_thresh: float) -> None:
        observations: list[tuple[float, str, str, str]] = []
        for ch in evidence:
            # Exclude comparable peers from target-entity conflict detection
            if ch.get("entity_scope") == "comparable_peer":
                continue
            txt = str(ch.get("text", ""))
            tier = str(ch.get("source_tier", "tier2_independent_market"))
            for m in pattern.finditer(txt):
                raw_num = next((g for g in m.groups() if g is not None), None)
                if raw_num is None:
                    continue
                try:
                    val = float(raw_num)
                except ValueError:
                    continue
                observations.append((val, str(ch.get("doc_name", "")), str(ch.get("chunk_id", "")), tier))
        if len(observations) >= 2:
            vals = [v for v, _, _, _ in observations]
            lo, hi = min(vals), max(vals)
            if hi > 0 and (hi - lo) / hi >= rel_thresh:
                docs = sorted({d for _, d, _, _ in observations})
                tiers = sorted({t for _, _, _, t in observations})
                if len(docs) >= 2:
                    tier_divergence = (
                        "tier3_self_reported" in tiers and "tier1_primary_verified" in tiers
                    )
                    conflicts.append(
                        {
                            "metric": label,
                            "range": f"{lo:g} to {hi:g} {unit}",
                            "documents": docs,
                            "source_tiers": tiers,
                            "tier_divergence": tier_divergence,
                            "values": sorted({round(v, 3) for v in vals}),
                        }
                    )

    check_series("ionic_conductivity", _COND_VAL_RE, "mS/cm", rel_thresh=0.25)
    check_series("pce_efficiency", _PCE_VAL_RE, "%", rel_thresh=0.12)
    check_series("t80_stability", _T80_VAL_RE, "h", rel_thresh=0.20)
    check_series("yield_margin_accuracy", _YIELD_VAL_RE, "%", rel_thresh=0.15)
    check_series("financial_figure", _REVENUE_VAL_RE, "currency_unit", rel_thresh=0.20)

    # Turnaround / cycle-time comparison (normalize weeks -> days)
    turnaround_obs: list[tuple[float, str, str]] = []
    for ch in evidence:
        if ch.get("entity_scope") == "comparable_peer":
            continue
        txt = str(ch.get("text", ""))
        tier = str(ch.get("source_tier", "tier2_independent_market"))
        for m in _TURNAROUND_RE.finditer(txt):
            num_str = m.group(1) or m.group(3)
            unit_raw = (m.group(2) or m.group(4) or "").lower()
            if not num_str:
                continue
            val = float(num_str)
            days = val * 7.0 if "week" in unit_raw else (val / 24.0 if "h" in unit_raw else val)
            turnaround_obs.append((days, str(ch.get("doc_name", "")), tier))
    if len(turnaround_obs) >= 2:
        vals = [v for v, _, _ in turnaround_obs]
        lo, hi = min(vals), max(vals)
        docs = sorted({d for _, d, _ in turnaround_obs})
        if len(docs) >= 2 and hi > 0 and (hi - lo) / hi >= 0.25:
            tiers = sorted({t for _, _, t in turnaround_obs})
            conflicts.append(
                {
                    "metric": "turnaround_days",
                    "range": f"{lo:g} to {hi:g} days",
                    "documents": docs,
                    "source_tiers": tiers,
                    "tier_divergence": (
                        "tier3_self_reported" in tiers and "tier1_primary_verified" in tiers
                    ),
                    "values": sorted({round(v, 2) for v in vals}),
                }
            )

    if memory_hits:
        for rec in memory_hits:
            if rec.get("status") == "conflict":
                conflicts.append(
                    {
                        "metric": f"{rec.get('entity', '')} {rec.get('metric_or_topic', '')}".strip(),
                        "range": str(rec.get("value", "")),
                        "documents": list(rec.get("sources", [])),
                        "source_tiers": ["memory_conflict"],
                        "tier_divergence": False,
                        "values": [rec.get("value", "")],
                    }
                )
    return conflicts


def source_tier_audit(
    evidence: list[dict[str, Any]],
    draft: str,
) -> dict[str, Any]:
    """Audit cited evidence balance across source tiers and target-vs-peer entity scopes."""
    by_id = {str(ch.get("chunk_id", "")).strip(): ch for ch in evidence if ch.get("chunk_id")}
    cited_ids = extract_cited_chunk_ids(draft)
    tier_counts: dict[str, int] = {}
    scope_counts: dict[str, int] = {}
    for cid in cited_ids:
        chunk = by_id.get(cid)
        if not chunk:
            continue
        tier = str(chunk.get("source_tier", "tier2_independent_market"))
        scope = str(chunk.get("entity_scope", "target_entity"))
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        scope_counts[scope] = scope_counts.get(scope, 0) + 1

    total = sum(tier_counts.values())
    t1 = tier_counts.get("tier1_primary_verified", 0)
    t3 = tier_counts.get("tier3_self_reported", 0)
    self_reported_only = total > 0 and t1 == 0 and t3 == total
    return {
        "total_cited": total,
        "tier_counts": dict(sorted(tier_counts.items())),
        "scope_counts": dict(sorted(scope_counts.items())),
        "tier1_verified_ratio": round(t1 / total, 4) if total else 0.0,
        "tier3_self_reported_ratio": round(t3 / total, 4) if total else 0.0,
        "self_reported_only_warning": self_reported_only,
        "peer_citations_included": scope_counts.get("comparable_peer", 0),
    }


def evaluate_draft(
    draft: str,
    evidence: list[dict[str, Any]],
    plan: ResearchPlan,
    iteration: int,
    memory_hits: list[dict[str, Any]] | None = None,
    check_tone: bool = False,
    non_advocacy: bool = False,
) -> CriticVerdict:
    """Audit draft groundedness, citation ID validity, sub-question coverage, and contradictions."""
    valid_ids = {str(ch.get("chunk_id", "")).strip() for ch in evidence if ch.get("chunk_id")}
    cited_ids = extract_cited_chunk_ids(draft)

    issues: list[CriticIssue] = []
    retry_queries: list[str] = []

    # 1. Citation ID validity check
    invalid_ids = [cid for cid in cited_ids if cid not in valid_ids]
    if cited_ids:
        valid_citation_rate = (len(cited_ids) - len(invalid_ids)) / len(cited_ids)
    else:
        valid_citation_rate = 0.0 if evidence else 1.0

    for bad in sorted(set(invalid_ids)):
        issues.append(
            CriticIssue(
                issue_type="invalid_citation_id",
                severity="high",
                description=f"Draft references unknown chunk_id '{bad}' not present in retrieved evidence.",
                suggested_query=plan.objective,
            )
        )

    # 2. Sentence-level citation coverage & unsupported-claim rate
    claim_lines = _split_claim_lines(draft)
    cited_lines = 0
    for line in claim_lines:
        line_cids = extract_cited_chunk_ids(line)
        if line_cids and all(cid in valid_ids for cid in line_cids):
            cited_lines += 1
        else:
            snippet = line[:95]
            issues.append(
                CriticIssue(
                    issue_type="unsupported_claim",
                    severity="high" if _NUMERIC_CLAIM_RE.search(line) else "medium",
                    description=f"Factual statement lacks valid inline provenance tag: '{snippet}...'",
                    suggested_query=f"{plan.objective} benchmark verification discrepancy",
                )
            )
            retry_queries.append(f"{plan.objective} secondary benchmark characterization report")

    if claim_lines:
        citation_coverage = cited_lines / len(claim_lines)
        unsupported_claim_rate = 1.0 - citation_coverage
    else:
        citation_coverage = 0.0
        unsupported_claim_rate = 1.0

    # 3. Sub-question keyword coverage
    lower_draft = draft.lower()
    lower_ev = " ".join(str(c.get("text", "")).lower() for c in evidence)
    covered_sq = 0
    for sq in plan.sub_questions:
        terms = [t for t in re.findall(r"[a-z0-9\-]+", sq.lower()) if len(t) > 3]
        if not terms:
            covered_sq += 1
            continue
        matched = sum(1 for t in terms if t in lower_draft or t in lower_ev)
        if matched / len(terms) >= 0.4:
            covered_sq += 1
        else:
            issues.append(
                CriticIssue(
                    issue_type="insufficient_coverage",
                    severity="medium",
                    description=f"Sub-question not adequately supported by evidence: '{sq}'",
                    suggested_query=sq,
                )
            )
            retry_queries.append(sq)

    sub_q_coverage = covered_sq / len(plan.sub_questions) if plan.sub_questions else 1.0

    # 4. Cross-document contradiction check
    conflicts = detect_metric_conflicts(evidence, memory_hits=memory_hits)
    contradiction_detected = len(conflicts) > 0
    if contradiction_detected and iteration == 1:
        # Ensure synthesis explicitly acknowledges variation/contradiction if found across docs
        mentions_variation = any(
            kw in lower_draft
            for kw in ("lower", "higher", "discrepanc", "contradict", "conflict", "variation", "versus", "vs")
        )
        if not mentions_variation:
            issues.append(
                CriticIssue(
                    issue_type="contradiction",
                    severity="high",
                    description=(
                        f"Retrieved evidence contains conflicting measurements "
                        f"({conflicts[0]['metric']}: {conflicts[0]['range']}) not explicitly reconciled."
                    ),
                    suggested_query=f"{conflicts[0]['metric']} comparison benchmark discrepancy",
                )
            )
            retry_queries.append(f"{conflicts[0]['metric']} comparison benchmark discrepancy")

    # 5. Optional tone & non-advocacy audit (Workflow B & AI VC profile)
    if check_tone:
        for term in _HYPE_TERMS:
            if term in lower_draft:
                issues.append(
                    CriticIssue(
                        issue_type="tone_violation",
                        severity="low",
                        description=f"Non-objective or exaggerated wording detected: '{term}'.",
                    )
                )
    if non_advocacy:
        for verdict_term in _DISALLOWED_VERDICT_TERMS:
            if verdict_term in lower_draft:
                issues.append(
                    CriticIssue(
                        issue_type="tone_violation",
                        severity="high",
                        description=f"Disallowed investment-recommendation directive detected: '{verdict_term}'.",
                    )
                )

    # Deduplicate retry queries preserving order
    unique_retries: list[str] = []
    seen_q: set[str] = set()
    for rq in retry_queries:
        cleaned = rq.strip()
        if cleaned and cleaned not in seen_q:
            seen_q.add(cleaned)
            unique_retries.append(cleaned)

    high_issues = [i for i in issues if i.severity == "high"]
    passed = (
        len(invalid_ids) == 0
        and unsupported_claim_rate <= 0.05
        and sub_q_coverage >= 0.75
        and len(high_issues) == 0
    )

    summary = (
        f"Iteration {iteration}: {'PASSED' if passed else 'NEEDS_RETRY'} "
        f"(coverage={citation_coverage:.2f}, valid_ids={valid_citation_rate:.2f}, "
        f"unsupported={unsupported_claim_rate:.2f}, sub_q={sub_q_coverage:.2f}, "
        f"conflicts={len(conflicts)}, issues={len(issues)})."
    )

    return CriticVerdict(
        passed=passed,
        iteration=iteration,
        citation_coverage=round(citation_coverage, 4),
        valid_citation_rate=round(valid_citation_rate, 4),
        unsupported_claim_rate=round(unsupported_claim_rate, 4),
        sub_question_coverage=round(sub_q_coverage, 4),
        contradiction_detected=contradiction_detected,
        issues=issues,
        retry_queries=unique_retries[:3],
        summary=summary,
    )
