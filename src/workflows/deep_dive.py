"""Workflow A — AI Primary-Market VC Pre-Meeting Diligence Pack & Contradiction Check."""

from __future__ import annotations

from typing import Any

from mcp_server.server import ResearchMCPService
from src.agent.critic import detect_metric_conflicts, source_tier_audit
from src.agent.graph import ResearchAgent
from src.llm.client import LLMProvider
from src.profiles import ResearchProfile, get_profile
from src.schemas import (
    CriticVerdict,
    DataRoomRequestItem,
    DiligenceQuestion,
    UpsertOutcome,
    WorkflowOutput,
)
from src.vc.subsectors import AISubsectorSpec, classify_ai_subsector


def _inventory_project(
    mcp_service: ResearchMCPService,
    project_id: str | None,
    profile: ResearchProfile,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, int]]:
    projects = mcp_service.list_projects()
    target = [p for p in projects if not project_id or p["project_id"] == project_id]
    docs: list[dict[str, Any]] = []
    for proj in target:
        for d in proj.get("documents", []):
            docs.append({**d, "project_id": proj["project_id"]})

    combined_tokens = " ".join(
        f"{d['doc_name']} {d['doc_type']} {d.get('doc_category', '')}" for d in docs
    ).lower()
    missing: list[str] = []
    for category, keywords in profile.required_categories.items():
        if not any(kw in combined_tokens for kw in keywords):
            missing.append(category)

    ocr_docs = mcp_service.index_store.list_ocr_required_documents(project_id=project_id)
    tier_breakdown = mcp_service.index_store.get_source_tier_breakdown(project_id=project_id)
    return docs, missing, ocr_docs, tier_breakdown


def _build_data_room_requests(
    missing_categories: list[str],
    ocr_docs: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    spec: AISubsectorSpec,
) -> list[DataRoomRequestItem]:
    requests: list[DataRoomRequestItem] = []
    if ocr_docs:
        requests.append(
            DataRoomRequestItem(
                priority="P0",
                item=f"Searchable text or certified copies for {len(ocr_docs)} scanned/image-only PDF(s)",
                rationale="Required to verify legal/IP/contract terms currently flagged as ocr_required.",
            )
        )
    if conflicts:
        requests.append(
            DataRoomRequestItem(
                priority="P0",
                item=f"Primary reconciliation pack for '{conflicts[0]['metric']}' ({conflicts[0]['range']})",
                rationale="Resolves cross-document numeric discrepancy before committee pricing.",
            )
        )
    for cat in missing_categories:
        prio = "P0" if cat in ("financial_commercial", "ip_legal", "interview_external") else "P1"
        requests.append(
            DataRoomRequestItem(
                priority=prio,  # type: ignore[arg-type]
                item=f"Missing data-room category: {cat}",
                rationale="Standard diligence artifact absent from current indexed workspace.",
            )
        )
    for prio, item, rationale in spec.required_data_room_items:
        requests.append(
            DataRoomRequestItem(priority=prio, item=item, rationale=rationale)  # type: ignore[arg-type]
        )
    return requests


def _build_ai_vc_questions(
    project_id: str,
    spec: AISubsectorSpec,
    conflicts: list[dict[str, Any]],
    missing_categories: list[str],
    ocr_docs: list[dict[str, Any]],
    top_citations: list[str],
) -> tuple[list[DiligenceQuestion], list[dict[str, str]]]:
    cit_ref = top_citations[0] if top_citations else "[citation pending]"
    cit_alt = top_citations[1] if len(top_citations) > 1 else cit_ref
    conflict_note = (
        f"{conflicts[0]['metric']} diverges across records ({conflicts[0]['range']})"
        if conflicts
        else "self-reported vs. independently validated performance"
    )
    ocr_note = (
        f"{len(ocr_docs)} scanned PDF(s) require manual OCR/visual inspection"
        if ocr_docs
        else "all indexed PDFs have extractable text"
    )
    pitfall_0 = spec.common_pitfalls[0]
    pitfall_1 = spec.common_pitfalls[1] if len(spec.common_pitfalls) > 1 else pitfall_0

    questions: list[DiligenceQuestion] = [
        # 1. Industry & Competitive Convergence
        DiligenceQuestion(
            dimension="1. Industry & Competitive Convergence",
            category="team_discussion",
            question=spec.platform_squeeze_question,
            why_ask=f"Tests durability against hyperscaler bundling and open-weight catch-up in {spec.display_name}. {cit_ref}",
            good_signal_vs_red_flag="Good: concrete proprietary data/workflow lock-in. Red flag: generic speed or UX claims.",
            citations=[cit_ref],
        ),
        DiligenceQuestion(
            dimension="1. Industry & Competitive Convergence",
            category="team_discussion",
            question=f"With peers converging on similar narratives in {project_id}, which verifiable metric separates win vs. loss rates?",
            why_ask=f"Avoids paying platform multiples for commoditized stack modules. {cit_alt}",
            good_signal_vs_red_flag="Good: head-to-head customer win data. Red flag: unverified 'only player' statements.",
            citations=[cit_alt],
        ),
        DiligenceQuestion(
            dimension="1. Industry & Competitive Convergence",
            category="independent_verification",
            question="Separate comparable_peer disclosures from target_entity metrics and benchmark against current public baselines.",
            why_ask="Prevents inflating target evaluation using late-stage or listed peer numbers.",
            good_signal_vs_red_flag="Good: apples-to-apples metric delta. Red flag: comparing against outdated legacy versions.",
        ),
        # 2. AI Technical Moat & Delivery Reality
        DiligenceQuestion(
            dimension="2. AI Technical Moat & Delivery Reality",
            category="team_discussion",
            question=f"How do internal results account for '{conflict_note}' and '{pitfall_0}'?",
            why_ask=f"Directly reconciles evidence variance flagged in the contradiction check. {cit_ref}",
            good_signal_vs_red_flag="Good: root-cause tied to protocol/geometry/sample scope. Red flag: dismissing discrepancy.",
            citations=[cit_ref],
        ),
        DiligenceQuestion(
            dimension="2. AI Technical Moat & Delivery Reality",
            category="team_discussion",
            question=f"What fraction of delivery relies on proprietary models/data vs. public APIs, and how do you mitigate '{pitfall_1}'?",
            why_ask=f"Quantifies true technical moat versus thin model orchestration. {cit_alt}",
            good_signal_vs_red_flag="Good: controlled ablation vs. open baseline. Red flag: refusing to disclose base-model share.",
            citations=[cit_alt],
        ),
        DiligenceQuestion(
            dimension="2. AI Technical Moat & Delivery Reality",
            category="independent_verification",
            question="Audit raw logs, replicate variance, failed runs, and true unattended cycle fraction vs. hidden operators.",
            why_ask="Separates reproducible production engineering from cherry-picked champion demos.",
            good_signal_vs_red_flag="Good: full distribution disclosed. Red flag: only single champion sample provided.",
        ),
        # 3. Commercialization & Revenue Quality
        DiligenceQuestion(
            dimension="3. Commercialization & Revenue Quality",
            category="team_discussion",
            question=spec.unit_economics_question,
            why_ask=f"Core AI VC test separating repeatable software margins from compute/CRO-heavy services. {cit_ref}",
            good_signal_vs_red_flag="Good: audited COGS and cash-collected breakdown. Red flag: blending LOIs with recognized revenue.",
            citations=[cit_ref],
        ),
        DiligenceQuestion(
            dimension="3. Commercialization & Revenue Quality",
            category="independent_verification",
            question="Interview paying customers (excluding partner vendors) on acceptance gates, renewal rate, and willingness to pay.",
            why_ask="Tests true demand independently of management-selected narratives.",
            good_signal_vs_red_flag="Good: verified repeat orders without heavy discounting. Red flag: perpetual POC status.",
        ),
        # 4. Financials, Team, IP & Governance
        DiligenceQuestion(
            dimension="4. Financials, Team, IP & Governance",
            category="team_discussion",
            question="Confirm executed ownership of university/prior-employer IP, training-data rights, and full-time core team status.",
            why_ask=f"Mitigates spin-out encumbrance and key-person retention risks ({ocr_note}).",
            good_signal_vs_red_flag="Good: clean executed assignment deeds and vested FTE leads. Red flag: informal advisor-only core roles.",
        ),
        DiligenceQuestion(
            dimension="4. Financials, Team, IP & Governance",
            category="independent_verification",
            question=f"Stress-test 18-24 month cash runway and close missing artifacts: {', '.join(missing_categories) or 'none'}.",
            why_ask="Prevents financing cliff if uncontracted pipeline slips across parallel R&D tracks.",
            good_signal_vs_red_flag="Good: staged capex gates tied to revenue milestones. Red flag: aggressive burn assuming peak bookings.",
        ),
    ]

    top_10 = [
        {"rank": "1", "dimension": "Platform Squeeze", "question": spec.platform_squeeze_question, "signal": "Durable proprietary data/workflow moat defending against base-model absorption."},
        {"rank": "2", "dimension": "Unit Economics", "question": spec.unit_economics_question, "signal": "Cash-reconciled recurring revenue separated from legacy services & compute COGS."},
        {"rank": "3", "dimension": "Conflict Check", "question": f"Reconcile cross-document discrepancy: {conflict_note}.", "signal": "Primary verified record resolving self-reported vs. independent variance."},
        {"rank": "4", "dimension": "AI Moat", "question": f"Address layer-specific pitfall: {pitfall_0}.", "signal": "Controlled ablation across unseen tasks/targets vs. open baselines."},
        {"rank": "5", "dimension": "Delivery", "question": "Quantify true automated/unattended fraction vs. hidden human labor or outsourcing.", "signal": "End-to-end station cycle-time and operator log."},
        {"rank": "6", "dimension": "Data Flywheel", "question": "Verify size, legal ownership, and refresh rate of proprietary feedback data.", "signal": "Evidence that new deployments measurably improve model accuracy."},
        {"rank": "7", "dimension": "Competition", "question": "Show customer win/loss evidence against peers pitching matching module stacks.", "signal": "Independent customer repeat purchases and switching-cost proof."},
        {"rank": "8", "dimension": "Team", "question": "Confirm full-time commitment of AI and domain-expert leadership.", "signal": "Executed employment agreements and equity vesting."},
        {"rank": "9", "dimension": "IP & Legal", "question": f"Confirm clean IP assignment and regulatory compliance ({ocr_note}).", "signal": "Verified executed transfer deeds without encumbrance."},
        {"rank": "10", "dimension": "Runway", "question": "Stress-test cash burn across parallel R&D tracks if pipeline slips 6-12 months.", "signal": "Downside operating plan with explicit spend gates."},
    ]
    return questions, top_10


def _build_sdl_questions(
    project_id: str,
    conflicts: list[dict[str, Any]],
    missing_categories: list[str],
    top_citations: list[str],
) -> tuple[list[DiligenceQuestion], list[dict[str, str]]]:
    cit_ref = top_citations[0] if top_citations else "[citation pending]"
    conflict_note = (
        f"{conflicts[0]['metric']} varies across documents ({conflicts[0]['range']})"
        if conflicts
        else "secondary validation spread"
    )
    questions = [
        DiligenceQuestion(
            dimension="1. Domain & Competitive Landscape",
            category="team_discussion",
            question=f"How do metrics in {project_id} compare against current peer-reviewed baselines?",
            why_ask=f"Ensures fair comparison rather than legacy benchmarks. {cit_ref}",
            good_signal_vs_red_flag="Good: apples-to-apples delta. Red flag: outdated baseline comparison.",
            citations=[cit_ref],
        ),
        DiligenceQuestion(
            dimension="2. Technical Performance & Reproducibility",
            category="team_discussion",
            question=f"What experimental factors explain why {conflict_note}?",
            why_ask="Surfaces reproducibility gaps between lab coupons and scaled samples.",
            good_signal_vs_red_flag="Good: physical root cause identified. Red flag: ignoring variance.",
        ),
        DiligenceQuestion(
            dimension="3. Scale-Up & Deployment Readiness",
            category="independent_verification",
            question="Audit pilot yield losses and manual steps dominating end-to-end cycle time.",
            why_ask="Tests readiness for continuous unattended throughput.",
            good_signal_vs_red_flag="Good: measured cycle-time breakdown. Red flag: lab-only extrapolation.",
        ),
        DiligenceQuestion(
            dimension="4. Governance, Safety & Compliance",
            category="independent_verification",
            question=f"Verify FAIR provenance schema exports and missing artifacts: {', '.join(missing_categories) or 'none'}.",
            why_ask="Ensures reproducible data governance and operator safety.",
            good_signal_vs_red_flag="Good: schema-validated exports. Red flag: undocumented manual edits.",
        ),
    ]
    top_10 = [
        {"rank": str(i + 1), "dimension": q[0], "question": q[1], "signal": q[2]}
        for i, q in enumerate(
            [
                ("Technical", f"Reconcile conflicting measurements: {conflict_note}.", "Root-cause tied to sample geometry or protocol drift."),
                ("Technical", "Report replicate variance and failed-run distribution.", "Full campaign distribution, not champion sample only."),
                ("Scale-Up", "Quantify lab-to-pilot performance and yield delta.", "Engineering roadmap with measurable yield gates."),
                ("Domain", "Benchmark against recent open peer-reviewed baselines.", "Transparent apples-to-apples delta."),
                ("Automation", "Separate unattended steps from manual interventions.", "Station-level cycle-time breakdown."),
                ("FAIR Data", "Demonstrate end-to-end UUID provenance linkage.", "Schema-validated JSON export."),
                ("Economics", "Disclose dominant consumable and energy cost drivers.", "Audited pilot unit economics."),
                ("Safety", "Verify containment and toxicity mitigation data.", "Third-party safety verification."),
                ("Limits", "Identify physical bottlenecks outside optimization scope.", "Clear boundary analysis."),
                ("Data Room", f"Supply missing categories ({', '.join(missing_categories) or 'raw logs'}).", "Complete primary records."),
            ]
        )
    ]
    return questions, top_10


def run_deep_dive_workflow(
    mcp_service: ResearchMCPService,
    llm_provider: LLMProvider,
    project_id: str | None = None,
    topic: str | None = None,
    max_retries: int = 2,
    profile_name: str = "ai_vc_diligence",
    output_language: str = "en",
    subsector: str | None = None,
) -> WorkflowOutput:
    """Execute Workflow A: inventory, sub-sector classification, contradictions, 3-element checklist, Top-10, and request list."""
    if not mcp_service.index_store.chunks:
        mcp_service.ensure_indexed()

    profile = get_profile(profile_name)
    docs, missing_categories, ocr_docs, tier_breakdown = _inventory_project(
        mcp_service, project_id, profile
    )
    scope_label = project_id or "all_projects"
    query = topic or f"Comprehensive technical deep-dive, metrics, and cross-document contradictions for {scope_label}"

    agent = ResearchAgent(mcp_service, llm_provider, max_retries=max_retries)
    final_state = agent.run(
        query=query,
        project_id=project_id,
        workflow="deep_dive",
        profile=profile.name,
        output_language=output_language,
        top_k=6,
        use_memory=True,
        use_arxiv=True,
    )

    ev_map: dict[str, dict[str, Any]] = {
        str(c["chunk_id"]): c for c in (final_state.get("evidence") or []) if c.get("chunk_id")
    }
    sweep_filters = {"exclude_entity_scopes": ["comparable_peer"]} if profile.name == "ai_vc_diligence" else None
    sweep_hits = mcp_service.search_project_rag(
        query="ionic conductivity yield revenue turnaround margin PCE T80 discrepancy benchmark",
        project_id=project_id,
        top_k=8,
        filters=sweep_filters,
        mode="hybrid",
    )
    for hit in sweep_hits:
        ev_map.setdefault(str(hit["chunk_id"]), hit)

    evidence = list(ev_map.values())
    peer_evidence = list(final_state.get("peer_evidence") or [])
    memory_hits = list(final_state.get("memory_hits") or [])
    conflicts = detect_metric_conflicts(evidence, memory_hits=memory_hits)
    tier_audit = source_tier_audit(evidence + peer_evidence, final_state.get("draft_report", ""))
    citations = [
        str(c.get("citation_tag") or f"[{c['doc_name']} | {c['page_or_section']} | {c['chunk_id']}]")
        for c in evidence
    ]

    sub_info = classify_ai_subsector(evidence, project_id=project_id, query=query, override=subsector)
    spec: AISubsectorSpec = sub_info["spec"]
    request_list = _build_data_room_requests(missing_categories, ocr_docs, conflicts, spec)

    if profile.name == "ai_vc_diligence":
        questions, top_10 = _build_ai_vc_questions(
            scope_label, spec, conflicts, missing_categories, ocr_docs, citations
        )
    else:
        questions, top_10 = _build_sdl_questions(
            scope_label, conflicts, missing_categories, citations
        )

    md_lines = [
        f"# Pre-Meeting Diligence & Contradiction Pack: {scope_label}",
        "",
        f"**Profile:** `{profile.name}` | **Detected AI Layer:** `{spec.display_name}` (confidence={sub_info['confidence']})",
        "",
        "## 1. Data-Room Inventory & Blind-Spot Alert",
        "| Project | Document | Type | Category | Source Tier | Scope | Status | Chunks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in docs[:60]:
        md_lines.append(
            f"| {d['project_id']} | {d['doc_name']} | {d['doc_type']} | "
            f"{d.get('doc_category', 'general')} | {d.get('source_tier', '')} | "
            f"{d.get('entity_scope', '')} | {d.get('extraction_status', 'ok')} | {d['chunk_count']} |"
        )
    if len(docs) > 60:
        md_lines.append(f"| ... | ({len(docs) - 60} additional documents indexed) | ... | ... | ... | ... | ... | ... |")

    if tier_breakdown:
        md_lines.extend(
            [
                "",
                "**Source-Tier Breakdown:** "
                + ", ".join(f"`{k}`={v}" for k, v in tier_breakdown.items()),
            ]
        )
    if ocr_docs:
        md_lines.extend(
            [
                "",
                f"**OCR-Required Blind Spot ({len(ocr_docs)} scanned PDFs — manual visual review required):**",
            ]
        )
        for item in ocr_docs:
            md_lines.append(
                f"- `{item['doc_name']}` (category=`{item['doc_category']}`, pages={item['page_count']})"
            )
    if missing_categories:
        md_lines.extend(["", f"**Missing evidence categories:** {', '.join(missing_categories)}"])

    md_lines.extend(
        [
            "",
            "## 2. AI Stack Sub-Sector Classification & Layer-Specific Pitfalls",
            f"- **Primary Layer:** {spec.display_name} (`{spec.key}`)",
            f"- **Secondary Layer:** {sub_info['secondary_key'] or 'None'}",
            f"- **Typical Businesses:** {spec.typical_businesses}",
            f"- **Matched Signals:** {', '.join(sub_info['matched_signals']) or 'default'}",
            "",
            "**Core Layer Metrics:**",
        ]
    )
    for m in spec.key_metrics:
        md_lines.append(f"- {m}")
    md_lines.extend(["", "**Common Primary-Market Red-Flag Pitfalls:**"])
    for pf in spec.common_pitfalls:
        md_lines.append(f"- {pf}")

    md_lines.extend(["", "## 3. Cross-Document Contradiction & Claim-vs-Evidence Matrix"])
    if conflicts:
        md_lines.extend(
            ["| Metric | Observed Range | Documents / Sources | Tier Divergence | Severity |", "|---|---|---|---|---|"]
        )
        for cf in conflicts:
            sev = "High" if cf.get("tier_divergence") or len(cf.get("documents", [])) >= 2 else "Medium"
            docs_str = ", ".join(str(x) for x in cf.get("documents", [])[:4])
            div_flag = "YES (tier3 vs tier1)" if cf.get("tier_divergence") else "No"
            md_lines.append(f"| {cf['metric']} | {cf['range']} | {docs_str} | {div_flag} | {sev} |")
    else:
        md_lines.append("No cross-document numerical conflicts exceeded detection thresholds in retrieved chunks.")

    md_lines.extend(["", "### Grounded Evidence Synthesis", final_state.get("draft_report", "")])

    if peer_evidence:
        md_lines.extend(["", "### Isolated Comparable Peer Context (Excluded from Target Claims)"])
        for p_ch in peer_evidence[:4]:
            cit = p_ch.get("citation_tag") or f"[{p_ch['doc_name']} | {p_ch['page_or_section']} | {p_ch['chunk_id']}]"
            snippet = " ".join(str(p_ch.get("text", "")).split())[:180].rstrip(".")
            md_lines.append(f"- {snippet}. {cit}")

    md_lines.extend(["", "## 4. Four-Dimension Core Diligence Checklist"])
    by_dim: dict[str, list[DiligenceQuestion]] = {}
    for q in questions:
        by_dim.setdefault(q.dimension, []).append(q)
    for dim_name, q_list in by_dim.items():
        md_lines.extend(["", f"### {dim_name}"])
        for cat_label, cat_key in (
            ("**A. Management / Team Discussion Questions**", "team_discussion"),
            ("**B. Independent Verification Items**", "independent_verification"),
        ):
            subset = [q for q in q_list if q.category == cat_key]
            if not subset:
                continue
            md_lines.append(cat_label)
            for item in subset:
                md_lines.append(f"- **Question:** {item.question}")
                md_lines.append(f"  - *Why ask:* {item.why_ask}")
                md_lines.append(f"  - *Signal:* {item.good_signal_vs_red_flag}")

    md_lines.extend(
        [
            "",
            "## 5. Meeting Cheat Sheet: Top 10 Must-Verify Questions",
            "| Rank | Dimension | Core Question | Strong Evidence Signal |",
            "|---|---|---|---|",
        ]
    )
    for row in top_10:
        md_lines.append(f"| {row['rank']} | {row['dimension']} | {row['question']} | {row['signal']} |")

    md_lines.extend(
        [
            "",
            "## 6. Prioritized Data-Room Request List",
            "| Priority | Requested Artifact | Rationale |",
            "|---|---|---|",
        ]
    )
    for req in request_list:
        md_lines.append(f"| `{req.priority}` | {req.item} | {req.rationale} |")

    verdict_dict = final_state.get("critic_verdict")
    verdict = CriticVerdict.model_validate(verdict_dict) if verdict_dict else None
    mem_outcomes = [UpsertOutcome.model_validate(m) for m in (final_state.get("memory_updates") or [])]

    return WorkflowOutput(
        workflow="deep_dive",
        project_id=project_id,
        title=f"Pre-Meeting Diligence & Contradiction Pack: {scope_label}",
        markdown="\n".join(md_lines),
        structured_data={
            "profile": profile.name,
            "ai_subsector": {
                "primary_key": sub_info["primary_key"],
                "primary_name": sub_info["primary_name"],
                "secondary_key": sub_info["secondary_key"],
                "confidence": sub_info["confidence"],
                "matched_signals": sub_info["matched_signals"],
            },
            "documents": docs,
            "missing_categories": missing_categories,
            "ocr_required_documents": ocr_docs,
            "source_tier_breakdown": tier_breakdown,
            "source_tier_audit": tier_audit,
            "conflicts": conflicts,
            "diligence_questions": [q.model_dump() for q in questions],
            "top_10_questions": top_10,
            "data_room_requests": [r.model_dump() for r in request_list],
            "critic_iterations": int(final_state.get("iteration", 1)),
        },
        citations=citations,
        memory_updates=mem_outcomes,
        critic_verdict=verdict,
        episodic_run_id=final_state.get("episodic_run_id"),
    )
