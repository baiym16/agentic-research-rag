"""Workflow B — Modular Industry Evaluation Report Synthesis, Cross-Chapter, Style & Citation Audit."""

from __future__ import annotations

from typing import Any

from mcp_server.server import ResearchMCPService
from src.agent.critic import detect_metric_conflicts, extract_cited_chunk_ids, source_tier_audit
from src.agent.graph import ResearchAgent
from src.agent.style_auditor import audit_and_polish_style
from src.llm.client import LLMProvider, MockLLMProvider
from src.profiles import get_profile
from src.schemas import CriticVerdict, UpsertOutcome, WorkflowOutput
from src.vc.subsectors import AISubsectorSpec, classify_ai_subsector


def _select_section_chunks(
    scope_hint: str,
    kw_list: list[str],
    target_evidence: list[dict[str, Any]],
    peer_evidence: list[dict[str, Any]],
    macro_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if scope_hint == "peer_and_macro":
        pool = peer_evidence + macro_evidence
        if not pool:
            pool = target_evidence
    elif scope_hint == "any":
        pool = target_evidence + peer_evidence + macro_evidence
    else:
        pool = target_evidence or macro_evidence

    ranked = sorted(
        pool,
        key=lambda ch: sum(1 for kw in kw_list if kw in str(ch.get("text", "")).lower()),
        reverse=True,
    )
    return ranked[:3]


def _check_cross_chapter_consistency(
    chapter_texts: dict[str, str],
    evidence_map: dict[str, dict[str, Any]],
    conflicts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify peer isolation in Chapter 2 and risk reflection in Chapter 5."""
    ch2_text = chapter_texts.get("2.", "")
    ch5_text = chapter_texts.get("5.", "")

    peer_leaks_in_ch2: list[str] = []
    for cid in extract_cited_chunk_ids(ch2_text):
        meta = evidence_map.get(cid)
        if meta and meta.get("entity_scope") == "comparable_peer":
            peer_leaks_in_ch2.append(cid)

    uncovered_conflicts: list[str] = []
    ch5_low = ch5_text.lower()
    for cf in conflicts:
        metric = str(cf.get("metric", "")).lower()
        key_token = metric.split("_")[0] if metric else ""
        if key_token and key_token not in ch5_low and "discrepanc" not in ch5_low:
            uncovered_conflicts.append(metric)

    passed = len(peer_leaks_in_ch2) == 0 and len(uncovered_conflicts) == 0
    return {
        "passed": passed,
        "peer_leaks_in_chapter2": peer_leaks_in_ch2,
        "uncovered_conflicts_in_chapter5": uncovered_conflicts,
    }


def run_report_synthesis_workflow(
    mcp_service: ResearchMCPService,
    llm_provider: LLMProvider,
    project_id: str | None = None,
    topic: str | None = None,
    max_retries: int = 2,
    profile_name: str = "ai_vc_diligence",
    output_language: str = "en",
    subsector: str | None = None,
) -> WorkflowOutput:
    """Execute Workflow B: 5-chapter institutional report with cross-chapter, style & provenance audits."""
    if not mcp_service.index_store.chunks:
        mcp_service.ensure_indexed()

    profile = get_profile(profile_name)
    scope_label = project_id or "cross_project_portfolio"
    default_title = (
        f"Primary-Market AI Industry Evaluation Draft: {scope_label}"
        if profile.name == "ai_vc_diligence"
        else f"Structured Technical Evaluation Report: {scope_label}"
    )
    title = topic or default_title

    agent = ResearchAgent(
        mcp_service,
        llm_provider,
        max_retries=max_retries,
        check_tone=True,
    )
    final_state = agent.run(
        query=title,
        project_id=project_id,
        workflow="report_synthesis",
        profile=profile.name,
        output_language=output_language,
        top_k=8,
        use_memory=True,
        use_arxiv=True,
    )

    evidence = list(final_state.get("evidence") or [])
    peer_evidence = list(final_state.get("peer_evidence") or [])
    memory_hits = list(final_state.get("memory_hits") or [])
    arxiv_hits = list(final_state.get("arxiv_hits") or [])
    conflicts = detect_metric_conflicts(evidence, memory_hits=memory_hits)

    sub_info = classify_ai_subsector(evidence, project_id=project_id, query=title, override=subsector)
    spec: AISubsectorSpec = sub_info["spec"]

    # Check if external customer/partner verification is absent (emit scope disclaimer)
    has_external_interview = any(
        d.get("doc_category") == "interview_external"
        for proj in mcp_service.list_projects()
        if not project_id or proj["project_id"] == project_id
        for d in proj.get("documents", [])
    )

    macro_evidence: list[dict[str, Any]] = []
    if profile.name == "ai_vc_diligence":
        macro_evidence = mcp_service.search_project_rag(
            query=f"{scope_label} market size growth policy regulation",
            project_id=project_id,
            top_k=4,
            filters={"entity_scope": "industry_macro"},
            mode="hybrid",
        )

    target_evidence = [c for c in evidence if c.get("entity_scope") != "comparable_peer"]
    all_evidence_map: dict[str, dict[str, Any]] = {}
    for ch in target_evidence + peer_evidence + macro_evidence:
        if ch.get("chunk_id"):
            all_evidence_map[str(ch["chunk_id"])] = ch

    header_lines: list[str] = [f"# {title}", ""]
    if profile.name == "ai_vc_diligence":
        header_lines.append(f"**AI Stack Classification:** {spec.display_name} (`{spec.key}`)")
        if not has_external_interview:
            header_lines.append(
                "> Scope note: No independent external customer/partner interview logs were detected in the "
                "indexed data room; technical and commercial assertions rely on currently indexed written records."
            )
        header_lines.append("")

    sections_md: list[str] = []
    chapter_texts: dict[str, str] = {}
    all_citations: list[str] = []

    for heading, keywords, scope_hint in profile.report_sections:
        ch_prefix = heading[:2]
        chosen = _select_section_chunks(
            scope_hint=scope_hint,
            kw_list=keywords.split(),
            target_evidence=target_evidence,
            peer_evidence=peer_evidence,
            macro_evidence=macro_evidence,
        )
        ch_lines: list[str] = [f"## {heading}"]
        if not chosen:
            ch_lines.append("No matching evidence chunks were retrieved for this section.")
        elif not isinstance(llm_provider, MockLLMProvider):
            prompt_blocks = []
            for idx, ch in enumerate(chosen, start=1):
                cit = str(ch.get("citation_tag") or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]")
                prompt_blocks.append(
                    f"[EVIDENCE {idx}] CITATION={cit} TIER={ch.get('source_tier')} SCOPE={ch.get('entity_scope')}\n{ch['text']}"
                )
            sys_prompt = profile.system_prompt
            if output_language.lower() == "zh":
                sys_prompt += (
                    " Write in concise, objective Simplified Chinese while keeping inline citation tags verbatim."
                )
            resp = llm_provider.complete(
                system_prompt=sys_prompt,
                user_prompt=f"Draft section '{heading}' strictly from these chunks:\n\n" + "\n\n".join(prompt_blocks),
                temperature=0.0,
            )
            ch_lines.append(resp.content.strip())
            for ch in chosen:
                all_citations.append(
                    str(ch.get("citation_tag") or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]")
                )
        else:
            for ch in chosen:
                cit = str(
                    ch.get("citation_tag")
                    or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]"
                )
                all_citations.append(cit)
                snippet = " ".join(str(ch.get("text", "")).split())[:220].rstrip(".")
                ch_lines.append(f"- {snippet}. {cit}")

        if ch_prefix == "2." and profile.name == "ai_vc_diligence":
            ch_lines.extend(["", "**Layer-Specific Watch-Outs & Verification Boundaries:**"])
            for pf in spec.common_pitfalls[:3]:
                ch_lines.append(f"- {pf}")

        if ch_prefix == "3.":
            if profile.name == "ai_vc_diligence" and (peer_evidence or macro_evidence):
                ch_lines.extend(
                    [
                        "",
                        "| Source | Scope | Tier | Evidence Summary |",
                        "|---|---|---|---|",
                    ]
                )
                for pch in (peer_evidence + macro_evidence)[:4]:
                    short = " ".join(str(pch.get("text", "")).split())[:90]
                    ch_lines.append(
                        f"| {pch.get('doc_name', '')} | `{pch.get('entity_scope', '')}` | "
                        f"`{pch.get('source_tier', '')}` | {short}... |"
                    )
            if arxiv_hits:
                ch_lines.extend(["", "**External Literature References:**"])
                for p in arxiv_hits[:3]:
                    ch_lines.append(f"- arXiv:{p['paper_id']} ({p['published']}): {p['title']} — {p['url']}")

        if ch_prefix == "5." and conflicts:
            ch_lines.extend(["", "**Flagged Cross-Document Discrepancies:**"])
            for cf in conflicts:
                tier_note = " [tier3 vs tier1 divergence]" if cf.get("tier_divergence") else ""
                ch_lines.append(
                    f"- {cf['metric']} ranges across {cf['range']} across "
                    f"{', '.join(str(x) for x in cf['documents'][:4])}{tier_note}."
                )

        chapter_texts[ch_prefix] = "\n".join(ch_lines)
        sections_md.extend([*ch_lines, ""])

    raw_report = "\n".join([*header_lines, *sections_md])
    clean_report, style_report = audit_and_polish_style(
        raw_report,
        apply_safe_fixes=True,
        non_advocacy=profile.non_advocacy,
    )

    cited_ids = extract_cited_chunk_ids(clean_report)
    valid_ids = set(all_evidence_map.keys())
    valid_cited = [cid for cid in cited_ids if cid in valid_ids]
    invalid_cited = [cid for cid in cited_ids if cid not in valid_ids]
    citation_integrity = len(valid_cited) / len(cited_ids) if cited_ids else 0.0

    tier_stats = source_tier_audit(list(all_evidence_map.values()), clean_report)
    consistency = _check_cross_chapter_consistency(chapter_texts, all_evidence_map, conflicts)

    verdict_dict = final_state.get("critic_verdict")
    verdict = CriticVerdict.model_validate(verdict_dict) if verdict_dict else None
    audit_summary: dict[str, Any] = {
        "profile": profile.name,
        "ai_subsector": sub_info["primary_key"],
        "total_inline_citations": len(cited_ids),
        "valid_citation_count": len(valid_cited),
        "invalid_citation_ids": sorted(set(invalid_cited)),
        "citation_integrity_rate": round(citation_integrity, 4),
        "source_tier_audit": tier_stats,
        "cross_chapter_consistency": consistency,
        "style_audit": style_report.model_dump(exclude={"issues"}),
        "non_advocacy_passed": style_report.non_advocacy_passed,
        "tone_adjustments": style_report.applied_fixes,
        "conflict_count": len(conflicts),
        "critic_passed": verdict.passed if verdict else False,
        "critic_iterations": int(final_state.get("iteration", 1)),
    }

    audit_md = [
        "---",
        "## Citation, Source-Tier, Cross-Chapter & Style Audit Summary",
        f"- Profile: `{profile.name}` | AI Sub-Sector: `{spec.key}`",
        f"- Inline citations verified: {len(valid_cited)} / {len(cited_ids)} ({citation_integrity:.1%})",
        f"- Invalid citation IDs: {len(invalid_cited)}",
        f"- Source-tier citation counts: {tier_stats['tier_counts']}",
        f"- Entity-scope citation counts: {tier_stats['scope_counts']}",
        f"- Cross-chapter consistency: {'PASSED' if consistency['passed'] else 'REVIEW'} "
        f"(peer_leaks_ch2={len(consistency['peer_leaks_in_chapter2'])}, "
        f"uncovered_conflicts_ch5={len(consistency['uncovered_conflicts_in_chapter5'])})",
        f"- Institutional style & conservation: issues={style_report.total_issues}, "
        f"fixes={len(style_report.applied_fixes)}, conservation={'PASSED' if style_report.conservation_passed else 'FAILED'}",
        f"- Non-advocacy check: {'PASSED' if style_report.non_advocacy_passed else 'VIOLATION'}",
        f"- Cross-document discrepancies surfaced: {len(conflicts)}",
        f"- Critic loop result: {'PASSED' if audit_summary['critic_passed'] else 'NEEDS_REVIEW'} "
        f"(iterations={audit_summary['critic_iterations']})",
    ]
    full_markdown = clean_report + "\n".join(audit_md)
    mem_outcomes = [UpsertOutcome.model_validate(m) for m in (final_state.get("memory_updates") or [])]

    return WorkflowOutput(
        workflow="report_synthesis",
        project_id=project_id,
        title=title,
        markdown=full_markdown,
        structured_data={
            "audit": audit_summary,
            "conflicts": conflicts,
            "fair_summary": {
                "scope": scope_label,
                "profile": profile.name,
                "ai_subsector": spec.key,
                "section_count": len(profile.report_sections),
                "unique_citations": sorted(set(all_citations)),
                "source_tier_audit": tier_stats,
                "cross_chapter_consistency": consistency,
                "style_audit": style_report.model_dump(exclude={"issues"}),
                "conflicts": conflicts,
            },
        },
        citations=sorted(set(all_citations)),
        memory_updates=mem_outcomes,
        critic_verdict=verdict,
        episodic_run_id=final_state.get("episodic_run_id"),
    )
