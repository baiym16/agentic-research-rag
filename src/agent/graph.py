"""Compiled LangGraph closed-loop research state machine."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langgraph.graph import END, StateGraph

from mcp_server.server import ResearchMCPService
from src.agent.critic import detect_metric_conflicts, evaluate_draft, source_tier_audit
from src.agent.state import AgentState
from src.llm.client import LLMProvider, MockLLMProvider
from src.profiles import get_profile
from src.schemas import EpisodicRunRecord, HypothesisItem, KnowledgeRecord, ResearchPlan
from src.vc.subsectors import classify_ai_subsector

_ENTITY_METRIC_PATTERNS: list[tuple[str, str, re.Pattern[str], str]] = [
    ("LLZO-Ta", "ionic conductivity", re.compile(r"LLZO-Ta[^.\n]{0,90}?(\d+(?:\.\d+)?)\s*mS/cm", re.I), "mS/cm"),
    ("Cs0.15FA0.85PbI3", "optical bandgap", re.compile(r"(?:bandgap|Tauc)[^.\n]{0,40}?(\d+(?:\.\d+)?)\s*eV", re.I), "eV"),
    ("Cs0.15FA0.85PbI3", "T80 stability", re.compile(r"T80[^.\n]{0,45}?(\d+(?:\.\d+)?)\s*h\b", re.I), "h"),
]


def _default_plan(
    query: str,
    project_id: str | None,
    use_memory: bool,
    use_arxiv: bool,
    profile_name: str = "scientific_sdl",
) -> ResearchPlan:
    q_low = query.lower()
    sub_questions = [query]
    retrieval_queries = [query]

    if profile_name == "ai_vc_diligence":
        sub_info = classify_ai_subsector([], project_id=project_id, query=query)
        spec = sub_info["spec"]
        hypotheses = [
            HypothesisItem(
                hypothesis="Proprietary AI capability delivers measurable lift over public base models and open pipelines.",
                expected_evidence="Controlled ablation across multiple unseen tasks/targets with verified provenance.",
                falsification_signal="Single-benchmark result or comparable performance achievable with public tool wrappers.",
            ),
            HypothesisItem(
                hypothesis="Advertised automation and delivery throughput operate reproducibly without hidden manual labor.",
                expected_evidence="Independent partner/customer cycle-time logs and operator headcount per station.",
                falsification_signal="Heavy outsourced steps, low pilot yield, or high manual intervention rates.",
            ),
            HypothesisItem(
                hypothesis="Commercial traction reflects repeatable product revenue rather than legacy services or uncontracted LOIs.",
                expected_evidence="Signed production contracts, recognized revenue, cash collection, and repeat customer orders.",
                falsification_signal="Large gap between annual target, signed backlog, and collected cash.",
            ),
        ]
        sub_questions.extend(
            [
                "What proprietary AI model capabilities vs. third-party/open-source orchestration are evidenced?",
                "How do independent benchmarks, customer interviews, and delivery throughput compare against self-reported deck claims?",
                "What is the revenue quality across signed contracts, backlog, recognized revenue, and legacy services?",
                "What IP ownership, full-time domain team, burn runway, and peer differentiation risks exist?",
            ]
        )
        retrieval_queries.extend(
            [
                f"{query} model architecture benchmark validation open source",
                f"{query} automation delivery customer interview turnaround",
                f"{query} revenue contract order backlog cashflow margin",
                f"{query} patent license IP team resume valuation risk",
            ]
        )
        return ResearchPlan(
            objective=query,
            ai_subsector=spec.key,
            hypotheses=hypotheses,
            sub_questions=sub_questions,
            retrieval_queries=list(dict.fromkeys(retrieval_queries)),
            use_memory=use_memory,
            use_arxiv=use_arxiv,
            target_project_id=project_id,
        )
    elif "llzo" in q_low or "electrolyte" in q_low or "conductivity" in q_low:
        sub_questions.extend(
            [
                "What ionic conductivity and synthesis parameters are reported in lab ELNs?",
                "Do independent characterization or scale-up reports show discrepancies?",
            ]
        )
        retrieval_queries.extend(
            [
                "LLZO-Ta synthesis ionic conductivity ELN-2026-041",
                "Batch-S2 EIS characterization porosity discrepancy",
            ]
        )
    elif "perovskite" in q_low or "pce" in q_low or "t80" in q_low or "solvent" in q_low:
        sub_questions.extend(
            [
                "What PCE, bandgap, and T80 stability values are reported across cell and module tests?",
                "How do green solvents and Bayesian optimization affect performance trade-offs?",
            ]
        )
        retrieval_queries.extend(
            [
                "Cs0.15FA0.85PbI3 PCE cell mini-module T80 stability",
                "qEHVI green solvent DMSO GBL hazard trade-off",
            ]
        )
    else:
        sub_questions.append("What quantitative benchmarks and limitations are documented across projects?")
        retrieval_queries.append(f"{query} benchmark limitations metrics")

    return ResearchPlan(
        objective=query,
        sub_questions=sub_questions,
        retrieval_queries=list(dict.fromkeys(retrieval_queries)),
        use_memory=use_memory,
        use_arxiv=use_arxiv,
        target_project_id=project_id,
    )


def _try_llm_plan(
    llm_provider: LLMProvider,
    query: str,
    project_id: str | None,
    profile_name: str,
    use_memory: bool,
    use_arxiv: bool,
) -> ResearchPlan | None:
    if isinstance(llm_provider, MockLLMProvider):
        return None
    prompt = (
        f"Return strict JSON with keys 'sub_questions' (list of 3-5 strings) and "
        f"'retrieval_queries' (list of 3-5 concise search queries) for profile='{profile_name}', "
        f"project='{project_id or 'all'}', query='{query}'."
    )
    try:
        resp = llm_provider.complete(
            system_prompt="You are a structured research planner. Respond with raw JSON only.",
            user_prompt=prompt,
            temperature=0.0,
        )
        cleaned = re.sub(r"^```(?:json)?|```$", "", resp.content.strip(), flags=re.M).strip()
        data = json.loads(cleaned)
        sqs = [str(s).strip() for s in data.get("sub_questions", []) if str(s).strip()]
        rqs = [str(q).strip() for q in data.get("retrieval_queries", []) if str(q).strip()]
        if sqs and rqs:
            return ResearchPlan(
                objective=query,
                sub_questions=sqs[:5],
                retrieval_queries=list(dict.fromkeys([query, *rqs]))[:6],
                use_memory=use_memory,
                use_arxiv=use_arxiv,
                target_project_id=project_id,
            )
    except Exception:
        return None
    return None


def _format_evidence_prompt(
    query: str,
    iteration: int,
    evidence: list[dict[str, Any]],
    memory_hits: list[dict[str, Any]],
    arxiv_hits: list[dict[str, Any]],
    coverage_gap: str,
    peer_evidence: list[dict[str, Any]] | None = None,
) -> str:
    parts = [
        f"QUERY: {query}",
        f"ITERATION: {iteration}",
        f"COVERAGE_GAP: {coverage_gap or 'none'}",
        "",
        "EVIDENCE CHUNKS:",
    ]
    for i, ch in enumerate(evidence, start=1):
        cit = ch.get("citation_tag") or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]"
        tier = ch.get("source_tier", "tier2_independent_market")
        scope = ch.get("entity_scope", "target_entity")
        cat = ch.get("doc_category", "general")
        parts.append(
            f"[EVIDENCE {i}] CITATION={cit}\n"
            f"TIER={tier} SCOPE={scope} CATEGORY={cat}\n{ch['text']}"
        )
    parts.append("[END_EVIDENCE]")

    if peer_evidence:
        parts.append("")
        parts.append("COMPARABLE PEER BENCHMARKS (DO NOT CONFLATE WITH TARGET ENTITY):")
        for ch in peer_evidence[:4]:
            cit = ch.get("citation_tag") or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]"
            parts.append(f"- [PEER] {cit}: {' '.join(str(ch.get('text', '')).split())[:180]}")

    if memory_hits:
        parts.append("")
        for rec in memory_hits[:5]:
            parts.append(
                f"- [MEMORY] {rec['entity']} | {rec['metric_or_topic']} = {rec['value']} "
                f"(status={rec['status']}, v{rec['version']}, sources={rec.get('sources', [])})"
            )
    if arxiv_hits:
        parts.append("")
        for p in arxiv_hits[:4]:
            parts.append(f"- [ARXIV] arXiv:{p['paper_id']} ({p['published']}): {p['title']}")
    return "\n".join(parts)


def build_agent_graph(
    mcp_service: ResearchMCPService,
    llm_provider: LLMProvider,
    check_tone: bool = False,
) -> Any:
    """Compile the executable LangGraph state machine."""

    def planner_node(state: AgentState) -> dict[str, Any]:
        profile_name = str(state.get("profile") or "scientific_sdl")
        plan = _try_llm_plan(
            llm_provider=llm_provider,
            query=state["query"],
            project_id=state.get("project_id"),
            profile_name=profile_name,
            use_memory=state.get("use_memory", True),
            use_arxiv=state.get("use_arxiv", True),
        ) or _default_plan(
            query=state["query"],
            project_id=state.get("project_id"),
            use_memory=state.get("use_memory", True),
            use_arxiv=state.get("use_arxiv", True),
            profile_name=profile_name,
        )
        # Keep Iteration-1 retrieval deliberately focused (primary query only) so the
        # Critic loop genuinely triggers expansion/re-retrieval when secondary angles are missing.
        first_query = [plan.retrieval_queries[0]] if plan.retrieval_queries else [state["query"]]
        return {
            "plan": plan.model_dump(),
            "pending_queries": first_query,
            "executed_queries": [],
            "iteration": 0,
            "evidence": [],
            "peer_evidence": [],
            "memory_hits": [],
            "arxiv_hits": [],
            "tool_calls": [],
            "critic_history": [],
            "total_tokens": 0,
            "latency_ms": 0.0,
            "max_retries_reached": False,
        }

    def executor_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        iteration = int(state.get("iteration", 0)) + 1
        plan = ResearchPlan.model_validate(state["plan"])
        project_id = state.get("project_id")
        profile_name = str(state.get("profile") or "scientific_sdl")
        top_k = int(state.get("top_k", 5))

        queries_to_run = list(state.get("pending_queries") or [])
        executed = list(state.get("executed_queries") or [])
        tool_calls = list(state.get("tool_calls") or [])

        # Merge newly retrieved target-scoped chunks preserving order and uniqueness by chunk_id
        ev_map: dict[str, dict[str, Any]] = {
            str(c["chunk_id"]): c for c in (state.get("evidence") or []) if c.get("chunk_id")
        }
        peer_map: dict[str, dict[str, Any]] = {
            str(c["chunk_id"]): c for c in (state.get("peer_evidence") or []) if c.get("chunk_id")
        }
        target_filters = (
            {"exclude_entity_scopes": ["comparable_peer"]}
            if profile_name == "ai_vc_diligence"
            else None
        )

        for q in queries_to_run:
            if q in executed:
                continue
            fetch_k = top_k if iteration == 1 else max(top_k, 8)
            hits = mcp_service.search_project_rag(
                query=q,
                project_id=project_id,
                top_k=fetch_k,
                filters=target_filters,
                mode="hybrid",
            )
            executed.append(q)
            tool_calls.append(
                {
                    "iteration": iteration,
                    "tool": "search_project_rag",
                    "query": q,
                    "project_id": project_id,
                    "filters": target_filters,
                    "num_hits": len(hits),
                }
            )
            for h in hits:
                ev_map.setdefault(str(h["chunk_id"]), h)

        # In AI VC mode, fetch comparable peers separately so they never pollute target claims
        if profile_name == "ai_vc_diligence" and iteration == 1:
            peer_hits = mcp_service.search_project_rag(
                query=f"{state['query']} peer competitor benchmark",
                project_id=project_id,
                top_k=4,
                filters={"entity_scope": "comparable_peer"},
                mode="hybrid",
            )
            tool_calls.append(
                {
                    "iteration": iteration,
                    "tool": "search_project_rag",
                    "query": f"{state['query']} peer competitor benchmark",
                    "project_id": project_id,
                    "filters": {"entity_scope": "comparable_peer"},
                    "num_hits": len(peer_hits),
                }
            )
            for h in peer_hits:
                peer_map.setdefault(str(h["chunk_id"]), h)

        # On retry iterations, expand with remaining planned sub-queries for fuller coverage
        if iteration >= 2:
            for extra_q in plan.retrieval_queries:
                if extra_q in executed:
                    continue
                hits = mcp_service.search_project_rag(
                    query=extra_q,
                    project_id=project_id,
                    top_k=max(top_k, 6),
                    filters=target_filters,
                    mode="hybrid",
                )
                executed.append(extra_q)
                tool_calls.append(
                    {
                        "iteration": iteration,
                        "tool": "search_project_rag",
                        "query": extra_q,
                        "project_id": project_id,
                        "filters": target_filters,
                        "num_hits": len(hits),
                    }
                )
                for h in hits:
                    ev_map.setdefault(str(h["chunk_id"]), h)

        memory_hits = list(state.get("memory_hits") or [])
        if plan.use_memory and iteration == 1:
            memory_hits = mcp_service.query_memory(query=state["query"], project_id=project_id, limit=8)
            tool_calls.append(
                {
                    "iteration": iteration,
                    "tool": "query_memory",
                    "query": state["query"],
                    "num_hits": len(memory_hits),
                }
            )

        arxiv_hits = list(state.get("arxiv_hits") or [])
        if plan.use_arxiv and (iteration == 1 or not arxiv_hits):
            arxiv_hits = mcp_service.search_arxiv(query=state["query"], max_results=3)
            tool_calls.append(
                {
                    "iteration": iteration,
                    "tool": "search_arxiv",
                    "query": state["query"],
                    "num_hits": len(arxiv_hits),
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "iteration": iteration,
            "pending_queries": [],
            "executed_queries": executed,
            "tool_calls": tool_calls,
            "evidence": list(ev_map.values()),
            "peer_evidence": list(peer_map.values()),
            "memory_hits": memory_hits,
            "arxiv_hits": arxiv_hits,
            "latency_ms": round(float(state.get("latency_ms", 0.0)) + elapsed_ms, 2),
        }

    def synthesizer_node(state: AgentState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 1))
        evidence = list(state.get("evidence") or [])
        peer_evidence = list(state.get("peer_evidence") or [])
        memory_hits = list(state.get("memory_hits") or [])
        arxiv_hits = list(state.get("arxiv_hits") or [])
        profile = get_profile(str(state.get("profile") or "scientific_sdl"))
        output_lang = str(state.get("output_language") or "en").lower()

        system_prompt = profile.system_prompt
        if output_lang == "zh" and not isinstance(llm_provider, MockLLMProvider):
            system_prompt += (
                " Write the analytical narrative in concise, objective Simplified Chinese "
                "while preserving all inline citation tags verbatim."
            )

        # Identify whether iteration 1 has an unverified cross-document coverage gap
        coverage_gap = ""
        if iteration == 1:
            distinct_docs = {c.get("doc_name") for c in evidence}
            if len(distinct_docs) < 5:
                coverage_gap = "secondary characterization and scale-up discrepancies"

        user_prompt = _format_evidence_prompt(
            query=state["query"],
            iteration=iteration,
            evidence=evidence,
            memory_hits=memory_hits,
            arxiv_hits=arxiv_hits,
            coverage_gap=coverage_gap,
            peer_evidence=peer_evidence,
        )
        resp = llm_provider.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        total_tokens = int(state.get("total_tokens", 0)) + resp.total_tokens
        total_latency = round(float(state.get("latency_ms", 0.0)) + resp.latency_ms, 2)

        conflicts = detect_metric_conflicts(evidence, memory_hits=memory_hits)
        tier_audit = source_tier_audit(evidence + peer_evidence, resp.content)
        updates: dict[str, Any] = {
            "draft_report": resp.content,
            "draft_structured": {
                "conflicts": conflicts,
                "evidence_count": len(evidence),
                "peer_evidence_count": len(peer_evidence),
                "source_tier_audit": tier_audit,
            },
            "total_tokens": total_tokens,
            "latency_ms": total_latency,
        }
        if iteration == 1:
            updates["first_pass_draft"] = resp.content
            updates["first_pass_tokens"] = total_tokens
            updates["first_pass_latency_ms"] = total_latency
        return updates

    def critic_node(state: AgentState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 1))
        max_retries = int(state.get("max_retries", 2))
        plan = ResearchPlan.model_validate(state["plan"])
        profile = get_profile(str(state.get("profile") or "scientific_sdl"))
        combined_ev = list(state.get("evidence") or []) + list(state.get("peer_evidence") or [])
        verdict = evaluate_draft(
            draft=state.get("draft_report", ""),
            evidence=combined_ev,
            plan=plan,
            iteration=iteration,
            memory_hits=list(state.get("memory_hits") or []),
            check_tone=check_tone or profile.non_advocacy,
            non_advocacy=profile.non_advocacy,
        )
        history = list(state.get("critic_history") or [])
        history.append(verdict.model_dump())

        updates: dict[str, Any] = {
            "critic_verdict": verdict.model_dump(),
            "critic_history": history,
            "pending_queries": verdict.retry_queries if not verdict.passed else [],
        }
        if iteration == 1:
            updates["first_pass_verdict"] = verdict.model_dump()
        if not verdict.passed and iteration > max_retries:
            updates["max_retries_reached"] = True
        return updates

    def route_after_critic(state: AgentState) -> str:
        verdict = state.get("critic_verdict") or {}
        iteration = int(state.get("iteration", 1))
        max_retries = int(state.get("max_retries", 2))
        if not verdict.get("passed", False) and iteration <= max_retries and verdict.get("retry_queries"):
            return "executor"
        return "memory_updater"

    def memory_updater_node(state: AgentState) -> dict[str, Any]:
        evidence = list(state.get("evidence") or [])
        verdict = state.get("critic_verdict") or {}
        plan = state.get("plan") or {}
        memory_updates: list[dict[str, Any]] = []

        # Only persist extracted facts when critic passed or at least retrieved evidence exists
        if evidence and verdict.get("passed", False):
            seen_pairs: set[tuple[str, str, str]] = set()
            for ch in evidence:
                pid = str(ch.get("project_id", state.get("project_id") or "global"))
                cit = ch.get("citation_tag") or f"[{ch['doc_name']} | {ch['page_or_section']} | {ch['chunk_id']}]"
                text = str(ch.get("text", ""))
                for entity, metric, regex, unit in _ENTITY_METRIC_PATTERNS:
                    m = regex.search(text)
                    if not m:
                        continue
                    val_num = m.group(1)
                    val_str = f"{val_num} {unit}"
                    key = (entity, metric, val_str)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    rec = KnowledgeRecord(
                        project_id=pid,
                        entity=entity,
                        metric_or_topic=metric,
                        value=val_str,
                        claim=f"{entity} {metric} recorded as {val_str} in {ch.get('doc_name', '')}.",
                        sources=[cit],
                        confidence=0.82,
                    )
                    outcome = mcp_service.upsert_memory(rec.model_dump())
                    memory_updates.append(outcome)

        reasons = [iss.get("description", "") for iss in verdict.get("issues", [])][:5]
        run_record = EpisodicRunRecord(
            workflow=state.get("workflow", "query"),
            project_id=state.get("project_id"),
            query=state["query"],
            plan=list(plan.get("sub_questions", [])),
            tool_calls=list(state.get("tool_calls") or []),
            critic_iterations=int(state.get("iteration", 1)),
            critic_passed=bool(verdict.get("passed", False)),
            critic_reasons=reasons,
            summary=str(verdict.get("summary", "")),
            total_tokens=int(state.get("total_tokens", 0)),
            latency_ms=float(state.get("latency_ms", 0.0)),
        )
        run_id = mcp_service.memory_store.log_episodic_run(run_record)
        return {"memory_updates": memory_updates, "episodic_run_id": run_id}

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("memory_updater", memory_updater_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"executor": "executor", "memory_updater": "memory_updater"},
    )
    graph.add_edge("memory_updater", END)
    return graph.compile()


class ResearchAgent:
    """High-level wrapper around the compiled LangGraph research state machine."""

    def __init__(
        self,
        mcp_service: ResearchMCPService,
        llm_provider: LLMProvider,
        max_retries: int = 2,
        check_tone: bool = False,
    ) -> None:
        self.mcp_service = mcp_service
        self.llm_provider = llm_provider
        self.max_retries = max_retries
        self.graph = build_agent_graph(mcp_service, llm_provider, check_tone=check_tone)

    def run(
        self,
        query: str,
        project_id: str | None = None,
        workflow: str = "query",
        profile: str = "ai_vc_diligence",
        output_language: str = "en",
        top_k: int = 5,
        use_memory: bool = True,
        use_arxiv: bool = True,
        max_retries: int | None = None,
    ) -> AgentState:
        """Execute a full closed-loop research run and return the final state."""
        if not self.mcp_service.index_store.chunks:
            self.mcp_service.ensure_indexed()
        initial_state: AgentState = {
            "query": query,
            "workflow": workflow,
            "project_id": project_id,
            "profile": profile,
            "output_language": output_language,
            "top_k": top_k,
            "use_memory": use_memory,
            "use_arxiv": use_arxiv,
            "max_retries": self.max_retries if max_retries is None else max_retries,
        }
        return self.graph.invoke(initial_state)
