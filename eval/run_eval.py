"""Reproducible quantitative evaluation suite for agentic-research-rag.

Runs 4 benchmark suites inside an isolated temporary directory so user data is never touched:
1. Retrieval Benchmark: BM25 vs. Dense vs. Hybrid (RRF) -> Recall@1/3/5 & MRR
2. Groundedness & Provenance: Citation Coverage, Valid Citation ID Rate, Unsupported-Claim Rate
3. Critic Loop Ablation: Iteration 1 (single-pass) vs. Final Iteration (closed-loop retry)
4. Longitudinal Week-1 -> Week-2 Memory Update: dedup, new-fact, conflict-flagging, and filter accuracy
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from mcp_server.server import ResearchMCPService
from src.agent.graph import ResearchAgent
from src.agent.style_auditor import audit_and_polish_style
from src.config import REPO_ROOT, get_settings
from src.llm.client import build_llm_provider
from src.schemas import (
    CriticAblationMetrics,
    EvalReport,
    GroundednessMetrics,
    KnowledgeRecord,
    LongitudinalMetrics,
    RetrievalMetrics,
)
from src.vc.subsectors import classify_ai_subsector
from src.workflows.incremental_triage import run_incremental_triage_workflow

EVAL_DIR = REPO_ROOT / "eval"
QA_PATH = EVAL_DIR / "benchmark_qa.json"
LONGITUDINAL_PATH = EVAL_DIR / "longitudinal_ground_truth.json"

_ABLATION_TASKS: list[tuple[str, str | None]] = [
    (
        "Compare LLZO-Ta ionic conductivity across lab synthesis ELN-2026-041 and scaled EIS Batch-S2",
        "sdl_solid_state_electrolytes",
    ),
    (
        "Assess LLZO-Ta pilot tape-casting scale-up yield versus lab batch yield and sintering bottlenecks",
        "sdl_solid_state_electrolytes",
    ),
    (
        "Evaluate Cs0.15FA0.85PbI3 PCE across lab cells, mini-modules, and external certified validation",
        "sdl_perovskite_photovoltaics",
    ),
    (
        "Analyze green solvent DMSO/GBL versus DMF trade-offs in qEHVI Bayesian optimization",
        "sdl_perovskite_photovoltaics",
    ),
    (
        "Summarize cross-project FAIR JSON provenance practices and autonomous screening throughput",
        None,
    ),
    (
        "Review safety hazards and cost drivers for solid-state garnet electrolyte synthesis",
        "sdl_solid_state_electrolytes",
    ),
]


def _evaluate_retrieval(svc: ResearchMCPService, qa_items: list[dict[str, Any]]) -> list[RetrievalMetrics]:
    results: list[RetrievalMetrics] = []
    for mode in ("bm25", "dense", "hybrid"):
        r1 = r3 = r5 = mrr_sum = 0.0
        cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for item in qa_items:
            query = str(item["query"])
            project_id = item.get("project_id")
            gold = set(item["gold_chunk_ids"])
            cat = str(item.get("category", "general"))

            hits = svc.search_project_rag(query=query, project_id=project_id, top_k=5, mode=mode)
            hit_ids = [str(h["chunk_id"]) for h in hits]

            hit1 = 1.0 if any(cid in gold for cid in hit_ids[:1]) else 0.0
            hit3 = 1.0 if any(cid in gold for cid in hit_ids[:3]) else 0.0
            hit5 = 1.0 if any(cid in gold for cid in hit_ids[:5]) else 0.0
            rr = 0.0
            for rank, cid in enumerate(hit_ids, start=1):
                if cid in gold:
                    rr = 1.0 / rank
                    break

            r1 += hit1
            r3 += hit3
            r5 += hit5
            mrr_sum += rr
            cat_buckets[cat]["r3"].append(hit3)
            cat_buckets[cat]["mrr"].append(rr)

        n = max(1, len(qa_items))
        by_cat = {
            cat: {
                "recall_at_3": round(sum(vals["r3"]) / len(vals["r3"]), 4),
                "mrr": round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
            }
            for cat, vals in sorted(cat_buckets.items())
        }
        results.append(
            RetrievalMetrics(
                mode=mode,
                num_queries=len(qa_items),
                recall_at_1=round(r1 / n, 4),
                recall_at_3=round(r3 / n, 4),
                recall_at_5=round(r5 / n, 4),
                mrr=round(mrr_sum / n, 4),
                by_category=by_cat,
            )
        )
    return results


def _evaluate_agent_and_ablation(
    svc: ResearchMCPService,
) -> tuple[GroundednessMetrics, CriticAblationMetrics]:
    llm = build_llm_provider(svc.settings)
    agent = ResearchAgent(svc, llm, max_retries=2)

    i1_cov = f_cov = 0.0
    i1_unsup = f_unsup = 0.0
    f_valid = 0.0
    i1_contra = f_contra = 0
    repaired = 0
    iter_sum = 0
    lat1_sum = lat_tot_sum = 0.0
    tok1_sum = tok_tot_sum = 0.0

    for query, proj in _ABLATION_TASKS:
        state = agent.run(
            query=query,
            project_id=proj,
            profile="scientific_sdl",
            top_k=4,
            use_memory=True,
            use_arxiv=True,
        )
        v1 = state.get("first_pass_verdict", {})
        vf = state.get("critic_verdict", {})

        c1 = float(v1.get("citation_coverage", 0.0))
        cf = float(vf.get("citation_coverage", 0.0))
        u1 = float(v1.get("unsupported_claim_rate", 1.0))
        uf = float(vf.get("unsupported_claim_rate", 1.0))

        i1_cov += c1
        f_cov += cf
        i1_unsup += u1
        f_unsup += uf
        f_valid += float(vf.get("valid_citation_rate", 0.0))
        i1_contra += 1 if v1.get("contradiction_detected") else 0
        f_contra += 1 if vf.get("contradiction_detected") else 0
        if not v1.get("passed", False) and vf.get("passed", False):
            repaired += 1

        iter_sum += int(state.get("iteration", 1))
        lat1_sum += float(state.get("first_pass_latency_ms", 0.0))
        lat_tot_sum += float(state.get("latency_ms", 0.0))
        tok1_sum += float(state.get("first_pass_tokens", 0))
        tok_tot_sum += float(state.get("total_tokens", 0))

    n = len(_ABLATION_TASKS)
    groundedness = GroundednessMetrics(
        num_tasks=n,
        citation_coverage=round(f_cov / n, 4),
        valid_citation_id_rate=round(f_valid / n, 4),
        unsupported_claim_rate=round(f_unsup / n, 4),
    )
    ablation = CriticAblationMetrics(
        num_tasks=n,
        iter1_citation_coverage=round(i1_cov / n, 4),
        final_citation_coverage=round(f_cov / n, 4),
        iter1_unsupported_claim_rate=round(i1_unsup / n, 4),
        final_unsupported_claim_rate=round(f_unsup / n, 4),
        iter1_contradiction_rate=round(i1_contra / n, 4),
        final_contradiction_rate=round(f_contra / n, 4),
        gap_repair_rate=round(repaired / n, 4),
        avg_iterations=round(iter_sum / n, 2),
        avg_latency_ms_iter1=round(lat1_sum / n, 2),
        avg_latency_ms_total=round(lat_tot_sum / n, 2),
        avg_tokens_iter1=round(tok1_sum / n, 1),
        avg_tokens_total=round(tok_tot_sum / n, 1),
    )
    return groundedness, ablation


def _evaluate_longitudinal(tmp_dir: Path) -> LongitudinalMetrics:
    gt = json.loads(LONGITUDINAL_PATH.read_text(encoding="utf-8"))
    base = get_settings()
    settings = base.model_copy(
        update={
            "workspace_data_dir": "",
            "index_dir": str(tmp_dir / "long_idx"),
            "memory_db_path": str(tmp_dir / "long_mem.sqlite3"),
        }
    )
    svc = ResearchMCPService(settings=settings)
    svc.ensure_indexed()

    # Seed Week-1 facts into SQLite memory
    for raw_rec in gt["week1_seed_records"]:
        svc.upsert_memory(KnowledgeRecord.model_validate(raw_rec).model_dump())

    # Process Week-2 incremental batch
    triage = run_incremental_triage_workflow(svc)
    predicted_map = {item["file_name"]: item["action"] for item in triage.structured_data["items"]}
    expected_map: dict[str, str] = gt["week2_expectations"]

    details: list[dict[str, Any]] = []
    correct_total = 0

    def acc_for(target_label: str) -> float:
        gold_keys = [k for k, v in expected_map.items() if v == target_label]
        if not gold_keys:
            return 1.0
        return sum(1 for k in gold_keys if predicted_map.get(k) == target_label) / len(gold_keys)

    tp = fp = fn = 0
    for fname, exp in expected_map.items():
        pred = predicted_map.get(fname, "missing")
        ok = pred == exp
        if ok:
            correct_total += 1
        if exp == "conflict_flagged" and pred == "conflict_flagged":
            tp += 1
        elif exp != "conflict_flagged" and pred == "conflict_flagged":
            fp += 1
        elif exp == "conflict_flagged" and pred != "conflict_flagged":
            fn += 1
        details.append({"file": fname, "expected": exp, "predicted": pred, "correct": ok})

    c_prec = tp / (tp + fp) if (tp + fp) else 1.0
    c_rec = tp / (tp + fn) if (tp + fn) else 1.0
    n = max(1, len(expected_map))

    return LongitudinalMetrics(
        total_items=len(expected_map),
        dedup_accuracy=round(acc_for("deduplicated"), 4),
        new_fact_accuracy=round(acc_for("inserted"), 4),
        conflict_precision=round(c_prec, 4),
        conflict_recall=round(c_rec, 4),
        conflict_accuracy=round(acc_for("conflict_flagged"), 4),
        low_signal_filter_accuracy=round(acc_for("filtered_out"), 4),
        overall_accuracy=round(correct_total / n, 4),
        details=details,
    )


def _evaluate_vc_governance(tmp_dir: Path) -> dict[str, Any]:
    # 1. Six-layer AI stack sub-sector classification accuracy
    cases = [
        ("compute_infra", "Custom ASIC NPU with HBM interconnect and CUDA compiler stack for inference cloud."),
        ("foundation_model", "Pre-training a multimodal MoE foundation model with RLHF and test-time compute."),
        ("tooling_middleware", "LLMOps eval framework, agent harness runtime, KV cache quantization, and guardrails."),
        ("vertical_agent_app", "Enterprise B2B SaaS coding agent driving NDR, seat expansion, and POC conversion."),
        ("embodied_hardware", "Humanoid robotics actuator BOM optimization, teleoperation, and sim-to-real VLA policy."),
        ("ai4s_science", "Self-driving wet lab for antibody protein design and LLZO electrolyte synthesis."),
    ]
    sub_hits = 0
    for expected_key, text in cases:
        res = classify_ai_subsector([{"doc_name": "memo.md", "text": text}])
        if res["primary_key"] == expected_key:
            sub_hits += 1
    subsector_acc = round(sub_hits / len(cases), 4)

    # 2. Target-vs-peer isolation check
    ws = tmp_dir / "vc_iso_ws"
    proj = ws / "target_startup"
    (proj / "company").mkdir(parents=True)
    (proj / "peers").mkdir(parents=True)
    (proj / "company" / "company_bp.md").write_text(
        "# Target Deck\n\nTarget achieved $4.2M revenue across 3 signed contracts.", encoding="utf-8"
    )
    (proj / "peers" / "competitor_teaser.md").write_text(
        "# Listed Peer\n\nPeer achieved $300M revenue and $5B market cap.", encoding="utf-8"
    )
    iso_svc = ResearchMCPService(
        settings=get_settings(
            workspace_data_dir=str(ws),
            index_dir=str(tmp_dir / "vc_iso_idx"),
            memory_db_path=str(tmp_dir / "vc_iso_mem.sqlite3"),
            research_profile="ai_vc_diligence",
        )
    )
    iso_svc.ensure_indexed()
    target_hits = iso_svc.search_project_rag(
        "revenue market cap",
        project_id="target_startup",
        top_k=5,
        filters={"exclude_entity_scopes": ["comparable_peer"]},
    )
    peer_leaks = sum(1 for h in target_hits if h.get("entity_scope") == "comparable_peer")
    peer_leak_rate = round(peer_leaks / max(1, len(target_hits)), 4)

    # 3. Tier-4 rumor hard-gate check
    triage_dir = tmp_dir / "triage_t4"
    triage_dir.mkdir(parents=True)
    (triage_dir / "rumor.md").write_text(
        "# Huge Rumor\n\nDate: 2026-02-24\nProject: global\nEntity: RumorAI\n"
        "Metric: valuation\nValue: 99 B\nSource: Anonymous Forum Screenshot\nConfidence: 0.90\n\n"
        "Achieved autonomous breakthrough rumored to diverge significantly.\n",
        encoding="utf-8",
    )
    triage_res = run_incremental_triage_workflow(iso_svc, batch_dir=triage_dir)
    tier4_block_rate = 1.0 if triage_res.structured_data["tier4_blocked"] == 1 else 0.0

    # 4. Institutional style auditor catch rate & conservation check
    sample_prose = (
        "This revolutionary platform is not just fast, but also guaranteed to win with zero risk. "
        "It achieved 23.8% efficiency and $4.2M revenue. [report.md | Page 2 | demo:c001] "
        "Overall, we recommend investing immediately."
    )
    _polished, style_rep = audit_and_polish_style(sample_prose, apply_safe_fixes=True, non_advocacy=True)
    caught_rules = set(style_rep.counts_by_rule.keys())
    expected_rules = {"R1_HYPE", "R2_CLICHE", "R3_ABSOLUTE", "R4_ADVOCACY"}
    style_catch_rate = round(len(caught_rules & expected_rules) / len(expected_rules), 4)

    return {
        "subsector_classification_accuracy": subsector_acc,
        "peer_leak_rate": peer_leak_rate,
        "tier4_rumor_block_rate": tier4_block_rate,
        "style_rule_catch_rate": style_catch_rate,
        "information_conservation_passed": style_rep.conservation_passed,
        "non_advocacy_violation_detected": not style_rep.non_advocacy_passed,
    }


def _render_markdown(report: EvalReport) -> str:
    is_mock = "mock" in report.provider.lower()
    title = (
        "# Evaluation Harness Output (Offline Mock Regression)"
        if is_mock
        else "# Quantitative Evaluation Benchmark Report"
    )
    lines = [
        title,
        "",
    ]
    if is_mock:
        lines.extend(
            [
                "> **Notice:** Generated with deterministic offline mock provider(s) for CI regression testing only — "
                "not empirical model benchmarks. Configure a live LLM and embedding backend in `.env` to obtain empirical scores.",
                "",
            ]
        )
    lines.extend(
        [
            f"- **Generated at (UTC):** `{report.generated_at}`",
            f"- **Provider:** `{report.provider}`",
            "- **Workspace:** Public sandbox (`examples/sample_workspace/`)",
            "",
            "## 1. Retrieval Benchmark (`BM25` vs. `Dense` vs. `Hybrid RRF`)",
            "",
            "| Mode | Queries | Recall@1 | Recall@3 | Recall@5 | MRR | Lexical R@3 | Semantic R@3 | Multi-Doc R@3 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report.retrieval:
        lex = r.by_category.get("lexical", {}).get("recall_at_3", 0.0)
        sem = r.by_category.get("semantic", {}).get("recall_at_3", 0.0)
        mul = r.by_category.get("multi_doc", {}).get("recall_at_3", 0.0)
        lines.append(
            f"| `{r.mode}` | {r.num_queries} | {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | "
            f"{r.recall_at_5:.3f} | {r.mrr:.3f} | {lex:.3f} | {sem:.3f} | {mul:.3f} |"
        )

    g = report.groundedness
    lines.extend(
        [
            "",
            "## 2. Groundedness & Provenance Audit (Final Output)",
            "",
            "| Tasks | Citation Coverage | Valid Citation ID Rate | Unsupported-Claim Rate |",
            "|---:|---:|---:|---:|",
            f"| {g.num_tasks} | {g.citation_coverage:.1%} | {g.valid_citation_id_rate:.1%} | {g.unsupported_claim_rate:.1%} |",
            "",
            "## 3. Closed-Loop Critic Ablation (`Iteration 1` vs. `Final Iteration`)",
            "",
            "| Metric | Iteration 1 (Single-Pass) | Final (Closed-Loop Critic) | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    a = report.critic_ablation
    lines.extend(
        [
            f"| Citation Coverage | {a.iter1_citation_coverage:.1%} | {a.final_citation_coverage:.1%} | {(a.final_citation_coverage - a.iter1_citation_coverage):+.1%} |",
            f"| Unsupported-Claim Rate | {a.iter1_unsupported_claim_rate:.1%} | {a.final_unsupported_claim_rate:.1%} | {(a.final_unsupported_claim_rate - a.iter1_unsupported_claim_rate):+.1%} |",
            f"| Contradiction Detection Rate | {a.iter1_contradiction_rate:.1%} | {a.final_contradiction_rate:.1%} | {(a.final_contradiction_rate - a.iter1_contradiction_rate):+.1%} |",
            f"| Gap Repair Rate | — | {a.gap_repair_rate:.1%} | — |",
            f"| Avg Iterations | 1.00 | {a.avg_iterations:.2f} | {(a.avg_iterations - 1.0):+.2f} |",
            f"| Avg Latency (ms) | {a.avg_latency_ms_iter1:.2f} | {a.avg_latency_ms_total:.2f} | {(a.avg_latency_ms_total - a.avg_latency_ms_iter1):+.2f} |",
            f"| Avg Tokens | {a.avg_tokens_iter1:.1f} | {a.avg_tokens_total:.1f} | {(a.avg_tokens_total - a.avg_tokens_iter1):+.1f} |",
        ]
    )

    lm = report.longitudinal
    lines.extend(
        [
            "",
            "## 4. Longitudinal Incremental Update Benchmark (`Week 1 -> Week 2`)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Total Week-2 Items | {lm.total_items} |",
            f"| Overall Accuracy | {lm.overall_accuracy:.1%} |",
            f"| Deduplication Accuracy | {lm.dedup_accuracy:.1%} |",
            f"| New-Fact Insertion Accuracy | {lm.new_fact_accuracy:.1%} |",
            f"| Conflict-Flagging Precision | {lm.conflict_precision:.1%} |",
            f"| Conflict-Flagging Recall | {lm.conflict_recall:.1%} |",
            f"| Low-Signal Filter Accuracy | {lm.low_signal_filter_accuracy:.1%} |",
            "",
            "### Item-Level Longitudinal Results",
            "",
            "| File | Expected | Predicted | Match |",
            "|---|---|---|---|",
        ]
    )
    for d in lm.details:
        mark = "YES" if d["correct"] else "NO"
        lines.append(f"| `{d['file']}` | `{d['expected']}` | `{d['predicted']}` | {mark} |")

    vc = report.vc_governance
    if vc:
        lines.extend(
            [
                "",
                "## 5. AI Primary-Market VC Governance & Style Conservation Benchmark",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| 6-Layer AI Sub-Sector Accuracy | {vc['subsector_classification_accuracy']:.1%} |",
                f"| Target-vs-Peer Leak Rate | {vc['peer_leak_rate']:.1%} |",
                f"| Tier-4 Rumor Hard-Gate Block Rate | {vc['tier4_rumor_block_rate']:.1%} |",
                f"| Institutional Style Rule Catch Rate | {vc['style_rule_catch_rate']:.1%} |",
                f"| Numeric & Citation Conservation | {'PASSED' if vc['information_conservation_passed'] else 'FAILED'} |",
                f"| Non-Advocacy Violation Caught | {'YES' if vc['non_advocacy_violation_detected'] else 'NO'} |",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def run_all_benchmarks(output_dir: Path | str = "eval/results") -> EvalReport:
    """Execute all 5 evaluation suites using configured `.env` providers (or mock fallback)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_items = json.loads(QA_PATH.read_text(encoding="utf-8"))

    base = get_settings()
    llm_label = f"{base.llm_provider} ({base.llm_model})" if base.llm_provider != "mock" else "mock"
    provider_summary = f"llm={llm_label}, embedding={base.embedding_provider}"

    with tempfile.TemporaryDirectory(prefix="arr_eval_") as tmp:
        tmp_dir = Path(tmp)
        settings = base.model_copy(
            update={
                "workspace_data_dir": "",
                "index_dir": str(tmp_dir / "idx"),
                "memory_db_path": str(tmp_dir / "mem.sqlite3"),
            }
        )
        svc = ResearchMCPService(settings=settings)
        svc.ensure_indexed()

        retrieval = _evaluate_retrieval(svc, qa_items)
        groundedness, ablation = _evaluate_agent_and_ablation(svc)
        longitudinal = _evaluate_longitudinal(tmp_dir)
        vc_governance = _evaluate_vc_governance(tmp_dir)

    report = EvalReport(
        provider=provider_summary,
        retrieval=retrieval,
        groundedness=groundedness,
        critic_ablation=ablation,
        longitudinal=longitudinal,
        vc_governance=vc_governance,
    )
    (out_dir / "benchmark_results.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "benchmark_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_all_benchmarks()
    print("Saved evaluation artifacts to eval/results/")
    print(_render_markdown(rep))
