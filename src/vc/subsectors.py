"""Six-layer AI stack sub-sector classifier, benchmarks, pitfalls, and diligence checklists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AISubsectorSpec:
    """Domain-specific primary-market VC diligence rubric for one layer of the AI stack."""

    key: str
    display_name: str
    typical_businesses: str
    key_metrics: tuple[str, ...]
    common_pitfalls: tuple[str, ...]
    platform_squeeze_question: str
    unit_economics_question: str
    required_data_room_items: tuple[tuple[str, str, str], ...]  # (priority, item, rationale)
    keyword_signals: tuple[str, ...]


AI_SUBSECTORS: dict[str, AISubsectorSpec] = {
    "compute_infra": AISubsectorSpec(
        key="compute_infra",
        display_name="Compute & AI Infrastructure",
        typical_businesses="AI chips, interconnects, optics, GPU clusters, inference clouds",
        key_metrics=(
            "Utilization rate and reserved capacity (%)",
            "Cost per million tokens / FLOPs vs. incumbent GPU",
            "Software compiler coverage and model-porting turnaround",
            "Tape-out yield, supply-chain lead time, and capex payback",
        ),
        common_pitfalls=(
            "Peak theoretical TOPS quoted instead of real end-to-end LLM throughput",
            "Hidden CUDA/compiler porting friction limiting enterprise adoption",
            "Capex depreciation outpacing customer contract duration",
            "Single-supplier foundry, HBM, or export-control concentration risk",
        ),
        platform_squeeze_question=(
            "How does your unit inference economics and software stack defend against incumbent "
            "hyperscaler custom silicon and next-generation GPU price drops?"
        ),
        unit_economics_question=(
            "Break down gross margin, rack utilization, depreciation schedule, and net cash payback "
            "per deployed node under conservative pricing."
        ),
        required_data_room_items=(
            ("P0", "Independent kernel/LLM inference benchmarks vs. incumbent GPUs", "Verify real throughput vs. peak TOPS"),
            ("P0", "GPU/hardware asset register, depreciation policy, and lease terms", "Reconcile capex intensity and margin"),
            ("P1", "Customer credit profiles, utilization logs, and multi-year take-or-pay contracts", "Validate demand durability"),
        ),
        keyword_signals=(
            "asic", "npu", "gpu", "hbm", "cuda", "tape-out", "wafer", "interconnect",
            "optical module", "cluster", "inference cloud", "flops", "tops", "rack",
        ),
    ),
    "foundation_model": AISubsectorSpec(
        key="foundation_model",
        display_name="Foundation & Vertical Base Models",
        typical_businesses="General LLMs, reasoning/multimodal/video/world models, vertical base models",
        key_metrics=(
            "Controlled open-benchmark delta vs. frontier closed & open baselines",
            "Pre-training/post-training compute burn and runway months",
            "API revenue growth, token volume, and gross margin after inference cost",
            "Proprietary data uniqueness and renewal cycle",
        ),
        common_pitfalls=(
            "Comparing headline evals against outdated versions of frontier or open models",
            "Benchmark contamination or cherry-picked internal test sets",
            "Escalating training capex without proportional commercial payback",
            "Weak retention once open-weight models match 90% of capability at lower cost",
        ),
        platform_squeeze_question=(
            "If open-weight foundation models close the gap within 6-12 months, what durable advantage "
            "prevents pricing compression to marginal inference cost?"
        ),
        unit_economics_question=(
            "Separate training R&D burn from serving COGS; what is gross margin per million tokens "
            "and monthly cash burn at planned parameter scale?"
        ),
        required_data_room_items=(
            ("P0", "Third-party blind eval methodology, test-set hashes, and baseline versions", "Audit eval validity and contamination risk"),
            ("P0", "Compute expenditure schedule, reserved cluster contracts, and runway model", "Stress-test cash burn vs. milestones"),
            ("P1", "Training data provenance, licensing documentation, and compliance filings", "Verify copyright and regulatory clearance"),
        ),
        keyword_signals=(
            "pre-training", "foundation model", "base model", "rlhf", "sft", "moe",
            "test-time compute", "multimodal", "world model", "parameter", "weights",
        ),
    ),
    "tooling_middleware": AISubsectorSpec(
        key="tooling_middleware",
        display_name="AI Tooling, Data & Middleware",
        typical_businesses="Data/synthetic pipelines, inference optimization, vector DBs, agent harnesses, eval/security",
        key_metrics=(
            "Developer retention, active deployments, and production API volume",
            "Latency/cost reduction verified in production vs. baseline stack",
            "Gross margin and net dollar retention (NDR)",
            "Switching cost and cross-model portability",
        ),
        common_pitfalls=(
            "Thin feature layer likely to be absorbed natively by cloud or model providers",
            "High open-source adoption failing to convert into paid enterprise contracts",
            "Evaluation/observability revenue tied strictly to experimental budgets",
            "Heavy forward-deployed customization masking as software ARR",
        ),
        platform_squeeze_question=(
            "Which parts of your middleware roadmap are most likely to be bundled natively by "
            "foundation-model APIs or cloud hyperscalers over the next 12-18 months?"
        ),
        unit_economics_question=(
            "What share of revenue is recurring self-serve/enterprise software vs. non-recurring "
            "integration services, and what is your gross margin excluding support engineers?"
        ),
        required_data_room_items=(
            ("P0", "Production customer telemetry, cohort retention, and open-source conversion metrics", "Separate usage hype from paying stickiness"),
            ("P1", "Architecture dependency matrix and open-source license inventory", "Identify upstream platform and IP risks"),
            ("P1", "Customer case logs showing before/after latency or cost delta", "Verify reproducible value delivery"),
        ),
        keyword_signals=(
            "mlops", "llmops", "vector database", "harness", "runtime", "sandbox",
            "synthetic data", "annotation", "kv cache", "quantization", "observability",
            "eval framework", "guardrail",
        ),
    ),
    "vertical_agent_app": AISubsectorSpec(
        key="vertical_agent_app",
        display_name="AI Applications & Enterprise Agents",
        typical_businesses="Vertical B2B SaaS, coding/workflow/enterprise agents, consumer AI products",
        key_metrics=(
            "POC-to-production conversion rate and net dollar retention (NDR)",
            "Paid seats/usage vs. registered/trial users",
            "Gross margin net of third-party LLM token & compute costs",
            "Task completion accuracy and human-review fallback rate",
        ),
        common_pitfalls=(
            "Thin prompt/UI wrapper vulnerable to next-generation base-model absorption",
            "Low gross margin caused by heavy inference spend or hidden human operators",
            "Conflating pilot LOIs or framework agreements with recurring recognized revenue",
            "Weak proprietary data feedback loop across customer deployments",
        ),
        platform_squeeze_question=(
            "When the next generation of foundation models ships native tool-use and long-context "
            "capabilities, which layers of your application remain defensible?"
        ),
        unit_economics_question=(
            "Disclose LLM API/compute COGS and human-in-the-loop QA cost per completed customer task, "
            "plus gross margin across signed production contracts."
        ),
        required_data_room_items=(
            ("P0", "Cohort revenue schedule separating LOIs, signed backlog, recognized revenue, and cash collected", "Test revenue quality and repeatability"),
            ("P0", "Unit-cost breakdown of LLM tokens, cloud hosting, and manual QA per task", "Verify real software gross margin"),
            ("P1", "Production usage logs and independent customer reference contacts", "Validate retention and ROI vs. POC"),
        ),
        keyword_signals=(
            "saas", "copilot", "workflow", "crm", "erp", "b2b", "enterprise agent",
            "coding agent", "customer support", "seat", "ndr", "arr", "poc",
        ),
    ),
    "embodied_hardware": AISubsectorSpec(
        key="embodied_hardware",
        display_name="Embodied AI & Intelligent Hardware",
        typical_businesses="Robotics, autonomous driving, dexterous hands, edge AI terminals",
        key_metrics=(
            "Real-world task success rate and MTBF outside staged demos",
            "Bill of materials (BOM), mass-production yield, and gross margin",
            "Cost per hour of teleop/real-world data collection and sim-to-real gap",
            "Paid pilot deployments vs. exhibition/grant units",
        ),
        common_pitfalls=(
            "Edited lab demo videos overstating autonomous generalization and recovery",
            "Hardware BOM and field-maintenance costs eroding deployment payback",
            "Data-collection bottlenecks preventing scaling across unstructured environments",
            "Slow safety certification and customer integration cycles",
        ),
        platform_squeeze_question=(
            "How do your embodied policy models and hardware cost curve withstand commoditization "
            "of open VLA models and low-cost actuator supply chains?"
        ),
        unit_economics_question=(
            "Detail unit BOM at current vs. 10k-unit scale, field-service downtime cost, and customer "
            "payback period replacing incumbent labor or automation."
        ),
        required_data_room_items=(
            ("P0", "Unedited continuous deployment logs (success rate, interventions, MTBF)", "Separate real autonomy from staged demos"),
            ("P0", "BOM cost breakdown, supplier list, and pilot manufacturing yield data", "Assess gross margin and scale readiness"),
            ("P1", "Data-collection volume, teleop cost, and safety certification timeline", "Evaluate scaling bottlenecks"),
        ),
        keyword_signals=(
            "robot", "robotics", "humanoid", "actuator", "vla", "sim2real", "sim-to-real",
            "teleoperation", "autonomous driving", "lidar", "bom", "dexterous", "edge device",
        ),
    ),
    "ai4s_science": AISubsectorSpec(
        key="ai4s_science",
        display_name="AI for Science & Self-Driving Labs",
        typical_businesses="AI drug/protein design, materials discovery, scientific foundation models, autonomous labs",
        key_metrics=(
            "Independent wet-lab/physical hit rate and replicate variance across unseen targets",
            "Incremental lift vs. public scientific models and automated tool pipelines",
            "Proprietary experimental dataset scale, quality, and IP ownership",
            "Platform/CRO service revenue vs. milestone/pipeline value and cycle time",
        ),
        common_pitfalls=(
            "Single-target competition or in-silico wins extrapolated to general platform superiority",
            "Conflating outsourced CRO work or manual station operators with full autonomy",
            "Low-differentiation pipeline crowded with validated targets lacking biology edge",
            "Unclear university spin-out IP assignment or part-time academic core leadership",
        ),
        platform_squeeze_question=(
            "How much of your scientific performance stems from proprietary models/data versus "
            "orchestrating open-source structure predictors and public foundation-model agents?"
        ),
        unit_economics_question=(
            "Split historical revenue between legacy/CRO services, platform licenses, and milestones; "
            "quantify per-round wet-lab validation cost, external outsourcing share, and cash runway."
        ),
        required_data_room_items=(
            ("P0", "Controlled ablation vs. public open-source baselines on unseen targets/compositions", "Prove incremental AI moat"),
            ("P0", "Executed IP assignment/university transfer deeds and patent register", "Verify clean spin-out ownership"),
            ("P0", "Signed contracts, revenue recognition schedule, and cash collection ledger", "Separate pipeline hype from real traction"),
            ("P1", "Raw wet-lab ELN/characterization logs, replicate variance, and failed runs", "Assess reproducibility beyond champion samples"),
            ("P1", "Automation station cycle-time breakdown and headcount per workcell", "Verify true unattended lab fraction"),
        ),
        keyword_signals=(
            "protein", "antibody", "electrolyte", "perovskite", "llzo", "bandgap", "t80",
            "pce", "sintering", "wet-lab", "wet lab", "eln", "self-driving", "materials",
            "molecule", "target", "assay", "xrd", "eis", "qehvi", "garnet", "biologics",
            "drug discovery", "synthesis",
        ),
    ),
}


def get_subsector_spec(key: str | None) -> AISubsectorSpec:
    """Return a sub-sector spec by key, defaulting to ``ai4s_science``."""
    cleaned = (key or "ai4s_science").strip().lower()
    if cleaned in AI_SUBSECTORS:
        return AI_SUBSECTORS[cleaned]
    raise ValueError(f"Unknown AI sub-sector '{key}'. Choose from: {sorted(AI_SUBSECTORS.keys())}")


def classify_ai_subsector(
    evidence: list[dict[str, Any]],
    project_id: str | None = None,
    query: str = "",
    override: str | None = None,
) -> dict[str, Any]:
    """Classify a project into one of 6 AI stack layers with optional secondary layer."""
    if override:
        spec = get_subsector_spec(override)
        return {
            "primary_key": spec.key,
            "primary_name": spec.display_name,
            "secondary_key": None,
            "confidence": 1.0,
            "matched_signals": ["explicit_override"],
            "spec": spec,
        }

    corpus_parts = [project_id or "", query]
    for ch in evidence[:20]:
        corpus_parts.append(str(ch.get("doc_name", "")))
        corpus_parts.append(str(ch.get("text", ""))[:500])
    hay = " ".join(corpus_parts).lower()

    scores: list[tuple[int, str, list[str]]] = []
    for key, spec in AI_SUBSECTORS.items():
        matched = [sig for sig in spec.keyword_signals if sig in hay]
        if matched:
            scores.append((len(matched), key, matched))

    if not scores:
        spec = AI_SUBSECTORS["vertical_agent_app"]
        return {
            "primary_key": spec.key,
            "primary_name": spec.display_name,
            "secondary_key": None,
            "confidence": 0.35,
            "matched_signals": [],
            "spec": spec,
        }

    scores.sort(key=lambda item: item[0], reverse=True)
    top_count, top_key, top_signals = scores[0]
    total_hits = sum(c for c, _, _ in scores)
    secondary_key = scores[1][1] if len(scores) > 1 and scores[1][0] >= max(2, top_count // 2) else None
    spec = AI_SUBSECTORS[top_key]
    return {
        "primary_key": top_key,
        "primary_name": spec.display_name,
        "secondary_key": secondary_key,
        "confidence": round(min(0.98, 0.45 + 0.50 * (top_count / max(1, total_hits))), 2),
        "matched_signals": top_signals[:8],
        "spec": spec,
    }
