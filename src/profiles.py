"""Domain research profiles separating scientific SDL workflows from AI primary-market VC diligence."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ResearchProfile:
    """Declarative domain profile configuring planning, audits, checklists, and report chapters."""

    name: str
    display_name: str
    required_categories: dict[str, tuple[str, ...]]
    report_sections: list[tuple[str, str, str]]  # (heading, keyword_hint, scope_hint)
    system_prompt: str
    non_advocacy: bool = False
    disallowed_verdict_terms: tuple[str, ...] = field(default_factory=tuple)


SCIENTIFIC_SDL_PROFILE = ResearchProfile(
    name="scientific_sdl",
    display_name="Scientific & Self-Driving Labs Research",
    required_categories={
        "protocol_or_eln": ("eln", "protocol", "synthesis", "recipe"),
        "independent_benchmark": ("benchmark", "validation", "characterization", "certified", "report"),
        "tabular_metrics": ("csv", "xlsx", "xls", "metrics", "screening"),
        "scaleup_or_roadmap": ("scaleup", "roadmap", "pilot", "plan", "slides"),
    },
    report_sections=[
        ("1. Executive Summary", "key metrics throughput performance summary", "target_entity"),
        (
            "2. Technical & Experimental Assessment",
            "protocol synthesis characterization conductivity efficiency stability",
            "target_entity",
        ),
        (
            "3. Comparative Benchmarks & Literature Context",
            "benchmark comparison baseline bayesian optimization",
            "any",
        ),
        ("4. Scale-Up & Operational Constraints", "scale-up pilot yield bottleneck cost safety", "target_entity"),
        (
            "5. Key Risks & Open Questions",
            "contradiction discrepancy degradation contamination limitation",
            "target_entity",
        ),
    ],
    system_prompt=(
        "You are an objective scientific and technical research analyst. "
        "Cite every factual claim inline using the exact tag [doc_name | page_or_section | chunk_id]. "
        "Never invent numbers or citations. Explicitly note cross-document discrepancies when present."
    ),
    non_advocacy=False,
)

AI_VC_DILIGENCE_PROFILE = ResearchProfile(
    name="ai_vc_diligence",
    display_name="AI Primary-Market VC Diligence & Industry Evaluation",
    required_categories={
        "company_deck": ("company_deck", "bp", "pitch", "deck", "proposal"),
        "financial_commercial": ("financial_commercial", "revenue", "contract", "order", "datapack", "audit"),
        "interview_external": ("interview_external", "customer", "client", "partner", "expert"),
        "technical_product": ("benchmark_validation", "eln_experiment", "technical_product", "model", "architecture"),
        "ip_legal": ("ip_legal", "patent", "license", "transfer", "legal"),
        "comparable_peer": ("comparable_peer", "peer", "competitor"),
        "team_bio": ("team_bio", "resume", "cv", "founder"),
    },
    report_sections=[
        ("1. Company Overview & Value-Chain Position", "overview founded team positioning upstream downstream", "target_entity"),
        (
            "2. Product, AI Architecture & Technical Moat Assessment",
            "model agent architecture benchmark validation automation workflow moat limitation",
            "target_entity",
        ),
        (
            "3. Market Calibration & Competitive Landscape",
            "market cagr sizing peer competitor positioning convergence differentiation",
            "peer_and_macro",
        ),
        (
            "4. Commercial Traction & Valuation Reference",
            "revenue contract order backlog margin cashflow valuation multiple comparable ps pe",
            "any",
        ),
        (
            "5. Structured Risk Assessment",
            "risk discrepancy barrier delivery commercialization ip team burn dilution",
            "target_entity",
        ),
    ],
    system_prompt=(
        "You are an independent primary-market technology investment analyst writing an objective industry evaluation. "
        "Distinguish strictly between tier1_primary_verified evidence (audited financials, signed contracts, patents, "
        "customer interviews, peer-reviewed benchmarks), tier2_independent_market context (industry reports, peers), "
        "and tier3_self_reported claims (company decks, management interviews, forecasts). "
        "Never conflate comparable_peer metrics with target_entity performance. "
        "Cite every factual claim inline using the exact tag [doc_name | page_or_section | chunk_id]. "
        "Maintain calibrated, non-promotional tone and NEVER emit 'recommend investing', 'strong buy', or 'do not invest' verdicts."
    ),
    non_advocacy=True,
    disallowed_verdict_terms=(
        "recommend investing",
        "recommend to invest",
        "should invest",
        "strong buy",
        "do not invest",
        "avoid investing",
        "must invest",
    ),
)

PROFILES: dict[str, ResearchProfile] = {
    SCIENTIFIC_SDL_PROFILE.name: SCIENTIFIC_SDL_PROFILE,
    AI_VC_DILIGENCE_PROFILE.name: AI_VC_DILIGENCE_PROFILE,
}


def get_profile(name: str | None) -> ResearchProfile:
    """Resolve a research profile by name, defaulting to ``scientific_sdl``."""
    key = (name or "scientific_sdl").strip().lower()
    if key in PROFILES:
        return PROFILES[key]
    raise ValueError(f"Unknown research profile '{name}'. Choose from: {sorted(PROFILES.keys())}")
