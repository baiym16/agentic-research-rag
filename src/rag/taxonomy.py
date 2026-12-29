"""Data-room document taxonomy, evidence source-tiering, and entity-scope classification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Built-in 100% English rules evaluated after any user-supplied private DOMAIN_TAXONOMY_FILE.
# Patterns starting with "re:" are evaluated as regex; others are matched case-insensitively.
# Matching runs against the relative path *below* the top-level project_id directory so a
# project name like "ai_bio_startup" never misclassifies every file inside it as team_bio.
_BUILTIN_RULES: list[tuple[tuple[str, ...], str, str, str]] = [
    (
        ("comparable", "peer", "competitor", "teaser"),
        "comparable_peer",
        "tier2_independent_market",
        "comparable_peer",
    ),
    (
        ("industry", "market_report", "brokerage", "sector", "research_report"),
        "industry_research",
        "tier2_independent_market",
        "industry_macro",
    ),
    (
        ("policy", "regulation", "regulatory", "guideline", "re:\\bfda\\b", "re:\\bnmpa\\b"),
        "policy_regulatory",
        "tier1_primary_verified",
        "industry_macro",
    ),
    (
        (
            "patent",
            "intellectual_property",
            "license",
            "transfer_agreement",
            "legal",
            "re:(?:^|[/_\\-.])ip(?:[/_\\-.]|$)",
            "cn20",
            "us20",
            "wo20",
        ),
        "ip_legal",
        "tier1_primary_verified",
        "target_entity",
    ),
    (
        (
            "customer_interview",
            "client_interview",
            "partner_interview",
            "vendor_interview",
            "expert_interview",
            "dd_customer",
        ),
        "interview_external",
        "tier1_primary_verified",
        "target_entity",
    ),
    (
        ("use_of_funds", "budget", "forecast", "financial_plan"),
        "financial_commercial",
        "tier3_self_reported",
        "target_entity",
    ),
    (
        (
            "contract",
            "order",
            "revenue",
            "financial",
            "datapack",
            "audit",
            "cashflow",
            "cost",
        ),
        "financial_commercial",
        "tier1_primary_verified",
        "target_entity",
    ),
    (
        (
            "benchmark",
            "validation",
            "characterization",
            "certified",
            "round-robin",
            "re:\\beis\\b",
            "arxiv",
            "paper",
        ),
        "benchmark_validation",
        "tier1_primary_verified",
        "target_entity",
    ),
    (
        (
            "re:(?:^|[/_\\-.])eln(?:[/_\\-.]|$)",
            "protocol",
            "synthesis",
            "experiment",
            "wetlab",
            "wet_lab",
            "assay",
            "pipeline_data",
        ),
        "eln_experiment",
        "tier1_primary_verified",
        "target_entity",
    ),
    (
        (
            "re:(?:^|[/_\\-.])bp(?:[/_\\-.]|$)",
            "pitch",
            "deck",
            "intro",
            "overview",
            "roadmap",
            "slides",
            "proposal",
        ),
        "company_deck",
        "tier3_self_reported",
        "target_entity",
    ),
    (
        (
            "resume",
            "re:(?:^|[/_\\-.])cv(?:[/_\\-.]|$)",
            "re:(?:^|[/_\\-.])bio(?:[/_\\-.]|$)",
            "re:(?:^|[/_\\-.])team(?:[/_\\-.]|$)",
            "founder_bio",
        ),
        "team_bio",
        "tier2_independent_market",
        "target_entity",
    ),
    (
        ("management_interview", "founder_interview", "interview", "meeting_note"),
        "interview_management",
        "tier3_self_reported",
        "target_entity",
    ),
    (
        ("evaluation_report", "ic_memo", "investment_memo"),
        "prior_output",
        "tier2_independent_market",
        "target_entity",
    ),
]


def _matches_pattern(hay: str, pattern: str) -> bool:
    pat = pattern.lower().strip()
    if not pat:
        return False
    if pat.startswith("re:"):
        return bool(re.search(pat[3:], hay))
    return pat in hay


def _strip_project_prefix(relative_path: str) -> str:
    norm = relative_path.replace("\\", "/").lstrip("/")
    if "/" in norm:
        return norm.split("/", 1)[1]
    return norm


def load_taxonomy_rules(path: Path | None) -> list[dict[str, Any]]:
    """Load optional private taxonomy override rules from a JSON file.

    Expected JSON format:
    ``[{"patterns": ["..."], "doc_category": "...", "source_tier": "...", "entity_scope": "..."}]``
    """
    if path is None or not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    rules: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("patterns"):
            rules.append(item)
    return rules


def classify_document(
    relative_path: str,
    doc_name: str,
    extra_rules: list[dict[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Return ``(doc_category, source_tier, entity_scope)`` for a document path."""
    sub_path = _strip_project_prefix(relative_path)
    hay = f"/{sub_path}/{doc_name}".lower().replace("\\", "/")

    # 1. Private override rules take highest precedence (supports non-English folders locally)
    if extra_rules:
        for rule in extra_rules:
            patterns = [str(p) for p in rule.get("patterns", []) if p]
            if any(_matches_pattern(hay, pat) for pat in patterns):
                return (
                    str(rule.get("doc_category", "general")),
                    str(rule.get("source_tier", "tier2_independent_market")),
                    str(rule.get("entity_scope", "target_entity")),
                )

    # 2. Built-in English taxonomy rules
    for patterns, category, tier, scope in _BUILTIN_RULES:
        if any(_matches_pattern(hay, pat) for pat in patterns):
            return category, tier, scope

    return "general", "tier2_independent_market", "target_entity"
