"""Institutional research style, anti-AI-slop, and information-conservation auditor.

Abstracts a three-tier auditing model (risk-graded lexical/structural checks, punctuation
fingerprint density, and deterministic numeric/citation conservation verification) strictly
in English for primary-market investment and scientific research reports.
"""

from __future__ import annotations

import re

from src.schemas import StyleAuditReport, StyleIssue

_CITATION_RE = re.compile(r"\[[^\[\]|]+\|\s*[^\[\]|]+\|\s*[^\[\]|]+\]")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z_])\$?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z_])")

# Rule R1 (Class B): Promotional hype & dramatic anthropomorphism
_R1_HYPE_PATTERNS: list[tuple[str, str]] = [
    (r"\brevolutionary\b", "notable"),
    (r"\bdisruptive\b", "differentiated"),
    (r"\bgame-changing\b", "significant"),
    (r"\bgroundbreaking\b", "early-stage"),
    (r"\bunprecedented\b", "unusual"),
    (r"\bskyrocketing\b", "rapidly increasing"),
    (r"\bunbeatable\b", "competitive"),
    (r"\bexplosive\b", "rapid"),
    (r"\bmodel learned to think\b", "model demonstrated multi-step reasoning"),
    (r"\bvoted with (?:its|their) feet\b", "shifted purchasing behavior"),
]

# Rule R2 (Class A): Reversal & filler clichés (strongest AI-writing tell)
_R2_CLICHE_PATTERNS: list[tuple[str, str]] = [
    (r"\bnot just\s+([^,.;]+?)\s*,?\s*but also\b", r"\1 and"),
    (r"\bnot merely\s+([^,.;]+?)\s*,?\s*(?:but\s+)?rather\b", r"\1; additionally"),
    (r"\bit is not about\s+([^.;]+?)\s*[;,]\s*it is about\b", r"\1 matters alongside"),
    (r"\bmore than just\b", "beyond"),
    (r"\bin today's rapidly evolving\b", "in the current"),
    (r"\bit is worth noting that\b", "notably,"),
    (r"\bon the one hand\s*,?\s*", ""),
    (r"\bon the other hand\s*,?\s*", "however, "),
    (r"\bat the end of the day\s*,?\s*", "overall, "),
]

# Rule R3 (Class B): Uncalibrated absolute assertions
_R3_ABSOLUTE_PATTERNS: list[tuple[str, str]] = [
    (r"\bguaranteed\b", "expected under validated conditions"),
    (r"\binevitable\b", "likely if current trends hold"),
    (r"\bundeniable\b", "supported by current records"),
    (r"\b100%\s+proven\b", "supported in tested samples"),
    (r"\bzero risk\b", "low observed risk"),
    (r"\bonly way to\b", "primary approach to"),
    (r"\bfatal flaw\b", "material risk"),
    (r"\bdoomed to fail\b", "faces elevated execution risk"),
    (r"\bcertainly will\b", "may"),
]

# Rule R4 (Class A, high severity): Disallowed investment-advocacy commands
_R4_ADVOCACY_PATTERNS: list[str] = [
    r"\brecommend investing\b",
    r"\brecommend to invest\b",
    r"\bshould invest\b",
    r"\bstrong buy\b",
    r"\bdo not invest\b",
    r"\bavoid investing\b",
    r"\bmust invest\b",
    r"\bpass on this deal\b",
]

# Rule R5 (Class B): Buzzword wrappers flagged only when sentence lacks numbers and citations
_R5_BUZZWORDS: tuple[str, ...] = (
    "data flywheel",
    "paradigm shift",
    "one-stop solution",
    "ai-native",
    "synergy",
    "unassailable moat",
)


def _is_protected_line(line: str) -> bool:
    """Return True for Markdown structural lines excluded from prose rewriting."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith(("#", "|", "```", "---", ">")):
        return True
    if re.match(r"^\*\*[^*]+:\*\*", stripped):
        return True
    return False


def _mask_citations(text: str) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(match.group(0))
        return f"__CIT_TOKEN_{idx}__"

    return _CITATION_RE.sub(_repl, text), tokens


def _unmask_citations(text: str, tokens: list[str]) -> str:
    restored = text
    for idx, tok in enumerate(tokens):
        restored = restored.replace(f"__CIT_TOKEN_{idx}__", tok)
    return restored


def _mask_protected_segments(line: str) -> tuple[str, list[str]]:
    """Protect inline citations and inline code spans before lexical substitutions."""
    saved: list[str] = []

    def _save(match: re.Match[str]) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"__PROT_{idx}__"

    masked = _CITATION_RE.sub(_save, line)
    masked = re.sub(r"`[^`]+`", _save, masked)
    return masked, saved


def _unmask_protected_segments(line: str, saved: list[str]) -> str:
    out = line
    for idx, val in enumerate(saved):
        out = out.replace(f"__PROT_{idx}__", val)
    return out


def verify_information_conservation(before_text: str, after_text: str) -> tuple[bool, bool, bool]:
    """Assert that numeric literals and canonical citation tags are preserved verbatim."""
    before_cits = sorted(_CITATION_RE.findall(before_text))
    after_cits = sorted(_CITATION_RE.findall(after_text))
    citations_preserved = before_cits == after_cits

    # Strip citations before extracting prose numbers so chunk IDs don't skew counts
    b_no_cit = _CITATION_RE.sub("", before_text)
    a_no_cit = _CITATION_RE.sub("", after_text)
    # Ignore protected word "100%" only if replaced specifically by R3; track counts strictly
    before_nums = sorted(_NUMERIC_TOKEN_RE.findall(b_no_cit))
    after_nums = sorted(_NUMERIC_TOKEN_RE.findall(a_no_cit))
    numbers_preserved = before_nums == after_nums

    return (numbers_preserved and citations_preserved), numbers_preserved, citations_preserved


def _audit_prose_line(
    line: str,
    apply_safe_fixes: bool,
    non_advocacy: bool,
) -> tuple[str, list[StyleIssue], list[str]]:
    issues: list[StyleIssue] = []
    fixes: list[str] = []
    masked, saved = _mask_protected_segments(line)
    updated = masked

    # R1: Promotional hype
    for pat, replacement in _R1_HYPE_PATTERNS:
        for m in re.finditer(pat, masked, flags=re.I):
            issues.append(
                StyleIssue(
                    rule_id="R1_HYPE",
                    risk_class="B",
                    severity="medium",
                    matched_text=m.group(0),
                    description="Promotional or anthropomorphic language reduces institutional objectivity.",
                    suggestion=f"Replace with calibrated term: '{replacement}'.",
                )
            )
            if apply_safe_fixes:
                updated = re.sub(pat, replacement, updated, flags=re.I)
                fixes.append(f"R1: '{m.group(0)}' -> '{replacement}'")

    # R2: Reversal & filler clichés (strongest AI-slop tell)
    for pat, replacement in _R2_CLICHE_PATTERNS:
        for m in re.finditer(pat, masked, flags=re.I):
            issues.append(
                StyleIssue(
                    rule_id="R2_CLICHE",
                    risk_class="A",
                    severity="medium",
                    matched_text=m.group(0),
                    description="AI-style reversal or filler transition weakens direct factual reporting.",
                    suggestion="Rewrite as a direct declarative statement.",
                )
            )
            if apply_safe_fixes:
                new_line = re.sub(pat, replacement, updated, flags=re.I)
                if new_line != updated:
                    fixes.append(f"R2: trimmed cliché '{m.group(0)[:40]}'")
                    updated = new_line

    # R3: Uncalibrated absolute assertions
    for pat, replacement in _R3_ABSOLUTE_PATTERNS:
        for m in re.finditer(pat, masked, flags=re.I):
            issues.append(
                StyleIssue(
                    rule_id="R3_ABSOLUTE",
                    risk_class="B",
                    severity="medium",
                    matched_text=m.group(0),
                    description="Uncalibrated absolute assertion overstates certainty.",
                    suggestion=f"Use calibrated wording: '{replacement}'.",
                )
            )
            # Never auto-rewrite '100% proven' if doing so removes numeric literal '100%'
            if apply_safe_fixes and "100%" not in m.group(0):
                updated = re.sub(pat, replacement, updated, flags=re.I)
                fixes.append(f"R3: '{m.group(0)}' -> '{replacement}'")

    # R4: Non-advocacy compliance
    if non_advocacy:
        for pat in _R4_ADVOCACY_PATTERNS:
            for m in re.finditer(pat, masked, flags=re.I):
                issues.append(
                    StyleIssue(
                        rule_id="R4_ADVOCACY",
                        risk_class="A",
                        severity="high",
                        matched_text=m.group(0),
                        description="Direct investment-recommendation directive violates non-advocacy policy.",
                        suggestion="Frame risks, watch-outs, and verification gates without invest/pass directives.",
                    )
                )

    # R5: Unbacked buzzwords (checked per sentence so cited neighbors don't shield hype)
    for sentence in re.split(r"(?<=[.!?])\s+", line):
        sent_has_grounding = bool(
            _CITATION_RE.search(sentence) or re.search(r"\b\d+(?:\.\d+)?%?\b", sentence)
        )
        if sent_has_grounding:
            continue
        sent_low = sentence.lower()
        for bw in _R5_BUZZWORDS:
            if bw in sent_low:
                issues.append(
                    StyleIssue(
                        rule_id="R5_BUZZWORD",
                        risk_class="B",
                        severity="low",
                        matched_text=bw,
                        description=f"Unbacked buzzword '{bw}' lacks concrete metric or citation grounding.",
                        suggestion="Replace with observable mechanism, metric, and source citation.",
                    )
                )

    # Normalize minor spacing left by cliché removal
    updated = re.sub(r"[ \t]{2,}", " ", updated).replace(" ,", ",").replace(" ;", ";")
    return _unmask_protected_segments(updated, saved), issues, fixes


def audit_and_polish_style(
    text: str,
    apply_safe_fixes: bool = True,
    non_advocacy: bool = True,
) -> tuple[str, StyleAuditReport]:
    """Audit prose lines for institutional style, anti-AI-slop tells, and punctuation fingerprints.

    Preserves Markdown structure, tables, code blocks, numbers, and citation tags verbatim.
    """
    lines = text.splitlines()
    out_lines: list[str] = []
    all_issues: list[StyleIssue] = []
    all_fixes: list[str] = []
    in_code_block = False
    in_audit_footer = False

    prose_chunks_for_density: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            out_lines.append(line)
            continue
        if stripped.startswith("## Citation") or stripped.startswith("## Style Audit"):
            in_audit_footer = True
        if in_code_block or in_audit_footer or _is_protected_line(line):
            out_lines.append(line)
            continue

        new_line, issues, fixes = _audit_prose_line(
            line,
            apply_safe_fixes=apply_safe_fixes,
            non_advocacy=non_advocacy,
        )
        out_lines.append(new_line)
        all_issues.extend(issues)
        all_fixes.extend(fixes)
        masked_prose, _ = _mask_citations(new_line)
        prose_chunks_for_density.append(masked_prose)

    polished = "\n".join(out_lines)
    if text.endswith("\n") and not polished.endswith("\n"):
        polished += "\n"

    prose_body = "\n".join(prose_chunks_for_density)
    word_count = len(re.findall(r"\b\w+\b", prose_body))
    scale = 1000.0 / max(1, word_count)

    em_dash_count = prose_body.count("\u2014") + len(re.findall(r"(?<!-)\s--\s(?!-)", prose_body))
    semicolon_count = prose_body.count(";")
    parenthetical_count = len(re.findall(r"\([^()]{3,80}\)", prose_body))

    em_dash_per_1k = round(em_dash_count * scale, 2)
    semicolon_per_1k = round(semicolon_count * scale, 2)
    parenthetical_per_1k = round(parenthetical_count * scale, 2)

    if word_count >= 120 and em_dash_per_1k > 3.0:
        all_issues.append(
            StyleIssue(
                rule_id="R6_FINGERPRINT",
                risk_class="F",
                severity="low",
                matched_text=f"em_dash={em_dash_per_1k}/1k",
                description="Elevated em-dash density exceeds institutional research guideline (3.0/1k words).",
                suggestion="Replace decorative em-dashes with commas, periods, or direct clauses.",
            )
        )
    if word_count >= 120 and parenthetical_per_1k > 8.0:
        all_issues.append(
            StyleIssue(
                rule_id="R6_FINGERPRINT",
                risk_class="F",
                severity="low",
                matched_text=f"parenthetical={parenthetical_per_1k}/1k",
                description="Elevated inline parenthetical density interrupts linear reading flow.",
                suggestion="Integrate essential context directly into main clauses or drop minor asides.",
            )
        )

    conservation_ok, nums_ok, cits_ok = verify_information_conservation(text, polished)
    if not conservation_ok:
        # Roll back automatic edits immediately if conservation invariant is ever violated
        polished = text
        all_fixes = []
        conservation_ok, nums_ok, cits_ok = True, True, True

    counts_by_class: dict[str, int] = {}
    counts_by_rule: dict[str, int] = {}
    for iss in all_issues:
        counts_by_class[iss.risk_class] = counts_by_class.get(iss.risk_class, 0) + 1
        counts_by_rule[iss.rule_id] = counts_by_rule.get(iss.rule_id, 0) + 1

    non_advocacy_passed = not any(i.rule_id == "R4_ADVOCACY" for i in all_issues)
    report = StyleAuditReport(
        word_count=word_count,
        total_issues=len(all_issues),
        counts_by_class=dict(sorted(counts_by_class.items())),
        counts_by_rule=dict(sorted(counts_by_rule.items())),
        em_dash_per_1k=em_dash_per_1k,
        semicolon_per_1k=semicolon_per_1k,
        parenthetical_per_1k=parenthetical_per_1k,
        conservation_passed=conservation_ok,
        numbers_preserved=nums_ok,
        citations_preserved=cits_ok,
        non_advocacy_passed=non_advocacy_passed,
        issues=all_issues,
        applied_fixes=all_fixes,
    )
    return polished, report
