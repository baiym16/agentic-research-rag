"""arXiv literature search client with deterministic offline stub for CI/sandbox reproducibility."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import httpx

from src.schemas import ArxivPaper, CitationVerificationResult

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_WORD_RE = re.compile(r"[a-z0-9]+")

_OFFLINE_CORPUS: list[ArxivPaper] = [
    ArxivPaper(
        paper_id="2601.08412",
        title="Autonomous Solid-State Synthesis of Garnet Electrolytes via Closed-Loop XRD Feedback",
        authors=["A. Patel", "M. Lindholm", "K. Takahashi"],
        published="2026-01-19",
        summary=(
            "Demonstrates an autonomous powder-dosing and multi-zone furnace loop targeting cubic LLZO-Ta "
            "solid-state electrolytes. Replacing Al2O3 crucibles with MgO setters reduced Al contamination "
            "and stabilized ionic conductivity near 1.1 to 1.4 mS/cm across replicated pellets."
        ),
        url="https://arxiv.org/abs/2601.08412",
        categories=["cond-mat.mtrl-sci", "cs.AI"],
        source="arxiv_offline_stub",
    ),
    ArxivPaper(
        paper_id="2602.01142",
        title="Rapid Microwave Sintering Mitigates Lithium Loss in Ta-Doped LLZO",
        authors=["R. Gomez", "H. Weber", "S. Chen"],
        published="2026-02-09",
        summary=(
            "Reports microwave-assisted sintering of LLZO-Ta in 25 min dwell time using MgO plates, "
            "achieving 1.95 mS/cm room-temperature ionic conductivity and suppressing Li2CO3 passivation. "
            "Highlights strong variance between small laboratory pellets and scaled 16 mm membranes."
        ),
        url="https://arxiv.org/abs/2602.01142",
        categories=["cond-mat.mtrl-sci"],
        source="arxiv_offline_stub",
    ),
    ArxivPaper(
        paper_id="2601.11904",
        title="Multi-Objective Bayesian Optimization with Green Solvent Constraints for Perovskite Films",
        authors=["E. Moreau", "J. Park", "D. Novak"],
        published="2026-01-27",
        summary=(
            "Applies parallel expected hypervolume improvement (qEHVI) to Cs0.15FA0.85PbI3 thin-film "
            "formulation screening. Substituting DMF with DMSO/GBL mixtures reduces hazard scores by "
            "60-70% while maintaining PCE above 22.8% and improving ISOS-L-1 T80 stability."
        ),
        url="https://arxiv.org/abs/2601.11904",
        categories=["cond-mat.mtrl-sci", "cs.LG"],
        source="arxiv_offline_stub",
    ),
    ArxivPaper(
        paper_id="2602.02318",
        title="Closed-Loop Discovery of Sodium-Excess NASICON Electrolytes",
        authors=["T. Nguyen", "L. Fischer", "Y. Sato"],
        published="2026-02-14",
        summary=(
            "Automated synthesis campaign optimizing Na3Zr2Si2PO12 calcination schedules achieved "
            "2.4 mS/cm ionic conductivity with 94% phase purity in 36 Bayesian optimization iterations, "
            "exporting FAIR JSON-LD provenance records."
        ),
        url="https://arxiv.org/abs/2602.02318",
        categories=["cond-mat.mtrl-sci", "cs.AI"],
        source="arxiv_offline_stub",
    ),
    ArxivPaper(
        paper_id="2602.03109",
        title="XRD-Agent: Retrieval-Augmented Phase Identification for Self-Driving Laboratories",
        authors=["C. Alvarez", "N. Banerjee", "P. Rossi"],
        published="2026-02-16",
        summary=(
            "Introduces a multimodal diffraction agent achieving 93.5% top-1 crystal phase accuracy at "
            "12 ms edge latency, coupled with conflict-aware crystallographic memory updates."
        ),
        url="https://arxiv.org/abs/2602.03109",
        categories=["cs.AI", "cond-mat.mtrl-sci"],
        source="arxiv_offline_stub",
    ),
    ArxivPaper(
        paper_id="2512.04471",
        title="FAIR Provenance Graphs and Hallucination Audits for Scientific LLM Agents",
        authors=["K. Meyer", "B. Okafor", "L. Wang"],
        published="2025-12-18",
        summary=(
            "Evaluates retrieval-augmented research agents on electronic lab notebooks (ELNs), showing "
            "that explicit Critic verification loops and chunk-level provenance tags cut unsupported "
            "claims by more than half while tracking latency and token cost trade-offs."
        ),
        url="https://arxiv.org/abs/2512.04471",
        categories=["cs.CL", "cs.AI"],
        source="arxiv_offline_stub",
    ),
]


class ArxivClient:
    """Query live arXiv API or deterministic offline corpus."""

    def __init__(self, offline_mode: bool = True, timeout_s: float = 15.0) -> None:
        self.offline_mode = offline_mode
        self.timeout_s = timeout_s

    def search(self, query: str, max_results: int = 5) -> list[ArxivPaper]:
        """Search arXiv papers matching ``query``."""
        if max_results <= 0:
            return []
        if self.offline_mode:
            return self._search_offline(query, max_results=max_results)
        try:
            return self._search_live(query, max_results=max_results)
        except httpx.HTTPError:
            return self._search_offline(query, max_results=max_results)

    def _search_offline(self, query: str, max_results: int) -> list[ArxivPaper]:
        q_terms = {t for t in _WORD_RE.findall(query.lower()) if len(t) >= 2}
        scored: list[tuple[int, ArxivPaper]] = []
        for paper in _OFFLINE_CORPUS:
            hay = f"{paper.title} {paper.summary} {' '.join(paper.categories)}".lower()
            score = sum(1 for t in q_terms if t in hay)
            if score > 0:
                scored.append((score, paper))
        scored.sort(key=lambda item: (item[0], item[1].published), reverse=True)
        if not scored:
            return _OFFLINE_CORPUS[:max_results]
        return [p for _, p in scored[:max_results]]

    def _search_live(self, query: str, max_results: int) -> list[ArxivPaper]:
        encoded = quote_plus(query)
        url = (
            f"https://export.arxiv.org/api/query?"
            f"search_query=all:{encoded}&start=0&max_results={max_results}"
            f"&sortBy=relevance&sortOrder=descending"
        )
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.get(url)
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
        papers: list[ArxivPaper] = []
        for entry in root.findall("atom:entry", _ATOM_NS):
            id_text = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
            paper_id = id_text.rsplit("/", 1)[-1]
            title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
            summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
            published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "")[:10]
            authors = [
                (a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip()
                for a in entry.findall("atom:author", _ATOM_NS)
            ]
            categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", _ATOM_NS)]
            papers.append(
                ArxivPaper(
                    paper_id=paper_id,
                    title=title,
                    authors=authors,
                    published=published,
                    summary=summary,
                    url=id_text,
                    categories=[c for c in categories if c],
                    source="arxiv_live",
                )
            )
        return papers

    def verify_citation(self, reference: str) -> CitationVerificationResult:
        """Verify an external scholarly reference against offline corpus or live OpenAlex/CrossRef."""
        ref_clean = reference.strip()
        if not ref_clean:
            return CitationVerificationResult(
                reference=reference,
                exists=False,
                confidence=0.0,
                source="unverified",
                notes="Empty reference string.",
            )

        # Check arXiv ID match in offline corpus first
        ref_low = ref_clean.lower()
        for paper in _OFFLINE_CORPUS:
            if paper.paper_id.lower() in ref_low:
                return CitationVerificationResult(
                    reference=ref_clean,
                    exists=True,
                    confidence=0.98,
                    matched_id=f"arXiv:{paper.paper_id}",
                    matched_title=paper.title,
                    source="offline_corpus",
                    notes="Exact arXiv identifier match in offline verification corpus.",
                )

        # Title overlap check in offline corpus
        ref_terms = {t for t in _WORD_RE.findall(ref_low) if len(t) >= 3}
        best_paper: ArxivPaper | None = None
        best_overlap = 0.0
        if ref_terms:
            for paper in _OFFLINE_CORPUS:
                title_terms = {t for t in _WORD_RE.findall(paper.title.lower()) if len(t) >= 3}
                if not title_terms:
                    continue
                overlap = len(ref_terms & title_terms) / len(title_terms)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_paper = paper

        if best_paper is not None and best_overlap >= 0.45:
            return CitationVerificationResult(
                reference=ref_clean,
                exists=True,
                confidence=round(min(0.95, 0.55 + best_overlap * 0.45), 2),
                matched_id=f"arXiv:{best_paper.paper_id}",
                matched_title=best_paper.title,
                source="offline_corpus",
                notes=f"Title token overlap={best_overlap:.2f} against offline corpus.",
            )

        if self.offline_mode:
            return CitationVerificationResult(
                reference=ref_clean,
                exists=False,
                confidence=0.20,
                source="offline_corpus",
                notes="No matching reference found in offline corpus; enable live mode to query CrossRef/OpenAlex.",
            )

        # Live verification via public CrossRef API
        try:
            url = f"https://api.crossref.org/works?query={quote_plus(ref_clean)}&rows=1"
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.get(url)
                resp.raise_for_status()
            items = resp.json().get("message", {}).get("items", [])
            if items:
                top = items[0]
                doi = str(top.get("DOI", ""))
                titles = top.get("title") or [""]
                matched_title = str(titles[0])
                t_terms = {t for t in _WORD_RE.findall(matched_title.lower()) if len(t) >= 3}
                overlap = len(ref_terms & t_terms) / max(1, len(t_terms)) if ref_terms else 0.0
                if overlap >= 0.4:
                    return CitationVerificationResult(
                        reference=ref_clean,
                        exists=True,
                        confidence=round(min(0.95, 0.5 + overlap * 0.5), 2),
                        matched_id=f"doi:{doi}" if doi else None,
                        matched_title=matched_title,
                        source="crossref_live",
                        notes=f"Verified via CrossRef API (title overlap={overlap:.2f}).",
                    )
        except httpx.HTTPError:
            pass

        return CitationVerificationResult(
            reference=ref_clean,
            exists=False,
            confidence=0.15,
            source="unverified",
            notes="Reference could not be confirmed via CrossRef or offline corpus.",
        )
