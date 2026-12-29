"""Pluggable LLM providers supporting OpenAI-compatible endpoints and deterministic Mock mode."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from src.config import Settings

_EVIDENCE_BLOCK_RE = re.compile(
    r"\[EVIDENCE\s+\d+\]\s*CITATION=(?P<citation>\[[^\]]+\])\n(?P<text>.*?)(?=\n\[EVIDENCE\s+\d+\]|\n\[END_EVIDENCE\]|\Z)",
    re.DOTALL,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mS/cm|mA/cm2|%|°C|C|eV|nm|h|min|um|ms|cm2|ppm|s)\b",
    re.IGNORECASE,
)


class LLMResponse(BaseModel):
    """Unified completion response tracking token usage and latency."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = "mock"
    latency_ms: float = 0.0


class LLMProvider(ABC):
    """Abstract text completion provider."""

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a completion given system and user prompts."""


class OpenAICompatibleLLMProvider(LLMProvider):
    """OpenAI-compatible chat completions backend (OpenAI, DeepSeek, relays, Ollama /v1)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "gpt-4o-mini",
        default_temperature: float = 0.0,
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER=openai.")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._default_temperature = default_temperature

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=temperature if temperature is not None else self._default_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = resp.usage
        prompt_tok = int(usage.prompt_tokens) if usage else 0
        comp_tok = int(usage.completion_tokens) if usage else 0
        total_tok = int(usage.total_tokens) if usage else (prompt_tok + comp_tok)
        content = resp.choices[0].message.content or ""
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            model=self._model,
            latency_ms=round(elapsed_ms, 2),
        )


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _pick_informative_sentence(text: str, query_terms: set[str]) -> str:
    compact = " ".join(text.strip().split())
    candidates = [s.strip() for s in _SENT_SPLIT_RE.split(compact) if len(s.strip()) > 18]
    if not candidates:
        return compact[:220]
    best = candidates[0]
    best_score = -1.0
    for sent in candidates[:8]:
        lower = sent.lower()
        overlap = sum(1 for t in query_terms if t in lower)
        num_bonus = 1.5 if _NUM_UNIT_RE.search(sent) else 0.0
        score = overlap + num_bonus
        if score > best_score:
            best_score = score
            best = sent
    return best[:260]


class MockLLMProvider(LLMProvider):
    """Deterministic zero-API-key synthesizer grounded strictly in supplied evidence.

    Produces reproducible, cited research synthesis without external calls.
    When ``ITERATION=1`` and the prompt indicates insufficient evidence coverage
    (fewer than 4 distinct documents retrieved or missing requested cross-check
    terms), the draft intentionally leaves an explicit unverified gap sentence
    so the Critic node demonstrates genuine re-retrieval and repair on retry.
    """

    def __init__(self, model_name: str = "mock-deterministic-v1") -> None:
        self._model = model_name

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()

        # Extract metadata markers supplied by the Synthesizer node
        query_match = re.search(r"QUERY:\s*(.+)", user_prompt)
        iter_match = re.search(r"ITERATION:\s*(\d+)", user_prompt)
        needs_gap_match = re.search(r"COVERAGE_GAP:\s*(.+)", user_prompt)
        query_text = query_match.group(1).strip() if query_match else user_prompt[:120]
        iteration = int(iter_match.group(1)) if iter_match else 1
        coverage_gap = needs_gap_match.group(1).strip() if needs_gap_match else ""

        query_terms = {
            w for w in re.findall(r"[a-z0-9\-]+", query_text.lower()) if len(w) > 2
        }

        evidences = [
            (m.group("citation").strip(), m.group("text").strip())
            for m in _EVIDENCE_BLOCK_RE.finditer(user_prompt)
        ]

        # Extract memory / literature lines if present
        memory_lines = [
            line.strip()
            for line in user_prompt.splitlines()
            if line.strip().startswith("- [MEMORY]")
        ]
        arxiv_lines = [
            line.strip()
            for line in user_prompt.splitlines()
            if line.strip().startswith("- [ARXIV]")
        ]

        if not evidences:
            content = (
                f"No project evidence chunks were retrieved for query '{query_text}'. "
                "Additional retrieval across project documents is required before drawing conclusions."
            )
        else:
            lines: list[str] = []
            lines.append("### Evidence Synthesis")
            selected = evidences[:6] if iteration == 1 else evidences[:10]
            seen_docs: set[str] = set()
            for citation, text in selected:
                doc_key = citation.split("|")[0]
                if iteration == 1 and len(lines) >= 4 and doc_key in seen_docs:
                    continue
                seen_docs.add(doc_key)
                sentence = _pick_informative_sentence(text, query_terms)
                # Ensure sentence ends cleanly before appending provenance tag
                sentence = sentence.rstrip(".")
                lines.append(f"- {sentence}. {citation}")

            # On iteration 1, emit an explicit uncited provisional gap if flagged
            if iteration == 1 and coverage_gap and coverage_gap.lower() != "none":
                lines.append(
                    f"- Preliminary assessment notes unresolved variation regarding {coverage_gap}, "
                    "which requires cross-document verification from secondary benchmark files."
                )

            if memory_lines:
                lines.append("")
                lines.append("### Long-Term Memory Context")
                for mline in memory_lines[:5]:
                    lines.append(mline.replace("- [MEMORY] ", "- "))

            if arxiv_lines:
                lines.append("")
                lines.append("### External Literature Context")
                for aline in arxiv_lines[:4]:
                    lines.append(aline.replace("- [ARXIV] ", "- "))

            content = "\n".join(lines)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tok = _approx_tokens(system_prompt + " " + user_prompt)
        comp_tok = _approx_tokens(content)
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=prompt_tok + comp_tok,
            model=self._model,
            latency_ms=round(elapsed_ms + 0.5, 2),
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider."""
    if settings.llm_provider == "mock":
        return MockLLMProvider()
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLMProvider(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            default_temperature=settings.llm_temperature,
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
