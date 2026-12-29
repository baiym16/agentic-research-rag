"""Decoupled embedding providers supporting deterministic mock, OpenAI-compatible, Ollama, and local ST."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import httpx
import numpy as np

if TYPE_CHECKING:
    from src.config import Settings

# Compact domain-general scientific concept groups to give MockEmbeddingProvider
# realistic semantic similarity on paraphrases while leaving exact IDs/formulas to BM25.
_CONCEPT_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    (
        "ionic_transport",
        (
            "ionic conductivity",
            "ion transport",
            "conductivity",
            "impedance",
            "eis",
            "charge transport",
            "resistance",
            "ms/cm",
            "mobility",
        ),
    ),
    (
        "electrochemical_stability",
        (
            "stability",
            "degradation",
            "aging",
            "lifetime",
            "t80",
            "durability",
            "cycling",
            "passivation",
            "retention",
            "isos",
            "encapsulation",
        ),
    ),
    (
        "photovoltaic_efficiency",
        (
            "efficiency",
            "pce",
            "photovoltaic",
            "solar cell",
            "power conversion",
            "module",
            "panel",
            "area",
            "scaling",
            "loss",
            "hysteresis",
            "champion cell",
            "plqy",
            "output",
        ),
    ),
    (
        "autonomous_lab",
        (
            "autonomous",
            "self-driving",
            "robotic",
            "closed-loop",
            "automation",
            "automated",
            "powder-dosing",
            "spin-coating",
            "liquid handling",
            "workflow",
        ),
    ),
    (
        "thermal_processing",
        (
            "sintering",
            "annealing",
            "temperature",
            "furnace",
            "heating",
            "thermal",
            "microwave",
            "calcination",
            "celsius",
        ),
    ),
    (
        "solvent_safety",
        (
            "solvent",
            "toxicity",
            "toxic",
            "eco-friendly",
            "benign",
            "harmless",
            "hazard",
            "green solvent",
            "environmental",
            "safety",
            "dmf",
            "dmso",
            "gbl",
            "chlorobenzene",
            "glovebox",
            "lead",
            "liquid",
        ),
    ),
    (
        "optical_properties",
        (
            "bandgap",
            "optical",
            "photoluminescence",
            "glow",
            "light",
            "absorption",
            "wavelength",
            "emission",
            "spectra",
            "ev",
            "nm",
        ),
    ),
    (
        "microstructure_density",
        (
            "porosity",
            "porous",
            "pore",
            "void",
            "carbonate",
            "density",
            "dense",
            "pellet",
            "microstructure",
            "grain",
            "garnet",
            "phase purity",
            "xrd",
            "crucible",
            "ceramic",
            "vessel",
            "container",
            "impurity",
            "contamination",
        ),
    ),
    (
        "screening_throughput",
        (
            "throughput",
            "screening",
            "compositions per day",
            "films per day",
            "batch",
            "yield",
            "iterations",
            "speed",
            "acceleration",
        ),
    ),
    (
        "scaleup_manufacturing",
        (
            "scale-up",
            "scaled",
            "pilot",
            "manufacturing",
            "tape-casting",
            "roll-to-roll",
            "thickness",
            "production",
            "cost",
            "commercial",
        ),
    ),
    (
        "fair_provenance",
        (
            "fair",
            "metadata",
            "provenance",
            "traceability",
            "eln",
            "electronic lab notebook",
            "schema",
            "machine-readable",
            "reproducibility",
            "json",
            "audit",
        ),
    ),
    (
        "bayesian_optimization",
        (
            "bayesian",
            "optimization",
            "active learning",
            "multi-objective",
            "pareto",
            "acquisition",
            "qehvi",
            "uncertainty",
            "surrogate",
            "grid search",
            "trade-off",
        ),
    ),
    (
        "interlab_validation",
        (
            "certified",
            "round-robin",
            "verification",
            "independent",
            "inter-lab",
            "benchmark",
            "reference",
            "discrepancy",
            "contradiction",
            "mismatch",
        ),
    ),
    (
        "solid_electrolyte_battery",
        (
            "electrolyte",
            "solid-state",
            "battery",
            "anode",
            "cathode",
            "dendrite",
            "critical current",
            "lithium",
            "sodium",
            "nasicon",
            "sulfide",
            "oxide",
        ),
    ),
    (
        "halide_perovskite",
        (
            "perovskite",
            "antisolvent",
            "thin film",
            "film",
            "halide",
            "crystallization",
            "coating",
            "humidity",
            "moisture",
        ),
    ),
    (
        "latency_bottleneck",
        (
            "bottleneck",
            "latency",
            "soak time",
            "polishing",
            "cycle time",
            "slow",
            "delay",
            "manual",
            "unattended",
            "speed limit",
            "time-consuming",
            "wait",
        ),
    ),
    (
        "safety_containment",
        (
            "hazard",
            "safety",
            "mitigation",
            "dust",
            "interlock",
            "exposure",
            "containment",
            "protective",
            "encapsulation",
            "leakage",
            "risk",
            "shield",
            "fume",
            "worker",
        ),
    ),
]

_WORD_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def _signed_hash(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return idx, sign


class EmbeddingProvider(ABC):
    """Abstract interface for dense text embedding backends."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of emitted embedding vectors."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of documents and return L2-normalized float32 matrix."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string and return L2-normalized float32 vector."""
        return self.embed_texts([query])[0]


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic, zero-network embedding provider for public sandbox and CI.

    Uses a reserved concept subspace (capturing scientific paraphrase semantics)
    combined with signed hashing of normalized words and character n-grams.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim < 64:
            raise ValueError("MockEmbeddingProvider requires dim >= 64.")
        self._dim = dim
        self._concept_slots = min(len(_CONCEPT_GROUPS) * 2, dim // 4)
        self._hash_offset = self._concept_slots
        self._hash_dim = dim - self._hash_offset

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        lowered = text.lower()

        # 1. Concept subspace projection (high weight for semantic paraphrase recall)
        for group_idx, (_name, terms) in enumerate(
            _CONCEPT_GROUPS[: self._concept_slots // 2]
        ):
            hits = sum(1 for t in terms if t in lowered)
            if hits > 0:
                weight = 1.8 * (1.0 + float(np.log1p(hits)))
                vec[group_idx * 2] += weight
                vec[group_idx * 2 + 1] += weight * 0.5

        # 2. Hashed word tokens (moderate weight)
        words = _WORD_RE.findall(lowered)
        for word in words:
            if len(word) <= 1:
                continue
            idx, sign = _signed_hash(f"w:{word}", self._hash_dim)
            vec[self._hash_offset + idx] += sign * 0.35

        # 3. Hashed character 4-grams (captures morphological variants)
        compact = " ".join(words)
        if len(compact) >= 4:
            # Cap length to keep embedding fast on long chunks
            trimmed = compact[:1200]
            for i in range(0, len(trimmed) - 3, 2):
                gram = trimmed[i : i + 4]
                idx, sign = _signed_hash(f"g:{gram}", self._hash_dim)
                vec[self._hash_offset + idx] += sign * 0.10

        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.vstack([self._encode_one(t) for t in texts])
        return _l2_normalize(mat)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible ``/embeddings`` backend (OpenAI, relays, or vLLM)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("EMBEDDING_API_KEY (or LLM_API_KEY) is required for openai embeddings.")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        response = self._client.embeddings.create(model=self._model, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        mat = np.asarray(vectors, dtype=np.float32)
        self._dim = int(mat.shape[1])
        return _l2_normalize(mat)


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Local Ollama ``/api/embed`` backend."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        dim: int = 768,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self._base_url}/api/embed",
                json={"model": self._model, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
        mat = np.asarray(payload["embeddings"], dtype=np.float32)
        self._dim = int(mat.shape[1])
        return _l2_normalize(mat)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Optional local ``sentence-transformers`` embedding backend."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install -e '.[local-embed]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.ascontiguousarray(vecs, dtype=np.float32)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding provider."""
    provider = settings.embedding_provider
    if provider == "mock":
        return MockEmbeddingProvider(dim=settings.embedding_dim)
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.resolved_embedding_api_key,
            base_url=settings.resolved_embedding_base_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.resolved_embedding_base_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    if provider == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(model_name=settings.embedding_model)
    raise ValueError(f"Unsupported embedding provider: {provider}")
