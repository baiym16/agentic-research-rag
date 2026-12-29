# agentic-research-rag

**An AI Primary-Market Venture Diligence & Research Agent** built on project-scoped **Hybrid RAG**, **source-tier & entity-scope isolation**, **dual-layer FAIR SQLite memory**, **MCP tools**, and a **closed-loop LangGraph Critic state machine**.

Unlike generic document-chat demos, `agentic-research-rag` encodes institutional primary-market AI investment workflows end to end:

- **6-Layer AI Stack Classification** (`compute_infra`, `foundation_model`, `tooling_middleware`, `vertical_agent_app`, `embodied_hardware`, `ai4s_science`) with layer-specific metrics, red-flag pitfalls, *platform-squeeze* tests, and *unit-economics* checks.
- **Evidence Source-Tiering & Entity Isolation:** Separates `tier1_primary_verified` records (audited financials, signed contracts, patents, customer interviews, independent benchmarks) from `tier2_independent_market` context and `tier3_self_reported` pitch decks/forecasts, while keeping `comparable_peer` disclosures isolated from `target_entity` claims.
- **Blind-Spot & Scanned-PDF Awareness:** Flags image-only/scanned PDFs (`extraction_status="ocr_required"`) instead of silently ignoring legal/IP/contract scans, skips single-cell title banners in financial Excel datapacks, and auto-generates a prioritized `P0 / P1 / P2` Data-Room Request List.
- **Hypothesis-Driven Closed-Loop Verification:** Executable `LangGraph` state machine (`Planner → Executor → Synthesizer → Critic → [Re-retrieve] → Memory Updater`) that audits citation ID validity, unsupported claims, cross-document numeric contradictions, cross-chapter consistency, and non-advocacy compliance.
- **Institutional Research Style & Information-Conservation Auditor:** Flags promotional hype, AI reversal clichés, uncalibrated absolutes, unbacked buzzwords, investment-advocacy commands, and punctuation fingerprints (`em-dash`, `parenthetical` density) while deterministically verifying **100% numeric & citation conservation**.

> **Note on data confidentiality:** Proprietary project documents, internal evaluation reports, and local workspace paths are strictly excluded from this repository. Users can point the engine to any local multi-project directory via `WORKSPACE_DATA_DIR` in `.env`. A lightweight public sandbox (`examples/sample_workspace/`) containing public AI-for-Science / self-driving-lab notes and a deterministic mock provider are included so all unit tests, agent workflows, and evaluation benchmarks run reproducibly out of the box.

---

## Architecture

```mermaid
flowchart TD
    WS["Dual-Mode Data Room<br/>(.env WORKSPACE_DATA_DIR or Public Sandbox)"] --> PARSE["Hardened Multi-Format Parsers<br/>.pdf (OCR flag) · .docx · .pptx · .xlsx (banner skip)<br/>.xls · .csv (UTF-8/GB18030) · .md · .txt"]
    PARSE --> TAX["Taxonomy & Scope Classifier<br/>source_tier (T1/T2/T3) · entity_scope (target/peer/macro)"]
    TAX --> IDX["Incremental Dual Index (SHA-256 + mtime)<br/>BM25 (IDs + CJK bigrams) + FAISS IndexFlatIP"]
    IDX --> RRF["Hybrid Retriever (RRF, k=20)<br/>Hard project, tier & entity-scope filters"]

    RRF --> MCP["MCP Server (6 tools)<br/>list_projects · search_project_rag · query_memory<br/>upsert_memory · search_arxiv · verify_citation"]
    MEM[("Dual-Layer SQLite Memory<br/>Semantic (dedup + conflict vN)<br/>Episodic (run traces)")] <--> MCP
    EXT["arXiv & CrossRef Verifier<br/>(Offline Stub or Live API)"] --> MCP

    MCP --> PLAN["LangGraph: Hypothesis Planner<br/>6-Layer AI Sub-Sector + Testable Hypotheses"]
    PLAN --> EXEC["Executor (Target vs. Peer Scoped MCP Calls)"]
    EXEC --> SYN["Synthesizer (Tier/Scope-Tagged Citations)"]
    SYN --> CRIT["Critic & Style Auditor<br/>(Provenance, Contradictions, Non-Advocacy, Conservation)"]
    CRIT -->|Needs retry| EXEC
    CRIT -->|Passed / max retries| UPD["Memory Updater & FAIR JSON Export"]
    UPD --> MEM

    UPD --> WF["Workflows A / B / C & Exports<br/>Pre-Meeting Diligence Pack · 5-Ch Evaluation (.docx) · Triage Digest"]
```

---

## Three Primary-Market Research Workflows

| Workflow | CLI Command | Output |
|---|---|---|
| **A. Pre-Meeting Diligence & Contradiction Pack** | `arr run-workflow deep-dive` | 6-section pack: Data-Room Inventory & `ocr_required` Blind-Spot Alert, 6-Layer AI Sub-Sector & Pitfalls, Cross-Document Contradiction Matrix (`tier3` vs `tier1`), 3-Element 4-Dimension Checklist (*Question / Why Ask / Good vs. Red Flag*), Top 10 Meeting Cheat Sheet (always includes *Platform Squeeze* & *Unit Economics*), and prioritized `P0 / P1 / P2` Data-Room Request List. |
| **B. Industry Evaluation Draft & Multi-Audit** | `arr run-workflow report` | 5-chapter non-advocacy draft (`Overview`, `Product/AI Moat & Watch-Outs`, `Market & Isolated Peer Table`, `Commercial Traction & Valuation`, `Structured Risks`) + auto scope disclaimer + Cross-Chapter Consistency Check + Institutional Style & Conservation Audit + optional clean pure-black `.docx` export. |
| **C. Periodic Signal Triage & Memory Update** | `arr run-workflow triage` | 4-tier source gate (**Tier-4-only rumors strictly capped at 5.0 and blocked**), AI Investment Thesis Axis mapping, deduplication with source merging, non-destructive conflict versioning (`status="conflict"`), and SQLite memory persistence. |

---

## Quickstart

### 1. Install (Python >= 3.10)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(With `uv`: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"`)*

### 2. Run in Public Sandbox / CI Mode (Zero API Key)

```bash
# Run full unit & integration test suite
pytest -v

# Index the built-in public AI-for-Science sandbox
arr index

# Workflow A: AI VC Pre-Meeting Diligence Pack
arr run-workflow deep-dive --project sdl_solid_state_electrolytes --output outputs/diligence_pack.md

# Workflow B: 5-Chapter Industry Evaluation Report (Markdown or Word .docx)
arr run-workflow report --project sdl_perovskite_photovoltaics --output outputs/evaluation_report.docx

# Workflow C: Periodic Signal Triage with Tier-4 rumor hard gate
arr run-workflow triage --output outputs/triage_digest.md

# Standalone institutional style & information-conservation audit
arr audit-style outputs/diligence_pack.md

# Export SQLite memory as FAIR JSON
arr export-memory --output outputs/fair_memory.json

# Run the 5-suite evaluation harness (uses .env live providers if set, else offline mock regression)
python eval/run_eval.py
```

### 3. Configure Local Private Mode (`.env`)

Copy `.env.example` to `.env` (gitignored) and point to your local multi-project data-room directory:

```bash
cp .env.example .env
```

```env
WORKSPACE_DATA_DIR=/path/to/your/multi_project_data_rooms
INDEX_DIR=data/indices
MEMORY_DB_PATH=data/memory.sqlite3

# Profile: ai_vc_diligence (default) | scientific_sdl
RESEARCH_PROFILE=ai_vc_diligence
# Narrative output language for live LLM runs: en | zh
OUTPUT_LANGUAGE=en
# Optional private JSON overriding folder/filename taxonomy rules (supports non-English folders locally)
DOMAIN_TAXONOMY_FILE=data/private/taxonomy_override.json

# OpenAI-compatible LLM (OpenAI, DeepSeek, relay, or Ollama /v1)
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini

# Decoupled embedding backend: mock | openai | ollama | sentence_transformers
EMBEDDING_PROVIDER=openai
EMBEDDING_BASE_URL=
EMBEDDING_API_KEY=
EMBEDDING_MODEL=text-embedding-3-small

# Set false to query live arXiv Atom API & CrossRef citation verifier
ARXIV_OFFLINE_MODE=false
```

Each top-level subdirectory inside `WORKSPACE_DATA_DIR` maps automatically to an isolated `project_id` and is scanned recursively (symlinked project folders supported).

---

## MCP Server Tools

Start the stdio MCP server with `arr serve-mcp` (or `agentic-research-mcp`), compatible with both `mcp>=2.0` (`MCPServer`) and `mcp<2.0` (`FastMCP`):

| Tool | Purpose |
|---|---|
| `list_projects()` | List indexed projects, document counts, chunk counts, OCR-required counts, and formats |
| `search_project_rag(query, project_id=None, top_k=5, filters=None, mode="hybrid")` | Project-scoped Hybrid RAG with `doc_category`, `source_tier`, `entity_scope`, and `exclude_entity_scopes` filters |
| `query_memory(query="", entity=None, project_id=None, include_conflicts_only=False, limit=20)` | Query SQLite semantic memory and flagged conflict versions |
| `upsert_memory(record)` | Insert structured `KnowledgeRecord` with automatic dedup and non-destructive conflict versioning |
| `search_arxiv(query, max_results=5)` | Search arXiv papers (live Atom API or deterministic offline corpus) |
| `verify_citation(reference)` | Verify external paper ID, DOI, or title existence (offline corpus or live CrossRef API) |

---

## Evaluation Harness & Offline Release Scope

This public repository is shared as an **offline-first, zero-API-key reference implementation** so reviewers and practitioners can inspect the architecture, run all 22 automated unit/integration tests, and exercise all three primary-market research workflows reproducibly without external credentials.

> **Why no static benchmark scores are committed here:** The default `mock` provider uses deterministic synthesis rules and a fixed lexicon/hash projection strictly for offline regression testing — not a trained language model or neural embedding model. Reporting mock-provider outputs as empirical performance metrics would be misleading, so pre-computed mock score tables and `eval/results/` artifacts are intentionally excluded from this repository.

The complete 5-suite evaluation harness (`eval/run_eval.py`) is included and automatically reads whichever live `LLM_PROVIDER` and `EMBEDDING_PROVIDER` you configure in `.env` (OpenAI-compatible APIs, DeepSeek, Ollama, or local `sentence-transformers`). Running `python eval/run_eval.py` writes Markdown and JSON reports locally to `eval/results/` (gitignored):

| Suite | Dataset / Scope | Metrics Computed |
|---|---|---|
| **1. Retrieval Comparison** | `eval/benchmark_qa.json` (24 lexical, semantic & multi-doc QA pairs) | `Recall@1`, `Recall@3`, `Recall@5`, `MRR` across `BM25`, `Dense`, and `Hybrid (RRF)` |
| **2. Groundedness & Provenance** | 6 multi-document research tasks | Citation coverage, valid `chunk_id` rate, unsupported-claim rate |
| **3. Closed-Loop Critic Ablation** | `Iteration 1` (single-pass) vs. `Final` (post-retry) | Coverage delta, unsupported-claim delta, contradiction detection, gap repair rate, latency & tokens |
| **4. Longitudinal Incremental Update** | `eval/longitudinal_ground_truth.json` (`Week 1 → Week 2`, 7 items) | Deduplication accuracy, new-fact insertion, conflict precision/recall, low-signal filtering |
| **5. AI VC Governance & Style Conservation** | 6 synthetic stack scenarios, peer-isolation fixture, Tier-4 rumor & styled draft | 6-layer sub-sector accuracy, target-vs-peer leak rate, Tier-4 block rate, style rule catch rate, numeric & citation conservation |

---

## Repository Structure

```text
agentic-research-rag/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   ├── config.py                  # Dual-mode env configuration (default: ai_vc_diligence)
│   ├── profiles.py                # Research profiles (ai_vc_diligence & scientific_sdl)
│   ├── schemas.py                 # Pydantic v2 schemas for provenance, hypotheses, style & eval
│   ├── vc/
│   │   └── subsectors.py          # 6-layer AI stack classifier, metrics, pitfalls & data-room specs
│   ├── llm/                       # Mock & OpenAI-compatible LLM + decoupled embeddings
│   ├── rag/                       # Hardened parsers, taxonomy classifier, incremental BM25+FAISS RRF
│   ├── memory/                    # SQLite semantic & episodic memory + FAIR JSON export
│   ├── agent/                     # LangGraph hypothesis-driven state machine, Critic & style_auditor
│   ├── workflows/                 # Workflow A (diligence pack), B (report + .docx), C (signal triage)
│   └── cli.py                     # Unified Typer CLI (`arr` / `agentic-research-rag`)
├── mcp_server/
│   ├── arxiv_client.py            # Offline stub, live arXiv search & CrossRef citation verifier
│   └── server.py                  # MCP server exposing the 6 core tools
├── examples/
│   └── sample_workspace/          # Public AI4S / SDL sample projects + Week-2 batch
├── eval/
│   ├── benchmark_qa.json          # 24 curated lexical, semantic & multi-doc QA pairs
│   ├── longitudinal_ground_truth.json
│   └── run_eval.py                # 5-suite harness (writes local eval/results/, gitignored)
└── tests/
    ├── test_rag.py
    ├── test_memory.py
    ├── test_mcp_server.py
    ├── test_agent_loop.py
    └── test_ai_vc_profile.py
```

## License

MIT
