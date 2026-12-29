"""SQLite + Pydantic dual-layer memory with deduplication, conflict flagging, and FAIR JSON export."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from src.schemas import (
    EpisodicRunRecord,
    FairMemoryExport,
    KnowledgeRecord,
    UpsertOutcome,
    utc_now_iso,
)

_NORM_RE = re.compile(r"[^a-z0-9]+")
_NUM_UNIT_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z%°/0-9]+)?")


def _norm_key(text: str) -> str:
    return _NORM_RE.sub(" ", text.lower()).strip()


def _parse_numeric_and_unit(value: str) -> tuple[float | None, str | None]:
    match = _NUM_UNIT_RE.search(value.strip())
    if not match:
        return None, None
    try:
        num = float(match.group(1))
    except ValueError:
        return None, None
    unit = match.group(2).strip().lower() if match.group(2) else None
    return num, unit


def _units_compatible(unit_a: str | None, unit_b: str | None) -> bool:
    if not unit_a or not unit_b:
        return True
    return unit_a.strip().lower() == unit_b.strip().lower()


def _values_match(
    existing: KnowledgeRecord,
    incoming: KnowledgeRecord,
    rel_tol: float = 0.02,
) -> bool:
    if _norm_key(existing.value) == _norm_key(incoming.value):
        return True
    num_a = existing.numeric_value
    unit_a = existing.unit
    if num_a is None:
        num_a, parsed_u_a = _parse_numeric_and_unit(existing.value)
        unit_a = unit_a or parsed_u_a
    num_b = incoming.numeric_value
    unit_b = incoming.unit
    if num_b is None:
        num_b, parsed_u_b = _parse_numeric_and_unit(incoming.value)
        unit_b = unit_b or parsed_u_b
    if num_a is not None and num_b is not None and _units_compatible(unit_a, unit_b):
        denom = max(abs(num_a), abs(num_b), 1e-9)
        return abs(num_a - num_b) / denom <= rel_tol
    return False


def _merge_unique(left: list[str], right: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in left + right:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            merged.append(clean)
    return merged


class MemoryStore:
    """Persistent dual-layer SQLite memory store with FAIR export."""

    def __init__(self, db_path: Path | str = "data/memory.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS semantic_memory (
                    record_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    entity_norm TEXT NOT NULL,
                    metric_or_topic TEXT NOT NULL,
                    metric_norm TEXT NOT NULL,
                    value TEXT NOT NULL,
                    numeric_value REAL,
                    unit TEXT,
                    claim TEXT NOT NULL,
                    limitations TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.75,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    conflict_with_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_sem_entity_metric
                    ON semantic_memory(project_id, entity_norm, metric_norm);
                CREATE INDEX IF NOT EXISTS idx_sem_status
                    ON semantic_memory(status);

                CREATE TABLE IF NOT EXISTS episodic_memory (
                    run_id TEXT PRIMARY KEY,
                    workflow TEXT NOT NULL,
                    project_id TEXT,
                    query TEXT NOT NULL,
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    critic_iterations INTEGER NOT NULL DEFAULT 1,
                    critic_passed INTEGER NOT NULL DEFAULT 1,
                    critic_reasons_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_knowledge(row: sqlite3.Row) -> KnowledgeRecord:
        return KnowledgeRecord(
            record_id=row["record_id"],
            project_id=row["project_id"],
            entity=row["entity"],
            metric_or_topic=row["metric_or_topic"],
            value=row["value"],
            numeric_value=row["numeric_value"],
            unit=row["unit"],
            claim=row["claim"],
            limitations=row["limitations"],
            sources=json.loads(row["sources_json"]),
            confidence=row["confidence"],
            version=row["version"],
            status=row["status"],
            conflict_with=json.loads(row["conflict_with_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _row_to_episodic(row: sqlite3.Row) -> EpisodicRunRecord:
        return EpisodicRunRecord(
            run_id=row["run_id"],
            workflow=row["workflow"],
            project_id=row["project_id"],
            query=row["query"],
            plan=json.loads(row["plan_json"]),
            tool_calls=json.loads(row["tool_calls_json"]),
            critic_iterations=row["critic_iterations"],
            critic_passed=bool(row["critic_passed"]),
            critic_reasons=json.loads(row["critic_reasons_json"]),
            summary=row["summary"],
            total_tokens=row["total_tokens"],
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
        )

    def _insert_semantic_row(self, conn: sqlite3.Connection, rec: KnowledgeRecord) -> None:
        conn.execute(
            """
            INSERT INTO semantic_memory (
                record_id, project_id, entity, entity_norm, metric_or_topic, metric_norm,
                value, numeric_value, unit, claim, limitations, sources_json, confidence,
                version, status, conflict_with_json, created_at, updated_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.record_id,
                rec.project_id,
                rec.entity,
                _norm_key(rec.entity),
                rec.metric_or_topic,
                _norm_key(rec.metric_or_topic),
                rec.value,
                rec.numeric_value,
                rec.unit,
                rec.claim,
                rec.limitations,
                json.dumps(rec.sources),
                rec.confidence,
                rec.version,
                rec.status,
                json.dumps(rec.conflict_with),
                rec.created_at,
                rec.updated_at,
                json.dumps(rec.metadata),
            ),
        )

    def upsert_semantic(self, record: KnowledgeRecord, rel_tol: float = 0.02) -> UpsertOutcome:
        """Insert a semantic record with automatic deduplication and conflict flagging."""
        # Populate numeric_value / unit if not explicitly supplied
        num_val, parsed_unit = _parse_numeric_and_unit(record.value)
        incoming = record.model_copy(
            update={
                "numeric_value": record.numeric_value if record.numeric_value is not None else num_val,
                "unit": record.unit if record.unit is not None else parsed_unit,
            }
        )
        entity_norm = _norm_key(incoming.entity)
        metric_norm = _norm_key(incoming.metric_or_topic)
        now = utc_now_iso()

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM semantic_memory
                WHERE project_id = ? AND entity_norm = ? AND metric_norm = ?
                ORDER BY version ASC, created_at ASC
                """,
                (incoming.project_id, entity_norm, metric_norm),
            ).fetchall()

            existing_records = [self._row_to_knowledge(r) for r in rows]

            if not existing_records:
                stored = incoming.model_copy(update={"version": 1, "status": "active", "updated_at": now})
                self._insert_semantic_row(conn, stored)
                return UpsertOutcome(
                    action="inserted",
                    record=stored,
                    reason="No existing record for entity/metric pair.",
                )

            # Check for exact/numeric duplicate match -> merge provenance
            for existing in existing_records:
                if _values_match(existing, incoming, rel_tol=rel_tol):
                    merged_sources = _merge_unique(existing.sources, incoming.sources)
                    new_conf = max(existing.confidence, incoming.confidence)
                    new_limitations = existing.limitations or incoming.limitations
                    conn.execute(
                        """
                        UPDATE semantic_memory
                        SET sources_json = ?, confidence = ?, limitations = ?, updated_at = ?
                        WHERE record_id = ?
                        """,
                        (
                            json.dumps(merged_sources),
                            new_conf,
                            new_limitations,
                            now,
                            existing.record_id,
                        ),
                    )
                    updated = existing.model_copy(
                        update={
                            "sources": merged_sources,
                            "confidence": new_conf,
                            "limitations": new_limitations,
                            "updated_at": now,
                        }
                    )
                    return UpsertOutcome(
                        action="deduplicated",
                        record=updated,
                        matched_record_ids=[existing.record_id],
                        reason=f"Matched existing record {existing.record_id} within tolerance; merged sources.",
                    )

            # Otherwise value conflicts with existing version(s) -> retain history & flag both sides
            max_ver = max(r.version for r in existing_records)
            conflict_ids = [r.record_id for r in existing_records]
            new_rec = incoming.model_copy(
                update={
                    "version": max_ver + 1,
                    "status": "conflict",
                    "conflict_with": conflict_ids,
                    "updated_at": now,
                }
            )
            self._insert_semantic_row(conn, new_rec)

            for old in existing_records:
                updated_links = _merge_unique(old.conflict_with, [new_rec.record_id])
                conn.execute(
                    """
                    UPDATE semantic_memory
                    SET status = 'conflict', conflict_with_json = ?, updated_at = ?
                    WHERE record_id = ?
                    """,
                    (json.dumps(updated_links), now, old.record_id),
                )

            return UpsertOutcome(
                action="conflict_flagged",
                record=new_rec,
                matched_record_ids=conflict_ids,
                reason=(
                    f"Value '{new_rec.value}' conflicts with existing version(s) "
                    f"{[r.value for r in existing_records]}; history preserved."
                ),
            )

    def query_semantic(
        self,
        query: str = "",
        entity: str | None = None,
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[KnowledgeRecord]:
        """Search semantic knowledge memory with optional entity/project/status filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if project_id:
            clauses.append("(project_id = ? OR project_id = 'global')")
            params.append(project_id)
        if entity:
            clauses.append("entity_norm LIKE ?")
            params.append(f"%{_norm_key(entity)}%")
        if status:
            clauses.append("status = ?")
            params.append(status)

        sql = "SELECT * FROM semantic_memory"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC, version DESC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        records = [self._row_to_knowledge(r) for r in rows]

        if not query.strip():
            return records[:limit]

        q_terms = {t for t in _norm_key(query).split() if len(t) >= 2}
        scored: list[tuple[int, KnowledgeRecord]] = []
        for rec in records:
            hay = _norm_key(f"{rec.entity} {rec.metric_or_topic} {rec.value} {rec.claim} {rec.limitations}")
            score = sum(1 for t in q_terms if t in hay)
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda pair: (pair[0], pair[1].confidence), reverse=True)
        return [r for _, r in scored[:limit]]

    def list_conflicts(self, project_id: str | None = None) -> list[KnowledgeRecord]:
        """Return all semantic records currently flagged with ``status='conflict'``."""
        return self.query_semantic(project_id=project_id, status="conflict", limit=200)

    def log_episodic_run(self, run: EpisodicRunRecord) -> str:
        """Persist an episodic execution trace."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO episodic_memory (
                    run_id, workflow, project_id, query, plan_json, tool_calls_json,
                    critic_iterations, critic_passed, critic_reasons_json, summary,
                    total_tokens, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.workflow,
                    run.project_id,
                    run.query,
                    json.dumps(run.plan),
                    json.dumps(run.tool_calls),
                    run.critic_iterations,
                    1 if run.critic_passed else 0,
                    json.dumps(run.critic_reasons),
                    run.summary,
                    run.total_tokens,
                    run.latency_ms,
                    run.created_at,
                ),
            )
        return run.run_id

    def query_episodic_runs(
        self,
        query: str = "",
        workflow: str | None = None,
        project_id: str | None = None,
        limit: int = 10,
    ) -> list[EpisodicRunRecord]:
        """Retrieve past episodic runs for context and audit."""
        clauses: list[str] = []
        params: list[Any] = []
        if workflow:
            clauses.append("workflow = ?")
            params.append(workflow)
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        sql = "SELECT * FROM episodic_memory"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        runs = [self._row_to_episodic(r) for r in rows]

        if not query.strip():
            return runs[:limit]
        q_terms = {t for t in _norm_key(query).split() if len(t) >= 2}
        scored = [
            (sum(1 for t in q_terms if t in _norm_key(f"{r.query} {r.summary}")), r)
            for r in runs
        ]
        scored = [(s, r) for s, r in scored if s > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:limit]]

    def export_fair_json(
        self,
        output_path: Path | str | None = None,
        project_id: str | None = None,
    ) -> FairMemoryExport:
        """Export semantic memory and episodic traces as FAIR JSON."""
        semantic = self.query_semantic(project_id=project_id, limit=5000)
        episodic = self.query_episodic_runs(project_id=project_id, limit=1000)
        conflict_count = sum(1 for r in semantic if r.status == "conflict")

        envelope = FairMemoryExport(
            project_scope=project_id or "all",
            semantic_count=len(semantic),
            conflict_count=conflict_count,
            episodic_count=len(episodic),
            semantic_records=semantic,
            episodic_runs=episodic,
        )
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(envelope.model_dump_json(indent=2), encoding="utf-8")
        return envelope
