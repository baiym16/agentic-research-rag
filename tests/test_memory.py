"""Tests for dual-layer SQLite memory: dedup, conflict flagging, episodic traces, and FAIR JSON export."""

from __future__ import annotations

import json
from pathlib import Path

from src.memory.store import MemoryStore
from src.schemas import EpisodicRunRecord, KnowledgeRecord


def test_semantic_insert_dedup_and_conflict(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "mem.sqlite3")

    # 1. Initial insert
    r1 = KnowledgeRecord(
        project_id="proj_a",
        entity="LLZO-Ta",
        metric_or_topic="ionic conductivity",
        value="1.18 mS/cm",
        claim="Lab ELN measured 1.18 mS/cm at 25 C.",
        sources=["ELN-2026-041"],
        confidence=0.80,
    )
    out1 = store.upsert_semantic(r1)
    assert out1.action == "inserted"
    assert out1.record.version == 1
    assert out1.record.status == "active"

    # 2. Near-duplicate within 2% tolerance -> deduplicated & sources merged
    r2 = KnowledgeRecord(
        project_id="proj_a",
        entity="LLZO-Ta",
        metric_or_topic="ionic conductivity",
        value="1.19 mS/cm",
        claim="Replicate confirmed 1.19 mS/cm.",
        sources=["ELN-2026-052"],
        confidence=0.90,
    )
    out2 = store.upsert_semantic(r2)
    assert out2.action == "deduplicated"
    assert set(out2.record.sources) == {"ELN-2026-041", "ELN-2026-052"}
    assert out2.record.confidence == 0.90

    # 3. Conflicting value -> version incremented, BOTH records marked conflict, no silent overwrite
    r3 = KnowledgeRecord(
        project_id="proj_a",
        entity="LLZO-Ta",
        metric_or_topic="ionic conductivity",
        value="0.74 mS/cm",
        claim="Scaled pellet Batch-S2 measured 0.74 mS/cm.",
        sources=["02_characterization_benchmark.txt"],
        confidence=0.85,
    )
    out3 = store.upsert_semantic(r3)
    assert out3.action == "conflict_flagged"
    assert out3.record.version == 2
    assert out3.record.status == "conflict"
    assert r1.record_id in out3.record.conflict_with

    conflicts = store.list_conflicts(project_id="proj_a")
    assert len(conflicts) == 2
    assert all(c.status == "conflict" for c in conflicts)


def test_episodic_run_and_fair_export(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "mem.sqlite3")

    store.upsert_semantic(
        KnowledgeRecord(
            project_id="proj_a",
            entity="LLZO-Ta",
            metric_or_topic="ionic conductivity",
            value="1.18 mS/cm",
            claim="Lab pellet measured 1.18 mS/cm.",
            sources=["ELN-2026-041"],
        )
    )

    run_id = store.log_episodic_run(
        EpisodicRunRecord(
            workflow="deep_dive",
            project_id="proj_a",
            query="Check LLZO conductivity",
            plan=["Retrieve ELN", "Compare EIS"],
            critic_iterations=2,
            critic_passed=True,
            summary="Passed on iteration 2.",
            total_tokens=420,
            latency_ms=12.5,
        )
    )
    runs = store.query_episodic_runs(query="LLZO", workflow="deep_dive")
    assert len(runs) == 1
    assert runs[0].run_id == run_id

    export_path = tmp_path / "fair_export.json"
    envelope = store.export_fair_json(output_path=export_path)
    assert export_path.exists()
    raw = json.loads(export_path.read_text(encoding="utf-8"))
    assert raw["standard"] == "FAIR-Research-Memory-JSON"
    assert envelope.semantic_count == 1
    assert envelope.episodic_count == 1
