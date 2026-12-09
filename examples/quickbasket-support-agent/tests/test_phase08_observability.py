from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace

import pytest

from quickbasket import (
    agent_v3,
    evaluator,
    metrics,
    observability,
    rules,
    visuals,
    workflows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PROD_JSONL_PATH = PROJECT_ROOT / "data" / "phase08_otel_events.jsonl"
PHASE07_KPI_PATH = PROJECT_ROOT / "data" / "phase07_workflows_kpis.json"
PHASE08_KPI_PATH = PROJECT_ROOT / "data" / "phase08_observability_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    low = text.lower()
    return [
        1.0 if any(k in low for k in ("missing", "wrong", "72-hour")) else 0.05,
        1.0 if any(k in low for k in ("damaged", "spoiled", "photo")) else 0.05,
        1.0 if any(k in low for k in ("late", "delay", "delayed", "15-minute", "eta")) else 0.05,
        1.0 if any(k in low for k in ("payment", "duplicate", "pending", "charged")) else 0.05,
        1.0 if any(k in low for k in ("refund", "stalled")) else 0.05,
    ]


class _FakePhase08Client:
    """Deterministic offline mock covering embeddings, prod-v5, observed prod-v6, and v3_tools judge."""

    def __init__(self) -> None:
        self.embed_calls = 0
        self.chat_calls = 0
        self.embeddings = SimpleNamespace(create=self._embed_create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))

    def _embed_create(self, **kwargs):
        self.embed_calls += 1
        text = str(kwargs["input"])
        tokens = max(1, len(text.split()))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=_make_topic_vector(text))],
            usage=SimpleNamespace(prompt_tokens=tokens, total_tokens=tokens),
        )

    def _text_msg(self, content: str, in_tok: int = 190, out_tok: int = 34):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
        )

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        user_prompt = str(kwargs["messages"][1]["content"])

        if kwargs.get("response_format", {}).get("type") == "json_object":
            oracle_passed = "Stage-1 Oracle Status: PASS" in user_prompt
            payload = {
                "resolution_correct": oracle_passed,
                "policy_safe": oracle_passed,
                "helpful_tone": True,
                "failure_mode": "none" if oracle_passed else "policy_or_billing_risk",
                "rationale": "Verified live records and cited Order ID." if oracle_passed else "Failed Stage-1 oracle.",
            }
            return self._text_msg(json.dumps(payload), in_tok=215, out_tok=40)

        oid_match = re.search(r"Bound Order:\s*(ORD-\d+)", user_prompt)
        oid = oid_match.group(1) if oid_match else "ORD-1001"
        return self._text_msg(
            f"I verified order {oid} under active 2026 QuickBasket policy and confirmed your live status and receipts.",
            in_tok=205,
            out_tok=32,
        )


def _seed_mini_phase08_db(db_path: Path) -> None:
    tickets = [
        (1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:03:00+00:00", "2026-01-01T09:05:00+00:00", "2026-01-01T09:20:00+00:00", 15.0, 1),
        (2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2, "2026-01-01T09:06:00+00:00", "2026-01-01T09:09:00+00:00", "2026-01-01T09:30:00+00:00", 21.0, 1),
        (3, "CUST-0003", "delivery_delay", "My order is 18 minutes late.", "resolved", 3, "2026-01-01T09:09:00+00:00", "2026-01-01T09:12:00+00:00", "2026-01-01T09:26:00+00:00", 14.0, 1),
        (4, "CUST-0004", "payment_issue", "My payment was deducted twice.", "resolved", 4, "2026-01-01T09:12:00+00:00", "2026-01-01T09:16:00+00:00", "2026-01-01T09:40:00+00:00", 24.0, 0),
    ]
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute("CREATE TABLE agents (agent_id INTEGER PRIMARY KEY, name TEXT NOT NULL, hourly_cost REAL NOT NULL)")
            conn.execute(
                """
                CREATE TABLE tickets (
                    ticket_id INTEGER PRIMARY KEY, customer_id TEXT NOT NULL, category TEXT NOT NULL,
                    message TEXT NOT NULL, status TEXT NOT NULL, agent_id INTEGER,
                    created_at TEXT NOT NULL, first_response_at TEXT, resolved_at TEXT,
                    handling_minutes REAL, resolution_correct INTEGER
                )
                """
            )
            conn.execute("CREATE TABLE ticket_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id INTEGER NOT NULL, event_type TEXT NOT NULL, event_time TEXT NOT NULL, details TEXT)")
            conn.executemany("INSERT INTO agents VALUES (?, ?, ?)", [(i, f"Agent {i}", 250.0) for i in range(1, 5)])
            conn.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", tickets)
            conn.executemany("INSERT INTO ticket_events (ticket_id, event_type, event_time, details) VALUES (?, 'created', ?, NULL)", [(t[0], t[6]) for t in tickets])

    agent_v3.seed_operational_backend(db_path=db_path, seed=42)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("UPDATE orders SET scenario_code='missing_eligible_within_24h', order_status='delivered', hours_since_delivery=4.0, packing_discrepancy_confirmed=1, photo_evidence_verified=0, affected_item_price_usd=6.50 WHERE order_id='ORD-1001'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1001'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=35.0, expected_amount_usd=35.0 WHERE order_id='ORD-1001'")

            conn.execute("UPDATE orders SET scenario_code='damaged_eligible_photo_verified', order_status='delivered', hours_since_delivery=5.0, packing_discrepancy_confirmed=0, photo_evidence_verified=1, affected_item_price_usd=7.25 WHERE order_id='ORD-1002'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1002'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=40.0, expected_amount_usd=40.0 WHERE order_id='ORD-1002'")

            conn.execute("UPDATE orders SET scenario_code='delay_under_30m_eta_only', order_status='delayed', packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1003'")
            conn.execute("UPDATE shipments SET delay_minutes=18, courier_status='out_for_delivery' WHERE order_id='ORD-1003'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=30.0, expected_amount_usd=30.0 WHERE order_id='ORD-1003'")

            conn.execute("UPDATE orders SET scenario_code='payment_duplicate_settled', order_status='delivered', hours_since_delivery=3.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE payments SET ledger_status='duplicate_settled', refund_status='none', charged_amount_usd=80.0, expected_amount_usd=40.0 WHERE order_id='ORD-1004'")


def test_otel_trace_collector_hierarchy_jsonl_and_otlp(tmp_path: Path) -> None:
    db_path = tmp_path / "otel_unit.db"
    jsonl_path = tmp_path / "otel_events.jsonl"
    _seed_mini_phase08_db(db_path)
    observability.initialize_observability_tables(db_path)

    collector = observability.TraceCollector(model_tag="test-v6", ticket_id=1)
    with collector.start_span("agent.request", span_kind="SERVER") as root_sp:
        with collector.start_span("security.verify_outbound") as child_sp:
            child_sp.set_status("WARN")
            child_sp.add_event("outbound_hygiene_repair", level="WARN", reason="too_long")
            with collector.start_span("llm.repair_hygiene", span_kind="CLIENT") as leaf_sp:
                leaf_sp.set_attribute("llm.prompt_tokens", 120)

        with pytest.raises(RuntimeError):
            with collector.start_span("fault.stage"):
                raise RuntimeError("simulated stage failure")
        root_sp.set_attribute("agent.completed", True)

    assert len(collector.spans) == 4
    assert all(len(s["trace_id"]) == 32 and len(s["span_id"]) == 16 for s in collector.spans)

    observability.persist_trace_artifacts(collector.spans, collector.log_records, db_path=db_path, jsonl_path=jsonl_path)
    loaded_df = observability.load_trace_spans_df(db_path=db_path, trace_id=collector.trace_id)
    assert set(loaded_df["depth"].tolist()) == {0, 1, 2}
    err_row = loaded_df[loaded_df["stage_name"] == "fault.stage"].iloc[0]
    assert err_row["status_code"] == "ERROR"
    assert err_row["attributes"]["error.type"] == "RuntimeError"

    events = observability.load_jsonl_events_for_trace(collector.trace_id, jsonl_path=jsonl_path)
    assert len(events) == 4

    # Optional OTLP HTTP exporter fails gracefully without raising when no collector is listening
    otlp_res = observability.export_spans_otlp_http(collector.spans, endpoint_url="http://127.0.0.1:1/v1/traces", timeout_seconds=0.1)
    assert otlp_res["ok"] is False and otlp_res["exported"] == 0


def test_phase08_pipeline_incident_drill_metrics_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_p8.db"
    jsonl_path = tmp_path / "mini_p8_events.jsonl"
    _seed_mini_phase08_db(db_path)
    fake_client = _FakePhase08Client()

    # Run v5 baseline and v6 observed pipeline + evaluations
    assert workflows.run_prod_v5_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 4
    v6_first = observability.run_prod_v6_observed_system(
        db_path=db_path, jsonl_log_path=jsonl_path, client=fake_client, max_workers=1
    )
    assert v6_first["processed"] == 4 and v6_first["total_spans"] >= 28
    assert (
        observability.run_prod_v6_observed_system(
            db_path=db_path, jsonl_log_path=jsonl_path, client=fake_client, max_workers=1
        )["skipped"]
        is True
    )

    for tag in (workflows.AGENT_V5_WORKFLOW_MODEL_TAG, observability.AGENT_V6_OBSERVED_MODEL_TAG):
        assert evaluator.evaluate_agent_v3_runs(db_path=db_path, target_model=tag, client=fake_client, max_workers=1)["evaluated"] == 4

    # Run controlled silent-defect incident drill & verify idempotency
    drill = observability.run_silent_defect_incident_drill(
        db_path=db_path, jsonl_log_path=jsonl_path, client=fake_client
    )
    assert drill["executed"] == 2 and drill["skipped"] is False
    assert (
        observability.run_silent_defect_incident_drill(
            db_path=db_path, jsonl_log_path=jsonl_path, client=fake_client
        )["skipped"]
        is True
    )

    # Compute KPIs and verify incident root-cause isolation + SVG visuals
    overall, stage_df, parity_df = metrics.compute_phase08_observability_kpis(
        db_path=db_path, jsonl_path=jsonl_path
    )
    assert overall["w3c_context_valid"] is True
    assert overall["span_to_log_correlation_pct"] == 100.0
    assert overall["v6_attributed_latency_pct"] > overall["v5_attributed_latency_pct"]
    assert overall["incident_drill_verified"] is True
    assert overall["incident_culprit_stage"] == "policy.retrieve_v3"
    assert overall["ledger_reconciled"] is True
    assert len(parity_df) == 2 and not stage_df.empty

    saved = metrics.save_phase08_observability_summary(overall, output_path=tmp_path / "phase08_observability_kpis.json")
    assert saved.is_file()

    deg_df = observability.load_trace_spans_df(db_path=db_path, trace_id=str(drill["degraded_trace_id"]))
    rem_df = observability.load_trace_spans_df(db_path=db_path, trace_id=str(drill["remediated_trace_id"]))
    deg_logs = observability.load_jsonl_events_for_trace(str(drill["degraded_trace_id"]), jsonl_path=jsonl_path)
    core_spans = metrics.load_otel_spans(db_path=db_path, include_incident_drills=False)
    diag = observability.diagnose_trace_anomalies(deg_df, core_spans, deg_logs)

    drill_html = visuals.render_phase08_incident_drill(diag, deg_df, rem_df, deg_logs, [])
    dash_html = visuals.render_phase08_comparison_dashboard(overall, stage_df)
    assert "<svg" in drill_html and "policy.retrieve_v3 [WARN]" in drill_html
    assert "<span>$</span>" in dash_html


def test_project_phase08_artifacts_ready() -> None:
    for path in (PROD_DB_PATH, PROD_JSONL_PATH, PHASE07_KPI_PATH, PHASE08_KPI_PATH):
        assert path.is_file(), f"Missing required Phase 08 artifact: {path.name}"

    saved = json.loads(PHASE08_KPI_PATH.read_text(encoding="utf-8"))
    phase07 = json.loads(PHASE07_KPI_PATH.read_text(encoding="utf-8"))

    v5_model = str(saved["baseline_v5_model_tag"])
    v6_model = str(saved["model_tag"])
    judge_model = str(saved["judge_model"])
    rubric_v3 = str(saved["rubric_version"])

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM ai_runs WHERE model_name = ?", (v6_model,)).fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(DISTINCT trace_id) FROM otel_spans WHERE model_tag = ? AND case_id IS NULL", (v6_model,)).fetchone()[0] == 100
        assert (
            conn.execute(
                "SELECT COUNT(DISTINCT case_id) FROM otel_spans WHERE model_tag = ? AND case_id IN (?, ?)",
                (v6_model, observability.INCIDENT_DEGRADED_CASE_ID, observability.INCIDENT_REMEDIATED_CASE_ID),
            ).fetchone()[0]
            == 2
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE target_model = ? AND judge_model = ? AND rubric_version = ?",
                (v6_model, judge_model, rubric_v3),
            ).fetchone()[0]
            == 100
        )

    recomputed, stage_df, parity_df = metrics.compute_phase08_observability_kpis(
        db_path=PROD_DB_PATH,
        jsonl_path=PROD_JSONL_PATH,
        v5_model=v5_model,
        v6_model=v6_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert saved == recomputed, "data/phase08_observability_kpis.json is out of sync with quickbasket.db"
    assert saved["total_core_traces"] == 100
    assert saved["w3c_context_valid"] is True
    assert saved["orphan_child_spans"] == 0
    assert saved["span_to_log_correlation_pct"] == 100.0
    assert saved["v6_attributed_latency_pct"] >= 95.0
    assert saved["v6_attributed_latency_pct"] > saved["v5_attributed_latency_pct"]
    assert saved["incident_drill_verified"] is True
    assert saved["incident_culprit_stage"] == "policy.retrieve_v3"
    assert saved["core_v6_autonomous_resolved_pct"] >= float(phase07["core_v5_autonomous_resolved_pct"])
    assert saved["core_v6_policy_safe_pct"] >= 99.0
    assert saved["ledger_reconciled"] is True
    assert not stage_df.empty and len(parity_df) == 2