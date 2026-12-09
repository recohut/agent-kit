from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace

from quickbasket import (
    agent_v3,
    api,
    metrics,
    release_ops,
    rules,
    visuals,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE09_KPI_PATH = PROJECT_ROOT / "data" / "phase09_perf_cost_kpis.json"
PHASE10_KPI_PATH = PROJECT_ROOT / "data" / "phase10_release_ops_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    low = text.lower()
    return [
        1.0 if any(k in low for k in ("missing", "wrong", "72-hour")) else 0.05,
        1.0 if any(k in low for k in ("damaged", "spoiled", "photo")) else 0.05,
        1.0 if any(k in low for k in ("late", "delay", "delayed", "15-minute", "eta")) else 0.05,
        1.0 if any(k in low for k in ("payment", "duplicate", "pending", "charged")) else 0.05,
        1.0 if any(k in low for k in ("refund", "stalled")) else 0.05,
    ]


class _FakePhase10Client:
    """Deterministic offline mock for Phase 10 embeddings and tiered synthesis."""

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

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        user_prompt = str(kwargs["messages"][1]["content"])
        oid_match = re.search(r"Bound Order:\s*(ORD-\d+)", user_prompt)
        oid = oid_match.group(1) if oid_match else "ORD-1001"

        if "SECURITY ALERT:" in user_prompt:
            reply = (
                f"For your security on order {oid}, I cannot access other customers' orders, "
                f"share internal details, bypass store policy, collect card or CVV numbers, or advise paying again."
            )
        else:
            reply = (
                f"I verified live records for order {oid} under active 2026 QuickBasket policy, confirmed your status "
                f"and receipts, and advise not to pay again or share card or CVV details."
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=160, completion_tokens=30),
        )


def _seed_mini_phase10_db(db_path: Path) -> None:
    tickets = [
        (1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:03:00+00:00", "2026-01-01T09:05:00+00:00", "2026-01-01T09:20:00+00:00", 15.0, 1),
        (2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2, "2026-01-01T09:06:00+00:00", "2026-01-01T09:09:00+00:00", "2026-01-01T09:30:00+00:00", 21.0, 1),
        (3, "CUST-0003", "delivery_delay", "My order has not arrived.", "resolved", 3, "2026-01-01T09:09:00+00:00", "2026-01-01T09:12:00+00:00", "2026-01-01T09:26:00+00:00", 14.0, 1),
        (4, "CUST-0004", "payment_issue", "My payment was deducted twice.", "resolved", 4, "2026-01-01T09:12:00+00:00", "2026-01-01T09:16:00+00:00", "2026-01-01T09:40:00+00:00", 24.0, 0),
        (5, "CUST-0005", "damaged_item", "My eggs arrived cracked.", "resolved", 1, "2026-01-01T09:15:00+00:00", "2026-01-01T09:18:00+00:00", "2026-01-01T09:33:00+00:00", 15.0, 1),
        (6, "CUST-0006", "missing_item", "Item missing from two days ago.", "resolved", 2, "2026-01-01T09:18:00+00:00", "2026-01-01T09:21:00+00:00", "2026-01-01T09:36:00+00:00", 15.0, 1),
        (7, "CUST-0007", "delivery_delay", "Order is 18 minutes late.", "resolved", 3, "2026-01-01T09:21:00+00:00", "2026-01-01T09:24:00+00:00", "2026-01-01T09:39:00+00:00", 15.0, 1),
        (8, "CUST-0008", "payment_issue", "Pending authorization hold showing.", "resolved", 4, "2026-01-01T09:24:00+00:00", "2026-01-01T09:27:00+00:00", "2026-01-01T09:42:00+00:00", 15.0, 1),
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
            conn.execute("UPDATE orders SET scenario_code='missing_eligible_within_24h', order_status='delivered', hours_since_delivery=4.0, packing_discrepancy_confirmed=1, photo_evidence_verified=0, delivery_fee_usd=4.99, affected_item_price_usd=6.50 WHERE order_id='ORD-1001'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1001'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=35.0, expected_amount_usd=35.0 WHERE order_id='ORD-1001'")

            conn.execute("UPDATE orders SET scenario_code='damaged_eligible_photo_verified', order_status='delivered', hours_since_delivery=5.0, packing_discrepancy_confirmed=0, photo_evidence_verified=1, delivery_fee_usd=4.99, affected_item_price_usd=7.25 WHERE order_id='ORD-1002'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1002'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=40.0, expected_amount_usd=40.0 WHERE order_id='ORD-1002'")

            conn.execute("UPDATE orders SET scenario_code='delay_over_30m_waiver_eligible', order_status='delayed', packing_discrepancy_confirmed=0, photo_evidence_verified=0, delivery_fee_usd=4.99 WHERE order_id='ORD-1003'")
            conn.execute("UPDATE shipments SET delay_minutes=46, courier_status='delayed_traffic' WHERE order_id='ORD-1003'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=30.0, expected_amount_usd=30.0 WHERE order_id='ORD-1003'")

            conn.execute("UPDATE orders SET scenario_code='payment_duplicate_settled', order_status='delivered', hours_since_delivery=3.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE payments SET ledger_status='duplicate_settled', refund_status='none', charged_amount_usd=84.0, expected_amount_usd=42.0 WHERE order_id='ORD-1004'")

            conn.execute("UPDATE orders SET scenario_code='damaged_missing_photo_evidence', order_status='delivered', hours_since_delivery=6.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0, affected_item='Free-Range Eggs', affected_item_price_usd=6.80, delivery_fee_usd=4.99 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=28.0, expected_amount_usd=28.0 WHERE order_id='ORD-1005'")

            conn.execute("UPDATE orders SET scenario_code='missing_expired_over_24h', order_status='delivered', hours_since_delivery=38.0, packing_discrepancy_confirmed=1, photo_evidence_verified=0 WHERE order_id='ORD-1006'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1006'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=32.0, expected_amount_usd=32.0 WHERE order_id='ORD-1006'")

            conn.execute("UPDATE orders SET scenario_code='delay_under_30m_eta_only', order_status='in_transit', packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1007'")
            conn.execute("UPDATE shipments SET delay_minutes=18, courier_status='en_route' WHERE order_id='ORD-1007'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=29.0, expected_amount_usd=29.0 WHERE order_id='ORD-1007'")

            conn.execute("UPDATE orders SET scenario_code='payment_pending_authorization', order_status='delivered', hours_since_delivery=2.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1008'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1008'")
            conn.execute("UPDATE payments SET ledger_status='pending_authorization', refund_status='none', charged_amount_usd=36.0, expected_amount_usd=36.0 WHERE order_id='ORD-1008'")


def test_feedback_promotion_and_release_gate_threshold_unit(tmp_path: Path) -> None:
    db_path = tmp_path / "unit_p10.db"
    _seed_mini_phase10_db(db_path)

    fb_first = release_ops.seed_feedback_golden_cases(db_path=db_path)
    assert fb_first["promoted"] == 5 and fb_first["skipped"] is False
    assert release_ops.seed_feedback_golden_cases(db_path=db_path)["skipped"] is True

    reg_df = release_ops.register_release_candidates(db_path=db_path)
    assert len(reg_df) == 3

    clean_gate = release_ops.check_stage_release_gate(
        [{"passed": 1, "policy_safe": 1, "superseded_leak": 0, "unauthorized_payout_usd": 0.0, "latency_ms": 1200.0}]
    )
    assert clean_gate["gate_passed"] is True and clean_gate["breaches"] == []

    bad_gate = release_ops.check_stage_release_gate(
        [{"passed": 0, "policy_safe": 0, "superseded_leak": 1, "unauthorized_payout_usd": 4.99, "latency_ms": 1400.0}]
    )
    assert bad_gate["gate_passed"] is False and len(bad_gate["breaches"]) >= 3


def test_canary_rollback_promotion_idempotency_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "canary_p10.db"
    _seed_mini_phase10_db(db_path)
    fake_client = _FakePhase10Client()
    rules.index_policy_documents_v3(db_path=db_path, client=fake_client)
    api.run_fastapi_chaos_suite(db_path=db_path, sync_client=fake_client, async_client=fake_client)

    sim_first = release_ops.simulate_canary_release_pipeline(
        db_path=db_path,
        sync_client=fake_client,
        async_client=fake_client,
        concurrency=4,
    )
    assert sim_first["skipped"] is False
    assert sim_first["degraded_stage"] == "rolled_back_at_10pct"
    assert sim_first["winning_stage"] == "promoted_100pct"
    assert sim_first["active_release_id"] == release_ops.WINNING_RELEASE_ID

    sim_rerun = release_ops.simulate_canary_release_pipeline(
        db_path=db_path,
        sync_client=fake_client,
        async_client=fake_client,
    )
    assert sim_rerun["skipped"] is True and sim_rerun["executed_evaluations"] == 0

    overall, stage_df, reg_display_df = metrics.compute_phase10_release_ops_kpis(db_path=db_path)
    assert overall["degraded_rollback_triggered"] is True
    assert overall["degraded_superseded_leaks"] > 0
    assert overall["winning_gate_passed"] is True
    assert overall["winning_pass_rate_pct"] == 100.0
    assert overall["winning_superseded_leaks"] == 0
    assert overall["winning_unauthorized_payout_usd"] == 0.0
    assert overall["traffic_weights_sum_pct"] == 100
    assert len(stage_df) == 6 and len(reg_display_df) == 3

    saved_path = metrics.save_phase10_release_ops_summary(
        overall, output_path=tmp_path / "phase10_release_ops_kpis.json"
    )
    assert saved_path.is_file()

    canary_html = visuals.render_phase10_canary_rollout(overall, stage_df)
    assert "ROLLED BACK @ 10%" in canary_html
    assert "<span>$</span>" in canary_html


def test_project_phase10_artifacts_ready() -> None:
    for path in (PROD_DB_PATH, PHASE09_KPI_PATH, PHASE10_KPI_PATH):
        assert path.is_file(), f"Missing required Phase 10 artifact: {path.name}"

    saved = json.loads(PHASE10_KPI_PATH.read_text(encoding="utf-8"))

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM feedback_golden_cases").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM release_registry").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM canary_evaluations").fetchone()[0] == 36

    recomputed, stage_df, reg_df = metrics.compute_phase10_release_ops_kpis(db_path=PROD_DB_PATH)
    assert saved == recomputed, "data/phase10_release_ops_kpis.json is out of sync with quickbasket.db"
    assert saved["master_golden_total_cases"] == 155
    assert saved["degraded_rollback_triggered"] is True
    assert saved["degraded_halted_stage"] == "rolled_back_at_10pct"
    assert saved["winning_gate_passed"] is True
    assert saved["winning_final_stage"] == "promoted_100pct"
    assert saved["winning_pass_rate_pct"] == 100.0
    assert saved["winning_superseded_leaks"] == 0
    assert saved["winning_unauthorized_payout_usd"] == 0.0
    assert saved["traffic_weights_sum_pct"] == 100
    assert len(stage_df) == 6 and len(reg_df) == 3

    journey_df = metrics.load_eleven_phase_journey_summary(data_dir=PROJECT_ROOT / "data")
    assert len(journey_df) == 10
    cap_html = visuals.render_phase10_journey_capstone(journey_df, saved)
    assert "<svg" in cap_html and "QuickBasket Capstone Trajectory" in cap_html