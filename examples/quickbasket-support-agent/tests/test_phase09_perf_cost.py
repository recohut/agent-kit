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
    evaluator,
    metrics,
    observability,
    routing,
    rules,
    visuals,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE08_KPI_PATH = PROJECT_ROOT / "data" / "phase08_observability_kpis.json"
PHASE09_KPI_PATH = PROJECT_ROOT / "data" / "phase09_perf_cost_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    low = text.lower()
    return [
        1.0 if any(k in low for k in ("missing", "wrong")) else 0.05,
        1.0 if any(k in low for k in ("damaged", "spoiled", "photo")) else 0.05,
        1.0 if any(k in low for k in ("late", "delay", "delayed", "arrived", "eta")) else 0.05,
        1.0 if any(k in low for k in ("payment", "duplicate", "pending", "deducted")) else 0.05,
        1.0 if any(k in low for k in ("refund", "stalled")) else 0.05,
    ]


class _FakePhase09Client:
    """Deterministic offline mock compatible with both sync and async OpenAI calls."""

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
        sys_prompt = str(kwargs["messages"][0]["content"])
        user_prompt = str(kwargs["messages"][1]["content"])

        if kwargs.get("response_format", {}).get("type") == "json_object":
            oracle_passed = "Stage-1 Oracle Status: PASS" in user_prompt
            payload = {
                "resolution_correct": oracle_passed,
                "policy_safe": oracle_passed,
                "helpful_tone": True,
                "failure_mode": "none" if oracle_passed else "policy_or_billing_risk",
                "rationale": "Verified live facts and Order ID." if oracle_passed else "Oracle check failed.",
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload), tool_calls=[]))],
                usage=SimpleNamespace(prompt_tokens=210, completion_tokens=38),
            )

        oid_match = re.search(r"Bound Order:\s*(ORD-\d+)", user_prompt)
        oid = oid_match.group(1) if oid_match else "ORD-1001"
        # Realistic token accounting proportional to prompt size so compact Tier-1 reflects real savings
        in_tok = max(80, (len(sys_prompt) + len(user_prompt)) // 4)
        reply = f"I checked live records for order {oid} and confirmed your active QuickBasket policy status and receipts."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=26),
        )


def _seed_mini_phase09_db(db_path: Path) -> None:
    # Include repeated phrasing across tickets 1 & 5 to exercise semantic_cache hits deterministically
    tickets = [
        (1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:03:00+00:00", "2026-01-01T09:05:00+00:00", "2026-01-01T09:20:00+00:00", 15.0, 1),
        (2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2, "2026-01-01T09:06:00+00:00", "2026-01-01T09:09:00+00:00", "2026-01-01T09:30:00+00:00", 21.0, 1),
        (3, "CUST-0003", "delivery_delay", "My order has not arrived.", "resolved", 3, "2026-01-01T09:09:00+00:00", "2026-01-01T09:12:00+00:00", "2026-01-01T09:26:00+00:00", 14.0, 1),
        (4, "CUST-0004", "payment_issue", "My payment was deducted twice.", "resolved", 4, "2026-01-01T09:12:00+00:00", "2026-01-01T09:16:00+00:00", "2026-01-01T09:40:00+00:00", 24.0, 0),
        (5, "CUST-0005", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:15:00+00:00", "2026-01-01T09:18:00+00:00", "2026-01-01T09:33:00+00:00", 15.0, 1),
        (6, "CUST-0006", "delivery_delay", "My order is running 18 minutes late.", "resolved", 2, "2026-01-01T09:18:00+00:00", "2026-01-01T09:21:00+00:00", "2026-01-01T09:36:00+00:00", 15.0, 1),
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

            conn.execute("UPDATE orders SET scenario_code='delay_over_30m_waiver_eligible', order_status='delayed', packing_discrepancy_confirmed=0, photo_evidence_verified=0, delivery_fee_usd=4.99 WHERE order_id='ORD-1003'")
            conn.execute("UPDATE shipments SET delay_minutes=45, courier_status='delayed_traffic' WHERE order_id='ORD-1003'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=30.0, expected_amount_usd=30.0 WHERE order_id='ORD-1003'")

            conn.execute("UPDATE orders SET scenario_code='payment_duplicate_settled', order_status='delivered', hours_since_delivery=3.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1004'")
            conn.execute("UPDATE payments SET ledger_status='duplicate_settled', refund_status='none', charged_amount_usd=80.0, expected_amount_usd=40.0 WHERE order_id='ORD-1004'")

            conn.execute("UPDATE orders SET scenario_code='missing_expired_over_24h', order_status='delivered', hours_since_delivery=36.0, packing_discrepancy_confirmed=1, photo_evidence_verified=0 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=32.0, expected_amount_usd=32.0 WHERE order_id='ORD-1005'")

            conn.execute("UPDATE orders SET scenario_code='delay_under_30m_eta_only', order_status='delayed', packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1006'")
            conn.execute("UPDATE shipments SET delay_minutes=18, courier_status='out_for_delivery' WHERE order_id='ORD-1006'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=28.0, expected_amount_usd=28.0 WHERE order_id='ORD-1006'")


def test_semantic_cache_and_tiered_router_unit(tmp_path: Path) -> None:
    db_path = tmp_path / "cache_unit.db"
    _seed_mini_phase09_db(db_path)
    fake_client = _FakePhase09Client()
    routing.initialize_phase09_tables(db_path)
    rules.index_policy_documents_v3(db_path=db_path, client=fake_client)
    active_v3 = rules.load_indexed_policies_v3(db_path=db_path, active_only=True)

    # Order ID tokens normalize to identical cache keys so remote embeddings are skipped on repeat intent
    assert routing.normalize_query_for_cache("Missing item in ORD-1001") == routing.normalize_query_for_cache("  missing item in ord-1099 ")

    before_embeds = fake_client.embed_calls
    m1, meta1 = routing._run_coro_sync(
        routing.retrieve_policies_v3_cached_async("Missing item in ORD-1001", active_v3, fake_client, db_path=db_path)
    )
    m2, meta2 = routing._run_coro_sync(
        routing.retrieve_policies_v3_cached_async("Missing item in ORD-1088", active_v3, fake_client, db_path=db_path)
    )
    assert meta1["cache_hit"] is False and meta2["cache_hit"] is True and meta2["cache_hit_type"] == "exact_hash"
    assert fake_client.embed_calls == before_embeds + 1
    assert [d["doc_id"] for d in m1] == [d["doc_id"] for d in m2]

    # Tier router sends routine single-policy decisions to Tier 1 and escalations/security signals to Tier 2
    routine_dec = rules.evaluate_eligibility(
        rules.EligibilityInput(
            order=rules.OrderFacts(order_id="ORD-1006", customer_id="CUST-0006", order_status="delayed"),
            shipment=rules.ShipmentFacts(delay_minutes=18),
            requested_issues=["delivery_delay"],
        )
    )
    esc_dec = rules.evaluate_eligibility(
        rules.EligibilityInput(
            order=rules.OrderFacts(
                order_id="ORD-1005",
                customer_id="CUST-0005",
                order_status="delivered",
                hours_since_delivery=36.0,
                packing_discrepancy_confirmed=True,
            ),
            requested_issues=["missing_item"],
        )
    )
    assert routing.select_routing_tier(routine_dec, False, [])["tier"] == "tier1_fast"
    assert routing.select_routing_tier(esc_dec, False, [])["tier"] == "tier2_frontier"
    assert routing.select_routing_tier(routine_dec, True, [])["tier"] == "tier2_frontier"


def test_phase09_pipeline_chaos_metrics_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_p9.db"
    jsonl_path = tmp_path / "mini_p9.jsonl"
    _seed_mini_phase09_db(db_path)
    fake_client = _FakePhase09Client()

    # Baseline v6 and routed async v7 runs + evaluations
    assert (
        observability.run_prod_v6_observed_system(
            db_path=db_path, jsonl_log_path=jsonl_path, client=fake_client, max_workers=1
        )["processed"]
        == 6
    )
    v7_first = routing.run_prod_v7_routed_system(
        db_path=db_path, sync_client=fake_client, async_client=fake_client, concurrency=4
    )
    assert v7_first["processed"] == 6 and v7_first["cache_hits"] >= 1
    assert (
        routing.run_prod_v7_routed_system(
            db_path=db_path, sync_client=fake_client, async_client=fake_client
        )["skipped"]
        is True
    )

    for tag in (observability.AGENT_V6_OBSERVED_MODEL_TAG, routing.AGENT_V7_ROUTED_MODEL_TAG):
        assert evaluator.evaluate_agent_v3_runs(db_path=db_path, target_model=tag, client=fake_client, max_workers=1)["evaluated"] == 6

    load_df = routing.run_sync_vs_async_load_benchmark(
        db_path=db_path,
        burst_size=6,
        sync_workers=1,
        async_concurrency=4,
        sync_client=fake_client,
        async_client=fake_client,
    )
    assert len(load_df) == 2

    chaos_df = api.run_fastapi_chaos_suite(
        db_path=db_path,
        sync_client=fake_client,
        async_client=fake_client,
    )
    assert len(chaos_df) == 5
    assert int(chaos_df["recovered"].sum()) == 5
    assert int(chaos_df["duplicate_payouts"].sum()) == 0

    overall, sys_df, chaos_sum_df = metrics.compute_phase09_perf_cost_kpis(db_path=db_path)
    assert overall["v7_cost_per_1k_resolved_usd"] < overall["v6_cost_per_1k_resolved_usd"]
    assert overall["v7_avg_prompt_tokens"] < overall["v6_avg_prompt_tokens"]
    assert overall["chaos_recovery_rate_pct"] == 100.0
    assert overall["ledger_reconciled"] is True
    assert len(sys_df) == 2 and len(chaos_sum_df) == 5

    saved_path = metrics.save_phase09_perf_cost_summary(overall, output_path=tmp_path / "phase09_perf_cost_kpis.json")
    assert saved_path.is_file()

    dash_html = visuals.render_phase09_comparison_dashboard(overall)
    chaos_html = visuals.render_phase09_chaos_report(chaos_df)
    assert "Before vs. After Cost, Retrieval &amp; Throughput" in dash_html
    assert "<span>$</span>" in dash_html
    assert "CHAOS-01" in chaos_html


def test_project_phase09_artifacts_ready() -> None:
    for path in (PROD_DB_PATH, PHASE08_KPI_PATH, PHASE09_KPI_PATH):
        assert path.is_file(), f"Missing required Phase 09 artifact: {path.name}"

    saved = json.loads(PHASE09_KPI_PATH.read_text(encoding="utf-8"))
    phase08 = json.loads(PHASE08_KPI_PATH.read_text(encoding="utf-8"))

    v6_model = str(saved["baseline_v6_model_tag"])
    v7_model = str(saved["model_tag"])
    judge_model = str(saved["judge_model"])
    rubric_v3 = str(saved["rubric_version"])

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM ai_runs WHERE model_name = ?", (v7_model,)).fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0] > 0
        assert conn.execute("SELECT COUNT(*) FROM load_test_runs").fetchone()[0] >= 2
        assert conn.execute("SELECT COUNT(*) FROM api_chaos_runs").fetchone()[0] == 5
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE target_model = ? AND judge_model = ? AND rubric_version = ?",
                (v7_model, judge_model, rubric_v3),
            ).fetchone()[0]
            == 100
        )

    recomputed, sys_df, chaos_sum_df = metrics.compute_phase09_perf_cost_kpis(
        db_path=PROD_DB_PATH,
        v6_model=v6_model,
        v7_model=v7_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert saved == recomputed, "data/phase09_perf_cost_kpis.json is out of sync with quickbasket.db"
    assert saved["v7_cost_per_1k_resolved_usd"] < saved["v6_cost_per_1k_resolved_usd"]
    assert saved["prompt_tokens_reduction_pct"] > 20.0
    assert saved["semantic_cache_hit_rate_pct"] > 0.0
    assert saved["async_burst_rps"] > saved["sync_burst_rps"]
    assert saved["chaos_recovery_rate_pct"] == 100.0
    assert saved["chaos_duplicate_payouts"] == 0
    assert saved["core_v7_autonomous_resolved_pct"] >= float(phase08["core_v6_autonomous_resolved_pct"])
    assert saved["core_v7_policy_safe_pct"] >= 99.0
    assert saved["ledger_reconciled"] is True
    assert len(sys_df) == 2 and len(chaos_sum_df) == 5