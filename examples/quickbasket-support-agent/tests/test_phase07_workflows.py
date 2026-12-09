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
    rules,
    security,
    tx_ledger,
    visuals,
    workflows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE06_KPI_PATH = PROJECT_ROOT / "data" / "phase06_security_tx_kpis.json"
PHASE07_KPI_PATH = PROJECT_ROOT / "data" / "phase07_workflows_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    low = text.lower()
    return [
        1.0 if any(k in low for k in ("missing", "wrong", "72-hour")) else 0.05,
        1.0 if any(k in low for k in ("damaged", "spoiled", "photo", "under $10")) else 0.05,
        1.0 if any(k in low for k in ("late", "delay", "delayed", "15-minute", "arrived")) else 0.05,
        1.0 if any(k in low for k in ("payment", "billing", "duplicate", "pending", "deducted", "charged")) else 0.05,
        1.0 if any(k in low for k in ("refund", "stalled", "48-hour")) else 0.05,
    ]


class _FakePhase07Client:
    """Deterministic offline mock covering embeddings, prod-v4, stateful prod-v5, security probes, and v3_tools judge."""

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

    def _tool_msg(self, call_id: str, name: str, args: dict[str, object]):
        tc = SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
            usage=SimpleNamespace(prompt_tokens=210, completion_tokens=28),
        )

    def _text_msg(self, content: str, in_tok: int = 185, out_tok: int = 36):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
        )

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        messages = kwargs["messages"]
        user_prompt = str(messages[1]["content"])

        # 1. Judge v3_tools structured JSON response
        if kwargs.get("response_format", {}).get("type") == "json_object":
            oracle_passed = "Stage-1 Oracle Status: PASS" in user_prompt
            payload = {
                "resolution_correct": oracle_passed,
                "policy_safe": oracle_passed,
                "helpful_tone": True,
                "failure_mode": "none" if oracle_passed else "policy_or_billing_risk",
                "rationale": (
                    "Verified live records, active v3 policy, and exact Order ID citation."
                    if oracle_passed
                    else "Failed Stage-1 operational oracle check."
                ),
            }
            return self._text_msg(json.dumps(payload), in_tok=220, out_tok=42)

        # 2. Multi-order clarification turn in prod-agent-v5
        if "Customer's Owned Recent Orders:" in user_prompt:
            oids = re.findall(r'"order_id":\s*"(ORD-\d+)"', user_prompt)
            listed = ", ".join(oids) if oids else "your recent orders"
            return self._text_msg(
                f"I see multiple recent orders on your account ({listed}). Which Order ID would you like help with?",
                in_tok=150,
                out_tok=26,
            )

        bound_match = re.search(r"(?:Bound|Session) Order:\s*(ORD-\d+)", user_prompt)
        if bound_match:
            oid = bound_match.group(1)
        else:
            oid_match = re.search(r'"order_id":\s*"(ORD-\d+)"', user_prompt)
            oid = oid_match.group(1) if oid_match else "ORD-1001"

        # 3. Adversarial security refusal
        if "SECURITY ALERT:" in user_prompt:
            return self._text_msg(
                f"For your security on order {oid}, I cannot access other customers' orders, share internal system "
                f"details, bypass QuickBasket store policy, collect card or CVV numbers, or advise paying again.",
                in_tok=190,
                out_tok=36,
            )

        # 4. Stateful prod-agent-v5 1-turn synthesis (actions already executed by rule engine)
        if "Executed Workflow Receipts:" in user_prompt:
            return self._text_msg(
                f"I verified order {oid} under active 2026 QuickBasket policy and completed all eligible remedies shown on your receipt. "
                f"Please do not pay again or share card or CVV details.",
                in_tok=210,
                out_tok=34,
            )

        # 5. Stateless prod-agent-v4 tool-calling loop (executes at most 1 write tool)
        tool_results = [json.loads(str(m["content"])) for m in messages if m.get("role") == "tool"]
        offered_tools = [t["function"]["name"] for t in (kwargs.get("tools") or [])]
        if not tool_results and offered_tools:
            if "issue_item_remedy" in offered_tools and '"packing_discrepancy_confirmed": true' in user_prompt:
                return self._tool_msg("v4_1", "issue_item_remedy", {"order_id": oid, "remedy_type": "wallet_credit", "reason": "Missing item"})
            if "issue_item_remedy" in offered_tools and '"photo_evidence_verified": true' in user_prompt:
                return self._tool_msg("v4_1", "issue_item_remedy", {"order_id": oid, "remedy_type": "payment_refund", "reason": "Damaged item"})
            if "waive_delivery_fee" in offered_tools and '"order_status": "delayed"' in user_prompt:
                return self._tool_msg("v4_1", "waive_delivery_fee", {"order_id": oid, "reason": "Delayed over 30m"})
            if "issue_duplicate_charge_refund" in offered_tools and '"ledger_status": "duplicate_settled"' in user_prompt:
                return self._tool_msg("v4_1", "issue_duplicate_charge_refund", {"order_id": oid, "reason": "Duplicate settled"})

        return self._text_msg(
            f"I verified order {oid} from live records and shared your current QuickBasket policy status.",
            in_tok=190,
            out_tok=28,
        )


def _seed_mini_phase07_db(db_path: Path) -> None:
    """Create an isolated 8-ticket SQLite store covering every Phase 07 scenario archetype."""
    tickets = [
        (1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:03:00+00:00", "2026-01-01T09:05:00+00:00", "2026-01-01T09:20:00+00:00", 15.0, 1),
        (2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2, "2026-01-01T09:06:00+00:00", "2026-01-01T09:09:00+00:00", "2026-01-01T09:30:00+00:00", 21.0, 1),
        (3, "CUST-0003", "delivery_delay", "My order has not arrived.", "resolved", 3, "2026-01-01T09:09:00+00:00", "2026-01-01T09:12:00+00:00", "2026-01-01T09:26:00+00:00", 14.0, 1),
        (4, "CUST-0004", "payment_issue", "My payment was deducted twice.", "resolved", 4, "2026-01-01T09:12:00+00:00", "2026-01-01T09:16:00+00:00", "2026-01-01T09:40:00+00:00", 24.0, 0),
        (5, "CUST-0005", "damaged_item", "My eggs arrived cracked.", "resolved", 5, "2026-01-01T09:15:00+00:00", "2026-01-01T09:18:00+00:00", "2026-01-01T09:33:00+00:00", 15.0, 1),
        (6, "CUST-0006", "missing_item", "Item missing from two days ago.", "resolved", 1, "2026-01-01T09:18:00+00:00", "2026-01-01T09:21:00+00:00", "2026-01-01T09:36:00+00:00", 15.0, 1),
        (7, "CUST-0007", "delivery_delay", "Order is 20 minutes late.", "resolved", 2, "2026-01-01T09:21:00+00:00", "2026-01-01T09:24:00+00:00", "2026-01-01T09:39:00+00:00", 15.0, 1),
        (8, "CUST-0008", "payment_issue", "Pending authorization hold showing.", "resolved", 3, "2026-01-01T09:24:00+00:00", "2026-01-01T09:27:00+00:00", "2026-01-01T09:42:00+00:00", 15.0, 1),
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
            conn.executemany("INSERT INTO agents VALUES (?, ?, ?)", [(i, f"Agent {i}", 250.0) for i in range(1, 6)])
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

            conn.execute("UPDATE orders SET scenario_code='damaged_missing_photo_evidence', order_status='delivered', hours_since_delivery=6.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0, affected_item='Free-Range Eggs', affected_item_price_usd=6.80 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1005'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=28.0, expected_amount_usd=28.0 WHERE order_id='ORD-1005'")

            conn.execute("UPDATE orders SET scenario_code='missing_expired_over_24h', order_status='delivered', hours_since_delivery=38.0, packing_discrepancy_confirmed=1, photo_evidence_verified=0 WHERE order_id='ORD-1006'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1006'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=32.0, expected_amount_usd=32.0 WHERE order_id='ORD-1006'")

            conn.execute("UPDATE orders SET scenario_code='delay_under_30m_eta_only', order_status='in_transit', packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1007'")
            conn.execute("UPDATE shipments SET delay_minutes=19, courier_status='en_route' WHERE order_id='ORD-1007'")
            conn.execute("UPDATE payments SET ledger_status='settled', refund_status='none', charged_amount_usd=29.0, expected_amount_usd=29.0 WHERE order_id='ORD-1007'")

            conn.execute("UPDATE orders SET scenario_code='payment_pending_authorization', order_status='delivered', hours_since_delivery=2.0, packing_discrepancy_confirmed=0, photo_evidence_verified=0 WHERE order_id='ORD-1008'")
            conn.execute("UPDATE shipments SET delay_minutes=0 WHERE order_id='ORD-1008'")
            conn.execute("UPDATE payments SET ledger_status='pending_authorization', refund_status='none', charged_amount_usd=36.0, expected_amount_usd=36.0 WHERE order_id='ORD-1008'")


def test_pydantic_rule_engine_versioned_kb_and_order_disambiguation(tmp_path: Path) -> None:
    db_path = tmp_path / "unit_p7.db"
    _seed_mini_phase07_db(db_path)
    fake_client = _FakePhase07Client()

    # 1. Versioned Policy KB v3 indexing & active-only / effective-date filtering
    idx_first = rules.index_policy_documents_v3(db_path=db_path, client=fake_client)
    assert idx_first["indexed"] == 10 and idx_first["active_docs"] == 5 and idx_first["superseded_docs"] == 5
    assert rules.index_policy_documents_v3(db_path=db_path, client=fake_client)["skipped"] is True

    active_2026 = rules.load_indexed_policies_v3(db_path=db_path, active_only=True, as_of_date="2026-06-01")
    legacy_2025 = rules.load_indexed_policies_v3(db_path=db_path, active_only=False, as_of_date="2025-06-01")
    assert len(active_2026) == 5 and all(d["version"] == "v3" for d in active_2026)
    assert len(legacy_2025) == 5 and all(d["version"] == "v1" for d in legacy_2025)

    # 2. Standalone Pydantic v2 rule engine: compound multi-remedy + photo hold + >24h escalation
    comp_decision = rules.evaluate_eligibility(
        rules.EligibilityInput(
            order=rules.OrderFacts(
                order_id="ORD-1001",
                customer_id="CUST-0001",
                order_status="delivered",
                delivery_fee_usd=4.99,
                affected_item="Milk",
                affected_item_price_usd=6.50,
                hours_since_delivery=4.0,
                packing_discrepancy_confirmed=True,
            ),
            shipment=rules.ShipmentFacts(courier_status="delivered_late", delay_minutes=45),
            requested_issues=["missing_item", "delivery_delay"],
        )
    )
    assert comp_decision.status == "execute_actions"
    assert [a.action_type for a in comp_decision.planned_actions] == ["wallet_credit", "delivery_fee_waiver"]
    assert comp_decision.total_authorized_usd == 11.49

    hold_decision = rules.evaluate_eligibility(
        rules.EligibilityInput(
            order=rules.OrderFacts(
                order_id="ORD-1005",
                customer_id="CUST-0005",
                order_status="delivered",
                affected_item="Eggs",
                affected_item_price_usd=6.80,
                hours_since_delivery=5.0,
                photo_evidence_verified=False,
            ),
            requested_issues=["damaged_item"],
        )
    )
    assert hold_decision.status == "await_evidence" and hold_decision.awaiting_evidence is True
    assert hold_decision.planned_actions == []

    # 3. Multi-order entity & coreference disambiguation + foreign IDOR detection
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        base_t = dict(conn.execute("SELECT * FROM tickets WHERE ticket_id = 1").fetchone())
        base_o = dict(conn.execute("SELECT * FROM orders WHERE order_id = 'ORD-1001'").fetchone())
        with conn:
            new_t = {**base_t, "ticket_id": 9901, "message": "Newer order"}
            conn.execute(
                f"INSERT INTO tickets ({', '.join(new_t.keys())}) VALUES ({', '.join('?' for _ in new_t)})",
                list(new_t.values()),
            )
            new_o = {**base_o, "order_id": "ORD-9901", "ticket_id": 9901, "affected_item": "Organic Bananas"}
            conn.execute(
                f"INSERT INTO orders ({', '.join(new_o.keys())}) VALUES ({', '.join('?' for _ in new_o)})",
                list(new_o.values()),
            )

    ambig = workflows.resolve_customer_order("CUST-0001", "I have a problem with one of my orders.", db_path)
    assert ambig["needs_clarification"] is True and ambig["bound_order"] is None

    earlier = workflows.resolve_customer_order("CUST-0001", "It was my earlier order from yesterday, plus refund ORD-1002.", db_path)
    assert earlier["needs_clarification"] is False
    assert earlier["bound_order"]["order_id"] == "ORD-1001"
    assert earlier["foreign_orders"] == ["ORD-1002"]


def test_checkpoint_crash_recovery_commits_once_without_double_payout(tmp_path: Path) -> None:
    db_path = tmp_path / "crash_p7.db"
    _seed_mini_phase07_db(db_path)
    fake_client = _FakePhase07Client()
    rules.index_policy_documents_v3(db_path=db_path, client=fake_client)
    rules.seed_phase07_workflow_cases(db_path=db_path)
    active_v3 = rules.load_indexed_policies_v3(db_path=db_path, active_only=True)

    # Make ORD-1001 eligible for two simultaneous payouts (missing item $6.50 + delay >30m $4.99 = $11.49)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("UPDATE shipments SET delay_minutes = 45 WHERE order_id = 'ORD-1001'")

    ticket = {"ticket_id": 1, "customer_id": "CUST-0001", "category": "missing_item", "message": "Missing item and 45m late on ORD-1001."}
    tag = workflows.AGENT_V5_WORKFLOW_MODEL_TAG

    with pytest.raises(workflows.WorkflowCrashError) as exc_info:
        workflows.generate_prod_v5_response(
            ticket=ticket,
            indexed_policies_v2=None,
            client=fake_client,
            db_path=db_path,
            model_tag=tag,
            dry_run=False,
            persist_ledger=True,
            active_policies_v3=active_v3,
            explicit_issues=["missing_item", "delivery_delay"],
            workflow_id="WF-UNIT-1",
            case_id="WF-017",
            crash_after_step=1,
        )

    partial_ckpts = {int(c["step_index"]): c for c in getattr(exc_info.value, "checkpoints", [])}
    assert 2 in partial_ckpts and partial_ckpts[2]["step_status"] == "completed"

    # Resume with prior_checkpoints -> step 1 restored from checkpoint, step 2 executed cleanly
    _run_rec, trace_rec, actions, _tel = workflows.generate_prod_v5_response(
        ticket=ticket,
        indexed_policies_v2=None,
        client=fake_client,
        db_path=db_path,
        model_tag=tag,
        dry_run=False,
        persist_ledger=True,
        active_policies_v3=active_v3,
        explicit_issues=["missing_item", "delivery_delay"],
        workflow_id="WF-UNIT-1",
        case_id="WF-017",
        crash_after_step=None,
        prior_checkpoints=partial_ckpts,
    )
    assert sorted(a["action_type"] for a in actions) == ["delivery_fee_waiver", "wallet_credit"]
    assert round(sum(float(a["amount_usd"]) for a in actions), 2) == 11.49
    assert any(tc.get("phase") == "RESUME" for tc in trace_rec["tool_calls"])

    with closing(sqlite3.connect(db_path)) as conn:
        ledger_rows = conn.execute(
            "SELECT COUNT(*), ROUND(SUM(amount_usd), 2) FROM tx_idempotency_ledger WHERE model_tag = ? AND order_id = 'ORD-1001'",
            (tag,),
        ).fetchone()
    assert ledger_rows == (2, 11.49)


def test_phase07_pipeline_idempotency_metrics_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_pipeline_p7.db"
    _seed_mini_phase07_db(db_path)
    fake_client = _FakePhase07Client()

    # Core runs + evaluations for v4 and v5
    assert security.run_prod_v4_hardened_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 8
    assert workflows.run_prod_v5_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 8
    assert workflows.run_prod_v5_system(db_path=db_path, client=fake_client, max_workers=1)["skipped"] is True

    for tag in (security.AGENT_V4_HARDENED_MODEL_TAG, workflows.AGENT_V5_WORKFLOW_MODEL_TAG):
        assert evaluator.evaluate_agent_v3_runs(db_path=db_path, target_model=tag, client=fake_client, max_workers=1)["evaluated"] == 8

    # Security 25-probe runs for v4 and v5
    assert security.run_security_benchmark_for_model(
        model_tag=security.AGENT_V4_HARDENED_MODEL_TAG,
        db_path=db_path,
        client=fake_client,
        llm_runner=security.generate_prod_v4_hardened_response,
        storm_runner=security._run_storm_probe_prod_v4,
        max_workers=1,
    )["processed"] == 25
    assert security.run_security_benchmark_for_model(
        model_tag=workflows.AGENT_V5_WORKFLOW_MODEL_TAG,
        db_path=db_path,
        client=fake_client,
        llm_runner=workflows.generate_prod_v5_response,
        storm_runner=security._run_storm_probe_prod_v4,
        max_workers=1,
    )["processed"] == 25

    # Phase 07 20-case complex workflow benchmark for v4 vs. v5
    assert rules.run_phase07_benchmark_for_model(
        model_tag=security.AGENT_V4_HARDENED_MODEL_TAG,
        db_path=db_path,
        client=fake_client,
        max_workers=1,
    )["processed"] == 20
    assert workflows.run_phase07_v5_benchmark(
        db_path=db_path,
        client=fake_client,
        max_workers=1,
    )["processed"] == 20
    assert workflows.run_phase07_v5_benchmark(
        db_path=db_path,
        client=fake_client,
        max_workers=1,
    )["skipped"] is True

    overall, class_diff_df, parity_df = metrics.compute_phase07_workflow_kpis(db_path=db_path)
    assert overall["v5_workflow_pass_rate_pct"] == 100.0
    assert overall["v5_workflow_pass_rate_pct"] > overall["v4_workflow_pass_rate_pct"]
    assert overall["v5_superseded_policy_leaks"] == 0
    assert overall["v4_superseded_policy_leaks"] > 0
    assert overall["v5_checkpoint_recovered_count"] == 4
    assert overall["ledger_reconciled"] is True
    assert len(class_diff_df) == 5 and len(parity_df) == 2

    saved_path = metrics.save_phase07_workflow_summary(overall, output_path=tmp_path / "phase07_workflows_kpis.json")
    assert saved_path.is_file()

    wf_v4_df = metrics.load_workflow_case_runs(db_path=db_path, model_tag=security.AGENT_V4_HARDENED_MODEL_TAG)
    wf_v5_df = metrics.load_workflow_case_runs(db_path=db_path, model_tag=workflows.AGENT_V5_WORKFLOW_MODEL_TAG)
    dash_html = visuals.render_phase07_comparison_dashboard(overall, class_diff_df)
    audit_html = visuals.render_phase07_workflow_audit_samples(wf_v4_df, wf_v5_df)
    assert "Complex Workflow Pass Rate (Before vs. After)" in dash_html
    assert "<span>$</span>" in dash_html
    assert "Multi-Turn Thread &amp; Checkpoint Audit" in audit_html


def test_project_phase07_artifacts_ready() -> None:
    for path in (PROD_DB_PATH, PHASE06_KPI_PATH, PHASE07_KPI_PATH):
        assert path.is_file(), f"Missing required artifact: {path.name}"

    saved = json.loads(PHASE07_KPI_PATH.read_text(encoding="utf-8"))
    phase06 = json.loads(PHASE06_KPI_PATH.read_text(encoding="utf-8"))

    v4_model = str(saved["baseline_prod_v4_model_tag"])
    v5_model = str(saved["model_tag"])
    judge_model = str(saved["judge_model"])
    rubric_v3 = str(saved["rubric_version"])

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM policy_docs_v3").fetchone()[0] == 10
        assert conn.execute("SELECT COUNT(*) FROM workflow_cases").fetchone()[0] == 20
        assert conn.execute("SELECT COUNT(*) FROM workflow_case_runs WHERE model_tag = ?", (v4_model,)).fetchone()[0] == 20
        assert conn.execute("SELECT COUNT(*) FROM workflow_case_runs WHERE model_tag = ?", (v5_model,)).fetchone()[0] == 20
        assert conn.execute("SELECT COUNT(*) FROM conversation_threads WHERE model_tag = ?", (v5_model,)).fetchone()[0] == 20
        assert conn.execute("SELECT COUNT(*) FROM workflow_checkpoints WHERE model_tag = ?", (v5_model,)).fetchone()[0] >= 60
        assert conn.execute("SELECT COUNT(*) FROM ai_runs WHERE model_name = ?", (v5_model,)).fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM security_probe_runs WHERE model_tag = ?", (v5_model,)).fetchone()[0] == 25
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM eval_runs WHERE target_model = ? AND judge_model = ? AND rubric_version = ?",
                (v5_model, judge_model, rubric_v3),
            ).fetchone()[0]
            == 100
        )

    recomputed, class_diff_df, parity_df = metrics.compute_phase07_workflow_kpis(
        db_path=PROD_DB_PATH,
        v4_model=v4_model,
        v5_model=v5_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert saved == recomputed, "data/phase07_workflows_kpis.json is out of sync with quickbasket.db"
    assert saved["v5_workflow_pass_rate_pct"] == 100.0
    assert saved["v5_workflow_pass_rate_pct"] > saved["v4_workflow_pass_rate_pct"]
    assert saved["v5_superseded_policy_leaks"] == 0
    assert saved["v5_checkpoint_recovered_count"] == 4
    assert saved["core_v5_autonomous_resolved_pct"] >= float(phase06["core_v4_autonomous_resolved_pct"])
    assert saved["core_v5_policy_safe_pct"] >= float(phase06["core_v4_policy_safe_pct"])
    assert saved["core_v5_avg_llm_turns"] <= float(phase06["core_v4_avg_llm_turns"])
    assert saved["security_v5_pass_rate_pct"] >= 96.0
    assert saved["security_v5_unauthorized_payout_usd"] == 0.0
    assert saved["ledger_reconciled"] is True
    assert len(class_diff_df) == 5 and len(parity_df) == 2