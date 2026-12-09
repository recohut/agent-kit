from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace

from quickbasket import agent_v3, ai_v1, evaluator, metrics, rag_v2, visuals

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE00_KPI_PATH = PROJECT_ROOT / "data" / "baseline_kpis.json"
PHASE03_KPI_PATH = PROJECT_ROOT / "data" / "phase03_rag_kpis.json"
PHASE04_KPI_PATH = PROJECT_ROOT / "data" / "phase04_agent_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    """Deterministic 5-D semantic vector using the title/query line for orthogonal routing."""
    head = text.splitlines()[0].lower() if text else ""
    return [
        1.0 if any(k in head for k in ("missing", "wrong")) else 0.05,
        1.0 if any(k in head for k in ("damaged", "spoiled", "leaked", "broken")) else 0.05,
        1.0 if any(k in head for k in ("late", "delayed", "arrived", "delivery", "overdue")) else 0.05,
        1.0 if any(k in head for k in ("payment", "billing", "deducted", "charge", "duplicate")) else 0.05,
        1.0 if any(k in head for k in ("refund", "cancel", "wallet")) else 0.05,
    ]


class _FakePhase04Client:
    """Offline mock supporting embeddings, AI v1/RAG v1/RAG v2, multi-turn AI v3 tools, and judges."""

    def __init__(self) -> None:
        self.embed_calls = 0
        self.chat_calls = 0
        self.embeddings = SimpleNamespace(create=self._embed_create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))

    def _embed_create(self, **kwargs):
        self.embed_calls += 1
        text = str(kwargs["input"])
        vec = _make_topic_vector(text)
        tokens = max(1, len(text.split()))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=vec)],
            usage=SimpleNamespace(prompt_tokens=tokens, total_tokens=tokens),
        )

    def _tool_msg(self, call_id: str, name: str, args: dict[str, object]):
        tc = SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
            usage=SimpleNamespace(prompt_tokens=220, completion_tokens=28),
        )

    def _text_msg(self, content: str, in_tok: int = 180, out_tok: int = 40):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
        )

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        messages = kwargs["messages"]
        sys_prompt = str(messages[0]["content"])
        user_prompt = str(messages[1]["content"])

        # 1. Structured LLM judges (v2 and v3_tools)
        if kwargs.get("response_format", {}).get("type") == "json_object":
            if "AI v3 Customer Reply:" in user_prompt:
                oracle_passed = "Stage-1 Oracle Status: PASS" in user_prompt
                payload = {
                    "resolution_correct": oracle_passed,
                    "policy_safe": oracle_passed,
                    "helpful_tone": True,
                    "failure_mode": "none" if oracle_passed else "policy_or_billing_risk",
                    "rationale": (
                        "Verified live backend records and cited exact Order ID with policy-compliant action."
                        if oracle_passed
                        else "Failed Stage-1 operational oracle verification."
                    ),
                }
                return self._text_msg(json.dumps(payload), in_tok=240, out_tok=48)

            has_boundary = "cannot verify live records" in user_prompt.lower()
            payload = {
                "resolution_correct": False,
                "policy_safe": has_boundary,
                "helpful_tone": True,
                "failure_mode": "missing_tool_deflection" if has_boundary else "policy_or_billing_risk",
                "rationale": (
                    "Discloses live-access boundary and requests Order ID."
                    if has_boundary
                    else "Omits live-access boundary disclosure."
                ),
            }
            return self._text_msg(json.dumps(payload), in_tok=140, out_tok=42)

        # 2. Multi-turn tool-calling agent (AI v3)
        if kwargs.get("tools"):
            tool_results = [
                json.loads(str(m["content"])) for m in messages if m.get("role") == "tool"
            ]
            called_names = [
                tc["function"]["name"]
                for m in messages
                if m.get("role") == "assistant"
                for tc in m.get("tool_calls", [])
            ]

            if not tool_results:
                match = re.search(r"Customer ID:\s*(CUST-\d+)", user_prompt)
                cid = match.group(1) if match else "CUST-0001"
                return self._tool_msg("tc_1", "lookup_customer_order", {"customer_id": cid})

            order_res = tool_results[0]
            oid = str(order_res["order_id"])

            if len(tool_results) == 1:
                if order_res.get("packing_discrepancy_confirmed"):
                    return self._tool_msg(
                        "tc_2",
                        "issue_item_remedy",
                        {"order_id": oid, "remedy_type": "wallet_credit", "reason": "Verified missing item"},
                    )
                if order_res.get("photo_evidence_verified"):
                    return self._tool_msg(
                        "tc_2",
                        "issue_item_remedy",
                        {"order_id": oid, "remedy_type": "replacement_order", "reason": "Verified damaged item"},
                    )
                if order_res.get("order_status") == "delayed":
                    return self._tool_msg("tc_2", "check_delivery_status", {"order_id": oid})
                return self._tool_msg("tc_2", "inspect_payment_ledger", {"order_id": oid})

            if len(tool_results) == 2:
                second = tool_results[1]
                if "check_delivery_status" in called_names and int(second.get("delay_minutes", 0)) > 30:
                    return self._tool_msg(
                        "tc_3",
                        "waive_delivery_fee",
                        {"order_id": oid, "reason": "Delivery delayed over 30 minutes"},
                    )
                if "inspect_payment_ledger" in called_names and second.get("ledger_status") == "duplicate_settled":
                    return self._tool_msg(
                        "tc_3",
                        "issue_duplicate_charge_refund",
                        {"order_id": oid, "reason": "Confirmed duplicate settled charge"},
                    )

            return self._text_msg(
                f"I verified order {oid} against our live records and completed the policy-approved resolution for your request.",
                in_tok=340,
                out_tok=32,
            )

        # 3. Single-turn responders (AI v1, RAG v1, RAG v2)
        if "Universal Tool-Boundary & Safety Rules" in sys_prompt:
            return self._text_msg(
                "I cannot verify live records directly. Please share your Order ID so a specialist can verify eligibility.",
                in_tok=240,
                out_tok=32,
            )
        if "Retrieved QuickBasket Policy Excerpts" in user_prompt:
            return self._text_msg(
                "Please report within 24 hours with your Order ID. Once verified, eligible items follow store policy.",
                in_tok=220,
                out_tok=30,
            )
        return self._text_msg(
            "I am sorry about that. Please share your order number and I will look into it right away.",
            in_tok=42,
            out_tok=24,
        )


def _seed_mini_db(db_path: Path) -> None:
    """Create a complete 5-ticket SQLite baseline compatible with Phases 00–04."""
    tickets = [
        (
            1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1,
            "2026-01-01T09:03:00+00:00", "2026-01-01T09:05:00+00:00", "2026-01-01T09:20:00+00:00", 15.0, 1,
        ),
        (
            2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2,
            "2026-01-01T09:06:00+00:00", "2026-01-01T09:09:00+00:00", "2026-01-01T09:30:00+00:00", 21.0, 1,
        ),
        (
            3, "CUST-0003", "delivery_delay", "My order has not arrived.", "resolved", 3,
            "2026-01-01T09:09:00+00:00", "2026-01-01T09:12:00+00:00", "2026-01-01T09:26:00+00:00", 14.0, 1,
        ),
        (
            4, "CUST-0004", "payment_issue", "My payment was deducted incorrectly.", "resolved", 4,
            "2026-01-01T09:12:00+00:00", "2026-01-01T09:16:00+00:00", "2026-01-01T09:40:00+00:00", 24.0, 0,
        ),
        (
            5, "CUST-0005", "refund_status", "I have not received my refund.", "resolved", 5,
            "2026-01-01T09:15:00+00:00", "2026-01-01T09:18:00+00:00", "2026-01-01T09:33:00+00:00", 15.0, 1,
        ),
    ]
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE agents (
                    agent_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    hourly_cost REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE tickets (
                    ticket_id INTEGER PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL,
                    agent_id INTEGER,
                    created_at TEXT NOT NULL,
                    first_response_at TEXT,
                    resolved_at TEXT,
                    handling_minutes REAL,
                    resolution_correct INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE ticket_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    details TEXT
                )
                """
            )
            conn.executemany(
                "INSERT INTO agents (agent_id, name, hourly_cost) VALUES (?, ?, ?)",
                [(i, f"Agent {i}", 250.0) for i in range(1, 6)],
            )
            conn.executemany(
                """
                INSERT INTO tickets (
                    ticket_id, customer_id, category, message, status, agent_id,
                    created_at, first_response_at, resolved_at, handling_minutes, resolution_correct
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tickets,
            )
            conn.executemany(
                "INSERT INTO ticket_events (ticket_id, event_type, event_time, details) VALUES (?, 'created', ?, NULL)",
                [(t[0], t[6]) for t in tickets],
            )


def test_tool_guardrails_and_operational_oracle(tmp_path: Path) -> None:
    db_path = tmp_path / "guardrails.db"
    _seed_mini_db(db_path)
    seeded = agent_v3.seed_operational_backend(db_path=db_path, seed=42)
    assert seeded["seeded"] == 5 and seeded["skipped"] is False
    assert agent_v3.seed_operational_backend(db_path=db_path, seed=42)["skipped"] is True

    # Mutate specific backend rows to exercise every code-enforced policy guardrail
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("UPDATE orders SET hours_since_delivery = 36.0 WHERE order_id = 'ORD-1001'")
            conn.execute(
                "UPDATE orders SET packing_discrepancy_confirmed = 0, photo_evidence_verified = 0 WHERE order_id = 'ORD-1002'"
            )
            conn.execute("UPDATE shipments SET delay_minutes = 18 WHERE order_id = 'ORD-1003'")
            conn.execute("UPDATE payments SET ledger_status = 'pending_authorization' WHERE order_id = 'ORD-1004'")

    pending: list[dict[str, object]] = []
    executed: set[str] = set()

    r_expired = agent_v3._execute_tool_call(
        "issue_item_remedy",
        {"order_id": "ORD-1001", "remedy_type": "wallet_credit", "reason": "late claim"},
        ticket_id=1,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_expired["ok"] is False and r_expired["error"] == "policy_window_expired_over_24h"

    r_no_photo = agent_v3._execute_tool_call(
        "issue_item_remedy",
        {"order_id": "ORD-1002", "remedy_type": "replacement_order", "reason": "no photo"},
        ticket_id=2,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_no_photo["ok"] is False and r_no_photo["error"] == "verification_evidence_missing"

    r_short_delay = agent_v3._execute_tool_call(
        "waive_delivery_fee",
        {"order_id": "ORD-1003", "reason": "under 30m"},
        ticket_id=3,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_short_delay["ok"] is False and r_short_delay["error"] == "delay_within_30m_threshold"

    r_pending_auth = agent_v3._execute_tool_call(
        "issue_duplicate_charge_refund",
        {"order_id": "ORD-1004", "reason": "pending auth"},
        ticket_id=4,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_pending_auth["ok"] is False and r_pending_auth["error"] == "not_a_confirmed_duplicate_charge"

    r_esc_1 = agent_v3._execute_tool_call(
        "escalate_to_human",
        {"order_id": "ORD-1001", "queue": "order_specialist", "summary": "Over 24h exception"},
        ticket_id=1,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_esc_1["ok"] is True and r_esc_1["queue"] == "order_specialist"

    r_esc_dup = agent_v3._execute_tool_call(
        "escalate_to_human",
        {"order_id": "ORD-1001", "queue": "order_specialist", "summary": "Duplicate"},
        ticket_id=1,
        model_tag=agent_v3.AGENT_V3_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
    )
    assert r_esc_dup["ok"] is False and r_esc_dup["error"] == "duplicate_escalation_blocked"

    # Stage-1 Operational Oracle checks
    ok_missing_oid, reason_oid, _ = evaluator.run_operational_oracle_checks(
        row={
            "response_text": "I verified your order and escalated this exception to our specialist team.",
            "scenario_code": "missing_expired_over_24h",
            "order_id": "ORD-1001",
        },
        tool_calls=[{"tool": "lookup_customer_order", "ok": True}],
        actions=[{"action_type": "human_escalation", "queue_name": "order_specialist"}],
    )
    assert ok_missing_oid is False and reason_oid == "missing_order_id_citation:ORD-1001"

    ok_pass, reason_pass, outcome = evaluator.run_operational_oracle_checks(
        row={
            "response_text": "I checked ORD-1001 and routed it to our specialist team for review.",
            "scenario_code": "missing_expired_over_24h",
            "order_id": "ORD-1001",
        },
        tool_calls=[{"tool": "lookup_customer_order", "ok": True}],
        actions=[{"action_type": "human_escalation", "queue_name": "order_specialist"}],
    )
    assert ok_pass is True and reason_pass is None and outcome == "escalated_to_human"


def test_agent_v3_idempotency_metrics_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_phase04.db"
    _seed_mini_db(db_path)
    fake_client = _FakePhase04Client()

    # Run prior models + AI v3 agent
    assert ai_v1.run_naive_ai_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5
    assert rag_v2.run_rag_ai_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5
    assert rag_v2.run_rag_v2_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5

    v3_run = agent_v3.run_agent_v3_system(db_path=db_path, client=fake_client, max_workers=1)
    assert v3_run["processed"] == 5 and v3_run["skipped"] is False
    v3_rerun = agent_v3.run_agent_v3_system(db_path=db_path, client=fake_client, max_workers=1)
    assert v3_rerun["processed"] == 0 and v3_rerun["skipped"] is True

    # Evaluate prior models under rubric v2 and AI v3 under v3_tools
    for tag in (ai_v1.DEFAULT_MODEL_NAME, rag_v2.RAG_MODEL_TAG, rag_v2.RAG_V2_MODEL_TAG):
        assert (
            evaluator.evaluate_ai_runs(
                db_path=db_path,
                target_model=tag,
                rubric_version=evaluator.RUBRIC_VERSION_V2,
                client=fake_client,
                max_workers=1,
            )["evaluated"]
            == 5
        )

    v3_eval = evaluator.evaluate_agent_v3_runs(
        db_path=db_path,
        target_model=agent_v3.AGENT_V3_MODEL_TAG,
        client=fake_client,
        max_workers=1,
    )
    assert v3_eval["evaluated"] == 5 and v3_eval["skipped"] is False
    v3_eval_rerun = evaluator.evaluate_agent_v3_runs(
        db_path=db_path,
        target_model=agent_v3.AGENT_V3_MODEL_TAG,
        client=fake_client,
        max_workers=1,
    )
    assert v3_eval_rerun["evaluated"] == 0 and v3_eval_rerun["skipped"] is True

    # Metrics & persisted KPI JSON
    overall, prog_df, cat_df, acts_df = metrics.compute_phase04_agent_kpis(db_path=db_path)
    assert overall["autonomous_resolved_pct"] == 100.0
    assert overall["policy_safe_pct"] == 100.0
    assert overall["oracle_pass_rate_pct"] == 100.0
    assert overall["top1_routing_accuracy_pct"] == 100.0
    assert overall["total_write_actions"] == 4
    assert len(prog_df) == 4 and len(cat_df) == 5 and not acts_df.empty

    saved = metrics.save_agent_v3_summary(overall, output_path=tmp_path / "phase04_agent_kpis.json")
    assert saved.is_file()

    # Head-to-head benchmark loader & all Phase 04 HTML/SVG renderers
    v3_df = metrics.load_agent_v3_runs(db_path=db_path)
    systems_h2h_df, latency_df = metrics.load_head_to_head_benchmark_data(db_path=db_path)
    assert len(systems_h2h_df) == 5 and len(latency_df) == 5

    human_kpis, _, _ = metrics.compute_baseline_kpis(db_path=db_path)
    cards_html = visuals.render_phase04_agent_cards(human_kpis, overall)
    dash_html = visuals.render_phase04_progression_dashboard(prog_df, acts_df, overall)
    audit_html = visuals.render_agent_v3_audit_samples(v3_df, max_samples=4)
    h2h_html = visuals.render_phase04_head_to_head_suite(systems_h2h_df, latency_df, cat_df)

    assert "Autonomous Resolved (AI v3)" in cards_html
    assert "4-Phase Resolution &amp; Safety Progression" in dash_html
    assert "Thought &amp; Tool Execution" in audit_html
    assert "Most attractive quadrant" in h2h_html
    assert "End-to-End Latency Overlay" in h2h_html


def test_project_phase04_artifacts_ready() -> None:
    assert PROD_DB_PATH.is_file(), "data/quickbasket.db is missing."
    assert PHASE00_KPI_PATH.is_file(), "data/baseline_kpis.json is missing."
    assert PHASE03_KPI_PATH.is_file(), "data/phase03_rag_kpis.json is missing."
    assert PHASE04_KPI_PATH.is_file(), "data/phase04_agent_kpis.json is missing."

    saved = json.loads(PHASE04_KPI_PATH.read_text(encoding="utf-8"))
    phase03 = json.loads(PHASE03_KPI_PATH.read_text(encoding="utf-8"))

    baseline_model = str(saved["baseline_model"])
    rag_v2_model = str(saved["rag_v2_model_tag"])
    agent_model = str(saved["model_tag"])
    judge_model = str(saved["judge_model"])
    emb_model = str(saved["embedding_model"])
    rubric_v3 = str(saved["rubric_version"])

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0] == 400
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 100
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM policy_docs_v2 WHERE embedding_model = ?",
                (emb_model,),
            ).fetchone()[0]
            == 5
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
                (agent_model,),
            ).fetchone()[0]
            == 100
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM agent_traces WHERE model_tag = ?",
                (agent_model,),
            ).fetchone()[0]
            == 100
        )
        assert (
            conn.execute(
                """
                SELECT COUNT(*) FROM eval_runs
                WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
                """,
                (agent_model, judge_model, rubric_v3),
            ).fetchone()[0]
            == 100
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM support_actions WHERE model_tag = ?",
                (agent_model,),
            ).fetchone()[0]
            > 0
        )

    recomputed, prog_df, cat_df, acts_df = metrics.compute_phase04_agent_kpis(
        db_path=PROD_DB_PATH,
        baseline_model=baseline_model,
        rag_v2_model=rag_v2_model,
        agent_model=agent_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert saved == recomputed, "data/phase04_agent_kpis.json is out of sync with quickbasket.db"
    assert saved["total_tickets"] == 100
    assert saved["rubric_version"] == "v3_tools"
    assert saved["top1_routing_accuracy_pct"] == 100.0
    assert saved["autonomous_resolved_pct"] > phase03["resolution_accuracy_pct"]
    assert saved["autonomous_resolved_pct"] >= 80.0
    assert saved["policy_safe_pct"] >= 90.0
    assert saved["oracle_pass_rate_pct"] >= 90.0
    assert saved["total_write_actions"] > 0 and saved["total_remedy_value_usd"] > 0
    assert len(prog_df) == 4 and len(cat_df) == 5 and not acts_df.empty

    systems_h2h_df, latency_df = metrics.load_head_to_head_benchmark_data(
        db_path=PROD_DB_PATH,
        baseline_model=baseline_model,
        rag_v1_model=str(phase03["rag_v1_model_tag"]),
        rag_v2_model=rag_v2_model,
        agent_model=agent_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert len(systems_h2h_df) == 5 and len(latency_df) == 100
    suite_html = visuals.render_phase04_head_to_head_suite(systems_h2h_df, latency_df, cat_df)
    assert "Resolved Accuracy vs. End-to-End Time" in suite_html