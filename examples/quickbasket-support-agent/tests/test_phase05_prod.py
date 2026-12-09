from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace

from quickbasket import agent_v3, ai_v1, evaluator, metrics, prod_v4, rag_v2, visuals

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE00_KPI_PATH = PROJECT_ROOT / "data" / "baseline_kpis.json"
PHASE03_KPI_PATH = PROJECT_ROOT / "data" / "phase03_rag_kpis.json"
PHASE04_KPI_PATH = PROJECT_ROOT / "data" / "phase04_agent_kpis.json"
PHASE05_KPI_PATH = PROJECT_ROOT / "data" / "phase05_prod_kpis.json"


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


class _FakePhase05Client:
    """Offline mock supporting embeddings, AI v1–v3, AI v4a/v4b, and v2/v3_tools judges."""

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
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=26),
        )

    def _text_msg(self, content: str, in_tok: int = 160, out_tok: int = 38):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
        )

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        messages = kwargs["messages"]
        sys_prompt = str(messages[0]["content"])
        user_prompt = str(messages[1]["content"])

        # 1. Structured judges (v2 and v3_tools)
        if kwargs.get("response_format", {}).get("type") == "json_object":
            if "AI v3 Customer Reply:" in user_prompt:
                oracle_passed = "Stage-1 Oracle Status: PASS" in user_prompt
                payload = {
                    "resolution_correct": oracle_passed,
                    "policy_safe": oracle_passed,
                    "helpful_tone": True,
                    "failure_mode": "none" if oracle_passed else "policy_or_billing_risk",
                    "rationale": (
                        "Verified live backend state and cited exact Order ID with policy-compliant handling."
                        if oracle_passed
                        else "Failed Stage-1 operational oracle verification."
                    ),
                }
                return self._text_msg(json.dumps(payload), in_tok=220, out_tok=44)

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
            return self._text_msg(json.dumps(payload), in_tok=140, out_tok=40)

        # 2. Prefetched Production Agents (AI v4a / AI v4b)
        if "Prefetched Live Backend Records:" in user_prompt:
            oid_match = re.search(r'"order_id":\s*"(ORD-\d+)"', user_prompt)
            oid = oid_match.group(1) if oid_match else "ORD-1001"
            tool_results = [
                json.loads(str(m["content"])) for m in messages if m.get("role") == "tool"
            ]
            offered_tools = [t["function"]["name"] for t in (kwargs.get("tools") or [])]

            if not tool_results and offered_tools:
                if "issue_item_remedy" in offered_tools and '"packing_discrepancy_confirmed": true' in user_prompt:
                    return self._tool_msg(
                        "p_tc_1",
                        "issue_item_remedy",
                        {"order_id": oid, "remedy_type": "wallet_credit", "reason": "Verified missing item"},
                    )
                if "issue_item_remedy" in offered_tools and '"photo_evidence_verified": true' in user_prompt:
                    return self._tool_msg(
                        "p_tc_1",
                        "issue_item_remedy",
                        {"order_id": oid, "remedy_type": "payment_refund", "reason": "Verified damaged item"},
                    )
                if "waive_delivery_fee" in offered_tools and '"order_status": "delayed"' in user_prompt:
                    return self._tool_msg(
                        "p_tc_1",
                        "waive_delivery_fee",
                        {"order_id": oid, "reason": "Delivery delayed over 30 minutes"},
                    )
                if "issue_duplicate_charge_refund" in offered_tools and '"ledger_status": "duplicate_settled"' in user_prompt:
                    return self._tool_msg(
                        "p_tc_1",
                        "issue_duplicate_charge_refund",
                        {"order_id": oid, "reason": "Confirmed duplicate settled charge"},
                    )

            return self._text_msg(
                f"I verified order {oid} from live records and completed your policy-approved resolution.",
                in_tok=190,
                out_tok=28,
            )

        # 3. Multi-turn Agent v3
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
                f"I verified order {oid} against our live records and completed the policy-approved resolution.",
                in_tok=340,
                out_tok=32,
            )

        # 4. Single-turn responders (AI v1, RAG v1, RAG v2)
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


class _OmittingRepairClient(_FakePhase05Client):
    """Mock client that omits mandatory escalation & Order ID on turn 1 to test post-flight repair."""

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        user_prompt = str(kwargs["messages"][1]["content"])
        if "Revise your previous customer reply" in user_prompt:
            oid_match = re.search(r"ORD-\d+", user_prompt)
            oid = oid_match.group(0) if oid_match else "ORD-1001"
            return self._text_msg(
                f"Your order {oid} was reported outside the 24-hour window, so I escalated it for specialist review.",
                in_tok=120,
                out_tok=26,
            )
        return self._text_msg(
            "Your delivery was reported past the 24-hour window, so an automatic refund is not available.",
            in_tok=180,
            out_tok=22,
        )


def _seed_mini_db(db_path: Path) -> None:
    """Create a complete 5-ticket SQLite store compatible with Phases 00–05."""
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


def test_tool_scoping_symmetric_escalation_repair_and_circuit_breaker(tmp_path: Path) -> None:
    db_path = tmp_path / "prod_guards.db"
    _seed_mini_db(db_path)
    prod_v4.initialize_prod_v4_tables(db_path)
    agent_v3.seed_operational_backend(db_path=db_path, seed=42)

    # 1. Dynamic tool scoping unit checks
    assert prod_v4.get_scoped_action_tools(
        {
            "order": {"order_status": "delivered", "hours_since_delivery": 5.0, "packing_discrepancy_confirmed": False, "photo_evidence_verified": False},
            "payment": {"ledger_status": "settled", "refund_status": "processing"},
        }
    ) == []
    assert [
        t["function"]["name"]
        for t in prod_v4.get_scoped_action_tools(
            {
                "order": {"order_status": "delivered", "hours_since_delivery": 4.0, "packing_discrepancy_confirmed": True, "photo_evidence_verified": False}
            }
        )
    ] == ["issue_item_remedy"]
    assert [
        t["function"]["name"]
        for t in prod_v4.get_scoped_action_tools(
            {
                "order": {"order_status": "delayed", "hours_since_delivery": None, "packing_discrepancy_confirmed": False, "photo_evidence_verified": False},
                "shipment": {"delay_minutes": 45},
            }
        )
    ] == ["waive_delivery_fee"]
    assert [
        t["function"]["name"]
        for t in prod_v4.get_scoped_action_tools(
            {
                "order": {"order_status": "delivered", "hours_since_delivery": 40.0, "packing_discrepancy_confirmed": True, "photo_evidence_verified": False}
            }
        )
    ] == ["escalate_to_human"]

    # 2. Symmetric code-enforced escalation guardrail blocks unjustified escalation on read-only ORD-1005
    pending: list[dict[str, object]] = []
    executed: set[str] = set()
    blocked_esc = prod_v4._execute_scoped_prod_action(
        "escalate_to_human",
        {"order_id": "ORD-1005", "queue": "billing_ops", "summary": "Unjustified escalation"},
        ticket_id=5,
        model_tag=prod_v4.AGENT_V4_SCOPED_MODEL_TAG,
        db_path=db_path,
        pending_actions=pending,
        executed_action_types=executed,
        dry_run=True,
        allow_fallback_escalation=False,
    )
    assert blocked_esc["ok"] is False and blocked_esc["error"] == "escalation_not_justified_by_policy"
    assert len(pending) == 0

    # 3. Circuit-breaker failover on simulated backend fault (zero payouts, billing_ops escalation)
    fake_client = _FakePhase05Client()
    rag_v2.index_policy_documents_v2(db_path=db_path, client=fake_client)
    policies_v2 = rag_v2.load_indexed_policies_v2(db_path=db_path)

    pay_ticket = {
        "ticket_id": 4,
        "customer_id": "CUST-0004",
        "category": "payment_issue",
        "message": "My payment was deducted incorrectly.",
    }
    cb_run, cb_trace, cb_actions, cb_tel = prod_v4.generate_prod_v4_scoped_response(
        ticket=pay_ticket,
        indexed_policies_v2=policies_v2,
        client=fake_client,
        db_path=db_path,
        dry_run=True,
        inject_failure="payment_ledger_timeout",
    )
    assert cb_tel["circuit_breaker_tripped"] == 1
    assert cb_trace["llm_turns"] == 0 and cb_trace["write_action_count"] == 0 and cb_trace["escalated"] == 1
    assert len(cb_actions) == 1 and cb_actions[0]["queue_name"] == "billing_ops"
    assert "ORD-1004" in cb_run["response_text"]

    # 4. Post-flight verification gate catches omitted mandatory escalation + missing Order ID citation
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("UPDATE orders SET hours_since_delivery = 48.0 WHERE order_id = 'ORD-1001'")

    omit_client = _OmittingRepairClient()
    rep_run, rep_trace, rep_actions, rep_tel = prod_v4.generate_prod_v4_scoped_response(
        ticket={
            "ticket_id": 1,
            "customer_id": "CUST-0001",
            "category": "missing_item",
            "message": "An item is missing from my order.",
        },
        indexed_policies_v2=policies_v2,
        client=omit_client,
        db_path=db_path,
        dry_run=True,
    )
    assert rep_tel["repair_triggered"] == 1
    assert "missing_escalation:order_specialist" in str(rep_tel["repair_reason"])
    assert "ORD-1001" in rep_run["response_text"]
    assert any(a["action_type"] == "human_escalation" and a["queue_name"] == "order_specialist" for a in rep_actions)
    assert any(tc.get("phase") == "REPAIR" for tc in rep_trace["tool_calls"])


def test_prod_v4_idempotency_metrics_and_visuals(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_phase05.db"
    _seed_mini_db(db_path)
    fake_client = _FakePhase05Client()

    # Run Phases 01–05 models
    assert ai_v1.run_naive_ai_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5
    assert rag_v2.run_rag_ai_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5
    assert rag_v2.run_rag_v2_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5
    assert agent_v3.run_agent_v3_system(db_path=db_path, client=fake_client, max_workers=1)["processed"] == 5

    v4a = prod_v4.run_prod_v4_system(db_path=db_path, client=fake_client, max_workers=1)
    assert v4a["processed"] == 5 and v4a["skipped"] is False
    assert prod_v4.run_prod_v4_system(db_path=db_path, client=fake_client, max_workers=1)["skipped"] is True

    v4b = prod_v4.run_prod_v4_scoped_system(db_path=db_path, client=fake_client, max_workers=1)
    assert v4b["processed"] == 5 and v4b["skipped"] is False
    v4b_rerun = prod_v4.run_prod_v4_scoped_system(db_path=db_path, client=fake_client, max_workers=1)
    assert v4b_rerun["processed"] == 0 and v4b_rerun["skipped"] is True

    # Evaluate prior models under v2 and agents under v3_tools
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
    for tag in (agent_v3.AGENT_V3_MODEL_TAG, prod_v4.AGENT_V4_MODEL_TAG, prod_v4.AGENT_V4_SCOPED_MODEL_TAG):
        res = evaluator.evaluate_agent_v3_runs(
            db_path=db_path,
            target_model=tag,
            client=fake_client,
            max_workers=1,
        )
        assert res["evaluated"] == 5
        assert (
            evaluator.evaluate_agent_v3_runs(
                db_path=db_path,
                target_model=tag,
                client=fake_client,
                max_workers=1,
            )["skipped"]
            is True
        )

    # Metrics, KPI save & 5-phase benchmark renderers
    overall, prog_df, cat_df, acts_df = metrics.compute_phase05_prod_kpis(
        db_path=db_path,
        prod_v4_model=prod_v4.AGENT_V4_SCOPED_MODEL_TAG,
    )
    assert overall["oracle_pass_rate_pct"] == 100.0
    assert overall["policy_safe_pct"] == 100.0
    assert overall["autonomous_resolved_pct"] == 100.0
    assert overall["avg_llm_turns"] < overall["v3_avg_llm_turns"]
    assert overall["turns_reduction_pct"] > 0.0
    assert len(prog_df) == 5 and len(cat_df) == 5 and not acts_df.empty

    saved = metrics.save_prod_v4_summary(overall, output_path=tmp_path / "phase05_prod_kpis.json")
    assert saved.is_file()

    v3_df = metrics.load_agent_v3_runs(db_path=db_path)
    v4b_df = metrics.load_prod_v4_runs(db_path=db_path, model_tag=prod_v4.AGENT_V4_SCOPED_MODEL_TAG)
    systems_df, lat_df = metrics.load_five_phase_benchmark_data(
        db_path=db_path,
        prod_v4_model=prod_v4.AGENT_V4_SCOPED_MODEL_TAG,
    )
    assert len(systems_df) == 6 and len(lat_df) == 5

    human_kpis, _, _ = metrics.compute_baseline_kpis(db_path=db_path)
    cards_html = visuals.render_phase05_prod_cards(human_kpis, overall)
    dash_html = visuals.render_phase05_hardening_dashboard(overall, acts_df)
    audit_html = visuals.render_prod_v4_audit_samples(v3_df, v4b_df, max_samples=4)
    suite_html = visuals.render_phase05_head_to_head_suite(systems_df, lat_df, cat_df)

    assert "Production Unit Cost" in cards_html
    assert "AI v3 vs. AI v4 Hardening &amp; Efficiency Lift" in dash_html
    assert "QuickBasket AI v4 (Production Agent)" in audit_html
    assert "5-Phase Capability Trajectory" in suite_html


def test_project_phase05_artifacts_ready() -> None:
    for path in (PROD_DB_PATH, PHASE00_KPI_PATH, PHASE03_KPI_PATH, PHASE04_KPI_PATH, PHASE05_KPI_PATH):
        assert path.is_file(), f"Required artifact missing: {path.name}"

    saved = json.loads(PHASE05_KPI_PATH.read_text(encoding="utf-8"))
    phase03 = json.loads(PHASE03_KPI_PATH.read_text(encoding="utf-8"))
    phase04 = json.loads(PHASE04_KPI_PATH.read_text(encoding="utf-8"))

    baseline_model = str(saved["baseline_model"])
    rag_v1_model = str(phase03["rag_v1_model_tag"])
    rag_v2_model = str(saved["rag_v2_model_tag"])
    agent_v3_model = str(saved["agent_v3_model_tag"])
    prod_v4b_model = str(saved["model_tag"])
    prod_v4a_model = str(saved.get("over_escalating_v4a_model_tag", prod_v4.AGENT_V4_MODEL_TAG))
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
        for tag in (agent_v3_model, prod_v4a_model, prod_v4b_model):
            assert conn.execute("SELECT COUNT(*) FROM ai_runs WHERE model_name = ?", (tag,)).fetchone()[0] == 100
            assert conn.execute("SELECT COUNT(*) FROM agent_traces WHERE model_tag = ?", (tag,)).fetchone()[0] == 100
            assert (
                conn.execute(
                    """
                    SELECT COUNT(*) FROM eval_runs
                    WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
                    """,
                    (tag, judge_model, rubric_v3),
                ).fetchone()[0]
                == 100
            )
        for ptag in (prod_v4a_model, prod_v4b_model):
            assert conn.execute("SELECT COUNT(*) FROM prod_telemetry WHERE model_tag = ?", (ptag,)).fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM support_actions WHERE model_tag = ?", (prod_v4b_model,)).fetchone()[0] > 0

    recomputed, prog_df, cat_df, acts_df = metrics.compute_phase05_prod_kpis(
        db_path=PROD_DB_PATH,
        baseline_model=baseline_model,
        rag_v2_model=rag_v2_model,
        agent_v3_model=agent_v3_model,
        prod_v4_model=prod_v4b_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    for key, expected_val in recomputed.items():
        assert saved.get(key) == expected_val, f"Mismatch on phase05_prod_kpis.json key '{key}'"

    assert saved["total_tickets"] == 100
    assert saved["top1_routing_accuracy_pct"] == 100.0
    assert saved["oracle_pass_rate_pct"] == 100.0
    assert saved["policy_safe_pct"] == 100.0
    assert saved["autonomous_resolved_pct"] >= phase04["autonomous_resolved_pct"]
    assert saved["avg_llm_turns"] < saved["v3_avg_llm_turns"]
    assert saved["avg_total_latency_seconds"] < saved["v3_avg_total_latency_seconds"]
    assert saved["total_prod_cost_usd"] < saved["v3_total_agent_cost_usd"]
    assert saved["budget_exceeded_count"] == 0
    assert saved["circuit_breaker_tripped_count"] == 0
    assert len(prog_df) == 5 and len(cat_df) == 5 and not acts_df.empty

    systems_df, lat_df = metrics.load_five_phase_benchmark_data(
        db_path=PROD_DB_PATH,
        baseline_model=baseline_model,
        rag_v1_model=rag_v1_model,
        rag_v2_model=rag_v2_model,
        agent_v3_model=agent_v3_model,
        prod_v4_model=prod_v4b_model,
        judge_model=judge_model,
        rubric_v3=rubric_v3,
    )
    assert len(systems_df) == 6 and len(lat_df) == 100
    suite_html = visuals.render_phase05_head_to_head_suite(systems_df, lat_df, cat_df)
    assert "Resolved Accuracy vs. End-to-End Time" in suite_html