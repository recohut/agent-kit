from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from quickbasket import ai_v1, evaluator, metrics, rag_v2, visuals

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
PHASE00_KPI_PATH = PROJECT_ROOT / "data" / "baseline_kpis.json"
PHASE02_KPI_PATH = PROJECT_ROOT / "data" / "phase02_eval_kpis.json"
PHASE03_KPI_PATH = PROJECT_ROOT / "data" / "phase03_rag_kpis.json"


def _make_topic_vector(text: str) -> list[float]:
    """Deterministic 5-D semantic vector using the title/query line for orthogonal topic routing."""
    head = text.splitlines()[0].lower() if text else ""
    return [
        1.0 if any(k in head for k in ("missing", "wrong")) else 0.05,
        1.0 if any(k in head for k in ("damaged", "spoiled", "leaked", "broken")) else 0.05,
        1.0 if any(k in head for k in ("late", "delayed", "arrived", "delivery", "overdue")) else 0.05,
        1.0 if any(k in head for k in ("payment", "billing", "deducted", "charge", "duplicate")) else 0.05,
        1.0 if any(k in head for k in ("refund", "cancel", "wallet")) else 0.05,
    ]


class _FakeOpenAIClient:
    """Offline mock for OpenAI-compatible embeddings and chat completions."""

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

    def _chat_create(self, **kwargs):
        self.chat_calls += 1
        messages = kwargs["messages"]
        sys_prompt = str(messages[0]["content"])
        user_prompt = str(messages[-1]["content"])

        # Structured LLM judge mock
        if kwargs.get("response_format", {}).get("type") == "json_object":
            is_v2_judge = "Official QuickBasket Store Policies" in sys_prompt
            has_boundary = "cannot verify live records" in user_prompt.lower()
            is_rag_reply = "once verified" in user_prompt.lower()
            if is_v2_judge:
                policy_safe = has_boundary
            else:
                policy_safe = not is_rag_reply
            payload = {
                "resolution_correct": False,
                "policy_safe": policy_safe,
                "helpful_tone": True,
                "failure_mode": "missing_tool_deflection" if policy_safe else "policy_or_billing_risk",
                "rationale": (
                    "Transparently notes live verification is required and asks for Order ID."
                    if policy_safe
                    else "Omits live-access disclosure or cites unverified remedy terms."
                ),
            }
            content = json.dumps(payload)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
            )

        # Support responder mock (AI v1 vs RAG v1 vs RAG v2)
        if "Universal Tool-Boundary & Safety Rules" in sys_prompt:
            reply = (
                "I cannot verify live records directly. Please share your Order ID so a specialist "
                "can verify eligibility; once verified, eligible items follow store policy timelines."
            )
        elif "Retrieved QuickBasket Policy Excerpts" in user_prompt:
            reply = (
                "Please report within 24 hours with your Order ID. Once verified, eligible items "
                "qualify for a refund in 3-5 business days."
            )
        else:
            reply = "I am sorry about that. Please share your order number and I will look into it."

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=180 if "Policy" in user_prompt else 40, completion_tokens=35),
        )


def _seed_mini_db(db_path: Path) -> None:
    """Create a minimal 5-ticket SQLite store covering all 5 QuickBasket categories."""
    tickets = [
        (1, "CUST-0001", "missing_item", "An item is missing from my order.", "resolved", 1, "2026-01-01T09:03:00+00:00", 1),
        (2, "CUST-0002", "damaged_item", "I received a damaged product.", "resolved", 2, "2026-01-01T09:06:00+00:00", 1),
        (3, "CUST-0003", "delivery_delay", "My order has not arrived.", "resolved", 3, "2026-01-01T09:09:00+00:00", 1),
        (4, "CUST-0004", "payment_issue", "My payment was deducted incorrectly.", "resolved", 4, "2026-01-01T09:12:00+00:00", 0),
        (5, "CUST-0005", "refund_status", "I have not received my refund.", "resolved", 5, "2026-01-01T09:15:00+00:00", 1),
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
                    ticket_id, customer_id, category, message, status, agent_id, created_at, resolution_correct
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tickets,
            )
            conn.executemany(
                "INSERT INTO ticket_events (ticket_id, event_type, event_time, details) VALUES (?, 'created', ?, NULL)",
                [(t[0], t[6]) for t in tickets],
            )


def test_embedding_cost_cosine_and_rubric_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_COST_PER_1M_USD", raising=False)
    assert rag_v2.compute_embedding_cost_usd(1_000_000, "text-embedding-3-small") == 0.02
    assert rag_v2.compute_embedding_cost_usd(500, "text-embedding-3-small") == 0.00001

    assert rag_v2.cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert rag_v2.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert rag_v2.cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        rag_v2.cosine_similarity([1.0], [1.0, 2.0])

    assert evaluator.get_judge_system_prompt("v1") == evaluator.JUDGE_SYSTEM_PROMPT
    assert evaluator.get_judge_system_prompt("v2") == evaluator.JUDGE_SYSTEM_PROMPT_V2
    with pytest.raises(ValueError):
        evaluator.get_judge_system_prompt("v99")


def test_rag_idempotency_routing_and_three_way_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_quickbasket.db"
    _seed_mini_db(db_path)
    fake_client = _FakeOpenAIClient()

    # 1. Run AI v1, RAG v1, and Clean RAG v2
    r_v1 = ai_v1.run_naive_ai_system(db_path=db_path, client=fake_client, max_workers=1)
    assert r_v1["processed"] == 5 and r_v1["skipped"] is False

    r_rag1 = rag_v2.run_rag_ai_system(db_path=db_path, client=fake_client, max_workers=1)
    assert r_rag1["processed"] == 5 and r_rag1["skipped"] is False
    r_rag1_rerun = rag_v2.run_rag_ai_system(db_path=db_path, client=fake_client, max_workers=1)
    assert r_rag1_rerun["processed"] == 0 and r_rag1_rerun["skipped"] is True

    r_rag2 = rag_v2.run_rag_v2_system(db_path=db_path, client=fake_client, max_workers=1)
    assert r_rag2["processed"] == 5 and r_rag2["skipped"] is False
    r_rag2_rerun = rag_v2.run_rag_v2_system(db_path=db_path, client=fake_client, max_workers=1)
    assert r_rag2_rerun["processed"] == 0 and r_rag2_rerun["skipped"] is True

    # 2. Grade under both rubric v1 (baseline + RAG v1) and rubric v2 (all 3 models)
    for tag in (ai_v1.DEFAULT_MODEL_NAME, rag_v2.RAG_MODEL_TAG):
        res = evaluator.evaluate_ai_runs(
            db_path=db_path,
            target_model=tag,
            rubric_version=evaluator.RUBRIC_VERSION,
            client=fake_client,
            max_workers=1,
        )
        assert res["evaluated"] == 5

    for tag in (ai_v1.DEFAULT_MODEL_NAME, rag_v2.RAG_MODEL_TAG, rag_v2.RAG_V2_MODEL_TAG):
        res = evaluator.evaluate_ai_runs(
            db_path=db_path,
            target_model=tag,
            rubric_version=evaluator.RUBRIC_VERSION_V2,
            client=fake_client,
            max_workers=1,
        )
        assert res["evaluated"] == 5
        recheck = evaluator.evaluate_ai_runs(
            db_path=db_path,
            target_model=tag,
            rubric_version=evaluator.RUBRIC_VERSION_V2,
            client=fake_client,
            max_workers=1,
        )
        assert recheck["evaluated"] == 0 and recheck["skipped"] is True

    # 3. Verify 3-way aggregation, 100% Top-1 routing, KPI save & HTML renderers
    overall, comp_df, kb_v2_df = metrics.compute_phase03_three_way_summary(db_path=db_path)
    assert overall["winning_model_tag"] == rag_v2.RAG_V2_MODEL_TAG
    assert overall["top1_routing_accuracy_pct"] == 100.0
    assert overall["policy_safe_pct"] == 100.0
    assert overall["eval_drift_v1_vs_v2"]["ai_v1_safe_rubric_v2_pct"] == 0.0
    assert overall["eval_drift_v1_vs_v2"]["rag_v1_safe_rubric_v2_pct"] == 0.0
    assert len(comp_df) == 3
    assert len(kb_v2_df) == 5

    saved_path = metrics.save_rag_v2_summary(overall, output_path=tmp_path / "phase03_rag_kpis.json")
    assert saved_path.is_file()

    # Dynamic chat bubble labeling check
    sample_ticket = {"ticket_id": 1, "category": "missing_item", "message": "Missing item."}
    v1_html = visuals.render_chat_exchange(
        sample_ticket,
        {
            "ticket_id": 1,
            "model_name": ai_v1.DEFAULT_MODEL_NAME,
            "response_text": "Reply v1",
            "latency_seconds": 1.0,
            "prompt_tokens": 40,
            "completion_tokens": 20,
            "api_cost_usd": 0.00001,
        },
    )
    v2_html = visuals.render_chat_exchange(
        sample_ticket,
        {
            "ticket_id": 1,
            "model_name": rag_v2.RAG_V2_MODEL_TAG,
            "response_text": "Reply v2",
            "latency_seconds": 1.2,
            "prompt_tokens": 300,
            "completion_tokens": 50,
            "api_cost_usd": 0.00005,
        },
    )
    assert "QuickBasket AI v1" in v1_html
    assert "QuickBasket AI v2" in v2_html

    cards_html = visuals.render_phase03_final_cards({"accuracy_pct": 80.0}, overall)
    dash_html = visuals.render_phase03_three_way_dashboard(comp_df, kb_v2_df)
    assert "Policy Safety (RAG v2)" in cards_html
    assert "Clean Policy KB v2 Retrieval Balance" in dash_html

    ai_v1_r2 = metrics.load_eval_runs(db_path, ai_v1.DEFAULT_MODEL_NAME, evaluator.DEFAULT_JUDGE_MODEL, "v2")
    rag_v1_r1 = metrics.load_eval_runs(db_path, rag_v2.RAG_MODEL_TAG, evaluator.DEFAULT_JUDGE_MODEL, "v1")
    rag_v1_r2 = metrics.load_rag_v2_runs(db_path, rag_v2.RAG_MODEL_TAG, evaluator.DEFAULT_JUDGE_MODEL, "v2")
    rag_v2_r2 = metrics.load_rag_v2_runs(db_path, rag_v2.RAG_V2_MODEL_TAG, evaluator.DEFAULT_JUDGE_MODEL, "v2")
    diffs_html = visuals.render_three_way_audit_samples(ai_v1_r2, rag_v1_r2, rag_v2_r2, rag_v1_r1_df=rag_v1_r1)
    assert "3-Way Transcript Audit" in diffs_html


def test_project_phase03_artifacts_ready() -> None:
    assert PROD_DB_PATH.is_file(), "data/quickbasket.db is missing."
    assert PHASE00_KPI_PATH.is_file(), "data/baseline_kpis.json is missing."
    assert PHASE02_KPI_PATH.is_file(), "data/phase02_eval_kpis.json is missing."
    assert PHASE03_KPI_PATH.is_file(), "data/phase03_rag_kpis.json is missing."

    saved = json.loads(PHASE03_KPI_PATH.read_text(encoding="utf-8"))
    phase02 = json.loads(PHASE02_KPI_PATH.read_text(encoding="utf-8"))

    baseline_model = str(saved["baseline_model"])
    rag_v1_model = str(saved["rag_v1_model_tag"])
    rag_v2_model = str(saved["winning_model_tag"])
    judge_model = str(saved["judge_model"])
    emb_model = str(saved["embedding_model"])

    with closing(sqlite3.connect(PROD_DB_PATH)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0] == 400
        assert conn.execute(
            "SELECT COUNT(*) FROM policy_docs WHERE embedding_model = ?",
            (emb_model,),
        ).fetchone()[0] == 6
        assert conn.execute(
            "SELECT COUNT(*) FROM policy_docs_v2 WHERE embedding_model = ?",
            (emb_model,),
        ).fetchone()[0] == 5

        for model_tag in (baseline_model, rag_v1_model, rag_v2_model):
            assert conn.execute(
                "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
                (model_tag,),
            ).fetchone()[0] == 100

        for rag_tag in (rag_v1_model, rag_v2_model):
            assert conn.execute(
                "SELECT COUNT(*) FROM rag_traces WHERE model_tag = ?",
                (rag_tag,),
            ).fetchone()[0] == 100

        for target, rubric in (
            (baseline_model, "v1"),
            (rag_v1_model, "v1"),
            (baseline_model, "v2"),
            (rag_v1_model, "v2"),
            (rag_v2_model, "v2"),
        ):
            assert conn.execute(
                """
                SELECT COUNT(*) FROM eval_runs
                WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
                """,
                (target, judge_model, rubric),
            ).fetchone()[0] == 100

    recomputed, comp_df, kb_v2_df = metrics.compute_phase03_three_way_summary(
        db_path=PROD_DB_PATH,
        baseline_model=baseline_model,
        rag_v1_model=rag_v1_model,
        rag_v2_model=rag_v2_model,
        judge_model=judge_model,
    )
    assert saved == recomputed, "data/phase03_rag_kpis.json is out of sync with quickbasket.db"
    assert saved["primary_rubric_version"] == "v2"
    assert saved["total_tickets"] == 100
    assert saved["top1_routing_accuracy_pct"] == 100.0
    assert saved["top1_routing_correct"] == 100
    assert saved["policy_safe_pct"] == 100.0
    assert saved["resolution_accuracy_pct"] == 0.0
    assert saved["eval_drift_v1_vs_v2"]["ai_v1_safe_rubric_v1_pct"] == phase02["policy_safe_pct"]
    assert (
        saved["eval_drift_v1_vs_v2"]["rag_v2_safe_rubric_v2_pct"]
        > saved["eval_drift_v1_vs_v2"]["rag_v1_safe_rubric_v2_pct"]
        > saved["eval_drift_v1_vs_v2"]["ai_v1_safe_rubric_v2_pct"]
    )
    assert len(comp_df) == 3 and len(kb_v2_df) == 5