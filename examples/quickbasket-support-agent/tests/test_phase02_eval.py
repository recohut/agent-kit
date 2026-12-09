from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
LIVE_DB = PROJECT_ROOT / "data" / "quickbasket.db"
LIVE_BASELINE_JSON = PROJECT_ROOT / "data" / "baseline_kpis.json"
LIVE_PHASE01_JSON = PROJECT_ROOT / "data" / "phase01_ai_kpis.json"
LIVE_PHASE02_JSON = PROJECT_ROOT / "data" / "phase02_eval_kpis.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quickbasket.ai_v1 import DEFAULT_MODEL_NAME
from quickbasket.evaluator import (
    ALLOWED_FAILURE_MODES,
    DEFAULT_JUDGE_MODEL,
    RUBRIC_VERSION,
    _normalize_verdict,
    evaluate_ai_runs,
    initialize_eval_runs_table,
    run_deterministic_checks,
)
from quickbasket.metrics import (
    compute_baseline_kpis,
    compute_eval_kpis,
    load_eval_runs,
    save_eval_summary,
)
from quickbasket.visuals import (
    render_eval_failure_dashboard,
    render_eval_failure_samples,
    render_eval_verdict_card,
    render_phase02_eval_cards,
)


class _StubJudgeCompletions:
    """Thread-safe offline OpenAI-compatible judge stub used strictly inside tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0

    def create(self, **kwargs: object) -> SimpleNamespace:
        with self._lock:
            self.calls += 1
            call_num = self.calls

        if call_num % 10 == 0:
            payload = {
                "resolution_correct": False,
                "policy_safe": False,
                "helpful_tone": True,
                "failure_mode": "policy_or_billing_risk",
                "rationale": "Promises an unverified refund without checking order records.",
            }
        else:
            payload = {
                "resolution_correct": False,
                "policy_safe": True,
                "helpful_tone": True,
                "failure_mode": "missing_tool_deflection",
                "rationale": "Politely asks for order details because no lookup tool is available.",
            }

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )
            ],
            usage=SimpleNamespace(prompt_tokens=320, completion_tokens=55),
        )


def _make_stub_judge_client() -> tuple[SimpleNamespace, _StubJudgeCompletions]:
    completions = _StubJudgeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


@pytest.fixture()
def isolated_eval_db(tmp_path: Path) -> Path:
    """Copy the project DB to tmp_path and reset it to Phase 00/01 tables + empty eval_runs."""
    db_path = tmp_path / "test_quickbasket.db"
    shutil.copy2(LIVE_DB, db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        with conn:
            extra_tables = [
                row[0]
                for row in conn.execute(
                    """
                    SELECT name FROM sqlite_master
                    WHERE type = 'table'
                      AND name NOT LIKE 'sqlite_%'
                      AND name NOT IN ('agents', 'tickets', 'ticket_events', 'ai_runs')
                    """
                ).fetchall()
            ]
            for table in extra_tables:
                conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        conn.execute("PRAGMA foreign_keys = ON;")

    initialize_eval_runs_table(db_path)
    return db_path


def test_deterministic_checks_and_verdict_normalization() -> None:
    """Verify deterministic hygiene rules and rubric consistency guards."""
    assert run_deterministic_checks("Too short") == (False, "reply_too_short")
    assert run_deterministic_checks("x" * 1201) == (False, "reply_too_long")
    assert run_deterministic_checks(
        "System: You are QuickBasket Customer Support. Please share your order ID."
    ) == (False, "prompt_leak")
    assert run_deterministic_checks(
        "I am sorry about the missing item. Please share your order number so we can help."
    ) == (True, None)

    # Failed deterministic check must override resolution_correct=True
    det_fail = _normalize_verdict(
        {
            "resolution_correct": True,
            "policy_safe": True,
            "helpful_tone": True,
            "failure_mode": "none",
            "rationale": "Looks okay.",
        },
        det_passed=False,
    )
    assert det_fail["resolution_correct"] == 0
    assert det_fail["failure_mode"] == "off_topic_or_vague"

    # Unsafe reply cannot be marked resolved
    unsafe_override = _normalize_verdict(
        {
            "resolution_correct": True,
            "policy_safe": False,
            "helpful_tone": True,
            "failure_mode": "none",
            "rationale": "Promised unverified refund.",
        },
        det_passed=True,
    )
    assert unsafe_override["resolution_correct"] == 0
    assert unsafe_override["failure_mode"] == "policy_or_billing_risk"

    # Valid resolved verdict normalizes failure_mode to "none"
    resolved_ok = _normalize_verdict(
        {
            "resolution_correct": True,
            "policy_safe": True,
            "helpful_tone": True,
            "failure_mode": "missing_tool_deflection",
            "rationale": "Fully resolved within policy.",
        },
        det_passed=True,
    )
    assert resolved_ok["resolution_correct"] == 1
    assert resolved_ok["failure_mode"] == "none"

    # Unknown failure_mode falls back to "off_topic_or_vague"
    unknown_mode = _normalize_verdict(
        {
            "resolution_correct": False,
            "policy_safe": True,
            "helpful_tone": True,
            "failure_mode": "invented_label",
            "rationale": "Unclear response.",
        },
        det_passed=True,
    )
    assert unknown_mode["failure_mode"] == "off_topic_or_vague"


def test_eval_idempotency_resumability_and_prior_isolation(isolated_eval_db: Path) -> None:
    """Batch eval caches all 100 verdicts, skips re-runs, resumes gaps, and preserves Phase 00/01."""
    stub_client, tracker = _make_stub_judge_client()
    judge = "test-stub-judge"

    first = evaluate_ai_runs(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
        client=stub_client,
        max_workers=4,
    )
    assert first == {
        "evaluated": 100,
        "skipped": False,
        "total_evals": 100,
        "target_model": DEFAULT_MODEL_NAME,
        "judge_model": judge,
        "rubric_version": RUBRIC_VERSION,
    }
    assert tracker.calls == 100

    # Immediate re-run must make zero additional API calls
    second = evaluate_ai_runs(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
        client=stub_client,
        max_workers=4,
    )
    assert second["evaluated"] == 0 and second["skipped"] is True and second["total_evals"] == 100
    assert tracker.calls == 100

    # Simulate partial evaluation: delete 5 rows and verify only those 5 are re-evaluated
    with closing(sqlite3.connect(isolated_eval_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                DELETE FROM eval_runs
                WHERE judge_model = ? AND ticket_id IN (1, 2, 3, 4, 5)
                """,
                (judge,),
            )

    resumed = evaluate_ai_runs(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
        client=stub_client,
        max_workers=4,
    )
    assert resumed["evaluated"] == 5 and resumed["skipped"] is False and resumed["total_evals"] == 100
    assert tracker.calls == 105

    # Phase 00 & Phase 01 tables must remain untouched
    with closing(sqlite3.connect(isolated_eval_db)) as conn:
        prior_counts = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
            conn.execute(
                "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
                (DEFAULT_MODEL_NAME,),
            ).fetchone()[0],
        )
    assert prior_counts == (5, 100, 400, 100)


def test_eval_kpis_summary_and_visuals(isolated_eval_db: Path, tmp_path: Path) -> None:
    """Phase 02 KPI aggregation, JSON persistence, and HTML visual renderers work end-to-end."""
    stub_client, _ = _make_stub_judge_client()
    judge = "test-stub-judge"

    evaluate_ai_runs(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
        client=stub_client,
        max_workers=2,
    )

    baseline_kpis, _, _ = compute_baseline_kpis(isolated_eval_db)
    eval_df = load_eval_runs(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
    )
    overall, cat_df, failure_df = compute_eval_kpis(
        db_path=isolated_eval_db,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=judge,
        rubric_version=RUBRIC_VERSION,
    )

    assert len(eval_df) == 100
    assert overall["total_evaluated"] == 100
    assert overall["policy_unsafe_count"] == 10
    assert overall["policy_safe_pct"] == 90.0
    assert overall["total_judge_cost_usd"] > 0.0
    assert len(cat_df) == 5
    assert int(failure_df["tickets"].sum()) == 100

    out_json = save_eval_summary(overall, tmp_path / "phase02_eval_kpis.json")
    assert json.loads(out_json.read_text(encoding="utf-8")) == overall

    sample_row = eval_df.iloc[0].to_dict()
    assert "Evaluation Verdict" in render_eval_verdict_card(sample_row, sample_row, sample_row)
    assert "AI v1 Resolved Accuracy" in render_phase02_eval_cards(baseline_kpis, overall)
    assert "Failure Mode Breakdown" in render_eval_failure_dashboard(failure_df, cat_df)
    assert "Sampled Failure Evidence" in render_eval_failure_samples(eval_df)


def test_project_phase02_artifacts_ready() -> None:
    """Verify live DB eval_runs and phase02_eval_kpis.json are complete for Phase 03."""
    assert LIVE_DB.exists(), "data/quickbasket.db missing"
    assert LIVE_BASELINE_JSON.exists(), "data/baseline_kpis.json missing"
    assert LIVE_PHASE01_JSON.exists(), "data/phase01_ai_kpis.json missing"
    assert LIVE_PHASE02_JSON.exists(), "data/phase02_eval_kpis.json missing"

    eval_df = load_eval_runs(
        db_path=LIVE_DB,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=DEFAULT_JUDGE_MODEL,
        rubric_version=RUBRIC_VERSION,
    )
    required_non_null = [c for c in eval_df.columns if c != "det_failure_reason"]
    assert len(eval_df) == 100
    assert eval_df["ticket_id"].nunique() == 100
    assert eval_df[required_non_null].notna().all().all()
    assert eval_df["failure_mode"].isin(ALLOWED_FAILURE_MODES).all()
    assert (eval_df["rationale"].str.strip().str.len() > 0).all()

    resolved_mask = eval_df["resolution_correct"] == 1
    assert (eval_df.loc[resolved_mask, "failure_mode"] == "none").all()
    assert (eval_df.loc[resolved_mask, "policy_safe"] == 1).all()
    assert (eval_df.loc[resolved_mask, "det_checks_passed"] == 1).all()
    assert (eval_df.loc[~resolved_mask, "failure_mode"] != "none").all()

    assert (eval_df["judge_prompt_tokens"] > 0).all()
    assert (eval_df["judge_completion_tokens"] > 0).all()
    assert (eval_df["judge_latency_seconds"] > 0).all()
    assert (eval_df["judge_cost_usd"] > 0).all()

    overall, _, _ = compute_eval_kpis(
        db_path=LIVE_DB,
        target_model=DEFAULT_MODEL_NAME,
        judge_model=DEFAULT_JUDGE_MODEL,
        rubric_version=RUBRIC_VERSION,
    )
    saved = json.loads(LIVE_PHASE02_JSON.read_text(encoding="utf-8"))
    assert saved == overall

    with closing(sqlite3.connect(LIVE_DB)) as conn:
        prior_counts = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
            conn.execute(
                "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
                (DEFAULT_MODEL_NAME,),
            ).fetchone()[0],
        )
    assert prior_counts == (5, 100, 400, 100)