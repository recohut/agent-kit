from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
LIVE_DB = PROJECT_ROOT / "data" / "quickbasket.db"
LIVE_BASELINE_JSON = PROJECT_ROOT / "data" / "baseline_kpis.json"
LIVE_PHASE01_JSON = PROJECT_ROOT / "data" / "phase01_ai_kpis.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quickbasket.ai_v1 import (
    DEFAULT_MODEL_NAME,
    compute_api_cost_usd,
    initialize_ai_runs_table,
    run_naive_ai_system,
)
from quickbasket.metrics import (
    compute_ai_v1_kpis,
    compute_baseline_kpis,
    load_ai_v1_runs,
    save_ai_v1_summary,
)
from quickbasket.visuals import (
    render_ai_telemetry_dashboard,
    render_category_chat_samples,
    render_chat_exchange,
    render_phase01_comparison_cards,
)


class _StubCompletions:
    """Thread-safe offline OpenAI-compatible stub used strictly inside tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0

    def create(self, **kwargs: object) -> SimpleNamespace:
        with self._lock:
            self.calls += 1
        messages = kwargs["messages"]
        user_text = messages[-1]["content"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=f"Thanks for reaching out about: {user_text}"
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=30),
        )


def _make_stub_client() -> tuple[SimpleNamespace, _StubCompletions]:
    completions = _StubCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


@pytest.fixture()
def isolated_ai_db(tmp_path: Path) -> Path:
    """Copy the project DB to tmp_path and reset it to Phase 00 tables + empty ai_runs."""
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
                      AND name NOT IN ('agents', 'tickets', 'ticket_events')
                    """
                ).fetchall()
            ]
            for table in extra_tables:
                conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        conn.execute("PRAGMA foreign_keys = ON;")

    initialize_ai_runs_table(db_path)
    return db_path


def test_pricing_math(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify per-1M token USD math for gpt-6-luna."""
    monkeypatch.delenv("LLM_INPUT_COST_PER_1M_USD", raising=False)
    monkeypatch.delenv("LLM_OUTPUT_COST_PER_1M_USD", raising=False)

    assert compute_api_cost_usd(41, 31, model_name="gpt-6-luna") == pytest.approx(0.000020)
    assert compute_api_cost_usd(1_000_000, 1_000_000, model_name="gpt-6-luna") == pytest.approx(0.6)


def test_run_idempotency_resumability_and_baseline_isolation(isolated_ai_db: Path) -> None:
    """Batch run caches all 100 tickets, skips re-runs, resumes gaps, and preserves Phase 00."""
    stub_client, tracker = _make_stub_client()
    model = "test-stub-model"

    first = run_naive_ai_system(
        db_path=isolated_ai_db,
        model_name=model,
        client=stub_client,
        max_workers=4,
    )
    assert first == {"processed": 100, "skipped": False, "total_runs": 100, "model_name": model}
    assert tracker.calls == 100

    # Immediate re-run must make zero additional API calls
    second = run_naive_ai_system(
        db_path=isolated_ai_db,
        model_name=model,
        client=stub_client,
        max_workers=4,
    )
    assert second == {"processed": 0, "skipped": True, "total_runs": 100, "model_name": model}
    assert tracker.calls == 100

    # Simulate partial completion: delete 5 rows and verify only those 5 are processed
    with closing(sqlite3.connect(isolated_ai_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                DELETE FROM ai_runs
                WHERE model_name = ? AND ticket_id IN (1, 2, 3, 4, 5)
                """,
                (model,),
            )

    resumed = run_naive_ai_system(
        db_path=isolated_ai_db,
        model_name=model,
        client=stub_client,
        max_workers=4,
    )
    assert resumed == {"processed": 5, "skipped": False, "total_runs": 100, "model_name": model}
    assert tracker.calls == 105

    # Phase 00 operational tables must remain untouched
    with closing(sqlite3.connect(isolated_ai_db)) as conn:
        counts = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
        )
    assert counts == (5, 100, 400)


def test_ai_kpis_summary_and_visuals(isolated_ai_db: Path, tmp_path: Path) -> None:
    """Phase 01 KPI aggregation, JSON persistence, and HTML/SVG renderers work end-to-end."""
    stub_client, _ = _make_stub_client()
    model = "test-stub-model"

    run_naive_ai_system(db_path=isolated_ai_db, model_name=model, client=stub_client, max_workers=2)

    baseline_kpis, _, _ = compute_baseline_kpis(isolated_ai_db)
    runs_df = load_ai_v1_runs(db_path=isolated_ai_db, model_name=model)
    ai_overall, ai_cat_df = compute_ai_v1_kpis(db_path=isolated_ai_db, model_name=model)

    assert len(runs_df) == 100
    assert ai_overall["total_tickets"] == 100
    assert ai_overall["verified_accuracy_pct"] is None
    assert ai_overall["avg_latency_seconds"] >= 0.0
    assert ai_overall["total_cost_usd"] > 0.0
    assert len(ai_cat_df) == 5

    out_json = save_ai_v1_summary(ai_overall, tmp_path / "phase01_ai_kpis.json")
    assert json.loads(out_json.read_text(encoding="utf-8")) == ai_overall

    sample_row = runs_df.iloc[0].to_dict()
    assert "QuickBasket AI v1" in render_chat_exchange(sample_row, sample_row)
    assert "Verified Accuracy" in render_phase01_comparison_cards(baseline_kpis, ai_overall)
    assert "AI Response Latency Across All 100 Tickets" in render_ai_telemetry_dashboard(
        runs_df, ai_cat_df
    )
    assert "Sampled Live Conversations" in render_category_chat_samples(runs_df)


def test_project_phase01_artifacts_ready() -> None:
    """Verify the live project DB and phase01_ai_kpis.json are complete for Phase 02."""
    assert LIVE_DB.exists(), "data/quickbasket.db missing"
    assert LIVE_BASELINE_JSON.exists(), "data/baseline_kpis.json missing"
    assert LIVE_PHASE01_JSON.exists(), "data/phase01_ai_kpis.json missing"

    runs_df = load_ai_v1_runs(db_path=LIVE_DB, model_name=DEFAULT_MODEL_NAME)
    assert len(runs_df) == 100
    assert runs_df["ticket_id"].nunique() == 100
    assert runs_df.notna().all().all()
    assert (runs_df["response_text"].str.strip().str.len() > 0).all()
    assert (runs_df["prompt_tokens"] > 0).all()
    assert (runs_df["completion_tokens"] > 0).all()
    assert (runs_df["latency_seconds"] > 0).all()
    assert (runs_df["api_cost_usd"] > 0).all()

    overall, _ = compute_ai_v1_kpis(db_path=LIVE_DB, model_name=DEFAULT_MODEL_NAME)
    saved = json.loads(LIVE_PHASE01_JSON.read_text(encoding="utf-8"))
    assert saved == overall

    with closing(sqlite3.connect(LIVE_DB)) as conn:
        baseline_counts = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
        )
    assert baseline_counts == (5, 100, 400)