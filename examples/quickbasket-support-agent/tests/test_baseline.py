from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
LIVE_DB = PROJECT_ROOT / "data" / "quickbasket.db"
LIVE_BASELINE_JSON = PROJECT_ROOT / "data" / "baseline_kpis.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quickbasket.metrics import (
    compute_baseline_kpis,
    load_resolved_operations,
    save_baseline_summary,
)
from quickbasket.seed_data import seed_business_data
from quickbasket.simulator import simulate_human_operations
from quickbasket.visuals import render_bottleneck_dashboard, render_kpi_cards


@pytest.fixture()
def isolated_db(tmp_path: Path) -> Path:
    """Copy the project DB to tmp_path and reset it to the pre-simulation seeded state."""
    db_path = tmp_path / "test_quickbasket.db"
    shutil.copy2(LIVE_DB, db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                UPDATE tickets
                SET status = 'open',
                    agent_id = NULL,
                    first_response_at = NULL,
                    resolved_at = NULL,
                    handling_minutes = NULL,
                    resolution_correct = NULL
                """
            )
            conn.execute("DELETE FROM ticket_events WHERE event_type != 'created'")

    return db_path


def test_seeding_idempotency() -> None:
    """Re-running seed_business_data() must not duplicate agents, tickets, or events."""
    with closing(sqlite3.connect(LIVE_DB)) as conn:
        before = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
        )

    seed_business_data()

    with closing(sqlite3.connect(LIVE_DB)) as conn:
        after = (
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM ticket_events").fetchone()[0],
        )

    assert before == after == (5, 100, 400)


def test_simulation_idempotency_and_invariants(isolated_db: Path) -> None:
    """Simulation resolves all 100 tickets once, skips re-runs, and preserves chronology."""
    first = simulate_human_operations(isolated_db, seed=42)
    assert first == {"simulated": 100, "skipped": False, "total_resolved": 100}

    second = simulate_human_operations(isolated_db, seed=42)
    assert second == {"simulated": 0, "skipped": True, "total_resolved": 100}

    with closing(sqlite3.connect(isolated_db)) as conn:
        tickets_df = pd.read_sql_query("SELECT * FROM tickets", conn)
        events_df = pd.read_sql_query("SELECT * FROM ticket_events", conn)

    assert (tickets_df["status"] == "resolved").all()
    assert tickets_df.notna().all().all()
    assert (tickets_df["handling_minutes"] > 0).all()
    assert tickets_df["resolution_correct"].isin([0, 1]).all()

    created = pd.to_datetime(tickets_df["created_at"], format="ISO8601")
    first_resp = pd.to_datetime(tickets_df["first_response_at"], format="ISO8601")
    resolved = pd.to_datetime(tickets_df["resolved_at"], format="ISO8601")
    assert (first_resp >= created).all()
    assert (resolved > first_resp).all()

    assert len(events_df) == 400
    assert events_df["event_type"].value_counts().to_dict() == {
        "created": 100,
        "assigned": 100,
        "first_response": 100,
        "resolved": 100,
    }


def test_deterministic_kpis_and_visuals(isolated_db: Path, tmp_path: Path) -> None:
    """Baseline KPIs are deterministic across resets and render cleanly."""
    simulate_human_operations(isolated_db, seed=42)
    overall_1, agents_df, categories_df = compute_baseline_kpis(isolated_db)

    simulate_human_operations(isolated_db, seed=42, reset=True)
    overall_2, _, _ = compute_baseline_kpis(isolated_db)
    assert overall_1 == overall_2

    assert overall_1["total_tickets"] == 100
    assert 0.0 < overall_1["accuracy_pct"] <= 100.0
    assert overall_1["avg_wait_minutes"] >= 0.0
    assert overall_1["avg_resolution_minutes"] > overall_1["avg_handling_minutes"]
    assert overall_1["cost_per_correct_ticket"] >= overall_1["cost_per_ticket"]
    assert len(agents_df) == 5
    assert len(categories_df) == 5

    out_json = save_baseline_summary(overall_1, tmp_path / "baseline_kpis.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == overall_1

    ops_df = load_resolved_operations(isolated_db)
    assert "Resolution Accuracy" in render_kpi_cards(overall_1)
    assert "Queue Wait-Time Buildup" in render_bottleneck_dashboard(ops_df, categories_df)


def test_project_baseline_artifacts_ready() -> None:
    """Verify the live project DB and baseline_kpis.json are populated for Phase 01."""
    assert LIVE_DB.exists(), "data/quickbasket.db missing"
    assert LIVE_BASELINE_JSON.exists(), "data/baseline_kpis.json missing"

    overall, _, _ = compute_baseline_kpis(LIVE_DB)
    saved = json.loads(LIVE_BASELINE_JSON.read_text(encoding="utf-8"))
    assert saved == overall