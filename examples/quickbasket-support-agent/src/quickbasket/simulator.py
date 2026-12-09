from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import random
import sqlite3

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "quickbasket.db"

# (min_handling_minutes, max_handling_minutes, accuracy_probability)
CATEGORY_PROFILES: dict[str, tuple[float, float, float]] = {
    "delivery_delay": (10.0, 18.0, 0.90),
    "missing_item": (14.0, 24.0, 0.84),
    "refund_status": (12.0, 20.0, 0.88),
    "damaged_item": (18.0, 28.0, 0.80),
    "payment_issue": (20.0, 32.0, 0.75),
}


def simulate_human_operations(
    db_path: Path | str = DEFAULT_DB_PATH,
    seed: int = 42,
    reset: bool = False,
) -> dict[str, int | bool]:
    """Deterministically simulate human agents resolving open tickets.

    Idempotent by default: if no 'open' tickets remain and reset=False,
    no changes are made.
    """
    rng = random.Random(seed)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")

        with conn:
            if reset:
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
                conn.execute(
                    "DELETE FROM ticket_events WHERE event_type != 'created'"
                )

            open_tickets = conn.execute(
                """
                SELECT ticket_id, category, created_at
                FROM tickets
                WHERE status = 'open'
                ORDER BY created_at ASC, ticket_id ASC
                """
            ).fetchall()

            if not open_tickets:
                total_resolved = conn.execute(
                    "SELECT COUNT(*) FROM tickets WHERE status = 'resolved'"
                ).fetchone()[0]
                return {
                    "simulated": 0,
                    "skipped": True,
                    "total_resolved": total_resolved,
                }

            agents = conn.execute(
                "SELECT agent_id, name FROM agents ORDER BY agent_id ASC"
            ).fetchall()
            if not agents:
                raise ValueError("No agents found in database. Seed data first.")

            first_ticket_time = datetime.fromisoformat(open_tickets[0]["created_at"])
            agent_free_at: dict[int, datetime] = {
                row["agent_id"]: first_ticket_time for row in agents
            }
            agent_names: dict[int, str] = {
                row["agent_id"]: row["name"] for row in agents
            }

            ticket_updates = []
            event_inserts = []

            for ticket in open_tickets:
                created_at = datetime.fromisoformat(ticket["created_at"])

                chosen_agent_id = min(
                    agent_free_at,
                    key=lambda aid: (agent_free_at[aid], aid),
                )
                start_time = max(created_at, agent_free_at[chosen_agent_id])

                min_m, max_m, acc_prob = CATEGORY_PROFILES[ticket["category"]]
                handling_minutes = round(rng.uniform(min_m, max_m), 2)
                resolved_at = start_time + timedelta(minutes=handling_minutes)
                resolution_correct = 1 if rng.random() < acc_prob else 0

                agent_free_at[chosen_agent_id] = resolved_at

                first_resp_iso = start_time.isoformat()
                resolved_iso = resolved_at.isoformat()
                agent_name = agent_names[chosen_agent_id]

                ticket_updates.append(
                    (
                        "resolved",
                        chosen_agent_id,
                        first_resp_iso,
                        resolved_iso,
                        handling_minutes,
                        resolution_correct,
                        ticket["ticket_id"],
                    )
                )

                event_inserts.extend(
                    [
                        (
                            ticket["ticket_id"],
                            "assigned",
                            first_resp_iso,
                            f"Assigned to {agent_name}",
                        ),
                        (
                            ticket["ticket_id"],
                            "first_response",
                            first_resp_iso,
                            f"{agent_name} sent first response",
                        ),
                        (
                            ticket["ticket_id"],
                            "resolved",
                            resolved_iso,
                            f"Resolved by {agent_name} (correct={bool(resolution_correct)})",
                        ),
                    ]
                )

            conn.executemany(
                """
                UPDATE tickets
                SET status = ?,
                    agent_id = ?,
                    first_response_at = ?,
                    resolved_at = ?,
                    handling_minutes = ?,
                    resolution_correct = ?
                WHERE ticket_id = ?
                """,
                ticket_updates,
            )

            conn.executemany(
                """
                INSERT INTO ticket_events (ticket_id, event_type, event_time, details)
                VALUES (?, ?, ?, ?)
                """,
                event_inserts,
            )

            total_resolved = conn.execute(
                "SELECT COUNT(*) FROM tickets WHERE status = 'resolved'"
            ).fetchone()[0]

    return {
        "simulated": len(ticket_updates),
        "skipped": False,
        "total_resolved": total_resolved,
    }