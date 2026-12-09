import random
from datetime import datetime, timedelta, timezone
from contextlib import closing

from quickbasket.database import get_connection


COMPLAINTS = [
    ("delivery_delay", "My order has not arrived.", 30),
    ("missing_item", "An item is missing from my order.", 25),
    ("refund_status", "I have not received my refund.", 20),
    ("damaged_item", "I received a damaged product.", 15),
    ("payment_issue", "My payment was deducted incorrectly.", 10),
]


def seed_business_data():
    rng = random.Random(42)

    with closing(get_connection()) as conn:
        with conn:

            existing = conn.execute(
                "SELECT COUNT(*) FROM tickets"
            ).fetchone()[0]

            if existing:
                print("Business data already exists.")
                return

            agents = [
                (i, f"Agent {i}", 250.0)
                for i in range(1, 6)
            ]

            conn.executemany(
                """
                INSERT OR IGNORE INTO agents
                (agent_id, name, hourly_cost)
                VALUES (?, ?, ?)
                """,
                agents
            )

            complaints = [
                (category, message)
                for category, message, count in COMPLAINTS
                for _ in range(count)
            ]

            rng.shuffle(complaints)

            start_time = datetime(
                2026, 1, 1, 9, 0,
                tzinfo=timezone.utc
            )

            tickets = [
                (
                    i,
                    f"CUST-{i:04d}",
                    category,
                    message,
                    "open",
                    (
                        start_time + timedelta(minutes=i * 3)
                    ).isoformat()
                )
                for i, (category, message)
                in enumerate(complaints, start=1)
            ]

            conn.executemany(
                """
                INSERT INTO tickets
                (ticket_id, customer_id, category,
                 message, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                tickets
            )

            conn.executemany(
                """
                INSERT INTO ticket_events
                (ticket_id, event_type, event_time)
                VALUES (?, ?, ?)
                """,
                [
                    (ticket[0], "created", ticket[5])
                    for ticket in tickets
                ]
            )

    print("Business data initialized successfully.")