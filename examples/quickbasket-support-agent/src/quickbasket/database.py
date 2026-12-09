import sqlite3
from pathlib import Path
from contextlib import closing

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "quickbasket.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_database():
    with closing(get_connection()) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS agents (
                agent_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                hourly_cost REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id INTEGER PRIMARY KEY,
                customer_id TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT DEFAULT 'open',
                agent_id INTEGER,
                created_at TEXT NOT NULL,
                first_response_at TEXT,
                resolved_at TEXT,
                handling_minutes REAL,
                resolution_correct INTEGER,
                FOREIGN KEY (agent_id)
                    REFERENCES agents(agent_id)
            );

            CREATE TABLE IF NOT EXISTS ticket_events (
                event_id INTEGER PRIMARY KEY,
                ticket_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                event_time TEXT NOT NULL,
                details TEXT,
                FOREIGN KEY (ticket_id)
                    REFERENCES tickets(ticket_id)
            );
        """)

        conn.commit()

    print("Database initialized successfully.")


if __name__ == "__main__":
    initialize_database()