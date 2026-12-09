"""Restore the cached Phase 00-10 SQLite benchmark store from the compressed SQL snapshot."""
from __future__ import annotations

import argparse
from contextlib import closing
import gzip
from pathlib import Path
import sqlite3


def restore_database(
    snapshot_path: Path,
    db_path: Path,
    force: bool = False,
) -> dict[str, int | str]:
    """Reconstruct data/quickbasket.db from data/quickbasket_snapshot.sql.gz."""
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Missing SQL snapshot: {snapshot_path}")

    if db_path.exists():
        if not force:
            with closing(sqlite3.connect(db_path)) as conn:
                tables = conn.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchone()[0]
            return {"status": "exists", "tables": int(tables), "path": db_path.name}
        db_path.unlink()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(snapshot_path, "rt", encoding="utf-8") as handle:
        sql_script = handle.read()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(sql_script)
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {integrity}")
        tables = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchone()[0]
        tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    return {
        "status": "restored",
        "tables": int(tables),
        "tickets": int(tickets),
        "path": db_path.name,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Restore QuickBasket SQLite store from snapshot.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing data/quickbasket.db")
    args = parser.parse_args()

    result = restore_database(
        snapshot_path=root / "data" / "quickbasket_snapshot.sql.gz",
        db_path=root / "data" / "quickbasket.db",
        force=args.force,
    )
    print(f"QuickBasket DB {result['status']}: {result['tables']} tables ready ({result['path']}).")


if __name__ == "__main__":
    main()
