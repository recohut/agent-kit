from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import time
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "quickbasket.db"
DEFAULT_MODEL_NAME = "gpt-6-luna"

# Published OpenAI list rates (USD per 1M tokens)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
}

NAIVE_SYSTEM_PROMPT = (
    "You are QuickBasket Customer Support. Reply politely and concisely to the "
    "customer's message and resolve their issue immediately."
)


def load_env_defaults() -> None:
    """Load missing env vars from project .env (if present) then ~/.env."""
    candidates = [PROJECT_ROOT / ".env", Path.home() / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)


def create_llm_client() -> OpenAI:
    """Build an OpenAI-compatible client using env credentials (never logs secrets)."""
    load_env_defaults()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API credentials. Set OPENAI_API_KEY (or LLM_API_KEY) in ~/.env or .env."
        )

    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL")
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def compute_api_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model_name: str = DEFAULT_MODEL_NAME,
) -> float:
    """Compute exact USD cost from actual API token usage."""
    default_in, default_out = MODEL_PRICING_USD_PER_1M.get(model_name, (0.10, 0.50))
    in_rate = float(os.getenv("LLM_INPUT_COST_PER_1M_USD", default_in))
    out_rate = float(os.getenv("LLM_OUTPUT_COST_PER_1M_USD", default_out))
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 6)


def initialize_ai_runs_table(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the isolated ai_runs table without modifying Phase 00 tables."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    latency_seconds REAL NOT NULL,
                    api_cost_usd REAL NOT NULL,
                    responded_at TEXT NOT NULL,
                    UNIQUE (ticket_id, model_name),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )


def generate_naive_response(
    ticket: dict[str, Any],
    client: Any,
    model_name: str = DEFAULT_MODEL_NAME,
    max_completion_tokens: int = 256,
) -> dict[str, Any]:
    """Call the live LLM once for a ticket and capture real response + telemetry."""
    customer_message = ticket["message"].strip()
    prompt_text = f"System: {NAIVE_SYSTEM_PROMPT}\nCustomer: {customer_message}"

    t0 = time.perf_counter()
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": NAIVE_SYSTEM_PROMPT},
            {"role": "user", "content": customer_message},
        ],
        reasoning_effort="none",
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
    )
    latency_seconds = round(time.perf_counter() - t0, 3)

    response_text = (completion.choices[0].message.content or "").strip()
    if not response_text:
        raise ValueError(f"Empty model response for ticket_id={ticket['ticket_id']}")

    usage = completion.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
    completion_tokens = int(getattr(usage, "completion_tokens", 0))
    api_cost_usd = compute_api_cost_usd(prompt_tokens, completion_tokens, model_name=model_name)

    return {
        "ticket_id": int(ticket["ticket_id"]),
        "model_name": model_name,
        "prompt_text": prompt_text,
        "response_text": response_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_seconds": latency_seconds,
        "api_cost_usd": api_cost_usd,
        "responded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_naive_ai_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Run the naive v1 LLM across pending tickets, persisting each result idempotently."""
    initialize_ai_runs_table(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        if total_tickets == 0:
            raise ValueError("No tickets found. Run Phase 00 setup first.")

        if reset:
            with conn:
                conn.execute("DELETE FROM ai_runs WHERE model_name = ?", (model_name,))

        pending_tickets = [
            dict(row)
            for row in conn.execute(
                """
                SELECT t.ticket_id, t.category, t.message, t.created_at
                FROM tickets t
                LEFT JOIN ai_runs a
                    ON t.ticket_id = a.ticket_id AND a.model_name = ?
                WHERE a.run_id IS NULL
                ORDER BY t.ticket_id ASC
                """,
                (model_name,),
            ).fetchall()
        ]

        if not pending_tickets:
            return {
                "processed": 0,
                "skipped": True,
                "total_runs": total_tickets,
                "model_name": model_name,
            }

        llm_client = client if client is not None else create_llm_client()
        insert_sql = """
            INSERT INTO ai_runs (
                ticket_id,
                model_name,
                prompt_text,
                response_text,
                prompt_tokens,
                completion_tokens,
                latency_seconds,
                api_cost_usd,
                responded_at
            )
            VALUES (
                :ticket_id,
                :model_name,
                :prompt_text,
                :response_text,
                :prompt_tokens,
                :completion_tokens,
                :latency_seconds,
                :api_cost_usd,
                :responded_at
            )
        """

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                record = generate_naive_response(ticket, client=llm_client, model_name=model_name)
                with conn:
                    conn.execute(insert_sql, record)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(generate_naive_response, ticket, llm_client, model_name)
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    record = future.result()
                    with conn:
                        conn.execute(insert_sql, record)
                    processed += 1

        total_runs = conn.execute(
            "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
            (model_name,),
        ).fetchone()[0]

    return {
        "processed": processed,
        "skipped": False,
        "total_runs": total_runs,
        "model_name": model_name,
    }