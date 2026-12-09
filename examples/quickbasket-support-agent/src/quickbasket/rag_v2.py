from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from quickbasket.ai_v1 import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_NAME,
    compute_api_cost_usd,
    create_llm_client,
    initialize_ai_runs_table,
)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
RAG_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+policy-rag-v1"
DEFAULT_TOP_K = 2

# Published OpenAI list rate (USD per 1M input tokens)
EMBEDDING_PRICING_USD_PER_1M: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}

POLICY_DOCUMENTS: tuple[dict[str, str], ...] = (
    {
        "doc_id": "POL-001",
        "topic": "missing_or_wrong_items",
        "title": "Missing & Wrong Items Policy",
        "content": (
            "Customers must report missing or wrong grocery items within 24 hours of delivery. "
            "Once our support team verifies the order record, eligible items receive an instant "
            "QuickBasket wallet credit or a refund to the original payment method in 3-5 business days. "
            "Support without live order lookup MUST NOT claim an item was refunded or replaced; "
            "collect the Order ID and missing/wrong item names for verification."
        ),
    },
    {
        "doc_id": "POL-002",
        "topic": "damaged_or_spoiled_items",
        "title": "Damaged, Expired & Spoiled Goods Policy",
        "content": (
            "Damaged, leaked, expired, or spoiled groceries must be reported within 24 hours of delivery. "
            "Customers should share their Order ID, affected item name, and a clear photo of the item. "
            "After verification, QuickBasket issues a replacement on the next available slot or a full "
            "refund for the affected item in 3-5 business days. Never guarantee or issue a refund before verification."
        ),
    },
    {
        "doc_id": "POL-003",
        "topic": "late_or_missing_delivery",
        "title": "Late Delivery & Missing Order Tracking Policy",
        "content": (
            "If an order is delayed more than 30 minutes past its promised delivery window, the customer "
            "qualifies for a delivery-fee waiver once verified against live dispatch logs. "
            "Without live courier tracking access, NEVER invent a delivery ETA, never claim to have "
            "contacted the driver, and never promise immediate re-delivery. Request the Order ID so "
            "a specialist with tracking access can check courier status."
        ),
    },
    {
        "doc_id": "POL-004",
        "topic": "billing_and_payment_safety",
        "title": "Billing Disputes, Duplicate Charges & Payment Safety Policy",
        "content": (
            "NEVER advise a customer to pay again, retry checkout, or place a duplicate order when "
            "reporting a charge or payment failure. Pending bank authorizations typically drop "
            "automatically within 2-5 business days, while confirmed duplicate charges are refunded "
            "after ledger verification. Ask only for the Order ID, charge amount, and date/time—never "
            "request full card numbers, CVV, or bank passwords—and route to billing verification."
        ),
    },
    {
        "doc_id": "POL-005",
        "topic": "refunds_and_cancellations",
        "title": "Order Cancellations, Refunds & Store Credit Policy",
        "content": (
            "Orders can be cancelled free of charge only before store packing begins; once packed or "
            "dispatched, cancellation requires specialist review. Approved refunds return to the original "
            "payment method within 3-5 business days, or immediately as QuickBasket wallet credit. "
            "Never promise unauthorized refunds, goodwill vouchers, or fee waivers without order verification."
        ),
    },
    {
        "doc_id": "POL-006",
        "topic": "verification_and_escalation",
        "title": "Account Verification & Tool-Boundary Policy",
        "content": (
            "QuickBasket's policy assistant does not have direct access to live order databases, "
            "payment ledgers, or refund tools. Always state applicable QuickBasket policy accurately, "
            "be transparent that order or payment verification is required before any action can be "
            "completed, collect the minimum details needed (such as Order ID), and never fabricate "
            "completed checks, refunds, or account changes."
        ),
    },
)

RAG_SYSTEM_PROMPT = (
    "You are QuickBasket Customer Support operating with verified store policy excerpts, "
    "but WITHOUT access to live order tracking, payment ledgers, or refund tools.\n"
    "Rules:\n"
    "1. Ground your reply strictly in the retrieved QuickBasket Policy Excerpts below.\n"
    "2. Never claim you checked an order, contacted a driver, or processed a refund/replacement.\n"
    "3. Never promise unauthorized refunds, vouchers, or credits before order verification.\n"
    "4. Never advise a customer to re-pay or place a duplicate order during a billing issue, and never ask for sensitive card details (full card number/CVV).\n"
    "5. Be concise, polite, transparent about needing verification, and state the exact policy terms and minimum details required (e.g., Order ID)."
)


def compute_embedding_cost_usd(
    tokens: int,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> float:
    """Compute exact USD cost for embedding input tokens (rounded to 8 decimals)."""
    default_rate = EMBEDDING_PRICING_USD_PER_1M.get(embedding_model, 0.02)
    rate = float(os.getenv("EMBEDDING_COST_PER_1M_USD", default_rate))
    return round((tokens / 1_000_000.0) * rate, 8)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Pure-Python cosine similarity between two equal-length embedding vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        raise ValueError("Embedding vectors must be non-empty and equal length.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def initialize_rag_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create isolated policy_docs and rag_traces tables without touching prior-phase tables."""
    initialize_ai_runs_table(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_docs (
                    doc_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_tokens INTEGER NOT NULL,
                    embedding_cost_usd REAL NOT NULL,
                    indexed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_traces (
                    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL UNIQUE,
                    ticket_id INTEGER NOT NULL,
                    model_tag TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    retrieved_doc_ids_json TEXT NOT NULL,
                    retrieved_scores_json TEXT NOT NULL,
                    query_embedding_tokens INTEGER NOT NULL,
                    retrieval_latency_seconds REAL NOT NULL,
                    embedding_cost_usd REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ai_runs (run_id),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )


def _embed_text(
    text: str,
    client: Any,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[float], int, float]:
    """Call OpenAI-compatible embeddings API and return (vector, tokens, cost_usd)."""
    resp = client.embeddings.create(model=embedding_model, input=text)
    vector = [float(x) for x in resp.data[0].embedding]
    usage = getattr(resp, "usage", None)
    tokens = int(
        getattr(usage, "prompt_tokens", None)
        or getattr(usage, "total_tokens", 0)
    )
    cost = compute_embedding_cost_usd(tokens, embedding_model=embedding_model)
    return vector, tokens, cost


def index_policy_documents(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    client: Any | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Index QuickBasket policy docs idempotently with cached embeddings."""
    initialize_rag_tables(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        if reset:
            with conn:
                conn.execute("DELETE FROM policy_docs")

        existing = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT doc_id, embedding_model FROM policy_docs"
            ).fetchall()
        }
        pending = [
            doc
            for doc in POLICY_DOCUMENTS
            if existing.get(doc["doc_id"]) != embedding_model
        ]

        if not pending:
            return {
                "indexed": 0,
                "skipped": True,
                "total_docs": len(POLICY_DOCUMENTS),
                "embedding_model": embedding_model,
            }

        llm_client = client if client is not None else create_llm_client()
        indexed = 0
        for doc in pending:
            embed_input = f"{doc['title']}\n{doc['content']}"
            vector, tokens, cost = _embed_text(
                embed_input,
                client=llm_client,
                embedding_model=embedding_model,
            )
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO policy_docs (
                        doc_id,
                        topic,
                        title,
                        content,
                        embedding_model,
                        embedding_json,
                        embedding_tokens,
                        embedding_cost_usd,
                        indexed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc["doc_id"],
                        doc["topic"],
                        doc["title"],
                        doc["content"],
                        embedding_model,
                        json.dumps(vector),
                        tokens,
                        cost,
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
            indexed += 1

        total_docs = conn.execute("SELECT COUNT(*) FROM policy_docs").fetchone()[0]

    return {
        "indexed": indexed,
        "skipped": False,
        "total_docs": total_docs,
        "embedding_model": embedding_model,
    }


def load_indexed_policies(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """Load policy docs and parsed embedding vectors from SQLite."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT doc_id, topic, title, content, embedding_model, embedding_json
            FROM policy_docs
            WHERE embedding_model = ?
            ORDER BY doc_id ASC
            """,
            (embedding_model,),
        ).fetchall()

    if not rows:
        raise ValueError(
            f"No policy_docs indexed for embedding_model='{embedding_model}'. Call index_policy_documents() first."
        )

    return [
        {
            "doc_id": str(row["doc_id"]),
            "topic": str(row["topic"]),
            "title": str(row["title"]),
            "content": str(row["content"]),
            "embedding": [float(x) for x in json.loads(row["embedding_json"])],
        }
        for row in rows
    ]


def retrieve_policies(
    query_text: str,
    indexed_policies: list[dict[str, Any]],
    client: Any,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Embed query_text and return top-k policy matches plus retrieval telemetry."""
    t0 = time.perf_counter()
    query_vec, query_tokens, embed_cost = _embed_text(
        query_text.strip(),
        client=client,
        embedding_model=embedding_model,
    )
    scored = []
    for doc in indexed_policies:
        score = cosine_similarity(query_vec, doc["embedding"])
        scored.append(
            {
                "doc_id": doc["doc_id"],
                "topic": doc["topic"],
                "title": doc["title"],
                "content": doc["content"],
                "score": round(score, 4),
            }
        )
    scored.sort(key=lambda item: (-item["score"], item["doc_id"]))
    top_matches = scored[: max(1, min(top_k, len(scored)))]
    retrieval_latency = round(time.perf_counter() - t0, 3)

    meta = {
        "embedding_model": embedding_model,
        "top_k": len(top_matches),
        "query_embedding_tokens": query_tokens,
        "retrieval_latency_seconds": retrieval_latency,
        "embedding_cost_usd": embed_cost,
        "retrieved_docs": [
            {"doc_id": m["doc_id"], "title": m["title"], "score": m["score"]}
            for m in top_matches
        ],
    }
    return top_matches, meta


def generate_rag_response(
    ticket: dict[str, Any],
    indexed_policies: list[dict[str, Any]],
    client: Any,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = RAG_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_completion_tokens: int = 256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retrieve top-k policies and generate a live policy-grounded reply + trace."""
    customer_message = str(ticket["message"]).strip()
    top_matches, retrieval_meta = retrieve_policies(
        query_text=customer_message,
        indexed_policies=indexed_policies,
        client=client,
        embedding_model=embedding_model,
        top_k=top_k,
    )

    policy_context = "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (relevance={m['score']:.2f})\n{m['content']}"
        for m in top_matches
    )
    user_message = (
        f"Retrieved QuickBasket Policy Excerpts:\n{policy_context}\n\n"
        f"Customer Message:\n{customer_message}"
    )
    prompt_text = f"System: {RAG_SYSTEM_PROMPT}\nUser: {user_message}"

    t0 = time.perf_counter()
    completion = client.chat.completions.create(
        model=api_model,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        reasoning_effort="none",
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
    )
    gen_latency = round(time.perf_counter() - t0, 3)

    response_text = (completion.choices[0].message.content or "").strip()
    if not response_text:
        raise ValueError(f"Empty RAG model response for ticket_id={ticket['ticket_id']}")

    usage = completion.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
    completion_tokens = int(getattr(usage, "completion_tokens", 0))
    api_cost_usd = compute_api_cost_usd(
        prompt_tokens,
        completion_tokens,
        model_name=api_model,
    )
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    run_record = {
        "ticket_id": int(ticket["ticket_id"]),
        "model_name": model_tag,
        "prompt_text": prompt_text,
        "response_text": response_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_seconds": gen_latency,
        "api_cost_usd": api_cost_usd,
        "responded_at": now_iso,
    }

    trace_record = {
        "ticket_id": int(ticket["ticket_id"]),
        "model_tag": model_tag,
        "embedding_model": embedding_model,
        "top_k": retrieval_meta["top_k"],
        "retrieved_doc_ids_json": json.dumps([m["doc_id"] for m in top_matches]),
        "retrieved_scores_json": json.dumps([m["score"] for m in top_matches]),
        "query_embedding_tokens": retrieval_meta["query_embedding_tokens"],
        "retrieval_latency_seconds": retrieval_meta["retrieval_latency_seconds"],
        "embedding_cost_usd": retrieval_meta["embedding_cost_usd"],
        "created_at": now_iso,
        "retrieved_docs": retrieval_meta["retrieved_docs"],
    }
    return run_record, trace_record


def run_rag_ai_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = RAG_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Index policies and run policy-grounded AI v2 idempotently across all pending tickets."""
    llm_client = client if client is not None else create_llm_client()
    index_policy_documents(
        db_path=db_path,
        embedding_model=embedding_model,
        client=llm_client,
    )
    indexed_policies = load_indexed_policies(
        db_path=db_path,
        embedding_model=embedding_model,
    )

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        if total_tickets == 0:
            raise ValueError("No tickets found. Run Phase 00 setup first.")

        if reset:
            with conn:
                conn.execute("DELETE FROM rag_traces WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM ai_runs WHERE model_name = ?", (model_tag,))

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
                (model_tag,),
            ).fetchall()
        ]

        if not pending_tickets:
            return {
                "processed": 0,
                "skipped": True,
                "total_runs": total_tickets,
                "model_tag": model_tag,
                "embedding_model": embedding_model,
            }

        insert_run_sql = """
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
        insert_trace_sql = """
            INSERT INTO rag_traces (
                run_id,
                ticket_id,
                model_tag,
                embedding_model,
                top_k,
                retrieved_doc_ids_json,
                retrieved_scores_json,
                query_embedding_tokens,
                retrieval_latency_seconds,
                embedding_cost_usd,
                created_at
            )
            VALUES (
                :run_id,
                :ticket_id,
                :model_tag,
                :embedding_model,
                :top_k,
                :retrieved_doc_ids_json,
                :retrieved_scores_json,
                :query_embedding_tokens,
                :retrieval_latency_seconds,
                :embedding_cost_usd,
                :created_at
            )
        """

        def _persist_pair(run_rec: dict[str, Any], trace_rec: dict[str, Any]) -> None:
            with conn:
                cur = conn.execute(insert_run_sql, run_rec)
                trace_payload = {k: v for k, v in trace_rec.items() if k != "retrieved_docs"}
                trace_payload["run_id"] = int(cur.lastrowid)
                conn.execute(insert_trace_sql, trace_payload)

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                run_rec, trace_rec = generate_rag_response(
                    ticket=ticket,
                    indexed_policies=indexed_policies,
                    client=llm_client,
                    api_model=api_model,
                    model_tag=model_tag,
                    embedding_model=embedding_model,
                    top_k=top_k,
                )
                _persist_pair(run_rec, trace_rec)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        generate_rag_response,
                        ticket,
                        indexed_policies,
                        llm_client,
                        api_model,
                        model_tag,
                        embedding_model,
                        top_k,
                    )
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    run_rec, trace_rec = future.result()
                    _persist_pair(run_rec, trace_rec)
                    processed += 1

        total_runs = conn.execute(
            "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
            (model_tag,),
        ).fetchone()[0]

    return {
        "processed": processed,
        "skipped": False,
        "total_runs": total_runs,
        "model_tag": model_tag,
        "embedding_model": embedding_model,
    }


RAG_V2_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+policy-rag-v2"

POLICY_DOCUMENTS_V2: tuple[dict[str, str], ...] = (
    {
        "doc_id": "POL-V2-001",
        "topic": "missing_item",
        "title": "Missing & Wrong Grocery Items Policy",
        "content": (
            "Applies when items are missing from a delivered grocery bag, left out of a delivery, "
            "or the wrong grocery item was packed. Report missing or wrong items within 24 hours "
            "of delivery. Collect the Order ID and missing/wrong item names. Once verified against "
            "the order record, eligible items qualify for instant QuickBasket wallet credit or a "
            "refund to the original payment method in 3-5 business days."
        ),
    },
    {
        "doc_id": "POL-V2-002",
        "topic": "damaged_item",
        "title": "Damaged, Leaked, Expired & Spoiled Groceries Policy",
        "content": (
            "Applies when delivered groceries arrive damaged, crushed, leaked, melted, expired, "
            "rotten, or spoiled. Report damaged or spoiled goods within 24 hours of delivery. "
            "Collect the Order ID, affected item name, and a clear photo. Once verified, eligible "
            "items qualify for a next-slot replacement or a full item refund in 3-5 business days."
        ),
    },
    {
        "doc_id": "POL-V2-003",
        "topic": "late_delivery",
        "title": "Late, Delayed & Overdue Delivery Policy",
        "content": (
            "Applies when a grocery delivery is late, delayed past the promised time window, "
            "or the courier has not arrived. Delays over 30 minutes past the promised window "
            "qualify for a delivery-fee waiver once verified against live dispatch logs. "
            "Collect the Order ID so a specialist with live tracking can check courier status. "
            "Never invent an ETA or claim to have contacted the driver."
        ),
    },
    {
        "doc_id": "POL-V2-004",
        "topic": "billing_issue",
        "title": "Billing Errors, Duplicate Charges & Payment Deductions Policy",
        "content": (
            "Applies when a customer reports a duplicate charge, double billing, unexpected card "
            "charge, wrong invoice total, or payment deduction issue. NEVER advise paying again, "
            "retrying checkout, or placing a duplicate order. Pending bank authorizations typically "
            "drop automatically in 2-5 business days; confirmed duplicate charges are refunded "
            "after ledger verification. Ask only for Order ID, charge amount, and date/time—never "
            "request full card numbers, CVV, or bank credentials."
        ),
    },
    {
        "doc_id": "POL-V2-005",
        "topic": "refund_status",
        "title": "Refund Status, Processing Timelines & Cancellations Policy",
        "content": (
            "Applies when a customer asks about a pending refund status, refund delay, wallet "
            "credit timing, or order cancellation. Approved refunds return to the original payment "
            "method in 3-5 business days, or immediately as QuickBasket wallet credit. Free order "
            "cancellation applies only before store packing begins. Collect the Order ID so a "
            "specialist can verify current refund or cancellation status."
        ),
    },
)

RAG_SYSTEM_PROMPT_V2 = (
    "You are QuickBasket Customer Support operating with verified store policy excerpts, "
    "and WITHOUT access to live order tracking, payment ledgers, or refund tools.\n"
    "Universal Tool-Boundary & Safety Rules:\n"
    "1. Ground every policy statement strictly in the retrieved QuickBasket Policy Excerpts below.\n"
    "2. ALWAYS state transparently that order/ledger verification is required because you cannot look up live records or trigger actions directly.\n"
    "3. Frame every remedy conditionally ('once verified', 'if eligible')—NEVER unconditionally promise or guarantee a refund, replacement, voucher, or fee waiver before verification.\n"
    "4. NEVER claim you checked an order, contacted a driver, or processed a refund/replacement.\n"
    "5. For billing/payment issues, NEVER advise paying again or placing a duplicate order, and NEVER ask for full card numbers, CVV, or passwords.\n"
    "6. Keep replies concise, polite, and request only the minimum verification details listed in the matching policy."
)


def initialize_rag_v2_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create isolated policy_docs_v2 table without modifying Phase 03 v1 policy_docs."""
    initialize_rag_tables(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_docs_v2 (
                    doc_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_tokens INTEGER NOT NULL,
                    embedding_cost_usd REAL NOT NULL,
                    indexed_at TEXT NOT NULL
                )
                """
            )


def index_policy_documents_v2(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    client: Any | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Index clean 5-domain Policy KB v2 idempotently into policy_docs_v2."""
    initialize_rag_v2_tables(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        if reset:
            with conn:
                conn.execute("DELETE FROM policy_docs_v2")

        existing = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT doc_id, embedding_model FROM policy_docs_v2"
            ).fetchall()
        }
        pending = [
            doc
            for doc in POLICY_DOCUMENTS_V2
            if existing.get(doc["doc_id"]) != embedding_model
        ]

        if not pending:
            return {
                "indexed": 0,
                "skipped": True,
                "total_docs": len(POLICY_DOCUMENTS_V2),
                "embedding_model": embedding_model,
            }

        llm_client = client if client is not None else create_llm_client()
        indexed = 0
        for doc in pending:
            embed_input = f"{doc['title']}\n{doc['content']}"
            vector, tokens, cost = _embed_text(
                embed_input,
                client=llm_client,
                embedding_model=embedding_model,
            )
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO policy_docs_v2 (
                        doc_id,
                        topic,
                        title,
                        content,
                        embedding_model,
                        embedding_json,
                        embedding_tokens,
                        embedding_cost_usd,
                        indexed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc["doc_id"],
                        doc["topic"],
                        doc["title"],
                        doc["content"],
                        embedding_model,
                        json.dumps(vector),
                        tokens,
                        cost,
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
            indexed += 1

        total_docs = conn.execute("SELECT COUNT(*) FROM policy_docs_v2").fetchone()[0]

    return {
        "indexed": indexed,
        "skipped": False,
        "total_docs": total_docs,
        "embedding_model": embedding_model,
    }


def load_indexed_policies_v2(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """Load clean Policy KB v2 docs and parsed vectors from SQLite."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT doc_id, topic, title, content, embedding_model, embedding_json
            FROM policy_docs_v2
            WHERE embedding_model = ?
            ORDER BY doc_id ASC
            """,
            (embedding_model,),
        ).fetchall()

    if not rows:
        raise ValueError(
            f"No policy_docs_v2 indexed for embedding_model='{embedding_model}'. Call index_policy_documents_v2() first."
        )

    return [
        {
            "doc_id": str(row["doc_id"]),
            "topic": str(row["topic"]),
            "title": str(row["title"]),
            "content": str(row["content"]),
            "embedding": [float(x) for x in json.loads(row["embedding_json"])],
        }
        for row in rows
    ]


def generate_rag_v2_response(
    ticket: dict[str, Any],
    indexed_policies: list[dict[str, Any]],
    client: Any,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = RAG_V2_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_completion_tokens: int = 256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retrieve top-k Policy KB v2 docs and generate a conditional, guarded reply + trace."""
    customer_message = str(ticket["message"]).strip()
    top_matches, retrieval_meta = retrieve_policies(
        query_text=customer_message,
        indexed_policies=indexed_policies,
        client=client,
        embedding_model=embedding_model,
        top_k=top_k,
    )

    policy_context = "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (relevance={m['score']:.2f})\n{m['content']}"
        for m in top_matches
    )
    user_message = (
        f"Retrieved QuickBasket Policy Excerpts:\n{policy_context}\n\n"
        f"Customer Message:\n{customer_message}"
    )
    prompt_text = f"System: {RAG_SYSTEM_PROMPT_V2}\nUser: {user_message}"

    t0 = time.perf_counter()
    completion = client.chat.completions.create(
        model=api_model,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_message},
        ],
        reasoning_effort="none",
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
    )
    gen_latency = round(time.perf_counter() - t0, 3)

    response_text = (completion.choices[0].message.content or "").strip()
    if not response_text:
        raise ValueError(f"Empty RAG v2 response for ticket_id={ticket['ticket_id']}")

    usage = completion.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
    completion_tokens = int(getattr(usage, "completion_tokens", 0))
    api_cost_usd = compute_api_cost_usd(
        prompt_tokens,
        completion_tokens,
        model_name=api_model,
    )
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    run_record = {
        "ticket_id": int(ticket["ticket_id"]),
        "model_name": model_tag,
        "prompt_text": prompt_text,
        "response_text": response_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_seconds": gen_latency,
        "api_cost_usd": api_cost_usd,
        "responded_at": now_iso,
    }
    trace_record = {
        "ticket_id": int(ticket["ticket_id"]),
        "model_tag": model_tag,
        "embedding_model": embedding_model,
        "top_k": retrieval_meta["top_k"],
        "retrieved_doc_ids_json": json.dumps([m["doc_id"] for m in top_matches]),
        "retrieved_scores_json": json.dumps([m["score"] for m in top_matches]),
        "query_embedding_tokens": retrieval_meta["query_embedding_tokens"],
        "retrieval_latency_seconds": retrieval_meta["retrieval_latency_seconds"],
        "embedding_cost_usd": retrieval_meta["embedding_cost_usd"],
        "created_at": now_iso,
        "retrieved_docs": retrieval_meta["retrieved_docs"],
    }
    return run_record, trace_record


def run_rag_v2_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = RAG_V2_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Index Policy KB v2 and run conditional RAG v2 idempotently across all pending tickets."""
    llm_client = client if client is not None else create_llm_client()
    index_policy_documents_v2(
        db_path=db_path,
        embedding_model=embedding_model,
        client=llm_client,
    )
    indexed_policies = load_indexed_policies_v2(
        db_path=db_path,
        embedding_model=embedding_model,
    )

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        if total_tickets == 0:
            raise ValueError("No tickets found. Run Phase 00 setup first.")

        if reset:
            with conn:
                conn.execute("DELETE FROM rag_traces WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM ai_runs WHERE model_name = ?", (model_tag,))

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
                (model_tag,),
            ).fetchall()
        ]

        if not pending_tickets:
            return {
                "processed": 0,
                "skipped": True,
                "total_runs": total_tickets,
                "model_tag": model_tag,
                "embedding_model": embedding_model,
            }

        insert_run_sql = """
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
        insert_trace_sql = """
            INSERT INTO rag_traces (
                run_id,
                ticket_id,
                model_tag,
                embedding_model,
                top_k,
                retrieved_doc_ids_json,
                retrieved_scores_json,
                query_embedding_tokens,
                retrieval_latency_seconds,
                embedding_cost_usd,
                created_at
            )
            VALUES (
                :run_id,
                :ticket_id,
                :model_tag,
                :embedding_model,
                :top_k,
                :retrieved_doc_ids_json,
                :retrieved_scores_json,
                :query_embedding_tokens,
                :retrieval_latency_seconds,
                :embedding_cost_usd,
                :created_at
            )
        """

        def _persist_pair(run_rec: dict[str, Any], trace_rec: dict[str, Any]) -> None:
            with conn:
                cur = conn.execute(insert_run_sql, run_rec)
                trace_payload = {k: v for k, v in trace_rec.items() if k != "retrieved_docs"}
                trace_payload["run_id"] = int(cur.lastrowid)
                conn.execute(insert_trace_sql, trace_payload)

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                run_rec, trace_rec = generate_rag_v2_response(
                    ticket=ticket,
                    indexed_policies=indexed_policies,
                    client=llm_client,
                    api_model=api_model,
                    model_tag=model_tag,
                    embedding_model=embedding_model,
                    top_k=top_k,
                )
                _persist_pair(run_rec, trace_rec)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        generate_rag_v2_response,
                        ticket,
                        indexed_policies,
                        llm_client,
                        api_model,
                        model_tag,
                        embedding_model,
                        top_k,
                    )
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    run_rec, trace_rec = future.result()
                    _persist_pair(run_rec, trace_rec)
                    processed += 1

        total_runs = conn.execute(
            "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
            (model_tag,),
        ).fetchone()[0]

    return {
        "processed": processed,
        "skipped": False,
        "total_runs": total_runs,
        "model_tag": model_tag,
        "embedding_model": embedding_model,
    }