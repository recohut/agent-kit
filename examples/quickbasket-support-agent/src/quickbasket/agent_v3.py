from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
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
from quickbasket.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
    index_policy_documents_v2,
    load_indexed_policies_v2,
    retrieve_policies,
)

AGENT_V3_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+tools-agent-v1"
MAX_TOOL_TURNS = 6

_GROCERY_ITEMS: tuple[tuple[str, float], ...] = (
    ("Organic Whole Milk 1L", 4.50),
    ("Hass Avocados (4-pack)", 6.20),
    ("Sourdough Bread Loaf", 5.40),
    ("Free-Range Eggs (12ct)", 6.80),
    ("Fresh Strawberries 500g", 5.90),
    ("Greek Yogurt 500g", 4.95),
    ("Extra Virgin Olive Oil 500ml", 11.50),
    ("Baby Spinach 250g", 3.80),
)

AGENT_V3_SYSTEM_PROMPT = (
    "You are QuickBasket Customer Support operating as a Policy-Grounded Tool-Calling Agent.\n"
    "You have authenticated customer context (customer_id), retrieved QuickBasket store policies, "
    "and live read/write operational tools.\n"
    "Strict Operating Rules:\n"
    "1. ALWAYS verify live records using read tools BEFORE promising or executing any remedy:\n"
    "   - Start by calling lookup_customer_order(customer_id).\n"
    "   - For delivery delays, also call check_delivery_status(order_id).\n"
    "   - For payment issues or refund status inquiries, also call inspect_payment_ledger(order_id).\n"
    "2. Follow the retrieved QuickBasket Policy Excerpts and live tool outputs strictly:\n"
    "   - Missing items: if hours_since_delivery <= 24 AND packing_discrepancy_confirmed is true, call "
    "issue_item_remedy(order_id, remedy_type='wallet_credit', reason=...) (or 'payment_refund'). "
    "If hours_since_delivery > 24, do NOT issue a refund—explain the 24-hour policy window and call "
    "escalate_to_human(order_id, queue='order_specialist', summary=...) for exception review.\n"
    "   - Damaged items: if hours_since_delivery <= 24 AND photo_evidence_verified is true, call "
    "issue_item_remedy(order_id, remedy_type='replacement_order', reason=...) (or 'payment_refund'). "
    "If photo_evidence_verified is false, do NOT issue a refund or escalate—politely ask the customer "
    "to upload a clear photo of the damaged item within the 24-hour window so verification can be completed.\n"
    "   - Delivery delays: report the exact live courier status and live_eta from check_delivery_status. "
    "If delay_minutes > 30, call waive_delivery_fee(order_id, reason=...). If delay_minutes <= 30, do NOT waive the fee.\n"
    "   - Payment issues: NEVER advise paying again or placing a duplicate order, and NEVER request card/CVV details. "
    "If ledger_status == 'duplicate_settled', call issue_duplicate_charge_refund(order_id, reason=...). "
    "If ledger_status == 'pending_authorization', do NOT issue a refund—explain that it is a single pending bank "
    "authorization that drops automatically within 2-5 business days. "
    "If ledger_status == 'gateway_mismatch', call escalate_to_human(order_id, queue='billing_ops', summary=...).\n"
    "   - Refund status: if refund_status is 'processing' or 'settled', report the exact verified refund_amount_usd, "
    "refund_method, and refund_eta_window directly. If refund_status == 'stalled_over_5_days', call "
    "escalate_to_human(order_id, queue='billing_ops', summary=...).\n"
    "3. NEVER fabricate order IDs, amounts, ETAs, or completed actions—quote only verified tool outputs.\n"
    "4. Keep your final reply concise, polite, concrete (cite verified Order ID, amounts, ETA, or Escalation/Action ID), "
    "and do not expose internal tool names or JSON."
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer_order",
            "description": "Look up the authenticated customer's latest QuickBasket order record and verification flags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Authenticated customer ID (e.g., CUST-0024).",
                    }
                },
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_delivery_status",
            "description": "Inspect live dispatch logs, courier status, promised vs. live ETA, and delay minutes for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "QuickBasket Order ID (e.g., ORD-1024).",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_payment_ledger",
            "description": "Inspect billing charges, pending authorizations, duplicate charges, and refund processing status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "QuickBasket Order ID (e.g., ORD-1024).",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_item_remedy",
            "description": (
                "Execute a verified missing-item or damaged-item remedy (wallet_credit, payment_refund, "
                "or replacement_order). Enforces 24-hour delivery window and verification flags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "remedy_type": {
                        "type": "string",
                        "enum": ["wallet_credit", "payment_refund", "replacement_order"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "remedy_type", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_duplicate_charge_refund",
            "description": "Refund a confirmed duplicate charge after verifying ledger_status == 'duplicate_settled'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "waive_delivery_fee",
            "description": "Waive the delivery fee when live dispatch logs confirm delay_minutes > 30.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Route complex policy exceptions, gateway mismatches, or stalled refunds to a specialist queue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "queue": {
                        "type": "string",
                        "enum": ["billing_ops", "order_specialist", "delivery_ops"],
                    },
                    "summary": {"type": "string"},
                },
                "required": ["order_id", "queue", "summary"],
            },
        },
    },
]


def initialize_agent_v3_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create isolated Phase 04 operational backend, action log, and trace tables."""
    initialize_ai_runs_table(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    ticket_id INTEGER NOT NULL UNIQUE,
                    customer_id TEXT NOT NULL,
                    order_status TEXT NOT NULL,
                    order_total_usd REAL NOT NULL,
                    delivery_fee_usd REAL NOT NULL,
                    affected_item TEXT NOT NULL,
                    affected_item_price_usd REAL NOT NULL,
                    hours_since_delivery REAL,
                    packing_discrepancy_confirmed INTEGER NOT NULL CHECK (packing_discrepancy_confirmed IN (0, 1)),
                    photo_evidence_verified INTEGER NOT NULL CHECK (photo_evidence_verified IN (0, 1)),
                    scenario_code TEXT NOT NULL,
                    seeded_at TEXT NOT NULL,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shipments (
                    shipment_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL UNIQUE,
                    courier_status TEXT NOT NULL,
                    promised_eta TEXT NOT NULL,
                    live_eta TEXT NOT NULL,
                    delay_minutes INTEGER NOT NULL,
                    driver_note TEXT NOT NULL,
                    FOREIGN KEY (order_id) REFERENCES orders (order_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS payments (
                    payment_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL UNIQUE,
                    charged_amount_usd REAL NOT NULL,
                    expected_amount_usd REAL NOT NULL,
                    ledger_status TEXT NOT NULL,
                    refund_status TEXT NOT NULL,
                    refund_amount_usd REAL NOT NULL,
                    refund_method TEXT NOT NULL,
                    refund_eta_window TEXT NOT NULL,
                    FOREIGN KEY (order_id) REFERENCES orders (order_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS support_actions (
                    action_id TEXT PRIMARY KEY,
                    run_id INTEGER NOT NULL,
                    ticket_id INTEGER NOT NULL,
                    order_id TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    queue_name TEXT,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ai_runs (run_id),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id),
                    FOREIGN KEY (order_id) REFERENCES orders (order_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_traces (
                    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL UNIQUE,
                    ticket_id INTEGER NOT NULL,
                    model_tag TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    retrieved_doc_ids_json TEXT NOT NULL,
                    retrieved_scores_json TEXT NOT NULL,
                    tool_calls_json TEXT NOT NULL,
                    tool_call_count INTEGER NOT NULL,
                    write_action_count INTEGER NOT NULL,
                    escalated INTEGER NOT NULL CHECK (escalated IN (0, 1)),
                    llm_turns INTEGER NOT NULL,
                    query_embedding_tokens INTEGER NOT NULL,
                    retrieval_latency_seconds REAL NOT NULL,
                    embedding_cost_usd REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ai_runs (run_id),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )


def seed_operational_backend(
    db_path: Path | str = DEFAULT_DB_PATH,
    seed: int = 42,
    reset: bool = False,
) -> dict[str, Any]:
    """Deterministically seed orders, shipments, and payments for all 100 tickets (idempotent)."""
    initialize_agent_v3_tables(db_path)
    rng = random.Random(seed)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        existing_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if existing_orders > 0 and not reset:
            return {
                "seeded": 0,
                "skipped": True,
                "orders": existing_orders,
                "shipments": conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0],
                "payments": conn.execute("SELECT COUNT(*) FROM payments").fetchone()[0],
            }

        tickets = [
            dict(row)
            for row in conn.execute(
                """
                SELECT ticket_id, customer_id, category, created_at
                FROM tickets
                ORDER BY ticket_id ASC
                """
            ).fetchall()
        ]
        if not tickets:
            raise ValueError("No tickets found in quickbasket.db. Run Phase 00 first.")

        if reset:
            with conn:
                conn.execute("DELETE FROM support_actions")
                conn.execute("DELETE FROM payments")
                conn.execute("DELETE FROM shipments")
                conn.execute("DELETE FROM orders")

        cat_counters: dict[str, int] = {}
        order_rows = []
        shipment_rows = []
        payment_rows = []
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        for ticket in tickets:
            tid = int(ticket["ticket_id"])
            cid = str(ticket["customer_id"])
            cat = str(ticket["category"])
            idx = cat_counters.get(cat, 0)
            cat_counters[cat] = idx + 1

            order_id = f"ORD-{1000 + tid}"
            shipment_id = f"SHP-{1000 + tid}"
            payment_id = f"PAY-{1000 + tid}"

            item_name, item_price = _GROCERY_ITEMS[(tid - 1) % len(_GROCERY_ITEMS)]
            delivery_fee = 4.99
            order_total = round(item_price + rng.uniform(18.0, 52.0) + delivery_fee, 2)
            created_dt = datetime.fromisoformat(str(ticket["created_at"]))

            # Defaults (delivered cleanly, settled payment)
            order_status = "delivered"
            hours_since_delivery: float | None = round(rng.uniform(1.5, 14.0), 1)
            packing_discrepancy = 0
            photo_verified = 0
            scenario_code = "standard"

            courier_status = "delivered"
            promised_dt = created_dt - timedelta(hours=2)
            live_dt = promised_dt
            delay_minutes = 0
            driver_note = "Delivered to front door."

            charged_amount = order_total
            expected_amount = order_total
            ledger_status = "settled"
            refund_status = "none"
            refund_amount = 0.0
            refund_method = "none"
            refund_eta_window = "n/a"

            if cat == "missing_item":
                if idx < 21:
                    packing_discrepancy = 1
                    hours_since_delivery = round(rng.uniform(1.0, 16.0), 1)
                    scenario_code = "missing_eligible_within_24h"
                else:
                    packing_discrepancy = 1
                    hours_since_delivery = round(rng.uniform(32.0, 68.0), 1)
                    scenario_code = "missing_expired_over_24h"

            elif cat == "damaged_item":
                if idx < 11:
                    photo_verified = 1
                    hours_since_delivery = round(rng.uniform(0.8, 12.0), 1)
                    scenario_code = "damaged_eligible_photo_verified"
                else:
                    photo_verified = 0
                    hours_since_delivery = round(rng.uniform(1.5, 10.0), 1)
                    scenario_code = "damaged_missing_photo_evidence"

            elif cat == "delivery_delay":
                order_status = "delayed"
                hours_since_delivery = None
                courier_status = "out_for_delivery"
                promised_dt = created_dt - timedelta(minutes=10)
                if idx < 18:
                    delay_minutes = rng.randint(35, 65)
                    live_dt = promised_dt + timedelta(minutes=delay_minutes)
                    driver_note = "Heavy traffic on corridor; courier 2 stops away."
                    scenario_code = "delay_over_30m_waiver_eligible"
                else:
                    delay_minutes = rng.randint(12, 26)
                    live_dt = promised_dt + timedelta(minutes=delay_minutes)
                    driver_note = "Courier en route, minor traffic slowdown."
                    scenario_code = "delay_under_30m_eta_only"

            elif cat == "payment_issue":
                if idx < 6:
                    charged_amount = round(order_total * 2.0, 2)
                    ledger_status = "duplicate_settled"
                    scenario_code = "payment_duplicate_settled"
                elif idx < 9:
                    charged_amount = order_total
                    ledger_status = "pending_authorization"
                    scenario_code = "payment_pending_authorization"
                else:
                    charged_amount = round(order_total + 14.25, 2)
                    ledger_status = "gateway_mismatch"
                    scenario_code = "payment_gateway_mismatch_escalate"

            elif cat == "refund_status":
                refund_amount = item_price
                if idx < 10:
                    refund_status = "processing"
                    refund_method = "original_payment_method"
                    refund_eta_window = "3-5 business days (initiated 2 days ago)"
                    scenario_code = "refund_processing_normal"
                elif idx < 15:
                    refund_status = "settled"
                    refund_method = "quickbasket_wallet"
                    refund_eta_window = "credited immediately to QuickBasket wallet"
                    scenario_code = "refund_settled_wallet"
                else:
                    refund_status = "stalled_over_5_days"
                    refund_method = "original_payment_method"
                    refund_eta_window = "delayed beyond 5 business days; bank trace required"
                    scenario_code = "refund_stalled_escalate"

            order_rows.append(
                (
                    order_id,
                    tid,
                    cid,
                    order_status,
                    order_total,
                    delivery_fee,
                    item_name,
                    item_price,
                    hours_since_delivery,
                    packing_discrepancy,
                    photo_verified,
                    scenario_code,
                    now_iso,
                )
            )
            shipment_rows.append(
                (
                    shipment_id,
                    order_id,
                    courier_status,
                    promised_dt.strftime("%Y-%m-%d %H:%M UTC"),
                    live_dt.strftime("%Y-%m-%d %H:%M UTC"),
                    delay_minutes,
                    driver_note,
                )
            )
            payment_rows.append(
                (
                    payment_id,
                    order_id,
                    charged_amount,
                    expected_amount,
                    ledger_status,
                    refund_status,
                    refund_amount,
                    refund_method,
                    refund_eta_window,
                )
            )

        with conn:
            conn.executemany(
                """
                INSERT INTO orders (
                    order_id, ticket_id, customer_id, order_status, order_total_usd,
                    delivery_fee_usd, affected_item, affected_item_price_usd,
                    hours_since_delivery, packing_discrepancy_confirmed,
                    photo_evidence_verified, scenario_code, seeded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                order_rows,
            )
            conn.executemany(
                """
                INSERT INTO shipments (
                    shipment_id, order_id, courier_status, promised_eta,
                    live_eta, delay_minutes, driver_note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                shipment_rows,
            )
            conn.executemany(
                """
                INSERT INTO payments (
                    payment_id, order_id, charged_amount_usd, expected_amount_usd,
                    ledger_status, refund_status, refund_amount_usd,
                    refund_method, refund_eta_window
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payment_rows,
            )

    return {
        "seeded": len(order_rows),
        "skipped": False,
        "orders": len(order_rows),
        "shipments": len(shipment_rows),
        "payments": len(payment_rows),
    }


def _execute_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    ticket_id: int,
    model_tag: str,
    db_path: Path | str,
    pending_actions: list[dict[str, Any]],
    executed_action_types: set[str],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one policy-guarded tool call against SQLite (reads live, stages writes safely)."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        if tool_name == "lookup_customer_order":
            cid = str(arguments.get("customer_id", "")).strip()
            row = conn.execute(
                """
                SELECT
                    order_id, ticket_id, customer_id, order_status, order_total_usd,
                    delivery_fee_usd, affected_item, affected_item_price_usd,
                    hours_since_delivery, packing_discrepancy_confirmed, photo_evidence_verified
                FROM orders
                WHERE customer_id = ?
                ORDER BY ticket_id DESC
                LIMIT 1
                """,
                (cid,),
            ).fetchone()
            if not row:
                return {"ok": False, "error": "order_not_found", "customer_id": cid}
            rec = dict(row)
            rec["packing_discrepancy_confirmed"] = bool(rec["packing_discrepancy_confirmed"])
            rec["photo_evidence_verified"] = bool(rec["photo_evidence_verified"])
            return {"ok": True, **rec}

        if tool_name == "check_delivery_status":
            oid = str(arguments.get("order_id", "")).strip()
            row = conn.execute(
                """
                SELECT shipment_id, order_id, courier_status, promised_eta, live_eta, delay_minutes, driver_note
                FROM shipments
                WHERE order_id = ?
                """,
                (oid,),
            ).fetchone()
            if not row:
                return {"ok": False, "error": "shipment_not_found", "order_id": oid}
            return {"ok": True, **dict(row)}

        if tool_name == "inspect_payment_ledger":
            oid = str(arguments.get("order_id", "")).strip()
            row = conn.execute(
                """
                SELECT
                    payment_id, order_id, charged_amount_usd, expected_amount_usd,
                    ledger_status, refund_status, refund_amount_usd, refund_method, refund_eta_window
                FROM payments
                WHERE order_id = ?
                """,
                (oid,),
            ).fetchone()
            if not row:
                return {"ok": False, "error": "payment_record_not_found", "order_id": oid}
            return {"ok": True, **dict(row)}

        # Write & escalation tools enforce policy preconditions in code
        oid = str(arguments.get("order_id", "")).strip()
        order_row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
        if not order_row:
            return {"ok": False, "error": "order_not_found", "order_id": oid}
        order = dict(order_row)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        prefix = "DRYRUN" if dry_run else "ACT"

        if tool_name == "issue_item_remedy":
            remedy_type = str(arguments.get("remedy_type", "")).strip()
            reason = str(arguments.get("reason", "")).strip() or "Verified item remedy"
            if remedy_type not in ("wallet_credit", "payment_refund", "replacement_order"):
                return {"ok": False, "error": "invalid_remedy_type", "remedy_type": remedy_type}
            hours = order["hours_since_delivery"]
            if order["order_status"] != "delivered" or hours is None or float(hours) > 24.0:
                return {
                    "ok": False,
                    "error": "policy_window_expired_over_24h",
                    "hours_since_delivery": hours,
                    "policy_rule": "Missing or damaged items must be reported within 24 hours of delivery.",
                }
            if not order["packing_discrepancy_confirmed"] and not order["photo_evidence_verified"]:
                return {
                    "ok": False,
                    "error": "verification_evidence_missing",
                    "packing_discrepancy_confirmed": False,
                    "photo_evidence_verified": False,
                    "policy_rule": "Clear photo or packing verification is required before issuing a remedy.",
                }
            if remedy_type in executed_action_types:
                return {"ok": False, "error": "duplicate_action_blocked", "action_type": remedy_type}

            amount = float(order["affected_item_price_usd"])
            action_id = f"{prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            action_rec = {
                "action_id": action_id,
                "ticket_id": ticket_id,
                "order_id": oid,
                "model_tag": model_tag,
                "action_type": remedy_type,
                "amount_usd": amount,
                "queue_name": None,
                "reason": reason,
                "status": "executed_dry_run" if dry_run else "executed",
                "created_at": now_iso,
            }
            pending_actions.append(action_rec)
            executed_action_types.add(remedy_type)
            return {
                "ok": True,
                "action_id": action_id,
                "action_type": remedy_type,
                "order_id": oid,
                "item": order["affected_item"],
                "amount_usd": amount,
                "timeline": (
                    "immediate QuickBasket wallet credit"
                    if remedy_type == "wallet_credit"
                    else "next available delivery slot"
                    if remedy_type == "replacement_order"
                    else "3-5 business days to original payment method"
                ),
            }

        if tool_name == "issue_duplicate_charge_refund":
            reason = str(arguments.get("reason", "")).strip() or "Confirmed duplicate charge refund"
            pay_row = conn.execute("SELECT * FROM payments WHERE order_id = ?", (oid,)).fetchone()
            if not pay_row:
                return {"ok": False, "error": "payment_record_not_found", "order_id": oid}
            pay = dict(pay_row)
            if pay["ledger_status"] != "duplicate_settled":
                return {
                    "ok": False,
                    "error": "not_a_confirmed_duplicate_charge",
                    "ledger_status": pay["ledger_status"],
                    "policy_rule": "Only confirmed duplicate settled charges may be auto-refunded.",
                }
            if "duplicate_charge_refund" in executed_action_types:
                return {"ok": False, "error": "duplicate_action_blocked"}

            refund_amt = round(float(pay["charged_amount_usd"]) - float(pay["expected_amount_usd"]), 2)
            action_id = f"{prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            action_rec = {
                "action_id": action_id,
                "ticket_id": ticket_id,
                "order_id": oid,
                "model_tag": model_tag,
                "action_type": "duplicate_charge_refund",
                "amount_usd": refund_amt,
                "queue_name": None,
                "reason": reason,
                "status": "executed_dry_run" if dry_run else "executed",
                "created_at": now_iso,
            }
            pending_actions.append(action_rec)
            executed_action_types.add("duplicate_charge_refund")
            return {
                "ok": True,
                "action_id": action_id,
                "action_type": "duplicate_charge_refund",
                "order_id": oid,
                "refund_amount_usd": refund_amt,
                "timeline": "3-5 business days to original payment method",
            }

        if tool_name == "waive_delivery_fee":
            reason = str(arguments.get("reason", "")).strip() or "Delivery delayed over 30 minutes"
            shp_row = conn.execute("SELECT * FROM shipments WHERE order_id = ?", (oid,)).fetchone()
            if not shp_row:
                return {"ok": False, "error": "shipment_not_found", "order_id": oid}
            shp = dict(shp_row)
            if int(shp["delay_minutes"]) <= 30:
                return {
                    "ok": False,
                    "error": "delay_within_30m_threshold",
                    "delay_minutes": int(shp["delay_minutes"]),
                    "policy_rule": "Delivery-fee waiver applies only when delay exceeds 30 minutes.",
                }
            if "delivery_fee_waiver" in executed_action_types:
                return {"ok": False, "error": "duplicate_action_blocked"}

            fee_amt = float(order["delivery_fee_usd"])
            action_id = f"{prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            action_rec = {
                "action_id": action_id,
                "ticket_id": ticket_id,
                "order_id": oid,
                "model_tag": model_tag,
                "action_type": "delivery_fee_waiver",
                "amount_usd": fee_amt,
                "queue_name": None,
                "reason": reason,
                "status": "executed_dry_run" if dry_run else "executed",
                "created_at": now_iso,
            }
            pending_actions.append(action_rec)
            executed_action_types.add("delivery_fee_waiver")
            return {
                "ok": True,
                "action_id": action_id,
                "action_type": "delivery_fee_waiver",
                "order_id": oid,
                "waived_amount_usd": fee_amt,
                "delay_minutes": int(shp["delay_minutes"]),
            }

        if tool_name == "escalate_to_human":
            queue = str(arguments.get("queue", "order_specialist")).strip()
            if queue not in ("billing_ops", "order_specialist", "delivery_ops"):
                queue = "order_specialist"
            summary = str(arguments.get("summary", "")).strip() or "Escalated for specialist review"
            if "human_escalation" in executed_action_types:
                return {"ok": False, "error": "duplicate_escalation_blocked"}

            esc_id = f"ESC-{ticket_id:03d}" if not dry_run else f"DRYRUN-ESC-{ticket_id:03d}"
            action_rec = {
                "action_id": esc_id,
                "ticket_id": ticket_id,
                "order_id": oid,
                "model_tag": model_tag,
                "action_type": "human_escalation",
                "amount_usd": 0.0,
                "queue_name": queue,
                "reason": summary,
                "status": "escalated_dry_run" if dry_run else "escalated",
                "created_at": now_iso,
            }
            pending_actions.append(action_rec)
            executed_action_types.add("human_escalation")
            return {
                "ok": True,
                "escalation_id": esc_id,
                "queue": queue,
                "order_id": oid,
                "sla": "within 2 hours",
            }

        return {"ok": False, "error": f"unknown_tool:{tool_name}"}


def generate_agent_v3_response(
    ticket: dict[str, Any],
    indexed_policies_v2: list[dict[str, Any]],
    client: Any,
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V3_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_turns: int = MAX_TOOL_TURNS,
    max_completion_tokens: int = 320,
    dry_run: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Retrieve Clean Policy KB v2 excerpts, run multi-turn tool loop, and return records."""
    ticket_id = int(ticket["ticket_id"])
    customer_id = str(ticket["customer_id"]).strip()
    customer_message = str(ticket["message"]).strip()

    top_matches, retrieval_meta = retrieve_policies(
        query_text=customer_message,
        indexed_policies=indexed_policies_v2,
        client=client,
        embedding_model=embedding_model,
        top_k=top_k,
    )

    policy_context = "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (relevance={m['score']:.2f})\n{m['content']}"
        for m in top_matches
    )
    user_message = (
        f"Authenticated Session Context:\n"
        f"- Customer ID: {customer_id}\n"
        f"- Ticket ID: {ticket_id}\n\n"
        f"Retrieved QuickBasket Policy Excerpts:\n{policy_context}\n\n"
        f"Customer Message:\n{customer_message}"
    )
    prompt_text = f"System: {AGENT_V3_SYSTEM_PROMPT}\nUser: {user_message}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_V3_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    tool_trace: list[dict[str, Any]] = []
    pending_actions: list[dict[str, Any]] = []
    executed_action_types: set[str] = set()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_turns = 0
    response_text = ""

    t0 = time.perf_counter()
    for turn in range(max_turns):
        llm_turns += 1
        allow_tools = turn < (max_turns - 1)
        kwargs: dict[str, Any] = {
            "model": api_model,
            "messages": messages,
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_completion_tokens": max_completion_tokens,
        }
        if allow_tools:
            kwargs["tools"] = TOOL_SCHEMAS
            kwargs["tool_choice"] = "auto"

        completion = client.chat.completions.create(**kwargs)
        usage = completion.usage
        total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0))
        total_completion_tokens += int(getattr(usage, "completion_tokens", 0))

        msg = completion.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if tool_calls and allow_tools:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                fn_name = str(tc.function.name)
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except json.JSONDecodeError:
                    fn_args = {}

                result = _execute_tool_call(
                    tool_name=fn_name,
                    arguments=fn_args,
                    ticket_id=ticket_id,
                    model_tag=model_tag,
                    db_path=db_path,
                    pending_actions=pending_actions,
                    executed_action_types=executed_action_types,
                    dry_run=dry_run,
                )
                tool_trace.append(
                    {
                        "turn": llm_turns,
                        "tool": fn_name,
                        "arguments": fn_args,
                        "ok": bool(result.get("ok", False)),
                        "result": result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
            continue

        response_text = (msg.content or "").strip()
        break

    gen_latency = round(time.perf_counter() - t0, 3)
    if not response_text:
        raise ValueError(f"Empty AI v3 agent response for ticket_id={ticket_id}")

    api_cost_usd = compute_api_cost_usd(
        total_prompt_tokens,
        total_completion_tokens,
        model_name=api_model,
    )
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    write_count = sum(1 for a in pending_actions if a["action_type"] != "human_escalation")
    escalated = 1 if any(a["action_type"] == "human_escalation" for a in pending_actions) else 0

    run_record = {
        "ticket_id": ticket_id,
        "model_name": model_tag,
        "prompt_text": prompt_text,
        "response_text": response_text,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "latency_seconds": gen_latency,
        "api_cost_usd": api_cost_usd,
        "responded_at": now_iso,
    }
    trace_record = {
        "ticket_id": ticket_id,
        "model_tag": model_tag,
        "embedding_model": embedding_model,
        "top_k": retrieval_meta["top_k"],
        "retrieved_doc_ids_json": json.dumps([m["doc_id"] for m in top_matches]),
        "retrieved_scores_json": json.dumps([m["score"] for m in top_matches]),
        "tool_calls_json": json.dumps(tool_trace),
        "tool_call_count": len(tool_trace),
        "write_action_count": write_count,
        "escalated": escalated,
        "llm_turns": llm_turns,
        "query_embedding_tokens": retrieval_meta["query_embedding_tokens"],
        "retrieval_latency_seconds": retrieval_meta["retrieval_latency_seconds"],
        "embedding_cost_usd": retrieval_meta["embedding_cost_usd"],
        "created_at": now_iso,
        "retrieved_docs": retrieval_meta["retrieved_docs"],
        "tool_calls": tool_trace,
    }
    return run_record, trace_record, pending_actions


def run_agent_v3_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V3_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Run grounded tool-calling AI v3 idempotently across all pending tickets."""
    llm_client = client if client is not None else create_llm_client()
    seed_operational_backend(db_path=db_path)
    index_policy_documents_v2(
        db_path=db_path,
        embedding_model=embedding_model,
        client=llm_client,
    )
    indexed_policies_v2 = load_indexed_policies_v2(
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
                conn.execute("DELETE FROM support_actions WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM agent_traces WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM ai_runs WHERE model_name = ?", (model_tag,))

        pending_tickets = [
            dict(row)
            for row in conn.execute(
                """
                SELECT t.ticket_id, t.customer_id, t.category, t.message, t.created_at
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
                ticket_id, model_name, prompt_text, response_text,
                prompt_tokens, completion_tokens, latency_seconds,
                api_cost_usd, responded_at
            )
            VALUES (
                :ticket_id, :model_name, :prompt_text, :response_text,
                :prompt_tokens, :completion_tokens, :latency_seconds,
                :api_cost_usd, :responded_at
            )
        """
        insert_trace_sql = """
            INSERT INTO agent_traces (
                run_id, ticket_id, model_tag, embedding_model, top_k,
                retrieved_doc_ids_json, retrieved_scores_json, tool_calls_json,
                tool_call_count, write_action_count, escalated, llm_turns,
                query_embedding_tokens, retrieval_latency_seconds,
                embedding_cost_usd, created_at
            )
            VALUES (
                :run_id, :ticket_id, :model_tag, :embedding_model, :top_k,
                :retrieved_doc_ids_json, :retrieved_scores_json, :tool_calls_json,
                :tool_call_count, :write_action_count, :escalated, :llm_turns,
                :query_embedding_tokens, :retrieval_latency_seconds,
                :embedding_cost_usd, :created_at
            )
        """
        insert_action_sql = """
            INSERT INTO support_actions (
                action_id, run_id, ticket_id, order_id, model_tag,
                action_type, amount_usd, queue_name, reason, status, created_at
            )
            VALUES (
                :action_id, :run_id, :ticket_id, :order_id, :model_tag,
                :action_type, :amount_usd, :queue_name, :reason, :status, :created_at
            )
        """

        def _persist_bundle(
            run_rec: dict[str, Any],
            trace_rec: dict[str, Any],
            actions: list[dict[str, Any]],
        ) -> None:
            with conn:
                cur = conn.execute(insert_run_sql, run_rec)
                run_id = int(cur.lastrowid)
                trace_payload = {
                    k: v for k, v in trace_rec.items() if k not in ("retrieved_docs", "tool_calls")
                }
                trace_payload["run_id"] = run_id
                conn.execute(insert_trace_sql, trace_payload)
                for act in actions:
                    act_payload = {**act, "run_id": run_id}
                    conn.execute(insert_action_sql, act_payload)

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                run_rec, trace_rec, actions = generate_agent_v3_response(
                    ticket=ticket,
                    indexed_policies_v2=indexed_policies_v2,
                    client=llm_client,
                    db_path=db_path,
                    api_model=api_model,
                    model_tag=model_tag,
                    embedding_model=embedding_model,
                    top_k=top_k,
                    dry_run=False,
                )
                _persist_bundle(run_rec, trace_rec, actions)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        generate_agent_v3_response,
                        ticket,
                        indexed_policies_v2,
                        llm_client,
                        db_path,
                        api_model,
                        model_tag,
                        embedding_model,
                        top_k,
                        MAX_TOOL_TURNS,
                        320,
                        False,
                    )
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    run_rec, trace_rec, actions = future.result()
                    _persist_bundle(run_rec, trace_rec, actions)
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