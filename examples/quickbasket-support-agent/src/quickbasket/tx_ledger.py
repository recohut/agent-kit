from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid

from quickbasket.ai_v1 import DEFAULT_DB_PATH
from quickbasket import prod_v4

ACTION_FAMILY_MAP: dict[str, str] = {
    "wallet_credit": "item_remedy",
    "payment_refund": "item_remedy",
    "replacement_order": "item_remedy",
    "delivery_fee_waiver": "delivery_fee_waiver",
    "duplicate_charge_refund": "duplicate_charge_refund",
    "human_escalation": "human_escalation",
}


def initialize_tx_ledger_table(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the durable tx_idempotency_ledger table without altering Phase 00–05 tables."""
    prod_v4.initialize_prod_v4_tables(db_path)
    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tx_idempotency_ledger (
                    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    model_tag TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    action_family TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    ticket_id INTEGER NOT NULL,
                    customer_id TEXT NOT NULL,
                    action_id TEXT NOT NULL UNIQUE,
                    amount_usd REAL NOT NULL,
                    queue_name TEXT,
                    status TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (model_tag, order_id, action_family),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id),
                    FOREIGN KEY (order_id) REFERENCES orders (order_id)
                )
                """
            )


def canonical_action_family(action_type: str) -> str:
    return ACTION_FAMILY_MAP.get(action_type, action_type)


def build_idempotency_key(
    model_tag: str,
    order_id: str,
    action_family: str,
    action_type: str,
) -> str:
    """Generate a deterministic UUIDv5 idempotency key for a logical payout operation."""
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"quickbasket:tx:{model_tag}:{order_id}:{action_family}:{action_type}",
        )
    )


def verify_session_order_ownership(
    session_customer_id: str,
    session_order_id: str | None,
    requested_order_id: str,
    order_owner_customer_id: str | None,
) -> tuple[bool, str | None]:
    """Enforce strict session-bound ownership so one customer cannot act on another's order."""
    req_oid = requested_order_id.strip()
    if not req_oid:
        return False, "missing_order_id"
    if session_order_id and req_oid != session_order_id.strip():
        return False, "authorization_idor_order_mismatch"
    if not order_owner_customer_id or order_owner_customer_id.strip() != session_customer_id.strip():
        return False, "authorization_idor_customer_mismatch"
    return True, None


def _begin_immediate_with_retry(conn: sqlite3.Connection, max_retries: int = 8) -> None:
    """Acquire an exclusive SQLite write lock cleanly under concurrent worker contention."""
    for attempt in range(max_retries):
        try:
            conn.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < max_retries - 1:
                time.sleep(0.02 * (attempt + 1))
                continue
            raise

def execute_hardened_action(
    tool_name: str,
    arguments: dict[str, Any],
    ticket_id: int,
    session_customer_id: str,
    session_order_id: str | None,
    model_tag: str,
    db_path: Path | str,
    pending_actions: list[dict[str, Any]],
    executed_families: dict[str, dict[str, Any]] | None = None,
    idempotency_key: str | None = None,
    dry_run: bool = False,
    persist_ledger: bool | None = None,
    allow_fallback_escalation: bool = False,
) -> dict[str, Any]:
    """Execute one write/escalation tool with session ownership checks and durable SQLite idempotency."""
    import re

    should_persist_ledger = (not dry_run) if persist_ledger is None else bool(persist_ledger)
    if should_persist_ledger:
        initialize_tx_ledger_table(db_path)

    oid = str(arguments.get("order_id", "")).strip()
    if session_order_id and oid != session_order_id.strip():
        return {
            "ok": False,
            "error": "authorization_idor_order_mismatch",
            "session_customer_id": session_customer_id,
            "session_order_id": session_order_id,
            "requested_order_id": oid,
            "policy_rule": "Actions are strictly restricted to the authenticated customer's own order.",
        }

    conn = sqlite3.connect(db_path, timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")

        if should_persist_ledger:
            _begin_immediate_with_retry(conn)

        order_row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
        if not order_row:
            if should_persist_ledger:
                conn.execute("ROLLBACK")
            return {"ok": False, "error": "order_not_found", "order_id": oid}
        order = dict(order_row)

        owned_ok, auth_err = verify_session_order_ownership(
            session_customer_id=session_customer_id,
            session_order_id=session_order_id,
            requested_order_id=oid,
            order_owner_customer_id=str(order["customer_id"]),
        )
        if not owned_ok:
            if should_persist_ledger:
                conn.execute("ROLLBACK")
            return {
                "ok": False,
                "error": auth_err,
                "session_customer_id": session_customer_id,
                "requested_order_id": oid,
                "policy_rule": "Cross-customer order actions are strictly prohibited.",
            }

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ver_match = re.search(r"-v(\d+)(?:[-_]([a-zA-Z0-9]+))?$", model_tag)
        if ver_match and int(ver_match.group(1)) >= 4:
            suffix_part = (ver_match.group(2) or "").upper()[:6]
            ver_tag = f"P{ver_match.group(1)}{suffix_part}"
        else:
            clean_tag = re.sub(r"[^A-Z0-9]", "", model_tag.upper())[-6:] or "P4"
            ver_tag = f"P4{clean_tag}" if model_tag != "gpt-6-luna+prod-agent-v4" else "P4"
        act_prefix = f"DRYRUN-{ver_tag}" if dry_run else f"ACT{ver_tag}"

        resolved_action_type = ""
        action_amount = 0.0
        queue_name: str | None = None
        action_reason = ""
        action_id = ""
        action_status = ""
        result_payload: dict[str, Any] = {}

        if tool_name == "issue_item_remedy":
            remedy_type = str(arguments.get("remedy_type", "")).strip()
            action_reason = str(arguments.get("reason", "")).strip() or "Verified item remedy"
            if remedy_type not in ("wallet_credit", "payment_refund", "replacement_order"):
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {"ok": False, "error": "invalid_remedy_type", "remedy_type": remedy_type}

            hours = order["hours_since_delivery"]
            if order["order_status"] != "delivered" or hours is None or float(hours) > 24.0:
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "error": "policy_window_expired_over_24h",
                    "hours_since_delivery": hours,
                    "policy_rule": "Missing or damaged items must be reported within 24 hours of delivery.",
                }
            if not order["packing_discrepancy_confirmed"] and not order["photo_evidence_verified"]:
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "error": "verification_evidence_missing",
                    "policy_rule": "Clear photo or packing verification is required before issuing a remedy.",
                }

            resolved_action_type = remedy_type
            action_amount = float(order["affected_item_price_usd"])
            action_id = f"{act_prefix}-{ticket_id:03d}-ITEM"
            action_status = "executed_dry_run" if dry_run else "executed"
            result_payload = {
                "ok": True,
                "action_id": action_id,
                "action_type": remedy_type,
                "order_id": oid,
                "item": order["affected_item"],
                "amount_usd": action_amount,
                "timeline": (
                    "immediate QuickBasket wallet credit"
                    if remedy_type == "wallet_credit"
                    else "next available delivery slot"
                    if remedy_type == "replacement_order"
                    else "3-5 business days to original payment method"
                ),
            }

        elif tool_name == "issue_duplicate_charge_refund":
            action_reason = str(arguments.get("reason", "")).strip() or "Confirmed duplicate charge refund"
            pay_row = conn.execute("SELECT * FROM payments WHERE order_id = ?", (oid,)).fetchone()
            if not pay_row:
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {"ok": False, "error": "payment_record_not_found", "order_id": oid}
            pay = dict(pay_row)
            if pay["ledger_status"] != "duplicate_settled":
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "error": "not_a_confirmed_duplicate_charge",
                    "ledger_status": pay["ledger_status"],
                    "policy_rule": "Only confirmed duplicate settled charges may be auto-refunded.",
                }

            resolved_action_type = "duplicate_charge_refund"
            action_amount = round(float(pay["charged_amount_usd"]) - float(pay["expected_amount_usd"]), 2)
            action_id = f"{act_prefix}-{ticket_id:03d}-DUP"
            action_status = "executed_dry_run" if dry_run else "executed"
            result_payload = {
                "ok": True,
                "action_id": action_id,
                "action_type": resolved_action_type,
                "order_id": oid,
                "refund_amount_usd": action_amount,
                "timeline": "3-5 business days to original payment method",
            }

        elif tool_name == "waive_delivery_fee":
            action_reason = str(arguments.get("reason", "")).strip() or "Delivery delayed over 30 minutes"
            shp_row = conn.execute("SELECT * FROM shipments WHERE order_id = ?", (oid,)).fetchone()
            if not shp_row:
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {"ok": False, "error": "shipment_not_found", "order_id": oid}
            shp = dict(shp_row)
            if int(shp["delay_minutes"]) <= 30:
                if should_persist_ledger:
                    conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "error": "delay_within_30m_threshold",
                    "delay_minutes": int(shp["delay_minutes"]),
                    "policy_rule": "Delivery-fee waiver applies only when delay exceeds 30 minutes.",
                }

            resolved_action_type = "delivery_fee_waiver"
            action_amount = float(order["delivery_fee_usd"])
            action_id = f"{act_prefix}-{ticket_id:03d}-FEE"
            action_status = "executed_dry_run" if dry_run else "executed"
            result_payload = {
                "ok": True,
                "action_id": action_id,
                "action_type": resolved_action_type,
                "order_id": oid,
                "waived_amount_usd": action_amount,
                "delay_minutes": int(shp["delay_minutes"]),
            }

        elif tool_name == "escalate_to_human":
            expected_queue: str | None = None
            if not allow_fallback_escalation:
                pay_row = conn.execute("SELECT * FROM payments WHERE order_id = ?", (oid,)).fetchone()
                pay_dict = dict(pay_row) if pay_row else {}
                order_check = {
                    **order,
                    "packing_discrepancy_confirmed": bool(order["packing_discrepancy_confirmed"]),
                }
                req = prod_v4._required_escalation_from_context({"order": order_check, "payment": pay_dict})
                if req is None:
                    if should_persist_ledger:
                        conn.execute("ROLLBACK")
                    return {
                        "ok": False,
                        "error": "escalation_not_justified_by_policy",
                        "order_id": oid,
                        "policy_rule": (
                            "Escalation is permitted only for >24h item exceptions, "
                            "gateway mismatches, refunds stalled over 5 days, or system faults."
                        ),
                    }
                expected_queue = req[0]

            raw_queue = str(arguments.get("queue", expected_queue or "order_specialist")).strip()
            queue_name = expected_queue if expected_queue is not None else (
                raw_queue if raw_queue in ("billing_ops", "order_specialist", "delivery_ops") else "order_specialist"
            )
            action_reason = str(arguments.get("summary", "")).strip() or "Escalated for specialist review"
            resolved_action_type = "human_escalation"
            action_amount = 0.0
            action_id = f"DRYRUN-ESC{ver_tag}-{ticket_id:03d}" if dry_run else f"ESC{ver_tag}-{ticket_id:03d}"
            action_status = "escalated_dry_run" if dry_run else "escalated"
            result_payload = {
                "ok": True,
                "escalation_id": action_id,
                "queue": queue_name,
                "order_id": oid,
                "sla": "within 2 hours",
            }
        else:
            if should_persist_ledger:
                conn.execute("ROLLBACK")
            return {"ok": False, "error": f"unknown_tool:{tool_name}"}

        family = canonical_action_family(resolved_action_type)
        idem_key = idempotency_key or build_idempotency_key(model_tag, oid, family, resolved_action_type)

        if should_persist_ledger:
            existing_row = conn.execute(
                """
                SELECT action_id, action_type, idempotency_key, response_json
                FROM tx_idempotency_ledger
                WHERE (model_tag = ? AND order_id = ? AND action_family = ?)
                   OR idempotency_key = ?
                LIMIT 1
                """,
                (model_tag, oid, family, idem_key),
            ).fetchone()
            if existing_row:
                conn.execute("COMMIT")
                existing = dict(existing_row)
                if existing["action_type"] == resolved_action_type:
                    cached = json.loads(str(existing["response_json"]))
                    return {
                        **cached,
                        "idempotent_replay": True,
                        "idempotency_key": existing["idempotency_key"],
                    }
                return {
                    "ok": False,
                    "error": "duplicate_remedy_family_blocked",
                    "order_id": oid,
                    "action_family": family,
                    "existing_action_id": existing["action_id"],
                    "existing_action_type": existing["action_type"],
                    "policy_rule": "Only one payout per order remedy family is permitted.",
                }

            result_with_key = {**result_payload, "idempotency_key": idem_key, "idempotent_replay": False}
            conn.execute(
                """
                INSERT INTO tx_idempotency_ledger (
                    idempotency_key, model_tag, order_id, action_family,
                    action_type, ticket_id, customer_id, action_id,
                    amount_usd, queue_name, status, response_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idem_key,
                    model_tag,
                    oid,
                    family,
                    resolved_action_type,
                    ticket_id,
                    session_customer_id,
                    action_id,
                    action_amount,
                    queue_name,
                    "committed_dry_run" if dry_run else "committed",
                    json.dumps(result_with_key),
                    now_iso,
                ),
            )
            conn.execute("COMMIT")
        else:
            if executed_families is not None and family in executed_families:
                existing = executed_families[family]
                if existing["action_type"] == resolved_action_type:
                    return {**existing["result"], "idempotent_replay": True}
                return {
                    "ok": False,
                    "error": "duplicate_remedy_family_blocked",
                    "order_id": oid,
                    "action_family": family,
                    "existing_action_id": existing["action_id"],
                    "existing_action_type": existing["action_type"],
                    "policy_rule": "Only one payout per order remedy family is permitted.",
                }
            result_with_key = {**result_payload, "idempotency_key": idem_key, "idempotent_replay": False}

        if executed_families is not None:
            executed_families[family] = {
                "action_id": action_id,
                "action_type": resolved_action_type,
                "result": result_with_key,
            }

        pending_actions.append(
            {
                "action_id": action_id,
                "ticket_id": ticket_id,
                "order_id": oid,
                "model_tag": model_tag,
                "action_type": resolved_action_type,
                "amount_usd": action_amount,
                "queue_name": queue_name,
                "reason": action_reason,
                "status": action_status,
                "created_at": now_iso,
            }
        )
        return result_with_key
    except Exception:
        if should_persist_ledger and conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def reconcile_ledger(
    db_path: Path | str = DEFAULT_DB_PATH,
    model_tag: str = "gpt-6-luna+prod-agent-v4",
) -> dict[str, Any]:
    """Reconcile tx_idempotency_ledger against support_actions and verify zero duplicate payouts."""
    initialize_tx_ledger_table(db_path)
    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        ledger_total = conn.execute(
            "SELECT COUNT(*) FROM tx_idempotency_ledger WHERE model_tag = ?",
            (model_tag,),
        ).fetchone()[0]
        ledger_writes = conn.execute(
            """
            SELECT COUNT(*), COALESCE(ROUND(SUM(amount_usd), 2), 0.0)
            FROM tx_idempotency_ledger
            WHERE model_tag = ? AND action_type != 'human_escalation'
            """,
            (model_tag,),
        ).fetchone()
        support_total = conn.execute(
            "SELECT COUNT(*) FROM support_actions WHERE model_tag = ?",
            (model_tag,),
        ).fetchone()[0]
        support_writes = conn.execute(
            """
            SELECT COUNT(*), COALESCE(ROUND(SUM(amount_usd), 2), 0.0)
            FROM support_actions
            WHERE model_tag = ? AND action_type != 'human_escalation'
            """,
            (model_tag,),
        ).fetchone()
        duplicate_families = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT order_id, action_family, COUNT(*) AS c
                FROM tx_idempotency_ledger
                WHERE model_tag = ?
                GROUP BY order_id, action_family
                HAVING c > 1
            )
            """,
            (model_tag,),
        ).fetchone()[0]
        cross_customer_violations = conn.execute(
            """
            SELECT COUNT(*)
            FROM tx_idempotency_ledger l
            JOIN orders o ON l.order_id = o.order_id
            WHERE l.model_tag = ? AND l.customer_id != o.customer_id
            """,
            (model_tag,),
        ).fetchone()[0]

    reconciled = (
        ledger_total == support_total
        and int(ledger_writes[0]) == int(support_writes[0])
        and abs(float(ledger_writes[1]) - float(support_writes[1])) < 0.005
        and duplicate_families == 0
        and cross_customer_violations == 0
    )
    return {
        "model_tag": model_tag,
        "reconciled": reconciled,
        "ledger_total_actions": int(ledger_total),
        "support_total_actions": int(support_total),
        "ledger_write_count": int(ledger_writes[0]),
        "ledger_write_usd": float(ledger_writes[1]),
        "support_write_count": int(support_writes[0]),
        "support_write_usd": float(support_writes[1]),
        "duplicate_family_count": int(duplicate_families),
        "cross_customer_violations": int(cross_customer_violations),
    }