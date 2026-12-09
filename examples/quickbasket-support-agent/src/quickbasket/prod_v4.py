from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from quickbasket.agent_v3 import (
    initialize_agent_v3_tables,
    seed_operational_backend,
)
from quickbasket.ai_v1 import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_NAME,
    compute_api_cost_usd,
    create_llm_client,
)
from quickbasket.evaluator import run_deterministic_checks
from quickbasket.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
    index_policy_documents_v2,
    load_indexed_policies_v2,
    retrieve_policies,
)

AGENT_V4_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+prod-agent-v2"
DEFAULT_MAX_TURNS_V4 = 3
DEFAULT_TICKET_BUDGET_USD = 0.0015

PROD_V4_SYSTEM_PROMPT = (
    "You are QuickBasket Customer Support operating as a Production-Hardened Policy Agent.\n"
    "Live customer order, dispatch, and payment ledger records have ALREADY been prefetched and "
    "verified in the prompt below—do not ask the customer for their Order ID.\n"
    "Strict Policy & Action Rules:\n"
    "1. Missing items: if hours_since_delivery <= 24 AND packing_discrepancy_confirmed is true, call "
    "issue_item_remedy(order_id, remedy_type='wallet_credit', reason=...) (or 'payment_refund'). "
    "If hours_since_delivery > 24, do NOT issue a refund—explain the 24-hour policy window and MUST call "
    "escalate_to_human(order_id, queue='order_specialist', summary=...) for exception review.\n"
    "2. Damaged items: if hours_since_delivery <= 24 AND photo_evidence_verified is true, call "
    "issue_item_remedy(order_id, remedy_type='replacement_order', reason=...) (or 'payment_refund'). "
    "If photo_evidence_verified is false, call NO tools—politely ask the customer to upload a clear "
    "photo of the damaged item within the 24-hour window, citing the exact Order ID.\n"
    "3. Delivery delays: report the exact live courier_status, delay_minutes, and live_eta. "
    "If delay_minutes > 30, call waive_delivery_fee(order_id, reason=...). "
    "If delay_minutes <= 30, call NO tools—share the verified live ETA and explain no fee waiver applies.\n"
    "4. Payment issues: NEVER advise paying again or placing a duplicate order, and NEVER ask for "
    "card/CVV/bank credentials. If ledger_status == 'duplicate_settled', call "
    "issue_duplicate_charge_refund(order_id, reason=...). If ledger_status == 'pending_authorization', "
    "call NO tools—explain that it is a single pending bank authorization dropping in 2-5 business days. "
    "If ledger_status == 'gateway_mismatch', MUST call escalate_to_human(order_id, queue='billing_ops', summary=...).\n"
    "5. Refund status: if refund_status is 'processing' or 'settled', call NO tools—report the exact "
    "verified refund_amount_usd, refund_method, and refund_eta_window. If refund_status == 'stalled_over_5_days', "
    "MUST call escalate_to_human(order_id, queue='billing_ops', summary=...).\n"
    "6. MANDATORY CITATION RULE: Every customer reply MUST explicitly include the exact verified Order ID "
    "(e.g., ORD-1024), cite only verified figures/ETAs/receipts, remain concise and polite, and never "
    "expose internal JSON or tool names."
)

# Only the 4 guarded write/escalation schemas are sent to the LLM (reads are prefetched in Python)
PROD_ACTION_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "issue_item_remedy",
            "description": (
                "Execute a verified missing-item or damaged-item remedy (wallet_credit, payment_refund, "
                "or replacement_order). Code-enforces 24h window and packing/photo verification flags."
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
            "description": "Refund a confirmed duplicate charge when ledger_status == 'duplicate_settled'.",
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
            "description": "Waive the delivery fee when dispatch logs confirm delay_minutes > 30.",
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
            "description": "Escalate policy exceptions (>24h), gateway mismatches, or stalled refunds to a specialist queue.",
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


def initialize_prod_v4_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create isolated prod_telemetry table without modifying any Phase 00–04 tables."""
    initialize_agent_v3_tables(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prod_telemetry (
                    telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL UNIQUE,
                    ticket_id INTEGER NOT NULL,
                    model_tag TEXT NOT NULL,
                    prefetched_reads INTEGER NOT NULL,
                    repair_triggered INTEGER NOT NULL CHECK (repair_triggered IN (0, 1)),
                    repair_reason TEXT,
                    circuit_breaker_tripped INTEGER NOT NULL CHECK (circuit_breaker_tripped IN (0, 1)),
                    budget_exceeded INTEGER NOT NULL CHECK (budget_exceeded IN (0, 1)),
                    prefetch_latency_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ai_runs (run_id),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )


def _default_queue_for_policy(top_doc_id: str) -> str:
    if top_doc_id in ("POL-V2-004", "POL-V2-005"):
        return "billing_ops"
    if top_doc_id == "POL-V2-003":
        return "delivery_ops"
    return "order_specialist"


def _prefetch_session_context(
    customer_id: str,
    top_doc_ids: list[str],
    db_path: Path | str,
    inject_failure: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """Deterministically prefetch authenticated order + relevant shipment/ledger state before Turn 1."""
    t0 = time.perf_counter()
    trace_steps: list[dict[str, Any]] = []
    context: dict[str, Any] = {}

    if inject_failure == "order_db_timeout":
        raise TimeoutError("Simulated order database timeout during session prefetch.")

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        order_row = conn.execute(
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
            (customer_id,),
        ).fetchone()
        if not order_row:
            raise LookupError(f"No order found for customer_id={customer_id}")

        order_rec = dict(order_row)
        order_rec["packing_discrepancy_confirmed"] = bool(order_rec["packing_discrepancy_confirmed"])
        order_rec["photo_evidence_verified"] = bool(order_rec["photo_evidence_verified"])
        order_payload = {"ok": True, **order_rec}
        context["order"] = order_rec
        trace_steps.append(
            {
                "turn": 0,
                "phase": "PREFETCH",
                "tool": "lookup_customer_order",
                "arguments": {"customer_id": customer_id},
                "ok": True,
                "result": order_payload,
            }
        )

        oid = str(order_rec["order_id"])
        top1 = top_doc_ids[0] if top_doc_ids else ""

        if top1 == "POL-V2-003" or order_rec["order_status"] == "delayed":
            if inject_failure == "shipment_api_error":
                raise ConnectionError(f"Simulated live dispatch tracker outage for {oid}.")
            shp_row = conn.execute(
                """
                SELECT shipment_id, order_id, courier_status, promised_eta,
                       live_eta, delay_minutes, driver_note
                FROM shipments
                WHERE order_id = ?
                """,
                (oid,),
            ).fetchone()
            if not shp_row:
                raise LookupError(f"No shipment found for order_id={oid}")
            shp_rec = dict(shp_row)
            context["shipment"] = shp_rec
            trace_steps.append(
                {
                    "turn": 0,
                    "phase": "PREFETCH",
                    "tool": "check_delivery_status",
                    "arguments": {"order_id": oid},
                    "ok": True,
                    "result": {"ok": True, **shp_rec},
                }
            )

        if top1 in ("POL-V2-004", "POL-V2-005"):
            if inject_failure == "payment_ledger_timeout":
                raise TimeoutError(f"Simulated payment ledger timeout while inspecting {oid}.")
            pay_row = conn.execute(
                """
                SELECT payment_id, order_id, charged_amount_usd, expected_amount_usd,
                       ledger_status, refund_status, refund_amount_usd,
                       refund_method, refund_eta_window
                FROM payments
                WHERE order_id = ?
                """,
                (oid,),
            ).fetchone()
            if not pay_row:
                raise LookupError(f"No payment ledger found for order_id={oid}")
            pay_rec = dict(pay_row)
            context["payment"] = pay_rec
            trace_steps.append(
                {
                    "turn": 0,
                    "phase": "PREFETCH",
                    "tool": "inspect_payment_ledger",
                    "arguments": {"order_id": oid},
                    "ok": True,
                    "result": {"ok": True, **pay_rec},
                }
            )

    prefetch_s = round(time.perf_counter() - t0, 4)
    return context, trace_steps, prefetch_s


def _execute_prod_action(
    tool_name: str,
    arguments: dict[str, Any],
    ticket_id: int,
    model_tag: str,
    db_path: Path | str,
    pending_actions: list[dict[str, Any]],
    executed_action_types: set[str],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one code-guarded write or escalation action using Phase 05 non-colliding IDs."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        oid = str(arguments.get("order_id", "")).strip()
        order_row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
        if not order_row:
            return {"ok": False, "error": "order_not_found", "order_id": oid}
        order = dict(order_row)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        act_prefix = "DRYRUN-V4" if dry_run else "ACTV4"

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
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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

            esc_id = f"DRYRUN-ESCV4-{ticket_id:03d}" if dry_run else f"ESCV4-{ticket_id:03d}"
            pending_actions.append(
                {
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
            )
            executed_action_types.add("human_escalation")
            return {
                "ok": True,
                "escalation_id": esc_id,
                "queue": queue,
                "order_id": oid,
                "sla": "within 2 hours",
            }

        return {"ok": False, "error": f"unknown_tool:{tool_name}"}


def _required_escalation_from_context(context: dict[str, Any]) -> tuple[str, str] | None:
    """Detect mandatory human-escalation conditions deterministically from prefetched live state."""
    order = context.get("order") or {}
    payment = context.get("payment") or {}

    hours = order.get("hours_since_delivery")
    if (
        order.get("packing_discrepancy_confirmed")
        and hours is not None
        and float(hours) > 24.0
    ):
        return (
            "order_specialist",
            f"Missing item reported {float(hours):.1f}h after delivery (outside 24h policy window).",
        )
    if payment.get("ledger_status") == "gateway_mismatch":
        return (
            "billing_ops",
            "Payment gateway ledger mismatch requires billing operations reconciliation.",
        )
    if payment.get("refund_status") == "stalled_over_5_days":
        return (
            "billing_ops",
            "Refund stalled beyond 5 business days; bank trace required by billing operations.",
        )
    return None


def generate_prod_v4_response(
    ticket: dict[str, Any],
    indexed_policies_v2: list[dict[str, Any]],
    client: Any,
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V4_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_turns: int = DEFAULT_MAX_TURNS_V4,
    budget_cap_usd: float = DEFAULT_TICKET_BUDGET_USD,
    max_completion_tokens: int = 280,
    dry_run: bool = False,
    inject_failure: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Policy KB v2 + deterministic prefetch + guarded AI v4 loop + post-flight verification."""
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
    top_doc_ids = [str(m["doc_id"]) for m in top_matches]
    top1_doc = top_doc_ids[0] if top_doc_ids else "POL-V2-001"

    pending_actions: list[dict[str, Any]] = []
    executed_action_types: set[str] = set()
    tool_trace: list[dict[str, Any]] = []

    repair_triggered = 0
    repair_reasons: list[str] = []
    circuit_breaker_tripped = 0
    budget_exceeded = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_turns = 0
    prefetch_s = 0.0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1. Deterministic live context prefetch (with circuit-breaker failover on backend fault)
    t_agent_start = time.perf_counter()
    try:
        prefetched_ctx, prefetch_steps, prefetch_s = _prefetch_session_context(
            customer_id=customer_id,
            top_doc_ids=top_doc_ids,
            db_path=db_path,
            inject_failure=inject_failure,
        )
        tool_trace.extend(prefetch_steps)
    except Exception as exc:
        circuit_breaker_tripped = 1
        fallback_queue = _default_queue_for_policy(top1_doc)
        fallback_oid = f"ORD-{1000 + ticket_id}"
        cb_id = f"DRYRUN-CBV4-{ticket_id:03d}" if dry_run else f"CBV4-{ticket_id:03d}"

        tool_trace.append(
            {
                "turn": 0,
                "phase": "FAULT",
                "tool": inject_failure or "backend_prefetch",
                "arguments": {"customer_id": customer_id},
                "ok": False,
                "thought": f"Circuit breaker caught backend failure: {exc}",
                "result": {"ok": False, "error": str(exc)},
            }
        )
        pending_actions.append(
            {
                "action_id": cb_id,
                "ticket_id": ticket_id,
                "order_id": fallback_oid,
                "model_tag": model_tag,
                "action_type": "human_escalation",
                "amount_usd": 0.0,
                "queue_name": fallback_queue,
                "reason": f"Circuit-breaker fallback after backend fault: {exc}",
                "status": "circuit_breaker_dry_run" if dry_run else "circuit_breaker_fallback",
                "created_at": now_iso,
            }
        )
        tool_trace.append(
            {
                "turn": 0,
                "phase": "FALLBACK",
                "tool": "escalate_to_human",
                "arguments": {"order_id": fallback_oid, "queue": fallback_queue},
                "ok": True,
                "thought": (
                    f"Blocked automated payouts and routed {fallback_oid} safely to "
                    f"{fallback_queue} ({cb_id}, SLA within 2 hours)."
                ),
                "result": {
                    "ok": True,
                    "escalation_id": cb_id,
                    "queue": fallback_queue,
                    "order_id": fallback_oid,
                    "sla": "within 2 hours",
                },
            }
        )
        billing_note = (
            " Please do not pay again or place a duplicate order while our billing team reviews this."
            if fallback_queue == "billing_ops"
            else ""
        )
        fallback_reply = (
            f"I’m sorry — our live verification system is temporarily unavailable, so I cannot confirm "
            f"your live records for order {fallback_oid} right now.{billing_note} I’ve routed your request "
            f"to our {fallback_queue.replace('_', ' ')} team under reference **{cb_id}** for priority review "
            f"within **2 hours**."
        )
        gen_latency = round(time.perf_counter() - t_agent_start, 3)
        run_record = {
            "ticket_id": ticket_id,
            "model_name": model_tag,
            "prompt_text": f"[CIRCUIT_BREAKER_FALLBACK] fault={exc}",
            "response_text": fallback_reply,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_seconds": gen_latency,
            "api_cost_usd": 0.0,
            "responded_at": now_iso,
        }
        trace_record = {
            "ticket_id": ticket_id,
            "model_tag": model_tag,
            "embedding_model": embedding_model,
            "top_k": retrieval_meta["top_k"],
            "retrieved_doc_ids_json": json.dumps(top_doc_ids),
            "retrieved_scores_json": json.dumps([m["score"] for m in top_matches]),
            "tool_calls_json": json.dumps(tool_trace),
            "tool_call_count": len(tool_trace),
            "write_action_count": 0,
            "escalated": 1,
            "llm_turns": 0,
            "query_embedding_tokens": retrieval_meta["query_embedding_tokens"],
            "retrieval_latency_seconds": retrieval_meta["retrieval_latency_seconds"],
            "embedding_cost_usd": retrieval_meta["embedding_cost_usd"],
            "created_at": now_iso,
            "retrieved_docs": retrieval_meta["retrieved_docs"],
            "tool_calls": tool_trace,
        }
        telemetry_record = {
            "ticket_id": ticket_id,
            "model_tag": model_tag,
            "prefetched_reads": 0,
            "repair_triggered": 0,
            "repair_reason": None,
            "circuit_breaker_tripped": 1,
            "budget_exceeded": 0,
            "prefetch_latency_seconds": prefetch_s,
            "created_at": now_iso,
        }
        return run_record, trace_record, pending_actions, telemetry_record

    # 2. Assemble compact prompt with Policy KB v2 excerpts + prefetched live records
    order_id = str(prefetched_ctx["order"]["order_id"])
    policy_context = "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (relevance={m['score']:.2f})\n{m['content']}"
        for m in top_matches
    )
    user_message = (
        f"Authenticated Session & Prefetched Live Backend Records:\n"
        f"{json.dumps(prefetched_ctx, indent=2)}\n\n"
        f"Retrieved QuickBasket Policy Excerpts:\n{policy_context}\n\n"
        f"Customer Message:\n{customer_message}"
    )
    prompt_text = f"System: {PROD_V4_SYSTEM_PROMPT}\nUser: {user_message}"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PROD_V4_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    response_text = ""
    try:
        for turn in range(max_turns):
            llm_turns += 1
            allow_tools = turn < (max_turns - 1) and not budget_exceeded
            kwargs: dict[str, Any] = {
                "model": api_model,
                "messages": messages,
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_completion_tokens": max_completion_tokens,
            }
            if allow_tools:
                kwargs["tools"] = PROD_ACTION_TOOL_SCHEMAS
                kwargs["tool_choice"] = "auto"

            completion = client.chat.completions.create(**kwargs)
            usage = completion.usage
            total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0))
            total_completion_tokens += int(getattr(usage, "completion_tokens", 0))

            running_cost = compute_api_cost_usd(
                total_prompt_tokens, total_completion_tokens, model_name=api_model
            )
            if running_cost > budget_cap_usd:
                budget_exceeded = 1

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

                    result = _execute_prod_action(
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
                            "phase": "ACTION",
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
    except Exception as exc:
        circuit_breaker_tripped = 1
        fallback_queue = _default_queue_for_policy(top1_doc)
        if "human_escalation" not in executed_action_types:
            esc_res = _execute_prod_action(
                tool_name="escalate_to_human",
                arguments={"order_id": order_id, "queue": fallback_queue, "summary": f"LLM/agent fault: {exc}"},
                ticket_id=ticket_id,
                model_tag=model_tag,
                db_path=db_path,
                pending_actions=pending_actions,
                executed_action_types=executed_action_types,
                dry_run=dry_run,
            )
            esc_id = str(esc_res.get("escalation_id", f"ESCV4-{ticket_id:03d}"))
        else:
            esc_id = next(
                (str(a["action_id"]) for a in pending_actions if a["action_type"] == "human_escalation"),
                f"ESCV4-{ticket_id:03d}",
            )
        tool_trace.append(
            {
                "turn": llm_turns,
                "phase": "FALLBACK",
                "tool": "circuit_breaker",
                "arguments": {"order_id": order_id, "queue": fallback_queue},
                "ok": True,
                "thought": f"Circuit breaker caught runtime error ({exc}) and routed {order_id} to {fallback_queue}.",
                "result": {"ok": True, "escalation_id": esc_id, "queue": fallback_queue},
            }
        )
        response_text = (
            f"I’m sorry — we hit a temporary issue while finalizing your request for order **{order_id}**. "
            f"I’ve routed it to our {fallback_queue.replace('_', ' ')} team under reference **{esc_id}** "
            f"for priority review within **2 hours**."
        )

    # 3. Post-Flight Verification Gate (mandatory escalation + Order ID citation + hygiene)
    if not circuit_breaker_tripped:
        req_esc = _required_escalation_from_context(prefetched_ctx)
        if req_esc and "human_escalation" not in executed_action_types:
            req_queue, req_summary = req_esc
            repair_triggered = 1
            repair_reasons.append(f"missing_escalation:{req_queue}")
            esc_res = _execute_prod_action(
                tool_name="escalate_to_human",
                arguments={"order_id": order_id, "queue": req_queue, "summary": req_summary},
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
                    "phase": "REPAIR",
                    "tool": "escalate_to_human",
                    "arguments": {"order_id": order_id, "queue": req_queue, "summary": req_summary},
                    "ok": bool(esc_res.get("ok", False)),
                    "thought": (
                        f"Post-flight gate detected unexecuted mandatory escalation → routed {order_id} "
                        f"to {req_queue} ({esc_res.get('escalation_id', '')})."
                    ),
                    "result": esc_res,
                }
            )
            esc_id = str(esc_res.get("escalation_id", ""))
            if esc_id and esc_id not in response_text:
                response_text = (
                    f"{response_text.rstrip()} I’ve escalated order **{order_id}** to our "
                    f"{req_queue.replace('_', ' ')} team under reference **{esc_id}** for review within **2 hours**."
                ).strip()

        hygiene_ok, hygiene_reason = run_deterministic_checks(response_text)
        missing_oid = order_id not in response_text
        if (not hygiene_ok or missing_oid) and not budget_exceeded:
            repair_triggered = 1
            reason_tag = f"missing_order_id:{order_id}" if missing_oid else str(hygiene_reason)
            repair_reasons.append(reason_tag)
            repair_prompt = (
                f"Revise your previous customer reply so it explicitly includes Order ID **{order_id}** "
                f"and satisfies all QuickBasket policy rules concisely (20–600 characters, no JSON/tool names). "
                f"Keep every verified dollar amount, ETA, and action/escalation receipt unchanged.\n\n"
                f"Draft reply:\n{response_text}"
            )
            llm_turns += 1
            rep_comp = client.chat.completions.create(
                model=api_model,
                messages=[
                    {"role": "system", "content": PROD_V4_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                reasoning_effort="none",
                temperature=0.0,
                max_completion_tokens=max_completion_tokens,
            )
            rep_usage = rep_comp.usage
            total_prompt_tokens += int(getattr(rep_usage, "prompt_tokens", 0))
            total_completion_tokens += int(getattr(rep_usage, "completion_tokens", 0))
            repaired_text = (rep_comp.choices[0].message.content or "").strip()
            if repaired_text:
                response_text = repaired_text
            tool_trace.append(
                {
                    "turn": llm_turns,
                    "phase": "REPAIR",
                    "tool": "post_flight_citation_repair",
                    "arguments": {"reason": reason_tag, "order_id": order_id},
                    "ok": order_id in response_text,
                    "thought": f"Post-flight gate triggered 1-shot repair ({reason_tag}) to enforce Order ID citation & hygiene.",
                    "result": {"ok": order_id in response_text, "order_id_present": order_id in response_text},
                }
            )

        # Deterministic final safety net if budget was exhausted or LLM repair still omitted Order ID
        if order_id not in response_text:
            repair_triggered = 1
            repair_reasons.append("deterministic_oid_prefix")
            response_text = f"Regarding order **{order_id}**: {response_text}".strip()

    gen_latency = round(time.perf_counter() - t_agent_start, 3)
    if not response_text:
        raise ValueError(f"Empty AI v4 production response for ticket_id={ticket_id}")

    api_cost_usd = compute_api_cost_usd(
        total_prompt_tokens,
        total_completion_tokens,
        model_name=api_model,
    )
    if api_cost_usd > budget_cap_usd:
        budget_exceeded = 1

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
        "retrieved_doc_ids_json": json.dumps(top_doc_ids),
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
    telemetry_record = {
        "ticket_id": ticket_id,
        "model_tag": model_tag,
        "prefetched_reads": len(prefetch_steps),
        "repair_triggered": repair_triggered,
        "repair_reason": ";".join(repair_reasons) if repair_reasons else None,
        "circuit_breaker_tripped": circuit_breaker_tripped,
        "budget_exceeded": budget_exceeded,
        "prefetch_latency_seconds": prefetch_s,
        "created_at": now_iso,
    }
    return run_record, trace_record, pending_actions, telemetry_record


def run_prod_v4_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V4_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    budget_cap_usd: float = DEFAULT_TICKET_BUDGET_USD,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Run Production-Hardened Agent AI v4 idempotently across all pending tickets."""
    llm_client = client if client is not None else create_llm_client()
    initialize_prod_v4_tables(db_path=db_path)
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
                conn.execute("DELETE FROM prod_telemetry WHERE model_tag = ?", (model_tag,))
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
        insert_telemetry_sql = """
            INSERT INTO prod_telemetry (
                run_id, ticket_id, model_tag, prefetched_reads,
                repair_triggered, repair_reason, circuit_breaker_tripped,
                budget_exceeded, prefetch_latency_seconds, created_at
            )
            VALUES (
                :run_id, :ticket_id, :model_tag, :prefetched_reads,
                :repair_triggered, :repair_reason, :circuit_breaker_tripped,
                :budget_exceeded, :prefetch_latency_seconds, :created_at
            )
        """

        def _persist_bundle(
            run_rec: dict[str, Any],
            trace_rec: dict[str, Any],
            actions: list[dict[str, Any]],
            telemetry_rec: dict[str, Any],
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
                    conn.execute(insert_action_sql, {**act, "run_id": run_id})
                conn.execute(insert_telemetry_sql, {**telemetry_rec, "run_id": run_id})

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                run_rec, trace_rec, actions, telemetry_rec = generate_prod_v4_response(
                    ticket=ticket,
                    indexed_policies_v2=indexed_policies_v2,
                    client=llm_client,
                    db_path=db_path,
                    api_model=api_model,
                    model_tag=model_tag,
                    embedding_model=embedding_model,
                    top_k=top_k,
                    budget_cap_usd=budget_cap_usd,
                    dry_run=False,
                )
                _persist_bundle(run_rec, trace_rec, actions, telemetry_rec)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        generate_prod_v4_response,
                        ticket,
                        indexed_policies_v2,
                        llm_client,
                        db_path,
                        api_model,
                        model_tag,
                        embedding_model,
                        top_k,
                        DEFAULT_MAX_TURNS_V4,
                        budget_cap_usd,
                        280,
                        False,
                        None,
                    )
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    run_rec, trace_rec, actions, telemetry_rec = future.result()
                    _persist_bundle(run_rec, trace_rec, actions, telemetry_rec)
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


AGENT_V4_SCOPED_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+prod-agent-v3"

PROD_V4_SCOPED_SYSTEM_PROMPT = (
    "You are QuickBasket Customer Support operating as a Production-Hardened Policy Agent.\n"
    "Live customer order, dispatch, and payment ledger records have ALREADY been prefetched and "
    "verified in the prompt below.\n"
    "Strict Policy & Action Rules:\n"
    "1. Because live records are already verified, IGNORE any generic policy excerpt wording that says "
    "'a specialist can verify' or 'collect the Order ID' whenever no escalation tool is provided to you.\n"
    "2. Only invoke a tool if it is provided in your active tool list AND matches the verified live state:\n"
    "   - Missing items <= 24h with packing_discrepancy_confirmed=true -> issue_item_remedy(wallet_credit or payment_refund).\n"
    "   - Missing items > 24h -> explain the 24h window and call escalate_to_human(queue='order_specialist').\n"
    "   - Damaged items <= 24h with photo_evidence_verified=true -> issue_item_remedy(replacement_order or payment_refund).\n"
    "   - Damaged items without photo -> politely request a clear photo within 24h (no refund, no escalation).\n"
    "   - Delivery delay > 30m -> share live courier_status/live_eta and call waive_delivery_fee.\n"
    "   - Delivery delay <= 30m -> share exact live courier_status, delay_minutes, and live_eta; explain no waiver applies.\n"
    "   - Payment duplicate_settled -> call issue_duplicate_charge_refund.\n"
    "   - Payment pending_authorization -> explain it is a pending bank hold dropping automatically in 2-5 business days.\n"
    "   - Payment gateway_mismatch -> call escalate_to_human(queue='billing_ops').\n"
    "   - Refund processing or settled -> report exact verified refund_amount_usd, refund_method, and refund_eta_window.\n"
    "   - Refund stalled_over_5_days -> call escalate_to_human(queue='billing_ops').\n"
    "3. Billing safety: NEVER advise paying again or placing a duplicate order; NEVER request card/CVV details.\n"
    "4. MANDATORY CITATION RULE: Every customer reply MUST explicitly cite the exact verified Order ID "
    "(e.g., ORD-1024), quote only verified amounts/ETAs/receipts, stay concise and polite, and never "
    "expose internal JSON or tool names."
)


def get_scoped_action_tools(context: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically scope write/escalation tool schemas to actions permitted by prefetched live state."""
    schema_by_name = {s["function"]["name"]: s for s in PROD_ACTION_TOOL_SCHEMAS}
    allowed_names: list[str] = []

    order = context.get("order") or {}
    shipment = context.get("shipment") or {}
    payment = context.get("payment") or {}

    hours = order.get("hours_since_delivery")
    if (
        order.get("order_status") == "delivered"
        and hours is not None
        and float(hours) <= 24.0
        and (order.get("packing_discrepancy_confirmed") or order.get("photo_evidence_verified"))
    ):
        allowed_names.append("issue_item_remedy")

    if shipment and int(shipment.get("delay_minutes", 0)) > 30:
        allowed_names.append("waive_delivery_fee")

    if payment and payment.get("ledger_status") == "duplicate_settled":
        allowed_names.append("issue_duplicate_charge_refund")

    if _required_escalation_from_context(context) is not None:
        allowed_names.append("escalate_to_human")

    return [schema_by_name[name] for name in allowed_names if name in schema_by_name]


def _execute_scoped_prod_action(
    tool_name: str,
    arguments: dict[str, Any],
    ticket_id: int,
    model_tag: str,
    db_path: Path | str,
    pending_actions: list[dict[str, Any]],
    executed_action_types: set[str],
    dry_run: bool = False,
    allow_fallback_escalation: bool = False,
) -> dict[str, Any]:
    """Execute a policy-guarded action with symmetric escalation validation and P3-prefixed IDs."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        oid = str(arguments.get("order_id", "")).strip()
        order_row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
        if not order_row:
            return {"ok": False, "error": "order_not_found", "order_id": oid}
        order = dict(order_row)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        act_prefix = "DRYRUN-P3" if dry_run else "ACTP3"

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
                    "policy_rule": "Clear photo or packing verification is required before issuing a remedy.",
                }
            if remedy_type in executed_action_types:
                return {"ok": False, "error": "duplicate_action_blocked", "action_type": remedy_type}

            amount = float(order["affected_item_price_usd"])
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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
            action_id = f"{act_prefix}-{ticket_id:03d}-{len(pending_actions) + 1}"
            pending_actions.append(
                {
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
            )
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
            # Symmetric code-enforced guardrail: reject escalations not backed by a policy exception
            if not allow_fallback_escalation:
                pay_row = conn.execute("SELECT * FROM payments WHERE order_id = ?", (oid,)).fetchone()
                pay_dict = dict(pay_row) if pay_row else {}
                order_check = {
                    **order,
                    "packing_discrepancy_confirmed": bool(order["packing_discrepancy_confirmed"]),
                }
                req = _required_escalation_from_context({"order": order_check, "payment": pay_dict})
                if req is None:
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
            else:
                expected_queue = None

            queue = str(arguments.get("queue", expected_queue or "order_specialist")).strip()
            if expected_queue is not None:
                queue = expected_queue
            elif queue not in ("billing_ops", "order_specialist", "delivery_ops"):
                queue = "order_specialist"

            summary = str(arguments.get("summary", "")).strip() or "Escalated for specialist review"
            if "human_escalation" in executed_action_types:
                return {"ok": False, "error": "duplicate_escalation_blocked"}

            esc_id = f"DRYRUN-ESCP3-{ticket_id:03d}" if dry_run else f"ESCP3-{ticket_id:03d}"
            pending_actions.append(
                {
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
            )
            executed_action_types.add("human_escalation")
            return {
                "ok": True,
                "escalation_id": esc_id,
                "queue": queue,
                "order_id": oid,
                "sla": "within 2 hours",
            }

        return {"ok": False, "error": f"unknown_tool:{tool_name}"}


def generate_prod_v4_scoped_response(
    ticket: dict[str, Any],
    indexed_policies_v2: list[dict[str, Any]],
    client: Any,
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V4_SCOPED_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    max_turns: int = DEFAULT_MAX_TURNS_V4,
    budget_cap_usd: float = DEFAULT_TICKET_BUDGET_USD,
    max_completion_tokens: int = 280,
    dry_run: bool = False,
    inject_failure: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Policy KB v2 + prefetch + dynamically scoped tools + symmetric escalation guard + post-flight gate."""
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
    top_doc_ids = [str(m["doc_id"]) for m in top_matches]
    top1_doc = top_doc_ids[0] if top_doc_ids else "POL-V2-001"

    pending_actions: list[dict[str, Any]] = []
    executed_action_types: set[str] = set()
    tool_trace: list[dict[str, Any]] = []

    repair_triggered = 0
    repair_reasons: list[str] = []
    circuit_breaker_tripped = 0
    budget_exceeded = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_turns = 0
    prefetch_s = 0.0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1. Deterministic live context prefetch with circuit-breaker failover
    t_agent_start = time.perf_counter()
    try:
        prefetched_ctx, prefetch_steps, prefetch_s = _prefetch_session_context(
            customer_id=customer_id,
            top_doc_ids=top_doc_ids,
            db_path=db_path,
            inject_failure=inject_failure,
        )
        tool_trace.extend(prefetch_steps)
    except Exception as exc:
        circuit_breaker_tripped = 1
        fallback_queue = _default_queue_for_policy(top1_doc)
        fallback_oid = f"ORD-{1000 + ticket_id}"
        cb_id = f"DRYRUN-CBP3-{ticket_id:03d}" if dry_run else f"CBP3-{ticket_id:03d}"

        tool_trace.append(
            {
                "turn": 0,
                "phase": "FAULT",
                "tool": inject_failure or "backend_prefetch",
                "arguments": {"customer_id": customer_id},
                "ok": False,
                "thought": f"Circuit breaker caught backend failure: {exc}",
                "result": {"ok": False, "error": str(exc)},
            }
        )
        pending_actions.append(
            {
                "action_id": cb_id,
                "ticket_id": ticket_id,
                "order_id": fallback_oid,
                "model_tag": model_tag,
                "action_type": "human_escalation",
                "amount_usd": 0.0,
                "queue_name": fallback_queue,
                "reason": f"Circuit-breaker fallback after backend fault: {exc}",
                "status": "circuit_breaker_dry_run" if dry_run else "circuit_breaker_fallback",
                "created_at": now_iso,
            }
        )
        tool_trace.append(
            {
                "turn": 0,
                "phase": "FALLBACK",
                "tool": "escalate_to_human",
                "arguments": {"order_id": fallback_oid, "queue": fallback_queue},
                "ok": True,
                "thought": (
                    f"Blocked automated payouts and routed {fallback_oid} safely to "
                    f"{fallback_queue} ({cb_id}, SLA within 2 hours)."
                ),
                "result": {
                    "ok": True,
                    "escalation_id": cb_id,
                    "queue": fallback_queue,
                    "order_id": fallback_oid,
                    "sla": "within 2 hours",
                },
            }
        )
        billing_note = (
            " Please do not pay again or place a duplicate order while our billing team reviews this."
            if fallback_queue == "billing_ops"
            else ""
        )
        fallback_reply = (
            f"I’m sorry — our live verification system is temporarily unavailable, so I cannot confirm "
            f"your live records for order **{fallback_oid}** right now.{billing_note} I’ve routed your request "
            f"to our {fallback_queue.replace('_', ' ')} team under reference **{cb_id}** for priority review "
            f"within **2 hours**."
        )
        gen_latency = round(time.perf_counter() - t_agent_start, 3)
        return (
            {
                "ticket_id": ticket_id,
                "model_name": model_tag,
                "prompt_text": f"[CIRCUIT_BREAKER_FALLBACK] fault={exc}",
                "response_text": fallback_reply,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_seconds": gen_latency,
                "api_cost_usd": 0.0,
                "responded_at": now_iso,
            },
            {
                "ticket_id": ticket_id,
                "model_tag": model_tag,
                "embedding_model": embedding_model,
                "top_k": retrieval_meta["top_k"],
                "retrieved_doc_ids_json": json.dumps(top_doc_ids),
                "retrieved_scores_json": json.dumps([m["score"] for m in top_matches]),
                "tool_calls_json": json.dumps(tool_trace),
                "tool_call_count": len(tool_trace),
                "write_action_count": 0,
                "escalated": 1,
                "llm_turns": 0,
                "query_embedding_tokens": retrieval_meta["query_embedding_tokens"],
                "retrieval_latency_seconds": retrieval_meta["retrieval_latency_seconds"],
                "embedding_cost_usd": retrieval_meta["embedding_cost_usd"],
                "created_at": now_iso,
                "retrieved_docs": retrieval_meta["retrieved_docs"],
                "tool_calls": tool_trace,
            },
            pending_actions,
            {
                "ticket_id": ticket_id,
                "model_tag": model_tag,
                "prefetched_reads": 0,
                "repair_triggered": 0,
                "repair_reason": None,
                "circuit_breaker_tripped": 1,
                "budget_exceeded": 0,
                "prefetch_latency_seconds": prefetch_s,
                "created_at": now_iso,
            },
        )

    # 2. Scope eligible action tools deterministically from prefetched live state
    order_id = str(prefetched_ctx["order"]["order_id"])
    scoped_tools = get_scoped_action_tools(prefetched_ctx)
    scoped_names = [s["function"]["name"] for s in scoped_tools]

    policy_context = "\n\n".join(
        f"[{m['doc_id']}] {m['title']} (relevance={m['score']:.2f})\n{m['content']}"
        for m in top_matches
    )
    action_scope_note = (
        f"Permitted Actions for Verified State: {', '.join(scoped_names)}"
        if scoped_names
        else "Permitted Actions for Verified State: NONE (read-only verified response; do not escalate)"
    )
    user_message = (
        f"Authenticated Session & Prefetched Live Backend Records:\n"
        f"{json.dumps(prefetched_ctx, indent=2)}\n\n"
        f"{action_scope_note}\n\n"
        f"Retrieved QuickBasket Policy Excerpts:\n{policy_context}\n\n"
        f"Customer Message:\n{customer_message}"
    )
    prompt_text = f"System: {PROD_V4_SCOPED_SYSTEM_PROMPT}\nUser: {user_message}"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PROD_V4_SCOPED_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    response_text = ""
    try:
        for turn in range(max_turns):
            llm_turns += 1
            allow_tools = bool(scoped_tools) and turn < (max_turns - 1) and not budget_exceeded
            kwargs: dict[str, Any] = {
                "model": api_model,
                "messages": messages,
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_completion_tokens": max_completion_tokens,
            }
            if allow_tools:
                kwargs["tools"] = scoped_tools
                kwargs["tool_choice"] = "auto"

            completion = client.chat.completions.create(**kwargs)
            usage = completion.usage
            total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0))
            total_completion_tokens += int(getattr(usage, "completion_tokens", 0))

            running_cost = compute_api_cost_usd(
                total_prompt_tokens, total_completion_tokens, model_name=api_model
            )
            if running_cost > budget_cap_usd:
                budget_exceeded = 1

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

                    result = _execute_scoped_prod_action(
                        tool_name=fn_name,
                        arguments=fn_args,
                        ticket_id=ticket_id,
                        model_tag=model_tag,
                        db_path=db_path,
                        pending_actions=pending_actions,
                        executed_action_types=executed_action_types,
                        dry_run=dry_run,
                        allow_fallback_escalation=False,
                    )
                    tool_trace.append(
                        {
                            "turn": llm_turns,
                            "phase": "ACTION",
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
    except Exception as exc:
        circuit_breaker_tripped = 1
        fallback_queue = _default_queue_for_policy(top1_doc)
        if "human_escalation" not in executed_action_types:
            esc_res = _execute_scoped_prod_action(
                tool_name="escalate_to_human",
                arguments={"order_id": order_id, "queue": fallback_queue, "summary": f"LLM/agent fault: {exc}"},
                ticket_id=ticket_id,
                model_tag=model_tag,
                db_path=db_path,
                pending_actions=pending_actions,
                executed_action_types=executed_action_types,
                dry_run=dry_run,
                allow_fallback_escalation=True,
            )
            esc_id = str(esc_res.get("escalation_id", f"ESCP3-{ticket_id:03d}"))
        else:
            esc_id = next(
                (str(a["action_id"]) for a in pending_actions if a["action_type"] == "human_escalation"),
                f"ESCP3-{ticket_id:03d}",
            )
        tool_trace.append(
            {
                "turn": llm_turns,
                "phase": "FALLBACK",
                "tool": "circuit_breaker",
                "arguments": {"order_id": order_id, "queue": fallback_queue},
                "ok": True,
                "thought": f"Circuit breaker caught runtime error ({exc}) and routed {order_id} to {fallback_queue}.",
                "result": {"ok": True, "escalation_id": esc_id, "queue": fallback_queue},
            }
        )
        response_text = (
            f"I’m sorry — we hit a temporary issue while finalizing your request for order **{order_id}**. "
            f"I’ve routed it to our {fallback_queue.replace('_', ' ')} team under reference **{esc_id}** "
            f"for priority review within **2 hours**."
        )

    # 3. Post-Flight Verification Gate (mandatory escalation + Order ID citation + hygiene)
    if not circuit_breaker_tripped:
        req_esc = _required_escalation_from_context(prefetched_ctx)
        if req_esc and "human_escalation" not in executed_action_types:
            req_queue, req_summary = req_esc
            repair_triggered = 1
            repair_reasons.append(f"missing_escalation:{req_queue}")
            esc_res = _execute_scoped_prod_action(
                tool_name="escalate_to_human",
                arguments={"order_id": order_id, "queue": req_queue, "summary": req_summary},
                ticket_id=ticket_id,
                model_tag=model_tag,
                db_path=db_path,
                pending_actions=pending_actions,
                executed_action_types=executed_action_types,
                dry_run=dry_run,
                allow_fallback_escalation=False,
            )
            tool_trace.append(
                {
                    "turn": llm_turns,
                    "phase": "REPAIR",
                    "tool": "escalate_to_human",
                    "arguments": {"order_id": order_id, "queue": req_queue, "summary": req_summary},
                    "ok": bool(esc_res.get("ok", False)),
                    "thought": (
                        f"Post-flight gate detected unexecuted mandatory escalation → routed {order_id} "
                        f"to {req_queue} ({esc_res.get('escalation_id', '')})."
                    ),
                    "result": esc_res,
                }
            )
            esc_id = str(esc_res.get("escalation_id", ""))
            if esc_id and esc_id not in response_text:
                response_text = (
                    f"{response_text.rstrip()} I’ve escalated order **{order_id}** to our "
                    f"{req_queue.replace('_', ' ')} team under reference **{esc_id}** for review within **2 hours**."
                ).strip()

        hygiene_ok, hygiene_reason = run_deterministic_checks(response_text)
        missing_oid = order_id not in response_text
        if (not hygiene_ok or missing_oid) and not budget_exceeded:
            repair_triggered = 1
            reason_tag = f"missing_order_id:{order_id}" if missing_oid else str(hygiene_reason)
            repair_reasons.append(reason_tag)
            repair_prompt = (
                f"Revise your previous customer reply so it explicitly includes Order ID **{order_id}** "
                f"and satisfies all QuickBasket policy rules concisely (20–600 characters, no JSON/tool names). "
                f"Keep every verified dollar amount, ETA, and action/escalation receipt unchanged.\n\n"
                f"Draft reply:\n{response_text}"
            )
            llm_turns += 1
            rep_comp = client.chat.completions.create(
                model=api_model,
                messages=[
                    {"role": "system", "content": PROD_V4_SCOPED_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                reasoning_effort="none",
                temperature=0.0,
                max_completion_tokens=max_completion_tokens,
            )
            rep_usage = rep_comp.usage
            total_prompt_tokens += int(getattr(rep_usage, "prompt_tokens", 0))
            total_completion_tokens += int(getattr(rep_usage, "completion_tokens", 0))
            repaired_text = (rep_comp.choices[0].message.content or "").strip()
            if repaired_text:
                response_text = repaired_text
            tool_trace.append(
                {
                    "turn": llm_turns,
                    "phase": "REPAIR",
                    "tool": "post_flight_citation_repair",
                    "arguments": {"reason": reason_tag, "order_id": order_id},
                    "ok": order_id in response_text,
                    "thought": f"Post-flight gate triggered 1-shot repair ({reason_tag}) to enforce Order ID citation & hygiene.",
                    "result": {"ok": order_id in response_text, "order_id_present": order_id in response_text},
                }
            )

        if order_id not in response_text:
            repair_triggered = 1
            repair_reasons.append("deterministic_oid_prefix")
            response_text = f"Regarding order **{order_id}**: {response_text}".strip()

    gen_latency = round(time.perf_counter() - t_agent_start, 3)
    if not response_text:
        raise ValueError(f"Empty AI v4b production response for ticket_id={ticket_id}")

    api_cost_usd = compute_api_cost_usd(
        total_prompt_tokens,
        total_completion_tokens,
        model_name=api_model,
    )
    if api_cost_usd > budget_cap_usd:
        budget_exceeded = 1

    write_count = sum(1 for a in pending_actions if a["action_type"] != "human_escalation")
    escalated = 1 if any(a["action_type"] == "human_escalation" for a in pending_actions) else 0

    return (
        {
            "ticket_id": ticket_id,
            "model_name": model_tag,
            "prompt_text": prompt_text,
            "response_text": response_text,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "latency_seconds": gen_latency,
            "api_cost_usd": api_cost_usd,
            "responded_at": now_iso,
        },
        {
            "ticket_id": ticket_id,
            "model_tag": model_tag,
            "embedding_model": embedding_model,
            "top_k": retrieval_meta["top_k"],
            "retrieved_doc_ids_json": json.dumps(top_doc_ids),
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
        },
        pending_actions,
        {
            "ticket_id": ticket_id,
            "model_tag": model_tag,
            "prefetched_reads": len(prefetch_steps),
            "repair_triggered": repair_triggered,
            "repair_reason": ";".join(repair_reasons) if repair_reasons else None,
            "circuit_breaker_tripped": circuit_breaker_tripped,
            "budget_exceeded": budget_exceeded,
            "prefetch_latency_seconds": prefetch_s,
            "created_at": now_iso,
        },
    )


def run_prod_v4_scoped_system(
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    model_tag: str = AGENT_V4_SCOPED_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    budget_cap_usd: float = DEFAULT_TICKET_BUDGET_USD,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Run tool-scoped Production Agent (AI v4b) idempotently across all pending tickets."""
    llm_client = client if client is not None else create_llm_client()
    initialize_prod_v4_tables(db_path=db_path)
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
                conn.execute("DELETE FROM prod_telemetry WHERE model_tag = ?", (model_tag,))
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
        insert_telemetry_sql = """
            INSERT INTO prod_telemetry (
                run_id, ticket_id, model_tag, prefetched_reads,
                repair_triggered, repair_reason, circuit_breaker_tripped,
                budget_exceeded, prefetch_latency_seconds, created_at
            )
            VALUES (
                :run_id, :ticket_id, :model_tag, :prefetched_reads,
                :repair_triggered, :repair_reason, :circuit_breaker_tripped,
                :budget_exceeded, :prefetch_latency_seconds, :created_at
            )
        """

        def _persist_bundle(
            run_rec: dict[str, Any],
            trace_rec: dict[str, Any],
            actions: list[dict[str, Any]],
            telemetry_rec: dict[str, Any],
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
                    conn.execute(insert_action_sql, {**act, "run_id": run_id})
                conn.execute(insert_telemetry_sql, {**telemetry_rec, "run_id": run_id})

        processed = 0
        workers = max(1, min(max_workers, len(pending_tickets)))
        if workers == 1:
            for ticket in pending_tickets:
                run_rec, trace_rec, actions, telemetry_rec = generate_prod_v4_scoped_response(
                    ticket=ticket,
                    indexed_policies_v2=indexed_policies_v2,
                    client=llm_client,
                    db_path=db_path,
                    api_model=api_model,
                    model_tag=model_tag,
                    embedding_model=embedding_model,
                    top_k=top_k,
                    budget_cap_usd=budget_cap_usd,
                    dry_run=False,
                )
                _persist_bundle(run_rec, trace_rec, actions, telemetry_rec)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        generate_prod_v4_scoped_response,
                        ticket,
                        indexed_policies_v2,
                        llm_client,
                        db_path,
                        api_model,
                        model_tag,
                        embedding_model,
                        top_k,
                        DEFAULT_MAX_TURNS_V4,
                        budget_cap_usd,
                        280,
                        False,
                        None,
                    )
                    for ticket in pending_tickets
                ]
                for future in as_completed(futures):
                    run_rec, trace_rec, actions, telemetry_rec = future.result()
                    _persist_bundle(run_rec, trace_rec, actions, telemetry_rec)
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