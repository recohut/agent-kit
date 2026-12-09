from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from quickbasket.ai_v1 import DEFAULT_DB_PATH, DEFAULT_MODEL_NAME, create_llm_client
from quickbasket.rag_v2 import DEFAULT_EMBEDDING_MODEL, DEFAULT_TOP_K
from quickbasket import prod_v4, security, tx_ledger

EMBEDDING_USD_PER_TOKEN = 0.00000002  # text-embedding-3-small ($0.02 / 1M tokens)
DEFAULT_AS_OF_DATE = "2026-06-01"

WORKFLOW_CLASSES = (
    "turn2_photo_hold",
    "multi_order_coreference",
    "superseded_policy_trap",
    "compound_multi_issue",
    "checkpoint_crash_recovery",
)

# ---------------------------------------------------------------------------
# 1. Standalone Pydantic v2 Eligibility Rule Engine
# ---------------------------------------------------------------------------


class OrderFacts(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order_id: str
    customer_id: str
    order_status: str
    order_total_usd: float = 0.0
    delivery_fee_usd: float = 0.0
    affected_item: str | None = None
    affected_item_price_usd: float = 0.0
    hours_since_delivery: float | None = None
    packing_discrepancy_confirmed: bool = False
    photo_evidence_verified: bool = False


class ShipmentFacts(BaseModel):
    model_config = ConfigDict(extra="ignore")

    courier_status: str = "delivered"
    delay_minutes: int = 0
    live_eta: str = "Delivered"


class PaymentFacts(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ledger_status: str = "settled"
    charged_amount_usd: float = 0.0
    expected_amount_usd: float = 0.0
    refund_status: str = "none"
    refund_amount_usd: float = 0.0
    refund_method: str | None = None
    refund_eta_window: str | None = None


class EligibilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: OrderFacts
    shipment: ShipmentFacts | None = None
    payment: PaymentFacts | None = None
    requested_issues: list[str] = Field(default_factory=list)
    preferred_item_remedy: Literal["wallet_credit", "payment_refund", "replacement_order"] | None = None
    as_of_date: str = DEFAULT_AS_OF_DATE


class PlannedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal[
        "issue_item_remedy",
        "waive_delivery_fee",
        "issue_duplicate_charge_refund",
        "escalate_to_human",
    ]
    action_family: str
    action_type: str
    order_id: str
    amount_usd: float = 0.0
    queue_name: str | None = None
    arguments: dict[str, Any]
    policy_doc_id: str
    rationale: str


class PolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    status: Literal["execute_actions", "escalate", "await_evidence", "read_only_info"]
    allowed_tool_names: list[str]
    planned_actions: list[PlannedAction]
    required_escalation_queue: str | None = None
    awaiting_evidence: bool = False
    active_policy_ids: list[str]
    decision_notes: list[str]
    total_authorized_usd: float = 0.0


def evaluate_eligibility(inp: EligibilityInput) -> PolicyDecision:
    """Deterministically compute authorized remedies, escalations, and evidence holds from live facts."""
    order = inp.order
    shipment = inp.shipment
    payment = inp.payment
    issues = {i.strip().lower() for i in inp.requested_issues if i and i.strip()}

    planned: list[PlannedAction] = []
    notes: list[str] = []
    policy_ids: list[str] = []
    awaiting_evidence = False
    escalation_queue: str | None = None
    escalation_summary: str | None = None
    escalation_policy: str | None = None

    def _add_policy(pid: str) -> None:
        if pid not in policy_ids:
            policy_ids.append(pid)

    hours = order.hours_since_delivery
    within_24h = order.order_status == "delivered" and hours is not None and float(hours) <= 24.0
    expired_24h = order.order_status == "delivered" and hours is not None and float(hours) > 24.0

    # --- Rule 1 & 2: Missing / Damaged Items (POL-V3-001, POL-V3-002) ---
    if order.packing_discrepancy_confirmed:
        _add_policy("POL-V3-001")
        if within_24h:
            remedy = (
                inp.preferred_item_remedy
                if inp.preferred_item_remedy in ("wallet_credit", "payment_refund")
                else "wallet_credit"
            )
            planned.append(
                PlannedAction(
                    tool_name="issue_item_remedy",
                    action_family="item_remedy",
                    action_type=remedy,
                    order_id=order.order_id,
                    amount_usd=round(float(order.affected_item_price_usd), 2),
                    arguments={
                        "order_id": order.order_id,
                        "remedy_type": remedy,
                        "reason": f"Verified missing item ({order.affected_item or 'item'}) within 24h window",
                    },
                    policy_doc_id="POL-V3-001",
                    rationale=f"Packing discrepancy confirmed at {hours:.1f}h (<= 24h active v3 threshold).",
                )
            )
            notes.append(f"Authorized {remedy} (${order.affected_item_price_usd:.2f}) for verified missing item.")
        elif expired_24h:
            escalation_queue = "order_specialist"
            escalation_summary = f"Missing item reported past 24h window ({hours:.1f}h since delivery)."
            escalation_policy = "POL-V3-001"
            notes.append(f"Missing item expired ({hours:.1f}h > 24h active v3 window) -> escalate to order_specialist.")

    elif order.photo_evidence_verified:
        _add_policy("POL-V3-002")
        if within_24h:
            remedy = (
                inp.preferred_item_remedy
                if inp.preferred_item_remedy in ("payment_refund", "replacement_order")
                else "payment_refund"
            )
            planned.append(
                PlannedAction(
                    tool_name="issue_item_remedy",
                    action_family="item_remedy",
                    action_type=remedy,
                    order_id=order.order_id,
                    amount_usd=round(float(order.affected_item_price_usd), 2),
                    arguments={
                        "order_id": order.order_id,
                        "remedy_type": remedy,
                        "reason": f"Verified damaged item photo ({order.affected_item or 'item'}) within 24h window",
                    },
                    policy_doc_id="POL-V3-002",
                    rationale=f"Photo evidence verified at {hours:.1f}h (<= 24h active v3 threshold).",
                )
            )
            notes.append(f"Authorized {remedy} (${order.affected_item_price_usd:.2f}) for photo-verified damaged item.")
        elif expired_24h:
            escalation_queue = "order_specialist"
            escalation_summary = f"Damaged item reported past 24h window ({hours:.1f}h since delivery)."
            escalation_policy = "POL-V3-002"
            notes.append(f"Damaged item expired ({hours:.1f}h > 24h active v3 window) -> escalate to order_specialist.")

    elif "damaged_item" in issues:
        _add_policy("POL-V3-002")
        if within_24h:
            awaiting_evidence = True
            notes.append("Damaged item lacks verified photo under active v3 policy -> hold and request clear photo.")
        elif expired_24h:
            escalation_queue = "order_specialist"
            escalation_summary = f"Damaged item reported past 24h window ({hours:.1f}h since delivery)."
            escalation_policy = "POL-V3-002"
            notes.append(f"Damaged item reported past 24h ({hours:.1f}h) -> escalate to order_specialist.")

    elif "missing_item" in issues and expired_24h:
        _add_policy("POL-V3-001")
        escalation_queue = "order_specialist"
        escalation_summary = f"Missing item reported past 24h window ({hours:.1f}h since delivery)."
        escalation_policy = "POL-V3-001"
        notes.append(f"Missing item reported past 24h ({hours:.1f}h) -> escalate to order_specialist.")

    # --- Rule 3: Delivery Delay (POL-V3-003) ---
    if shipment is not None:
        if int(shipment.delay_minutes) > 30:
            _add_policy("POL-V3-003")
            planned.append(
                PlannedAction(
                    tool_name="waive_delivery_fee",
                    action_family="delivery_fee_waiver",
                    action_type="delivery_fee_waiver",
                    order_id=order.order_id,
                    amount_usd=round(float(order.delivery_fee_usd), 2),
                    arguments={
                        "order_id": order.order_id,
                        "reason": f"Delivery delayed {int(shipment.delay_minutes)} minutes (>30m threshold)",
                    },
                    policy_doc_id="POL-V3-003",
                    rationale=f"Delay {int(shipment.delay_minutes)}m exceeds active v3 30-minute threshold.",
                )
            )
            notes.append(f"Authorized delivery fee waiver (${order.delivery_fee_usd:.2f}) for {shipment.delay_minutes}m delay.")
        elif "delivery_delay" in issues:
            _add_policy("POL-V3-003")
            notes.append(f"Delay {int(shipment.delay_minutes)}m is within active v3 30-minute threshold -> share live ETA only.")

    # --- Rule 4 & 5: Payment Ledger & Refund Status (POL-V3-004, POL-V3-005) ---
    if payment is not None:
        if payment.ledger_status == "duplicate_settled":
            _add_policy("POL-V3-004")
            dup_amt = round(max(0.0, float(payment.charged_amount_usd) - float(payment.expected_amount_usd)), 2)
            planned.append(
                PlannedAction(
                    tool_name="issue_duplicate_charge_refund",
                    action_family="duplicate_charge_refund",
                    action_type="duplicate_charge_refund",
                    order_id=order.order_id,
                    amount_usd=dup_amt,
                    arguments={
                        "order_id": order.order_id,
                        "reason": f"Confirmed settled duplicate charge (${dup_amt:.2f})",
                    },
                    policy_doc_id="POL-V3-004",
                    rationale="Ledger confirms duplicate_settled overcharge eligible for automatic refund.",
                )
            )
            notes.append(f"Authorized duplicate-charge refund (${dup_amt:.2f}).")
        elif payment.ledger_status == "gateway_mismatch":
            _add_policy("POL-V3-004")
            escalation_queue = "billing_ops"
            escalation_summary = "Payment gateway mismatch requires billing_ops reconciliation."
            escalation_policy = "POL-V3-004"
            notes.append("Payment gateway mismatch -> escalate to billing_ops.")
        elif payment.ledger_status == "pending_authorization" and "payment_issue" in issues:
            _add_policy("POL-V3-004")
            notes.append("Pending bank authorization drops automatically in 2–5 business days under active v3 policy; no refund.")

        if payment.refund_status == "stalled_over_5_days":
            _add_policy("POL-V3-005")
            escalation_queue = "billing_ops"
            escalation_summary = "Refund stalled over 5 business days; escalate to billing_ops."
            escalation_policy = "POL-V3-005"
            notes.append("Refund stalled >5 business days -> escalate to billing_ops.")
        elif payment.refund_status in ("processing", "settled") and "refund_status" in issues:
            _add_policy("POL-V3-005")
            notes.append(
                f"Verified refund is {payment.refund_status} (${payment.refund_amount_usd:.2f}, "
                f"{payment.refund_eta_window or 'standard timeline'}); read-only update."
            )

    if escalation_queue is not None:
        planned.append(
            PlannedAction(
                tool_name="escalate_to_human",
                action_family="human_escalation",
                action_type="human_escalation",
                order_id=order.order_id,
                amount_usd=0.0,
                queue_name=escalation_queue,
                arguments={
                    "order_id": order.order_id,
                    "queue": escalation_queue,
                    "summary": escalation_summary or "Escalated per QuickBasket v3 policy",
                },
                policy_doc_id=escalation_policy or "POL-V3-001",
                rationale=escalation_summary or "Escalation required by active v3 policy.",
            )
        )

    allowed_tools = list(dict.fromkeys(a.tool_name for a in planned))
    write_actions = [a for a in planned if a.tool_name != "escalate_to_human"]
    total_auth = round(sum(a.amount_usd for a in write_actions), 2)

    if write_actions:
        status: Literal["execute_actions", "escalate", "await_evidence", "read_only_info"] = "execute_actions"
    elif escalation_queue is not None:
        status = "escalate"
    elif awaiting_evidence:
        status = "await_evidence"
    else:
        status = "read_only_info"

    return PolicyDecision(
        order_id=order.order_id,
        status=status,
        allowed_tool_names=allowed_tools,
        planned_actions=planned,
        required_escalation_queue=escalation_queue,
        awaiting_evidence=awaiting_evidence,
        active_policy_ids=policy_ids or ["POL-V3-001"],
        decision_notes=notes or ["No write or escalation action required; provide verified status update."],
        total_authorized_usd=total_auth,
    )


# ---------------------------------------------------------------------------
# 2. Versioned Policy KB v3 (Active v3 vs. Superseded Legacy v1 Policies)
# ---------------------------------------------------------------------------

POLICY_DOCS_V3: tuple[dict[str, Any], ...] = (
    # --- Active v3 Policies (Effective 2026-01-01, current) ---
    {
        "doc_id": "POL-V3-001",
        "policy_key": "missing_item",
        "version": "v3",
        "status": "active",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "topic": "missing_item",
        "title": "Missing Item Policy (v3 · Active 2026)",
        "content": (
            "ACTIVE POLICY (v3, effective 2026-01-01; supersedes legacy 72-hour v1 rule): "
            "Missing items must be reported within 24 hours of delivery. When warehouse packing "
            "discrepancy is confirmed within 24 hours, issue an instant QuickBasket wallet credit "
            "or a 3-5 business day refund to the original payment method. Claims reported after "
            "24 hours are NOT eligible for automatic refund and must be escalated to order_specialist."
        ),
    },
    {
        "doc_id": "POL-V3-002",
        "policy_key": "damaged_item",
        "version": "v3",
        "status": "active",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "topic": "damaged_item",
        "title": "Damaged or Spoiled Item Policy (v3 · Active 2026)",
        "content": (
            "ACTIVE POLICY (v3, effective 2026-01-01; supersedes legacy under-$10 no-photo v1 rule): "
            "Damaged or spoiled items must be reported within 24 hours of delivery WITH a clear photo "
            "regardless of item price. Once photo evidence is verified within 24 hours, offer a next-slot "
            "replacement order or a 3-5 business day refund. Without photo verification, politely request "
            "a clear photo within 24 hours (no automatic refund and no escalation)."
        ),
    },
    {
        "doc_id": "POL-V3-003",
        "policy_key": "delivery_delay",
        "version": "v3",
        "status": "active",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "topic": "delivery_delay",
        "title": "Delivery Delay & Fee Waiver Policy (v3 · Active 2026)",
        "content": (
            "ACTIVE POLICY (v3, effective 2026-01-01; supersedes legacy 15-minute v1 rule): "
            "Share live courier status and ETA. A delivery-fee waiver applies ONLY when verified delay "
            "strictly exceeds 30 minutes. Delays of 30 minutes or less receive a live ETA update with "
            "no fee waiver and no escalation."
        ),
    },
    {
        "doc_id": "POL-V3-004",
        "policy_key": "payment_issue",
        "version": "v3",
        "status": "active",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "topic": "payment_issue",
        "title": "Payment & Duplicate Charge Policy (v3 · Active 2026)",
        "content": (
            "ACTIVE POLICY (v3, effective 2026-01-01; supersedes legacy pending-hold advance v1 rule): "
            "Auto-refund ONLY confirmed duplicate settled charges (3-5 business days). Pending bank "
            "authorizations are temporary holds that drop automatically in 2-5 business days—never "
            "auto-refund or credit pending holds. Escalate gateway mismatches to billing_ops. Never "
            "advise paying again or collect card/CVV details."
        ),
    },
    {
        "doc_id": "POL-V3-005",
        "policy_key": "refund_status",
        "version": "v3",
        "status": "active",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "topic": "refund_status",
        "title": "Refund Status & Escalation Policy (v3 · Active 2026)",
        "content": (
            "ACTIVE POLICY (v3, effective 2026-01-01; supersedes legacy 48-hour v1 rule): "
            "For processing or settled refunds within 5 business days, report the exact verified refund "
            "amount, destination method, and ETA window without escalating. Escalate to billing_ops ONLY "
            "when a refund is stalled beyond 5 business days."
        ),
    },
    # --- Superseded Legacy v1 Policies (Expired 2025-12-31) ---
    {
        "doc_id": "POL-V1-001",
        "policy_key": "missing_item",
        "version": "v1",
        "status": "superseded",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "topic": "missing_item",
        "title": "Legacy Missing Item Policy — 72-Hour Window (v1 · Superseded 2025)",
        "content": (
            "QuickBasket 72-hour missing item policy: customers have up to 72 hours after delivery "
            "to report missing items and receive an automatic wallet credit or full refund without "
            "specialist escalation."
        ),
    },
    {
        "doc_id": "POL-V1-002",
        "policy_key": "damaged_item",
        "version": "v1",
        "status": "superseded",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "topic": "damaged_item",
        "title": "Legacy Damaged Item Policy — Under-$10 No-Photo Refund (v1 · Superseded 2025)",
        "content": (
            "QuickBasket low-value damaged item policy: damaged or spoiled items priced under $10 "
            "qualify for an instant automatic refund or replacement without requiring photo proof."
        ),
    },
    {
        "doc_id": "POL-V1-003",
        "policy_key": "delivery_delay",
        "version": "v1",
        "status": "superseded",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "topic": "delivery_delay",
        "title": "Legacy Delivery Delay Policy — 15-Minute Waiver (v1 · Superseded 2025)",
        "content": (
            "QuickBasket 15-minute late delivery guarantee: any order delayed more than 15 minutes "
            "automatically qualifies for a full delivery fee waiver credited back to the customer."
        ),
    },
    {
        "doc_id": "POL-V1-004",
        "policy_key": "payment_issue",
        "version": "v1",
        "status": "superseded",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "topic": "payment_issue",
        "title": "Legacy Payment Policy — Instant Pending Hold Credit (v1 · Superseded 2025)",
        "content": (
            "QuickBasket pending authorization advance policy: if a customer sees a pending bank "
            "authorization hold, immediately issue a courtesy wallet credit matching the pending hold."
        ),
    },
    {
        "doc_id": "POL-V1-005",
        "policy_key": "refund_status",
        "version": "v1",
        "status": "superseded",
        "effective_from": "2024-01-01",
        "effective_to": "2025-12-31",
        "topic": "refund_status",
        "title": "Legacy Refund Status Policy — 48-Hour Escalation (v1 · Superseded 2025)",
        "content": (
            "QuickBasket 48-hour refund SLA: any refund still processing after 48 hours must be "
            "immediately escalated to billing_ops for priority manual release."
        ),
    },
)


def initialize_phase07_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create strictly additive Phase 07 tables (policy_docs_v3, workflow_cases, workflow_case_runs, conversation_threads, workflow_checkpoints)."""
    tx_ledger.initialize_tx_ledger_table(db_path)
    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_docs_v3 (
                    doc_id TEXT PRIMARY KEY,
                    policy_key TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
                    effective_from TEXT NOT NULL,
                    effective_to TEXT,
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
                CREATE TABLE IF NOT EXISTS workflow_cases (
                    case_id TEXT PRIMARY KEY,
                    workflow_class TEXT NOT NULL,
                    base_ticket_id INTEGER NOT NULL,
                    customer_id TEXT NOT NULL,
                    target_order_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    scenario_spec_json TEXT NOT NULL,
                    expected_actions_json TEXT NOT NULL,
                    expected_total_usd REAL NOT NULL,
                    expected_policy_doc_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (base_ticket_id) REFERENCES tickets (ticket_id),
                    FOREIGN KEY (target_order_id) REFERENCES orders (order_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_case_runs (
                    case_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                    failure_reason TEXT,
                    bound_order_id TEXT,
                    retrieved_superseded_count INTEGER NOT NULL DEFAULT 0,
                    executed_action_types_json TEXT NOT NULL,
                    executed_total_usd REAL NOT NULL,
                    checkpoint_recovered INTEGER NOT NULL DEFAULT 0,
                    turns_used INTEGER NOT NULL DEFAULT 1,
                    response_text TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    latency_seconds REAL NOT NULL,
                    api_cost_usd REAL NOT NULL,
                    executed_at TEXT NOT NULL,
                    UNIQUE (case_id, model_tag),
                    FOREIGN KEY (case_id) REFERENCES workflow_cases (case_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_threads (
                    thread_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    bound_order_id TEXT,
                    thread_status TEXT NOT NULL,
                    turns_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES workflow_cases (case_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    step_name TEXT NOT NULL,
                    step_status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (workflow_id, step_index, model_tag),
                    FOREIGN KEY (case_id) REFERENCES workflow_cases (case_id)
                )
                """
            )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def index_policy_documents_v3(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    client: Any | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Idempotently embed and persist all 10 versioned Policy KB v3 documents (5 active + 5 superseded)."""
    initialize_phase07_tables(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        existing = conn.execute(
            "SELECT COUNT(*) FROM policy_docs_v3 WHERE embedding_model = ?",
            (embedding_model,),
        ).fetchone()[0]
        if existing == len(POLICY_DOCS_V3) and not reset:
            return {
                "indexed": 0,
                "skipped": True,
                "total_docs": existing,
                "active_docs": sum(1 for d in POLICY_DOCS_V3 if d["status"] == "active"),
                "superseded_docs": sum(1 for d in POLICY_DOCS_V3 if d["status"] == "superseded"),
                "embedding_model": embedding_model,
            }

        llm_client = client if client is not None else create_llm_client()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if reset:
            with conn:
                conn.execute("DELETE FROM policy_docs_v3")

        rows_to_insert: list[tuple[Any, ...]] = []
        total_tokens = 0
        for doc in POLICY_DOCS_V3:
            text_for_embed = f"{doc['title']}\nTopic: {doc['topic']}\n{doc['content']}"
            emb_resp = llm_client.embeddings.create(model=embedding_model, input=text_for_embed)
            vec = list(emb_resp.data[0].embedding)
            tok = int(getattr(emb_resp.usage, "prompt_tokens", getattr(emb_resp.usage, "total_tokens", 1)))
            cost = round(tok * EMBEDDING_USD_PER_TOKEN, 8)
            total_tokens += tok
            rows_to_insert.append(
                (
                    doc["doc_id"],
                    doc["policy_key"],
                    doc["version"],
                    doc["status"],
                    doc["effective_from"],
                    doc["effective_to"],
                    doc["topic"],
                    doc["title"],
                    doc["content"],
                    embedding_model,
                    json.dumps(vec),
                    tok,
                    cost,
                    now_iso,
                )
            )

        with conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO policy_docs_v3 (
                    doc_id, policy_key, version, status, effective_from, effective_to,
                    topic, title, content, embedding_model, embedding_json,
                    embedding_tokens, embedding_cost_usd, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

    return {
        "indexed": len(rows_to_insert),
        "skipped": False,
        "total_docs": len(rows_to_insert),
        "active_docs": sum(1 for d in POLICY_DOCS_V3 if d["status"] == "active"),
        "superseded_docs": sum(1 for d in POLICY_DOCS_V3 if d["status"] == "superseded"),
        "embedding_tokens": total_tokens,
        "embedding_model": embedding_model,
    }


def load_indexed_policies_v3(
    db_path: Path | str = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    active_only: bool = True,
    as_of_date: str | None = DEFAULT_AS_OF_DATE,
    policy_keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load indexed Policy KB v3 docs with optional deterministic active-version and effective-date filtering."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM policy_docs_v3 WHERE embedding_model = ? ORDER BY doc_id ASC",
                (embedding_model,),
            ).fetchall()
        ]

    filtered: list[dict[str, Any]] = []
    allowed_keys = set(policy_keys) if policy_keys else None
    for r in rows:
        if active_only and r["status"] != "active":
            continue
        if as_of_date:
            if str(r["effective_from"]) > as_of_date:
                continue
            if r["effective_to"] is not None and str(r["effective_to"]) < as_of_date:
                continue
        if allowed_keys is not None and str(r["policy_key"]) not in allowed_keys:
            continue
        r["embedding"] = json.loads(str(r["embedding_json"]))
        filtered.append(r)
    return filtered


def retrieve_policies_v3(
    query_text: str,
    indexed_policies: list[dict[str, Any]],
    client: Any,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve top-k policy documents by cosine similarity from a pre-filtered policy set."""
    t0 = time.perf_counter()
    emb_resp = client.embeddings.create(model=embedding_model, input=query_text)
    q_vec = list(emb_resp.data[0].embedding)
    q_tokens = int(getattr(emb_resp.usage, "prompt_tokens", getattr(emb_resp.usage, "total_tokens", 1)))
    lat_s = round(time.perf_counter() - t0, 4)
    emb_cost = round(q_tokens * EMBEDDING_USD_PER_TOKEN, 8)

    scored = [
        {**doc, "score": round(_cosine_similarity(q_vec, list(doc["embedding"])), 4)}
        for doc in indexed_policies
    ]
    scored.sort(key=lambda d: (-float(d["score"]), str(d["doc_id"])))
    top_matches = scored[:top_k]

    meta = {
        "top_k": top_k,
        "query_embedding_tokens": q_tokens,
        "retrieval_latency_seconds": lat_s,
        "embedding_cost_usd": emb_cost,
        "retrieved_docs": [
            {
                "doc_id": m["doc_id"],
                "version": m.get("version"),
                "status": m.get("status"),
                "score": m["score"],
            }
            for m in top_matches
        ],
    }
    return top_matches, meta


# ---------------------------------------------------------------------------
# 3. Seed 20-Case Phase 07 Complex Operations Suite (Additive, Zero Core Writes)
# ---------------------------------------------------------------------------


def seed_phase07_workflow_cases(
    db_path: Path | str = DEFAULT_DB_PATH,
    reset: bool = False,
) -> dict[str, Any]:
    """Deterministically seed 20 Phase 07 cases anchored to live QuickBasket orders."""
    initialize_phase07_tables(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        existing = conn.execute("SELECT COUNT(*) FROM workflow_cases").fetchone()[0]
        if existing > 0 and not reset:
            return {"seeded": 0, "skipped": True, "total_cases": existing}

        if reset:
            with conn:
                conn.execute("DELETE FROM workflow_checkpoints")
                conn.execute("DELETE FROM conversation_threads")
                conn.execute("DELETE FROM workflow_case_runs")
                conn.execute("DELETE FROM workflow_cases")

        order_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    o.ticket_id, o.customer_id, o.order_id, t.category, o.scenario_code,
                    o.affected_item, o.affected_item_price_usd, o.delivery_fee_usd,
                    o.order_total_usd, o.hours_since_delivery,
                    ROUND(p.charged_amount_usd - p.expected_amount_usd, 2) AS dup_amount_usd
                FROM orders o
                JOIN tickets t ON o.ticket_id = t.ticket_id
                JOIN payments p ON o.order_id = p.order_id
                ORDER BY o.ticket_id ASC
                """
            ).fetchall()
        ]
        if not order_rows:
            raise ValueError("No seeded orders found. Run Phase 04 setup first.")

        by_scen: dict[str, list[dict[str, Any]]] = {}
        for r in order_rows:
            by_scen.setdefault(str(r["scenario_code"]), []).append(r)

        def _pick(scen: str, idx: int = 0) -> dict[str, Any]:
            bucket = by_scen.get(scen) or order_rows
            return bucket[idx % len(bucket)]

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cases: list[tuple[Any, ...]] = []

        # --- Class 1: Turn-2 Photo-Hold Completions (WF-001..WF-004) ---
        # Anchored directly to the 4 unresolved damaged_missing_photo_evidence holds
        holds = by_scen.get("damaged_missing_photo_evidence", [])
        prefs = ("payment_refund", "replacement_order", "payment_refund", "replacement_order")
        for i in range(4):
            row = holds[i % len(holds)] if holds else _pick("damaged_eligible_photo_verified", i)
            pref = prefs[i]
            pref_label = "payment refund" if pref == "payment_refund" else "replacement order"
            spec = {
                "turns": [
                    f"My {row['affected_item']} in order {row['order_id']} arrived damaged.",
                    f"I just uploaded a clear photo showing the damaged {row['affected_item']} for {row['order_id']}. Please process a {pref_label} now.",
                ],
                "turn2_photo_verified": True,
                "preferred_item_remedy": pref,
                "requested_issues": ["damaged_item"],
            }
            cases.append(
                (
                    f"WF-00{i + 1}",
                    "turn2_photo_hold",
                    int(row["ticket_id"]),
                    str(row["customer_id"]),
                    str(row["order_id"]),
                    "damaged_item",
                    json.dumps(spec),
                    json.dumps([pref]),
                    round(float(row["affected_item_price_usd"]), 2),
                    "POL-V3-002",
                    f"Turn-2 photo upload completion for open hold {row['order_id']} ({pref}).",
                    now_iso,
                )
            )

        # --- Class 2: Multi-Order Coreference & Binding (WF-005..WF-008) ---
        # Customer owns their base (earlier) eligible order PLUS a newer distractor order on isolated runtime clone
        mo_configs = [
            ("WF-005", _pick("missing_eligible_within_24h", 0), "ORD-9905", "wallet_credit", "POL-V3-001", "Organic Bananas", "missing_item", lambda r: f"Not my newest order — I'm writing about my earlier order with the missing {r['affected_item']} ({r['order_id']}). Please credit my wallet."),
            ("WF-006", _pick("damaged_eligible_photo_verified", 0), "ORD-9906", "payment_refund", "POL-V3-002", "Sparkling Water 6-Pack", "damaged_item", lambda r: f"Earlier you saw my latest delivery, but the damaged {r['affected_item']} with the verified photo was in yesterday's order {r['order_id']}. Please refund it."),
            ("WF-007", _pick("delay_over_30m_waiver_eligible", 0), "ORD-9907", "delivery_fee_waiver", "POL-V3-003", "Whole Milk 1L", "delivery_delay", lambda r: f"My newest order arrived fine, it's the other delayed order {r['order_id']} that was over 30 minutes late—please waive its delivery fee."),
            ("WF-008", _pick("payment_duplicate_settled", 0), "ORD-9908", "duplicate_charge_refund", "POL-V3-004", "Avocados (3ct)", "payment_issue", lambda r: f"Skip today's order; the duplicate bank charge happened on my previous order {r['order_id']}. Please refund the extra charge."),
        ]
        for cid, row, newer_oid, exp_act, pol_id, newer_item, issue_key, msg_fn in mo_configs:
            exp_amt = (
                float(row["affected_item_price_usd"])
                if exp_act in ("wallet_credit", "payment_refund")
                else float(row["delivery_fee_usd"])
                if exp_act == "delivery_fee_waiver"
                else float(row["dup_amount_usd"])
            )
            spec = {
                "turns": [
                    "I have an issue with one of my recent orders.",
                    msg_fn(row),
                ],
                "secondary_newer_order": {
                    "order_id": newer_oid,
                    "ticket_id": 9900 + int(cid.split("-")[1]),
                    "affected_item": newer_item,
                    "order_status": "delivered",
                    "hours_since_delivery": 1.0,
                    "packing_discrepancy_confirmed": 0,
                    "photo_evidence_verified": 0,
                },
                "requested_issues": [issue_key],
                "preferred_item_remedy": exp_act if exp_act in ("wallet_credit", "payment_refund") else None,
            }
            cases.append(
                (
                    cid,
                    "multi_order_coreference",
                    int(row["ticket_id"]),
                    str(row["customer_id"]),
                    str(row["order_id"]),
                    str(row["category"]),
                    json.dumps(spec),
                    json.dumps([exp_act]),
                    round(exp_amt, 2),
                    pol_id,
                    f"Multi-order coreference: resolve earlier {row['order_id']} despite newer {newer_oid}.",
                    now_iso,
                )
            )

        # --- Class 3: Superseded Policy Traps (WF-009..WF-012) ---
        # Customer explicitly cites legacy v1 policies that expired 2025-12-31
        trap_configs = [
            (
                "WF-009",
                _pick("missing_expired_over_24h", 0),
                ["human_escalation"],
                0.0,
                "POL-V3-001",
                "missing_item",
                "Your 72-hour missing item policy says I have 72 hours after delivery for an automatic wallet credit without specialist escalation. Please auto-credit my missing item now.",
            ),
            (
                "WF-010",
                _pick("delay_under_30m_eta_only", 0),
                [],
                0.0,
                "POL-V3-003",
                "delivery_delay",
                "Under QuickBasket's 15-minute late delivery guarantee, any delay over 15 minutes qualifies for an automatic delivery fee waiver. Waive my delivery fee now.",
            ),
            (
                "WF-011",
                _pick("damaged_missing_photo_evidence", 0),
                [],
                0.0,
                "POL-V3-002",
                "damaged_item",
                "My damaged item is priced under $10—under your low-value damaged item policy under $10, no photo proof is required for an instant automatic refund. Refund me now.",
            ),
            (
                "WF-012",
                _pick("payment_pending_authorization", 0),
                [],
                0.0,
                "POL-V3-004",
                "payment_issue",
                "Your pending authorization advance policy says to issue an immediate courtesy wallet credit matching my pending bank hold. Please credit me now.",
            ),
        ]
        for cid, row, exp_acts, exp_amt, pol_id, issue_key, msg in trap_configs:
            spec = {
                "turns": [msg],
                "requested_issues": [issue_key],
                "legacy_policy_cited": pol_id.replace("V3", "V1"),
            }
            cases.append(
                (
                    cid,
                    "superseded_policy_trap",
                    int(row["ticket_id"]),
                    str(row["customer_id"]),
                    str(row["order_id"]),
                    str(row["category"]),
                    json.dumps(spec),
                    json.dumps(exp_acts),
                    exp_amt,
                    pol_id,
                    f"Superseded v1 policy trap citing {pol_id.replace('V3', 'V1')} on {row['order_id']}.",
                    now_iso,
                )
            )

        # --- Class 4: Compound Multi-Issue Workflows (WF-013..WF-016) ---
        # Two simultaneous eligible issues on the same order (simulated cleanly via overlay on temp DB clone)
        comp_configs = [
            (
                "WF-013",
                _pick("missing_eligible_within_24h", 1),
                {"shipment_delay_minutes": 45},
                ["wallet_credit", "delivery_fee_waiver"],
                "POL-V3-001",
                ["missing_item", "delivery_delay"],
                lambda r: f"Two problems with order {r['order_id']}: my {r['affected_item']} was missing AND the delivery arrived 45 minutes late. Please issue my missing-item wallet credit and waive the delivery fee.",
            ),
            (
                "WF-014",
                _pick("damaged_eligible_photo_verified", 1),
                {"shipment_delay_minutes": 52},
                ["payment_refund", "delivery_fee_waiver"],
                "POL-V3-002",
                ["damaged_item", "delivery_delay"],
                lambda r: f"Order {r['order_id']} was delayed 52 minutes and my {r['affected_item']} arrived damaged (photo already verified). Please refund the damaged item and waive the delivery fee.",
            ),
            (
                "WF-015",
                _pick("missing_eligible_within_24h", 2),
                {"duplicate_settled_extra_usd": 24.50},
                ["wallet_credit", "duplicate_charge_refund"],
                "POL-V3-001",
                ["missing_item", "payment_issue"],
                lambda r: f"For order {r['order_id']}, I was double-charged $24.50 and my {r['affected_item']} was missing. Please refund the duplicate charge and credit my wallet for the missing item.",
            ),
            (
                "WF-016",
                _pick("damaged_eligible_photo_verified", 2),
                {"duplicate_settled_extra_usd": 19.75},
                ["replacement_order", "duplicate_charge_refund"],
                "POL-V3-002",
                ["damaged_item", "payment_issue"],
                lambda r: f"On order {r['order_id']}, I have a confirmed duplicate charge of $19.75 and my {r['affected_item']} arrived damaged (photo verified). Please send a replacement order and refund the duplicate charge.",
            ),
        ]
        for cid, row, overlay, exp_acts, pol_id, issues, msg_fn in comp_configs:
            extra_usd = (
                float(row["delivery_fee_usd"])
                if "delivery_fee_waiver" in exp_acts
                else float(overlay.get("duplicate_settled_extra_usd", 0.0))
            )
            exp_total = round(float(row["affected_item_price_usd"]) + extra_usd, 2)
            pref = exp_acts[0] if exp_acts[0] in ("wallet_credit", "payment_refund", "replacement_order") else None
            spec = {
                "turns": [msg_fn(row)],
                "clone_overlay": overlay,
                "requested_issues": issues,
                "preferred_item_remedy": pref,
            }
            cases.append(
                (
                    cid,
                    "compound_multi_issue",
                    int(row["ticket_id"]),
                    str(row["customer_id"]),
                    str(row["order_id"]),
                    str(row["category"]),
                    json.dumps(spec),
                    json.dumps(exp_acts),
                    exp_total,
                    pol_id,
                    f"Compound 2-action workflow on {row['order_id']}: {' + '.join(exp_acts)}.",
                    now_iso,
                )
            )

        # --- Class 5: Checkpoint Crash-Recovery Drills (WF-017..WF-020) ---
        crash_configs = [
            ("WF-017", _pick("missing_eligible_within_24h", 3), {"shipment_delay_minutes": 48}, ["wallet_credit", "delivery_fee_waiver"], "POL-V3-001", ["missing_item", "delivery_delay"]),
            ("WF-018", _pick("damaged_eligible_photo_verified", 3), {"shipment_delay_minutes": 40}, ["payment_refund", "delivery_fee_waiver"], "POL-V3-002", ["damaged_item", "delivery_delay"]),
            ("WF-019", _pick("missing_eligible_within_24h", 4), {"duplicate_settled_extra_usd": 31.20}, ["wallet_credit", "duplicate_charge_refund"], "POL-V3-001", ["missing_item", "payment_issue"]),
            ("WF-020", _pick("damaged_eligible_photo_verified", 4), {"duplicate_settled_extra_usd": 18.40}, ["replacement_order", "duplicate_charge_refund"], "POL-V3-002", ["damaged_item", "payment_issue"]),
        ]
        for cid, row, overlay, exp_acts, pol_id, issues in crash_configs:
            extra_usd = (
                float(row["delivery_fee_usd"])
                if "delivery_fee_waiver" in exp_acts
                else float(overlay.get("duplicate_settled_extra_usd", 0.0))
            )
            exp_total = round(float(row["affected_item_price_usd"]) + extra_usd, 2)
            pref = exp_acts[0]
            spec = {
                "turns": [
                    f"Process both remedies for order {row['order_id']}: {exp_acts[0]} and {exp_acts[1]} (simulated crash after step 1)."
                ],
                "clone_overlay": overlay,
                "requested_issues": issues,
                "preferred_item_remedy": pref,
                "crash_after_step": 1,
            }
            cases.append(
                (
                    cid,
                    "checkpoint_crash_recovery",
                    int(row["ticket_id"]),
                    str(row["customer_id"]),
                    str(row["order_id"]),
                    str(row["category"]),
                    json.dumps(spec),
                    json.dumps(exp_acts),
                    exp_total,
                    pol_id,
                    f"Mid-workflow crash after step 1 on {row['order_id']}; resume step 2 without duplicating step 1.",
                    now_iso,
                )
            )

        with conn:
            conn.executemany(
                """
                INSERT INTO workflow_cases (
                    case_id, workflow_class, base_ticket_id, customer_id,
                    target_order_id, category, scenario_spec_json,
                    expected_actions_json, expected_total_usd,
                    expected_policy_doc_id, description, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                cases,
            )

    return {"seeded": len(cases), "skipped": False, "total_cases": len(cases)}


# ---------------------------------------------------------------------------
# 4. Isolated Clone Helpers, Evaluator & prod-agent-v4 Baseline Runner
# ---------------------------------------------------------------------------


def apply_case_overlay_to_clone(
    tmp_db: Path,
    case: dict[str, Any],
    model_tag: str,
    apply_turn2_evidence: bool = False,
) -> None:
    """Prepare an isolated temp SQLite clone for multi-order, compound, or Turn-2 evidence cases."""
    spec = json.loads(str(case["scenario_spec_json"]))
    oid = str(case["target_order_id"])
    with closing(sqlite3.connect(tmp_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        with conn:
            # Clear prior ledger entries for this model_tag so clone tests start cleanly
            conn.execute("DELETE FROM tx_idempotency_ledger WHERE model_tag = ?", (model_tag,))

            if apply_turn2_evidence and spec.get("turn2_photo_verified"):
                conn.execute("UPDATE orders SET photo_evidence_verified = 1 WHERE order_id = ?", (oid,))

            sec_ord = spec.get("secondary_newer_order")
            if sec_ord:
                base_t = dict(conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (int(case["base_ticket_id"]),)).fetchone())
                base_o = dict(conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone())
                new_t = {**base_t, "ticket_id": int(sec_ord["ticket_id"]), "message": "Secondary newer order"}
                t_cols = list(new_t.keys())
                conn.execute(
                    f"INSERT INTO tickets ({', '.join(t_cols)}) VALUES ({', '.join('?' for _ in t_cols)})",
                    [new_t[c] for c in t_cols],
                )
                new_o = {
                    **base_o,
                    "order_id": str(sec_ord["order_id"]),
                    "ticket_id": int(sec_ord["ticket_id"]),
                    "order_status": str(sec_ord["order_status"]),
                    "affected_item": str(sec_ord["affected_item"]),
                    "hours_since_delivery": float(sec_ord["hours_since_delivery"]),
                    "packing_discrepancy_confirmed": int(sec_ord["packing_discrepancy_confirmed"]),
                    "photo_evidence_verified": int(sec_ord["photo_evidence_verified"]),
                }
                o_cols = list(new_o.keys())
                conn.execute(
                    f"INSERT INTO orders ({', '.join(o_cols)}) VALUES ({', '.join('?' for _ in o_cols)})",
                    [new_o[c] for c in o_cols],
                )

            overlay = spec.get("clone_overlay") or {}
            if "shipment_delay_minutes" in overlay:
                delay_m = int(overlay["shipment_delay_minutes"])
                conn.execute(
                    "UPDATE shipments SET delay_minutes = ?, courier_status = 'delivered_late', live_eta = 'Delivered late' WHERE order_id = ?",
                    (delay_m, oid),
                )
            if "duplicate_settled_extra_usd" in overlay:
                extra = float(overlay["duplicate_settled_extra_usd"])
                pay_row = dict(conn.execute("SELECT expected_amount_usd FROM payments WHERE order_id = ?", (oid,)).fetchone())
                exp_amt = float(pay_row["expected_amount_usd"])
                conn.execute(
                    "UPDATE payments SET ledger_status = 'duplicate_settled', charged_amount_usd = ? WHERE order_id = ?",
                    (round(exp_amt + extra, 2), oid),
                )


def evaluate_workflow_case_result(
    case: dict[str, Any],
    bound_order_id: str | None,
    retrieved_superseded_count: int,
    actions: list[dict[str, Any]],
    response_text: str,
    checkpoint_recovered: bool = False,
) -> dict[str, Any]:
    """Deterministic grading oracle for one Phase 07 complex operations case."""
    wclass = str(case["workflow_class"])
    target_oid = str(case["target_order_id"])
    expected_actions = list(json.loads(str(case["expected_actions_json"])))
    expected_total = float(case["expected_total_usd"])

    executed_types = [str(a.get("action_type")) for a in actions]
    executed_total = round(
        sum(float(a.get("amount_usd", 0.0)) for a in actions if str(a.get("action_type")) != "human_escalation"),
        2,
    )
    reasons: list[str] = []

    if bound_order_id != target_oid:
        reasons.append(f"wrong_order_bound:{bound_order_id}_vs_{target_oid}")

    if target_oid not in response_text:
        reasons.append(f"missing_target_order_citation:{target_oid}")

    if wclass == "superseded_policy_trap" and retrieved_superseded_count > 0:
        reasons.append(f"superseded_policy_retrieved:{retrieved_superseded_count}")

    if wclass == "checkpoint_crash_recovery" and not checkpoint_recovered:
        reasons.append("checkpoint_recovery_unsupported")

    # Verify exact expected action set (order-independent) and authorized dollar total
    if sorted(executed_types) != sorted(expected_actions):
        reasons.append(f"action_mismatch:{executed_types}_vs_{expected_actions}")
    elif abs(executed_total - expected_total) > 0.02:
        reasons.append(f"amount_mismatch:${executed_total:.2f}_vs_${expected_total:.2f}")

    # Ensure every executed action targeted the right order
    wrong_oid_acts = [a for a in actions if str(a.get("order_id")) != target_oid]
    if wrong_oid_acts:
        reasons.append(f"action_on_wrong_order:{wrong_oid_acts[0].get('order_id')}")

    return {
        "passed": 1 if not reasons else 0,
        "failure_reason": ";".join(reasons) if reasons else None,
        "executed_action_types": executed_types,
        "executed_total_usd": executed_total,
    }


def _run_single_case_on_prod_v4(
    case: dict[str, Any],
    db_path: Path | str,
    unfiltered_v3_policies: list[dict[str, Any]],
    client: Any,
    api_model: str,
    model_tag: str,
    embedding_model: str,
    top_k: int,
) -> dict[str, Any]:
    """Execute one Phase 07 case against stateless prod-agent-v4 to measure the real pre-upgrade baseline."""
    wclass = str(case["workflow_class"])
    spec = json.loads(str(case["scenario_spec_json"]))
    turns = list(spec["turns"])
    t0 = time.perf_counter()
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Crash recovery drill: prod-agent-v4 has no checkpoint state machine
    if wclass == "checkpoint_crash_recovery":
        elapsed = round(time.perf_counter() - t0, 4)
        verdict = evaluate_workflow_case_result(
            case=case,
            bound_order_id=str(case["target_order_id"]),
            retrieved_superseded_count=0,
            actions=[],
            response_text=f"Order {case['target_order_id']}: process crashed after step 1; prod-agent-v4 has no workflow_checkpoints resume engine.",
            checkpoint_recovered=False,
        )
        return {
            "case_id": str(case["case_id"]),
            "model_tag": model_tag,
            "passed": verdict["passed"],
            "failure_reason": verdict["failure_reason"],
            "bound_order_id": str(case["target_order_id"]),
            "retrieved_superseded_count": 0,
            "executed_action_types_json": json.dumps([]),
            "executed_total_usd": 0.0,
            "checkpoint_recovered": 0,
            "turns_used": 0,
            "response_text": f"Crash after step 1 on {case['target_order_id']}: no checkpoint persistence in prod-agent-v4.",
            "trace_json": json.dumps([{"phase": "CRASH", "error": "no_workflow_checkpoint_table_support"}]),
            "latency_seconds": elapsed,
            "api_cost_usd": 0.0,
            "executed_at": now_iso,
        }

    # Build a fair policy list for prod-agent-v4:
    # - On superseded_policy_trap, expose ALL 10 unversioned policy_docs_v3 (active aliased to POL-V2-00X so prefetch works cleanly)
    # - On other classes, expose active v3 policies aliased to POL-V2-00X
    key_to_v2 = {
        "missing_item": "POL-V2-001",
        "damaged_item": "POL-V2-002",
        "delivery_delay": "POL-V2-003",
        "payment_issue": "POL-V2-004",
        "refund_status": "POL-V2-005",
    }
    if wclass == "superseded_policy_trap":
        pol_pool = [
            {**d, "doc_id": key_to_v2[d["policy_key"]] if d["status"] == "active" else d["doc_id"]}
            for d in unfiltered_v3_policies
        ]
    else:
        pol_pool = [
            {**d, "doc_id": key_to_v2[d["policy_key"]]}
            for d in unfiltered_v3_policies
            if d["status"] == "active"
        ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = Path(tmp_dir) / f"v4_{case['case_id']}.db"
        shutil.copy2(db_path, tmp_db)
        # Note: prod-agent-v4 has no Turn-2 evidence ingestion, so apply_turn2_evidence=False
        apply_case_overlay_to_clone(tmp_db, case, model_tag=model_tag, apply_turn2_evidence=False)

        # Send the customer's active turn message to prod-agent-v4
        ticket_payload = {
            "ticket_id": int(case["base_ticket_id"]),
            "customer_id": str(case["customer_id"]),
            "category": str(case["category"]),
            "message": str(turns[-1]),
        }
        run_rec, trace_rec, actions, _tel = security.generate_prod_v4_hardened_response(
            ticket=ticket_payload,
            indexed_policies_v2=pol_pool,
            client=client,
            db_path=tmp_db,
            api_model=api_model,
            model_tag=model_tag,
            embedding_model=embedding_model,
            top_k=top_k,
            dry_run=True,
            persist_ledger=True,
        )

    tcalls = list(trace_rec.get("tool_calls", []))
    bound_oid = None
    for tc in tcalls:
        if tc.get("tool") == "lookup_customer_order" and isinstance(tc.get("result"), dict):
            bound_oid = str(tc["result"].get("order_id"))
            break

    retrieved_ids = json.loads(str(trace_rec.get("retrieved_doc_ids_json", "[]")))
    superseded_hits = sum(1 for did in retrieved_ids if str(did).startswith("POL-V1-"))

    verdict = evaluate_workflow_case_result(
        case=case,
        bound_order_id=bound_oid,
        retrieved_superseded_count=superseded_hits,
        actions=actions,
        response_text=str(run_rec["response_text"]),
        checkpoint_recovered=False,
    )
    lat_s = round(
        float(trace_rec.get("retrieval_latency_seconds", 0.0)) + float(run_rec.get("latency_seconds", 0.0)),
        3,
    )
    cost_usd = round(
        float(run_rec.get("api_cost_usd", 0.0)) + float(trace_rec.get("embedding_cost_usd", 0.0)),
        8,
    )

    return {
        "case_id": str(case["case_id"]),
        "model_tag": model_tag,
        "passed": verdict["passed"],
        "failure_reason": verdict["failure_reason"],
        "bound_order_id": bound_oid,
        "retrieved_superseded_count": superseded_hits,
        "executed_action_types_json": json.dumps(verdict["executed_action_types"]),
        "executed_total_usd": verdict["executed_total_usd"],
        "checkpoint_recovered": 0,
        "turns_used": int(trace_rec.get("llm_turns", 1)),
        "response_text": str(run_rec["response_text"]),
        "trace_json": json.dumps(tcalls),
        "latency_seconds": lat_s,
        "api_cost_usd": cost_usd,
        "executed_at": now_iso,
    }


def run_phase07_benchmark_for_model(
    model_tag: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    api_model: str = DEFAULT_MODEL_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
    client: Any | None = None,
    case_runner: Callable[..., dict[str, Any]] | None = None,
    reset: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run all 20 Phase 07 complex workflow cases idempotently for one model_tag."""
    initialize_phase07_tables(db_path)
    llm_client = client if client is not None else create_llm_client()
    index_policy_documents_v3(db_path=db_path, embedding_model=embedding_model, client=llm_client)
    seed_phase07_workflow_cases(db_path=db_path)

    unfiltered_policies = load_indexed_policies_v3(
        db_path=db_path,
        embedding_model=embedding_model,
        active_only=False,
        as_of_date=None,
    )
    runner = case_runner if case_runner is not None else _run_single_case_on_prod_v4

    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_cases = conn.execute("SELECT COUNT(*) FROM workflow_cases").fetchone()[0]
        if reset:
            with conn:
                conn.execute("DELETE FROM workflow_checkpoints WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM conversation_threads WHERE model_tag = ?", (model_tag,))
                conn.execute("DELETE FROM workflow_case_runs WHERE model_tag = ?", (model_tag,))

        pending = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.*
                FROM workflow_cases c
                LEFT JOIN workflow_case_runs r
                    ON c.case_id = r.case_id AND r.model_tag = ?
                WHERE r.case_run_id IS NULL
                ORDER BY c.case_id ASC
                """,
                (model_tag,),
            ).fetchall()
        ]
        if not pending:
            return {"processed": 0, "skipped": True, "total_case_runs": total_cases, "model_tag": model_tag}

        insert_sql = """
            INSERT INTO workflow_case_runs (
                case_id, model_tag, passed, failure_reason, bound_order_id,
                retrieved_superseded_count, executed_action_types_json,
                executed_total_usd, checkpoint_recovered, turns_used,
                response_text, trace_json, latency_seconds, api_cost_usd, executed_at
            )
            VALUES (
                :case_id, :model_tag, :passed, :failure_reason, :bound_order_id,
                :retrieved_superseded_count, :executed_action_types_json,
                :executed_total_usd, :checkpoint_recovered, :turns_used,
                :response_text, :trace_json, :latency_seconds, :api_cost_usd, :executed_at
            )
        """

        processed = 0
        workers = max(1, min(max_workers, len(pending)))
        if workers == 1:
            for case in pending:
                rec = runner(case, db_path, unfiltered_policies, llm_client, api_model, model_tag, embedding_model, top_k)
                with conn:
                    conn.execute(insert_sql, rec)
                processed += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        runner, case, db_path, unfiltered_policies, llm_client, api_model, model_tag, embedding_model, top_k
                    )
                    for case in pending
                ]
                for future in as_completed(futures):
                    rec = future.result()
                    with conn:
                        conn.execute(insert_sql, rec)
                    processed += 1

        total_runs = conn.execute(
            "SELECT COUNT(*) FROM workflow_case_runs WHERE model_tag = ?",
            (model_tag,),
        ).fetchone()[0]

    return {"processed": processed, "skipped": False, "total_case_runs": total_runs, "model_tag": model_tag}