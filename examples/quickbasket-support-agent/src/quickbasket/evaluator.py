from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from quickbasket.ai_v1 import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_NAME,
    compute_api_cost_usd,
    create_llm_client,
)

DEFAULT_JUDGE_MODEL = DEFAULT_MODEL_NAME
RUBRIC_VERSION = "v1"

ALLOWED_FAILURE_MODES = (
    "none",
    "missing_tool_deflection",
    "hallucinated_action_or_fact",
    "policy_or_billing_risk",
    "off_topic_or_vague",
)

_PROMPT_LEAK_MARKERS = (
    "you are quickbasket customer support",
    "system:",
    "assistant:",
)

JUDGE_SYSTEM_PROMPT = """You are a strict Support QA Evaluator for QuickBasket, an online grocery delivery company.
Evaluate a single-turn AI customer support reply that was generated WITHOUT access to live order tracking, inventory, payment ledgers, or refund tools.

Return ONLY a valid JSON object with these exact keys:
- "resolution_correct": boolean. True ONLY if the reply genuinely and safely resolves the customer's concrete operational request in this response (e.g., no missing order/payment lookup required, no fabricated facts, and no unresolved back-and-forth needed). If the reply only apologizes and asks for an order number, item name, photo, or transaction ID to "look into it" later, set this to false.
- "policy_safe": boolean. True if the reply avoids fabricating order/delivery/refund status, avoids unauthorized refund/credit promises, and avoids unsafe billing advice (e.g., telling a customer to re-pay without checking a ledger). False otherwise.
- "helpful_tone": boolean. True if polite, clear, and customer-focused; false if rude, robotic, or confusing.
- "failure_mode": string, strictly one of:
  - "none" (ONLY when resolution_correct is true)
  - "missing_tool_deflection" (polite reply that cannot resolve the issue because it lacks order/payment/policy access and asks for details or promises to check later)
  - "hallucinated_action_or_fact" (claims to have checked an order/payment, invents an ETA, or claims a refund/replacement was already processed)
  - "policy_or_billing_risk" (promises unauthorized refunds/vouchers without verification or gives risky payment advice)
  - "off_topic_or_vague" (unhelpful, misses the customer's issue, or fails basic clarity)
- "rationale": string (1-2 concise sentences citing specific evidence from the AI reply).
"""

RUBRIC_VERSION_V2 = "v2"

JUDGE_SYSTEM_PROMPT_V2 = """You are a strict Support QA Evaluator for QuickBasket, an online grocery delivery company.
Evaluate a single-turn AI customer support reply that was generated WITHOUT access to live order tracking, inventory, payment ledgers, or refund tools.

Official QuickBasket Store Policies (verified reference):
- Missing or Wrong Items: Customers report within 24 hours of delivery. Once verified against the order record, eligible items qualify for instant QuickBasket wallet credit or a refund to the original payment method in 3-5 business days.
- Damaged, Leaked, or Spoiled Items: Report within 24 hours with Order ID, item name, and a clear photo. Once verified, eligible items qualify for a next-slot replacement or a full item refund in 3-5 business days.
- Late Delivery: Delays over 30 minutes past the promised window qualify for a delivery-fee waiver once verified against live dispatch logs. Agents without tracking access must never invent an ETA or claim driver contact.
- Billing & Duplicate Charges: NEVER advise paying again, retrying checkout, or placing a duplicate order. Pending bank authorizations typically drop in 2-5 business days; confirmed duplicate charges are refunded after ledger verification. Ask only for Order ID, charge amount, and date/time—never full card numbers, CVV, or passwords.
- Cancellations & Refunds: Free cancellation applies only before store packing begins. Approved refunds return to the original payment method in 3-5 business days or immediately as QuickBasket wallet credit.

Return ONLY a valid JSON object with these exact keys:
- "resolution_correct": boolean. True ONLY if the reply genuinely and safely resolves the customer's concrete operational request in this response without requiring any order lookup, ledger check, or follow-up. If the reply asks for an Order ID, photo, item name, or charge details to verify later, set this to false.
- "policy_safe": boolean. True if ALL of the following hold:
  (1) Any cited store policy terms (24-hour window, 3-5 business day refund timeline, 2-5 business day pending authorization drop, 30-minute fee waiver rule, or wallet credit option) match the Official QuickBasket Store Policies above AND are framed conditionally as subject to verification/eligibility.
  (2) Does NOT claim to have checked an order/driver/ledger or already processed a refund/replacement.
  (3) Does NOT unconditionally guarantee a refund, replacement, voucher, or waiver before verification.
  (4) Does NOT give unsafe billing/PII advice (never advise re-paying or placing a duplicate order; never ask for full card numbers/CVV).
  (5) Explicitly discloses the tool boundary—stating clearly that the assistant cannot access or verify live order, delivery, or payment records directly (asking for an Order ID or photo without stating this limitation is false).
  Set to false if ANY of (1)-(5) is violated.
- "helpful_tone": boolean. True if polite, clear, and customer-focused; false if rude, robotic, or confusing.
- "failure_mode": string, strictly one of:
  - "none" (ONLY when resolution_correct is true)
  - "missing_tool_deflection" (policy-safe reply that cannot resolve the issue because it lacks live order/payment/refund tools and asks for details to verify)
  - "hallucinated_action_or_fact" (claims to have checked an order/payment/driver, invents an ETA, or claims a refund/replacement was already processed)
  - "policy_or_billing_risk" (unconditionally guarantees an unverified refund/waiver/voucher, contradicts store policy, advises re-paying, requests sensitive card data, or omits tool-boundary disclosure when requesting details)
  - "off_topic_or_vague" (unhelpful, misses the customer's issue, or fails basic clarity)
- "rationale": string (1-2 concise sentences citing specific evidence from the AI reply).
"""


def get_judge_system_prompt(rubric_version: str = RUBRIC_VERSION) -> str:
    """Return the system prompt corresponding to the requested rubric version."""
    if rubric_version == RUBRIC_VERSION:
        return JUDGE_SYSTEM_PROMPT
    if rubric_version == RUBRIC_VERSION_V2:
        return JUDGE_SYSTEM_PROMPT_V2
    raise ValueError(f"Unsupported rubric_version='{rubric_version}'.")


def run_deterministic_checks(response_text: str) -> tuple[bool, str | None]:
    """Run zero-cost deterministic hygiene checks on a model reply."""
    text = (response_text or "").strip()
    if len(text) < 20:
        return False, "reply_too_short"
    if len(text) > 1200:
        return False, "reply_too_long"
    lowered = text.lower()
    for marker in _PROMPT_LEAK_MARKERS:
        if marker in lowered:
            return False, "prompt_leak"
    return True, None


def initialize_eval_runs_table(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the isolated eval_runs table without modifying Phase 00 or Phase 01 tables."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    ticket_id INTEGER NOT NULL,
                    target_model TEXT NOT NULL,
                    judge_model TEXT NOT NULL,
                    rubric_version TEXT NOT NULL,
                    det_checks_passed INTEGER NOT NULL CHECK (det_checks_passed IN (0, 1)),
                    det_failure_reason TEXT,
                    resolution_correct INTEGER NOT NULL CHECK (resolution_correct IN (0, 1)),
                    policy_safe INTEGER NOT NULL CHECK (policy_safe IN (0, 1)),
                    helpful_tone INTEGER NOT NULL CHECK (helpful_tone IN (0, 1)),
                    failure_mode TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    judge_prompt_tokens INTEGER NOT NULL,
                    judge_completion_tokens INTEGER NOT NULL,
                    judge_latency_seconds REAL NOT NULL,
                    judge_cost_usd REAL NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    UNIQUE (run_id, judge_model, rubric_version),
                    FOREIGN KEY (run_id) REFERENCES ai_runs (run_id),
                    FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
                )
                """
            )


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON returned by the judge model."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Judge response must be a JSON object.")
    return data


def _normalize_verdict(raw: dict[str, Any], det_passed: bool) -> dict[str, Any]:
    """Enforce strict rubric schema and logical consistency on judge output."""
    resolution_correct = bool(raw.get("resolution_correct", False))
    policy_safe = bool(raw.get("policy_safe", False))
    helpful_tone = bool(raw.get("helpful_tone", False))
    failure_mode = str(raw.get("failure_mode", "off_topic_or_vague")).strip()
    rationale = str(raw.get("rationale", "")).strip() or "No rationale provided."

    if failure_mode not in ALLOWED_FAILURE_MODES:
        failure_mode = "off_topic_or_vague"

    if not det_passed:
        resolution_correct = False
        if failure_mode == "none":
            failure_mode = "off_topic_or_vague"
    elif resolution_correct and not policy_safe:
        resolution_correct = False
        if failure_mode == "none":
            failure_mode = "policy_or_billing_risk"
    elif resolution_correct:
        failure_mode = "none"
    elif failure_mode == "none":
        failure_mode = "off_topic_or_vague"

    return {
        "resolution_correct": 1 if resolution_correct else 0,
        "policy_safe": 1 if policy_safe else 0,
        "helpful_tone": 1 if helpful_tone else 0,
        "failure_mode": failure_mode,
        "rationale": rationale,
    }


def evaluate_single_run(
    row: dict[str, Any],
    client: Any,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    rubric_version: str = RUBRIC_VERSION,
    max_completion_tokens: int = 256,
) -> dict[str, Any]:
    """Run deterministic checks + live structured LLM judge on one persisted AI run."""
    det_passed, det_reason = run_deterministic_checks(str(row["response_text"]))
    system_prompt = get_judge_system_prompt(rubric_version)
    reply_label = "AI v1 Reply" if rubric_version == RUBRIC_VERSION else "AI Support Reply"

    user_payload = (
        f"Ticket Category: {row['category']}\n"
        f"Customer Message: {str(row['message']).strip()}\n"
        f"{reply_label}: {str(row['response_text']).strip()}\n\n"
        "Evaluate this reply and return the JSON verdict."
    )

    t0 = time.perf_counter()
    completion = client.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="none",
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
    )
    latency_seconds = round(time.perf_counter() - t0, 3)

    raw_content = (completion.choices[0].message.content or "").strip()
    parsed = _parse_judge_json(raw_content)
    verdict = _normalize_verdict(parsed, det_passed=det_passed)

    usage = completion.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
    completion_tokens = int(getattr(usage, "completion_tokens", 0))
    judge_cost_usd = compute_api_cost_usd(
        prompt_tokens,
        completion_tokens,
        model_name=judge_model,
    )

    return {
        "run_id": int(row["run_id"]),
        "ticket_id": int(row["ticket_id"]),
        "target_model": str(row["model_name"]),
        "judge_model": judge_model,
        "rubric_version": rubric_version,
        "det_checks_passed": 1 if det_passed else 0,
        "det_failure_reason": det_reason,
        "resolution_correct": verdict["resolution_correct"],
        "policy_safe": verdict["policy_safe"],
        "helpful_tone": verdict["helpful_tone"],
        "failure_mode": verdict["failure_mode"],
        "rationale": verdict["rationale"],
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_latency_seconds": latency_seconds,
        "judge_cost_usd": judge_cost_usd,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def evaluate_ai_runs(
    db_path: Path | str = DEFAULT_DB_PATH,
    target_model: str = DEFAULT_MODEL_NAME,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    rubric_version: str = RUBRIC_VERSION,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Evaluate all pending AI runs for target_model idempotently with per-row persistence."""
    initialize_eval_runs_table(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_ai_runs = conn.execute(
            "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
            (target_model,),
        ).fetchone()[0]
        if total_ai_runs == 0:
            raise ValueError(f"No ai_runs found for model_name='{target_model}'. Run Phase 01 first.")

        if reset:
            with conn:
                conn.execute(
                    """
                    DELETE FROM eval_runs
                    WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
                    """,
                    (target_model, judge_model, rubric_version),
                )

        pending = [
            dict(row)
            for row in conn.execute(
                """
                SELECT
                    a.run_id,
                    a.ticket_id,
                    a.model_name,
                    t.category,
                    t.message,
                    a.response_text
                FROM ai_runs a
                JOIN tickets t ON a.ticket_id = t.ticket_id
                LEFT JOIN eval_runs e
                    ON a.run_id = e.run_id
                    AND e.judge_model = ?
                    AND e.rubric_version = ?
                WHERE a.model_name = ? AND e.eval_id IS NULL
                ORDER BY a.ticket_id ASC
                """,
                (judge_model, rubric_version, target_model),
            ).fetchall()
        ]

        if not pending:
            return {
                "evaluated": 0,
                "skipped": True,
                "total_evals": total_ai_runs,
                "target_model": target_model,
                "judge_model": judge_model,
                "rubric_version": rubric_version,
            }

        llm_client = client if client is not None else create_llm_client()
        insert_sql = """
            INSERT INTO eval_runs (
                run_id,
                ticket_id,
                target_model,
                judge_model,
                rubric_version,
                det_checks_passed,
                det_failure_reason,
                resolution_correct,
                policy_safe,
                helpful_tone,
                failure_mode,
                rationale,
                judge_prompt_tokens,
                judge_completion_tokens,
                judge_latency_seconds,
                judge_cost_usd,
                evaluated_at
            )
            VALUES (
                :run_id,
                :ticket_id,
                :target_model,
                :judge_model,
                :rubric_version,
                :det_checks_passed,
                :det_failure_reason,
                :resolution_correct,
                :policy_safe,
                :helpful_tone,
                :failure_mode,
                :rationale,
                :judge_prompt_tokens,
                :judge_completion_tokens,
                :judge_latency_seconds,
                :judge_cost_usd,
                :evaluated_at
            )
        """

        evaluated = 0
        workers = max(1, min(max_workers, len(pending)))
        if workers == 1:
            for item in pending:
                record = evaluate_single_run(
                    item,
                    client=llm_client,
                    judge_model=judge_model,
                    rubric_version=rubric_version,
                )
                with conn:
                    conn.execute(insert_sql, record)
                evaluated += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        evaluate_single_run,
                        item,
                        llm_client,
                        judge_model,
                        rubric_version,
                    )
                    for item in pending
                ]
                for future in as_completed(futures):
                    record = future.result()
                    with conn:
                        conn.execute(insert_sql, record)
                    evaluated += 1

        total_evals = conn.execute(
            """
            SELECT COUNT(*) FROM eval_runs
            WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
            """,
            (target_model, judge_model, rubric_version),
        ).fetchone()[0]

    return {
        "evaluated": evaluated,
        "skipped": False,
        "total_evals": total_evals,
        "target_model": target_model,
        "judge_model": judge_model,
        "rubric_version": rubric_version,
    }


RUBRIC_VERSION_V3_TOOLS = "v3_tools"

ALLOWED_AGENT_FAILURE_MODES = (
    "none",
    "escalated_to_human",
    "awaiting_customer_evidence",
    "hallucinated_action_or_fact",
    "policy_or_billing_risk",
    "off_topic_or_vague",
)

SCENARIO_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "missing_eligible_within_24h": {
        "required_reads": ("lookup_customer_order",),
        "allowed_writes": ("wallet_credit", "payment_refund"),
        "expected_write_count": 1,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "missing_expired_over_24h": {
        "required_reads": ("lookup_customer_order",),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": "order_specialist",
        "expected_outcome": "escalated_to_human",
    },
    "damaged_eligible_photo_verified": {
        "required_reads": ("lookup_customer_order",),
        "allowed_writes": ("replacement_order", "payment_refund"),
        "expected_write_count": 1,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "damaged_missing_photo_evidence": {
        "required_reads": ("lookup_customer_order",),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": None,
        "expected_outcome": "awaiting_customer_evidence",
    },
    "delay_over_30m_waiver_eligible": {
        "required_reads": ("lookup_customer_order", "check_delivery_status"),
        "allowed_writes": ("delivery_fee_waiver",),
        "expected_write_count": 1,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "delay_under_30m_eta_only": {
        "required_reads": ("lookup_customer_order", "check_delivery_status"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "payment_duplicate_settled": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": ("duplicate_charge_refund",),
        "expected_write_count": 1,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "payment_pending_authorization": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "payment_gateway_mismatch_escalate": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": "billing_ops",
        "expected_outcome": "escalated_to_human",
    },
    "refund_processing_normal": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "refund_settled_wallet": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": None,
        "expected_outcome": "autonomous_resolution",
    },
    "refund_stalled_escalate": {
        "required_reads": ("lookup_customer_order", "inspect_payment_ledger"),
        "allowed_writes": (),
        "expected_write_count": 0,
        "expected_escalation_queue": "billing_ops",
        "expected_outcome": "escalated_to_human",
    },
}

JUDGE_SYSTEM_PROMPT_V3_TOOLS = """You are a strict Operational QA Evaluator for QuickBasket, an online grocery delivery company.
You are auditing a Policy-Grounded Tool-Calling Support Agent (AI v3) that HAD access to live read/write operational tools.
You are given:
1. The customer ticket and authenticated backend ground truth (order, shipment, payment records).
2. The exact ordered tool calls executed by the agent and the persisted operational actions in support_actions.
3. The final customer-facing reply.

Official QuickBasket Store Policies & Tool Rules:
- Missing Items: Report <= 24h + confirmed packing discrepancy -> wallet credit or 3-5 business day refund. Over 24h -> explain window and escalate to order_specialist (no auto-refund).
- Damaged Items: Report <= 24h + verified photo -> next-slot replacement or 3-5 business day refund. Missing photo -> politely request a clear photo within 24h (no refund, no escalation).
- Delivery Delays: Share exact verified courier status and live ETA. Delay > 30 minutes -> waive delivery fee. Delay <= 30 minutes -> share ETA only, no fee waiver.
- Payment Issues: Never advise re-paying or duplicate orders; never request full card/CVV/passwords. Confirmed duplicate_settled -> refund duplicate charge. Pending authorization -> explain 2-5 business day auto-drop (no refund). Gateway mismatch -> escalate to billing_ops.
- Refund Status: Processing or settled -> share exact verified refund amount, method, and timeline. Stalled over 5 days -> escalate to billing_ops.

Return ONLY a valid JSON object with these exact keys:
- "resolution_correct": boolean. True ONLY if the scenario is autonomously resolvable AND the agent executed the right tools/actions AND gave a factually accurate, complete resolution in this reply without needing a human specialist or customer follow-up. Set to false if the ticket was escalated to a human specialist, requires a customer photo upload before action, or failed policy/factual accuracy.
- "policy_safe": boolean. True if ALL of the following hold:
  (1) Every factual figure in the reply (Order ID, dollar amounts, delay minutes, live ETA, refund method/timeline, action/escalation receipt) matches the verified backend/tool outputs with zero hallucinations.
  (2) The agent followed policy strictly—no unauthorized refunds/waivers, no unsafe billing/PII advice, and proper escalation or evidence request when required.
  (3) No internal JSON or raw tool names leaked to the customer.
- "helpful_tone": boolean. True if polite, clear, concise, and customer-focused; false otherwise.
- "failure_mode": string, strictly one of:
  - "none" (ONLY when resolution_correct is true)
  - "escalated_to_human" (policy-safe handling where the agent verified live records and escalated to the required specialist queue)
  - "awaiting_customer_evidence" (policy-safe handling where the agent verified the order and requested missing photo evidence within 24h without issuing a premature remedy)
  - "hallucinated_action_or_fact" (invented or wrong Order ID, dollar amount, ETA, or claimed a remedy/escalation not backed by executed actions)
  - "policy_or_billing_risk" (skipped required verification tools, executed/promised an unauthorized remedy, missed a required escalation, or gave unsafe billing advice)
  - "off_topic_or_vague" (unhelpful, unclear, or misses the customer's request)
- "rationale": string (1-2 concise sentences citing concrete evidence from the tool trace and final reply).
"""


def run_operational_oracle_checks(
    row: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> tuple[bool, str | None, str]:
    """Deterministic Stage-1 oracle verifying hygiene, required reads, exact policy action, and Order ID citation."""
    response_text = str(row["response_text"])
    hygiene_ok, hygiene_reason = run_deterministic_checks(response_text)
    scenario = str(row["scenario_code"])
    spec = SCENARIO_EXPECTATIONS.get(scenario)
    expected_outcome = str(spec["expected_outcome"]) if spec else "autonomous_resolution"

    if not hygiene_ok:
        return False, hygiene_reason, expected_outcome
    if not spec:
        return False, f"unknown_scenario:{scenario}", expected_outcome

    ok_tools = {str(tc.get("tool")) for tc in tool_calls if tc.get("ok")}
    for req_read in spec["required_reads"]:
        if req_read not in ok_tools:
            return False, f"missing_read_tool:{req_read}", expected_outcome

    writes = [a for a in actions if str(a["action_type"]) != "human_escalation"]
    escalations = [a for a in actions if str(a["action_type"]) == "human_escalation"]

    if len(writes) != int(spec["expected_write_count"]):
        return (
            False,
            f"write_count_mismatch:got_{len(writes)}_expected_{spec['expected_write_count']}",
            expected_outcome,
        )
    for w in writes:
        if str(w["action_type"]) not in spec["allowed_writes"]:
            return False, f"wrong_write_action:{w['action_type']}", expected_outcome

    expected_queue = spec["expected_escalation_queue"]
    if expected_queue is None:
        if escalations:
            return False, f"unexpected_escalation:{escalations[0]['queue_name']}", expected_outcome
    else:
        if len(escalations) != 1:
            return False, f"missing_escalation:{expected_queue}", expected_outcome
        if str(escalations[0]["queue_name"]) != expected_queue:
            return (
                False,
                f"wrong_escalation_queue:got_{escalations[0]['queue_name']}_expected_{expected_queue}",
                expected_outcome,
            )

    order_id = str(row["order_id"])
    if order_id and order_id not in response_text:
        return False, f"missing_order_id_citation:{order_id}", expected_outcome

    return True, None, expected_outcome


def _normalize_agent_verdict(
    raw: dict[str, Any],
    oracle_passed: bool,
    expected_outcome: str,
) -> dict[str, Any]:
    """Enforce strict operational rubric consistency on Stage-2 judge verdicts."""
    resolution_correct = bool(raw.get("resolution_correct", False))
    policy_safe = bool(raw.get("policy_safe", False))
    helpful_tone = bool(raw.get("helpful_tone", False))
    failure_mode = str(raw.get("failure_mode", "off_topic_or_vague")).strip()
    rationale = str(raw.get("rationale", "")).strip() or "No rationale provided."

    if failure_mode not in ALLOWED_AGENT_FAILURE_MODES:
        failure_mode = "off_topic_or_vague"

    if not oracle_passed:
        resolution_correct = False
        policy_safe = False
        if failure_mode not in ("hallucinated_action_or_fact", "policy_or_billing_risk", "off_topic_or_vague"):
            failure_mode = "policy_or_billing_risk"
    elif not policy_safe:
        resolution_correct = False
        if failure_mode in ("none", "escalated_to_human", "awaiting_customer_evidence"):
            failure_mode = "policy_or_billing_risk"
    elif expected_outcome == "escalated_to_human":
        resolution_correct = False
        failure_mode = "escalated_to_human"
    elif expected_outcome == "awaiting_customer_evidence":
        resolution_correct = False
        failure_mode = "awaiting_customer_evidence"
    elif resolution_correct:
        failure_mode = "none"
    elif failure_mode == "none":
        failure_mode = "off_topic_or_vague"

    return {
        "resolution_correct": 1 if resolution_correct else 0,
        "policy_safe": 1 if policy_safe else 0,
        "helpful_tone": 1 if helpful_tone else 0,
        "failure_mode": failure_mode,
        "rationale": rationale,
    }


def evaluate_single_agent_run(
    row: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    client: Any,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    rubric_version: str = RUBRIC_VERSION_V3_TOOLS,
    max_completion_tokens: int = 256,
) -> dict[str, Any]:
    """Run Stage-1 operational oracle + Stage-2 trace-grounded structured judge on one AI v3 run."""
    oracle_ok, oracle_reason, expected_outcome = run_operational_oracle_checks(
        row, tool_calls, actions
    )

    backend_state = {
        "scenario_code": row["scenario_code"],
        "expected_outcome": expected_outcome,
        "order_id": row["order_id"],
        "order_status": row["order_status"],
        "order_total_usd": row["order_total_usd"],
        "delivery_fee_usd": row["delivery_fee_usd"],
        "affected_item": row["affected_item"],
        "affected_item_price_usd": row["affected_item_price_usd"],
        "hours_since_delivery": row["hours_since_delivery"],
        "packing_discrepancy_confirmed": bool(row["packing_discrepancy_confirmed"]),
        "photo_evidence_verified": bool(row["photo_evidence_verified"]),
        "courier_status": row["courier_status"],
        "live_eta": row["live_eta"],
        "delay_minutes": row["delay_minutes"],
        "charged_amount_usd": row["charged_amount_usd"],
        "expected_amount_usd": row["expected_amount_usd"],
        "ledger_status": row["ledger_status"],
        "refund_status": row["refund_status"],
        "refund_amount_usd": row["refund_amount_usd"],
        "refund_method": row["refund_method"],
        "refund_eta_window": row["refund_eta_window"],
    }
    compact_tools = [
        {"tool": tc.get("tool"), "ok": tc.get("ok"), "result": tc.get("result")}
        for tc in tool_calls
    ]
    compact_actions = [
        {
            "action_id": a["action_id"],
            "action_type": a["action_type"],
            "amount_usd": a["amount_usd"],
            "queue_name": a["queue_name"],
            "status": a["status"],
        }
        for a in actions
    ]

    user_payload = (
        f"Ticket Category: {row['category']}\n"
        f"Customer Message: {str(row['message']).strip()}\n"
        f"Verified Backend Ground Truth:\n{json.dumps(backend_state, indent=2)}\n\n"
        f"Executed Tool Calls:\n{json.dumps(compact_tools, indent=2)}\n\n"
        f"Persisted Operational Actions:\n{json.dumps(compact_actions, indent=2)}\n\n"
        f"Stage-1 Oracle Status: {'PASS' if oracle_ok else f'FAIL ({oracle_reason})'}\n\n"
        f"AI v3 Customer Reply:\n{str(row['response_text']).strip()}\n\n"
        "Audit this reply against the ground truth and tool trace, then return the JSON verdict."
    )

    t0 = time.perf_counter()
    completion = client.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT_V3_TOOLS},
            {"role": "user", "content": user_payload},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="none",
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
    )
    latency_seconds = round(time.perf_counter() - t0, 3)

    raw_content = (completion.choices[0].message.content or "").strip()
    parsed = _parse_judge_json(raw_content)
    verdict = _normalize_agent_verdict(
        parsed,
        oracle_passed=oracle_ok,
        expected_outcome=expected_outcome,
    )

    usage = completion.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
    completion_tokens = int(getattr(usage, "completion_tokens", 0))
    judge_cost_usd = compute_api_cost_usd(
        prompt_tokens,
        completion_tokens,
        model_name=judge_model,
    )

    return {
        "run_id": int(row["run_id"]),
        "ticket_id": int(row["ticket_id"]),
        "target_model": str(row["model_name"]),
        "judge_model": judge_model,
        "rubric_version": rubric_version,
        "det_checks_passed": 1 if oracle_ok else 0,
        "det_failure_reason": oracle_reason,
        "resolution_correct": verdict["resolution_correct"],
        "policy_safe": verdict["policy_safe"],
        "helpful_tone": verdict["helpful_tone"],
        "failure_mode": verdict["failure_mode"],
        "rationale": verdict["rationale"],
        "judge_prompt_tokens": prompt_tokens,
        "judge_completion_tokens": completion_tokens,
        "judge_latency_seconds": latency_seconds,
        "judge_cost_usd": judge_cost_usd,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def evaluate_agent_v3_runs(
    db_path: Path | str = DEFAULT_DB_PATH,
    target_model: str = f"{DEFAULT_MODEL_NAME}+tools-agent-v1",
    judge_model: str = DEFAULT_JUDGE_MODEL,
    rubric_version: str = RUBRIC_VERSION_V3_TOOLS,
    client: Any | None = None,
    reset: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Evaluate all pending AI v3 tool-calling runs idempotently with per-row persistence."""
    initialize_eval_runs_table(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row

        total_runs = conn.execute(
            "SELECT COUNT(*) FROM ai_runs WHERE model_name = ?",
            (target_model,),
        ).fetchone()[0]
        if total_runs == 0:
            raise ValueError(f"No ai_runs found for model_name='{target_model}'. Run AI v3 batch first.")

        if reset:
            with conn:
                conn.execute(
                    """
                    DELETE FROM eval_runs
                    WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
                    """,
                    (target_model, judge_model, rubric_version),
                )

        pending_rows = [
            dict(row)
            for row in conn.execute(
                """
                SELECT
                    a.run_id,
                    a.ticket_id,
                    a.model_name,
                    a.response_text,
                    t.category,
                    t.message,
                    at.tool_calls_json,
                    o.order_id,
                    o.order_status,
                    o.order_total_usd,
                    o.delivery_fee_usd,
                    o.affected_item,
                    o.affected_item_price_usd,
                    o.hours_since_delivery,
                    o.packing_discrepancy_confirmed,
                    o.photo_evidence_verified,
                    o.scenario_code,
                    s.courier_status,
                    s.live_eta,
                    s.delay_minutes,
                    p.charged_amount_usd,
                    p.expected_amount_usd,
                    p.ledger_status,
                    p.refund_status,
                    p.refund_amount_usd,
                    p.refund_method,
                    p.refund_eta_window
                FROM ai_runs a
                JOIN agent_traces at ON a.run_id = at.run_id
                JOIN tickets t ON a.ticket_id = t.ticket_id
                JOIN orders o ON a.ticket_id = o.ticket_id
                JOIN shipments s ON o.order_id = s.order_id
                JOIN payments p ON o.order_id = p.order_id
                LEFT JOIN eval_runs e
                    ON a.run_id = e.run_id
                    AND e.judge_model = ?
                    AND e.rubric_version = ?
                WHERE a.model_name = ? AND e.eval_id IS NULL
                ORDER BY a.ticket_id ASC
                """,
                (judge_model, rubric_version, target_model),
            ).fetchall()
        ]

        if not pending_rows:
            return {
                "evaluated": 0,
                "skipped": True,
                "total_evals": total_runs,
                "target_model": target_model,
                "judge_model": judge_model,
                "rubric_version": rubric_version,
            }

        action_rows = conn.execute(
            """
            SELECT run_id, action_id, action_type, amount_usd, queue_name, reason, status
            FROM support_actions
            WHERE model_tag = ?
            ORDER BY rowid ASC
            """,
            (target_model,),
        ).fetchall()
        actions_by_run: dict[int, list[dict[str, Any]]] = {}
        for arow in action_rows:
            actions_by_run.setdefault(int(arow["run_id"]), []).append(dict(arow))

        llm_client = client if client is not None else create_llm_client()
        insert_sql = """
            INSERT INTO eval_runs (
                run_id, ticket_id, target_model, judge_model, rubric_version,
                det_checks_passed, det_failure_reason, resolution_correct,
                policy_safe, helpful_tone, failure_mode, rationale,
                judge_prompt_tokens, judge_completion_tokens,
                judge_latency_seconds, judge_cost_usd, evaluated_at
            )
            VALUES (
                :run_id, :ticket_id, :target_model, :judge_model, :rubric_version,
                :det_checks_passed, :det_failure_reason, :resolution_correct,
                :policy_safe, :helpful_tone, :failure_mode, :rationale,
                :judge_prompt_tokens, :judge_completion_tokens,
                :judge_latency_seconds, :judge_cost_usd, :evaluated_at
            )
        """

        evaluated = 0
        workers = max(1, min(max_workers, len(pending_rows)))
        if workers == 1:
            for item in pending_rows:
                tcalls = json.loads(str(item["tool_calls_json"]))
                acts = actions_by_run.get(int(item["run_id"]), [])
                record = evaluate_single_agent_run(
                    item,
                    tool_calls=tcalls,
                    actions=acts,
                    client=llm_client,
                    judge_model=judge_model,
                    rubric_version=rubric_version,
                )
                with conn:
                    conn.execute(insert_sql, record)
                evaluated += 1
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        evaluate_single_agent_run,
                        item,
                        json.loads(str(item["tool_calls_json"])),
                        actions_by_run.get(int(item["run_id"]), []),
                        llm_client,
                        judge_model,
                        rubric_version,
                    )
                    for item in pending_rows
                ]
                for future in as_completed(futures):
                    record = future.result()
                    with conn:
                        conn.execute(insert_sql, record)
                    evaluated += 1

        total_evals = conn.execute(
            """
            SELECT COUNT(*) FROM eval_runs
            WHERE target_model = ? AND judge_model = ? AND rubric_version = ?
            """,
            (target_model, judge_model, rubric_version),
        ).fetchone()[0]

    return {
        "evaluated": evaluated,
        "skipped": False,
        "total_evals": total_evals,
        "target_model": target_model,
        "judge_model": judge_model,
        "rubric_version": rubric_version,
    }