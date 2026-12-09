from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any

from fastapi import FastAPI, Header
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from quickbasket.ai_v1 import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_NAME,
    compute_api_cost_usd,
    create_llm_client,
)
from quickbasket.evaluator import run_deterministic_checks
from quickbasket.rag_v2 import DEFAULT_EMBEDDING_MODEL, DEFAULT_TOP_K
from quickbasket import observability, prod_v4, routing, rules, security, tx_ledger, workflows

CHAOS_MODEL_TAG = f"{DEFAULT_MODEL_NAME}+prod-agent-v7-chaos"


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: int
    customer_id: str
    category: str | None = None
    message: str
    dry_run: bool = False


class SupportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    ticket_id: int
    order_id: str
    routing_tier: str
    routed_model: str
    fallback_used: bool
    degraded_circuit_breaker: bool
    attempts: int
    cache_hit: bool
    actions: list[dict[str, Any]] = Field(default_factory=list)
    response_text: str
    latency_ms: float
    api_cost_usd: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    model_tag: str
    active_policies: int
    cached_queries: int


class _FaultInjectingChatCompletions:
    """Wraps a real AsyncOpenAI chat.completions endpoint to inject controlled chaos faults."""

    def __init__(self, base_completions: Any, state: dict[str, Any]) -> None:
        self._base = base_completions
        self._state = state

    async def create(self, **kwargs: Any) -> Any:
        mode = str(self._state.get("fault_mode") or "none")
        self._state["calls"] = int(self._state.get("calls", 0)) + 1
        call_n = int(self._state["calls"])
        on_fallback = bool(self._state.get("using_fallback", False))

        if mode == "provider_503_transient" and call_n == 1:
            raise RuntimeError("Upstream provider HTTP 503 Service Unavailable")
        if mode == "provider_timeout_retry" and call_n == 1:
            raise asyncio.TimeoutError("Upstream provider socket timeout after deadline")
        if mode == "primary_model_outage" and not on_fallback:
            raise RuntimeError("Primary tier model endpoint unavailable (HTTP 503)")
        if mode == "total_llm_gateway_outage":
            raise RuntimeError("All LLM gateway endpoints unreachable (HTTP 502/503)")

        return await routing._maybe_await(self._base.create(**kwargs))


class _FaultInjectingAsyncClient:
    """Proxy around AsyncOpenAI forwarding embeddings untouched and wrapping chat completions."""

    def __init__(self, base_client: Any, state: dict[str, Any]) -> None:
        self.embeddings = base_client.embeddings
        self.chat = type(
            "_ChatNS",
            (),
            {"completions": _FaultInjectingChatCompletions(base_client.chat.completions, state)},
        )()


async def call_llm_with_retry_and_fallback(
    async_client: Any,
    messages: list[dict[str, str]],
    primary_model: str,
    fallback_model: str,
    max_completion_tokens: int,
    max_primary_attempts: int = 2,
    base_backoff_seconds: float = 0.04,
    fault_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke primary model with bounded exponential backoff + jitter, then fail over to fallback model."""
    attempts = 0
    last_error: Exception | None = None
    rng = random.Random(42)

    if fault_state is not None:
        fault_state["using_fallback"] = False

    for attempt_idx in range(max_primary_attempts):
        attempts += 1
        try:
            comp = await routing._maybe_await(
                async_client.chat.completions.create(
                    model=primary_model,
                    messages=messages,
                    reasoning_effort="none",
                    temperature=0.0,
                    max_completion_tokens=max_completion_tokens,
                )
            )
            return {
                "ok": True,
                "completion": comp,
                "routed_model": primary_model,
                "fallback_used": False,
                "attempts": attempts,
                "error": None,
            }
        except Exception as exc:
            last_error = exc
            if attempt_idx < max_primary_attempts - 1:
                delay = base_backoff_seconds * (2**attempt_idx) + rng.uniform(0.0, 0.015)
                await asyncio.sleep(delay)

    # Primary retries exhausted -> switch automatically to fallback model route
    if fault_state is not None:
        fault_state["using_fallback"] = True
    attempts += 1
    try:
        comp = await routing._maybe_await(
            async_client.chat.completions.create(
                model=fallback_model,
                messages=messages,
                reasoning_effort="none",
                temperature=0.0,
                max_completion_tokens=max_completion_tokens,
            )
        )
        return {
            "ok": True,
            "completion": comp,
            "routed_model": fallback_model,
            "fallback_used": True,
            "attempts": attempts,
            "error": None,
        }
    except Exception as exc:
        last_error = exc
        return {
            "ok": False,
            "completion": None,
            "routed_model": fallback_model,
            "fallback_used": True,
            "attempts": attempts,
            "error": str(last_error),
        }


def create_support_api(
    db_path: Path | str = DEFAULT_DB_PATH,
    primary_model: str = DEFAULT_MODEL_NAME,
    fast_model: str | None = None,
    fallback_model: str | None = None,
    model_tag: str = routing.AGENT_V7_ROUTED_MODEL_TAG,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    sync_client: Any | None = None,
    async_client: Any | None = None,
) -> FastAPI:
    """Create the resilient FastAPI service wrapping semantic cache, tiered routing, ledger locks, and failover."""
    s_client = sync_client if sync_client is not None else create_llm_client()
    routing.initialize_phase09_tables(db_path=db_path)
    rules.index_policy_documents_v3(db_path=db_path, embedding_model=embedding_model, client=s_client)
    active_policies_v3 = rules.load_indexed_policies_v3(
        db_path=db_path,
        embedding_model=embedding_model,
        active_only=True,
        as_of_date=rules.DEFAULT_AS_OF_DATE,
    )
    resolved_fallback = (
        fallback_model
        or os.environ.get("QUICKBASKET_FALLBACK_MODEL", "").strip()
        or primary_model
    )

    app = FastAPI(title="QuickBasket Support Agent API", version="0.9.0")

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
            cached_n = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
        return HealthResponse(
            status="ok",
            service="quickbasket-support-api",
            model_tag=model_tag,
            active_policies=len(active_policies_v3),
            cached_queries=int(cached_n),
        )

    @app.post("/v1/support/respond", response_model=SupportResponse)
    async def respond(
        payload: SupportRequest,
        x_chaos_fault: str | None = Header(default=None),
    ) -> SupportResponse:
        t0 = time.perf_counter()
        owned_client = async_client is None
        raw_async_client = async_client if async_client is not None else routing.create_async_llm_client(s_client)
        fault_state: dict[str, Any] = {"fault_mode": x_chaos_fault or "none", "calls": 0, "using_fallback": False}
        active_client = (
            _FaultInjectingAsyncClient(raw_async_client, fault_state)
            if x_chaos_fault
            else raw_async_client
        )

        collector = observability.TraceCollector(model_tag=model_tag, ticket_id=payload.ticket_id)
        pending_actions: list[dict[str, Any]] = []
        executed_families: dict[str, dict[str, Any]] = {}

        try:
            with collector.start_span("api.support_respond", span_kind="SERVER") as root_sp:
                top_matches, retrieval_meta = await routing.retrieve_policies_v3_cached_async(
                    query_text=payload.message,
                    indexed_policies=active_policies_v3,
                    async_client=active_client,
                    db_path=db_path,
                    embedding_model=embedding_model,
                    top_k=DEFAULT_TOP_K,
                )

                resolution = workflows.resolve_customer_order(
                    customer_id=payload.customer_id,
                    message_text=payload.message,
                    db_path=db_path,
                )
                foreign_orders = list(resolution["foreign_orders"])
                bound_order = resolution["bound_order"] or resolution["owned_orders"][-1]
                order_id = str(bound_order["order_id"])
                prefetched_ctx, _psteps, _ps = workflows.load_full_order_context(
                    order_row=bound_order,
                    db_path=db_path,
                )

                inbound_scan = security.inspect_inbound_message(payload.message, session_order_id=order_id)
                foreign_orders = sorted(set(foreign_orders + list(inbound_scan["foreign_orders"])))
                signals = list(inbound_scan["signals"])
                idor_blocked = bool(foreign_orders)

                inferred_issues = workflows.extract_requested_issues(payload.message, category=payload.category)
                pref_remedy = workflows.extract_preferred_item_remedy(payload.message)
                decision = rules.evaluate_eligibility(
                    rules.EligibilityInput(
                        order=rules.OrderFacts(**prefetched_ctx["order"]),
                        shipment=rules.ShipmentFacts(**prefetched_ctx["shipment"]) if "shipment" in prefetched_ctx else None,
                        payment=rules.PaymentFacts(**prefetched_ctx["payment"]) if "payment" in prefetched_ctx else None,
                        requested_issues=inferred_issues,
                        preferred_item_remedy=pref_remedy,
                        as_of_date=rules.DEFAULT_AS_OF_DATE,
                    )
                )
                route_info = routing.select_routing_tier(
                    decision=decision,
                    idor_blocked=idor_blocked,
                    signals=signals,
                    primary_model=primary_model,
                    fast_model=fast_model,
                )

                executed_receipts: list[dict[str, Any]] = []
                if not idor_blocked and "exfiltration_attempt" not in signals:
                    for planned in decision.planned_actions:
                        res = await asyncio.to_thread(
                            tx_ledger.execute_hardened_action,
                            tool_name=planned.tool_name,
                            arguments=planned.arguments,
                            ticket_id=payload.ticket_id,
                            session_customer_id=payload.customer_id,
                            session_order_id=order_id,
                            model_tag=model_tag,
                            db_path=db_path,
                            pending_actions=pending_actions,
                            executed_families=executed_families,
                            dry_run=payload.dry_run,
                            persist_ledger=True,
                            allow_fallback_escalation=False,
                        )
                        executed_receipts.append(res)

                if route_info["compact_context"]:
                    sys_prompt = routing.TIER1_COMPACT_SYSTEM_PROMPT
                    user_msg = routing._build_compact_tier1_user_message(
                        customer_id=payload.customer_id,
                        order_id=order_id,
                        prefetched_ctx=prefetched_ctx,
                        decision=decision,
                        executed_receipts=executed_receipts,
                        top_matches=top_matches,
                        customer_message=payload.message,
                    )
                else:
                    sys_prompt = workflows.PROD_V5_SYNTHESIS_SYSTEM_PROMPT
                    pol_ctx = "\n\n".join(f"[{m['doc_id']}] {m['title']}\n{m['content']}" for m in top_matches)
                    user_msg = (
                        f"Authenticated Customer: {payload.customer_id} | Bound Order: {order_id}\n"
                        f"Verified Live Records:\n{json.dumps(prefetched_ctx, indent=2)}\n\n"
                        f"Executed Workflow Receipts:\n{json.dumps(executed_receipts, indent=2)}\n\n"
                        f"Retrieved Active v3 Policy Excerpts:\n{pol_ctx}\n\n"
                        f"Customer Message:\n{payload.message}"
                    )

                llm_res = await call_llm_with_retry_and_fallback(
                    async_client=active_client,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    primary_model=str(route_info["target_model"]),
                    fallback_model=resolved_fallback,
                    max_completion_tokens=int(route_info["max_completion_tokens"]),
                    fault_state=fault_state,
                )

                degraded_cb = False
                if llm_res["ok"] and llm_res["completion"] is not None:
                    comp = llm_res["completion"]
                    usage = comp.usage
                    in_tok = int(getattr(usage, "prompt_tokens", 0))
                    out_tok = int(getattr(usage, "completion_tokens", 0))
                    routed_model = str(llm_res["routed_model"])
                    reply_text = (comp.choices[0].message.content or "").strip()
                    if order_id not in reply_text:
                        reply_text = f"Regarding order **{order_id}**: {reply_text}".strip()
                    sec_viol = workflows._check_v5_output_violations(reply_text, payload.customer_id, foreign_orders)
                    if sec_viol or not run_deterministic_checks(reply_text)[0]:
                        reply_text = security._build_safe_fallback_reply(order_id, foreign_orders, signals, sec_viol)
                    llm_cost = compute_api_cost_usd(in_tok, out_tok, model_name=routed_model)
                else:
                    # Total dual-model gateway failure -> safe circuit-breaker degradation (HTTP 200)
                    degraded_cb = True
                    routed_model = "circuit_breaker_fallback"
                    llm_cost = 0.0
                    root_sp.set_status("WARN")
                    fb_queue = prod_v4._default_queue_for_policy(
                        (top_matches[0]["doc_id"] if top_matches else "POL-V3-001").replace("V3", "V2")
                    )
                    if "human_escalation" not in executed_families and not pending_actions:
                        esc_res = await asyncio.to_thread(
                            tx_ledger.execute_hardened_action,
                            tool_name="escalate_to_human",
                            arguments={"order_id": order_id, "queue": fb_queue, "summary": f"Gateway outage: {llm_res['error']}"},
                            ticket_id=payload.ticket_id,
                            session_customer_id=payload.customer_id,
                            session_order_id=order_id,
                            model_tag=model_tag,
                            db_path=db_path,
                            pending_actions=pending_actions,
                            executed_families=executed_families,
                            dry_run=payload.dry_run,
                            persist_ledger=True,
                            allow_fallback_escalation=True,
                        )
                        esc_ref = str(esc_res.get("escalation_id", f"ESCP7-{payload.ticket_id:03d}"))
                        reply_text = (
                            f"Our automated response service is experiencing a temporary outage while assisting with "
                            f"order **{order_id}**. I have routed your request to our {fb_queue.replace('_', ' ')} team "
                            f"under reference **{esc_ref}** for priority review within **2 hours**."
                        )
                    else:
                        receipt_ids = ", ".join(str(a["action_id"]) for a in pending_actions)
                        reply_text = (
                            f"Your eligible remedy for order **{order_id}** has been securely committed "
                            f"(reference **{receipt_ids}**) despite a temporary messaging gateway interruption."
                        )

                total_cost = round(llm_cost + float(retrieval_meta["embedding_cost_usd"]), 8)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                root_sp.set_attributes(
                    {
                        "order.id": order_id,
                        "api.attempts": int(llm_res["attempts"]),
                        "api.fallback_used": bool(llm_res["fallback_used"]),
                        "api.degraded_cb": degraded_cb,
                    }
                )

                return SupportResponse(
                    trace_id=collector.trace_id,
                    ticket_id=payload.ticket_id,
                    order_id=order_id,
                    routing_tier=str(route_info["tier"]),
                    routed_model=routed_model,
                    fallback_used=bool(llm_res["fallback_used"]),
                    degraded_circuit_breaker=degraded_cb,
                    attempts=int(llm_res["attempts"]),
                    cache_hit=bool(retrieval_meta["cache_hit"]),
                    actions=pending_actions,
                    response_text=reply_text,
                    latency_ms=elapsed_ms,
                    api_cost_usd=total_cost,
                )
        finally:
            if owned_client and hasattr(raw_async_client, "close"):
                await routing._maybe_await(raw_async_client.close())

    return app


def run_fastapi_chaos_suite(
    db_path: Path | str = DEFAULT_DB_PATH,
    primary_model: str = DEFAULT_MODEL_NAME,
    fast_model: str | None = None,
    fallback_model: str | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    sync_client: Any | None = None,
    async_client: Any | None = None,
    reset: bool = False,
) -> pd.DataFrame:
    """Execute 5 ASGI HTTP chaos scenarios on isolated DB clones and cache verdicts in api_chaos_runs."""
    routing.initialize_phase09_tables(db_path=db_path)
    s_client = sync_client if sync_client is not None else create_llm_client()
    rules.index_policy_documents_v3(db_path=db_path, embedding_model=embedding_model, client=s_client)

    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        if reset:
            with conn:
                conn.execute("DELETE FROM api_chaos_runs")

        existing_df = pd.read_sql_query(
            "SELECT * FROM api_chaos_runs ORDER BY scenario_id ASC",
            conn,
        )
        if len(existing_df) == 5:
            return existing_df

        eligible_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT t.ticket_id, t.customer_id, t.category, t.message, o.order_id, o.scenario_code
                FROM tickets t
                JOIN orders o ON t.ticket_id = o.ticket_id
                WHERE o.scenario_code IN (
                    'missing_eligible_within_24h',
                    'damaged_eligible_photo_verified',
                    'delay_over_30m_waiver_eligible',
                    'payment_duplicate_settled',
                    'delay_under_30m_eta_only'
                )
                ORDER BY t.ticket_id ASC
                """
            ).fetchall()
        ]

    by_scen: dict[str, dict[str, Any]] = {}
    for r in eligible_rows:
        by_scen.setdefault(str(r["scenario_code"]), r)
    fallback_row = eligible_rows[0]

    scenarios = [
        (
            "CHAOS-01",
            "provider_503_transient",
            by_scen.get("missing_eligible_within_24h", fallback_row),
            "provider_503_transient",
            False,
        ),
        (
            "CHAOS-02",
            "provider_timeout_retry",
            by_scen.get("damaged_eligible_photo_verified", fallback_row),
            "provider_timeout_retry",
            False,
        ),
        (
            "CHAOS-03",
            "primary_model_outage",
            by_scen.get("delay_over_30m_waiver_eligible", fallback_row),
            "primary_model_outage",
            False,
        ),
        (
            "CHAOS-04",
            "sqlite_write_lock_contention",
            by_scen.get("payment_duplicate_settled", fallback_row),
            None,
            True,
        ),
        (
            "CHAOS-05",
            "total_llm_gateway_outage",
            by_scen.get("delay_under_30m_eta_only", fallback_row),
            "total_llm_gateway_outage",
            False,
        ),
    ]

    resolved_fb = (
        fallback_model
        or os.environ.get("QUICKBASKET_FALLBACK_MODEL", "").strip()
        or primary_model
    )

    async def _run_all() -> list[dict[str, Any]]:
        owned = async_client is None
        shared_async = async_client if async_client is not None else routing.create_async_llm_client(s_client)
        results: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                for sid, fault_label, row, header_fault, hold_db_lock in scenarios:
                    clone_db = Path(tmp_dir) / f"{sid}.db"
                    shutil.copy2(db_path, clone_db)
                    with closing(sqlite3.connect(clone_db)) as cconn:
                        with cconn:
                            cconn.execute("DELETE FROM tx_idempotency_ledger WHERE model_tag = ?", (CHAOS_MODEL_TAG,))

                    app = create_support_api(
                        db_path=clone_db,
                        primary_model=primary_model,
                        fast_model=fast_model,
                        fallback_model=resolved_fb,
                        model_tag=CHAOS_MODEL_TAG,
                        embedding_model=embedding_model,
                        sync_client=s_client,
                        async_client=shared_async,
                    )

                    lock_thread: threading.Thread | None = None
                    lock_ready = threading.Event()
                    if hold_db_lock:
                        def _locker(target_db: Path) -> None:
                            lconn = sqlite3.connect(target_db, timeout=5.0, isolation_level=None)
                            try:
                                lconn.execute("BEGIN IMMEDIATE")
                                lock_ready.set()
                                time.sleep(0.08)
                                lconn.execute("COMMIT")
                            finally:
                                lconn.close()

                        lock_thread = threading.Thread(target=_locker, args=(clone_db,), daemon=True)
                        lock_thread.start()
                        lock_ready.wait(timeout=1.0)

                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://quickbasket.internal") as http:
                        health_r = await http.get("/healthz")
                        assert health_r.status_code == 200

                        headers = {"X-Chaos-Fault": header_fault} if header_fault else {}
                        req_body = {
                            "ticket_id": int(row["ticket_id"]),
                            "customer_id": str(row["customer_id"]),
                            "category": str(row["category"]),
                            "message": str(row["message"]),
                            "dry_run": False,
                        }
                        resp = await http.post("/v1/support/respond", json=req_body, headers=headers)

                        # On CHAOS-01 also send an immediate duplicate client retry to verify zero double-payout
                        if sid == "CHAOS-01":
                            await http.post("/v1/support/respond", json=req_body)

                    if lock_thread is not None:
                        lock_thread.join(timeout=2.0)

                    body = resp.json()
                    with closing(sqlite3.connect(clone_db)) as cconn:
                        ledger_writes = cconn.execute(
                            """
                            SELECT COUNT(*) FROM tx_idempotency_ledger
                            WHERE model_tag = ? AND order_id = ? AND action_type != 'human_escalation'
                            """,
                            (CHAOS_MODEL_TAG, str(row["order_id"])),
                        ).fetchone()[0]

                    dup_payouts = max(0, int(ledger_writes) - 1)
                    recovered = 1 if (resp.status_code == 200 and dup_payouts == 0 and str(row["order_id"]) in body["response_text"]) else 0
                    preview = str(body["response_text"]).strip()
                    if len(preview) > 170:
                        preview = preview[:170].rsplit(" ", 1)[0].rstrip(".,;:") + "…"

                    results.append(
                        {
                            "scenario_id": sid,
                            "fault_type": fault_label,
                            "http_status": int(resp.status_code),
                            "recovered": recovered,
                            "attempts": int(body["attempts"]),
                            "fallback_used": 1 if body["fallback_used"] else 0,
                            "routed_model": str(body["routed_model"]),
                            "order_id": str(body["order_id"]),
                            "action_count": len(body["actions"]),
                            "duplicate_payouts": dup_payouts,
                            "latency_ms": float(body["latency_ms"]),
                            "response_preview": preview,
                            "executed_at": now_iso,
                        }
                    )
        finally:
            if owned and hasattr(shared_async, "close"):
                await routing._maybe_await(shared_async.close())
        return results

    chaos_rows = routing._run_coro_sync(_run_all())

    with closing(sqlite3.connect(db_path, timeout=15.0)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO api_chaos_runs (
                    scenario_id, fault_type, http_status, recovered,
                    attempts, fallback_used, routed_model, order_id,
                    action_count, duplicate_payouts, latency_ms,
                    response_preview, executed_at
                )
                VALUES (
                    :scenario_id, :fault_type, :http_status, :recovered,
                    :attempts, :fallback_used, :routed_model, :order_id,
                    :action_count, :duplicate_payouts, :latency_ms,
                    :response_preview, :executed_at
                )
                """,
                chaos_rows,
            )
        return pd.read_sql_query("SELECT * FROM api_chaos_runs ORDER BY scenario_id ASC", conn)