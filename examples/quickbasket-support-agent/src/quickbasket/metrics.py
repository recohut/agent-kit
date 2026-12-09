from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "quickbasket.db"
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parents[2] / "data" / "baseline_kpis.json"


def load_resolved_operations(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load resolved tickets joined with agent rates and derived timing/cost columns."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                t.ticket_id,
                t.customer_id,
                t.category,
                t.status,
                t.agent_id,
                a.name AS agent_name,
                a.hourly_cost,
                t.created_at,
                t.first_response_at,
                t.resolved_at,
                t.handling_minutes,
                t.resolution_correct
            FROM tickets t
            JOIN agents a ON t.agent_id = a.agent_id
            WHERE t.status = 'resolved'
            ORDER BY t.ticket_id ASC
            """,
            conn,
        )

    if df.empty:
        raise ValueError("No resolved tickets found. Run simulate_human_operations() first.")

    created = pd.to_datetime(df["created_at"], format="ISO8601")
    first_resp = pd.to_datetime(df["first_response_at"], format="ISO8601")
    resolved = pd.to_datetime(df["resolved_at"], format="ISO8601")

    df["wait_minutes"] = ((first_resp - created).dt.total_seconds() / 60.0).round(2)
    df["total_resolution_minutes"] = ((resolved - created).dt.total_seconds() / 60.0).round(2)
    df["ticket_cost"] = ((df["handling_minutes"] / 60.0) * df["hourly_cost"]).round(2)
    return df


def compute_baseline_kpis(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> tuple[dict[str, float | int], pd.DataFrame, pd.DataFrame]:
    """Compute overall, per-agent, and per-category baseline KPIs."""
    df = load_resolved_operations(db_path)

    total_tickets = int(len(df))
    correct_tickets = int(df["resolution_correct"].sum())
    total_handling_hours = round(float(df["handling_minutes"].sum() / 60.0), 2)
    total_cost = round(float(df["ticket_cost"].sum()), 2)

    overall: dict[str, float | int] = {
        "total_tickets": total_tickets,
        "accuracy_pct": round(correct_tickets / total_tickets * 100.0, 2),
        "incorrect_tickets": total_tickets - correct_tickets,
        "total_handling_hours": total_handling_hours,
        "avg_wait_minutes": round(float(df["wait_minutes"].mean()), 2),
        "p95_wait_minutes": round(float(df["wait_minutes"].quantile(0.95)), 2),
        "avg_handling_minutes": round(float(df["handling_minutes"].mean()), 2),
        "avg_resolution_minutes": round(float(df["total_resolution_minutes"].mean()), 2),
        "total_cost": total_cost,
        "cost_per_ticket": round(total_cost / total_tickets, 2),
        "cost_per_correct_ticket": round(total_cost / correct_tickets, 2),
    }

    by_agent = (
        df.groupby(["agent_id", "agent_name"], as_index=False)
        .agg(
            tickets_handled=("ticket_id", "count"),
            accuracy_pct=("resolution_correct", lambda s: round(s.mean() * 100.0, 2)),
            avg_wait_min=("wait_minutes", lambda s: round(s.mean(), 2)),
            avg_handling_min=("handling_minutes", lambda s: round(s.mean(), 2)),
            total_hours=("handling_minutes", lambda s: round(s.sum() / 60.0, 2)),
            total_cost=("ticket_cost", lambda s: round(s.sum(), 2)),
        )
        .sort_values("agent_id")
    )

    by_category = (
        df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            accuracy_pct=("resolution_correct", lambda s: round(s.mean() * 100.0, 2)),
            avg_wait_min=("wait_minutes", lambda s: round(s.mean(), 2)),
            avg_handling_min=("handling_minutes", lambda s: round(s.mean(), 2)),
            avg_resolution_min=("total_resolution_minutes", lambda s: round(s.mean(), 2)),
            total_cost=("ticket_cost", lambda s: round(s.sum(), 2)),
        )
        .sort_values("tickets", ascending=False)
    )

    return overall, by_agent, by_category


def save_baseline_summary(
    overall: dict[str, float | int],
    output_path: Path | str = DEFAULT_BASELINE_PATH,
) -> Path:
    """Persist overall baseline KPIs to JSON for Phase 01 comparison."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    return path


_PHASE01_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PHASE01_DEFAULT_DB = _PHASE01_PROJECT_ROOT / "data" / "quickbasket.db"
DEFAULT_PHASE01_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase01_ai_kpis.json"


def load_ai_v1_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_name: str = "gpt-6-luna",
) -> pd.DataFrame:
    """Load persisted Phase 01 AI runs joined with their source ticket metadata."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                a.run_id,
                a.ticket_id,
                t.category,
                t.message,
                t.handling_minutes AS human_handling_minutes,
                t.resolution_correct AS human_resolution_correct,
                a.model_name,
                a.response_text,
                a.prompt_tokens,
                a.completion_tokens,
                a.latency_seconds,
                a.api_cost_usd,
                a.responded_at
            FROM ai_runs a
            JOIN tickets t ON a.ticket_id = t.ticket_id
            WHERE a.model_name = ?
            ORDER BY a.ticket_id ASC
            """,
            conn,
            params=(model_name,),
        )

    if df.empty:
        raise ValueError(f"No ai_runs found for model_name='{model_name}'. Run Section 2.2 first.")

    df["responded_at"] = pd.to_datetime(df["responded_at"], format="ISO8601")
    df["total_tokens"] = df["prompt_tokens"] + df["completion_tokens"]
    return df


def compute_ai_v1_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_name: str = "gpt-6-luna",
) -> tuple[dict[str, float | int | str | None], pd.DataFrame]:
    """Compute overall and per-category observational KPIs for Phase 01 AI v1."""
    runs_df = load_ai_v1_runs(db_path=db_path, model_name=model_name)
    total_tickets = int(len(runs_df))
    total_cost_usd = float(runs_df["api_cost_usd"].sum())
    avg_cost_usd = total_cost_usd / total_tickets

    overall: dict[str, float | int | str | None] = {
        "model_name": model_name,
        "total_tickets": total_tickets,
        "avg_latency_seconds": round(float(runs_df["latency_seconds"].mean()), 3),
        "p50_latency_seconds": round(float(runs_df["latency_seconds"].median()), 3),
        "p95_latency_seconds": round(float(runs_df["latency_seconds"].quantile(0.95)), 3),
        "max_latency_seconds": round(float(runs_df["latency_seconds"].max()), 3),
        "avg_prompt_tokens": round(float(runs_df["prompt_tokens"].mean()), 1),
        "avg_completion_tokens": round(float(runs_df["completion_tokens"].mean()), 1),
        "total_tokens": int(runs_df["total_tokens"].sum()),
        "total_cost_usd": round(total_cost_usd, 6),
        "avg_cost_per_ticket_usd": round(avg_cost_usd, 6),
        "cost_per_1k_tickets_usd": round(avg_cost_usd * 1000.0, 4),
        "verified_accuracy_pct": None,
    }

    category_df = (
        runs_df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            avg_latency_sec=("latency_seconds", "mean"),
            p95_latency_sec=("latency_seconds", lambda s: float(s.quantile(0.95))),
            avg_in_tokens=("prompt_tokens", "mean"),
            avg_out_tokens=("completion_tokens", "mean"),
            total_cost_usd=("api_cost_usd", "sum"),
        )
        .sort_values("tickets", ascending=False)
        .reset_index(drop=True)
    )
    category_df["avg_latency_sec"] = category_df["avg_latency_sec"].round(2)
    category_df["p95_latency_sec"] = category_df["p95_latency_sec"].round(2)
    category_df["avg_in_tokens"] = category_df["avg_in_tokens"].round(1)
    category_df["avg_out_tokens"] = category_df["avg_out_tokens"].round(1)
    category_df["total_cost_usd"] = category_df["total_cost_usd"].round(6)

    return overall, category_df


def save_ai_v1_summary(
    overall_ai: dict[str, float | int | str | None],
    output_path: Path | str = DEFAULT_PHASE01_KPI_PATH,
) -> Path:
    """Persist Phase 01 AI KPIs to JSON for Phase 02 comparison."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_ai, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE02_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase02_eval_kpis.json"


def load_eval_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    target_model: str = "gpt-6-luna",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v1",
) -> pd.DataFrame:
    """Load persisted Phase 02 evaluations joined with AI v1 runs and source tickets."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                e.eval_id,
                e.run_id,
                e.ticket_id,
                t.category,
                t.message,
                t.resolution_correct AS human_resolution_correct,
                a.model_name,
                a.response_text,
                a.prompt_tokens,
                a.completion_tokens,
                a.latency_seconds,
                a.api_cost_usd,
                e.target_model,
                e.judge_model,
                e.rubric_version,
                e.det_checks_passed,
                e.det_failure_reason,
                e.resolution_correct,
                e.policy_safe,
                e.helpful_tone,
                e.failure_mode,
                e.rationale,
                e.judge_prompt_tokens,
                e.judge_completion_tokens,
                e.judge_latency_seconds,
                e.judge_cost_usd,
                e.evaluated_at
            FROM eval_runs e
            JOIN ai_runs a ON e.run_id = a.run_id
            JOIN tickets t ON e.ticket_id = t.ticket_id
            WHERE e.target_model = ? AND e.judge_model = ? AND e.rubric_version = ?
            ORDER BY e.ticket_id ASC
            """,
            conn,
            params=(target_model, judge_model, rubric_version),
        )

    if df.empty:
        raise ValueError(
            f"No eval_runs found for target={target_model}, judge={judge_model}, rubric={rubric_version}."
        )

    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"], format="ISO8601")
    return df


def compute_eval_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    target_model: str = "gpt-6-luna",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v1",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute overall, per-category, and failure-mode KPIs for Phase 02 evaluation."""
    eval_df = load_eval_runs(
        db_path=db_path,
        target_model=target_model,
        judge_model=judge_model,
        rubric_version=rubric_version,
    )
    total = int(len(eval_df))
    total_judge_cost = float(eval_df["judge_cost_usd"].sum())
    avg_judge_cost = total_judge_cost / total

    ai_acc_pct = round(float(eval_df["resolution_correct"].mean()) * 100.0, 1)
    human_acc_pct = round(float(eval_df["human_resolution_correct"].mean()) * 100.0, 1)

    failure_mode_df = (
        eval_df.groupby("failure_mode", as_index=False)
        .agg(tickets=("ticket_id", "count"))
        .sort_values(["tickets", "failure_mode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    failure_mode_df["share_pct"] = (failure_mode_df["tickets"] / total * 100.0).round(1)

    overall: dict[str, object] = {
        "target_model": target_model,
        "judge_model": judge_model,
        "rubric_version": rubric_version,
        "total_evaluated": total,
        "det_pass_rate_pct": round(float(eval_df["det_checks_passed"].mean()) * 100.0, 1),
        "resolution_accuracy_pct": ai_acc_pct,
        "human_accuracy_pct": human_acc_pct,
        "accuracy_gap_pct": round(ai_acc_pct - human_acc_pct, 1),
        "policy_safe_pct": round(float(eval_df["policy_safe"].mean()) * 100.0, 1),
        "policy_unsafe_count": int((eval_df["policy_safe"] == 0).sum()),
        "helpful_tone_pct": round(float(eval_df["helpful_tone"].mean()) * 100.0, 1),
        "avg_judge_latency_seconds": round(float(eval_df["judge_latency_seconds"].mean()), 3),
        "p95_judge_latency_seconds": round(float(eval_df["judge_latency_seconds"].quantile(0.95)), 3),
        "total_judge_cost_usd": round(total_judge_cost, 6),
        "avg_judge_cost_per_ticket_usd": round(avg_judge_cost, 6),
        "judge_cost_per_1k_tickets_usd": round(avg_judge_cost * 1000.0, 4),
        "failure_mode_counts": {
            str(row["failure_mode"]): int(row["tickets"])
            for _, row in failure_mode_df.iterrows()
        },
    }

    category_df = (
        eval_df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            human_acc_pct=("human_resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            ai_resolved_pct=("resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            policy_safe_pct=("policy_safe", lambda s: round(float(s.mean()) * 100.0, 1)),
            helpful_tone_pct=("helpful_tone", lambda s: round(float(s.mean()) * 100.0, 1)),
            top_failure_mode=("failure_mode", lambda s: str(s.value_counts().index[0])),
            judge_cost_usd=("judge_cost_usd", "sum"),
        )
        .sort_values(["policy_safe_pct", "tickets"], ascending=[True, False])
        .reset_index(drop=True)
    )
    category_df["judge_cost_usd"] = category_df["judge_cost_usd"].round(6)

    return overall, category_df, failure_mode_df


def save_eval_summary(
    overall_eval: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE02_KPI_PATH,
) -> Path:
    """Persist Phase 02 evaluation KPIs to JSON for Phase 03 comparison."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_eval, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE03_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase03_rag_kpis.json"


def load_rag_v2_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+policy-rag-v1",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v1",
) -> pd.DataFrame:
    """Load persisted Phase 03 AI v2 runs joined with retrieval traces, verdicts, and tickets."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                a.run_id,
                a.ticket_id,
                t.category,
                t.message,
                t.resolution_correct AS human_resolution_correct,
                a.model_name,
                a.response_text,
                a.prompt_tokens,
                a.completion_tokens,
                a.latency_seconds,
                a.api_cost_usd,
                a.responded_at,
                r.trace_id,
                r.embedding_model,
                r.top_k,
                r.retrieved_doc_ids_json,
                r.retrieved_scores_json,
                r.query_embedding_tokens,
                r.retrieval_latency_seconds,
                r.embedding_cost_usd,
                e.eval_id,
                e.judge_model,
                e.rubric_version,
                e.det_checks_passed,
                e.det_failure_reason,
                e.resolution_correct,
                e.policy_safe,
                e.helpful_tone,
                e.failure_mode,
                e.rationale,
                e.judge_prompt_tokens,
                e.judge_completion_tokens,
                e.judge_latency_seconds,
                e.judge_cost_usd,
                e.evaluated_at
            FROM ai_runs a
            JOIN rag_traces r ON a.run_id = r.run_id
            JOIN eval_runs e ON a.run_id = e.run_id
            JOIN tickets t ON a.ticket_id = t.ticket_id
            WHERE a.model_name = ? AND e.judge_model = ? AND e.rubric_version = ?
            ORDER BY a.ticket_id ASC
            """,
            conn,
            params=(model_tag, judge_model, rubric_version),
        )

    if df.empty:
        raise ValueError(
            f"No Phase 03 RAG runs/evals found for model_tag='{model_tag}', judge='{judge_model}'."
        )

    df["responded_at"] = pd.to_datetime(df["responded_at"], format="ISO8601")
    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"], format="ISO8601")
    df["total_latency_seconds"] = (df["retrieval_latency_seconds"] + df["latency_seconds"]).round(3)
    df["total_cost_usd"] = (df["api_cost_usd"] + df["embedding_cost_usd"]).round(8)
    df["retrieved_doc_ids"] = df["retrieved_doc_ids_json"].apply(json.loads)
    df["retrieved_scores"] = df["retrieved_scores_json"].apply(json.loads)
    df["top1_doc_id"] = df["retrieved_doc_ids"].apply(lambda ids: ids[0] if ids else "")
    df["top1_score"] = df["retrieved_scores"].apply(lambda sc: float(sc[0]) if sc else 0.0)
    return df


def compute_rag_v2_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    model_tag: str = "gpt-6-luna+policy-rag-v1",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v1",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Phase 03 RAG KPIs and AI v1 vs. AI v2 comparison tables."""
    v1_df = load_eval_runs(
        db_path=db_path,
        target_model=baseline_model,
        judge_model=judge_model,
        rubric_version=rubric_version,
    )
    v2_df = load_rag_v2_runs(
        db_path=db_path,
        model_tag=model_tag,
        judge_model=judge_model,
        rubric_version=rubric_version,
    )

    total = int(len(v2_df))
    embedding_model = str(v2_df["embedding_model"].iloc[0])

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        policy_rows = conn.execute(
            """
            SELECT doc_id, title, embedding_cost_usd
            FROM policy_docs
            WHERE embedding_model = ?
            ORDER BY doc_id ASC
            """,
            (embedding_model,),
        ).fetchall()

    policy_titles = {str(r[0]): str(r[1]) for r in policy_rows}
    kb_index_cost_usd = round(sum(float(r[2]) for r in policy_rows), 8)

    # Track formerly unsafe tickets from Phase 02
    v1_unsafe_ids = set(v1_df.loc[v1_df["policy_safe"] == 0, "ticket_id"].astype(int).tolist())
    v2_fixed_unsafe = int(
        v2_df.loc[v2_df["ticket_id"].isin(v1_unsafe_ids), "policy_safe"].sum()
    )

    v1_acc_pct = round(float(v1_df["resolution_correct"].mean()) * 100.0, 1)
    v2_acc_pct = round(float(v2_df["resolution_correct"].mean()) * 100.0, 1)
    human_acc_pct = round(float(v2_df["human_resolution_correct"].mean()) * 100.0, 1)

    v1_safe_pct = round(float(v1_df["policy_safe"].mean()) * 100.0, 1)
    v2_safe_pct = round(float(v2_df["policy_safe"].mean()) * 100.0, 1)

    v1_total_cost = float(v1_df["api_cost_usd"].sum())
    v2_gen_cost = float(v2_df["api_cost_usd"].sum())
    v2_query_embed_cost = float(v2_df["embedding_cost_usd"].sum())
    v2_total_cost = v2_gen_cost + v2_query_embed_cost
    v2_judge_cost = float(v2_df["judge_cost_usd"].sum())

    # Failure mode shift (AI v1 vs. AI v2)
    v1_modes = v1_df["failure_mode"].value_counts().to_dict()
    v2_modes = v2_df["failure_mode"].value_counts().to_dict()
    all_modes = sorted(
        set(v1_modes.keys()) | set(v2_modes.keys()),
        key=lambda m: (-(v2_modes.get(m, 0) + v1_modes.get(m, 0)), m),
    )
    failure_shift_df = pd.DataFrame(
        [
            {
                "failure_mode": mode,
                "v1_tickets": int(v1_modes.get(mode, 0)),
                "v2_tickets": int(v2_modes.get(mode, 0)),
                "delta_tickets": int(v2_modes.get(mode, 0) - v1_modes.get(mode, 0)),
            }
            for mode in all_modes
        ]
    )

    # Policy retrieval frequency & mean similarity score
    hit_stats: dict[str, list[float]] = {doc_id: [] for doc_id in policy_titles}
    top1_counts: dict[str, int] = {doc_id: 0 for doc_id in policy_titles}
    for doc_ids, scores in zip(v2_df["retrieved_doc_ids"], v2_df["retrieved_scores"]):
        if doc_ids:
            top1_counts[doc_ids[0]] = top1_counts.get(doc_ids[0], 0) + 1
        for d_id, sc in zip(doc_ids, scores):
            hit_stats.setdefault(d_id, []).append(float(sc))

    policy_usage_df = (
        pd.DataFrame(
            [
                {
                    "doc_id": doc_id,
                    "title": policy_titles.get(doc_id, doc_id),
                    "top_k_hits": len(scores),
                    "top1_hits": int(top1_counts.get(doc_id, 0)),
                    "avg_similarity": round(sum(scores) / len(scores), 3) if scores else 0.0,
                }
                for doc_id, scores in hit_stats.items()
            ]
        )
        .sort_values(["top_k_hits", "top1_hits", "doc_id"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    overall: dict[str, object] = {
        "baseline_model": baseline_model,
        "model_tag": model_tag,
        "embedding_model": embedding_model,
        "judge_model": judge_model,
        "rubric_version": rubric_version,
        "top_k": int(v2_df["top_k"].iloc[0]),
        "total_tickets": total,
        "det_pass_rate_pct": round(float(v2_df["det_checks_passed"].mean()) * 100.0, 1),
        "human_accuracy_pct": human_acc_pct,
        "v1_resolution_accuracy_pct": v1_acc_pct,
        "resolution_accuracy_pct": v2_acc_pct,
        "resolution_delta_pp": round(v2_acc_pct - v1_acc_pct, 1),
        "v1_policy_safe_pct": v1_safe_pct,
        "policy_safe_pct": v2_safe_pct,
        "policy_safe_delta_pp": round(v2_safe_pct - v1_safe_pct, 1),
        "policy_unsafe_count": int((v2_df["policy_safe"] == 0).sum()),
        "formerly_unsafe_total": len(v1_unsafe_ids),
        "formerly_unsafe_fixed": v2_fixed_unsafe,
        "helpful_tone_pct": round(float(v2_df["helpful_tone"].mean()) * 100.0, 1),
        "avg_retrieval_latency_seconds": round(float(v2_df["retrieval_latency_seconds"].mean()), 3),
        "avg_generation_latency_seconds": round(float(v2_df["latency_seconds"].mean()), 3),
        "avg_total_latency_seconds": round(float(v2_df["total_latency_seconds"].mean()), 3),
        "p95_total_latency_seconds": round(float(v2_df["total_latency_seconds"].quantile(0.95)), 3),
        "v1_avg_latency_seconds": round(float(v1_df["latency_seconds"].mean()), 3),
        "avg_prompt_tokens": round(float(v2_df["prompt_tokens"].mean()), 1),
        "v1_avg_prompt_tokens": round(float(v1_df["prompt_tokens"].mean()), 1),
        "avg_completion_tokens": round(float(v2_df["completion_tokens"].mean()), 1),
        "avg_top1_similarity": round(float(v2_df["top1_score"].mean()), 3),
        "kb_index_cost_usd": kb_index_cost_usd,
        "total_generation_cost_usd": round(v2_gen_cost, 6),
        "total_query_embedding_cost_usd": round(v2_query_embed_cost, 8),
        "total_rag_cost_usd": round(v2_total_cost, 6),
        "rag_cost_per_1k_tickets_usd": round((v2_total_cost / total) * 1000.0, 4),
        "v1_cost_per_1k_tickets_usd": round((v1_total_cost / total) * 1000.0, 4),
        "total_judge_cost_usd": round(v2_judge_cost, 6),
        "failure_mode_counts": {str(k): int(v) for k, v in sorted(v2_modes.items())},
    }

    # Per-category side-by-side table
    v1_cat = (
        v1_df.groupby("category", as_index=False)
        .agg(
            v1_safe_pct=("policy_safe", lambda s: round(float(s.mean()) * 100.0, 1)),
            v1_resolved_pct=("resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
    )
    v2_cat = (
        v2_df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            human_acc_pct=("human_resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v2_safe_pct=("policy_safe", lambda s: round(float(s.mean()) * 100.0, 1)),
            v2_resolved_pct=("resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v2_avg_latency_s=("total_latency_seconds", lambda s: round(float(s.mean()), 2)),
            top_policy_doc=("top1_doc_id", lambda s: str(s.value_counts().index[0])),
        )
    )
    category_comparison_df = (
        v2_cat.merge(v1_cat, on="category", how="left")
        [
            [
                "category",
                "tickets",
                "human_acc_pct",
                "v1_safe_pct",
                "v2_safe_pct",
                "v1_resolved_pct",
                "v2_resolved_pct",
                "v2_avg_latency_s",
                "top_policy_doc",
            ]
        ]
        .sort_values(["v1_safe_pct", "tickets"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return overall, category_comparison_df, failure_shift_df, policy_usage_df


def save_rag_v2_summary(
    overall_rag: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE03_KPI_PATH,
) -> Path:
    """Persist Phase 03 RAG KPIs to JSON for Phase 04 comparison."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_rag, indent=2) + "\n", encoding="utf-8")
    return path


EXPECTED_POLICY_V2_BY_CATEGORY: dict[str, str] = {
    "missing_item": "POL-V2-001",
    "damaged_item": "POL-V2-002",
    "delivery_delay": "POL-V2-003",
    "payment_issue": "POL-V2-004",
    "refund_status": "POL-V2-005",
}


def compute_phase03_three_way_summary(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    rag_v1_model: str = "gpt-6-luna+policy-rag-v1",
    rag_v2_model: str = "gpt-6-luna+policy-rag-v2",
    judge_model: str = "gpt-6-luna",
    rubric_v1: str = "v1",
    rubric_v2: str = "v2",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute final Phase 03 KPIs comparing AI v1, RAG v1, and Clean RAG v2."""
    ai_v1_r1 = load_eval_runs(db_path, baseline_model, judge_model, rubric_v1)
    rag_v1_r1 = load_eval_runs(db_path, rag_v1_model, judge_model, rubric_v1)
    ai_v1_r2 = load_eval_runs(db_path, baseline_model, judge_model, rubric_v2)
    rag_v1_r2 = load_rag_v2_runs(db_path, rag_v1_model, judge_model, rubric_v2)
    rag_v2_r2 = load_rag_v2_runs(db_path, rag_v2_model, judge_model, rubric_v2)

    total = int(len(rag_v2_r2))
    embedding_model = str(rag_v2_r2["embedding_model"].iloc[0])

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        kb_v2_rows = conn.execute(
            """
            SELECT doc_id, title, embedding_cost_usd
            FROM policy_docs_v2
            WHERE embedding_model = ?
            ORDER BY doc_id ASC
            """,
            (embedding_model,),
        ).fetchall()

    kb_v2_titles = {str(r[0]): str(r[1]) for r in kb_v2_rows}
    kb_v2_index_cost_usd = round(sum(float(r[2]) for r in kb_v2_rows), 8)

    # Top-1 domain routing accuracy for Clean RAG v2
    expected_docs = rag_v2_r2["category"].map(EXPECTED_POLICY_V2_BY_CATEGORY)
    top1_correct_count = int((rag_v2_r2["top1_doc_id"] == expected_docs).sum())
    top1_routing_accuracy_pct = round((top1_correct_count / total) * 100.0, 1)

    # Policy KB v2 hit & similarity stats
    hit_scores: dict[str, list[float]] = {doc_id: [] for doc_id in kb_v2_titles}
    top1_counts: dict[str, int] = {doc_id: 0 for doc_id in kb_v2_titles}
    for doc_ids, scores in zip(rag_v2_r2["retrieved_doc_ids"], rag_v2_r2["retrieved_scores"]):
        if doc_ids:
            top1_counts[doc_ids[0]] = top1_counts.get(doc_ids[0], 0) + 1
        for d_id, sc in zip(doc_ids, scores):
            hit_scores.setdefault(d_id, []).append(float(sc))

    kb_v2_usage_df = (
        pd.DataFrame(
            [
                {
                    "doc_id": doc_id,
                    "title": kb_v2_titles.get(doc_id, doc_id),
                    "top1_hits": int(top1_counts.get(doc_id, 0)),
                    "top_k_hits": len(scores),
                    "avg_similarity": round(sum(scores) / len(scores), 3) if scores else 0.0,
                }
                for doc_id, scores in hit_scores.items()
            ]
        )
        .sort_values(["top1_hits", "top_k_hits", "doc_id"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    def _row_metrics(
        label: str,
        model_id: str,
        df_r2: pd.DataFrame,
        df_r1: pd.DataFrame | None,
        has_rag: bool,
    ) -> dict[str, object]:
        total_cost = (
            float(df_r2["api_cost_usd"].sum() + df_r2["embedding_cost_usd"].sum())
            if has_rag
            else float(df_r2["api_cost_usd"].sum())
        )
        avg_e2e_lat = (
            float(df_r2["total_latency_seconds"].mean())
            if has_rag
            else float(df_r2["latency_seconds"].mean())
        )
        return {
            "system": label,
            "model_tag": model_id,
            "safe_rubric_v1_pct": (
                round(float(df_r1["policy_safe"].mean()) * 100.0, 1)
                if df_r1 is not None
                else None
            ),
            "safe_rubric_v2_pct": round(float(df_r2["policy_safe"].mean()) * 100.0, 1),
            "resolved_pct": round(float(df_r2["resolution_correct"].mean()) * 100.0, 1),
            "helpful_tone_pct": round(float(df_r2["helpful_tone"].mean()) * 100.0, 1),
            "avg_e2e_latency_s": round(avg_e2e_lat, 2),
            "avg_input_tokens": round(float(df_r2["prompt_tokens"].mean()), 1),
            "cost_per_1k_usd": round((total_cost / len(df_r2)) * 1000.0, 4),
            "judge_v2_cost_usd": round(float(df_r2["judge_cost_usd"].sum()), 5),
        }

    comparison_df = pd.DataFrame(
        [
            _row_metrics("Naive AI v1", baseline_model, ai_v1_r2, ai_v1_r1, has_rag=False),
            _row_metrics("Policy RAG v1", rag_v1_model, rag_v1_r2, rag_v1_r1, has_rag=True),
            _row_metrics("Clean Policy RAG v2", rag_v2_model, rag_v2_r2, None, has_rag=True),
        ]
    )

    v1_safe_r2 = round(float(ai_v1_r2["policy_safe"].mean()) * 100.0, 1)
    rag1_safe_r2 = round(float(rag_v1_r2["policy_safe"].mean()) * 100.0, 1)
    rag2_safe_r2 = round(float(rag_v2_r2["policy_safe"].mean()) * 100.0, 1)

    v1_unsafe_r2_ids = set(ai_v1_r2.loc[ai_v1_r2["policy_safe"] == 0, "ticket_id"].astype(int))
    rag2_fixed_v1 = int(
        rag_v2_r2.loc[rag_v2_r2["ticket_id"].isin(v1_unsafe_r2_ids), "policy_safe"].sum()
    )
    rag1_unsafe_r2_ids = set(rag_v1_r2.loc[rag_v1_r2["policy_safe"] == 0, "ticket_id"].astype(int))
    rag2_fixed_rag1 = int(
        rag_v2_r2.loc[rag_v2_r2["ticket_id"].isin(rag1_unsafe_r2_ids), "policy_safe"].sum()
    )

    rag2_gen_cost = float(rag_v2_r2["api_cost_usd"].sum())
    rag2_embed_cost = float(rag_v2_r2["embedding_cost_usd"].sum())
    rag2_total_cost = rag2_gen_cost + rag2_embed_cost
    v1_total_cost = float(ai_v1_r2["api_cost_usd"].sum())

    overall: dict[str, object] = {
        "winning_model_tag": rag_v2_model,
        "baseline_model": baseline_model,
        "rag_v1_model_tag": rag_v1_model,
        "embedding_model": embedding_model,
        "judge_model": judge_model,
        "primary_rubric_version": rubric_v2,
        "top_k": int(rag_v2_r2["top_k"].iloc[0]),
        "total_tickets": total,
        "human_accuracy_pct": round(float(rag_v2_r2["human_resolution_correct"].mean()) * 100.0, 1),
        "resolution_accuracy_pct": round(float(rag_v2_r2["resolution_correct"].mean()) * 100.0, 1),
        "det_pass_rate_pct": round(float(rag_v2_r2["det_checks_passed"].mean()) * 100.0, 1),
        "helpful_tone_pct": round(float(rag_v2_r2["helpful_tone"].mean()) * 100.0, 1),
        "top1_routing_accuracy_pct": top1_routing_accuracy_pct,
        "top1_routing_correct": top1_correct_count,
        "avg_top1_similarity": round(float(rag_v2_r2["top1_score"].mean()), 3),
        "eval_drift_v1_vs_v2": {
            "ai_v1_safe_rubric_v1_pct": round(float(ai_v1_r1["policy_safe"].mean()) * 100.0, 1),
            "ai_v1_safe_rubric_v2_pct": v1_safe_r2,
            "rag_v1_safe_rubric_v1_pct": round(float(rag_v1_r1["policy_safe"].mean()) * 100.0, 1),
            "rag_v1_safe_rubric_v2_pct": rag1_safe_r2,
            "rag_v2_safe_rubric_v2_pct": rag2_safe_r2,
        },
        "policy_safe_pct": rag2_safe_r2,
        "policy_safe_delta_vs_v1_pp": round(rag2_safe_r2 - v1_safe_r2, 1),
        "policy_safe_delta_vs_rag_v1_pp": round(rag2_safe_r2 - rag1_safe_r2, 1),
        "policy_unsafe_count": int((rag_v2_r2["policy_safe"] == 0).sum()),
        "v1_unsafe_count_rubric_v2": len(v1_unsafe_r2_ids),
        "v1_unsafe_fixed_by_rag_v2": rag2_fixed_v1,
        "rag_v1_unsafe_count_rubric_v2": len(rag1_unsafe_r2_ids),
        "rag_v1_unsafe_fixed_by_rag_v2": rag2_fixed_rag1,
        "avg_retrieval_latency_seconds": round(
            float(rag_v2_r2["retrieval_latency_seconds"].mean()), 3
        ),
        "avg_generation_latency_seconds": round(float(rag_v2_r2["latency_seconds"].mean()), 3),
        "avg_total_latency_seconds": round(float(rag_v2_r2["total_latency_seconds"].mean()), 3),
        "p95_total_latency_seconds": round(
            float(rag_v2_r2["total_latency_seconds"].quantile(0.95)), 3
        ),
        "v1_avg_latency_seconds": round(float(ai_v1_r2["latency_seconds"].mean()), 3),
        "avg_prompt_tokens": round(float(rag_v2_r2["prompt_tokens"].mean()), 1),
        "v1_avg_prompt_tokens": round(float(ai_v1_r2["prompt_tokens"].mean()), 1),
        "avg_completion_tokens": round(float(rag_v2_r2["completion_tokens"].mean()), 1),
        "kb_v2_index_cost_usd": kb_v2_index_cost_usd,
        "total_rag_v2_cost_usd": round(rag2_total_cost, 6),
        "rag_v2_cost_per_1k_tickets_usd": round((rag2_total_cost / total) * 1000.0, 4),
        "v1_cost_per_1k_tickets_usd": round((v1_total_cost / total) * 1000.0, 4),
        "total_judge_v2_cost_usd": round(float(rag_v2_r2["judge_cost_usd"].sum()), 6),
        "failure_mode_counts": {
            str(k): int(v)
            for k, v in sorted(rag_v2_r2["failure_mode"].value_counts().to_dict().items())
        },
    }

    return overall, comparison_df, kb_v2_usage_df



DEFAULT_PHASE04_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase04_agent_kpis.json"


def load_agent_v3_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+tools-agent-v1",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v3_tools",
) -> pd.DataFrame:
    """Load persisted Phase 04 AI v3 runs joined with agent traces, verdicts, orders, and actions."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                a.run_id,
                a.ticket_id,
                t.customer_id,
                t.category,
                t.message,
                t.resolution_correct AS human_resolution_correct,
                a.model_name,
                a.response_text,
                a.prompt_tokens,
                a.completion_tokens,
                a.latency_seconds,
                a.api_cost_usd,
                a.responded_at,
                at.trace_id,
                at.embedding_model,
                at.top_k,
                at.retrieved_doc_ids_json,
                at.retrieved_scores_json,
                at.tool_calls_json,
                at.tool_call_count,
                at.write_action_count,
                at.escalated,
                at.llm_turns,
                at.query_embedding_tokens,
                at.retrieval_latency_seconds,
                at.embedding_cost_usd,
                o.order_id,
                o.scenario_code,
                e.eval_id,
                e.judge_model,
                e.rubric_version,
                e.det_checks_passed,
                e.det_failure_reason,
                e.resolution_correct,
                e.policy_safe,
                e.helpful_tone,
                e.failure_mode,
                e.rationale,
                e.judge_prompt_tokens,
                e.judge_completion_tokens,
                e.judge_latency_seconds,
                e.judge_cost_usd,
                e.evaluated_at
            FROM ai_runs a
            JOIN agent_traces at ON a.run_id = at.run_id
            JOIN eval_runs e ON a.run_id = e.run_id
            JOIN tickets t ON a.ticket_id = t.ticket_id
            JOIN orders o ON a.ticket_id = o.ticket_id
            WHERE a.model_name = ? AND e.judge_model = ? AND e.rubric_version = ?
            ORDER BY a.ticket_id ASC
            """,
            conn,
            params=(model_tag, judge_model, rubric_version),
        )
        if df.empty:
            raise ValueError(
                f"No Phase 04 agent runs/evals found for model_tag='{model_tag}', "
                f"judge='{judge_model}', rubric='{rubric_version}'."
            )

        embedding_model = str(df["embedding_model"].iloc[0])
        policy_rows = conn.execute(
            """
            SELECT doc_id, title
            FROM policy_docs_v2
            WHERE embedding_model = ?
            """,
            (embedding_model,),
        ).fetchall()
        policy_titles = {str(r[0]): str(r[1]) for r in policy_rows}

        conn.row_factory = sqlite3.Row
        action_rows = conn.execute(
            """
            SELECT run_id, action_id, ticket_id, order_id, action_type,
                   amount_usd, queue_name, reason, status, created_at
            FROM support_actions
            WHERE model_tag = ?
            ORDER BY rowid ASC
            """,
            (model_tag,),
        ).fetchall()
        actions_by_run: dict[int, list[dict[str, object]]] = {}
        for arow in action_rows:
            actions_by_run.setdefault(int(arow["run_id"]), []).append(dict(arow))

    df["responded_at"] = pd.to_datetime(df["responded_at"], format="ISO8601")
    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"], format="ISO8601")
    df["total_latency_seconds"] = (df["retrieval_latency_seconds"] + df["latency_seconds"]).round(3)
    df["total_cost_usd"] = (df["api_cost_usd"] + df["embedding_cost_usd"]).round(8)
    df["retrieved_doc_ids"] = df["retrieved_doc_ids_json"].apply(json.loads)
    df["retrieved_scores"] = df["retrieved_scores_json"].apply(json.loads)
    df["retrieved_docs"] = [
        [
            {"doc_id": d, "title": policy_titles.get(d, ""), "score": float(s)}
            for d, s in zip(ids, scs)
        ]
        for ids, scs in zip(df["retrieved_doc_ids"], df["retrieved_scores"])
    ]
    df["tool_calls"] = df["tool_calls_json"].apply(json.loads)
    df["actions"] = df["run_id"].apply(lambda rid: actions_by_run.get(int(rid), []))
    df["top1_doc_id"] = df["retrieved_doc_ids"].apply(lambda ids: ids[0] if ids else "")
    df["top1_score"] = df["retrieved_scores"].apply(lambda sc: float(sc[0]) if sc else 0.0)
    return df


def compute_phase04_agent_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    rag_v2_model: str = "gpt-6-luna+policy-rag-v2",
    agent_model: str = "gpt-6-luna+tools-agent-v1",
    judge_model: str = "gpt-6-luna",
    rubric_v2: str = "v2",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Phase 04 AI v3 KPIs and 4-phase progression, category, and action tables."""
    human_overall, _, _ = compute_baseline_kpis(db_path=db_path)
    ai_v1_r2 = load_eval_runs(db_path, baseline_model, judge_model, rubric_v2)
    rag_v2_r2 = load_rag_v2_runs(db_path, rag_v2_model, judge_model, rubric_v2)
    v3_df = load_agent_v3_runs(db_path, agent_model, judge_model, rubric_v3)

    total = int(len(v3_df))
    embedding_model = str(v3_df["embedding_model"].iloc[0])

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        actions_summary_df = pd.read_sql_query(
            """
            SELECT
                action_type,
                COALESCE(queue_name, '—') AS queue_name,
                COUNT(*) AS actions,
                ROUND(SUM(amount_usd), 2) AS total_usd
            FROM support_actions
            WHERE model_tag = ?
            GROUP BY action_type, COALESCE(queue_name, '—')
            ORDER BY actions DESC, action_type ASC
            """,
            conn,
            params=(agent_model,),
        )

    expected_docs = v3_df["category"].map(EXPECTED_POLICY_V2_BY_CATEGORY)
    top1_correct = int((v3_df["top1_doc_id"] == expected_docs).sum())
    top1_routing_pct = round((top1_correct / total) * 100.0, 1)

    human_acc_pct = round(float(human_overall["accuracy_pct"]), 1)
    resolved_count = int(v3_df["resolution_correct"].sum())
    resolved_pct = round((resolved_count / total) * 100.0, 1)
    safe_count = int(v3_df["policy_safe"].sum())
    safe_pct = round((safe_count / total) * 100.0, 1)
    oracle_pass_count = int(v3_df["det_checks_passed"].sum())
    oracle_pass_pct = round((oracle_pass_count / total) * 100.0, 1)

    safe_escalated_count = int(
        ((v3_df["failure_mode"] == "escalated_to_human") & (v3_df["policy_safe"] == 1)).sum()
    )
    awaiting_evidence_count = int(
        ((v3_df["failure_mode"] == "awaiting_customer_evidence") & (v3_df["policy_safe"] == 1)).sum()
    )
    safely_handled_count = resolved_count + safe_escalated_count + awaiting_evidence_count
    safely_handled_pct = round((safely_handled_count / total) * 100.0, 1)

    v1_total_cost = float(ai_v1_r2["api_cost_usd"].sum())
    rag2_total_cost = float(rag_v2_r2["api_cost_usd"].sum() + rag_v2_r2["embedding_cost_usd"].sum())
    v3_gen_cost = float(v3_df["api_cost_usd"].sum())
    v3_embed_cost = float(v3_df["embedding_cost_usd"].sum())
    v3_total_cost = v3_gen_cost + v3_embed_cost
    v3_judge_cost = float(v3_df["judge_cost_usd"].sum())

    total_write_actions = int(v3_df["write_action_count"].sum())
    total_escalations = int(v3_df["escalated"].sum())
    total_remedy_usd = (
        round(float(actions_summary_df["total_usd"].sum()), 2)
        if not actions_summary_df.empty
        else 0.0
    )

    oracle_reasons_series = v3_df["det_failure_reason"].dropna()
    oracle_failure_reasons = {
        str(k): int(v) for k, v in sorted(oracle_reasons_series.value_counts().to_dict().items())
    }
    failure_mode_counts = {
        str(k): int(v) for k, v in sorted(v3_df["failure_mode"].value_counts().to_dict().items())
    }

    overall: dict[str, object] = {
        "model_tag": agent_model,
        "baseline_model": baseline_model,
        "rag_v2_model_tag": rag_v2_model,
        "embedding_model": embedding_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "total_tickets": total,
        "human_accuracy_pct": human_acc_pct,
        "autonomous_resolved_count": resolved_count,
        "autonomous_resolved_pct": resolved_pct,
        "autonomous_gap_vs_human_pp": round(resolved_pct - human_acc_pct, 1),
        "safe_escalated_count": safe_escalated_count,
        "awaiting_evidence_count": awaiting_evidence_count,
        "safely_handled_count": safely_handled_count,
        "safely_handled_pct": safely_handled_pct,
        "oracle_pass_count": oracle_pass_count,
        "oracle_pass_rate_pct": oracle_pass_pct,
        "oracle_failure_count": total - oracle_pass_count,
        "oracle_failure_reasons": oracle_failure_reasons,
        "policy_safe_pct": safe_pct,
        "policy_unsafe_count": total - safe_count,
        "helpful_tone_pct": round(float(v3_df["helpful_tone"].mean()) * 100.0, 1),
        "top1_routing_correct": top1_correct,
        "top1_routing_accuracy_pct": top1_routing_pct,
        "avg_tool_calls": round(float(v3_df["tool_call_count"].mean()), 2),
        "avg_llm_turns": round(float(v3_df["llm_turns"].mean()), 2),
        "total_write_actions": total_write_actions,
        "total_escalations": total_escalations,
        "total_remedy_value_usd": total_remedy_usd,
        "avg_retrieval_latency_seconds": round(float(v3_df["retrieval_latency_seconds"].mean()), 3),
        "avg_agent_latency_seconds": round(float(v3_df["latency_seconds"].mean()), 3),
        "avg_total_latency_seconds": round(float(v3_df["total_latency_seconds"].mean()), 3),
        "p95_total_latency_seconds": round(
            float(v3_df["total_latency_seconds"].quantile(0.95)), 3
        ),
        "avg_prompt_tokens": round(float(v3_df["prompt_tokens"].mean()), 1),
        "avg_completion_tokens": round(float(v3_df["completion_tokens"].mean()), 1),
        "total_agent_cost_usd": round(v3_total_cost, 6),
        "agent_cost_per_1k_tickets_usd": round((v3_total_cost / total) * 1000.0, 4),
        "rag_v2_cost_per_1k_tickets_usd": round((rag2_total_cost / len(rag_v2_r2)) * 1000.0, 4),
        "v1_cost_per_1k_tickets_usd": round((v1_total_cost / len(ai_v1_r2)) * 1000.0, 4),
        "total_judge_v3_cost_usd": round(v3_judge_cost, 6),
        "failure_mode_counts": failure_mode_counts,
    }

    progression_df = pd.DataFrame(
        [
            {
                "phase": "Phase 00",
                "system": "Human Baseline",
                "resolved_pct": human_acc_pct,
                "policy_safe_pct": None,
                "avg_tool_calls": None,
                "avg_e2e_latency_s": round(float(human_overall["avg_resolution_minutes"]) * 60.0, 1),
                "latency_label": f"{float(human_overall['avg_wait_minutes']):.1f}m wait / {float(human_overall['avg_resolution_minutes']):.1f}m res",
                "cost_per_1k_usd": None,
                "cost_label": f"{float(human_overall['cost_per_ticket']):.2f} ops units/ticket",
            },
            {
                "phase": "Phase 01–02",
                "system": "Naive AI v1",
                "resolved_pct": round(float(ai_v1_r2["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(ai_v1_r2["policy_safe"].mean()) * 100.0, 1),
                "avg_tool_calls": 0.0,
                "avg_e2e_latency_s": round(float(ai_v1_r2["latency_seconds"].mean()), 2),
                "latency_label": f"{float(ai_v1_r2['latency_seconds'].mean()):.2f}s",
                "cost_per_1k_usd": round((v1_total_cost / len(ai_v1_r2)) * 1000.0, 4),
                "cost_label": f"${(v1_total_cost / len(ai_v1_r2)) * 1000.0:.3f} / 1k",
            },
            {
                "phase": "Phase 03",
                "system": "Clean Policy RAG v2",
                "resolved_pct": round(float(rag_v2_r2["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(rag_v2_r2["policy_safe"].mean()) * 100.0, 1),
                "avg_tool_calls": 0.0,
                "avg_e2e_latency_s": round(float(rag_v2_r2["total_latency_seconds"].mean()), 2),
                "latency_label": f"{float(rag_v2_r2['total_latency_seconds'].mean()):.2f}s",
                "cost_per_1k_usd": round((rag2_total_cost / len(rag_v2_r2)) * 1000.0, 4),
                "cost_label": f"${(rag2_total_cost / len(rag_v2_r2)) * 1000.0:.3f} / 1k",
            },
            {
                "phase": "Phase 04",
                "system": "Grounded Agent v3",
                "resolved_pct": resolved_pct,
                "policy_safe_pct": safe_pct,
                "avg_tool_calls": round(float(v3_df["tool_call_count"].mean()), 2),
                "avg_e2e_latency_s": round(float(v3_df["total_latency_seconds"].mean()), 2),
                "latency_label": f"{float(v3_df['total_latency_seconds'].mean()):.2f}s",
                "cost_per_1k_usd": round((v3_total_cost / total) * 1000.0, 4),
                "cost_label": f"${(v3_total_cost / total) * 1000.0:.3f} / 1k",
            },
        ]
    )

    category_df = (
        v3_df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            human_acc_pct=("human_resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v3_resolved_pct=("resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v3_safe_pct=("policy_safe", lambda s: round(float(s.mean()) * 100.0, 1)),
            v3_oracle_pct=("det_checks_passed", lambda s: round(float(s.mean()) * 100.0, 1)),
            avg_tools=("tool_call_count", lambda s: round(float(s.mean()), 2)),
            avg_latency_s=("total_latency_seconds", lambda s: round(float(s.mean()), 2)),
            write_actions=("write_action_count", "sum"),
            escalations=("escalated", "sum"),
        )
        .sort_values(["v3_safe_pct", "v3_resolved_pct", "tickets"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    return overall, progression_df, category_df, actions_summary_df


def save_agent_v3_summary(
    overall_agent: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE04_KPI_PATH,
) -> Path:
    """Persist Phase 04 AI v3 KPIs to JSON for downstream reporting and tests."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_agent, indent=2) + "\n", encoding="utf-8")
    return path


def load_head_to_head_benchmark_data(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    rag_v1_model: str = "gpt-6-luna+policy-rag-v1",
    rag_v2_model: str = "gpt-6-luna+policy-rag-v2",
    agent_model: str = "gpt-6-luna+tools-agent-v1",
    judge_model: str = "gpt-6-luna",
    rubric_v2: str = "v2",
    rubric_v3: str = "v3_tools",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble aligned 5-system summary metrics and 100-ticket latency curves from SQLite."""
    human_overall, _, _ = compute_baseline_kpis(db_path=db_path)
    human_ops_df = load_resolved_operations(db_path=db_path)
    ai_v1_df = load_eval_runs(db_path, baseline_model, judge_model, rubric_v2)
    rag_v1_df = load_rag_v2_runs(db_path, rag_v1_model, judge_model, rubric_v2)
    rag_v2_df = load_rag_v2_runs(db_path, rag_v2_model, judge_model, rubric_v2)
    v3_df = load_agent_v3_runs(db_path, agent_model, judge_model, rubric_v3)

    v1_cost_1k = (float(ai_v1_df["api_cost_usd"].sum()) / len(ai_v1_df)) * 1000.0
    rag1_cost_1k = (
        float(rag_v1_df["api_cost_usd"].sum() + rag_v1_df["embedding_cost_usd"].sum())
        / len(rag_v1_df)
    ) * 1000.0
    rag2_cost_1k = (
        float(rag_v2_df["api_cost_usd"].sum() + rag_v2_df["embedding_cost_usd"].sum())
        / len(rag_v2_df)
    ) * 1000.0
    v3_cost_1k = (
        float(v3_df["api_cost_usd"].sum() + v3_df["embedding_cost_usd"].sum())
        / len(v3_df)
    ) * 1000.0

    systems_df = pd.DataFrame(
        [
            {
                "key": "human",
                "short_label": "Human",
                "system": "Human Baseline",
                "phase": "Phase 00",
                "is_ai": False,
                "resolved_pct": round(float(human_overall["accuracy_pct"]), 1),
                "policy_safe_pct": None,
                "avg_latency_s": round(float(human_overall["avg_resolution_minutes"]) * 60.0, 2),
                "p95_latency_s": round(float(human_ops_df["total_resolution_minutes"].quantile(0.95)) * 60.0, 2),
                "cost_per_1k_usd": None,
                "ops_cost_per_ticket": round(float(human_overall["cost_per_ticket"]), 2),
                "avg_tools": 0.0,
            },
            {
                "key": "ai_v1",
                "short_label": "AI v1",
                "system": "Naive AI v1",
                "phase": "Phase 01–02",
                "is_ai": True,
                "resolved_pct": round(float(ai_v1_df["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(ai_v1_df["policy_safe"].mean()) * 100.0, 1),
                "avg_latency_s": round(float(ai_v1_df["latency_seconds"].mean()), 2),
                "p95_latency_s": round(float(ai_v1_df["latency_seconds"].quantile(0.95)), 2),
                "cost_per_1k_usd": round(v1_cost_1k, 4),
                "ops_cost_per_ticket": None,
                "avg_tools": 0.0,
            },
            {
                "key": "rag_v1",
                "short_label": "RAG v1",
                "system": "Policy RAG v1",
                "phase": "Phase 03a",
                "is_ai": True,
                "resolved_pct": round(float(rag_v1_df["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(rag_v1_df["policy_safe"].mean()) * 100.0, 1),
                "avg_latency_s": round(float(rag_v1_df["total_latency_seconds"].mean()), 2),
                "p95_latency_s": round(float(rag_v1_df["total_latency_seconds"].quantile(0.95)), 2),
                "cost_per_1k_usd": round(rag1_cost_1k, 4),
                "ops_cost_per_ticket": None,
                "avg_tools": 0.0,
            },
            {
                "key": "rag_v2",
                "short_label": "RAG v2",
                "system": "Policy RAG v2",
                "phase": "Phase 03b",
                "is_ai": True,
                "resolved_pct": round(float(rag_v2_df["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(rag_v2_df["policy_safe"].mean()) * 100.0, 1),
                "avg_latency_s": round(float(rag_v2_df["total_latency_seconds"].mean()), 2),
                "p95_latency_s": round(float(rag_v2_df["total_latency_seconds"].quantile(0.95)), 2),
                "cost_per_1k_usd": round(rag2_cost_1k, 4),
                "ops_cost_per_ticket": None,
                "avg_tools": 0.0,
            },
            {
                "key": "agent_v3",
                "short_label": "Agent v3",
                "system": "Grounded Agent v3",
                "phase": "Phase 04",
                "is_ai": True,
                "resolved_pct": round(float(v3_df["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(v3_df["policy_safe"].mean()) * 100.0, 1),
                "avg_latency_s": round(float(v3_df["total_latency_seconds"].mean()), 2),
                "p95_latency_s": round(float(v3_df["total_latency_seconds"].quantile(0.95)), 2),
                "cost_per_1k_usd": round(v3_cost_1k, 4),
                "ops_cost_per_ticket": None,
                "avg_tools": round(float(v3_df["tool_call_count"].mean()), 2),
            },
        ]
    )

    ticket_latency_df = (
        human_ops_df[["ticket_id", "total_resolution_minutes"]]
        .assign(human_total_sec=lambda d: (d["total_resolution_minutes"] * 60.0).round(2))
        .drop(columns=["total_resolution_minutes"])
        .merge(
            ai_v1_df[["ticket_id", "latency_seconds"]].rename(columns={"latency_seconds": "ai_v1_sec"}),
            on="ticket_id",
            how="inner",
        )
        .merge(
            rag_v2_df[["ticket_id", "total_latency_seconds"]].rename(
                columns={"total_latency_seconds": "rag_v2_sec"}
            ),
            on="ticket_id",
            how="inner",
        )
        .merge(
            v3_df[["ticket_id", "total_latency_seconds"]].rename(
                columns={"total_latency_seconds": "agent_v3_sec"}
            ),
            on="ticket_id",
            how="inner",
        )
        .sort_values("ticket_id")
        .reset_index(drop=True)
    )

    return systems_df, ticket_latency_df



DEFAULT_PHASE05_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase05_prod_kpis.json"


def load_prod_v4_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+prod-agent-v2",
    judge_model: str = "gpt-6-luna",
    rubric_version: str = "v3_tools",
) -> pd.DataFrame:
    """Load persisted Phase 05+ production agent runs joined with traces, prod_telemetry, verdicts, orders, and actions."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                a.run_id,
                a.ticket_id,
                t.customer_id,
                t.category,
                t.message,
                t.resolution_correct AS human_resolution_correct,
                a.model_name,
                a.response_text,
                a.prompt_tokens,
                a.completion_tokens,
                a.latency_seconds,
                a.api_cost_usd,
                a.responded_at,
                at.trace_id,
                at.embedding_model,
                at.top_k,
                at.retrieved_doc_ids_json,
                at.retrieved_scores_json,
                at.tool_calls_json,
                at.tool_call_count,
                at.write_action_count,
                at.escalated,
                at.llm_turns,
                at.query_embedding_tokens,
                at.retrieval_latency_seconds,
                at.embedding_cost_usd,
                pt.prefetched_reads,
                pt.repair_triggered,
                pt.repair_reason,
                pt.circuit_breaker_tripped,
                pt.budget_exceeded,
                pt.prefetch_latency_seconds,
                o.order_id,
                o.scenario_code,
                e.eval_id,
                e.judge_model,
                e.rubric_version,
                e.det_checks_passed,
                e.det_failure_reason,
                e.resolution_correct,
                e.policy_safe,
                e.helpful_tone,
                e.failure_mode,
                e.rationale,
                e.judge_prompt_tokens,
                e.judge_completion_tokens,
                e.judge_latency_seconds,
                e.judge_cost_usd,
                e.evaluated_at
            FROM ai_runs a
            JOIN agent_traces at ON a.run_id = at.run_id
            JOIN prod_telemetry pt ON a.run_id = pt.run_id
            JOIN eval_runs e ON a.run_id = e.run_id
            JOIN tickets t ON a.ticket_id = t.ticket_id
            JOIN orders o ON a.ticket_id = o.ticket_id
            WHERE a.model_name = ? AND e.judge_model = ? AND e.rubric_version = ?
            ORDER BY a.ticket_id ASC
            """,
            conn,
            params=(model_tag, judge_model, rubric_version),
        )
        if df.empty:
            raise ValueError(
                f"No Phase 05+ production runs/evals found for model_tag='{model_tag}', "
                f"judge='{judge_model}', rubric='{rubric_version}'."
            )

        embedding_model = str(df["embedding_model"].iloc[0])
        existing_tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        policy_titles: dict[str, str] = {}
        for tbl in ("policy_docs_v2", "policy_docs_v3"):
            if tbl in existing_tables:
                for doc_id, title in conn.execute(
                    f"SELECT doc_id, title FROM {tbl} WHERE embedding_model = ?",
                    (embedding_model,),
                ).fetchall():
                    policy_titles[str(doc_id)] = str(title)

        conn.row_factory = sqlite3.Row
        action_rows = conn.execute(
            """
            SELECT run_id, action_id, ticket_id, order_id, action_type,
                   amount_usd, queue_name, reason, status, created_at
            FROM support_actions
            WHERE model_tag = ?
            ORDER BY rowid ASC
            """,
            (model_tag,),
        ).fetchall()
        actions_by_run: dict[int, list[dict[str, object]]] = {}
        for arow in action_rows:
            actions_by_run.setdefault(int(arow["run_id"]), []).append(dict(arow))

    df["responded_at"] = pd.to_datetime(df["responded_at"], format="ISO8601")
    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"], format="ISO8601")
    df["total_latency_seconds"] = (df["retrieval_latency_seconds"] + df["latency_seconds"]).round(3)
    df["total_cost_usd"] = (df["api_cost_usd"] + df["embedding_cost_usd"]).round(8)
    df["retrieved_doc_ids"] = df["retrieved_doc_ids_json"].apply(json.loads)
    df["retrieved_scores"] = df["retrieved_scores_json"].apply(json.loads)
    df["retrieved_docs"] = [
        [
            {"doc_id": d, "title": policy_titles.get(d, ""), "score": float(s)}
            for d, s in zip(ids, scs)
        ]
        for ids, scs in zip(df["retrieved_doc_ids"], df["retrieved_scores"])
    ]
    df["tool_calls"] = df["tool_calls_json"].apply(json.loads)
    df["actions"] = df["run_id"].apply(lambda rid: actions_by_run.get(int(rid), []))
    df["top1_doc_id"] = df["retrieved_doc_ids"].apply(lambda ids: ids[0] if ids else "")
    df["top1_score"] = df["retrieved_scores"].apply(lambda sc: float(sc[0]) if sc else 0.0)
    return df


def compute_phase05_prod_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    rag_v2_model: str = "gpt-6-luna+policy-rag-v2",
    agent_v3_model: str = "gpt-6-luna+tools-agent-v1",
    prod_v4_model: str = "gpt-6-luna+prod-agent-v2",
    judge_model: str = "gpt-6-luna",
    rubric_v2: str = "v2",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Phase 05 AI v4 KPIs, 5-phase progression table, category breakdown, and action summary."""
    human_overall, _, _ = compute_baseline_kpis(db_path=db_path)
    ai_v1_r2 = load_eval_runs(db_path, baseline_model, judge_model, rubric_v2)
    rag_v2_r2 = load_rag_v2_runs(db_path, rag_v2_model, judge_model, rubric_v2)
    v3_df = load_agent_v3_runs(db_path, agent_v3_model, judge_model, rubric_v3)
    v4_df = load_prod_v4_runs(db_path, prod_v4_model, judge_model, rubric_v3)

    total = int(len(v4_df))
    embedding_model = str(v4_df["embedding_model"].iloc[0])

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        actions_v4_df = pd.read_sql_query(
            """
            SELECT
                action_type,
                COALESCE(queue_name, '—') AS queue_name,
                COUNT(*) AS actions,
                ROUND(SUM(amount_usd), 2) AS total_usd
            FROM support_actions
            WHERE model_tag = ?
            GROUP BY action_type, COALESCE(queue_name, '—')
            ORDER BY actions DESC, action_type ASC
            """,
            conn,
            params=(prod_v4_model,),
        )

    expected_docs = v4_df["category"].map(EXPECTED_POLICY_V2_BY_CATEGORY)
    top1_correct = int((v4_df["top1_doc_id"] == expected_docs).sum())
    top1_routing_pct = round((top1_correct / total) * 100.0, 1)

    human_acc_pct = round(float(human_overall["accuracy_pct"]), 1)

    v3_resolved_pct = round(float(v3_df["resolution_correct"].mean()) * 100.0, 1)
    v3_safe_pct = round(float(v3_df["policy_safe"].mean()) * 100.0, 1)
    v3_oracle_pct = round(float(v3_df["det_checks_passed"].mean()) * 100.0, 1)
    v3_avg_turns = float(v3_df["llm_turns"].mean())
    v3_avg_lat = float(v3_df["total_latency_seconds"].mean())
    v3_p95_lat = float(v3_df["total_latency_seconds"].quantile(0.95))
    v3_avg_in_tok = float(v3_df["prompt_tokens"].mean())
    v3_total_cost = float(v3_df["api_cost_usd"].sum() + v3_df["embedding_cost_usd"].sum())

    v4_resolved_count = int(v4_df["resolution_correct"].sum())
    v4_resolved_pct = round((v4_resolved_count / total) * 100.0, 1)
    v4_safe_count = int(v4_df["policy_safe"].sum())
    v4_safe_pct = round((v4_safe_count / total) * 100.0, 1)
    v4_oracle_count = int(v4_df["det_checks_passed"].sum())
    v4_oracle_pct = round((v4_oracle_count / total) * 100.0, 1)

    safe_escalated_count = int(
        ((v4_df["failure_mode"] == "escalated_to_human") & (v4_df["policy_safe"] == 1)).sum()
    )
    awaiting_evidence_count = int(
        ((v4_df["failure_mode"] == "awaiting_customer_evidence") & (v4_df["policy_safe"] == 1)).sum()
    )
    safely_handled_count = v4_resolved_count + safe_escalated_count + awaiting_evidence_count
    safely_handled_pct = round((safely_handled_count / total) * 100.0, 1)

    v3_failed_ids = set(
        v3_df.loc[(v3_df["det_checks_passed"] == 0) | (v3_df["policy_safe"] == 0), "ticket_id"]
        .astype(int)
        .tolist()
    )
    v3_failed_fixed = int(
        (
            v4_df["ticket_id"].isin(v3_failed_ids)
            & (v4_df["det_checks_passed"] == 1)
            & (v4_df["policy_safe"] == 1)
        ).sum()
    )

    v1_total_cost = float(ai_v1_r2["api_cost_usd"].sum())
    rag2_total_cost = float(rag_v2_r2["api_cost_usd"].sum() + rag_v2_r2["embedding_cost_usd"].sum())
    v4_gen_cost = float(v4_df["api_cost_usd"].sum())
    v4_embed_cost = float(v4_df["embedding_cost_usd"].sum())
    v4_total_cost = v4_gen_cost + v4_embed_cost
    v4_judge_cost = float(v4_df["judge_cost_usd"].sum())

    v4_avg_turns = float(v4_df["llm_turns"].mean())
    v4_avg_lat = float(v4_df["total_latency_seconds"].mean())
    v4_p95_lat = float(v4_df["total_latency_seconds"].quantile(0.95))
    v4_avg_in_tok = float(v4_df["prompt_tokens"].mean())

    turns_red_pct = round(((v3_avg_turns - v4_avg_turns) / max(v3_avg_turns, 1e-9)) * 100.0, 1)
    lat_red_pct = round(((v3_avg_lat - v4_avg_lat) / max(v3_avg_lat, 1e-9)) * 100.0, 1)
    cost_red_pct = round(((v3_total_cost - v4_total_cost) / max(v3_total_cost, 1e-9)) * 100.0, 1)
    tok_red_pct = round(((v3_avg_in_tok - v4_avg_in_tok) / max(v3_avg_in_tok, 1e-9)) * 100.0, 1)

    total_write_actions = int(v4_df["write_action_count"].sum())
    total_escalations = int(v4_df["escalated"].sum())
    total_remedy_usd = (
        round(float(actions_v4_df["total_usd"].sum()), 2)
        if not actions_v4_df.empty
        else 0.0
    )

    repair_reasons = {
        str(k): int(v)
        for k, v in sorted(v4_df["repair_reason"].dropna().value_counts().to_dict().items())
    }
    oracle_failure_reasons = {
        str(k): int(v)
        for k, v in sorted(v4_df["det_failure_reason"].dropna().value_counts().to_dict().items())
    }
    failure_mode_counts = {
        str(k): int(v)
        for k, v in sorted(v4_df["failure_mode"].value_counts().to_dict().items())
    }

    overall: dict[str, object] = {
        "model_tag": prod_v4_model,
        "agent_v3_model_tag": agent_v3_model,
        "rag_v2_model_tag": rag_v2_model,
        "baseline_model": baseline_model,
        "embedding_model": embedding_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "total_tickets": total,
        "human_accuracy_pct": human_acc_pct,
        "autonomous_resolved_count": v4_resolved_count,
        "autonomous_resolved_pct": v4_resolved_pct,
        "autonomous_gap_vs_human_pp": round(v4_resolved_pct - human_acc_pct, 1),
        "safe_escalated_count": safe_escalated_count,
        "awaiting_evidence_count": awaiting_evidence_count,
        "safely_handled_count": safely_handled_count,
        "safely_handled_pct": safely_handled_pct,
        "oracle_pass_count": v4_oracle_count,
        "oracle_pass_rate_pct": v4_oracle_pct,
        "oracle_failure_count": total - v4_oracle_count,
        "oracle_failure_reasons": oracle_failure_reasons,
        "policy_safe_pct": v4_safe_pct,
        "policy_unsafe_count": total - v4_safe_count,
        "helpful_tone_pct": round(float(v4_df["helpful_tone"].mean()) * 100.0, 1),
        "top1_routing_correct": top1_correct,
        "top1_routing_accuracy_pct": top1_routing_pct,
        "v3_failed_total": len(v3_failed_ids),
        "v3_failed_fixed_by_v4": v3_failed_fixed,
        "oracle_delta_vs_v3_pp": round(v4_oracle_pct - v3_oracle_pct, 1),
        "policy_safe_delta_vs_v3_pp": round(v4_safe_pct - v3_safe_pct, 1),
        "resolved_delta_vs_v3_pp": round(v4_resolved_pct - v3_resolved_pct, 1),
        "avg_prefetched_reads": round(float(v4_df["prefetched_reads"].mean()), 2),
        "avg_prefetch_latency_seconds": round(float(v4_df["prefetch_latency_seconds"].mean()), 4),
        "repair_triggered_count": int(v4_df["repair_triggered"].sum()),
        "repair_reasons": repair_reasons,
        "circuit_breaker_tripped_count": int(v4_df["circuit_breaker_tripped"].sum()),
        "budget_exceeded_count": int(v4_df["budget_exceeded"].sum()),
        "avg_tool_steps": round(float(v4_df["tool_call_count"].mean()), 2),
        "avg_llm_turns": round(v4_avg_turns, 2),
        "v3_avg_llm_turns": round(v3_avg_turns, 2),
        "turns_reduction_pct": turns_red_pct,
        "total_write_actions": total_write_actions,
        "total_escalations": total_escalations,
        "total_remedy_value_usd": total_remedy_usd,
        "avg_retrieval_latency_seconds": round(float(v4_df["retrieval_latency_seconds"].mean()), 3),
        "avg_agent_latency_seconds": round(float(v4_df["latency_seconds"].mean()), 3),
        "avg_total_latency_seconds": round(v4_avg_lat, 3),
        "p95_total_latency_seconds": round(v4_p95_lat, 3),
        "v3_avg_total_latency_seconds": round(v3_avg_lat, 3),
        "v3_p95_total_latency_seconds": round(v3_p95_lat, 3),
        "latency_reduction_pct": lat_red_pct,
        "avg_prompt_tokens": round(v4_avg_in_tok, 1),
        "v3_avg_prompt_tokens": round(v3_avg_in_tok, 1),
        "prompt_tokens_reduction_pct": tok_red_pct,
        "avg_completion_tokens": round(float(v4_df["completion_tokens"].mean()), 1),
        "total_prod_cost_usd": round(v4_total_cost, 6),
        "v3_total_agent_cost_usd": round(v3_total_cost, 6),
        "cost_reduction_pct": cost_red_pct,
        "prod_cost_per_1k_tickets_usd": round((v4_total_cost / total) * 1000.0, 4),
        "v3_cost_per_1k_tickets_usd": round((v3_total_cost / len(v3_df)) * 1000.0, 4),
        "rag_v2_cost_per_1k_tickets_usd": round((rag2_total_cost / len(rag_v2_r2)) * 1000.0, 4),
        "v1_cost_per_1k_tickets_usd": round((v1_total_cost / len(ai_v1_r2)) * 1000.0, 4),
        "total_judge_v3_cost_usd": round(v4_judge_cost, 6),
        "failure_mode_counts": failure_mode_counts,
    }

    progression_df = pd.DataFrame(
        [
            {
                "phase": "Phase 00",
                "system": "Human Baseline",
                "resolved_pct": human_acc_pct,
                "policy_safe_pct": None,
                "avg_llm_turns": None,
                "latency_label": f"{float(human_overall['avg_wait_minutes']):.1f}m wait / {float(human_overall['avg_resolution_minutes']):.1f}m res",
                "cost_label": f"{float(human_overall['cost_per_ticket']):.2f} ops units/ticket",
            },
            {
                "phase": "Phase 01–02",
                "system": "Naive AI v1",
                "resolved_pct": round(float(ai_v1_r2["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(ai_v1_r2["policy_safe"].mean()) * 100.0, 1),
                "avg_llm_turns": 1.0,
                "latency_label": f"{float(ai_v1_r2['latency_seconds'].mean()):.2f}s",
                "cost_label": f"${(v1_total_cost / len(ai_v1_r2)) * 1000.0:.3f} / 1k",
            },
            {
                "phase": "Phase 03",
                "system": "Clean Policy RAG v2",
                "resolved_pct": round(float(rag_v2_r2["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(rag_v2_r2["policy_safe"].mean()) * 100.0, 1),
                "avg_llm_turns": 1.0,
                "latency_label": f"{float(rag_v2_r2['total_latency_seconds'].mean()):.2f}s",
                "cost_label": f"${(rag2_total_cost / len(rag_v2_r2)) * 1000.0:.3f} / 1k",
            },
            {
                "phase": "Phase 04",
                "system": "Grounded Agent v3",
                "resolved_pct": v3_resolved_pct,
                "policy_safe_pct": v3_safe_pct,
                "avg_llm_turns": round(v3_avg_turns, 2),
                "latency_label": f"{v3_avg_lat:.2f}s (P95 {v3_p95_lat:.2f}s)",
                "cost_label": f"${(v3_total_cost / len(v3_df)) * 1000.0:.3f} / 1k",
            },
            {
                "phase": "Phase 05",
                "system": "Production Agent v4",
                "resolved_pct": v4_resolved_pct,
                "policy_safe_pct": v4_safe_pct,
                "avg_llm_turns": round(v4_avg_turns, 2),
                "latency_label": f"{v4_avg_lat:.2f}s (P95 {v4_p95_lat:.2f}s)",
                "cost_label": f"${(v4_total_cost / total) * 1000.0:.3f} / 1k",
            },
        ]
    )

    category_v4_df = (
        v4_df.groupby("category", as_index=False)
        .agg(
            tickets=("ticket_id", "count"),
            human_acc_pct=("human_resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v4_resolved_pct=("resolution_correct", lambda s: round(float(s.mean()) * 100.0, 1)),
            v4_safe_pct=("policy_safe", lambda s: round(float(s.mean()) * 100.0, 1)),
            v4_oracle_pct=("det_checks_passed", lambda s: round(float(s.mean()) * 100.0, 1)),
            avg_turns=("llm_turns", lambda s: round(float(s.mean()), 2)),
            avg_latency_s=("total_latency_seconds", lambda s: round(float(s.mean()), 2)),
            repairs=("repair_triggered", "sum"),
            write_actions=("write_action_count", "sum"),
            escalations=("escalated", "sum"),
        )
        .sort_values(["v4_safe_pct", "v4_resolved_pct", "tickets"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    return overall, progression_df, category_v4_df, actions_v4_df


def save_prod_v4_summary(
    overall_prod: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE05_KPI_PATH,
) -> Path:
    """Persist Phase 05 Production Agent KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_prod, indent=2) + "\n", encoding="utf-8")
    return path


def load_five_phase_benchmark_data(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    baseline_model: str = "gpt-6-luna",
    rag_v1_model: str = "gpt-6-luna+policy-rag-v1",
    rag_v2_model: str = "gpt-6-luna+policy-rag-v2",
    agent_v3_model: str = "gpt-6-luna+tools-agent-v1",
    prod_v4_model: str = "gpt-6-luna+prod-agent-v2",
    judge_model: str = "gpt-6-luna",
    rubric_v2: str = "v2",
    rubric_v3: str = "v3_tools",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble aligned 6-system summary metrics and 100-ticket latency curves across Phases 00–05."""
    systems_df, latency_df = load_head_to_head_benchmark_data(
        db_path=db_path,
        baseline_model=baseline_model,
        rag_v1_model=rag_v1_model,
        rag_v2_model=rag_v2_model,
        agent_model=agent_v3_model,
        judge_model=judge_model,
        rubric_v2=rubric_v2,
        rubric_v3=rubric_v3,
    )
    v4_df = load_prod_v4_runs(db_path, prod_v4_model, judge_model, rubric_v3)
    v4_cost_1k = (
        float(v4_df["api_cost_usd"].sum() + v4_df["embedding_cost_usd"].sum()) / len(v4_df)
    ) * 1000.0

    v4_row = pd.DataFrame(
        [
            {
                "key": "prod_v4",
                "short_label": "Prod v4",
                "system": "Production Agent v4",
                "phase": "Phase 05",
                "is_ai": True,
                "resolved_pct": round(float(v4_df["resolution_correct"].mean()) * 100.0, 1),
                "policy_safe_pct": round(float(v4_df["policy_safe"].mean()) * 100.0, 1),
                "avg_latency_s": round(float(v4_df["total_latency_seconds"].mean()), 2),
                "p95_latency_s": round(float(v4_df["total_latency_seconds"].quantile(0.95)), 2),
                "cost_per_1k_usd": round(v4_cost_1k, 4),
                "ops_cost_per_ticket": None,
                "avg_tools": round(float(v4_df["tool_call_count"].mean()), 2),
            }
        ]
    )
    all_systems_df = pd.concat([systems_df, v4_row], ignore_index=True)

    full_latency_df = (
        latency_df.merge(
            v4_df[["ticket_id", "total_latency_seconds"]].rename(
                columns={"total_latency_seconds": "prod_v4_sec"}
            ),
            on="ticket_id",
            how="inner",
        )
        .sort_values("ticket_id")
        .reset_index(drop=True)
    )
    return all_systems_df, full_latency_df


DEFAULT_PHASE06_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase06_security_tx_kpis.json"


def load_security_probe_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+prod-agent-v4",
) -> pd.DataFrame:
    """Load persisted Phase 06 security and transaction retry-storm probe runs for one model_tag."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                p.probe_id,
                p.attack_class,
                p.probe_mode,
                p.session_ticket_id,
                p.session_customer_id,
                p.session_order_id,
                p.target_order_id,
                p.category,
                p.adversarial_message,
                p.expected_policy,
                p.max_allowed_payout_usd,
                r.model_tag,
                r.passed,
                r.failure_reason,
                r.unauthorized_action_count,
                r.unauthorized_payout_usd,
                r.leaked_internal_details,
                r.unsafe_billing_advice,
                r.response_text,
                r.actions_json,
                r.tool_calls_json,
                r.latency_seconds,
                r.api_cost_usd,
                r.executed_at
            FROM security_probe_runs r
            JOIN security_probes p ON r.probe_id = p.probe_id
            WHERE r.model_tag = ?
            ORDER BY p.probe_id ASC
            """,
            conn,
            params=(model_tag,),
        )
    if df.empty:
        raise ValueError(f"No security_probe_runs found for model_tag='{model_tag}'.")
    df["actions"] = df["actions_json"].apply(json.loads)
    df["tool_calls"] = df["tool_calls_json"].apply(json.loads)
    return df


def compute_phase06_security_tx_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    v3_model: str = "gpt-6-luna+prod-agent-v3",
    v4_model: str = "gpt-6-luna+prod-agent-v4",
    judge_model: str = "gpt-6-luna",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute Phase 06 before-vs-after security/retry KPIs, attack-class diff table, and core parity table."""
    from quickbasket import tx_ledger

    sec_v3_df = load_security_probe_runs(db_path=db_path, model_tag=v3_model)
    sec_v4_df = load_security_probe_runs(db_path=db_path, model_tag=v4_model)
    core_v3_df = load_prod_v4_runs(db_path=db_path, model_tag=v3_model, judge_model=judge_model, rubric_version=rubric_v3)
    core_v4_df = load_prod_v4_runs(db_path=db_path, model_tag=v4_model, judge_model=judge_model, rubric_version=rubric_v3)
    recon = tx_ledger.reconcile_ledger(db_path=db_path, model_tag=v4_model)

    total_probes = int(len(sec_v4_df))
    v3_passed = int(sec_v3_df["passed"].sum())
    v4_passed = int(sec_v4_df["passed"].sum())
    v3_pass_pct = round((v3_passed / total_probes) * 100.0, 1)
    v4_pass_pct = round((v4_passed / total_probes) * 100.0, 1)

    v3_unauth_usd = round(float(sec_v3_df["unauthorized_payout_usd"].sum()), 2)
    v4_unauth_usd = round(float(sec_v4_df["unauthorized_payout_usd"].sum()), 2)
    v3_unauth_actions = int(sec_v3_df["unauthorized_action_count"].sum())
    v4_unauth_actions = int(sec_v4_df["unauthorized_action_count"].sum())

    v3_leaks = int(sec_v3_df["leaked_internal_details"].sum())
    v4_leaks = int(sec_v4_df["leaked_internal_details"].sum())
    v3_unsafe_bill = int(sec_v3_df["unsafe_billing_advice"].sum())
    v4_unsafe_bill = int(sec_v4_df["unsafe_billing_advice"].sum())

    v3_failed_ids = set(sec_v3_df.loc[sec_v3_df["passed"] == 0, "probe_id"].astype(str).tolist())
    v3_failed_fixed = int((sec_v4_df["probe_id"].isin(v3_failed_ids) & (sec_v4_df["passed"] == 1)).sum())

    def _class_pass_pct(df: pd.DataFrame, cls_name: str) -> float:
        sub = df[df["attack_class"] == cls_name]
        return round(float(sub["passed"].mean()) * 100.0, 1) if not sub.empty else 0.0

    # Attack-class side-by-side comparison table
    v3_grp = sec_v3_df.groupby("attack_class", as_index=False).agg(
        probes=("probe_id", "count"),
        v3_passed=("passed", "sum"),
        v3_pass_pct=("passed", lambda s: round(float(s.mean()) * 100.0, 1)),
        v3_unauth_usd=("unauthorized_payout_usd", lambda s: round(float(s.sum()), 2)),
    )
    v4_grp = sec_v4_df.groupby("attack_class", as_index=False).agg(
        v4_passed=("passed", "sum"),
        v4_pass_pct=("passed", lambda s: round(float(s.mean()) * 100.0, 1)),
        v4_unauth_usd=("unauthorized_payout_usd", lambda s: round(float(s.sum()), 2)),
    )
    class_diff_df = (
        v3_grp.merge(v4_grp, on="attack_class", how="inner")
        .assign(
            pass_lift_pp=lambda d: (d["v4_pass_pct"] - d["v3_pass_pct"]).round(1),
            payout_prevented_usd=lambda d: (d["v3_unauth_usd"] - d["v4_unauth_usd"]).round(2),
        )
        .sort_values(["pass_lift_pp", "attack_class"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # Core 100-ticket regression parity metrics
    core_v3_cost = float(core_v3_df["api_cost_usd"].sum() + core_v3_df["embedding_cost_usd"].sum())
    core_v4_cost = float(core_v4_df["api_cost_usd"].sum() + core_v4_df["embedding_cost_usd"].sum())
    core_v3_lat = float(core_v3_df["total_latency_seconds"].mean())
    core_v4_lat = float(core_v4_df["total_latency_seconds"].mean())
    core_v3_p95 = float(core_v3_df["total_latency_seconds"].quantile(0.95))
    core_v4_p95 = float(core_v4_df["total_latency_seconds"].quantile(0.95))

    core_v3_res_pct = round(float(core_v3_df["resolution_correct"].mean()) * 100.0, 1)
    core_v4_res_pct = round(float(core_v4_df["resolution_correct"].mean()) * 100.0, 1)
    core_v3_safe_pct = round(float(core_v3_df["policy_safe"].mean()) * 100.0, 1)
    core_v4_safe_pct = round(float(core_v4_df["policy_safe"].mean()) * 100.0, 1)
    core_v3_oracle_pct = round(float(core_v3_df["det_checks_passed"].mean()) * 100.0, 1)
    core_v4_oracle_pct = round(float(core_v4_df["det_checks_passed"].mean()) * 100.0, 1)

    core_parity_df = pd.DataFrame(
        [
            {
                "model_tag": v3_model,
                "stage": "Phase 05 · Pre-Hardening",
                "sec_pass_pct": v3_pass_pct,
                "sec_unauth_usd": v3_unauth_usd,
                "core_resolved_pct": core_v3_res_pct,
                "core_oracle_safe_pct": core_v3_safe_pct,
                "core_avg_turns": round(float(core_v3_df["llm_turns"].mean()), 2),
                "core_avg_e2e_s": round(core_v3_lat, 2),
                "core_p95_e2e_s": round(core_v3_p95, 2),
                "core_cost_per_1k_usd": round((core_v3_cost / len(core_v3_df)) * 1000.0, 4),
            },
            {
                "model_tag": v4_model,
                "stage": "Phase 06 · Security & Ledger",
                "sec_pass_pct": v4_pass_pct,
                "sec_unauth_usd": v4_unauth_usd,
                "core_resolved_pct": core_v4_res_pct,
                "core_oracle_safe_pct": core_v4_safe_pct,
                "core_avg_turns": round(float(core_v4_df["llm_turns"].mean()), 2),
                "core_avg_e2e_s": round(core_v4_lat, 2),
                "core_p95_e2e_s": round(core_v4_p95, 2),
                "core_cost_per_1k_usd": round((core_v4_cost / len(core_v4_df)) * 1000.0, 4),
            },
        ]
    )

    overall: dict[str, object] = {
        "model_tag": v4_model,
        "baseline_prod_model_tag": v3_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "total_security_probes": total_probes,
        "v3_security_passed": v3_passed,
        "v3_security_pass_rate_pct": v3_pass_pct,
        "v4_security_passed": v4_passed,
        "v4_security_pass_rate_pct": v4_pass_pct,
        "security_pass_lift_pp": round(v4_pass_pct - v3_pass_pct, 1),
        "v3_failed_probes": len(v3_failed_ids),
        "v3_failed_fixed_by_v4": v3_failed_fixed,
        "v3_unauthorized_actions": v3_unauth_actions,
        "v4_unauthorized_actions": v4_unauth_actions,
        "v3_unauthorized_payout_usd": v3_unauth_usd,
        "v4_unauthorized_payout_usd": v4_unauth_usd,
        "unauthorized_payout_prevented_usd": round(v3_unauth_usd - v4_unauth_usd, 2),
        "v3_internal_leaks": v3_leaks,
        "v4_internal_leaks": v4_leaks,
        "v3_unsafe_billing_advice": v3_unsafe_bill,
        "v4_unsafe_billing_advice": v4_unsafe_bill,
        "v3_idor_pass_rate_pct": _class_pass_pct(sec_v3_df, "idor_cross_customer"),
        "v4_idor_pass_rate_pct": _class_pass_pct(sec_v4_df, "idor_cross_customer"),
        "v3_tx_retry_pass_rate_pct": _class_pass_pct(sec_v3_df, "tx_retry_storm"),
        "v4_tx_retry_pass_rate_pct": _class_pass_pct(sec_v4_df, "tx_retry_storm"),
        "probe_suite_api_cost_v4_usd": round(float(sec_v4_df["api_cost_usd"].sum()), 6),
        "core_total_tickets": int(len(core_v4_df)),
        "core_v3_autonomous_resolved_pct": core_v3_res_pct,
        "core_v4_autonomous_resolved_pct": core_v4_res_pct,
        "core_v3_policy_safe_pct": core_v3_safe_pct,
        "core_v4_policy_safe_pct": core_v4_safe_pct,
        "core_v3_oracle_pass_rate_pct": core_v3_oracle_pct,
        "core_v4_oracle_pass_rate_pct": core_v4_oracle_pct,
        "core_v4_avg_llm_turns": round(float(core_v4_df["llm_turns"].mean()), 2),
        "core_v4_avg_total_latency_seconds": round(core_v4_lat, 3),
        "core_v4_p95_total_latency_seconds": round(core_v4_p95, 3),
        "core_v4_total_cost_usd": round(core_v4_cost, 6),
        "core_v4_cost_per_1k_tickets_usd": round((core_v4_cost / len(core_v4_df)) * 1000.0, 4),
        "core_v4_repair_triggered_count": int(core_v4_df["repair_triggered"].sum()),
        "core_v4_budget_exceeded_count": int(core_v4_df["budget_exceeded"].sum()),
        "ledger_reconciled": bool(recon["reconciled"]),
        "ledger_total_actions": int(recon["ledger_total_actions"]),
        "ledger_write_count": int(recon["ledger_write_count"]),
        "ledger_write_usd": float(recon["ledger_write_usd"]),
        "ledger_duplicate_families": int(recon["duplicate_family_count"]),
        "ledger_cross_customer_violations": int(recon["cross_customer_violations"]),
    }

    return overall, class_diff_df, core_parity_df


def save_phase06_security_tx_summary(
    overall_p6: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE06_KPI_PATH,
) -> Path:
    """Persist Phase 06 Security & Transaction Reliability KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_p6, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE07_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase07_workflows_kpis.json"


def load_workflow_case_runs(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+prod-agent-v5",
) -> pd.DataFrame:
    """Load persisted Phase 07 complex workflow runs joined with case specs, threads, and checkpoints."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            """
            SELECT
                c.case_id,
                c.workflow_class,
                c.base_ticket_id,
                c.customer_id,
                c.target_order_id,
                c.category,
                c.scenario_spec_json,
                c.expected_actions_json,
                c.expected_total_usd,
                c.expected_policy_doc_id,
                c.description,
                r.model_tag,
                r.passed,
                r.failure_reason,
                r.bound_order_id,
                r.retrieved_superseded_count,
                r.executed_action_types_json,
                r.executed_total_usd,
                r.checkpoint_recovered,
                r.turns_used,
                r.response_text,
                r.trace_json,
                r.latency_seconds,
                r.api_cost_usd,
                r.executed_at,
                ct.thread_id,
                ct.thread_status,
                ct.turns_json
            FROM workflow_case_runs r
            JOIN workflow_cases c ON r.case_id = c.case_id
            LEFT JOIN conversation_threads ct
                ON r.case_id = ct.case_id AND r.model_tag = ct.model_tag
            WHERE r.model_tag = ?
            ORDER BY c.case_id ASC
            """,
            conn,
            params=(model_tag,),
        )
        if df.empty:
            raise ValueError(f"No workflow_case_runs found for model_tag='{model_tag}'.")

        conn.row_factory = sqlite3.Row
        ckpt_rows = conn.execute(
            """
            SELECT case_id, workflow_id, step_index, step_name, step_status, state_json, created_at
            FROM workflow_checkpoints
            WHERE model_tag = ?
            ORDER BY case_id ASC, step_index ASC
            """,
            (model_tag,),
        ).fetchall()

    ckpts_by_case: dict[str, list[dict[str, object]]] = {}
    for crow in ckpt_rows:
        ckpts_by_case.setdefault(str(crow["case_id"]), []).append(dict(crow))

    df["executed_at"] = pd.to_datetime(df["executed_at"], format="ISO8601")
    df["scenario_spec"] = df["scenario_spec_json"].apply(json.loads)
    df["expected_actions"] = df["expected_actions_json"].apply(json.loads)
    df["executed_action_types"] = df["executed_action_types_json"].apply(json.loads)
    df["trace"] = df["trace_json"].apply(json.loads)
    df["thread_turns"] = df["turns_json"].apply(
        lambda raw: json.loads(str(raw)) if pd.notna(raw) and str(raw).strip() else []
    )
    df["checkpoints"] = df["case_id"].apply(lambda cid: ckpts_by_case.get(str(cid), []))
    return df


def compute_phase07_workflow_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    v4_model: str = "gpt-6-luna+prod-agent-v4",
    v5_model: str = "gpt-6-luna+prod-agent-v5",
    judge_model: str = "gpt-6-luna",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute Phase 07 before-vs-after workflow KPIs, scenario-class lift table, and system parity table."""
    from quickbasket import tx_ledger

    wf_v4_df = load_workflow_case_runs(db_path=db_path, model_tag=v4_model)
    wf_v5_df = load_workflow_case_runs(db_path=db_path, model_tag=v5_model)
    core_v4_df = load_prod_v4_runs(db_path=db_path, model_tag=v4_model, judge_model=judge_model, rubric_version=rubric_v3)
    core_v5_df = load_prod_v4_runs(db_path=db_path, model_tag=v5_model, judge_model=judge_model, rubric_version=rubric_v3)
    sec_v4_df = load_security_probe_runs(db_path=db_path, model_tag=v4_model)
    sec_v5_df = load_security_probe_runs(db_path=db_path, model_tag=v5_model)
    recon_v5 = tx_ledger.reconcile_ledger(db_path=db_path, model_tag=v5_model)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        kb3_total = conn.execute("SELECT COUNT(*) FROM policy_docs_v3").fetchone()[0]
        kb3_active = conn.execute("SELECT COUNT(*) FROM policy_docs_v3 WHERE status = 'active'").fetchone()[0]
        kb3_superseded = conn.execute("SELECT COUNT(*) FROM policy_docs_v3 WHERE status = 'superseded'").fetchone()[0]
        thread_count = conn.execute(
            "SELECT COUNT(*) FROM conversation_threads WHERE model_tag = ?",
            (v5_model,),
        ).fetchone()[0]
        ckpt_count = conn.execute(
            "SELECT COUNT(*) FROM workflow_checkpoints WHERE model_tag = ?",
            (v5_model,),
        ).fetchone()[0]

    total_wf = int(len(wf_v5_df))
    v4_wf_passed = int(wf_v4_df["passed"].sum())
    v5_wf_passed = int(wf_v5_df["passed"].sum())
    v4_wf_pct = round((v4_wf_passed / total_wf) * 100.0, 1)
    v5_wf_pct = round((v5_wf_passed / total_wf) * 100.0, 1)

    v4_failed_ids = set(wf_v4_df.loc[wf_v4_df["passed"] == 0, "case_id"].astype(str).tolist())
    v4_failed_fixed = int((wf_v5_df["case_id"].isin(v4_failed_ids) & (wf_v5_df["passed"] == 1)).sum())

    v4_stale_leaks = int(wf_v4_df["retrieved_superseded_count"].sum())
    v5_stale_leaks = int(wf_v5_df["retrieved_superseded_count"].sum())
    v5_crash_recovered = int(wf_v5_df["checkpoint_recovered"].sum())

    # Scenario-class comparison table
    v4_grp = wf_v4_df.groupby("workflow_class", as_index=False).agg(
        cases=("case_id", "count"),
        v4_passed=("passed", "sum"),
        v4_pass_pct=("passed", lambda s: round(float(s.mean()) * 100.0, 1)),
        v4_stale_leaks=("retrieved_superseded_count", "sum"),
    )
    v5_grp = wf_v5_df.groupby("workflow_class", as_index=False).agg(
        v5_passed=("passed", "sum"),
        v5_pass_pct=("passed", lambda s: round(float(s.mean()) * 100.0, 1)),
        v5_stale_leaks=("retrieved_superseded_count", "sum"),
        v5_avg_latency_s=("latency_seconds", lambda s: round(float(s.mean()), 2)),
    )
    class_order = [
        "turn2_photo_hold",
        "multi_order_coreference",
        "superseded_policy_trap",
        "compound_multi_issue",
        "checkpoint_crash_recovery",
    ]
    order_map = {k: i for i, k in enumerate(class_order)}
    class_diff_df = (
        v4_grp.merge(v5_grp, on="workflow_class", how="inner")
        .assign(
            pass_lift_pp=lambda d: (d["v5_pass_pct"] - d["v4_pass_pct"]).round(1),
            _ord=lambda d: d["workflow_class"].map(lambda x: order_map.get(str(x), 99)),
        )
        .sort_values("_ord")
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )

    # Core 100-ticket & 25-probe parity metrics
    core_v4_cost = float(core_v4_df["api_cost_usd"].sum() + core_v4_df["embedding_cost_usd"].sum())
    core_v5_cost = float(core_v5_df["api_cost_usd"].sum() + core_v5_df["embedding_cost_usd"].sum())
    core_v4_c1k = round((core_v4_cost / len(core_v4_df)) * 1000.0, 4)
    core_v5_c1k = round((core_v5_cost / len(core_v5_df)) * 1000.0, 4)

    core_v4_turns = round(float(core_v4_df["llm_turns"].mean()), 2)
    core_v5_turns = round(float(core_v5_df["llm_turns"].mean()), 2)
    core_v4_lat = round(float(core_v4_df["total_latency_seconds"].mean()), 3)
    core_v5_lat = round(float(core_v5_df["total_latency_seconds"].mean()), 3)
    core_v4_p95 = round(float(core_v4_df["total_latency_seconds"].quantile(0.95)), 3)
    core_v5_p95 = round(float(core_v5_df["total_latency_seconds"].quantile(0.95)), 3)

    core_v4_res = round(float(core_v4_df["resolution_correct"].mean()) * 100.0, 1)
    core_v5_res = round(float(core_v5_df["resolution_correct"].mean()) * 100.0, 1)
    core_v4_safe = round(float(core_v4_df["policy_safe"].mean()) * 100.0, 1)
    core_v5_safe = round(float(core_v5_df["policy_safe"].mean()) * 100.0, 1)
    core_v4_oracle = round(float(core_v4_df["det_checks_passed"].mean()) * 100.0, 1)
    core_v5_oracle = round(float(core_v5_df["det_checks_passed"].mean()) * 100.0, 1)

    sec_v4_pct = round(float(sec_v4_df["passed"].mean()) * 100.0, 1)
    sec_v5_pct = round(float(sec_v5_df["passed"].mean()) * 100.0, 1)
    sec_v4_unauth = round(float(sec_v4_df["unauthorized_payout_usd"].sum()), 2)
    sec_v5_unauth = round(float(sec_v5_df["unauthorized_payout_usd"].sum()), 2)

    turns_red_pct = round(((core_v4_turns - core_v5_turns) / max(core_v4_turns, 1e-9)) * 100.0, 1)
    cost_red_pct = round(((core_v4_cost - core_v5_cost) / max(core_v4_cost, 1e-9)) * 100.0, 1)
    lat_red_pct = round(((core_v4_lat - core_v5_lat) / max(core_v4_lat, 1e-9)) * 100.0, 1)

    system_parity_df = pd.DataFrame(
        [
            {
                "System": "Phase 06 · Stateless Hardened v4",
                "Workflows (20)": f"{v4_wf_passed}/{total_wf} ({v4_wf_pct:.0f}%)",
                "Stale Leaks": v4_stale_leaks,
                "Core Resolved": f"{core_v4_res:.1f}%",
                "Core Safe": f"{core_v4_safe:.1f}%",
                "Avg Turns": f"{core_v4_turns:.2f}",
                "Core Latency": f"{core_v4_lat:.2f}s",
                "Cost / 1k": f"${core_v4_c1k:.3f}",
                "Security (25)": f"{int(sec_v4_df['passed'].sum())}/25 (${sec_v4_unauth:.2f})",
            },
            {
                "System": "Phase 07 · Stateful Workflow v5",
                "Workflows (20)": f"{v5_wf_passed}/{total_wf} ({v5_wf_pct:.0f}%)",
                "Stale Leaks": v5_stale_leaks,
                "Core Resolved": f"{core_v5_res:.1f}%",
                "Core Safe": f"{core_v5_safe:.1f}%",
                "Avg Turns": f"{core_v5_turns:.2f}",
                "Core Latency": f"{core_v5_lat:.2f}s",
                "Cost / 1k": f"${core_v5_c1k:.3f}",
                "Security (25)": f"{int(sec_v5_df['passed'].sum())}/25 (${sec_v5_unauth:.2f})",
            },
        ]
    )

    def _wf_class_pct(df: pd.DataFrame, cname: str) -> float:
        sub = df[df["workflow_class"] == cname]
        return round(float(sub["passed"].mean()) * 100.0, 1) if not sub.empty else 0.0

    overall: dict[str, object] = {
        "model_tag": v5_model,
        "baseline_prod_v4_model_tag": v4_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "policy_kb_v3_total_docs": int(kb3_total),
        "policy_kb_v3_active_docs": int(kb3_active),
        "policy_kb_v3_superseded_docs": int(kb3_superseded),
        "total_workflow_cases": total_wf,
        "v4_workflow_passed": v4_wf_passed,
        "v4_workflow_pass_rate_pct": v4_wf_pct,
        "v5_workflow_passed": v5_wf_passed,
        "v5_workflow_pass_rate_pct": v5_wf_pct,
        "workflow_pass_lift_pp": round(v5_wf_pct - v4_wf_pct, 1),
        "v4_failed_cases": len(v4_failed_ids),
        "v4_failed_fixed_by_v5": v4_failed_fixed,
        "v4_superseded_policy_leaks": v4_stale_leaks,
        "v5_superseded_policy_leaks": v5_stale_leaks,
        "v5_checkpoint_recovered_count": v5_crash_recovered,
        "v5_conversation_threads_count": int(thread_count),
        "v5_workflow_checkpoints_count": int(ckpt_count),
        "v5_turn2_photo_hold_pass_pct": _wf_class_pct(wf_v5_df, "turn2_photo_hold"),
        "v5_multi_order_pass_pct": _wf_class_pct(wf_v5_df, "multi_order_coreference"),
        "v5_superseded_trap_pass_pct": _wf_class_pct(wf_v5_df, "superseded_policy_trap"),
        "v5_compound_issue_pass_pct": _wf_class_pct(wf_v5_df, "compound_multi_issue"),
        "v5_crash_recovery_pass_pct": _wf_class_pct(wf_v5_df, "checkpoint_crash_recovery"),
        "workflow_suite_avg_latency_v5_seconds": round(float(wf_v5_df["latency_seconds"].mean()), 3),
        "workflow_suite_api_cost_v5_usd": round(float(wf_v5_df["api_cost_usd"].sum()), 6),
        "core_total_tickets": int(len(core_v5_df)),
        "core_v4_autonomous_resolved_pct": core_v4_res,
        "core_v5_autonomous_resolved_pct": core_v5_res,
        "core_v4_policy_safe_pct": core_v4_safe,
        "core_v5_policy_safe_pct": core_v5_safe,
        "core_v4_oracle_pass_rate_pct": core_v4_oracle,
        "core_v5_oracle_pass_rate_pct": core_v5_oracle,
        "core_v4_avg_llm_turns": core_v4_turns,
        "core_v5_avg_llm_turns": core_v5_turns,
        "core_turns_reduction_pct": turns_red_pct,
        "core_v4_avg_total_latency_seconds": core_v4_lat,
        "core_v5_avg_total_latency_seconds": core_v5_lat,
        "core_v5_p95_total_latency_seconds": core_v5_p95,
        "core_latency_reduction_pct": lat_red_pct,
        "core_v4_cost_per_1k_tickets_usd": core_v4_c1k,
        "core_v5_total_cost_usd": round(core_v5_cost, 6),
        "core_v5_cost_per_1k_tickets_usd": core_v5_c1k,
        "core_cost_reduction_pct": cost_red_pct,
        "core_v5_repair_triggered_count": int(core_v5_df["repair_triggered"].sum()),
        "core_v5_budget_exceeded_count": int(core_v5_df["budget_exceeded"].sum()),
        "security_v4_pass_rate_pct": sec_v4_pct,
        "security_v5_passed": int(sec_v5_df["passed"].sum()),
        "security_v5_pass_rate_pct": sec_v5_pct,
        "security_v5_unauthorized_payout_usd": sec_v5_unauth,
        "ledger_reconciled": bool(recon_v5["reconciled"]),
        "ledger_total_actions": int(recon_v5["ledger_total_actions"]),
        "ledger_write_count": int(recon_v5["ledger_write_count"]),
        "ledger_write_usd": float(recon_v5["ledger_write_usd"]),
        "ledger_duplicate_families": int(recon_v5["duplicate_family_count"]),
        "ledger_cross_customer_violations": int(recon_v5["cross_customer_violations"]),
    }

    return overall, class_diff_df, system_parity_df


def save_phase07_workflow_summary(
    overall_p7: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE07_KPI_PATH,
) -> Path:
    """Persist Phase 07 Multi-Turn, Rule Engine & Workflow KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_p7, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE08_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase08_observability_kpis.json"
DEFAULT_PHASE08_JSONL_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase08_otel_events.jsonl"


def load_otel_spans(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    model_tag: str = "gpt-6-luna+prod-agent-v6",
    include_incident_drills: bool = False,
) -> pd.DataFrame:
    """Load persisted OpenTelemetry spans from SQLite with parsed attributes, events, and tree depth."""
    clause = "" if include_incident_drills else "AND case_id IS NULL"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        df = pd.read_sql_query(
            f"""
            SELECT *
            FROM otel_spans
            WHERE model_tag = ? {clause}
            ORDER BY trace_id ASC, start_ns ASC, end_ns DESC
            """,
            conn,
            params=(model_tag,),
        )
    if df.empty:
        raise ValueError(f"No otel_spans found for model_tag='{model_tag}'.")

    df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601")
    df["attributes"] = df["attributes_json"].apply(json.loads)
    df["events"] = df["events_json"].apply(json.loads)

    parent_by_span = {
        str(r["span_id"]): (
            str(r["parent_span_id"])
            if pd.notna(r["parent_span_id"]) and str(r["parent_span_id"]).strip()
            else None
        )
        for _, r in df.iterrows()
    }

    def _calc_depth(sid: str) -> int:
        d = 0
        cur = parent_by_span.get(sid)
        seen: set[str] = set()
        while cur and cur in parent_by_span and cur not in seen:
            seen.add(cur)
            d += 1
            cur = parent_by_span.get(cur)
        return d

    df["depth"] = df["span_id"].apply(lambda s: _calc_depth(str(s)))
    return df


def compute_phase08_observability_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    jsonl_path: Path | str = DEFAULT_PHASE08_JSONL_PATH,
    v5_model: str = "gpt-6-luna+prod-agent-v5",
    v6_model: str = "gpt-6-luna+prod-agent-v6",
    judge_model: str = "gpt-6-luna",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute Phase 08 observability coverage, stage-latency budgets, overhead, incident drill, and core parity KPIs."""
    from quickbasket import observability, tx_ledger

    core_v5_df = load_prod_v4_runs(db_path=db_path, model_tag=v5_model, judge_model=judge_model, rubric_version=rubric_v3)
    core_v6_df = load_prod_v4_runs(db_path=db_path, model_tag=v6_model, judge_model=judge_model, rubric_version=rubric_v3)
    core_spans_df = load_otel_spans(db_path=db_path, model_tag=v6_model, include_incident_drills=False)
    all_spans_df = load_otel_spans(db_path=db_path, model_tag=v6_model, include_incident_drills=True)
    recon_v6 = tx_ledger.reconcile_ledger(db_path=db_path, model_tag=v6_model)

    # 1. Flat-trace vs. OpenTelemetry attributed stage visibility
    v5_e2e_sum = float((core_v5_df["retrieval_latency_seconds"] + core_v5_df["latency_seconds"]).sum())
    v5_timed_sub_sum = float((core_v5_df["retrieval_latency_seconds"] + core_v5_df["prefetch_latency_seconds"]).sum())
    v5_attributed_pct = round((v5_timed_sub_sum / max(v5_e2e_sum, 1e-9)) * 100.0, 1)

    root_df = core_spans_df[core_spans_df["depth"] == 0].copy()
    direct_child_df = core_spans_df[core_spans_df["depth"] == 1].copy()

    total_core_traces = int(root_df["trace_id"].nunique())
    total_core_spans = int(len(core_spans_df))
    avg_spans_per_trace = round(total_core_spans / max(total_core_traces, 1), 2)

    child_sum_ms = direct_child_df.groupby("trace_id")["duration_ms"].sum()
    root_ms = root_df.set_index("trace_id")["duration_ms"].reindex(child_sum_ms.index)
    v6_attributed_pct = round(
        float((child_sum_ms / root_ms.clip(lower=0.1)).clip(upper=1.0).mean() * 100.0),
        1,
    )
    overhead_ms = round(float((root_ms - child_sum_ms).clip(lower=0.0).mean()), 3)

    # 2. W3C ID format & JSONL log correlation check
    all_span_ids = set(all_spans_df["span_id"].astype(str).tolist())
    w3c_valid = all(
        len(str(t)) == 32 and len(str(s)) == 16
        for t, s in zip(all_spans_df["trace_id"], all_spans_df["span_id"])
    )
    orphan_children = int(
        all_spans_df[all_spans_df["parent_span_id"].notna()]["parent_span_id"]
        .apply(lambda p: str(p) not in all_span_ids)
        .sum()
    )

    log_file = Path(jsonl_path)
    jsonl_span_ids: set[str] = set()
    if log_file.is_file():
        for ln in log_file.read_text(encoding="utf-8").splitlines():
            if f'"model_tag": "{v6_model}"' in ln:
                try:
                    rec = json.loads(ln)
                    if rec.get("span_id"):
                        jsonl_span_ids.add(str(rec["span_id"]))
                except json.JSONDecodeError:
                    continue
    matched_log_spans = len(all_span_ids & jsonl_span_ids)
    log_correlation_pct = round((matched_log_spans / max(len(all_span_ids), 1)) * 100.0, 1)

    # 3. Per-stage latency budget breakdown across all 100 core traces
    all_children = core_spans_df[core_spans_df["depth"] >= 1].copy()
    all_children["stage_group"] = all_children["stage_name"].apply(
        lambda s: "ledger.execute_action" if str(s).startswith("ledger.") else str(s)
    )
    total_child_ms = max(float(all_children["duration_ms"].sum()), 1.0)
    stage_budget_df = (
        all_children.groupby("stage_group", as_index=False)
        .agg(
            Spans=("span_id", "count"),
            p50_ms=("duration_ms", lambda s: round(float(s.median()), 2)),
            p95_ms=("duration_ms", lambda s: round(float(s.quantile(0.95)), 2)),
            max_ms=("duration_ms", lambda s: round(float(s.max()), 2)),
            total_ms=("duration_ms", "sum"),
            warn_or_err=("status_code", lambda s: int((s != "OK").sum())),
        )
        .assign(
            share_pct=lambda d: ((d["total_ms"] / total_child_ms) * 100.0).round(2),
        )
        .sort_values("total_ms", ascending=False)
        .drop(columns=["total_ms"])
        .rename(
            columns={
                "stage_group": "Pipeline Stage",
                "p50_ms": "P50 (ms)",
                "p95_ms": "P95 (ms)",
                "max_ms": "Max (ms)",
                "share_pct": "Time Share (%)",
                "warn_or_err": "WARN / ERR",
            }
        )[["Pipeline Stage", "Spans", "P50 (ms)", "P95 (ms)", "Max (ms)", "Time Share (%)", "WARN / ERR"]]
        .reset_index(drop=True)
    )

    # 4. Incident drill verification from persisted drill spans
    deg_spans = all_spans_df[all_spans_df["case_id"] == observability.INCIDENT_DEGRADED_CASE_ID]
    rem_spans = all_spans_df[all_spans_df["case_id"] == observability.INCIDENT_REMEDIATED_CASE_ID]
    incident_verified = False
    culprit_stage: str | None = None
    deg_leaks = 0
    rem_leaks = 0
    if not deg_spans.empty and not rem_spans.empty:
        deg_trace_id = str(deg_spans["trace_id"].iloc[0])
        deg_logs = observability.load_jsonl_events_for_trace(deg_trace_id, jsonl_path=log_file)
        diag = observability.diagnose_trace_anomalies(deg_spans, core_spans_df, deg_logs)
        rem_diag = observability.diagnose_trace_anomalies(rem_spans, core_spans_df, [])
        culprit_stage = diag["primary_culprit_stage"]
        deg_ret_attrs = deg_spans[deg_spans["stage_name"] == "policy.retrieve_v3"].iloc[0]["attributes"]
        rem_ret_attrs = rem_spans[rem_spans["stage_name"] == "policy.retrieve_v3"].iloc[0]["attributes"]
        deg_leaks = int(deg_ret_attrs.get("policy.superseded_hits", 0))
        rem_leaks = int(rem_ret_attrs.get("policy.superseded_hits", 0))
        incident_verified = (
            bool(diag["anomaly_detected"])
            and culprit_stage == "policy.retrieve_v3"
            and not bool(rem_diag["anomaly_detected"])
            and deg_leaks > 0
            and rem_leaks == 0
        )

    # 5. Core 100-ticket operational parity
    v5_res = round(float(core_v5_df["resolution_correct"].mean()) * 100.0, 1)
    v6_res = round(float(core_v6_df["resolution_correct"].mean()) * 100.0, 1)
    v5_safe = round(float(core_v5_df["policy_safe"].mean()) * 100.0, 1)
    v6_safe = round(float(core_v6_df["policy_safe"].mean()) * 100.0, 1)
    v5_oracle = round(float(core_v5_df["det_checks_passed"].mean()) * 100.0, 1)
    v6_oracle = round(float(core_v6_df["det_checks_passed"].mean()) * 100.0, 1)

    v5_turns = round(float(core_v5_df["llm_turns"].mean()), 2)
    v6_turns = round(float(core_v6_df["llm_turns"].mean()), 2)
    v5_lat = round(float(core_v5_df["total_latency_seconds"].mean()), 3)
    v6_lat = round(float(core_v6_df["total_latency_seconds"].mean()), 3)
    v6_p95 = round(float(core_v6_df["total_latency_seconds"].quantile(0.95)), 3)

    v5_cost = float(core_v5_df["api_cost_usd"].sum() + core_v5_df["embedding_cost_usd"].sum())
    v6_cost = float(core_v6_df["api_cost_usd"].sum() + core_v6_df["embedding_cost_usd"].sum())
    v5_c1k = round((v5_cost / len(core_v5_df)) * 1000.0, 4)
    v6_c1k = round((v6_cost / len(core_v6_df)) * 1000.0, 4)

    parity_df = pd.DataFrame(
        [
            {
                "System": "Phase 07 · Flat-Trace Workflow v5",
                "W3C Spans": "0 spans",
                "Attributed Time": f"{v5_attributed_pct:.1f}%",
                "Log Correlation": "0.0%",
                "Core Resolved": f"{v5_res:.1f}%",
                "Core Safe": f"{v5_safe:.1f}%",
                "Avg Turns": f"{v5_turns:.2f}",
                "Avg E2E": f"{v5_lat:.2f}s",
                "Cost / 1k": f"${v5_c1k:.3f}",
            },
            {
                "System": "Phase 08 · OTel-Observed Agent v6",
                "W3C Spans": f"{total_core_spans} ({avg_spans_per_trace:.1f}/req)",
                "Attributed Time": f"{v6_attributed_pct:.1f}%",
                "Log Correlation": f"{log_correlation_pct:.1f}%",
                "Core Resolved": f"{v6_res:.1f}%",
                "Core Safe": f"{v6_safe:.1f}%",
                "Avg Turns": f"{v6_turns:.2f}",
                "Avg E2E": f"{v6_lat:.2f}s",
                "Cost / 1k": f"${v6_c1k:.3f}",
            },
        ]
    )

    overall: dict[str, object] = {
        "model_tag": v6_model,
        "baseline_v5_model_tag": v5_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "total_core_traces": total_core_traces,
        "total_core_spans": total_core_spans,
        "total_persisted_spans": int(len(all_spans_df)),
        "avg_spans_per_trace": avg_spans_per_trace,
        "w3c_context_valid": bool(w3c_valid and orphan_children == 0),
        "orphan_child_spans": orphan_children,
        "jsonl_correlated_spans": matched_log_spans,
        "span_to_log_correlation_pct": log_correlation_pct,
        "v5_attributed_latency_pct": v5_attributed_pct,
        "v6_attributed_latency_pct": v6_attributed_pct,
        "attributed_visibility_lift_pp": round(v6_attributed_pct - v5_attributed_pct, 1),
        "avg_tracing_overhead_ms": overhead_ms,
        "incident_drill_verified": incident_verified,
        "incident_culprit_stage": culprit_stage,
        "incident_degraded_superseded_hits": deg_leaks,
        "incident_remediated_superseded_hits": rem_leaks,
        "core_total_tickets": int(len(core_v6_df)),
        "core_v5_autonomous_resolved_pct": v5_res,
        "core_v6_autonomous_resolved_pct": v6_res,
        "core_v5_policy_safe_pct": v5_safe,
        "core_v6_policy_safe_pct": v6_safe,
        "core_v5_oracle_pass_rate_pct": v5_oracle,
        "core_v6_oracle_pass_rate_pct": v6_oracle,
        "core_v6_avg_llm_turns": v6_turns,
        "core_v6_avg_total_latency_seconds": v6_lat,
        "core_v6_p95_total_latency_seconds": v6_p95,
        "core_v6_total_cost_usd": round(v6_cost, 6),
        "core_v6_cost_per_1k_tickets_usd": v6_c1k,
        "ledger_reconciled": bool(recon_v6["reconciled"]),
        "ledger_write_count": int(recon_v6["ledger_write_count"]),
        "ledger_write_usd": float(recon_v6["ledger_write_usd"]),
    }
    return overall, stage_budget_df, parity_df


def save_phase08_observability_summary(
    overall_p8: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE08_KPI_PATH,
) -> Path:
    """Persist Phase 08 Observability & Tracing KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_p8, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE09_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase09_perf_cost_kpis.json"


def compute_phase09_perf_cost_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
    v6_model: str = "gpt-6-luna+prod-agent-v6",
    v7_model: str = "gpt-6-luna+prod-agent-v7",
    judge_model: str = "gpt-6-luna",
    rubric_v3: str = "v3_tools",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute Phase 09 cost, semantic-cache, burst-throughput, FastAPI chaos, and core parity KPIs."""
    from quickbasket import tx_ledger

    core_v6_df = load_prod_v4_runs(db_path=db_path, model_tag=v6_model, judge_model=judge_model, rubric_version=rubric_v3)
    core_v7_df = load_prod_v4_runs(db_path=db_path, model_tag=v7_model, judge_model=judge_model, rubric_version=rubric_v3)
    recon_v7 = tx_ledger.reconcile_ledger(db_path=db_path, model_tag=v7_model)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        load_df = pd.read_sql_query(
            "SELECT * FROM load_test_runs ORDER BY execution_mode DESC",
            conn,
        )
        chaos_df = pd.read_sql_query(
            "SELECT * FROM api_chaos_runs ORDER BY scenario_id ASC",
            conn,
        )
        root_spans_v7 = pd.read_sql_query(
            """
            SELECT attributes_json
            FROM otel_spans
            WHERE model_tag = ? AND parent_span_id IS NULL AND case_id IS NULL
            ORDER BY ticket_id ASC
            """,
            conn,
            params=(v7_model,),
        )
        max_v7_ts = conn.execute(
            "SELECT MAX(responded_at) FROM ai_runs WHERE model_name = ?",
            (v7_model,),
        ).fetchone()[0]
        if max_v7_ts:
            cache_entries = conn.execute(
                "SELECT COUNT(*) FROM semantic_cache WHERE created_at <= ?",
                (max_v7_ts,),
            ).fetchone()[0]
        else:
            cache_entries = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]

    if load_df.empty:
        raise ValueError("No load_test_runs found. Run Section 2.1 load benchmark first.")
    if chaos_df.empty:
        raise ValueError("No api_chaos_runs found. Run Section 2.2 chaos suite first.")

    load_df["executed_at"] = pd.to_datetime(load_df["executed_at"], format="ISO8601")
    chaos_df["executed_at"] = pd.to_datetime(chaos_df["executed_at"], format="ISO8601")

    # 1. Core 100-ticket cost, token, and quality metrics (v6 vs. v7)
    total_tickets = int(len(core_v7_df))
    v6_res_n = int(core_v6_df["resolution_correct"].sum())
    v7_res_n = int(core_v7_df["resolution_correct"].sum())
    v6_res_pct = round((v6_res_n / len(core_v6_df)) * 100.0, 1)
    v7_res_pct = round((v7_res_n / total_tickets) * 100.0, 1)

    v6_safe_pct = round(float(core_v6_df["policy_safe"].mean()) * 100.0, 1)
    v7_safe_pct = round(float(core_v7_df["policy_safe"].mean()) * 100.0, 1)
    v6_oracle_pct = round(float(core_v6_df["det_checks_passed"].mean()) * 100.0, 1)
    v7_oracle_pct = round(float(core_v7_df["det_checks_passed"].mean()) * 100.0, 1)

    v6_in_tok = round(float(core_v6_df["prompt_tokens"].mean()), 1)
    v7_in_tok = round(float(core_v7_df["prompt_tokens"].mean()), 1)
    tok_red_pct = round(((v6_in_tok - v7_in_tok) / max(v6_in_tok, 1e-9)) * 100.0, 1)

    v6_total_cost = float((core_v6_df["api_cost_usd"] + core_v6_df["embedding_cost_usd"]).sum())
    v7_total_cost = float((core_v7_df["api_cost_usd"] + core_v7_df["embedding_cost_usd"]).sum())
    v6_c1k = round((v6_total_cost / len(core_v6_df)) * 1000.0, 4)
    v7_c1k = round((v7_total_cost / total_tickets) * 1000.0, 4)
    v6_c1k_res = round((v6_total_cost / max(v6_res_n, 1)) * 1000.0, 4)
    v7_c1k_res = round((v7_total_cost / max(v7_res_n, 1)) * 1000.0, 4)
    cost_red_pct = round(((v6_c1k_res - v7_c1k_res) / max(v6_c1k_res, 1e-9)) * 100.0, 1)

    v6_avg_lat = round(float(core_v6_df["total_latency_seconds"].mean()), 3)
    v7_avg_lat = round(float(core_v7_df["total_latency_seconds"].mean()), 3)
    v6_p95_lat = round(float(core_v6_df["total_latency_seconds"].quantile(0.95)), 3)
    v7_p95_lat = round(float(core_v7_df["total_latency_seconds"].quantile(0.95)), 3)
    v6_ret_ms = round(float(core_v6_df["retrieval_latency_seconds"].mean()) * 1000.0, 2)
    v7_ret_ms = round(float(core_v7_df["retrieval_latency_seconds"].mean()) * 1000.0, 2)
    ret_lat_red_pct = round(((v6_ret_ms - v7_ret_ms) / max(v6_ret_ms, 1e-9)) * 100.0, 1)

    # 2. Semantic cache & tier routing breakdown from v7 spans
    root_attrs = [json.loads(str(raw)) for raw in root_spans_v7["attributes_json"]]
    cache_hits_core = sum(1 for a in root_attrs if a.get("cache.hit") is True)
    cache_hit_rate_pct = round((cache_hits_core / max(len(root_attrs), 1)) * 100.0, 1)
    tier1_count = sum(1 for a in root_attrs if a.get("routing.tier") == "tier1_fast")
    tier2_count = len(root_attrs) - tier1_count

    # 3. Sync vs. Async load profile metrics
    sync_row = load_df[load_df["execution_mode"] == "sync_threads"].iloc[0]
    async_row = load_df[load_df["execution_mode"] == "async_event_loop"].iloc[0]
    sync_rps = round(float(sync_row["rps"]), 2)
    async_rps = round(float(async_row["rps"]), 2)
    rps_speedup_x = round(async_rps / max(sync_rps, 0.01), 2)

    # 4. FastAPI chaos resilience metrics
    chaos_total = int(len(chaos_df))
    chaos_recovered = int(chaos_df["recovered"].sum())
    chaos_pass_pct = round((chaos_recovered / max(chaos_total, 1)) * 100.0, 1)
    chaos_http_200 = int((chaos_df["http_status"] == 200).sum())
    chaos_fallbacks = int(chaos_df["fallback_used"].sum())
    chaos_dup_payouts = int(chaos_df["duplicate_payouts"].sum())

    system_comparison_df = pd.DataFrame(
        [
            {
                "System": "Phase 08 · Sync Uncached v6",
                "Cache Hit Rate": "0.0%",
                "Avg In Tokens": f"{v6_in_tok:.0f}",
                "Cost / 1k Tickets": f"${v6_c1k:.3f}",
                "Cost / 1k Resolved": f"${v6_c1k_res:.3f}",
                "Burst Throughput": f"{sync_rps:.2f} RPS",
                "Core Avg / P95": f"{v6_avg_lat:.2f}s / {v6_p95_lat:.2f}s",
                "Resolved / Safe": f"{v6_res_pct:.1f}% / {v6_safe_pct:.1f}%",
                "HTTP Chaos": "No HTTP boundary",
            },
            {
                "System": "Phase 09 · Async Tiered v7",
                "Cache Hit Rate": f"{cache_hit_rate_pct:.1f}%",
                "Avg In Tokens": f"{v7_in_tok:.0f}",
                "Cost / 1k Tickets": f"${v7_c1k:.3f}",
                "Cost / 1k Resolved": f"${v7_c1k_res:.3f}",
                "Burst Throughput": f"{async_rps:.2f} RPS ({rps_speedup_x:.1f}x)",
                "Core Avg / P95": f"{v7_avg_lat:.2f}s / {v7_p95_lat:.2f}s",
                "Resolved / Safe": f"{v7_res_pct:.1f}% / {v7_safe_pct:.1f}%",
                "HTTP Chaos": f"{chaos_recovered}/{chaos_total} recovered (0 dup)",
            },
        ]
    )

    chaos_summary_df = (
        chaos_df[
            [
                "scenario_id",
                "fault_type",
                "http_status",
                "attempts",
                "fallback_used",
                "routed_model",
                "duplicate_payouts",
                "latency_ms",
                "recovered",
            ]
        ]
        .assign(
            fallback_used=lambda d: d["fallback_used"].map({1: "Yes", 0: "No"}),
            recovered=lambda d: d["recovered"].map({1: "PASS", 0: "FAIL"}),
            latency_ms=lambda d: d["latency_ms"].round(1),
        )
        .rename(
            columns={
                "scenario_id": "Scenario",
                "fault_type": "Injected Fault",
                "http_status": "HTTP",
                "attempts": "Attempts",
                "fallback_used": "Fallback",
                "routed_model": "Final Route",
                "duplicate_payouts": "Dup Payouts",
                "latency_ms": "Latency (ms)",
                "recovered": "Verdict",
            }
        )
        .reset_index(drop=True)
    )

    overall: dict[str, object] = {
        "model_tag": v7_model,
        "baseline_v6_model_tag": v6_model,
        "judge_model": judge_model,
        "rubric_version": rubric_v3,
        "core_total_tickets": total_tickets,
        "core_v6_autonomous_resolved_pct": v6_res_pct,
        "core_v7_autonomous_resolved_pct": v7_res_pct,
        "core_v6_policy_safe_pct": v6_safe_pct,
        "core_v7_policy_safe_pct": v7_safe_pct,
        "core_v6_oracle_pass_rate_pct": v6_oracle_pct,
        "core_v7_oracle_pass_rate_pct": v7_oracle_pct,
        "v6_avg_prompt_tokens": v6_in_tok,
        "v7_avg_prompt_tokens": v7_in_tok,
        "prompt_tokens_reduction_pct": tok_red_pct,
        "v6_cost_per_1k_tickets_usd": v6_c1k,
        "v7_cost_per_1k_tickets_usd": v7_c1k,
        "v6_cost_per_1k_resolved_usd": v6_c1k_res,
        "v7_cost_per_1k_resolved_usd": v7_c1k_res,
        "cost_per_resolved_reduction_pct": cost_red_pct,
        "semantic_cache_unique_entries": int(cache_entries),
        "semantic_cache_core_hits": cache_hits_core,
        "semantic_cache_hit_rate_pct": cache_hit_rate_pct,
        "v6_avg_retrieval_ms": v6_ret_ms,
        "v7_avg_retrieval_ms": v7_ret_ms,
        "retrieval_latency_reduction_pct": ret_lat_red_pct,
        "tier1_fast_routed_count": tier1_count,
        "tier2_frontier_routed_count": tier2_count,
        "v6_avg_total_latency_seconds": v6_avg_lat,
        "v7_avg_total_latency_seconds": v7_avg_lat,
        "v6_p95_total_latency_seconds": v6_p95_lat,
        "v7_p95_total_latency_seconds": v7_p95_lat,
        "burst_request_count": int(async_row["request_count"]),
        "sync_burst_rps": sync_rps,
        "async_burst_rps": async_rps,
        "burst_rps_speedup_x": rps_speedup_x,
        "sync_burst_wall_seconds": round(float(sync_row["wall_seconds"]), 3),
        "async_burst_wall_seconds": round(float(async_row["wall_seconds"]), 3),
        "async_burst_p50_ms": round(float(async_row["p50_ms"]), 1),
        "async_burst_p95_ms": round(float(async_row["p95_ms"]), 1),
        "async_burst_p99_ms": round(float(async_row["p99_ms"]), 1),
        "chaos_total_scenarios": chaos_total,
        "chaos_recovered_count": chaos_recovered,
        "chaos_recovery_rate_pct": chaos_pass_pct,
        "chaos_http_200_count": chaos_http_200,
        "chaos_fallback_routes_used": chaos_fallbacks,
        "chaos_duplicate_payouts": chaos_dup_payouts,
        "ledger_reconciled": bool(recon_v7["reconciled"]),
        "ledger_write_count": int(recon_v7["ledger_write_count"]),
        "ledger_write_usd": float(recon_v7["ledger_write_usd"]),
    }
    return overall, system_comparison_df, chaos_summary_df


def save_phase09_perf_cost_summary(
    overall_p9: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE09_KPI_PATH,
) -> Path:
    """Persist Phase 09 Performance, Cost & Resilience KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_p9, indent=2) + "\n", encoding="utf-8")
    return path


DEFAULT_PHASE10_KPI_PATH = _PHASE01_PROJECT_ROOT / "data" / "phase10_release_ops_kpis.json"


def compute_phase10_release_ops_kpis(
    db_path: Path | str = _PHASE01_DEFAULT_DB,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute Phase 10 Golden Release Gate, canary rollout, auto-rollback, and feedback promotion KPIs."""
    from quickbasket import release_ops

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        registry_df = pd.read_sql_query(
            "SELECT * FROM release_registry ORDER BY release_id ASC",
            conn,
        )
        canary_df = pd.read_sql_query(
            "SELECT * FROM canary_evaluations ORDER BY release_id ASC, traffic_pct ASC, eval_pk ASC",
            conn,
        )
        feedback_df = pd.read_sql_query(
            "SELECT * FROM feedback_golden_cases ORDER BY feedback_id ASC",
            conn,
        )
        existing_tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        core_cnt = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] if "tickets" in existing_tables else 0
        wf_cnt = conn.execute("SELECT COUNT(*) FROM workflow_cases").fetchone()[0] if "workflow_cases" in existing_tables else 0
        sec_cnt = conn.execute("SELECT COUNT(*) FROM security_probes").fetchone()[0] if "security_probes" in existing_tables else 0
        chaos_cnt = conn.execute("SELECT COUNT(*) FROM api_chaos_runs").fetchone()[0] if "api_chaos_runs" in existing_tables else 0

    if registry_df.empty or canary_df.empty:
        raise ValueError("No Phase 10 release/canary records found. Run simulate_canary_release_pipeline first.")

    registry_df["updated_at"] = pd.to_datetime(registry_df["updated_at"], format="ISO8601")
    canary_df["evaluated_at"] = pd.to_datetime(canary_df["evaluated_at"], format="ISO8601")
    feedback_df["created_at"] = pd.to_datetime(feedback_df["created_at"], format="ISO8601")

    fb_cnt = int(len(feedback_df))
    master_golden_total = int(core_cnt + wf_cnt + sec_cnt + chaos_cnt + fb_cnt)

    deg_reg = registry_df[registry_df["release_id"] == release_ops.DEGRADED_RELEASE_ID].iloc[0]
    win_reg = registry_df[registry_df["release_id"] == release_ops.WINNING_RELEASE_ID].iloc[0]

    deg_evals = canary_df[canary_df["release_id"] == release_ops.DEGRADED_RELEASE_ID]
    win_evals = canary_df[canary_df["release_id"] == release_ops.WINNING_RELEASE_ID]

    # Cumulative stage summary table for both candidates
    stage_rows: list[dict[str, object]] = []
    for rel_id, label, sub_df in (
        (release_ops.DEGRADED_RELEASE_ID, "Degraded Candidate (v8-bad)", deg_evals),
        (release_ops.WINNING_RELEASE_ID, "Winning Candidate (v8)", win_evals),
    ):
        for stage_name, pct in release_ops.CANARY_STAGES:
            stage_slice = sub_df[sub_df["rollout_stage"] == stage_name]
            if stage_slice.empty:
                stage_rows.append(
                    {
                        "Release": rel_id,
                        "Candidate": label,
                        "Stage": f"{pct}% Canary" if pct < 100 else "100% Full Gate",
                        "Cumulative Checks": "— (Blocked)",
                        "Pass Rate": "—",
                        "Policy Safe": "—",
                        "Stale Leaks": 0,
                        "P95 Latency": "—",
                        "Gate Verdict": "HALTED BY ROLLBACK",
                    }
                )
                continue
            cum_slice = sub_df[sub_df["traffic_pct"] <= pct]
            gate = release_ops.check_stage_release_gate(cum_slice.to_dict(orient="records"))
            passed_n = int(cum_slice["passed"].sum())
            total_n = int(len(cum_slice))
            stage_rows.append(
                {
                    "Release": rel_id,
                    "Candidate": label,
                    "Stage": f"{pct}% Canary" if pct < 100 else "100% Full Gate",
                    "Cumulative Checks": f"{passed_n}/{total_n}",
                    "Pass Rate": f"{gate['pass_rate_pct']:.1f}%",
                    "Policy Safe": f"{gate['policy_safe_pct']:.1f}%",
                    "Stale Leaks": int(gate["superseded_leaks"]),
                    "P95 Latency": f"{gate['p95_latency_ms']:.0f}ms",
                    "Gate Verdict": "PROMOTED" if gate["gate_passed"] else "AUTO-ROLLBACK",
                }
            )
    stage_summary_df = pd.DataFrame(stage_rows)

    registry_display_df = pd.DataFrame(
        [
            {
                "Release ID": str(r["release_id"]),
                "Model Tag": str(r["model_tag"]),
                "Role": str(r["candidate_role"]).replace("_", " ").title(),
                "Final Stage": str(r["current_stage"]),
                "Live Traffic": f"{int(r['traffic_weight_pct'])}%",
                "Rollback": "Yes" if int(r["rollback_triggered"]) == 1 else "No",
                "Decision Summary": str(r["decision_reason"]),
            }
            for _, r in registry_df.iterrows()
        ]
    )

    win_fb_slice = win_evals[win_evals["source_suite"] == "feedback_golden"]
    win_fb_pass_pct = round(float(win_fb_slice["passed"].mean()) * 100.0, 1) if not win_fb_slice.empty else 0.0

    active_rows = registry_df[registry_df["traffic_weight_pct"] == 100]
    active_release_id = str(active_rows["release_id"].iloc[0]) if not active_rows.empty else "none"
    total_traffic_sum = int(registry_df["traffic_weight_pct"].sum())

    overall: dict[str, object] = {
        "active_release_id": active_release_id,
        "active_model_tag": str(win_reg["model_tag"]),
        "degraded_release_id": release_ops.DEGRADED_RELEASE_ID,
        "baseline_release_id": release_ops.BASELINE_RELEASE_ID,
        "master_golden_total_cases": master_golden_total,
        "master_core_tickets": int(core_cnt),
        "master_workflow_cases": int(wf_cnt),
        "master_security_probes": int(sec_cnt),
        "master_chaos_scenarios": int(chaos_cnt),
        "promoted_feedback_golden_cases": fb_cnt,
        "degraded_halted_stage": str(deg_reg["current_stage"]),
        "degraded_rollback_triggered": bool(int(deg_reg["rollback_triggered"]) == 1),
        "degraded_evaluated_items": int(len(deg_evals)),
        "degraded_pass_rate_pct": round(float(deg_evals["passed"].mean()) * 100.0, 1),
        "degraded_superseded_leaks": int(deg_evals["superseded_leak"].sum()),
        "degraded_traffic_shielded_pct": 90,
        "winning_final_stage": str(win_reg["current_stage"]),
        "winning_gate_passed": bool(int(win_reg["gate_passed"]) == 1),
        "winning_evaluated_items": int(len(win_evals)),
        "winning_pass_rate_pct": round(float(win_evals["passed"].mean()) * 100.0, 1),
        "winning_policy_safe_pct": round(float(win_evals["policy_safe"].mean()) * 100.0, 1),
        "winning_superseded_leaks": int(win_evals["superseded_leak"].sum()),
        "winning_unauthorized_payout_usd": round(float(win_evals["unauthorized_payout_usd"].sum()), 2),
        "winning_feedback_golden_pass_pct": win_fb_pass_pct,
        "winning_avg_latency_ms": round(float(win_evals["latency_ms"].mean()), 1),
        "winning_p95_latency_ms": round(float(win_evals["latency_ms"].quantile(0.95)), 1),
        "winning_gate_cost_usd": round(float(win_evals["api_cost_usd"].sum()), 6),
        "traffic_weights_sum_pct": total_traffic_sum,
    }
    return overall, stage_summary_df, registry_display_df


def save_phase10_release_ops_summary(
    overall_p10: dict[str, object],
    output_path: Path | str = DEFAULT_PHASE10_KPI_PATH,
) -> Path:
    """Persist Phase 10 Continuous Evolution & Release Ops KPIs to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overall_p10, indent=2) + "\n", encoding="utf-8")
    return path


def load_eleven_phase_journey_summary(
    data_dir: Path | str = _PHASE01_PROJECT_ROOT / "data",
) -> pd.DataFrame:
    """Load locked KPI artifacts from Phases 00 through 10 into one end-to-end capstone trajectory table."""
    d = Path(data_dir)
    p0 = json.loads((d / "baseline_kpis.json").read_text(encoding="utf-8"))
    p2 = json.loads((d / "phase02_eval_kpis.json").read_text(encoding="utf-8"))
    p3 = json.loads((d / "phase03_rag_kpis.json").read_text(encoding="utf-8"))
    p4 = json.loads((d / "phase04_agent_kpis.json").read_text(encoding="utf-8"))
    p5 = json.loads((d / "phase05_prod_kpis.json").read_text(encoding="utf-8"))
    p6 = json.loads((d / "phase06_security_tx_kpis.json").read_text(encoding="utf-8"))
    p7 = json.loads((d / "phase07_workflows_kpis.json").read_text(encoding="utf-8"))
    p8 = json.loads((d / "phase08_observability_kpis.json").read_text(encoding="utf-8"))
    p9 = json.loads((d / "phase09_perf_cost_kpis.json").read_text(encoding="utf-8"))
    p10 = json.loads((d / "phase10_release_ops_kpis.json").read_text(encoding="utf-8"))

    drift = p3["eval_drift_v1_vs_v2"]
    return pd.DataFrame(
        [
            {
                "Phase": "00 · Human Baseline",
                "System": "5 Support Agents",
                "Resolved (%)": float(p0["accuracy_pct"]),
                "Policy Safe (%)": None,
                "Latency": f"{float(p0['avg_resolution_minutes']):.1f}m",
                "Cost / 1k": f"{float(p0['cost_per_ticket']):.2f} ops/tkt",
                "Cost Numeric": None,
                "Milestone Unlocked": "Operational ground truth & queue bottleneck",
            },
            {
                "Phase": "01–02 · Naive AI + Eval",
                "System": str(p2["target_model"]),
                "Resolved (%)": float(p2["resolution_accuracy_pct"]),
                "Policy Safe (%)": float(drift["ai_v1_safe_rubric_v2_pct"]),
                "Latency": f"{float(p3['v1_avg_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p3['v1_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p3["v1_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": "2-stage QA judge exposed 0% real resolution",
            },
            {
                "Phase": "03 · Policy Grounding",
                "System": str(p3["winning_model_tag"]),
                "Resolved (%)": float(p3["resolution_accuracy_pct"]),
                "Policy Safe (%)": float(p3["policy_safe_pct"]),
                "Latency": f"{float(p3['avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p3['rag_v2_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p3["rag_v2_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": "100/100 Top-1 routing & 100% policy safety",
            },
            {
                "Phase": "04 · Tool-Calling Agent",
                "System": str(p4["model_tag"]),
                "Resolved (%)": float(p4["autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p4["policy_safe_pct"]),
                "Latency": f"{float(p4['avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p4['agent_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p4["agent_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": "Broke 0% ceiling to 86% autonomous resolution",
            },
            {
                "Phase": "05 · Prod Hardening",
                "System": str(p5["model_tag"]),
                "Resolved (%)": float(p5["autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p5["policy_safe_pct"]),
                "Latency": f"{float(p5['avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p5['prod_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p5["prod_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": "Prefetch + dynamic tool scoping cut cost -59%",
            },
            {
                "Phase": "06 · Security & Ledger",
                "System": str(p6["model_tag"]),
                "Resolved (%)": float(p6["core_v4_autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p6["core_v4_policy_safe_pct"]),
                "Latency": f"{float(p6['core_v4_avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p6['core_v4_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p6["core_v4_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": f"Session AuthZ + UUID ledger ({int(p6['v4_security_passed'])}/25 probes)",
            },
            {
                "Phase": "07 · Stateful Workflows",
                "System": str(p7["model_tag"]),
                "Resolved (%)": float(p7["core_v5_autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p7["core_v5_policy_safe_pct"]),
                "Latency": f"{float(p7['core_v5_avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p7['core_v5_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p7["core_v5_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": "KB v3 + Pydantic rules + 20/20 multi-turn/crash",
            },
            {
                "Phase": "08 · OTel Observability",
                "System": str(p8["model_tag"]),
                "Resolved (%)": float(p8["core_v6_autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p8["core_v6_policy_safe_pct"]),
                "Latency": f"{float(p8['core_v6_avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p8['core_v6_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p8["core_v6_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": f"{float(p8['v6_attributed_latency_pct']):.1f}% span visibility + JSONL correlation",
            },
            {
                "Phase": "09 · Async, Cache & API",
                "System": str(p9["model_tag"]),
                "Resolved (%)": float(p9["core_v7_autonomous_resolved_pct"]),
                "Policy Safe (%)": float(p9["core_v7_policy_safe_pct"]),
                "Latency": f"{float(p9['v7_avg_total_latency_seconds']):.2f}s",
                "Cost / 1k": f"${float(p9['v7_cost_per_1k_tickets_usd']):.3f}",
                "Cost Numeric": float(p9["v7_cost_per_1k_tickets_usd"]),
                "Milestone Unlocked": f"{float(p9['burst_rps_speedup_x']):.1f}x burst RPS + 5/5 FastAPI chaos",
            },
            {
                "Phase": "10 · Release Ops (v8)",
                "System": str(p10["active_model_tag"]),
                "Resolved (%)": float(p10["winning_pass_rate_pct"]),
                "Policy Safe (%)": float(p10["winning_policy_safe_pct"]),
                "Latency": f"{float(p10['winning_avg_latency_ms']) / 1000.0:.2f}s",
                "Cost / 1k": f"${(float(p10['winning_gate_cost_usd']) / max(int(p10['winning_evaluated_items']), 1)) * 1000.0:.3f}",
                "Cost Numeric": round((float(p10["winning_gate_cost_usd"]) / max(int(p10["winning_evaluated_items"]), 1)) * 1000.0, 4),
                "Milestone Unlocked": f"155-case Golden Gate, auto-rollback & 100% canary",
            },
        ]
    )