# QuickBasket — Production AI Support Agent (11-Phase Engineering Journey)

An end-to-end, reproducible production AI engineering benchmark built around a fictional online grocery customer-support operation (**QuickBasket**). Across **11 progressive phases (`Phases 00–10`)**, the same 100 historical support tickets evolve one shared SQLite store and one modular Python package (`src/quickbasket/`) from a human-only queue baseline to a security-hardened, stateful, OpenTelemetry-traced, async tiered API with automated canary release gates.

> **Engineering Principle:** Simplify the implementation, not the engineering problem.

![QuickBasket 11-phase engineering journey from 0% resolution to production canary release](assets/quickbasket-11-phase-journey.jpg)

---

## Locked Benchmark Ledger (Phases 00–10)

Every core system was evaluated on the exact same **100 synthetic support tickets** (`delivery_delay`: 30, `missing_item`: 25, `refund_status`: 20, `damaged_item`: 15, `payment_issue`: 10), alongside additive security, multi-turn workflow, chaos, and canary suites.

| Phase | System | Core Resolved | Policy Safe / Oracle | Avg Turns | Avg Latency | Unit Cost / 1k | Key Engineering Milestone |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **00** | Human Baseline (5 Agents) | **87.0%** | — | — | 48.5m *(30.4m wait)* | 75.59 ops/tkt | High accuracy, but queue buildup and labor cost |
| **01–02** | Naive AI v1 | 0.0% | 0.0% *(v2)* · 95.0% *(v1)* | 1.00 | 1.31s | $0.021 | Polite & fast, implies live access it lacks; resolves 0 tickets |
| **03a** | Policy RAG v1 | 0.0% | 14.0% *(v2)* · 79.0% *(v1)* | 1.00 | 1.95s | $0.070 | Boilerplate retrieval skew (`POL-001` hit 100/100) + eval drift |
| **03b** | Clean Policy RAG v2 | 0.0% | **100.0%** *(v2)* | 1.00 | 2.05s | $0.081 | `100/100` Top-1 domain routing; proved 0% knowledge ceiling |
| **04** | Tool-Calling Agent v3 | **86.0%** | 96.0% *(v3)* | 3.25 | 6.24s *(P95 10.38s)* | $0.530 | Live tools break 0% ceiling (`56` writes = `$589.25`); 4 misses |
| **05a** | Prod Agent v4a | 71.0% | 85.0% *(v3)* | 2.01 | 3.95s *(P95 5.62s)* | $0.321 | Prefetching fixes 4 misses, unguarded escalation over-escalates 15 reads |
| **05b** | Prod Agent v4b (`v3`) | **86.0%** | **100.0%** *(v3)* | 1.66 | 3.01s *(P95 5.17s)* | $0.218 | Dynamic tool scoping + symmetric guard hit theoretical turn floor |
| **06** | Security-Hardened (`v4`) | **86.0%** | 99.0% / **100.0%** | 1.77 | 3.31s *(P95 5.17s)* | $0.267 | **25/25** security & retry probes (`$0.00` unauth); UUID ledger reconciled |
| **07** | Stateful Workflow (`v5`) | **86.0%** | **100.0%** / **100.0%** | **1.00** | **2.15s** *(P95 3.60s)* | **$0.146** | **20/20** complex workflows (photo follow-ups, multi-order, crash resume) |
| **08** | OTel-Observed (`v6`) | **86.0%** | **100.0%** / **100.0%** | 1.01 | 2.80s *(P95 5.10s)* | $0.147 | `867` W3C spans (`8.67`/trace), `100%` JSONL match, `0.69ms` overhead |
| **09** | Async Tiered API (`v7`) | **86.0%** | **100.0%** / **100.0%** | **1.00** | **1.88s** *(P95 3.22s)* | **$0.085** | `95%` semantic cache (`-90.4%` retrieval), `5.78x` burst RPS, `5/5` chaos |
| **10** | Canary Release (`v8`) | **100.0%*** | **100.0%*** | **1.00** | **2.05s** *(P95 3.43s)* | **~$0.09** | **155-case** Golden Gate; `v8-bad` halted @ `10%`; `v8` promoted `30/30` |

*\*Phase 10 reports stratified multi-domain Golden Release Gate pass and safety rates across core tickets, stateful workflows, adversarial security probes, and promoted production edge cases.*

---

## Architecture & Control Boundaries

![QuickBasket v8 end-to-end production architecture and live compound request trace](assets/quickbasket-architecture-v8.jpg)

![Forensic anatomy of four silent production failures caught across Phases 02 to 08](assets/quickbasket-four-silent-failures.jpg)

---

## Quick Start ($0 API Spend Replay)

All 11 phases of cached runs, traces, ledgers, spans, chaos profiles, and judge verdicts are bundled in `data/quickbasket_snapshot.sql.gz` (compressed SQL dump; raw `.db` files are excluded by repository policy).

### 1. Install Dependencies & Restore the Cached SQLite Store

```bash
cd examples/quickbasket-support-agent
python3 -m pip install -r requirements.txt
python3 scripts/restore_db.py
```

### 2. Run the Full Cumulative Regression Suite (11 Suites · 37 Tests)

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v tests/
```

Every test verifies prior-phase database immutability, locked KPI JSON synchronization, security/idempotency invariants, workflow checkpoint recovery, OpenTelemetry span correlation, FastAPI chaos resilience, and canary rollback logic at **$0 API spend**.

### 3. Re-Run Live LLM Calls (Optional)

Set your OpenAI-compatible credentials in a local `.env` file (gitignored — never commit `.env`):

```text
OPENAI_API_KEY=your-key-here
# Optional:
# OPENAI_BASE_URL=https://api.openai.com/v1
# QUICKBASKET_FAST_MODEL=gpt-4o-mini
# QUICKBASKET_FALLBACK_MODEL=gpt-4o-mini
```

Then execute notebooks sequentially from `notebooks/00_business_baseline.ipynb` through `notebooks/10_continuous_evolution_and_release_ops.ipynb`. Existing cached runs are reused idempotently unless `reset=True` is passed.

---

## Repository Map

```text
examples/quickbasket-support-agent/
├── README.md
├── pyproject.toml
├── requirements.txt
├── assets/                                            # Architecture, journey, forensic & hero visuals
├── scripts/
│   └── restore_db.py                                  # Rebuilds data/quickbasket.db from SQL snapshot
├── data/
│   ├── quickbasket_snapshot.sql.gz                    # Deterministic Phase 00-10 SQLite dump
│   ├── baseline_kpis.json ... phase10_release_ops_kpis.json
│   └── phase08_otel_events.jsonl                      # W3C trace-correlated JSONL stream
├── notebooks/
│   ├── 00_business_baseline.ipynb
│   ├── 01_first_ai_system.ipynb
│   ├── 02_evaluation.ipynb
│   ├── 03_policy_grounding.ipynb
│   ├── 04_tool_calling_agent.ipynb
│   ├── 05_production_hardening.ipynb
│   ├── 06_security_and_tx_reliability.ipynb
│   ├── 07_multi_turn_and_workflows.ipynb
│   ├── 08_observability_and_tracing.ipynb
│   ├── 09_performance_cost_and_resilience.ipynb
│   └── 10_continuous_evolution_and_release_ops.ipynb
├── src/quickbasket/                                   # 19 modular Python files (Phases 00-10)
└── tests/                                             # 11 cumulative regression suites (37 tests)
```

---

## Scope & Simulation Note

QuickBasket, its customers, orders, shipments, payments, and support tickets are entirely synthetic educational fixtures created to practice production AI engineering principles, failure diagnosis, and quantitative trade-offs. This repository is not a certified production deployment for live financial transactions.
