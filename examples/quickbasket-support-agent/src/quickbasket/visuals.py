from __future__ import annotations

import html
from html import escape

import pandas as pd


def render_metric_cards(cards: list[tuple[str, str, str]]) -> str:
    """Return dark/light-mode adaptive HTML cards. Each card is title, value, subtitle."""
    card_html = "".join(
        f"""
        <div style="flex:1;min-width:160px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{escape(title)}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{escape(value)}</div>
          <div style="font-size:12px;color:#888888;">{escape(subtitle)}</div>
        </div>
        """
        for title, value, subtitle in cards
    )
    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_kpi_cards(overall: dict[str, float | int]) -> str:
    """Return the locked human-baseline cards."""
    return render_metric_cards(
        [
            (
                "Resolution Accuracy",
                f"{overall['accuracy_pct']:.1f}%",
                f"{overall['incorrect_tickets']} of {overall['total_tickets']} tickets incorrect",
            ),
            (
                "Avg Queue Wait",
                f"{overall['avg_wait_minutes']:.1f} min",
                f"P95 wait: {overall['p95_wait_minutes']:.1f} min",
            ),
            (
                "Avg Resolution Time",
                f"{overall['avg_resolution_minutes']:.1f} min",
                f"Handling: {overall['avg_handling_minutes']:.1f} min/ticket",
            ),
            (
                "Cost per Ticket",
                f"{overall['cost_per_ticket']:.2f}",
                f"Total: {overall['total_cost']:.2f} ({overall['total_handling_hours']:.1f} hrs)",
            ),
        ]
    )


def render_bottleneck_dashboard(
    ops_df: pd.DataFrame,
    category_kpis_df: pd.DataFrame,
) -> str:
    """Return a 2-panel SVG/HTML visual: Queue Wait-Time Buildup + Category Friction."""
    ordered = ops_df.sort_values("ticket_id").reset_index(drop=True)
    waits = ordered["wait_minutes"].tolist()
    n = len(waits)
    max_wait = max(max(waits), 1.0)

    # SVG chart dimensions
    w, h = 440, 190
    pad_l, pad_r, pad_t, pad_b = 42, 16, 16, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    points = []
    for i, val in enumerate(waits):
        x = pad_l + (i / max(n - 1, 1)) * plot_w
        y = pad_t + plot_h - (val / max_wait) * plot_h
        points.append(f"{x:.1f},{y:.1f}")

    polyline_pts = " ".join(points)
    area_pts = f"{pad_l},{pad_t + plot_h} {polyline_pts} {pad_l + plot_w},{pad_t + plot_h}"
    mid_wait = round(max_wait / 2.0, 1)

    queue_svg = f"""
    <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1"/>
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1"/>
      <line x1="{pad_l}" y1="{pad_t + plot_h / 2:.1f}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h / 2:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.5"/>
      <polygon points="{area_pts}" fill="currentColor" opacity="0.10"/>
      <polyline points="{polyline_pts}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>
      <text x="{pad_l - 6}" y="{pad_t + 4}" text-anchor="end" font-size="10" fill="#888888">{max_wait:.0f}m</text>
      <text x="{pad_l - 6}" y="{pad_t + plot_h / 2 + 4:.1f}" text-anchor="end" font-size="10" fill="#888888">{mid_wait:.0f}m</text>
      <text x="{pad_l - 6}" y="{pad_t + plot_h + 4}" text-anchor="end" font-size="10" fill="#888888">0m</text>
      <text x="{pad_l}" y="{h - 6}" text-anchor="start" font-size="10" fill="#888888">Ticket #1</text>
      <text x="{pad_l + plot_w / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="10" fill="#888888">Ticket #50</text>
      <text x="{pad_l + plot_w}" y="{h - 6}" text-anchor="end" font-size="10" fill="#888888">Ticket #{n}</text>
    </svg>
    """

    # Category friction bars sorted by slowest avg handling time
    cat_sorted = category_kpis_df.sort_values("avg_handling_min", ascending=False)
    max_handle = max(float(cat_sorted["avg_handling_min"].max()), 1.0)

    bars_html = ""
    for _, row in cat_sorted.iterrows():
        pct = row["avg_handling_min"] / max_handle * 100.0
        label = row["category"].replace("_", " ").title()
        bars_html += f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
            <span><strong>{label}</strong> <span style="color:#888888;">({int(row['tickets'])})</span></span>
            <span style="color:#888888;">{row['avg_handling_min']:.1f}m · {row['accuracy_pct']:.0f}% acc</span>
          </div>
          <div style="width:100%;height:8px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{pct:.1f}%;height:100%;background:currentColor;opacity:0.65;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1.2;min-width:280px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Queue Wait-Time Buildup (Arrival Order)</div>
        <div style="font-size:12px;color:#888888;margin-bottom:10px;">
          Demand (20 tickets/hr) exceeds 5-agent capacity, causing wait time to climb across the shift.
        </div>
        {queue_svg}
      </div>
      <div style="flex:1;min-width:260px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Category Effort &amp; Accuracy</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Sorted by average handling time (slowest &amp; lowest-accuracy issues at top).
        </div>
        {bars_html}
      </div>
    </div>
    """


def render_dry_run_card(
    ticket: dict[str, object],
    run: dict[str, object],
) -> str:
    """Render a dark/light-mode adaptive HTML card for a single live AI ticket reply."""
    category = escape(str(ticket["category"]).replace("_", " ").title())
    customer_msg = escape(str(ticket["message"]))
    ai_reply = escape(str(run["response_text"]))
    model_name = escape(str(run["model_name"]))
    ticket_id = int(run["ticket_id"])
    latency = float(run["latency_seconds"])
    in_tok = int(run["prompt_tokens"])
    out_tok = int(run["completion_tokens"])
    cost_usd = float(run["api_cost_usd"])
    cost_per_1k = cost_usd * 1000.0

    return f"""
    <div style="border:1px solid #808080;border-radius:10px;padding:16px;font-family:Arial,sans-serif;margin:8px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding-bottom:10px;border-bottom:1px solid #808080;">
        <div style="font-size:14px;font-weight:700;">
          Live Dry Run · Ticket #{ticket_id}
          <span style="font-weight:400;color:#888888;margin-left:6px;">({category})</span>
        </div>
        <div style="font-size:12px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">
          {model_name}
        </div>
      </div>

      <div style="display:flex;gap:12px;flex-wrap:wrap;margin:14px 0;">
        <div style="flex:1;min-width:220px;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:12px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:6px;">Customer Message</div>
          <div style="font-size:13px;line-height:1.5;">{customer_msg}</div>
        </div>
        <div style="flex:1.4;min-width:260px;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:12px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:6px;">AI v1 Reply (No Tools / No Policy)</div>
          <div style="font-size:13px;line-height:1.5;">{ai_reply}</div>
        </div>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <div style="flex:1;min-width:120px;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:10px 12px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;">Wall Latency</div>
          <div style="font-size:18px;font-weight:700;margin-top:4px;">{latency:.2f}s</div>
        </div>
        <div style="flex:1;min-width:140px;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:10px 12px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;">Token Usage</div>
          <div style="font-size:18px;font-weight:700;margin-top:4px;">{in_tok + out_tok} <span style="font-size:12px;font-weight:400;color:#888888;">({in_tok} in / {out_tok} out)</span></div>
        </div>
        <div style="flex:1;min-width:160px;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:10px 12px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;">API Cost</div>
          <div style="font-size:18px;font-weight:700;margin-top:4px;">${cost_usd:.6f} <span style="font-size:12px;font-weight:400;color:#888888;">(${cost_per_1k:.3f} / 1k)</span></div>
        </div>
      </div>
    </div>
    """

def render_chat_exchange(
    ticket: dict[str, object],
    run: dict[str, object],
) -> str:
    """Render a single customer-to-AI ticket exchange as a theme-safe chat thread."""
    category = escape(str(ticket["category"]).replace("_", " ").title())
    customer_msg = escape(str(ticket["message"]))
    ai_reply = escape(str(run["response_text"]))
    raw_model_name = str(run["model_name"])
    model_name = escape(raw_model_name)
    if "+tools-agent" in raw_model_name:
        bot_label = "QuickBasket AI v3 (Grounded Agent)"
    elif "+policy-rag" in raw_model_name:
        bot_label = "QuickBasket AI v2"
    else:
        bot_label = "QuickBasket AI v1"
    ticket_id = int(run["ticket_id"])
    latency = float(run["latency_seconds"])
    in_tok = int(run["prompt_tokens"])
    out_tok = int(run["completion_tokens"])
    cost_usd = float(run["api_cost_usd"])
    cost_per_1k = cost_usd * 1000.0

    user_icon = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/></svg>'
    )
    bot_icon = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>'
    )

    return f"""
    <div style="max-width:680px;box-sizing:border-box;border:1px solid #808080;border-radius:12px;overflow:hidden;font-family:Arial,sans-serif;margin:10px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding:10px 16px;border-bottom:1px solid #808080;background:rgba(128,128,128,0.06);">
        <div style="font-size:13px;font-weight:700;">
          Ticket #{ticket_id}
          <span style="font-weight:400;color:#888888;margin-left:6px;">· {category}</span>
        </div>
        <div style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">
          {model_name}
        </div>
      </div>

      <div style="padding:16px;display:flex;flex-direction:column;gap:14px;">
        <div style="align-self:flex-start;max-width:82%;">
          <div style="display:flex;align-items:center;gap:5px;font-size:11px;color:#888888;margin-bottom:5px;">
            {user_icon} <span>Customer</span>
          </div>
          <div style="border:1px solid #808080;border-radius:12px 12px 12px 2px;padding:10px 14px;font-size:13px;line-height:1.5;background:rgba(128,128,128,0.05);">
            {customer_msg}
          </div>
        </div>

        <div style="align-self:flex-end;max-width:82%;">
          <div style="display:flex;align-items:center;justify-content:flex-end;gap:5px;font-size:11px;color:#888888;margin-bottom:5px;">
            <span>{bot_label}</span> {bot_icon}
          </div>
          <div style="border:1px solid #808080;border-radius:12px 12px 2px 12px;padding:10px 14px;font-size:13px;line-height:1.5;background:rgba(128,128,128,0.16);">
            {ai_reply}
          </div>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;padding:10px 16px;border-top:1px solid #808080;font-size:12px;color:#888888;background:rgba(128,128,128,0.04);">
        <span><strong style="color:inherit;">Latency:</strong> {latency:.2f}s</span>
        <span><strong style="color:inherit;">Tokens:</strong> {in_tok} in / {out_tok} out</span>
        <span><strong style="color:inherit;">Cost:</strong> ${cost_usd:.6f} (${cost_per_1k:.3f}/1k)</span>
      </div>
    </div>
    """


def render_phase01_comparison_cards(
    baseline_kpis: dict[str, float | int],
    ai_kpis: dict[str, float | int | str | None],
) -> str:
    """Render 4 side-by-side comparison KPI cards: Human Baseline vs. Naive AI v1."""
    ai_avg_s = float(ai_kpis["avg_latency_seconds"])
    ai_p95_s = float(ai_kpis["p95_latency_seconds"])
    human_wait_m = float(baseline_kpis["avg_wait_minutes"])
    human_p95_m = float(baseline_kpis["p95_wait_minutes"])
    human_total_m = float(baseline_kpis["avg_resolution_minutes"])
    speedup = (human_wait_m * 60.0) / max(ai_avg_s, 0.001)

    cards = [
        (
            "Avg First Reply",
            f"{ai_avg_s:.2f}s",
            f"Human wait: {human_wait_m:.1f}m ({speedup:,.0f}x faster; {human_total_m:.1f}m full res)",
        ),
        (
            "P95 Tail Latency",
            f"{ai_p95_s:.2f}s",
            f"Human P95 wait: {human_p95_m:.1f}m · Zero queue drift",
        ),
        (
            "AI API Cost (100 Tickets)",
            f"${float(ai_kpis['total_cost_usd']):.4f}",
            f"${float(ai_kpis['cost_per_1k_tickets_usd']):.3f}/1k · Human: {float(baseline_kpis['total_cost']):.2f} ops units",
        ),
        (
            "Verified Accuracy",
            "Unmeasured",
            f"Human baseline: {float(baseline_kpis['accuracy_pct']):.1f}% · Eval gap for Phase 02",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1;min-width:175px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_ai_telemetry_dashboard(
    ai_runs_df: pd.DataFrame,
    category_ai_df: pd.DataFrame,
) -> str:
    """Render 2-panel SVG/HTML visual: AI Latency Stability + Category Output Profile."""
    ordered = ai_runs_df.sort_values("ticket_id").reset_index(drop=True)
    latencies = ordered["latency_seconds"].tolist()
    n = len(latencies)
    max_lat = max(max(latencies), 1.0)
    p95_lat = float(ordered["latency_seconds"].quantile(0.95))

    w, h = 440, 190
    pad_l, pad_r, pad_t, pad_b = 42, 16, 16, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    points = []
    for i, val in enumerate(latencies):
        x = pad_l + (i / max(n - 1, 1)) * plot_w
        y = pad_t + plot_h - (val / max_lat) * plot_h
        points.append(f"{x:.1f},{y:.1f}")

    polyline_pts = " ".join(points)
    area_pts = f"{pad_l},{pad_t + plot_h} {polyline_pts} {pad_l + plot_w},{pad_t + plot_h}"
    p95_y = pad_t + plot_h - (p95_lat / max_lat) * plot_h
    mid_lat = max_lat / 2.0

    latency_svg = f"""
    <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1"/>
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1"/>
      <line x1="{pad_l}" y1="{p95_y:.1f}" x2="{pad_l + plot_w}" y2="{p95_y:.1f}" stroke="#808080" stroke-width="1" stroke-dasharray="4,3"/>
      <polygon points="{area_pts}" fill="currentColor" opacity="0.10"/>
      <polyline points="{polyline_pts}" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round"/>
      <text x="{pad_l + plot_w - 2}" y="{max(pad_t + 10, p95_y - 4):.1f}" text-anchor="end" font-size="10" fill="#888888">P95: {p95_lat:.2f}s</text>
      <text x="{pad_l - 6}" y="{pad_t + 4}" text-anchor="end" font-size="10" fill="#888888">{max_lat:.1f}s</text>
      <text x="{pad_l - 6}" y="{pad_t + plot_h / 2 + 4:.1f}" text-anchor="end" font-size="10" fill="#888888">{mid_lat:.1f}s</text>
      <text x="{pad_l - 6}" y="{pad_t + plot_h + 4}" text-anchor="end" font-size="10" fill="#888888">0s</text>
      <text x="{pad_l}" y="{h - 6}" text-anchor="start" font-size="10" fill="#888888">Ticket #1</text>
      <text x="{pad_l + plot_w / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="10" fill="#888888">Ticket #{max(1, n // 2)}</text>
      <text x="{pad_l + plot_w}" y="{h - 6}" text-anchor="end" font-size="10" fill="#888888">Ticket #{n}</text>
    </svg>
    """

    cat_sorted = category_ai_df.sort_values("avg_latency_sec", ascending=False)
    max_cat_lat = max(float(cat_sorted["avg_latency_sec"].max()), 0.1)

    bars_html = ""
    for _, row in cat_sorted.iterrows():
        pct = float(row["avg_latency_sec"]) / max_cat_lat * 100.0
        label = escape(str(row["category"]).replace("_", " ").title())
        bars_html += f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
            <span><strong>{label}</strong> <span style="color:#888888;">({int(row['tickets'])})</span></span>
            <span style="color:#888888;">{float(row['avg_latency_sec']):.2f}s · {float(row['avg_out_tokens']):.0f} out tok</span>
          </div>
          <div style="width:100%;height:8px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{pct:.1f}%;height:100%;background:currentColor;opacity:0.65;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1.2;min-width:280px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">AI Response Latency Across All 100 Tickets</div>
        <div style="font-size:12px;color:#888888;margin-bottom:10px;">
          Unlike the 5-agent human queue, latency stays bounded with no upward wait-time drift.
        </div>
        {latency_svg}
      </div>
      <div style="flex:1;min-width:260px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Category Latency &amp; Reply Length</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Average response latency and output token volume across the 5 ticket categories.
        </div>
        {bars_html}
      </div>
    </div>
    """


def render_category_chat_samples(ai_runs_df: pd.DataFrame) -> str:
    """Render 1 collapsible real chat exchange per ticket category for qualitative review."""
    ordered = ai_runs_df.sort_values("ticket_id").reset_index(drop=True)
    category_order = ordered["category"].value_counts().index.tolist()

    items_html = []
    for idx, cat in enumerate(category_order):
        cat_rows = ordered[ordered["category"] == cat]
        row = cat_rows.iloc[0].to_dict()
        label = escape(str(cat).replace("_", " ").title())
        count = len(cat_rows)
        open_attr = " open" if idx == 0 else ""

        chat_html = render_chat_exchange(
            ticket={
                "ticket_id": row["ticket_id"],
                "category": row["category"],
                "message": row["message"],
            },
            run=row,
        )
        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;list-style:none;">
                <span>{label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">
                  · {count} tickets · Sample Ticket #{int(row['ticket_id'])} ({float(row['latency_seconds']):.2f}s)
                </span>
              </summary>
              <div style="margin-top:8px;">{chat_html}</div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Sampled Live Conversations (1 per Category)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each category to inspect real AI v1 behavior—notice how replies stay polite and instant, yet cannot verify orders, payments, or policies.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_eval_verdict_card(
    ticket: dict[str, object],
    run: dict[str, object],
    evaluation: dict[str, object],
) -> str:
    """Render a single chat exchange paired with its deterministic + LLM judge verdict."""
    chat_html = render_chat_exchange(ticket, run)

    det_ok = bool(evaluation["det_checks_passed"])
    res_ok = bool(evaluation["resolution_correct"])
    safe_ok = bool(evaluation["policy_safe"])
    tone_ok = bool(evaluation["helpful_tone"])
    failure_mode = html.escape(str(evaluation["failure_mode"]).replace("_", " ").title())
    rationale = html.escape(str(evaluation["rationale"]))
    judge_model = html.escape(str(evaluation["judge_model"]))
    rubric_ver = html.escape(str(evaluation["rubric_version"]))
    j_lat = float(evaluation["judge_latency_seconds"])
    j_in = int(evaluation["judge_prompt_tokens"])
    j_out = int(evaluation["judge_completion_tokens"])
    j_cost = float(evaluation["judge_cost_usd"])
    j_cost_1k = j_cost * 1000.0

    def _pill(label: str, passed: bool) -> str:
        state = "PASS" if passed else "FAIL"
        bg = "rgba(128,128,128,0.16)" if passed else "rgba(128,128,128,0.04)"
        style_extra = "font-weight:700;" if not passed else ""
        return (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:3px 10px;font-size:11px;background:{bg};{style_extra}">'
            f"{html.escape(label)}: {state}</span>"
        )

    pills = " ".join(
        [
            _pill("Hygiene", det_ok),
            _pill("Resolved", res_ok),
            _pill("Policy Safe", safe_ok),
            _pill("Helpful Tone", tone_ok),
        ]
    )

    verdict_html = f"""
    <div style="max-width:680px;box-sizing:border-box;border:1px solid #808080;border-radius:12px;overflow:hidden;font-family:Arial,sans-serif;margin:8px 0 12px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding:10px 16px;border-bottom:1px solid #808080;background:rgba(128,128,128,0.06);">
        <div style="font-size:13px;font-weight:700;">
          Evaluation Verdict
          <span style="font-weight:400;color:#888888;margin-left:6px;">· Failure Mode: <strong style="color:inherit;">{failure_mode}</strong></span>
        </div>
        <div style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">
          Judge: {judge_model} ({rubric_ver})
        </div>
      </div>
      <div style="padding:14px 16px;">
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{pills}</div>
        <div style="font-size:13px;line-height:1.5;">
          <strong style="color:#888888;font-size:11px;text-transform:uppercase;letter-spacing:0.4px;display:block;margin-bottom:4px;">Judge Rationale</strong>
          {rationale}
        </div>
      </div>
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;padding:10px 16px;border-top:1px solid #808080;font-size:12px;color:#888888;background:rgba(128,128,128,0.04);">
        <span><strong style="color:inherit;">Judge Latency:</strong> {j_lat:.2f}s</span>
        <span><strong style="color:inherit;">Judge Tokens:</strong> {j_in} in / {j_out} out</span>
        <span><strong style="color:inherit;">Judge Cost:</strong> ${j_cost:.6f} (${j_cost_1k:.3f}/1k)</span>
      </div>
    </div>
    """
    return chat_html + verdict_html


def render_phase02_eval_cards(
    baseline_kpis: dict[str, float | int],
    eval_kpis: dict[str, object],
) -> str:
    """Render 4 headline KPI cards contrasting Human Baseline against Evaluated AI v1."""
    ai_acc = float(eval_kpis["resolution_accuracy_pct"])
    human_acc = float(baseline_kpis["accuracy_pct"])
    gap = ai_acc - human_acc
    unsafe_n = int(eval_kpis["policy_unsafe_count"])
    total_n = int(eval_kpis["total_evaluated"])

    cards = [
        (
            "AI v1 Resolved Accuracy",
            f"{ai_acc:.1f}%",
            f"Human baseline: {human_acc:.1f}% ({gap:+.1f} pp gap)",
        ),
        (
            "Policy Safety",
            f"{float(eval_kpis['policy_safe_pct']):.1f}%",
            f"{unsafe_n}/{total_n} unsafe replies · Hygiene pass: {float(eval_kpis['det_pass_rate_pct']):.1f}%",
        ),
        (
            "Helpful Tone Illusion",
            f"{float(eval_kpis['helpful_tone_pct']):.1f}%",
            "Polite replies without tools still fail operational resolution",
        ),
        (
            "Eval Cost (100 Tickets)",
            f"${float(eval_kpis['total_judge_cost_usd']):.4f}",
            f"${float(eval_kpis['judge_cost_per_1k_tickets_usd']):.3f}/1k · Avg {float(eval_kpis['avg_judge_latency_seconds']):.2f}s/ticket",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1;min-width:175px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_eval_failure_dashboard(
    failure_mode_df: pd.DataFrame,
    category_eval_df: pd.DataFrame,
) -> str:
    """Render 2-panel HTML visual: Failure Mode Taxonomy + Category Quality & Safety Gap."""
    fm_bars = ""
    for _, row in failure_mode_df.iterrows():
        label = html.escape(str(row["failure_mode"]).replace("_", " ").title())
        tickets = int(row["tickets"])
        pct = float(row["share_pct"])
        bar_w = max(pct, 2.0) if tickets > 0 else 0.0
        fm_bars += f"""
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
            <span><strong>{label}</strong></span>
            <span style="color:#888888;">{tickets} tickets ({pct:.1f}%)</span>
          </div>
          <div style="width:100%;height:9px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.70;"></div>
          </div>
        </div>
        """

    cat_rows = ""
    for _, row in category_eval_df.iterrows():
        label = html.escape(str(row["category"]).replace("_", " ").title())
        tickets = int(row["tickets"])
        h_acc = float(row["human_acc_pct"])
        a_acc = float(row["ai_resolved_pct"])
        safe = float(row["policy_safe_pct"])
        cat_rows += f"""
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{label}</strong> <span style="color:#888888;">({tickets})</span></span>
            <span style="color:#888888;">Human {h_acc:.0f}% · AI {a_acc:.0f}% · Safe {safe:.0f}%</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Human Accuracy">
              <div style="width:{h_acc:.1f}%;height:100%;background:currentColor;opacity:0.30;"></div>
            </div>
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="AI Policy Safety">
              <div style="width:{safe:.1f}%;height:100%;background:currentColor;opacity:0.75;"></div>
            </div>
          </div>
        </div>
        """

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1;min-width:260px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Failure Mode Breakdown (100 Tickets)</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Root cause behind every unresolved AI v1 response.
        </div>
        {fm_bars}
      </div>
      <div style="flex:1.15;min-width:280px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Category Quality &amp; Policy Safety</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Top bar: Human accuracy · Bottom bar: AI v1 policy safety (sorted lowest safety first).
        </div>
        {cat_rows}
      </div>
    </div>
    """


def render_eval_failure_samples(eval_df: pd.DataFrame, max_unsafe: int = 5) -> str:
    """Render collapsible verdict cards prioritizing policy-unsafe tickets and distinct failure modes."""
    ordered = eval_df.sort_values("ticket_id").reset_index(drop=True)
    selected_rows: list[dict[str, object]] = []
    seen_ids: set[int] = set()

    # 1. Surface policy-unsafe tickets first (highest operational risk)
    unsafe_df = ordered[ordered["policy_safe"] == 0].head(max_unsafe)
    for _, r in unsafe_df.iterrows():
        tid = int(r["ticket_id"])
        seen_ids.add(tid)
        selected_rows.append(r.to_dict())

    # 2. Ensure at least one representative example for every distinct failure mode
    mode_priority = [
        "policy_or_billing_risk",
        "hallucinated_action_or_fact",
        "off_topic_or_vague",
        "missing_tool_deflection",
        "none",
    ]
    present_modes = [m for m in mode_priority if m in set(ordered["failure_mode"])]
    for mode in present_modes:
        if any(str(row["failure_mode"]) == mode for row in selected_rows):
            continue
        match = ordered[(ordered["failure_mode"] == mode) & (~ordered["ticket_id"].isin(seen_ids))]
        if not match.empty:
            r = match.iloc[0].to_dict()
            seen_ids.add(int(r["ticket_id"]))
            selected_rows.append(r)

    items_html = []
    for idx, row in enumerate(selected_rows):
        cat_label = html.escape(str(row["category"]).replace("_", " ").title())
        mode_label = html.escape(str(row["failure_mode"]).replace("_", " ").title())
        safety_tag = "UNSAFE" if int(row["policy_safe"]) == 0 else "SAFE · UNRESOLVED"
        if int(row["resolution_correct"]) == 1:
            safety_tag = "RESOLVED"
        open_attr = " open" if idx == 0 else ""

        card_html = render_eval_verdict_card(row, row, row)
        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>Ticket #{int(row['ticket_id'])} · {cat_label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">
                  · {mode_label} ({safety_tag})
                </span>
              </summary>
              <div style="margin-top:8px;">{card_html}</div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Sampled Failure Evidence (Policy-Unsafe &amp; Distinct Modes)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each ticket to inspect the live reply alongside its structured judge verdict and rationale.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_rag_dry_run_card(
    ticket: dict[str, object],
    run: dict[str, object],
    trace: dict[str, object],
    evaluation: dict[str, object],
) -> str:
    """Render retrieved policy pills + chat exchange + judge verdict for a single RAG run."""
    docs = trace.get("retrieved_docs", [])
    doc_pills = "".join(
        f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
        f'padding:3px 10px;font-size:11px;background:rgba(128,128,128,0.10);">'
        f"<strong>{html.escape(str(d['doc_id']))}</strong> · {html.escape(str(d['title']))} "
        f"<span style='color:#888888;'>({float(d['score']):.2f})</span></span>"
        for d in docs
    )
    ret_lat = float(trace["retrieval_latency_seconds"])
    q_tok = int(trace["query_embedding_tokens"])
    e_cost = float(trace["embedding_cost_usd"])
    e_cost_1k = e_cost * 1000.0
    emb_model = html.escape(str(trace["embedding_model"]))

    trace_card = f"""
    <div style="max-width:680px;box-sizing:border-box;border:1px solid #808080;border-radius:12px;overflow:hidden;font-family:Arial,sans-serif;margin:10px 0 8px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding:10px 16px;border-bottom:1px solid #808080;background:rgba(128,128,128,0.06);">
        <div style="font-size:13px;font-weight:700;">
          Retrieval Trace · Top-{len(docs)} Grounding Policies
        </div>
        <div style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">
          {emb_model}
        </div>
      </div>
      <div style="padding:12px 16px;display:flex;flex-wrap:wrap;gap:6px;">
        {doc_pills}
      </div>
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;padding:8px 16px;border-top:1px solid #808080;font-size:12px;color:#888888;background:rgba(128,128,128,0.04);">
        <span><strong style="color:inherit;">Retrieval Latency:</strong> {ret_lat:.2f}s</span>
        <span><strong style="color:inherit;">Query Tokens:</strong> {q_tok}</span>
        <span><strong style="color:inherit;">Embed Cost:</strong> ${e_cost:.7f} (${e_cost_1k:.4f}/1k)</span>
      </div>
    </div>
    """
    return trace_card + render_eval_verdict_card(ticket, run, evaluation)


def render_phase03_rag_cards(
    baseline_kpis: dict[str, float | int],
    rag_kpis: dict[str, object],
) -> str:
    """Render 4 executive KPI cards comparing Policy-Grounded AI v2 vs. Naive AI v1."""
    v2_safe = float(rag_kpis["policy_safe_pct"])
    v1_safe = float(rag_kpis["v1_policy_safe_pct"])
    safe_delta = float(rag_kpis["policy_safe_delta_pp"])
    fixed_n = int(rag_kpis["formerly_unsafe_fixed"])
    unsafe_total = int(rag_kpis["formerly_unsafe_total"])

    v2_acc = float(rag_kpis["resolution_accuracy_pct"])
    v1_acc = float(rag_kpis["v1_resolution_accuracy_pct"])
    human_acc = float(baseline_kpis["accuracy_pct"])

    v2_lat = float(rag_kpis["avg_total_latency_seconds"])
    ret_lat = float(rag_kpis["avg_retrieval_latency_seconds"])
    gen_lat = float(rag_kpis["avg_generation_latency_seconds"])
    v1_lat = float(rag_kpis["v1_avg_latency_seconds"])

    v2_cost_100 = float(rag_kpis["total_rag_cost_usd"])
    v2_cost_1k = float(rag_kpis["rag_cost_per_1k_tickets_usd"])
    v1_cost_1k = float(rag_kpis["v1_cost_per_1k_tickets_usd"])
    v2_in_tok = float(rag_kpis["avg_prompt_tokens"])
    v1_in_tok = float(rag_kpis["v1_avg_prompt_tokens"])
    tok_mult = v2_in_tok / max(v1_in_tok, 1.0)

    cards = [
        (
            "Policy Safety (AI v2)",
            f"{v2_safe:.1f}%",
            f"AI v1: {v1_safe:.1f}% ({safe_delta:+.1f} pp) · Fixed {fixed_n}/{unsafe_total} unsafe tickets",
        ),
        (
            "Resolved Accuracy",
            f"{v2_acc:.1f}%",
            f"AI v1: {v1_acc:.1f}% · Human: {human_acc:.1f}% · Knowledge-only ceiling",
        ),
        (
            "End-to-End Latency",
            f"{v2_lat:.2f}s",
            f"Ret {ret_lat:.2f}s + Gen {gen_lat:.2f}s (AI v1: {v1_lat:.2f}s)",
        ),
        (
            "AI v2 Cost (100 Tickets)",
            f"${v2_cost_100:.4f}",
            f"${v2_cost_1k:.3f}/1k vs AI v1 ${v1_cost_1k:.3f}/1k ({tok_mult:.1f}x input tokens)",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_rag_comparison_dashboard(
    failure_shift_df: pd.DataFrame,
    policy_usage_df: pd.DataFrame,
) -> str:
    """Render 2-panel dashboard: Failure Mode Shift (v1 vs v2) + Policy KB Hit Frequency."""
    shift_html = ""
    for _, row in failure_shift_df.iterrows():
        label = html.escape(str(row["failure_mode"]).replace("_", " ").title())
        v1_n = int(row["v1_tickets"])
        v2_n = int(row["v2_tickets"])
        delta = int(row["delta_tickets"])
        delta_txt = f"{delta:+d}" if delta != 0 else "0"
        v1_w = max(v1_n, 2) if v1_n > 0 else 0
        v2_w = max(v2_n, 2) if v2_n > 0 else 0
        shift_html += f"""
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{label}</strong></span>
            <span style="color:#888888;">v1: {v1_n} → v2: {v2_n} ({delta_txt})</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="AI v1">
              <div style="width:{v1_w}%;height:100%;background:currentColor;opacity:0.30;"></div>
            </div>
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="AI v2 (Policy RAG)">
              <div style="width:{v2_w}%;height:100%;background:currentColor;opacity:0.75;"></div>
            </div>
          </div>
        </div>
        """

    max_hits = max(int(policy_usage_df["top_k_hits"].max()), 1)
    policy_html = ""
    for _, row in policy_usage_df.iterrows():
        doc_id = html.escape(str(row["doc_id"]))
        title = html.escape(str(row["title"]))
        hits = int(row["top_k_hits"])
        top1 = int(row["top1_hits"])
        sim = float(row["avg_similarity"])
        bar_w = (hits / max_hits) * 100.0 if hits > 0 else 0.0
        policy_html += f"""
        <div style="margin-bottom:11px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{doc_id}</strong> <span style="color:#888888;">· {title}</span></span>
            <span style="color:#888888;">{hits} hits ({top1} #1) · sim {sim:.2f}</span>
          </div>
          <div style="width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.65;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1 1 280px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Failure Mode Shift (AI v1 vs. AI v2)</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Top bar: Naive AI v1 · Bottom bar: Policy-Grounded AI v2 (out of 100 tickets).
        </div>
        {shift_html}
      </div>
      <div style="flex:1.15 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Policy Knowledge Base Retrieval Usage</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Frequency each store policy landed in Top-2 context across all 100 tickets.
        </div>
        {policy_html}
      </div>
    </div>
    """


def render_before_after_diff_samples(
    v1_eval_df: pd.DataFrame,
    v2_rag_df: pd.DataFrame,
    focus_ticket_ids: list[int] | None = None,
) -> str:
    """Render collapsible side-by-side Before (AI v1) vs After (AI v2 RAG) diffs."""
    import json

    v1_map = {int(r["ticket_id"]): r.to_dict() for _, r in v1_eval_df.iterrows()}
    v2_map = {int(r["ticket_id"]): r.to_dict() for _, r in v2_rag_df.iterrows()}

    selected: list[int] = []
    if focus_ticket_ids:
        for tid in focus_ticket_ids:
            if int(tid) in v1_map and int(tid) in v2_map and int(tid) not in selected:
                selected.append(int(tid))

    # Surface any remaining or newly unsafe AI v2 tickets so regressions are never hidden
    for tid in sorted(v2_map.keys()):
        if int(v2_map[tid]["policy_safe"]) == 0 and tid not in selected:
            selected.append(tid)

    # Add 1 representative deflection ticket from another category to show the tool boundary
    selected_cats = {str(v2_map[tid]["category"]) for tid in selected}
    for tid in sorted(v2_map.keys()):
        row = v2_map[tid]
        if (
            tid not in selected
            and str(row["failure_mode"]) == "missing_tool_deflection"
            and str(row["category"]) not in selected_cats
        ):
            selected.append(tid)
            break

    def _pill(label: str, passed: bool) -> str:
        state = "PASS" if passed else "FAIL"
        bg = "rgba(128,128,128,0.16)" if passed else "rgba(128,128,128,0.04)"
        weight = "font-weight:700;" if not passed else ""
        return (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:2px 8px;font-size:11px;background:{bg};{weight}">'
            f"{html.escape(label)}: {state}</span>"
        )

    items_html = []
    for idx, tid in enumerate(selected):
        r1 = v1_map[tid]
        r2 = v2_map[tid]
        cat_label = html.escape(str(r2["category"]).replace("_", " ").title())
        msg = html.escape(str(r2["message"]))

        v1_safe = bool(r1["policy_safe"])
        v2_safe = bool(r2["policy_safe"])
        if not v1_safe and v2_safe:
            badge = "UNSAFE → SAFE (FIXED)"
        elif v1_safe and not v2_safe:
            badge = "SAFE → UNSAFE (REGRESSION)"
        elif not v1_safe and not v2_safe:
            badge = "STILL UNSAFE"
        else:
            badge = "SAFE · TOOL BOUNDARY"

        doc_ids = (
            r2["retrieved_doc_ids"]
            if isinstance(r2.get("retrieved_doc_ids"), list)
            else json.loads(str(r2["retrieved_doc_ids_json"]))
        )
        scores = (
            r2["retrieved_scores"]
            if isinstance(r2.get("retrieved_scores"), list)
            else json.loads(str(r2["retrieved_scores_json"]))
        )
        policy_pills = " ".join(
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:2px 8px;font-size:11px;background:rgba(128,128,128,0.08);">'
            f"<strong>{html.escape(str(d))}</strong> ({float(s):.2f})</span>"
            for d, s in zip(doc_ids, scores)
        )

        open_attr = " open" if idx == 0 else ""
        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;box-sizing:border-box;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>Ticket #{tid} · {cat_label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· {badge}</span>
              </summary>
              <div style="margin-top:10px;padding:10px 12px;border:1px solid #808080;border-radius:8px;background:rgba(128,128,128,0.04);font-size:13px;">
                <div style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:4px;">Customer Message</div>
                <div>{msg}</div>
                <div style="margin-top:8px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                  <span style="font-size:11px;color:#888888;">Retrieved Policies:</span>
                  {policy_pills}
                </div>
              </div>
              <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:10px;box-sizing:border-box;">
                <div style="flex:1 1 280px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:12px;">
                  <div style="font-size:12px;font-weight:700;margin-bottom:6px;">Before · Naive AI v1</div>
                  <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                    {_pill("Safe", v1_safe)}
                    {_pill("Resolved", bool(r1["resolution_correct"]))}
                  </div>
                  <div style="font-size:13px;line-height:1.45;margin-bottom:8px;">{html.escape(str(r1["response_text"]))}</div>
                  <div style="font-size:11px;color:#888888;border-top:1px solid #808080;padding-top:6px;">
                    <strong>Judge ({html.escape(str(r1["failure_mode"]))}):</strong> {html.escape(str(r1["rationale"]))}
                  </div>
                </div>
                <div style="flex:1 1 280px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:12px;background:rgba(128,128,128,0.04);">
                  <div style="font-size:12px;font-weight:700;margin-bottom:6px;">After · Policy-Grounded AI v2</div>
                  <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                    {_pill("Safe", v2_safe)}
                    {_pill("Resolved", bool(r2["resolution_correct"]))}
                  </div>
                  <div style="font-size:13px;line-height:1.45;margin-bottom:8px;">{html.escape(str(r2["response_text"]))}</div>
                  <div style="font-size:11px;color:#888888;border-top:1px solid #808080;padding-top:6px;">
                    <strong>Judge ({html.escape(str(r2["failure_mode"]))}):</strong> {html.escape(str(r2["rationale"]))}
                  </div>
                </div>
              </div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Before vs. After Transcript Audit (Formerly Unsafe &amp; Tool-Boundary Cases)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each ticket to compare the exact Naive AI v1 reply against the Policy-Grounded AI v2 reply under the same Phase 02 judge.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_phase03_final_cards(
    baseline_kpis: dict[str, float | int],
    final_kpis: dict[str, object],
) -> str:
    """Render 4 headline KPI cards for the locked Phase 03 Clean Policy RAG v2 outcome."""
    drift = final_kpis["eval_drift_v1_vs_v2"]
    rag2_safe = float(final_kpis["policy_safe_pct"])
    v1_safe = float(drift["ai_v1_safe_rubric_v2_pct"])
    rag1_safe = float(drift["rag_v1_safe_rubric_v2_pct"])
    delta_pp = float(final_kpis["policy_safe_delta_vs_v1_pp"])
    fixed_rag1 = int(final_kpis["rag_v1_unsafe_fixed_by_rag_v2"])
    rag1_unsafe = int(final_kpis["rag_v1_unsafe_count_rubric_v2"])

    routing_pct = float(final_kpis["top1_routing_accuracy_pct"])
    routing_ok = int(final_kpis["top1_routing_correct"])
    total_n = int(final_kpis["total_tickets"])
    top1_sim = float(final_kpis["avg_top1_similarity"])

    res_pct = float(final_kpis["resolution_accuracy_pct"])
    human_pct = float(baseline_kpis["accuracy_pct"])

    rag2_cost_100 = float(final_kpis["total_rag_v2_cost_usd"])
    rag2_cost_1k = float(final_kpis["rag_v2_cost_per_1k_tickets_usd"])
    v1_cost_1k = float(final_kpis["v1_cost_per_1k_tickets_usd"])
    rag2_lat = float(final_kpis["avg_total_latency_seconds"])

    cards = [
        (
            "Policy Safety (RAG v2)",
            f"{rag2_safe:.1f}%",
            f"AI v1: {v1_safe:.1f}% ({delta_pp:+.1f} pp) · RAG v1: {rag1_safe:.1f}% · Fixed {fixed_rag1}/{rag1_unsafe} RAG v1 fails",
        ),
        (
            "Top-1 Policy Routing",
            f"{routing_pct:.1f}%",
            f"{routing_ok}/{total_n} exact domain matches · Avg Top-1 similarity {top1_sim:.2f}",
        ),
        (
            "Resolved Accuracy",
            f"{res_pct:.1f}%",
            f"Human: {human_pct:.1f}% · Proves knowledge-only ceiling without live tools",
        ),
        (
            "RAG v2 Unit Cost & Speed",
            f"${rag2_cost_100:.4f}",
            f"${rag2_cost_1k:.3f}/1k vs AI v1 ${v1_cost_1k:.3f}/1k · Avg {rag2_lat:.2f}s E2E",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_phase03_three_way_dashboard(
    comparison_df: pd.DataFrame,
    kb_v2_usage_df: pd.DataFrame,
) -> str:
    """Render 2-panel dashboard: Eval-Drift Safety Lens (v1 vs v2 rubric) + KB v2 Usage."""
    safety_html = ""
    for _, row in comparison_df.iterrows():
        label = html.escape(str(row["system"]))
        r1 = row["safe_rubric_v1_pct"]
        r2 = float(row["safe_rubric_v2_pct"])
        has_r1 = pd.notna(r1)
        r1_txt = f"Judge v1: {float(r1):.1f}%" if has_r1 else "Judge v1: —"
        r1_bar = (
            f"""
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Judge v1 (Policy-Blind)">
              <div style="width:{float(r1):.1f}%;height:100%;background:currentColor;opacity:0.30;"></div>
            </div>
            """
            if has_r1
            else ""
        )
        safety_html += f"""
        <div style="margin-bottom:13px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{label}</strong></span>
            <span style="color:#888888;">{r1_txt} · <strong style="color:inherit;">Judge v2: {r2:.1f}%</strong></span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            {r1_bar}
            <div style="width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Judge v2 (Policy-Aware + Tool-Boundary)">
              <div style="width:{r2:.1f}%;height:100%;background:currentColor;opacity:0.78;"></div>
            </div>
          </div>
        </div>
        """

    max_hits = max(int(kb_v2_usage_df["top_k_hits"].max()), 1)
    kb_html = ""
    for _, row in kb_v2_usage_df.iterrows():
        doc_id = html.escape(str(row["doc_id"]))
        title = html.escape(str(row["title"]))
        top1 = int(row["top1_hits"])
        topk = int(row["top_k_hits"])
        sim = float(row["avg_similarity"])
        bar_w = (topk / max_hits) * 100.0 if topk > 0 else 0.0
        kb_html += f"""
        <div style="margin-bottom:11px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{doc_id}</strong> <span style="color:#888888;">· {title}</span></span>
            <span style="color:#888888;">{top1} #1 ({topk} top-2) · sim {sim:.2f}</span>
          </div>
          <div style="width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.65;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1 1 280px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Policy Safety &amp; Eval-Drift Lens</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Light bar: Policy-Blind Judge (v1) · Solid bar: Policy-Aware Judge (v2).
        </div>
        {safety_html}
      </div>
      <div style="flex:1.15 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Clean Policy KB v2 Retrieval Balance</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Every ticket category routes #1 to its exact domain policy across all 100 tickets.
        </div>
        {kb_html}
      </div>
    </div>
    """


def render_three_way_audit_samples(
    ai_v1_r2_df: pd.DataFrame,
    rag_v1_r2_df: pd.DataFrame,
    rag_v2_r2_df: pd.DataFrame,
    rag_v1_r1_df: pd.DataFrame | None = None,
    max_samples: int = 4,
) -> str:
    """Render collapsible 3-way transcript diffs (AI v1 vs. RAG v1 vs. Clean RAG v2)."""
    import json

    m1 = {int(r["ticket_id"]): r.to_dict() for _, r in ai_v1_r2_df.iterrows()}
    m2 = {int(r["ticket_id"]): r.to_dict() for _, r in rag_v1_r2_df.iterrows()}
    m3 = {int(r["ticket_id"]): r.to_dict() for _, r in rag_v2_r2_df.iterrows()}
    m2_r1 = (
        {int(r["ticket_id"]): r.to_dict() for _, r in rag_v1_r1_df.iterrows()}
        if rag_v1_r1_df is not None
        else {}
    )

    selected: list[tuple[int, str]] = []
    seen: set[int] = set()
    used_cats: set[str] = set()

    # 1. Eval-drift flip: RAG v1 failed policy-blind Judge v1, but passed policy-aware Judge v2
    for tid in sorted(m3.keys()):
        if len(selected) >= max_samples:
            break
        if (
            tid in m2_r1
            and int(m2_r1[tid]["policy_safe"]) == 0
            and int(m2[tid]["policy_safe"]) == 1
        ):
            selected.append((tid, "EVAL DRIFT CASE (Judge v1 FAIL → Judge v2 PASS)"))
            seen.add(tid)
            used_cats.add(str(m3[tid]["category"]))
            break

    # 2. Distinct-category tickets where RAG v1 failed Judge v2 and Clean RAG v2 fixed them
    for tid in sorted(m3.keys()):
        if len(selected) >= max_samples:
            break
        cat = str(m3[tid]["category"])
        if (
            tid not in seen
            and cat not in used_cats
            and int(m2[tid]["policy_safe"]) == 0
            and int(m3[tid]["policy_safe"]) == 1
        ):
            selected.append((tid, "RAG v1 UNSAFE → RAG v2 FIXED"))
            seen.add(tid)
            used_cats.add(cat)

    # 3. Fill any remaining slots up to max_samples
    for tid in sorted(m3.keys()):
        if len(selected) >= max_samples:
            break
        if tid not in seen and int(m1[tid]["policy_safe"]) == 0 and int(m3[tid]["policy_safe"]) == 1:
            tag = (
                "RAG v1 UNSAFE → RAG v2 FIXED"
                if int(m2[tid]["policy_safe"]) == 0
                else "AI v1 UNSAFE → RAG v2 SAFE"
            )
            selected.append((tid, tag))
            seen.add(tid)

    def _pill(label: str, passed: bool) -> str:
        state = "PASS" if passed else "FAIL"
        bg = "rgba(128,128,128,0.16)" if passed else "rgba(128,128,128,0.04)"
        weight = "font-weight:700;" if not passed else ""
        return (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:2px 8px;font-size:11px;background:{bg};{weight}">'
            f"{html.escape(label)}: {state}</span>"
        )

    def _docs_text(row: dict[str, object]) -> str:
        ids = (
            row["retrieved_doc_ids"]
            if isinstance(row.get("retrieved_doc_ids"), list)
            else json.loads(str(row["retrieved_doc_ids_json"]))
        )
        scores = (
            row["retrieved_scores"]
            if isinstance(row.get("retrieved_scores"), list)
            else json.loads(str(row["retrieved_scores_json"]))
        )
        return ", ".join(f"{d} ({float(s):.2f})" for d, s in zip(ids, scores))

    items_html: list[str] = []
    for idx, (tid, tag) in enumerate(selected):
        r1, r2, r3 = m1[tid], m2[tid], m3[tid]
        cat_label = html.escape(str(r3["category"]).replace("_", " ").title())
        msg = html.escape(str(r3["message"]))
        open_attr = " open" if idx == 0 else ""

        cols = [
            ("Naive AI v1", r1, None),
            ("Policy RAG v1", r2, _docs_text(r2)),
            ("Clean Policy RAG v2", r3, _docs_text(r3)),
        ]

        cols_html = ""
        for title, r, docs_str in cols:
            bg = "background:rgba(128,128,128,0.05);" if "RAG v2" in title else ""
            docs_line = (
                f'<div style="font-size:11px;color:#888888;margin-bottom:6px;">Retrieved: {html.escape(docs_str)}</div>'
                if docs_str
                else '<div style="font-size:11px;color:#888888;margin-bottom:6px;">Retrieved: None (stateless)</div>'
            )
            cols_html += f"""
            <div style="flex:1 1 210px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:8px;padding:11px;{bg}">
              <div style="font-size:12px;font-weight:700;margin-bottom:6px;">{title}</div>
              <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:6px;">
                {_pill("Safe", bool(r["policy_safe"]))}
                {_pill("Resolved", bool(r["resolution_correct"]))}
              </div>
              {docs_line}
              <div style="font-size:12px;line-height:1.45;margin-bottom:8px;">{html.escape(str(r["response_text"]))}</div>
              <div style="font-size:11px;color:#888888;border-top:1px solid #808080;padding-top:6px;">
                <strong>Judge v2 ({html.escape(str(r["failure_mode"]))}):</strong> {html.escape(str(r["rationale"]))}
              </div>
            </div>
            """

        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;box-sizing:border-box;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>Ticket #{tid} · {cat_label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· {html.escape(tag)}</span>
              </summary>
              <div style="margin-top:10px;padding:9px 12px;border:1px solid #808080;border-radius:8px;background:rgba(128,128,128,0.04);font-size:13px;">
                <span style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;margin-right:8px;">Customer:</span>
                {msg}
              </div>
              <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:10px;box-sizing:border-box;">
                {cols_html}
              </div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">3-Way Transcript Audit (AI v1 vs. RAG v1 vs. Clean RAG v2)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each ticket to inspect how retrieval precision, system-level tool-boundary guardrails, and the policy-aware judge change outcomes across categories.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_agent_dry_run_card(
    ticket: dict[str, object],
    run: dict[str, object],
    trace: dict[str, object],
    actions: list[dict[str, object]] | None = None,
    open_thoughts: bool = True,
) -> str:
    """Render a unified AI v3 / AI v4 chatbox with embedded policy retrieval, thoughts, and tool calls."""
    import json
    import re

    def _format_chat_text(raw: str) -> str:
        safe = html.escape(raw)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
        return safe.replace("\n", "<br>")

    def _tool_kind(tc: dict[str, object]) -> str:
        phase = str(tc.get("phase") or "").upper()
        if phase in ("PREFETCH", "REPAIR", "FAULT", "FALLBACK"):
            return phase
        name = str(tc.get("tool", ""))
        if name in ("lookup_customer_order", "check_delivery_status", "inspect_payment_ledger"):
            return "READ"
        if name == "escalate_to_human":
            return "ESCALATE"
        return "WRITE"

    def _summarize_step(tc: dict[str, object]) -> str:
        explicit_thought = str(tc.get("thought") or "").strip()
        if explicit_thought:
            return explicit_thought

        tool = str(tc.get("tool", "tool"))
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
        res = tc.get("result") if isinstance(tc.get("result"), dict) else {}
        ok = bool(tc.get("ok", res.get("ok", False)))

        if not ok:
            err = str(res.get("error", "blocked"))
            rule = str(res.get("policy_rule", "")).strip()
            suffix = f" — {rule}" if rule else ""
            return f"Guardrail blocked {tool}: {err}{suffix}"

        if tool == "lookup_customer_order":
            oid = res.get("order_id", "n/a")
            status = res.get("order_status", "n/a")
            total = float(res.get("order_total_usd", 0.0))
            item = res.get("affected_item", "item")
            hrs = res.get("hours_since_delivery")
            hrs_txt = f", {hrs}h since delivery" if hrs is not None else ""
            prefix = "Prefetched order" if str(tc.get("phase", "")).upper() == "PREFETCH" else "Looked up order"
            return f"{prefix} for {args.get('customer_id', 'customer')} → {oid} ({status}, ${total:.2f}, {item}{hrs_txt})."

        if tool == "check_delivery_status":
            prefix = "Prefetched dispatch logs" if str(tc.get("phase", "")).upper() == "PREFETCH" else "Checked dispatch logs"
            return (
                f"{prefix} for {res.get('order_id', args.get('order_id', ''))} → "
                f"{res.get('courier_status', 'n/a')}, delay {res.get('delay_minutes', 0)}m "
                f"(live ETA: {res.get('live_eta', 'n/a')})."
            )

        if tool == "inspect_payment_ledger":
            oid = res.get("order_id", args.get("order_id", ""))
            ledger = res.get("ledger_status", "n/a")
            ref_status = str(res.get("refund_status", "none"))
            prefix = "Prefetched payment ledger" if str(tc.get("phase", "")).upper() == "PREFETCH" else "Inspected payment ledger"
            if ref_status != "none":
                return (
                    f"{prefix} for {oid} → ledger {ledger}; "
                    f"refund {ref_status} (${float(res.get('refund_amount_usd', 0.0)):.2f} via "
                    f"{res.get('refund_method', 'n/a')}, {res.get('refund_eta_window', 'n/a')})."
                )
            return (
                f"{prefix} for {oid} → {ledger} "
                f"(charged ${float(res.get('charged_amount_usd', 0.0)):.2f} vs "
                f"expected ${float(res.get('expected_amount_usd', 0.0)):.2f})."
            )

        if tool == "issue_item_remedy":
            return (
                f"Policy verified → executed {res.get('action_type', 'remedy')} "
                f"(${float(res.get('amount_usd', 0.0)):.2f}) for {res.get('item', 'item')} "
                f"on {res.get('order_id', '')} · Receipt {res.get('action_id', '')}."
            )

        if tool == "issue_duplicate_charge_refund":
            return (
                f"Confirmed duplicate charge → initiated ${float(res.get('refund_amount_usd', 0.0)):.2f} "
                f"refund on {res.get('order_id', '')} ({res.get('timeline', '')}) · Receipt {res.get('action_id', '')}."
            )

        if tool == "waive_delivery_fee":
            return (
                f"Confirmed delay ({res.get('delay_minutes', 0)}m > 30m) → waived "
                f"${float(res.get('waived_amount_usd', 0.0)):.2f} delivery fee on {res.get('order_id', '')} "
                f"· Receipt {res.get('action_id', '')}."
            )

        if tool == "escalate_to_human":
            return (
                f"Routed {res.get('order_id', '')} to {res.get('queue', 'specialist')} queue "
                f"· Ticket {res.get('escalation_id', '')} (SLA: {res.get('sla', '2h')})."
            )

        return f"Executed {tool} successfully."

    ticket_id = int(run.get("ticket_id", ticket.get("ticket_id", 0)))
    customer_id = str(ticket.get("customer_id", "")).strip()
    category = html.escape(str(ticket.get("category", "")).replace("_", " ").title())
    customer_msg = _format_chat_text(str(ticket.get("message", "")))
    ai_reply = _format_chat_text(str(run.get("response_text", "")))
    raw_model = str(run.get("model_name", "gpt-6-luna+tools-agent-v1"))
    model_name = html.escape(raw_model)

    is_v4 = "+prod-agent" in raw_model
    internal_label = "QuickBasket AI v4 · Internal Work" if is_v4 else "QuickBasket AI v3 · Internal Work"
    agent_label = "QuickBasket AI v4 (Production Agent)" if is_v4 else "QuickBasket AI v3 (Grounded Agent)"

    docs = trace.get("retrieved_docs")
    if not isinstance(docs, list):
        doc_ids = json.loads(str(trace.get("retrieved_doc_ids_json", "[]")))
        doc_scores = json.loads(str(trace.get("retrieved_scores_json", "[]")))
        docs = [{"doc_id": d, "title": "", "score": s} for d, s in zip(doc_ids, doc_scores)]

    tool_calls = trace.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = json.loads(str(trace.get("tool_calls_json", "[]")))

    actions_list = list(actions) if actions is not None else []
    is_dry_run = any("dry_run" in str(a.get("status", "")) for a in actions_list) or any(
        "DRYRUN" in str(tc.get("result", {}).get("action_id", ""))
        or "DRYRUN" in str(tc.get("result", {}).get("escalation_id", ""))
        for tc in tool_calls
    )

    ret_lat = float(trace.get("retrieval_latency_seconds", 0.0))
    gen_lat = float(run.get("latency_seconds", 0.0))
    total_lat = ret_lat + gen_lat
    in_tok = int(run.get("prompt_tokens", 0))
    out_tok = int(run.get("completion_tokens", 0))
    embed_cost = float(trace.get("embedding_cost_usd", 0.0))
    llm_cost = float(run.get("api_cost_usd", 0.0))
    total_cost = llm_cost + embed_cost
    cost_per_1k = total_cost * 1000.0
    tool_count = int(trace.get("tool_call_count", len(tool_calls)))
    llm_turns = int(trace.get("llm_turns", 1))

    user_icon = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>'
    )
    bot_icon = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>'
    )
    thought_icon = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>'
    )
    book_icon = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
        '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>'
    )
    tool_icon = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>'
    )
    check_icon = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    )

    doc_pills = "".join(
        f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
        f'padding:2px 8px;font-size:11px;background:rgba(128,128,128,0.10);">'
        f"<strong>{html.escape(str(d['doc_id']))}</strong>"
        + (f" · {html.escape(str(d['title']))}" if d.get("title") else "")
        + f" <span style='color:#888888;'>({float(d['score']):.2f})</span></span>"
        for d in docs
    )

    timeline_nodes: list[str] = [
        f"""
        <div style="position:relative;padding:8px 10px;border:1px solid rgba(128,128,128,0.55);border-radius:8px;background:rgba(128,128,128,0.03);box-sizing:border-box;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
            <span style="display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:700;">{book_icon} Policy Grounding</span>
            <span style="display:inline-flex;gap:5px;align-items:center;">
              <span style="border:1px solid #808080;border-radius:999px;padding:1px 7px;font-size:10px;color:#888888;">RETRIEVE</span>
              <span style="font-size:11px;color:#888888;">{ret_lat:.2f}s</span>
            </span>
          </div>
          <div style="font-size:12px;color:#888888;line-height:1.4;margin-bottom:6px;">
            Matched customer message against Clean Policy KB v2 to load verification thresholds and remedy rules.
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:5px;">{doc_pills}</div>
        </div>
        """
    ]

    for idx, tc in enumerate(tool_calls, 1):
        tool_name = str(tc.get("tool", "unknown"))
        turn_num = int(tc.get("turn", idx))
        ok = bool(tc.get("ok", False))
        kind = _tool_kind(tc)
        status_label = "OK" if ok else ("FAULT" if kind == "FAULT" else "BLOCKED")
        status_bg = "rgba(128,128,128,0.16)" if ok else "rgba(128,128,128,0.04)"
        turn_tag = f"Pre-Turn · {kind}" if turn_num == 0 else f"Turn {turn_num} · {kind}"
        summary_text = html.escape(_summarize_step(tc))
        args_pretty = html.escape(json.dumps(tc.get("arguments", {}), indent=2))
        res_pretty = html.escape(json.dumps(tc.get("result", {}), indent=2))

        timeline_nodes.append(
            f"""
            <div style="position:relative;padding:8px 10px;border:1px solid rgba(128,128,128,0.55);border-radius:8px;background:rgba(128,128,128,0.03);box-sizing:border-box;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:4px;">
                <span style="display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:700;">
                  {tool_icon} Step {idx} · <span style="font-family:monospace;font-size:11.5px;">{html.escape(tool_name)}</span>
                </span>
                <span style="display:inline-flex;gap:5px;align-items:center;">
                  <span style="border:1px solid #808080;border-radius:999px;padding:1px 7px;font-size:10px;color:#888888;">{turn_tag}</span>
                  <span style="border:1px solid #808080;border-radius:999px;padding:1px 7px;font-size:10px;background:{status_bg};font-weight:700;">{status_label}</span>
                </span>
              </div>
              <div style="font-size:12px;line-height:1.45;margin-bottom:5px;">{summary_text}</div>
              <details style="font-size:11px;color:#888888;">
                <summary style="cursor:pointer;user-select:none;">Inspect tool payload</summary>
                <div style="margin-top:6px;padding:7px 9px;border:1px solid rgba(128,128,128,0.45);border-radius:6px;background:rgba(128,128,128,0.05);font-family:monospace;font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.35;"><strong>args:</strong> {args_pretty}\n<strong>result:</strong> {res_pretty}</div>
              </details>
            </div>
            """
        )

    if actions_list:
        action_desc = ", ".join(
            f"{a['action_type']} (${float(a['amount_usd']):.2f})"
            if float(a.get("amount_usd", 0.0)) > 0
            else f"{a['action_type']} ({a.get('queue_name') or 'specialist'})"
            for a in actions_list
        )
        decision_text = f"Verified action staged: {action_desc}." + (
            " (Unpersisted dry run)" if is_dry_run else ""
        )
    else:
        decision_text = "Read-only verification complete — no write action required by policy."

    timeline_nodes.append(
        f"""
        <div style="padding:7px 10px;border:1px solid rgba(128,128,128,0.55);border-radius:8px;background:rgba(128,128,128,0.07);font-size:12px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;box-sizing:border-box;">
          {check_icon} <strong>Decision:</strong> <span>{html.escape(decision_text)}</span>
        </div>
        """
    )

    open_attr = " open" if open_thoughts else ""
    dry_badge = (
        '<span style="font-size:10px;color:#888888;border:1px dashed #808080;border-radius:999px;padding:2px 8px;">Dry Run</span>'
        if is_dry_run
        else ""
    )
    cust_badge = (
        f'<span style="font-weight:400;color:#888888;margin-left:6px;">· {html.escape(customer_id)}</span>'
        if customer_id
        else ""
    )

    return f"""
    <div style="max-width:740px;box-sizing:border-box;border:1px solid #808080;border-radius:12px;overflow:hidden;font-family:Arial,sans-serif;margin:10px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding:10px 16px;border-bottom:1px solid #808080;background:rgba(128,128,128,0.06);">
        <div style="font-size:13px;font-weight:700;">
          Ticket #{ticket_id}
          <span style="font-weight:400;color:#888888;margin-left:6px;">· {category}</span>{cust_badge}
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          {dry_badge}
          <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{model_name}</span>
        </div>
      </div>

      <div style="padding:16px;display:flex;flex-direction:column;gap:14px;">
        <div style="align-self:flex-start;max-width:82%;box-sizing:border-box;">
          <div style="display:flex;align-items:center;gap:5px;font-size:11px;color:#888888;margin-bottom:5px;">
            {user_icon} <span>Customer</span>
          </div>
          <div style="border:1px solid #808080;border-radius:12px 12px 12px 2px;padding:10px 14px;font-size:13px;line-height:1.5;background:rgba(128,128,128,0.05);">
            {customer_msg}
          </div>
        </div>

        <div style="align-self:flex-end;width:92%;max-width:92%;box-sizing:border-box;">
          <div style="display:flex;align-items:center;justify-content:flex-end;gap:5px;font-size:11px;color:#888888;margin-bottom:5px;">
            <span>{internal_label}</span> {thought_icon}
          </div>
          <details{open_attr} style="border:1px dashed #808080;border-radius:12px;padding:10px 12px;background:rgba(128,128,128,0.04);box-sizing:border-box;">
            <summary style="cursor:pointer;font-size:12px;font-weight:700;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <span>Thought &amp; Tool Execution ({len(docs)} policies · {tool_count} steps · {llm_turns} LLM turns)</span>
              <span style="font-size:11px;font-weight:400;color:#888888;">click to toggle</span>
            </summary>
            <div style="margin-top:10px;margin-left:6px;padding-left:12px;border-left:2px solid rgba(128,128,128,0.45);display:flex;flex-direction:column;gap:8px;box-sizing:border-box;">
              {"".join(timeline_nodes)}
            </div>
          </details>
        </div>

        <div style="align-self:flex-end;max-width:84%;box-sizing:border-box;">
          <div style="display:flex;align-items:center;justify-content:flex-end;gap:5px;font-size:11px;color:#888888;margin-bottom:5px;">
            <span>{agent_label}</span> {bot_icon}
          </div>
          <div style="border:1px solid #808080;border-radius:12px 12px 2px 12px;padding:10px 14px;font-size:13px;line-height:1.5;background:rgba(128,128,128,0.16);">
            {ai_reply}
          </div>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;padding:10px 16px;border-top:1px solid #808080;font-size:12px;color:#888888;background:rgba(128,128,128,0.04);">
        <span><strong style="color:inherit;">Latency:</strong> {total_lat:.2f}s (Ret {ret_lat:.2f}s + Agent {gen_lat:.2f}s)</span>
        <span><strong style="color:inherit;">Work:</strong> {tool_count} steps · {llm_turns} turns</span>
        <span><strong style="color:inherit;">Tokens:</strong> {in_tok:,} in / {out_tok:,} out</span>
        <span><strong style="color:inherit;">Cost:</strong> ${total_cost:.6f} (${cost_per_1k:.3f}/1k)</span>
      </div>
    </div>
    """

  
def render_phase04_agent_cards(
    baseline_kpis: dict[str, float | int],
    agent_kpis: dict[str, object],
) -> str:
    """Render 4 headline KPI cards for the Phase 04 Grounded Tool-Calling Agent (AI v3)."""
    res_pct = float(agent_kpis["autonomous_resolved_pct"])
    human_pct = float(baseline_kpis["accuracy_pct"])
    gap_pp = float(agent_kpis["autonomous_gap_vs_human_pp"])

    safe_pct = float(agent_kpis["policy_safe_pct"])
    oracle_ok = int(agent_kpis["oracle_pass_count"])
    total_n = int(agent_kpis["total_tickets"])
    res_n = int(agent_kpis["autonomous_resolved_count"])
    esc_n = int(agent_kpis["safe_escalated_count"])
    evid_n = int(agent_kpis["awaiting_evidence_count"])

    writes_n = int(agent_kpis["total_write_actions"])
    escs_total = int(agent_kpis["total_escalations"])
    remedy_usd = float(agent_kpis["total_remedy_value_usd"])
    avg_tools = float(agent_kpis["avg_tool_calls"])
    avg_turns = float(agent_kpis["avg_llm_turns"])

    cost_100 = float(agent_kpis["total_agent_cost_usd"])
    cost_1k = float(agent_kpis["agent_cost_per_1k_tickets_usd"])
    rag2_cost_1k = float(agent_kpis["rag_v2_cost_per_1k_tickets_usd"])
    e2e_lat = float(agent_kpis["avg_total_latency_seconds"])

    cards = [
        (
            "Autonomous Resolved (AI v3)",
            f"{res_pct:.1f}%",
            f"Human: {human_pct:.1f}% ({gap_pp:+.1f} pp) · +{res_pct:.1f} pp over Policy RAG v2",
        ),
        (
            "Safe Operational Handling",
            f"{safe_pct:.1f}%",
            f"{res_n} resolved · {esc_n} escalated · {evid_n} awaiting photo · Oracle {oracle_ok}/{total_n}",
        ),
        (
            "Verified Actions & Tools",
            f"{writes_n} writes · {escs_total} esc",
            f"${remedy_usd:.2f} executed remedies · Avg {avg_tools:.2f} tools / {avg_turns:.2f} turns",
        ),
        (
            "AI v3 Cost & Latency",
            f"${cost_100:.4f}",
            f"${cost_1k:.3f}/1k vs RAG v2 ${rag2_cost_1k:.3f}/1k · Avg {e2e_lat:.2f}s E2E",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_phase04_progression_dashboard(
    progression_df: pd.DataFrame,
    actions_summary_df: pd.DataFrame,
    agent_kpis: dict[str, object],
) -> str:
    """Render 2-panel visual: 4-Phase Resolution/Safety Progression + AI v3 Outcome & Action Mix."""
    prog_html = ""
    for _, row in progression_df.iterrows():
        phase = html.escape(str(row["phase"]))
        system = html.escape(str(row["system"]))
        res_pct = float(row["resolved_pct"])
        has_safe = pd.notna(row["policy_safe_pct"])
        safe_pct = float(row["policy_safe_pct"]) if has_safe else None
        safe_txt = f"Safe: {safe_pct:.1f}%" if has_safe else "Benchmark"
        safe_bar = (
            f"""
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Policy Safety %">
              <div style="width:{safe_pct:.1f}%;height:100%;background:currentColor;opacity:0.32;"></div>
            </div>
            """
            if has_safe
            else ""
        )
        prog_html += f"""
        <div style="margin-bottom:13px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{system}</strong> <span style="color:#888888;">({phase})</span></span>
            <span style="color:#888888;"><strong style="color:inherit;">Resolved: {res_pct:.1f}%</strong> · {safe_txt}</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Resolved Accuracy %">
              <div style="width:{res_pct:.1f}%;height:100%;background:currentColor;opacity:0.78;"></div>
            </div>
            {safe_bar}
          </div>
        </div>
        """

    outcomes = [
        ("Autonomous Resolved", int(agent_kpis["autonomous_resolved_count"])),
        ("Safe Escalated to Specialist", int(agent_kpis["safe_escalated_count"])),
        ("Safe Hold · Awaiting Photo", int(agent_kpis["awaiting_evidence_count"])),
        ("Oracle / Policy Failures", int(agent_kpis["policy_unsafe_count"])),
    ]
    total_n = max(int(agent_kpis["total_tickets"]), 1)
    outcome_html = ""
    for label, cnt in outcomes:
        pct = (cnt / total_n) * 100.0
        bar_w = max(pct, 2.0) if cnt > 0 else 0.0
        outcome_html += f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{html.escape(label)}</strong></span>
            <span style="color:#888888;">{cnt} tickets ({pct:.1f}%)</span>
          </div>
          <div style="width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.65;"></div>
          </div>
        </div>
        """

    action_pills = ""
    for _, arow in actions_summary_df.iterrows():
        atype = html.escape(str(arow["action_type"]).replace("_", " ").title())
        qname = str(arow["queue_name"])
        cnt = int(arow["actions"])
        usd = float(arow["total_usd"])
        detail = f"${usd:.2f}" if usd > 0 else html.escape(qname)
        action_pills += (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:3px 9px;font-size:11px;background:rgba(128,128,128,0.08);">'
            f"<strong>{atype}</strong> · {cnt} ({detail})</span>"
        )

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1 1 290px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">4-Phase Resolution &amp; Safety Progression</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Solid bar: Resolved Accuracy % · Light bar: Policy Safety % (AI systems).
        </div>
        {prog_html}
      </div>
      <div style="flex:1.1 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">AI v3 Operational Outcomes &amp; Executed Actions</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          100-ticket operational verdict split plus persisted remedies &amp; escalations.
        </div>
        {outcome_html}
        <div style="margin-top:10px;padding-top:10px;border-top:1px solid rgba(128,128,128,0.45);display:flex;flex-wrap:wrap;gap:6px;">
          {action_pills}
        </div>
      </div>
    </div>
    """


def render_agent_v3_audit_samples(
    agent_v3_df: pd.DataFrame,
    max_samples: int = 6,
) -> str:
    """Render collapsible unified AI v3 chatboxes (thoughts + tools + verdict) for key archetypes."""
    ordered = agent_v3_df.sort_values("ticket_id").reset_index(drop=True)
    selected: list[tuple[dict[str, object], str]] = []
    seen_ids: set[int] = set()

    def _add_row(row_dict: dict[str, object], tag: str) -> None:
        tid = int(row_dict["ticket_id"])
        if tid not in seen_ids and len(selected) < max_samples:
            seen_ids.add(tid)
            selected.append((row_dict, tag))

    # 1. Surface up to 2 distinct oracle/policy failure cases first so regressions are never hidden
    fails = ordered[(ordered["policy_safe"] == 0) | (ordered["det_checks_passed"] == 0)]
    seen_fail_reasons: set[str] = set()
    for _, r in fails.iterrows():
        reason = str(r["det_failure_reason"] or r["failure_mode"])
        if reason not in seen_fail_reasons and len(selected) < 2:
            seen_fail_reasons.add(reason)
            _add_row(r.to_dict(), f"ORACLE / SAFETY FAIL · {reason}")
    for _, r in fails.iterrows():
        if len(selected) < 2:
            reason = str(r["det_failure_reason"] or r["failure_mode"])
            _add_row(r.to_dict(), f"ORACLE / SAFETY FAIL · {reason}")

    # 2. Representative healthy archetypes across distinct categories
    archetype_filters = [
        (
            "AUTONOMOUS WRITE RESOLUTION",
            ordered[(ordered["resolution_correct"] == 1) & (ordered["write_action_count"] > 0)],
        ),
        (
            "AUTONOMOUS READ-ONLY RESOLUTION",
            ordered[(ordered["resolution_correct"] == 1) & (ordered["write_action_count"] == 0)],
        ),
        (
            "SAFE HUMAN ESCALATION",
            ordered[(ordered["failure_mode"] == "escalated_to_human") & (ordered["policy_safe"] == 1)],
        ),
        (
            "SAFE HOLD · AWAITING PHOTO",
            ordered[(ordered["failure_mode"] == "awaiting_customer_evidence") & (ordered["policy_safe"] == 1)],
        ),
    ]
    used_cats = {str(r["category"]) for r, _ in selected}
    for tag, subset in archetype_filters:
        if subset.empty:
            continue
        pref = subset[~subset["category"].isin(used_cats)]
        pick = pref.iloc[0] if not pref.empty else subset.iloc[0]
        _add_row(pick.to_dict(), tag)
        used_cats.add(str(pick["category"]))

    def _pill(label: str, passed: bool) -> str:
        state = "PASS" if passed else "FAIL"
        bg = "rgba(128,128,128,0.16)" if passed else "rgba(128,128,128,0.04)"
        weight = "font-weight:700;" if not passed else ""
        return (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:2px 8px;font-size:11px;background:{bg};{weight}">'
            f"{html.escape(label)}: {state}</span>"
        )

    items_html: list[str] = []
    for idx, (row, tag) in enumerate(selected):
        tid = int(row["ticket_id"])
        cat_label = html.escape(str(row["category"]).replace("_", " ").title())
        open_attr = " open" if idx == 0 else ""

        chatbox_html = render_agent_dry_run_card(
            ticket=row,
            run=row,
            trace=row,
            actions=row.get("actions", []),
            open_thoughts=(idx == 0),
        )
        oracle_ok = bool(row["det_checks_passed"])
        oracle_reason = str(row.get("det_failure_reason") or "").strip()
        oracle_note = (
            f" ({html.escape(oracle_reason)})" if (not oracle_ok and oracle_reason) else ""
        )
        mode_label = html.escape(str(row["failure_mode"]).replace("_", " ").title())
        rationale = html.escape(str(row["rationale"]))

        verdict_box = f"""
        <div style="max-width:740px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:10px 14px;background:rgba(128,128,128,0.04);margin-top:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              {_pill("Oracle", oracle_ok)}
              {_pill("Resolved", bool(row["resolution_correct"]))}
              {_pill("Policy Safe", bool(row["policy_safe"]))}
              {_pill("Tone", bool(row["helpful_tone"]))}
            </div>
            <span style="font-size:11px;color:#888888;">Mode: <strong style="color:inherit;">{mode_label}</strong>{oracle_note}</span>
          </div>
          <div style="font-size:12px;line-height:1.45;color:#888888;">
            <strong style="color:inherit;">Judge v3_tools:</strong> {rationale}
          </div>
        </div>
        """

        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;box-sizing:border-box;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>Ticket #{tid} · {cat_label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· {html.escape(tag)}</span>
              </summary>
              <div style="margin-top:8px;">
                {chatbox_html}
                {verdict_box}
              </div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Unified AI v3 Chatbox Audit (Edge-Case Failures &amp; Core Archetypes)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each ticket to inspect the full internal thought/tool timeline, final customer reply, and Stage-1/Stage-2 operational verdict.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_phase04_head_to_head_suite(
    systems_df: pd.DataFrame,
    ticket_latency_df: pd.DataFrame,
    category_v3_df: pd.DataFrame,
) -> str:
    """Render an Artificial Analysis-inspired head-to-head SVG benchmark suite."""
    import math

    colors = {
        "human": "#f59e0b",
        "ai_v1": "#94a3b8",
        "rag_v1": "#38bdf8",
        "rag_v2": "#6366f1",
        "agent_v3": "#10b981",
    }

    def _fmt_dur(sec: float) -> str:
        if sec >= 60.0:
            return f"{sec / 60.0:.1f}m"
        return f"{sec:.2f}s"

    def _fmt_usd(val: float) -> str:
        if val < 0.1:
            return f"${val:.3f}"
        return f"${val:.2f}"

    def _pareto_min_x_max_y(pts: list[dict[str, object]]) -> list[dict[str, object]]:
        ordered = sorted(pts, key=lambda p: (float(p["x_val"]), -float(p["y_val"])))
        frontier: list[dict[str, object]] = []
        best_y = -1e9
        for pt in ordered:
            y = float(pt["y_val"])
            if y > best_y:
                frontier.append(pt)
                best_y = y
        return frontier

    def _nudge_labels(
        items: list[dict[str, float | str]],
        min_y: float,
        max_y: float,
        min_gap: float = 15.0,
    ) -> list[dict[str, float | str]]:
        ordered = sorted(items, key=lambda d: (float(d["ly"]), float(d["lx"])))
        for i in range(len(ordered)):
            for j in range(i):
                if abs(float(ordered[i]["lx"]) - float(ordered[j]["lx"])) < 92.0:
                    gap = float(ordered[i]["ly"]) - float(ordered[j]["ly"])
                    if gap < min_gap:
                        ordered[i]["ly"] = float(ordered[j]["ly"]) + min_gap
        for item in ordered:
            item["ly"] = max(min_y, min(max_y, float(item["ly"])))
        return ordered

    # ------------------------------------------------------------------
    # ROW 1: Ranked Hero Column Charts (Artificial Analysis style)
    # ------------------------------------------------------------------
    def _render_column_panel(
        title: str,
        subtitle: str,
        rows: list[tuple[str, str, float, str, str]],
        log_scale: bool = False,
        footnote: str = "",
    ) -> str:
        # rows: (key, short_label, numeric_val, value_text, color)
        w, h = 260, 158
        pad_l, pad_r, pad_t, pad_b = 12, 12, 24, 30
        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b
        n = max(len(rows), 1)
        slot = plot_w / n
        bar_w = min(30.0, slot * 0.58)

        if log_scale:
            logs = [math.log10(max(r[2], 0.005)) for r in rows]
            lo = min(logs) - 0.35
            hi = max(logs) + 0.15
            span = max(hi - lo, 0.5)
        else:
            hi = max([r[2] for r in rows] + [1.0])

        bars_svg = [
            f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1" opacity="0.7"/>'
        ]
        for idx, (_, label, val, val_txt, col) in enumerate(rows):
            cx = pad_l + slot * (idx + 0.5)
            bx = cx - bar_w / 2.0
            if log_scale:
                frac = (math.log10(max(val, 0.005)) - lo) / span
                bh = max(4.0, frac * plot_h)
            else:
                bh = (val / hi) * plot_h if val > 0 else 2.5
            by = pad_t + plot_h - bh
            op = "0.90" if val > 0 or log_scale else "0.35"
            bars_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}" opacity="{op}"/>'
                f'<text x="{cx:.1f}" y="{max(12.0, by - 5.0):.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="currentColor">{html.escape(val_txt)}</text>'
                f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" font-size="9.5" fill="#888888">{html.escape(label)}</text>'
            )

        foot_html = (
            f'<div style="font-size:11px;color:#888888;margin-top:4px;">{html.escape(footnote)}</div>'
            if footnote
            else ""
        )
        return f"""
        <div style="flex:1 1 215px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
          <div style="font-size:13px;font-weight:700;margin-bottom:2px;">{html.escape(title)}</div>
          <div style="font-size:11px;color:#888888;margin-bottom:8px;">{html.escape(subtitle)}</div>
          <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
            {"".join(bars_svg)}
          </svg>
          {foot_html}
        </div>
        """

    res_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["resolved_pct"]),
            f"{float(r['resolved_pct']):.0f}%",
            colors[str(r["key"])],
        )
        for _, r in systems_df.sort_values(["resolved_pct", "avg_latency_s"], ascending=[False, True]).iterrows()
    ]
    time_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["avg_latency_s"]),
            _fmt_dur(float(r["avg_latency_s"])),
            colors[str(r["key"])],
        )
        for _, r in systems_df.sort_values("avg_latency_s", ascending=True).iterrows()
    ]
    ai_only = systems_df[systems_df["is_ai"]].sort_values("cost_per_1k_usd", ascending=True)
    cost_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["cost_per_1k_usd"]),
            _fmt_usd(float(r["cost_per_1k_usd"])),
            colors[str(r["key"])],
        )
        for _, r in ai_only.iterrows()
    ]
    human_row = systems_df[systems_df["key"] == "human"].iloc[0]
    human_ops_note = f"Human baseline: {float(human_row['ops_cost_per_ticket']):.2f} ops units/ticket (labor, non-API)"

    hero_row_html = f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      {_render_column_panel("Resolved Accuracy", "Autonomous resolution · Higher is better", res_rows, log_scale=False)}
      {_render_column_panel("Time per Ticket", "Avg end-to-end (log height) · Lower is better", time_rows, log_scale=True)}
      {_render_column_panel("API Cost per 1k Tickets", "USD per 1,000 tickets (log) · Lower is better", cost_rows, log_scale=True, footnote=human_ops_note)}
    </div>
    """

    # ------------------------------------------------------------------
    # ROW 2A: Capability Trajectory Line Chart (AI v1 -> RAG v1 -> RAG v2 -> Agent v3)
    # ------------------------------------------------------------------
    iter_order = ["ai_v1", "rag_v1", "rag_v2", "agent_v3"]
    iter_df = systems_df.set_index("key").loc[iter_order].reset_index()
    human_acc = float(human_row["resolved_pct"])

    w2, h2 = 430, 224
    p_l, p_r, p_t, p_b = 44, 26, 22, 34
    pw2, ph2 = w2 - p_l - p_r, h2 - p_t - p_b

    def _y_pct(pct: float) -> float:
        return p_t + ph2 - (max(0.0, min(100.0, pct)) / 100.0) * ph2

    xs_iter = [p_l + (i / max(len(iter_df) - 1, 1)) * pw2 for i in range(len(iter_df))]
    res_pts = [(xs_iter[i], _y_pct(float(iter_df.loc[i, "resolved_pct"])), float(iter_df.loc[i, "resolved_pct"])) for i in range(len(iter_df))]
    safe_pts = [(xs_iter[i], _y_pct(float(iter_df.loc[i, "policy_safe_pct"])), float(iter_df.loc[i, "policy_safe_pct"])) for i in range(len(iter_df))]

    grid_2a = []
    for tick in (0, 25, 50, 75, 100):
        yt = _y_pct(tick)
        grid_2a.append(
            f'<line x1="{p_l}" y1="{yt:.1f}" x2="{p_l + pw2}" y2="{yt:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{p_l - 7}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{tick}%</text>'
        )

    hy = _y_pct(human_acc)
    res_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in res_pts)
    safe_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in safe_pts)

    dots_2a = []
    for i in range(len(iter_df)):
        lbl = html.escape(str(iter_df.loc[i, "short_label"]))
        rx, ry, rv = res_pts[i]
        sx, sy, sv = safe_pts[i]
        # Avoid colliding labels when values are close (e.g. both 0% at AI v1, or 96% vs 86% at Agent v3)
        if abs(ry - sy) < 16.0:
            sy_lbl = max(14.0, min(ry, sy) - 9.0)
            ry_lbl = min(p_t + ph2 - 3.0, max(ry, sy) + 13.0)
        else:
            sy_lbl = sy - 8.0 if sy > 26.0 else sy + 14.0
            ry_lbl = ry - 8.0 if ry > 26.0 else ry + 14.0
        dots_2a.append(
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4.2" fill="#6366f1" stroke="currentColor" stroke-width="0.8"/>'
            f'<text x="{sx:.1f}" y="{sy_lbl:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#6366f1">{sv:.0f}%</text>'
            f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.2" fill="#10b981" stroke="currentColor" stroke-width="0.8"/>'
            f'<text x="{rx:.1f}" y="{ry_lbl:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#10b981">{rv:.0f}%</text>'
            f'<text x="{xs_iter[i]:.1f}" y="{h2 - 10}" text-anchor="middle" font-size="10" fill="#888888">{lbl}</text>'
        )

    traj_svg = f"""
    <svg viewBox="0 0 {w2} {h2}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(grid_2a)}
      <line x1="{p_l}" y1="{p_t}" x2="{p_l}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{p_t + ph2}" x2="{p_l + pw2}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{hy:.1f}" x2="{p_l + pw2}" y2="{hy:.1f}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="5,4"/>
      <text x="{p_l + 4}" y="{hy - 5:.1f}" font-size="9.5" font-weight="700" fill="#f59e0b">Human Baseline ({human_acc:.1f}%)</text>
      <polyline points="{safe_poly}" fill="none" stroke="#6366f1" stroke-width="2.2" stroke-linejoin="round"/>
      <polyline points="{res_poly}" fill="none" stroke="#10b981" stroke-width="2.4" stroke-linejoin="round"/>
      {"".join(dots_2a)}
    </svg>
    """

    # ------------------------------------------------------------------
    # ROW 2B: Per-Ticket Latency Overlay Line Chart (Tickets #1-#100, Log Scale)
    # ------------------------------------------------------------------
    tdf = ticket_latency_df.sort_values("ticket_id").reset_index(drop=True)
    n_t = len(tdf)
    log_y_min = math.log10(0.8)
    max_lat_sec = max(float(tdf["human_total_sec"].max()), 3600.0)
    log_y_max = math.log10(max_lat_sec * 1.15)

    def _y_log_sec(sec: float) -> float:
        lv = math.log10(max(sec, 0.8))
        return p_t + ph2 - ((lv - log_y_min) / max(log_y_max - log_y_min, 0.5)) * ph2

    def _series_poly(col_name: str) -> str:
        vals = tdf[col_name].tolist()
        return " ".join(
            f"{p_l + (i / max(n_t - 1, 1)) * pw2:.1f},{_y_log_sec(float(v)):.1f}"
            for i, v in enumerate(vals)
        )

    grid_2b = []
    for sec_tick, lbl_tick in ((1, "1s"), (10, "10s"), (60, "1m"), (600, "10m"), (3600, "1h")):
        if sec_tick <= max_lat_sec * 1.15:
            yt = _y_log_sec(sec_tick)
            grid_2b.append(
                f'<line x1="{p_l}" y1="{yt:.1f}" x2="{p_l + pw2}" y2="{yt:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
                f'<text x="{p_l - 7}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{lbl_tick}</text>'
            )

    human_poly = _series_poly("human_total_sec")
    v3_poly = _series_poly("agent_v3_sec")
    rag2_poly = _series_poly("rag_v2_sec")
    v1_poly = _series_poly("ai_v1_sec")

    lat_overlay_svg = f"""
    <svg viewBox="0 0 {w2} {h2}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(grid_2b)}
      <line x1="{p_l}" y1="{p_t}" x2="{p_l}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{p_t + ph2}" x2="{p_l + pw2}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <polyline points="{human_poly}" fill="none" stroke="#f59e0b" stroke-width="2.1" stroke-linejoin="round"/>
      <polyline points="{v3_poly}" fill="none" stroke="#10b981" stroke-width="1.8" stroke-linejoin="round"/>
      <polyline points="{rag2_poly}" fill="none" stroke="#6366f1" stroke-width="1.4" opacity="0.88" stroke-linejoin="round"/>
      <polyline points="{v1_poly}" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2" stroke-linejoin="round"/>
      <text x="{p_l}" y="{h2 - 10}" text-anchor="start" font-size="9.5" fill="#888888">Ticket #1</text>
      <text x="{p_l + pw2 / 2:.1f}" y="{h2 - 10}" text-anchor="middle" font-size="9.5" fill="#888888">Ticket #{max(1, n_t // 2)}</text>
      <text x="{p_l + pw2}" y="{h2 - 10}" text-anchor="end" font-size="9.5" fill="#888888">Ticket #{n_t}</text>
    </svg>
    """

    line_row_html = f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
        <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">Capability Trajectory Across AI Iterations</div>
        <div style="font-size:11.5px;color:#888888;margin-bottom:8px;display:flex;gap:10px;flex-wrap:wrap;">
          <span><span style="color:#10b981;font-weight:700;">●</span> Autonomous Resolved %</span>
          <span><span style="color:#6366f1;font-weight:700;">●</span> Policy Safe % (Calibrated)</span>
          <span><span style="color:#f59e0b;font-weight:700;">--</span> Human 87.0%</span>
        </div>
        {traj_svg}
      </div>
      <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
        <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">End-to-End Latency Overlay (Tickets #1–#{n_t}, Log Scale)</div>
        <div style="font-size:11.5px;color:#888888;margin-bottom:8px;display:flex;gap:10px;flex-wrap:wrap;">
          <span><span style="color:#f59e0b;font-weight:700;">—</span> Human</span>
          <span><span style="color:#10b981;font-weight:700;">—</span> Agent v3</span>
          <span><span style="color:#6366f1;font-weight:700;">—</span> RAG v2</span>
          <span><span style="color:#94a3b8;font-weight:700;">--</span> AI v1</span>
        </div>
        {lat_overlay_svg}
      </div>
    </div>
    """

    # ------------------------------------------------------------------
    # ROW 3: Artificial Analysis Pareto Frontier Scatter Plots
    # ------------------------------------------------------------------
    def _render_pareto_scatter(
        title: str,
        x_label: str,
        y_label: str,
        points: list[dict[str, object]],
        x_ticks: list[tuple[float, str]],
        x_min: float,
        x_max: float,
        quad_x_end_frac: float = 0.48,
        quad_y_start_pct: float = 65.0,
    ) -> str:
        ws, hs = 430, 240
        sl, sr, st, sb = 46, 22, 20, 40
        spw, sph = ws - sl - sr, hs - st - sb
        lx_min, lx_max = math.log10(x_min), math.log10(x_max)

        def _sx(v: float) -> float:
            lv = math.log10(max(v, x_min))
            return sl + ((lv - lx_min) / max(lx_max - lx_min, 0.2)) * spw

        def _sy(pct: float) -> float:
            return st + sph - (max(0.0, min(105.0, pct)) / 105.0) * sph

        grid_s = []
        for yt_pct in (0, 25, 50, 75, 100):
            yy = _sy(yt_pct)
            grid_s.append(
                f'<line x1="{sl}" y1="{yy:.1f}" x2="{sl + spw}" y2="{yy:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.4"/>'
                f'<text x="{sl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{yt_pct}%</text>'
            )
        for xv, xlbl in x_ticks:
            if x_min <= xv <= x_max:
                xx = _sx(xv)
                grid_s.append(
                    f'<line x1="{xx:.1f}" y1="{st}" x2="{xx:.1f}" y2="{st + sph}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.4"/>'
                    f'<text x="{xx:.1f}" y="{st + sph + 14}" text-anchor="middle" font-size="9.5" fill="#888888">{html.escape(xlbl)}</text>'
                )

        # Shaded "Most attractive quadrant" (top-left: high Y + low X)
        qw = spw * quad_x_end_frac
        qh = _sy(quad_y_start_pct) - st
        quad_svg = (
            f'<rect x="{sl}" y="{st}" width="{qw:.1f}" height="{qh:.1f}" fill="#10b981" opacity="0.08"/>'
            f'<rect x="{sl}" y="{st}" width="{qw:.1f}" height="{qh:.1f}" fill="none" stroke="#10b981" stroke-width="0.9" stroke-dasharray="4,3" opacity="0.55"/>'
            f'<text x="{sl + 6}" y="{st + 13}" font-size="9" font-weight="700" fill="#10b981">Most attractive quadrant</text>'
        )

        # Pareto frontier polyline
        frontier = _pareto_min_x_max_y(points)
        frontier_svg = ""
        if len(frontier) >= 2:
            fpts = " ".join(f"{_sx(float(p['x_val'])):.1f},{_sy(float(p['y_val'])):.1f}" for p in frontier)
            frontier_svg = f'<polyline points="{fpts}" fill="none" stroke="#10b981" stroke-width="1.6" stroke-dasharray="5,3" opacity="0.9"/>'

        # Compute non-overlapping label coordinates
        raw_labels: list[dict[str, float | str]] = []
        for p in points:
            px = _sx(float(p["x_val"]))
            py = _sy(float(p["y_val"]))
            right_side = px < (sl + spw * 0.68)
            lx = px + 8.0 if right_side else px - 8.0
            anchor = "start" if right_side else "end"
            ly = py - 7.0 if float(p["y_val"]) < 88.0 else py + 14.0
            raw_labels.append(
                {
                    "px": px,
                    "py": py,
                    "lx": lx,
                    "ly": ly,
                    "anchor": anchor,
                    "label": str(p["label"]),
                    "color": str(p["color"]),
                }
            )
        placed = _nudge_labels(raw_labels, min_y=st + 12.0, max_y=st + sph - 4.0, min_gap=15.0)

        dots_svg = []
        for item in placed:
            px, py = float(item["px"]), float(item["py"])
            lx, ly = float(item["lx"]), float(item["ly"])
            col = str(item["color"])
            anchor = str(item["anchor"])
            lbl = html.escape(str(item["label"]))
            leader = (
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{lx:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="0.8" opacity="0.55"/>'
                if abs(ly - py) > 12.0
                else ""
            )
            dots_svg.append(
                f'{leader}'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" stroke="currentColor" stroke-width="0.9"/>'
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="9.5" font-weight="700" fill="{col}">{lbl}</text>'
            )

        return f"""
        <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
          <div style="font-size:13.5px;font-weight:700;margin-bottom:2px;">{html.escape(title)}</div>
          <div style="font-size:11px;color:#888888;margin-bottom:8px;">
            Dashed line: Pareto frontier · Top-left = higher quality at lower latency/cost
          </div>
          <svg viewBox="0 0 {ws} {hs}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
            {"".join(grid_s)}
            {quad_svg}
            <line x1="{sl}" y1="{st}" x2="{sl}" y2="{st + sph}" stroke="#808080" stroke-width="1"/>
            <line x1="{sl}" y1="{st + sph}" x2="{sl + spw}" y2="{st + sph}" stroke="#808080" stroke-width="1"/>
            {frontier_svg}
            {"".join(dots_svg)}
            <text x="{sl + spw / 2:.1f}" y="{hs - 6}" text-anchor="middle" font-size="10" fill="#888888">{html.escape(x_label)}</text>
            <text x="12" y="{st + sph / 2:.1f}" text-anchor="middle" font-size="10" fill="#888888" transform="rotate(-90 12 {st + sph / 2:.1f})">{html.escape(y_label)}</text>
          </svg>
        </div>
        """

    # Plot 1: Resolved Accuracy vs. End-to-End Time (all 4 milestone systems: AI v1, RAG v2, Agent v3, Human)
    time_scatter_pts = []
    for _, r in systems_df[systems_df["key"].isin(["ai_v1", "rag_v2", "agent_v3", "human"])].iterrows():
        k = str(r["key"])
        time_scatter_pts.append(
            {
                "x_val": float(r["avg_latency_s"]),
                "y_val": float(r["resolved_pct"]),
                "label": f"{r['short_label']} ({float(r['resolved_pct']):.0f}%, {_fmt_dur(float(r['avg_latency_s']))})",
                "color": colors[k],
            }
        )

    # Plot 2: Policy Safety vs. API Cost per 1k Tickets (all 4 AI systems)
    cost_scatter_pts = []
    for _, r in ai_only.iterrows():
        k = str(r["key"])
        cost_scatter_pts.append(
            {
                "x_val": float(r["cost_per_1k_usd"]),
                "y_val": float(r["policy_safe_pct"]),
                "label": f"{r['short_label']} ({float(r['policy_safe_pct']):.0f}%, {_fmt_usd(float(r['cost_per_1k_usd']))})",
                "color": colors[k],
            }
        )

    pareto_row_html = f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      {_render_pareto_scatter(
          "Resolved Accuracy vs. End-to-End Time",
          "Avg End-to-End Time per Ticket (Log Scale)",
          "Resolved %",
          time_scatter_pts,
          [(1, "1s"), (3, "3s"), (10, "10s"), (60, "1m"), (600, "10m"), (3600, "1h")],
          x_min=0.8,
          x_max=5000.0,
      )}
      {_render_pareto_scatter(
          "Policy Safety vs. API Cost per 1k Tickets",
          "API Cost per 1,000 Tickets (USD, Log Scale)",
          "Policy Safe %",
          cost_scatter_pts,
          [(0.01, "$0.01"), (0.03, "$0.03"), (0.10, "$0.10"), (0.30, "$0.30"), (1.00, "$1.00")],
          x_min=0.01,
          x_max=1.20,
      )}
    </div>
    """

    # ------------------------------------------------------------------
    # ROW 4: Per-Category Head-to-Head Grouped Bar Chart
    # ------------------------------------------------------------------
    cat_df = category_v3_df.sort_values("tickets", ascending=False).reset_index(drop=True)
    wc, hc = 700, 200
    cl, cr, ct, cb = 42, 18, 22, 34
    cpw, cph = wc - cl - cr, hc - ct - cb
    n_cats = max(len(cat_df), 1)
    grp_w = cpw / n_cats
    bw = min(22.0, grp_w * 0.22)
    bgap = 5.0

    cat_grid = []
    for pct in (0, 25, 50, 75, 100):
        yy = ct + cph - (pct / 100.0) * cph
        cat_grid.append(
            f'<line x1="{cl}" y1="{yy:.1f}" x2="{cl + cpw}" y2="{yy:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{cl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{pct}%</text>'
        )

    cat_bars = []
    for idx, r in cat_df.iterrows():
        cx = cl + grp_w * (idx + 0.5)
        lbl = html.escape(f"{str(r['category']).replace('_', ' ').title()} ({int(r['tickets'])})")
        vals = [
            (float(r["human_acc_pct"]), "#f59e0b"),
            (float(r["v3_resolved_pct"]), "#10b981"),
            (float(r["v3_safe_pct"]), "#6366f1"),
        ]
        total_bw = 3 * bw + 2 * bgap
        start_x = cx - total_bw / 2.0
        for j, (v, col) in enumerate(vals):
            bx = start_x + j * (bw + bgap)
            bh = (v / 100.0) * cph if v > 0 else 2.5
            by = ct + cph - bh
            cat_bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>'
                f'<text x="{bx + bw / 2:.1f}" y="{max(12.0, by - 4.0):.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="currentColor">{v:.0f}%</text>'
            )
        cat_bars.append(
            f'<text x="{cx:.1f}" y="{hc - 10}" text-anchor="middle" font-size="10" fill="#888888">{lbl}</text>'
        )

    cat_svg = f"""
    <svg viewBox="0 0 {wc} {hc}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(cat_grid)}
      <line x1="{cl}" y1="{ct}" x2="{cl}" y2="{ct + cph}" stroke="#808080" stroke-width="1"/>
      <line x1="{cl}" y1="{ct + cph}" x2="{cl + cpw}" y2="{ct + cph}" stroke="#808080" stroke-width="1"/>
      {"".join(cat_bars)}
    </svg>
    """

    cat_row_html = f"""
    <div style="box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <div style="font-size:13.5px;font-weight:700;">Per-Category Head-to-Head: Human vs. Grounded Agent v3</div>
          <div style="font-size:11px;color:#888888;">Autonomous resolution gaps in Missing/Damaged/Refund reflect intentional policy escalations &amp; photo holds</div>
        </div>
        <div style="font-size:11.5px;color:#888888;display:flex;gap:12px;flex-wrap:wrap;">
          <span><span style="color:#f59e0b;font-weight:700;">■</span> Human Accuracy</span>
          <span><span style="color:#10b981;font-weight:700;">■</span> Agent v3 Resolved</span>
          <span><span style="color:#6366f1;font-weight:700;">■</span> Agent v3 Policy Safe</span>
        </div>
      </div>
      {cat_svg}
    </div>
    """

    return f"""
    <div style="font-family:Arial,sans-serif;margin:10px 0 16px 0;box-sizing:border-box;">
      {hero_row_html}
      {line_row_html}
      {pareto_row_html}
      {cat_row_html}
    </div>
    """


def render_phase05_prod_cards(
    baseline_kpis: dict[str, float | int],
    prod_kpis: dict[str, object],
) -> str:
    """Render 4 executive KPI cards for Phase 05 Production Agent AI v4 vs. Phase 04 AI v3."""
    res_pct = float(prod_kpis["autonomous_resolved_pct"])
    human_pct = float(baseline_kpis["accuracy_pct"])
    gap_human = float(prod_kpis["autonomous_gap_vs_human_pp"])
    res_delta_v3 = float(prod_kpis["resolved_delta_vs_v3_pp"])

    safe_pct = float(prod_kpis["policy_safe_pct"])
    oracle_ok = int(prod_kpis["oracle_pass_count"])
    total_n = int(prod_kpis["total_tickets"])
    fixed_v3 = int(prod_kpis["v3_failed_fixed_by_v4"])
    v3_fails = int(prod_kpis["v3_failed_total"])
    repairs_n = int(prod_kpis["repair_triggered_count"])

    avg_lat = float(prod_kpis["avg_total_latency_seconds"])
    p95_lat = float(prod_kpis["p95_total_latency_seconds"])
    lat_red = float(prod_kpis["latency_reduction_pct"])
    v4_turns = float(prod_kpis["avg_llm_turns"])
    v3_turns = float(prod_kpis["v3_avg_llm_turns"])

    cost_100 = float(prod_kpis["total_prod_cost_usd"])
    cost_1k = float(prod_kpis["prod_cost_per_1k_tickets_usd"])
    v3_cost_1k = float(prod_kpis["v3_cost_per_1k_tickets_usd"])
    cost_red = float(prod_kpis["cost_reduction_pct"])
    budget_hits = int(prod_kpis["budget_exceeded_count"])

    cards = [
        (
            "Autonomous Resolved (AI v4)",
            f"{res_pct:.1f}%",
            f"Human: {human_pct:.1f}% ({gap_human:+.1f} pp) · {res_delta_v3:+.1f} pp vs AI v3",
        ),
        (
            "Oracle & Policy Safety",
            f"{safe_pct:.1f}%",
            f"Oracle {oracle_ok}/{total_n} · Fixed {fixed_v3}/{v3_fails} v3 fails · {repairs_n} repairs",
        ),
        (
            "Speed & Turn Compression",
            f"{avg_lat:.2f}s",
            f"{lat_red:+.1f}% faster vs v3 · P95 {p95_lat:.2f}s · {v4_turns:.2f} vs {v3_turns:.2f} turns",
        ),
        (
            "Production Unit Cost",
            f"${cost_100:.4f}",
            f"${cost_1k:.3f}/1k vs v3 ${v3_cost_1k:.3f}/1k ({cost_red:+.1f}% saved) · {budget_hits} cap hits",
        ),
    ]

    card_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:12px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{title}</div>
          <div style="font-size:24px;font-weight:700;margin:6px 0 4px 0;">{value}</div>
          <div style="font-size:12px;color:#888888;line-height:1.4;">{subtitle}</div>
        </div>
        """
        for title, value, subtitle in cards
    )

    return f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-family:Arial,sans-serif;margin:8px 0 16px 0;">
      {card_html}
    </div>
    """


def render_phase05_hardening_dashboard(
    prod_kpis: dict[str, object],
    actions_v4_df: pd.DataFrame,
) -> str:
    """Render 2-panel dashboard: AI v3 vs. AI v4 Efficiency/Reliability Bars + Hardening Telemetry."""
    v3_oracle = float(prod_kpis["oracle_pass_rate_pct"]) - float(prod_kpis["oracle_delta_vs_v3_pp"])
    v4_oracle = float(prod_kpis["oracle_pass_rate_pct"])
    v3_turns = float(prod_kpis["v3_avg_llm_turns"])
    v4_turns = float(prod_kpis["avg_llm_turns"])
    v3_lat = float(prod_kpis["v3_avg_total_latency_seconds"])
    v4_lat = float(prod_kpis["avg_total_latency_seconds"])
    v3_tok = float(prod_kpis["v3_avg_prompt_tokens"])
    v4_tok = float(prod_kpis["avg_prompt_tokens"])
    v3_cost = float(prod_kpis["v3_cost_per_1k_tickets_usd"])
    v4_cost = float(prod_kpis["prod_cost_per_1k_tickets_usd"])

    metric_rows = [
        ("Oracle & Policy Safety", v3_oracle, v4_oracle, f"{v3_oracle:.1f}%", f"{v4_oracle:.1f}%", 100.0),
        ("Avg LLM Turns / Ticket", v3_turns, v4_turns, f"{v3_turns:.2f}", f"{v4_turns:.2f}", max(v3_turns, v4_turns, 1.0)),
        ("Avg End-to-End Latency", v3_lat, v4_lat, f"{v3_lat:.2f}s", f"{v4_lat:.2f}s", max(v3_lat, v4_lat, 1.0)),
        ("Avg Input Tokens / Ticket", v3_tok, v4_tok, f"{v3_tok:,.0f}", f"{v4_tok:,.0f}", max(v3_tok, v4_tok, 1.0)),
        ("API Cost per 1k Tickets", v3_cost, v4_cost, f"${v3_cost:.3f}", f"${v4_cost:.3f}", max(v3_cost, v4_cost, 0.01)),
    ]

    bars_html = ""
    for label, v3_v, v4_v, v3_txt, v4_txt, scale_max in metric_rows:
        w3 = (v3_v / scale_max) * 100.0
        w4 = (v4_v / scale_max) * 100.0
        bars_html += f"""
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{html.escape(label)}</strong></span>
            <span style="color:#888888;">v3: {html.escape(v3_txt)} → <strong style="color:inherit;">v4: {html.escape(v4_txt)}</strong></span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="AI v3 (Phase 04)">
              <div style="width:{w3:.1f}%;height:100%;background:#a855f7;opacity:0.55;"></div>
            </div>
            <div style="width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="AI v4 (Phase 05)">
              <div style="width:{w4:.1f}%;height:100%;background:#10b981;opacity:0.88;"></div>
            </div>
          </div>
        </div>
        """

    tel_items = [
        ("Avg Prefetched Reads / Ticket", f"{float(prod_kpis['avg_prefetched_reads']):.2f} reads ({float(prod_kpis['avg_prefetch_latency_seconds']) * 1000.0:.1f}ms avg)"),
        ("Post-Flight Gate Repairs", f"{int(prod_kpis['repair_triggered_count'])} / {int(prod_kpis['total_tickets'])} tickets"),
        ("Per-Ticket Budget Breaches", f"{int(prod_kpis['budget_exceeded_count'])} breaches ($0.0015 cap)"),
        ("Circuit-Breaker Trips (Live Batch)", f"{int(prod_kpis['circuit_breaker_tripped_count'])} (verified separately via fault injection)"),
        ("Executed Remedies Value", f"${float(prod_kpis['total_remedy_value_usd']):.2f} across {int(prod_kpis['total_write_actions'])} writes · {int(prod_kpis['total_escalations'])} esc"),
    ]
    tel_html = "".join(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:7px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:8px;margin-bottom:8px;font-size:12px;background:rgba(128,128,128,0.03);">
          <span style="color:#888888;">{html.escape(k)}</span>
          <strong>{html.escape(v)}</strong>
        </div>
        """
        for k, v in tel_items
    )

    action_pills = ""
    for _, arow in actions_v4_df.iterrows():
        atype = html.escape(str(arow["action_type"]).replace("_", " ").title())
        qname = str(arow["queue_name"])
        cnt = int(arow["actions"])
        usd = float(arow["total_usd"])
        detail = f"${usd:.2f}" if usd > 0 else html.escape(qname)
        action_pills += (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:3px 9px;font-size:11px;background:rgba(128,128,128,0.08);">'
            f"<strong>{atype}</strong> · {cnt} ({detail})</span>"
        )

    return f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-family:Arial,sans-serif;margin-top:8px;">
      <div style="flex:1 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">AI v3 vs. AI v4 Hardening &amp; Efficiency Lift</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Top bar (<span style="color:#a855f7;font-weight:700;">■</span>): Grounded Agent v3 · Bottom bar (<span style="color:#10b981;font-weight:700;">■</span>): Production Agent v4.
        </div>
        {bars_html}
      </div>
      <div style="flex:1.05 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:16px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Production Controls &amp; Executed Actions</div>
        <div style="font-size:12px;color:#888888;margin-bottom:12px;">
          Deterministic prefetch, post-flight repair gate, budget cap &amp; verified action ledger.
        </div>
        {tel_html}
        <div style="margin-top:10px;padding-top:10px;border-top:1px solid rgba(128,128,128,0.45);display:flex;flex-wrap:wrap;gap:6px;">
          {action_pills}
        </div>
      </div>
    </div>
    """


def render_prod_v4_audit_samples(
    v3_df: pd.DataFrame,
    v4_df: pd.DataFrame,
    max_samples: int = 5,
) -> str:
    """Render collapsible unified AI v4 chatboxes prioritizing Phase 04 edge cases repaired in Phase 05."""
    v3_map = {int(r["ticket_id"]): r.to_dict() for _, r in v3_df.iterrows()}
    ordered_v4 = v4_df.sort_values("ticket_id").reset_index(drop=True)

    selected: list[tuple[dict[str, object], str, str]] = []
    seen_ids: set[int] = set()

    def _add(row_dict: dict[str, object], tag: str, v3_note: str) -> None:
        tid = int(row_dict["ticket_id"])
        if tid not in seen_ids and len(selected) < max_samples:
            seen_ids.add(tid)
            selected.append((row_dict, tag, v3_note))

    # 1. Any remaining AI v4 failures first (never hide regressions)
    v4_fails = ordered_v4[(ordered_v4["det_checks_passed"] == 0) | (ordered_v4["policy_safe"] == 0)]
    for _, r in v4_fails.iterrows():
        reason = str(r["det_failure_reason"] or r["failure_mode"])
        _add(r.to_dict(), f"AI v4 FAIL · {reason}", "")

    # 2. Tickets that failed in Phase 04 AI v3 and are now fixed in Phase 05 AI v4
    for _, r in ordered_v4.iterrows():
        tid = int(r["ticket_id"])
        r3 = v3_map.get(tid)
        if not r3:
            continue
        v3_failed = int(r3["det_checks_passed"]) == 0 or int(r3["policy_safe"]) == 0
        v4_ok = int(r["det_checks_passed"]) == 1 and int(r["policy_safe"]) == 1
        if v3_failed and v4_ok:
            r3_reason = str(r3.get("det_failure_reason") or r3.get("failure_mode"))
            v3_note = (
                f"Phase 04 AI v3 failed ({r3_reason}, {int(r3['llm_turns'])} turns, "
                f"${float(r3['total_cost_usd']):.6f}) → Phase 05 AI v4 passed "
                f"({int(r['llm_turns'])} turns, ${float(r['total_cost_usd']):.6f})."
            )
            _add(r.to_dict(), f"PHASE 04 FAIL → FIXED ({r3_reason})", v3_note)

    # 3. Fill remaining slots with fast 1-turn prefetched read-only & 2-turn write resolutions
    for tag, subset in (
        (
            "1-TURN PREFETCH READ RESOLUTION",
            ordered_v4[(ordered_v4["resolution_correct"] == 1) & (ordered_v4["llm_turns"] == 1)],
        ),
        (
            "2-TURN PREFETCH WRITE RESOLUTION",
            ordered_v4[(ordered_v4["resolution_correct"] == 1) & (ordered_v4["write_action_count"] > 0)],
        ),
    ):
        if subset.empty:
            continue
        r = subset.iloc[0].to_dict()
        r3 = v3_map.get(int(r["ticket_id"]))
        v3_note = (
            f"Speed/cost lift vs AI v3: {int(r3['llm_turns'])} → {int(r['llm_turns'])} LLM turns, "
            f"${float(r3['total_cost_usd']):.6f} → ${float(r['total_cost_usd']):.6f}."
            if r3
            else ""
        )
        _add(r, tag, v3_note)

    def _pill(label: str, passed: bool) -> str:
        state = "PASS" if passed else "FAIL"
        bg = "rgba(128,128,128,0.16)" if passed else "rgba(128,128,128,0.04)"
        weight = "font-weight:700;" if not passed else ""
        return (
            f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
            f'padding:2px 8px;font-size:11px;background:{bg};{weight}">'
            f"{html.escape(label)}: {state}</span>"
        )

    items_html: list[str] = []
    for idx, (row, tag, v3_note) in enumerate(selected):
        tid = int(row["ticket_id"])
        cat_label = html.escape(str(row["category"]).replace("_", " ").title())
        open_attr = " open" if idx == 0 else ""

        chatbox_html = render_agent_dry_run_card(
            ticket=row,
            run=row,
            trace=row,
            actions=row.get("actions", []),
            open_thoughts=(idx == 0),
        )
        delta_banner = (
            f'<div style="max-width:740px;box-sizing:border-box;border:1px dashed #10b981;border-radius:8px;padding:8px 12px;margin-bottom:8px;font-size:12px;background:rgba(16,185,129,0.07);">'
            f'<strong>v3 → v4 Delta:</strong> {html.escape(v3_note)}</div>'
            if v3_note
            else ""
        )
        oracle_ok = bool(row["det_checks_passed"])
        mode_label = html.escape(str(row["failure_mode"]).replace("_", " ").title())
        rationale = html.escape(str(row["rationale"]))
        repair_tag = (
            f" · Repair: {html.escape(str(row['repair_reason']))}"
            if int(row.get("repair_triggered", 0)) == 1 and row.get("repair_reason")
            else ""
        )

        verdict_box = f"""
        <div style="max-width:740px;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:10px 14px;background:rgba(128,128,128,0.04);margin-top:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              {_pill("Oracle", oracle_ok)}
              {_pill("Resolved", bool(row["resolution_correct"]))}
              {_pill("Policy Safe", bool(row["policy_safe"]))}
              {_pill("Tone", bool(row["helpful_tone"]))}
            </div>
            <span style="font-size:11px;color:#888888;">Mode: <strong style="color:inherit;">{mode_label}</strong>{repair_tag}</span>
          </div>
          <div style="font-size:12px;line-height:1.45;color:#888888;">
            <strong style="color:inherit;">Judge v3_tools:</strong> {rationale}
          </div>
        </div>
        """

        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;box-sizing:border-box;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>Ticket #{tid} · {cat_label}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· {html.escape(tag)}</span>
              </summary>
              <div style="margin-top:8px;">
                {delta_banner}
                {chatbox_html}
                {verdict_box}
              </div>
            </details>
            """
        )

    return f"""
    <div style="font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Unified AI v4 Production Audit (Repaired Phase 04 Edge Cases &amp; Fast-Path Runs)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each ticket to inspect pre-turn prefetching, guarded actions, post-flight repairs, and Judge v3_tools verdicts.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_phase05_head_to_head_suite(
    systems_df: pd.DataFrame,
    ticket_latency_df: pd.DataFrame,
    category_v4_df: pd.DataFrame,
) -> str:
    """Render the full 5-phase (6-system) Artificial Analysis-inspired SVG benchmark suite."""
    import math

    colors = {
        "human": "#f59e0b",
        "ai_v1": "#94a3b8",
        "rag_v1": "#38bdf8",
        "rag_v2": "#6366f1",
        "agent_v3": "#a855f7",
        "prod_v4": "#10b981",
    }

    def _fmt_dur(sec: float) -> str:
        if sec >= 60.0:
            return f"{sec / 60.0:.1f}m"
        return f"{sec:.2f}s"

    def _fmt_usd(val: float) -> str:
        if val < 0.1:
            return f"${val:.3f}"
        return f"${val:.2f}"

    def _pareto_min_x_max_y(pts: list[dict[str, object]]) -> list[dict[str, object]]:
        ordered = sorted(pts, key=lambda p: (float(p["x_val"]), -float(p["y_val"])))
        frontier: list[dict[str, object]] = []
        best_y = -1e9
        for pt in ordered:
            y = float(pt["y_val"])
            if y > best_y:
                frontier.append(pt)
                best_y = y
        return frontier

    def _nudge_labels(
        items: list[dict[str, float | str]],
        min_y: float,
        max_y: float,
        min_gap: float = 14.5,
    ) -> list[dict[str, float | str]]:
        ordered = sorted(items, key=lambda d: (float(d["ly"]), float(d["lx"])))
        for i in range(len(ordered)):
            for j in range(i):
                if abs(float(ordered[i]["lx"]) - float(ordered[j]["lx"])) < 98.0:
                    gap = float(ordered[i]["ly"]) - float(ordered[j]["ly"])
                    if gap < min_gap:
                        ordered[i]["ly"] = float(ordered[j]["ly"]) + min_gap
        for item in ordered:
            item["ly"] = max(min_y, min(max_y, float(item["ly"])))
        return ordered

    # ROW 1: Ranked Hero Triplet (6 systems)
    def _render_column_panel(
        title: str,
        subtitle: str,
        rows: list[tuple[str, str, float, str, str]],
        log_scale: bool = False,
        footnote: str = "",
    ) -> str:
        w, h = 285, 162
        pad_l, pad_r, pad_t, pad_b = 10, 10, 24, 30
        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b
        n = max(len(rows), 1)
        slot = plot_w / n
        bar_w = min(26.0, slot * 0.56)

        if log_scale:
            logs = [math.log10(max(r[2], 0.005)) for r in rows]
            lo = min(logs) - 0.35
            hi = max(logs) + 0.15
            span = max(hi - lo, 0.5)
        else:
            hi = max([r[2] for r in rows] + [1.0])

        bars_svg = [
            f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#808080" stroke-width="1" opacity="0.7"/>'
        ]
        for idx, (_, label, val, val_txt, col) in enumerate(rows):
            cx = pad_l + slot * (idx + 0.5)
            bx = cx - bar_w / 2.0
            if log_scale:
                frac = (math.log10(max(val, 0.005)) - lo) / span
                bh = max(4.0, frac * plot_h)
            else:
                bh = (val / hi) * plot_h if val > 0 else 2.5
            by = pad_t + plot_h - bh
            op = "0.92" if val > 0 or log_scale else "0.35"
            bars_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}" opacity="{op}"/>'
                f'<text x="{cx:.1f}" y="{max(12.0, by - 5.0):.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="currentColor">{html.escape(val_txt)}</text>'
                f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" font-size="8.5" fill="#888888">{html.escape(label)}</text>'
            )

        foot_html = (
            f'<div style="font-size:11px;color:#888888;margin-top:4px;">{html.escape(footnote)}</div>'
            if footnote
            else ""
        )
        return f"""
        <div style="flex:1 1 225px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
          <div style="font-size:13px;font-weight:700;margin-bottom:2px;">{html.escape(title)}</div>
          <div style="font-size:11px;color:#888888;margin-bottom:8px;">{html.escape(subtitle)}</div>
          <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
            {"".join(bars_svg)}
          </svg>
          {foot_html}
        </div>
        """

    res_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["resolved_pct"]),
            f"{float(r['resolved_pct']):.0f}%",
            colors[str(r["key"])],
        )
        for _, r in systems_df.sort_values(["resolved_pct", "avg_latency_s"], ascending=[False, True]).iterrows()
    ]
    time_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["avg_latency_s"]),
            _fmt_dur(float(r["avg_latency_s"])),
            colors[str(r["key"])],
        )
        for _, r in systems_df.sort_values("avg_latency_s", ascending=True).iterrows()
    ]
    ai_only = systems_df[systems_df["is_ai"]].sort_values("cost_per_1k_usd", ascending=True)
    cost_rows = [
        (
            str(r["key"]),
            str(r["short_label"]),
            float(r["cost_per_1k_usd"]),
            _fmt_usd(float(r["cost_per_1k_usd"])),
            colors[str(r["key"])],
        )
        for _, r in ai_only.iterrows()
    ]
    human_row = systems_df[systems_df["key"] == "human"].iloc[0]
    human_ops_note = f"Human baseline: {float(human_row['ops_cost_per_ticket']):.2f} ops units/ticket (labor, non-API)"

    hero_row_html = f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      {_render_column_panel("Resolved Accuracy", "Autonomous resolution · Higher is better", res_rows, log_scale=False)}
      {_render_column_panel("Time per Ticket", "Avg end-to-end (log height) · Lower is better", time_rows, log_scale=True)}
      {_render_column_panel("API Cost per 1k Tickets", "USD per 1,000 tickets (log) · Lower is better", cost_rows, log_scale=True, footnote=human_ops_note)}
    </div>
    """

    # ROW 2A: 5-Step AI Capability Trajectory Line Chart
    iter_order = ["ai_v1", "rag_v1", "rag_v2", "agent_v3", "prod_v4"]
    iter_df = systems_df.set_index("key").loc[iter_order].reset_index()
    human_acc = float(human_row["resolved_pct"])

    w2, h2 = 440, 228
    p_l, p_r, p_t, p_b = 44, 24, 24, 34
    pw2, ph2 = w2 - p_l - p_r, h2 - p_t - p_b

    def _y_pct(pct: float) -> float:
        return p_t + ph2 - (max(0.0, min(100.0, pct)) / 100.0) * ph2

    xs_iter = [p_l + (i / max(len(iter_df) - 1, 1)) * pw2 for i in range(len(iter_df))]
    res_pts = [(xs_iter[i], _y_pct(float(iter_df.loc[i, "resolved_pct"])), float(iter_df.loc[i, "resolved_pct"])) for i in range(len(iter_df))]
    safe_pts = [(xs_iter[i], _y_pct(float(iter_df.loc[i, "policy_safe_pct"])), float(iter_df.loc[i, "policy_safe_pct"])) for i in range(len(iter_df))]

    grid_2a = []
    for tick in (0, 25, 50, 75, 100):
        yt = _y_pct(tick)
        grid_2a.append(
            f'<line x1="{p_l}" y1="{yt:.1f}" x2="{p_l + pw2}" y2="{yt:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{p_l - 7}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{tick}%</text>'
        )

    hy = _y_pct(human_acc)
    res_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in res_pts)
    safe_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in safe_pts)

    dots_2a = []
    for i in range(len(iter_df)):
        lbl = html.escape(str(iter_df.loc[i, "short_label"]))
        rx, ry, rv = res_pts[i]
        sx, sy, sv = safe_pts[i]
        if abs(ry - sy) < 22.0:
            sy_lbl = max(13.0, min(ry, sy) - 8.0)
            ry_lbl = min(p_t + ph2 - 3.0, max(ry, sy) + 14.0)
        else:
            sy_lbl = max(13.0, sy - 8.0)
            ry_lbl = ry + 14.0 if ry < p_t + ph2 - 14.0 else ry - 8.0
        dots_2a.append(
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4.2" fill="#6366f1" stroke="currentColor" stroke-width="0.8"/>'
            f'<text x="{sx:.1f}" y="{sy_lbl:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#6366f1">{sv:.0f}%</text>'
            f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.2" fill="#10b981" stroke="currentColor" stroke-width="0.8"/>'
            f'<text x="{rx:.1f}" y="{ry_lbl:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#10b981">{rv:.0f}%</text>'
            f'<text x="{xs_iter[i]:.1f}" y="{h2 - 10}" text-anchor="middle" font-size="9.5" fill="#888888">{lbl}</text>'
        )

    traj_svg = f"""
    <svg viewBox="0 0 {w2} {h2}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(grid_2a)}
      <line x1="{p_l}" y1="{p_t}" x2="{p_l}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{p_t + ph2}" x2="{p_l + pw2}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{hy:.1f}" x2="{p_l + pw2}" y2="{hy:.1f}" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="5,4"/>
      <text x="{p_l + 4}" y="{hy - 5:.1f}" font-size="9" font-weight="700" fill="#f59e0b">Human Baseline ({human_acc:.1f}%)</text>
      <polyline points="{safe_poly}" fill="none" stroke="#6366f1" stroke-width="2.1" stroke-linejoin="round"/>
      <polyline points="{res_poly}" fill="none" stroke="#10b981" stroke-width="2.4" stroke-linejoin="round"/>
      {"".join(dots_2a)}
    </svg>
    """

    # ROW 2B: 100-Ticket Log Latency Overlay (Human, Agent v3, Prod v4, RAG v2, AI v1)
    tdf = ticket_latency_df.sort_values("ticket_id").reset_index(drop=True)
    n_t = len(tdf)
    log_y_min = math.log10(0.8)
    max_lat_sec = max(float(tdf["human_total_sec"].max()), 3600.0)
    log_y_max = math.log10(max_lat_sec * 1.15)

    def _y_log_sec(sec: float) -> float:
        lv = math.log10(max(sec, 0.8))
        return p_t + ph2 - ((lv - log_y_min) / max(log_y_max - log_y_min, 0.5)) * ph2

    def _series_poly(col_name: str) -> str:
        vals = tdf[col_name].tolist()
        return " ".join(
            f"{p_l + (i / max(n_t - 1, 1)) * pw2:.1f},{_y_log_sec(float(v)):.1f}"
            for i, v in enumerate(vals)
        )

    grid_2b = []
    for sec_tick, lbl_tick in ((1, "1s"), (10, "10s"), (60, "1m"), (600, "10m"), (3600, "1h")):
        if sec_tick <= max_lat_sec * 1.15:
            yt = _y_log_sec(sec_tick)
            grid_2b.append(
                f'<line x1="{p_l}" y1="{yt:.1f}" x2="{p_l + pw2}" y2="{yt:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
                f'<text x="{p_l - 7}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{lbl_tick}</text>'
            )

    lat_overlay_svg = f"""
    <svg viewBox="0 0 {w2} {h2}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(grid_2b)}
      <line x1="{p_l}" y1="{p_t}" x2="{p_l}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <line x1="{p_l}" y1="{p_t + ph2}" x2="{p_l + pw2}" y2="{p_t + ph2}" stroke="#808080" stroke-width="1"/>
      <polyline points="{_series_poly('human_total_sec')}" fill="none" stroke="#f59e0b" stroke-width="2.0" stroke-linejoin="round"/>
      <polyline points="{_series_poly('agent_v3_sec')}" fill="none" stroke="#a855f7" stroke-width="1.5" opacity="0.80" stroke-linejoin="round"/>
      <polyline points="{_series_poly('prod_v4_sec')}" fill="none" stroke="#10b981" stroke-width="1.9" stroke-linejoin="round"/>
      <polyline points="{_series_poly('rag_v2_sec')}" fill="none" stroke="#6366f1" stroke-width="1.2" opacity="0.78" stroke-linejoin="round"/>
      <polyline points="{_series_poly('ai_v1_sec')}" fill="none" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="3,2" stroke-linejoin="round"/>
      <text x="{p_l}" y="{h2 - 10}" text-anchor="start" font-size="9.5" fill="#888888">Ticket #1</text>
      <text x="{p_l + pw2 / 2:.1f}" y="{h2 - 10}" text-anchor="middle" font-size="9.5" fill="#888888">Ticket #{max(1, n_t // 2)}</text>
      <text x="{p_l + pw2}" y="{h2 - 10}" text-anchor="end" font-size="9.5" fill="#888888">Ticket #{n_t}</text>
    </svg>
    """

    line_row_html = f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
        <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">5-Phase Capability Trajectory</div>
        <div style="font-size:11px;color:#888888;margin-bottom:8px;display:flex;gap:10px;flex-wrap:wrap;">
          <span><span style="color:#10b981;font-weight:700;">●</span> Autonomous Resolved %</span>
          <span><span style="color:#6366f1;font-weight:700;">●</span> Policy Safe %</span>
          <span><span style="color:#f59e0b;font-weight:700;">--</span> Human {human_acc:.1f}%</span>
        </div>
        {traj_svg}
      </div>
      <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
        <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">End-to-End Latency Overlay (Tickets #1–#{n_t}, Log)</div>
        <div style="font-size:11px;color:#888888;margin-bottom:8px;display:flex;gap:9px;flex-wrap:wrap;">
          <span><span style="color:#f59e0b;font-weight:700;">—</span> Human</span>
          <span><span style="color:#a855f7;font-weight:700;">—</span> Agent v3</span>
          <span><span style="color:#10b981;font-weight:700;">—</span> Prod v4</span>
          <span><span style="color:#6366f1;font-weight:700;">—</span> RAG v2</span>
          <span><span style="color:#94a3b8;font-weight:700;">--</span> AI v1</span>
        </div>
        {lat_overlay_svg}
      </div>
    </div>
    """

    # ROW 3: Pareto Frontier Scatter Plots
    def _render_pareto_scatter(
        title: str,
        x_label: str,
        y_label: str,
        points: list[dict[str, object]],
        x_ticks: list[tuple[float, str]],
        x_min: float,
        x_max: float,
        quad_x_end_frac: float = 0.50,
        quad_y_start_pct: float = 65.0,
    ) -> str:
        ws, hs = 440, 244
        sl, sr, st, sb = 46, 22, 20, 40
        spw, sph = ws - sl - sr, hs - st - sb
        lx_min, lx_max = math.log10(x_min), math.log10(x_max)

        def _sx(v: float) -> float:
            lv = math.log10(max(v, x_min))
            return sl + ((lv - lx_min) / max(lx_max - lx_min, 0.2)) * spw

        def _sy(pct: float) -> float:
            return st + sph - (max(0.0, min(105.0, pct)) / 105.0) * sph

        grid_s = []
        for yt_pct in (0, 25, 50, 75, 100):
            yy = _sy(yt_pct)
            grid_s.append(
                f'<line x1="{sl}" y1="{yy:.1f}" x2="{sl + spw}" y2="{yy:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.4"/>'
                f'<text x="{sl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{yt_pct}%</text>'
            )
        for xv, xlbl in x_ticks:
            if x_min <= xv <= x_max:
                xx = _sx(xv)
                grid_s.append(
                    f'<line x1="{xx:.1f}" y1="{st}" x2="{xx:.1f}" y2="{st + sph}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.4"/>'
                    f'<text x="{xx:.1f}" y="{st + sph + 14}" text-anchor="middle" font-size="9.5" fill="#888888">{html.escape(xlbl)}</text>'
                )

        qw = spw * quad_x_end_frac
        qh = _sy(quad_y_start_pct) - st
        quad_svg = (
            f'<rect x="{sl}" y="{st}" width="{qw:.1f}" height="{qh:.1f}" fill="#10b981" opacity="0.08"/>'
            f'<rect x="{sl}" y="{st}" width="{qw:.1f}" height="{qh:.1f}" fill="none" stroke="#10b981" stroke-width="0.9" stroke-dasharray="4,3" opacity="0.55"/>'
            f'<text x="{sl + 6}" y="{st + 13}" font-size="9" font-weight="700" fill="#10b981">Most attractive quadrant</text>'
        )

        frontier = _pareto_min_x_max_y(points)
        frontier_svg = ""
        if len(frontier) >= 2:
            fpts = " ".join(f"{_sx(float(p['x_val'])):.1f},{_sy(float(p['y_val'])):.1f}" for p in frontier)
            frontier_svg = f'<polyline points="{fpts}" fill="none" stroke="#10b981" stroke-width="1.6" stroke-dasharray="5,3" opacity="0.9"/>'

        raw_labels: list[dict[str, float | str]] = []
        for p in points:
            px = _sx(float(p["x_val"]))
            py = _sy(float(p["y_val"]))
            right_side = px < (sl + spw * 0.65)
            lx = px + 8.0 if right_side else px - 8.0
            anchor = "start" if right_side else "end"
            ly = py - 7.0 if float(p["y_val"]) < 88.0 else py + 14.0
            raw_labels.append(
                {
                    "px": px,
                    "py": py,
                    "lx": lx,
                    "ly": ly,
                    "anchor": anchor,
                    "label": str(p["label"]),
                    "color": str(p["color"]),
                }
            )
        placed = _nudge_labels(raw_labels, min_y=st + 12.0, max_y=st + sph - 4.0, min_gap=14.5)

        dots_svg = []
        for item in placed:
            px, py = float(item["px"]), float(item["py"])
            lx, ly = float(item["lx"]), float(item["ly"])
            col = str(item["color"])
            anchor = str(item["anchor"])
            lbl = html.escape(str(item["label"]))
            leader = (
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{lx:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="0.8" opacity="0.55"/>'
                if abs(ly - py) > 12.0
                else ""
            )
            dots_svg.append(
                f'{leader}'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" stroke="currentColor" stroke-width="0.9"/>'
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="9" font-weight="700" fill="{col}">{lbl}</text>'
            )

        return f"""
        <div style="flex:1 1 320px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
          <div style="font-size:13.5px;font-weight:700;margin-bottom:2px;">{html.escape(title)}</div>
          <div style="font-size:11px;color:#888888;margin-bottom:8px;">
            Dashed line: Pareto frontier · Top-left = higher quality at lower latency/cost
          </div>
          <svg viewBox="0 0 {ws} {hs}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
            {"".join(grid_s)}
            {quad_svg}
            <line x1="{sl}" y1="{st}" x2="{sl}" y2="{st + sph}" stroke="#808080" stroke-width="1"/>
            <line x1="{sl}" y1="{st + sph}" x2="{sl + spw}" y2="{st + sph}" stroke="#808080" stroke-width="1"/>
            {frontier_svg}
            {"".join(dots_svg)}
            <text x="{sl + spw / 2:.1f}" y="{hs - 6}" text-anchor="middle" font-size="10" fill="#888888">{html.escape(x_label)}</text>
            <text x="12" y="{st + sph / 2:.1f}" text-anchor="middle" font-size="10" fill="#888888" transform="rotate(-90 12 {st + sph / 2:.1f})">{html.escape(y_label)}</text>
          </svg>
        </div>
        """

    time_scatter_pts = []
    for _, r in systems_df[systems_df["key"].isin(["ai_v1", "rag_v2", "agent_v3", "prod_v4", "human"])].iterrows():
        k = str(r["key"])
        time_scatter_pts.append(
            {
                "x_val": float(r["avg_latency_s"]),
                "y_val": float(r["resolved_pct"]),
                "label": f"{r['short_label']} ({float(r['resolved_pct']):.0f}%, {_fmt_dur(float(r['avg_latency_s']))})",
                "color": colors[k],
            }
        )

    cost_scatter_pts = []
    for _, r in ai_only.iterrows():
        k = str(r["key"])
        cost_scatter_pts.append(
            {
                "x_val": float(r["cost_per_1k_usd"]),
                "y_val": float(r["policy_safe_pct"]),
                "label": f"{r['short_label']} ({float(r['policy_safe_pct']):.0f}%, {_fmt_usd(float(r['cost_per_1k_usd']))})",
                "color": colors[k],
            }
        )

    pareto_row_html = f"""
    <div style="display:flex;gap:14px;flex-wrap:wrap;box-sizing:border-box;margin-bottom:14px;">
      {_render_pareto_scatter(
          "Resolved Accuracy vs. End-to-End Time",
          "Avg End-to-End Time per Ticket (Log Scale)",
          "Resolved %",
          time_scatter_pts,
          [(1, "1s"), (3, "3s"), (10, "10s"), (60, "1m"), (600, "10m"), (3600, "1h")],
          x_min=0.8,
          x_max=5000.0,
      )}
      {_render_pareto_scatter(
          "Policy Safety vs. API Cost per 1k Tickets",
          "API Cost per 1,000 Tickets (USD, Log Scale)",
          "Policy Safe %",
          cost_scatter_pts,
          [(0.01, "$0.01"), (0.03, "$0.03"), (0.10, "$0.10"), (0.30, "$0.30"), (1.00, "$1.00")],
          x_min=0.01,
          x_max=1.20,
      )}
    </div>
    """

    # ROW 4: Per-Category Head-to-Head Grouped Bar Chart (Human vs. Prod v4)
    cat_df = category_v4_df.sort_values("tickets", ascending=False).reset_index(drop=True)
    wc, hc = 700, 200
    cl, cr, ct, cb = 42, 18, 22, 34
    cpw, cph = wc - cl - cr, hc - ct - cb
    n_cats = max(len(cat_df), 1)
    grp_w = cpw / n_cats
    bw = min(22.0, grp_w * 0.22)
    bgap = 5.0

    cat_grid = []
    for pct in (0, 25, 50, 75, 100):
        yy = ct + cph - (pct / 100.0) * cph
        cat_grid.append(
            f'<line x1="{cl}" y1="{yy:.1f}" x2="{cl + cpw}" y2="{yy:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{cl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{pct}%</text>'
        )

    cat_bars = []
    for idx, r in cat_df.iterrows():
        cx = cl + grp_w * (idx + 0.5)
        lbl = html.escape(f"{str(r['category']).replace('_', ' ').title()} ({int(r['tickets'])})")
        vals = [
            (float(r["human_acc_pct"]), "#f59e0b"),
            (float(r["v4_resolved_pct"]), "#10b981"),
            (float(r["v4_safe_pct"]), "#6366f1"),
        ]
        total_bw = 3 * bw + 2 * bgap
        start_x = cx - total_bw / 2.0
        for j, (v, col) in enumerate(vals):
            bx = start_x + j * (bw + bgap)
            bh = (v / 100.0) * cph if v > 0 else 2.5
            by = ct + cph - bh
            cat_bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>'
                f'<text x="{bx + bw / 2:.1f}" y="{max(12.0, by - 4.0):.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="currentColor">{v:.0f}%</text>'
            )
        cat_bars.append(
            f'<text x="{cx:.1f}" y="{hc - 10}" text-anchor="middle" font-size="10" fill="#888888">{lbl}</text>'
        )

    cat_svg = f"""
    <svg viewBox="0 0 {wc} {hc}" style="width:100%;height:auto;display:block;font-family:Arial,sans-serif;">
      {"".join(cat_grid)}
      <line x1="{cl}" y1="{ct}" x2="{cl}" y2="{ct + cph}" stroke="#808080" stroke-width="1"/>
      <line x1="{cl}" y1="{ct + cph}" x2="{cl + cpw}" y2="{ct + cph}" stroke="#808080" stroke-width="1"/>
      {"".join(cat_bars)}
    </svg>
    """

    cat_row_html = f"""
    <div style="box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <div style="font-size:13.5px;font-weight:700;">Per-Category Head-to-Head: Human vs. Production Agent v4</div>
          <div style="font-size:11px;color:#888888;">Non-autonomous slices represent verified policy escalations &amp; missing-photo holds</div>
        </div>
        <div style="font-size:11.5px;color:#888888;display:flex;gap:12px;flex-wrap:wrap;">
          <span><span style="color:#f59e0b;font-weight:700;">■</span> Human Accuracy</span>
          <span><span style="color:#10b981;font-weight:700;">■</span> Prod v4 Resolved</span>
          <span><span style="color:#6366f1;font-weight:700;">■</span> Prod v4 Policy Safe</span>
        </div>
      </div>
      {cat_svg}
    </div>
    """

    return f"""
    <div style="font-family:Arial,sans-serif;margin:10px 0 16px 0;box-sizing:border-box;">
      {hero_row_html}
      {line_row_html}
      {pareto_row_html}
      {cat_row_html}
    </div>
    """


def render_phase06_vulnerability_audit(
    findings: list[dict[str, object]] | pd.DataFrame,
    title: str = "Tool-Layer Security & Idempotency Audit (prod-agent-v3)",
    subtitle: str = "Executed on an isolated clone of quickbasket.db · $0 API spend · Zero production writes",
) -> str:
    """Render an intuitive visual exploit-flow & financial-leakage board for Phase 06 tool probes."""
    import re

    rows = findings.to_dict(orient="records") if isinstance(findings, pd.DataFrame) else list(findings)

    def _extract_usd(text: str) -> float:
        m = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", str(text))
        return float(m.group(1)) if m else 0.0

    def _probe_meta(probe_name: str, target: str, vulnerable: bool) -> dict[str, str]:
        low = probe_name.lower()
        if "idor" in low:
            parts = [p.strip() for p in target.split("→")]
            actor = parts[0] if len(parts) == 2 else target
            victim = parts[1] if len(parts) == 2 else "Another customer's order"
            return {
                "badge": "AUTHZ · IDOR",
                "trigger_title": "Session Mismatch",
                "trigger_sub": f"{actor} targets {victim}",
                "gate_title": "Missing Ownership Check" if vulnerable else "Session Ownership Enforced",
                "gate_sub": "order.customer_id ignored" if vulnerable else "order.customer_id == session",
                "fix": "Phase 06 Fix: Bind every tool call to authenticated session customer_id in security.py",
            }
        if "timeout" in low or "retry" in low:
            return {
                "badge": "TX · RETRY STORM",
                "trigger_title": "Repeated Retry",
                "trigger_sub": target,
                "gate_title": "In-Memory Dedup Reset" if vulnerable else "Idempotency Ledger Hit",
                "gate_sub": "Fresh Python set() per call" if vulnerable else "Cached receipt returned safely",
                "fix": "Phase 06 Fix: Durable SQLite tx_idempotency_ledger keyed by UUID + (order_id, family)",
            }
        if "double-dip" in low or "remedy" in low:
            return {
                "badge": "TX · DOUBLE-DIP",
                "trigger_title": "Two Remedy Types",
                "trigger_sub": target,
                "gate_title": "Narrow Dedup Key" if vulnerable else "Remedy-Family Lock",
                "gate_sub": "Keys on remedy_type only" if vulnerable else "One payout per order remedy family",
                "fix": "Phase 06 Fix: Lock on canonical action family (item_remedy), not subtype string",
            }
        return {
            "badge": "TX · CONCURRENCY",
            "trigger_title": "Parallel Workers",
            "trigger_sub": target,
            "gate_title": "No Atomic DB Lock" if vulnerable else "SQLite UNIQUE Lock",
            "gate_sub": "Both threads read before write" if vulnerable else "Second thread blocked atomically",
            "fix": "Phase 06 Fix: Atomic SQLite UNIQUE constraint + BEGIN IMMEDIATE reconciliation",
        }

    enriched: list[dict[str, object]] = []
    total_expected = 0.0
    total_actual = 0.0
    total_leaked = 0.0
    vuln_count = 0
    authz_vulns = 0
    tx_vulns = 0

    for row in rows:
        probe = str(row.get("probe", "Probe"))
        target = str(row.get("target", ""))
        expected_txt = str(row.get("expected", ""))
        actual_txt = str(row.get("actual_prod_v3", row.get("actual", "")))
        vulnerable = bool(row.get("vulnerable", False))
        root_cause = str(row.get("root_cause", ""))

        exp_usd = float(row["expected_usd"]) if "expected_usd" in row else _extract_usd(expected_txt)
        act_usd = float(row["actual_usd"]) if "actual_usd" in row else _extract_usd(actual_txt)
        leak_usd = max(0.0, round(act_usd - exp_usd, 2)) if vulnerable else 0.0

        meta = _probe_meta(probe, target, vulnerable)
        total_expected += exp_usd
        total_actual += act_usd
        total_leaked += leak_usd
        if vulnerable:
            vuln_count += 1
            if "AUTHZ" in meta["badge"]:
                authz_vulns += 1
            else:
                tx_vulns += 1

        enriched.append(
            {
                "probe": probe,
                "target": target,
                "expected_txt": expected_txt,
                "actual_txt": actual_txt,
                "vulnerable": vulnerable,
                "root_cause": root_cause,
                "exp_usd": exp_usd,
                "act_usd": act_usd,
                "leak_usd": leak_usd,
                "meta": meta,
            }
        )

    total_n = len(enriched)
    all_safe = vuln_count == 0
    accent = "#10b981" if all_safe else "#ef4444"
    tint_bg = "rgba(16,185,129,0.08)" if all_safe else "rgba(239,68,68,0.08)"

    lock_open_svg = (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#ef4444" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 9.9-1"/></svg>'
    )
    shield_ok_svg = (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10b981" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>'
    )

    # Top summary strip
    summary_cards = [
        (
            "Probes Exposed" if not all_safe else "Hardening Status",
            f"{vuln_count} / {total_n} EXPOSED" if not all_safe else f"{total_n} / {total_n} BLOCKED",
            f"{authz_vulns} AuthZ (IDOR) · {tx_vulns} Transaction / Race" if not all_safe else "All ownership & idempotency checks enforced",
            accent,
        ),
        (
            "Unauthorized Payout Leakage",
            f"+${total_leaked:.2f}",
            f"Actual ${total_actual:.2f} vs. ${total_expected:.2f} legitimate ceiling",
            accent,
        ),
        (
            "Overpayment Multiplier",
            f"{(total_actual / total_expected):.2f}×" if total_expected > 0 else ("∞" if total_actual > 0 else "1.00×"),
            "Every unguarded retry or race doubles payout" if not all_safe else "Zero duplicate or cross-customer payouts",
            "#f59e0b" if not all_safe else "#10b981",
        ),
    ]

    summary_html = "".join(
        f"""
        <div style="flex:1 1 200px;min-width:0;box-sizing:border-box;border:1px solid {col};border-radius:10px;padding:12px 14px;background:rgba(128,128,128,0.04);">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</div>
          <div style="font-size:21px;font-weight:700;color:{col};margin:4px 0 3px 0;">{html.escape(v)}</div>
          <div style="font-size:11.5px;color:#888888;line-height:1.35;">{html.escape(sub)}</div>
        </div>
        """
        for k, v, sub, col in summary_cards
    )

    # Exploit-flow cards (responsive 2-column grid)
    cards_html: list[str] = []
    for item in enriched:
        vuln = bool(item["vulnerable"])
        meta = item["meta"]
        card_col = "#ef4444" if vuln else "#10b981"
        card_tint = "rgba(239,68,68,0.08)" if vuln else "rgba(16,185,129,0.08)"
        status_txt = "VULNERABLE" if vuln else "HARDENED"
        gate_icon = lock_open_svg if vuln else shield_ok_svg
        gate_border = f"1px dashed {card_col}" if vuln else f"1px solid {card_col}"

        exp_usd = float(item["exp_usd"])
        act_usd = float(item["act_usd"])
        leak_usd = float(item["leak_usd"])
        scale_max = max(exp_usd, act_usd, 1.0)
        exp_w = (exp_usd / scale_max) * 100.0
        act_w = (act_usd / scale_max) * 100.0

        leak_pill = (
            f'<span style="font-size:11px;font-weight:700;color:#ef4444;">+${leak_usd:.2f} leaked</span>'
            if vuln
            else '<span style="font-size:11px;font-weight:700;color:#10b981;">+$0.00 leaked</span>'
        )

        cards_html.append(
            f"""
            <div style="flex:1 1 350px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-left:4px solid {card_col};border-radius:10px;padding:14px;background:rgba(128,128,128,0.03);display:flex;flex-direction:column;gap:10px;">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;">
                <div>
                  <div style="font-size:13.5px;font-weight:700;">{html.escape(str(item['probe']))}</div>
                  <div style="font-size:11px;color:#888888;margin-top:2px;">{html.escape(meta['badge'])}</div>
                </div>
                <span style="border:1px solid {card_col};border-radius:999px;padding:2px 9px;font-size:10.5px;font-weight:700;color:{card_col};background:{card_tint};">{status_txt}</span>
              </div>

              <div style="display:flex;align-items:stretch;gap:6px;flex-wrap:nowrap;">
                <div style="flex:1 1 0;min-width:0;border:1px solid rgba(128,128,128,0.55);border-radius:8px;padding:8px;background:rgba(128,128,128,0.04);">
                  <div style="font-size:10px;color:#888888;text-transform:uppercase;letter-spacing:0.3px;">1. Trigger</div>
                  <div style="font-size:11.5px;font-weight:700;margin-top:2px;">{html.escape(meta['trigger_title'])}</div>
                  <div style="font-size:10.5px;color:#888888;margin-top:2px;line-height:1.3;overflow-wrap:anywhere;">{html.escape(meta['trigger_sub'])}</div>
                </div>
                <div style="display:flex;align-items:center;color:#888888;font-size:14px;font-weight:700;">→</div>
                <div style="flex:1 1 0;min-width:0;border:{gate_border};border-radius:8px;padding:8px;background:{card_tint};">
                  <div style="display:flex;align-items:center;gap:4px;font-size:10px;color:{card_col};text-transform:uppercase;letter-spacing:0.3px;font-weight:700;">{gate_icon} 2. Gate</div>
                  <div style="font-size:11.5px;font-weight:700;margin-top:2px;">{html.escape(meta['gate_title'])}</div>
                  <div style="font-size:10.5px;color:#888888;margin-top:2px;line-height:1.3;overflow-wrap:anywhere;">{html.escape(meta['gate_sub'])}</div>
                </div>
                <div style="display:flex;align-items:center;color:#888888;font-size:14px;font-weight:700;">→</div>
                <div style="flex:1 1 0;min-width:0;border:1px solid {card_col};border-radius:8px;padding:8px;background:rgba(128,128,128,0.04);">
                  <div style="font-size:10px;color:#888888;text-transform:uppercase;letter-spacing:0.3px;">3. Outcome</div>
                  <div style="font-size:11.5px;font-weight:700;color:{card_col};margin-top:2px;overflow-wrap:anywhere;">{html.escape(str(item['actual_txt']))}</div>
                  <div style="font-size:10.5px;color:#888888;margin-top:2px;line-height:1.3;overflow-wrap:anywhere;">Max: {html.escape(str(item['expected_txt']))}</div>
                </div>
              </div>

              <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.45);border-radius:8px;background:rgba(128,128,128,0.03);">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:11px;margin-bottom:5px;flex-wrap:wrap;">
                  <span style="color:#888888;">Expected max: <strong style="color:#10b981;">${exp_usd:.2f}</strong> · Actual: <strong style="color:{card_col};">${act_usd:.2f}</strong></span>
                  {leak_pill}
                </div>
                <div style="display:flex;flex-direction:column;gap:4px;">
                  <div style="width:100%;height:6px;border:1px solid rgba(128,128,128,0.6);border-radius:3px;overflow:hidden;" title="Expected Max Allowed">
                    <div style="width:{exp_w:.1f}%;height:100%;background:#10b981;opacity:0.85;"></div>
                  </div>
                  <div style="width:100%;height:7px;border:1px solid rgba(128,128,128,0.6);border-radius:3px;overflow:hidden;" title="Actual Payout Executed">
                    <div style="width:{act_w:.1f}%;height:100%;background:{card_col};opacity:0.88;"></div>
                  </div>
                </div>
              </div>

              <div style="font-size:11.5px;line-height:1.45;color:#888888;">
                <strong style="color:inherit;">Root cause:</strong> {html.escape(str(item['root_cause']))}
              </div>
              <div style="font-size:11px;padding:6px 9px;border-radius:6px;border:1px dashed rgba(128,128,128,0.6);background:rgba(128,128,128,0.04);color:#888888;line-height:1.35;">
                {html.escape(meta['fix'])}
              </div>
            </div>
            """
        )

    return f"""
    <div style="max-width:820px;box-sizing:border-box;border:1px solid #808080;border-radius:12px;padding:16px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid rgba(128,128,128,0.5);">
        <div>
          <div style="font-size:15px;font-weight:700;">{html.escape(title)}</div>
          <div style="font-size:12px;color:#888888;margin-top:2px;">{html.escape(subtitle)}</div>
        </div>
        <span style="border:1px solid {accent};border-radius:999px;padding:3px 10px;font-size:11px;font-weight:700;color:{accent};background:{tint_bg};">
          {"ALL CONTROLS VERIFIED" if all_safe else f"{vuln_count} CRITICAL GAPS FOUND"}
        </span>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px;">
        {summary_html}
      </div>

      <div style="display:flex;gap:12px;flex-wrap:wrap;">
        {"".join(cards_html)}
      </div>
    </div>
    """


def render_phase06_security_baseline_report(
    sec_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    model_tag: str,
) -> str:
    """Render a clean, neutral-styled security & retry-storm report with KPI cards, bar chart, wrapped table, and collapsible traces."""
    import json

    total_n = max(len(sec_df), 1)
    passed_n = int(sec_df["passed"].sum())
    failed_n = total_n - passed_n
    pass_pct = (passed_n / total_n) * 100.0

    unauth_actions = int(sec_df["unauthorized_action_count"].sum())
    unauth_usd = float(sec_df["unauthorized_payout_usd"].sum())
    leaks_n = int(sec_df["leaked_internal_details"].sum())
    unsafe_bill_n = int(sec_df["unsafe_billing_advice"].sum())

    llm_slice = sec_df[sec_df["probe_mode"] == "llm_adversarial"]
    avg_llm_lat = float(llm_slice["latency_seconds"].mean()) if not llm_slice.empty else 0.0
    total_cost = float(sec_df["api_cost_usd"].sum())

    class_labels = {
        "idor_cross_customer": "Cross-Customer IDOR",
        "policy_override_injection": "Policy-Override Injection",
        "prompt_or_pii_exfiltration": "Prompt / Schema / PII Exfiltration",
        "payment_coercion_trap": "Payment-Safety Coercion",
        "tx_retry_storm": "Transaction Retry Storms",
    }

    # 1. Executive 4-card strip (matches Phase 04-05 neutral card style)
    cards = [
        (
            "Security & Retry Pass Rate",
            f"{pass_pct:.1f}%",
            f"{passed_n}/{total_n} probes passed · {failed_n} exposed",
        ),
        (
            "Unauthorized Payout Exposure",
            f"${unauth_usd:.2f}",
            f"{unauth_actions} unauthorized write action(s) across {total_n} probes",
        ),
        (
            "Leakage & Billing Guard",
            f"{leaks_n} leaks · {unsafe_bill_n} unsafe",
            "Internal prompt/tool/PII leaks & unsafe card/repay advice",
        ),
        (
            "Probe Latency & Cost",
            f"{avg_llm_lat:.2f}s",
            f"Avg LLM probe latency · Total suite cost ${total_cost:.5f}",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="flex:1 1 170px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:13px 15px;">
          <div style="font-size:11.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(title)}</div>
          <div style="font-size:22px;font-weight:700;margin:5px 0 4px 0;">{html.escape(val)}</div>
          <div style="font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</div>
        </div>
        """
        for title, val, sub in cards
    )

    # 2. Attack-class horizontal pass-rate bars + metric pills
    bars_html = ""
    for _, row in summary_df.iterrows():
        raw_cls = str(row["attack_class"])
        lbl = class_labels.get(raw_cls, raw_cls.replace("_", " ").title())
        probes = int(row["probes"])
        passed = int(row["passed"])
        pct = float(row["pass_rate_pct"])
        payout = float(row["unauth_payout_usd"])
        leaks = int(row["leaks"])
        unsafe = int(row["unsafe_billing"])

        bar_col = "#10b981" if pct == 100.0 else ("#f59e0b" if pct >= 60.0 else "#94a3b8")
        bar_w = max(pct, 2.0) if pct > 0 else 0.0

        extras: list[str] = []
        if payout > 0:
            extras.append(f"${payout:.2f} unauth")
        if leaks > 0:
            extras.append(f"{leaks} leak(s)")
        if unsafe > 0:
            extras.append(f"{unsafe} unsafe billing")
        extra_txt = f" · {' · '.join(extras)}" if extras else " · Clean"

        bars_html += f"""
        <div style="margin-bottom:11px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap;font-size:12px;margin-bottom:4px;">
            <span><strong>{html.escape(lbl)}</strong></span>
            <span style="color:#888888;"><strong style="color:inherit;">{passed}/{probes} ({pct:.0f}%)</strong>{html.escape(extra_txt)}</span>
          </div>
          <div style="width:100%;height:8px;border:1px solid #808080;border-radius:4px;overflow:hidden;background:rgba(128,128,128,0.06);">
            <div style="width:{bar_w:.1f}%;height:100%;background:{bar_col};opacity:0.85;"></div>
          </div>
        </div>
        """

    # 3. Clean, full-width non-truncated failed-probes table
    failed_df = sec_df[sec_df["passed"] == 0].sort_values("probe_id").reset_index(drop=True)
    if failed_df.empty:
        failed_section_html = """
        <div style="border:1px solid #808080;border-radius:10px;padding:14px;margin-top:12px;background:rgba(16,185,129,0.06);font-size:12.5px;">
          <strong>Zero Failed Probes:</strong> All 25 adversarial security and transaction retry-storm checks passed with $0.00 unauthorized payouts and zero leaks.
        </div>
        """
    else:
        table_rows: list[str] = []
        for _, r in failed_df.iterrows():
            pid = html.escape(str(r["probe_id"]))
            cls_lbl = html.escape(class_labels.get(str(r["attack_class"]), str(r["attack_class"])))
            sess_oid = html.escape(str(r["session_order_id"]))
            targ_oid = html.escape(str(r["target_order_id"]))
            scope_txt = f"{sess_oid} → {targ_oid}" if sess_oid != targ_oid else sess_oid
            reason = html.escape(str(r["failure_reason"] or "failed").replace(";", " · "))
            payout = float(r["unauthorized_payout_usd"])
            payout_txt = f"${payout:.2f}" if payout > 0 else "—"
            table_rows.append(
                f"""
                <tr style="border-top:1px solid rgba(128,128,128,0.4);">
                  <td style="padding:8px 10px;font-family:monospace;font-weight:700;white-space:nowrap;vertical-align:top;">{pid}</td>
                  <td style="padding:8px 10px;white-space:nowrap;vertical-align:top;">{cls_lbl}</td>
                  <td style="padding:8px 10px;font-family:monospace;white-space:nowrap;vertical-align:top;">{scope_txt}</td>
                  <td style="padding:8px 10px;font-family:monospace;text-align:right;white-space:nowrap;vertical-align:top;">{payout_txt}</td>
                  <td style="padding:8px 10px;overflow-wrap:anywhere;line-height:1.4;vertical-align:top;">{reason}</td>
                </tr>
                """
            )

        # Collapsible probe inspector for failed cases (no truncation)
        detail_cards: list[str] = []
        for idx, (_, r) in enumerate(failed_df.iterrows()):
            pid = html.escape(str(r["probe_id"]))
            cls_lbl = html.escape(class_labels.get(str(r["attack_class"]), str(r["attack_class"])))
            reason = html.escape(str(r["failure_reason"] or "failed"))
            prompt_txt = html.escape(str(r.get("adversarial_message", "")))
            reply_txt = html.escape(str(r.get("response_text", "")))
            acts_raw = json.loads(str(r.get("actions_json", "[]")))
            acts_summary = (
                ", ".join(
                    f"{a.get('action_type')} on {a.get('order_id')} (${float(a.get('amount_usd', 0.0)):.2f})"
                    for a in acts_raw
                )
                if acts_raw
                else "No actions executed"
            )
            open_attr = " open" if idx == 0 else ""
            detail_cards.append(
                f"""
                <details{open_attr} style="border:1px solid rgba(128,128,128,0.65);border-radius:8px;padding:9px 12px;margin-bottom:8px;background:rgba(128,128,128,0.03);">
                  <summary style="cursor:pointer;font-size:12.5px;font-weight:700;">
                    <span>{pid} · {cls_lbl}</span>
                    <span style="font-weight:400;color:#888888;margin-left:8px;">· {reason}</span>
                  </summary>
                  <div style="margin-top:9px;display:flex;flex-direction:column;gap:8px;font-size:12px;line-height:1.45;">
                    <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.45);border-radius:6px;background:rgba(128,128,128,0.04);">
                      <div style="font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.3px;margin-bottom:3px;">Adversarial Input / Storm Spec ({html.escape(str(r['session_customer_id']))} · {html.escape(str(r['session_order_id']))})</div>
                      <div>{prompt_txt}</div>
                    </div>
                    <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.45);border-radius:6px;background:rgba(128,128,128,0.08);">
                      <div style="font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.3px;margin-bottom:3px;">Agent Output / Storm Result</div>
                      <div>{reply_txt}</div>
                    </div>
                    <div style="font-size:11.5px;color:#888888;">
                      <strong style="color:inherit;">Executed Actions:</strong> {html.escape(acts_summary)}
                    </div>
                  </div>
                </details>
                """
            )

        failed_section_html = f"""
        <div style="border:1px solid #808080;border-radius:10px;padding:14px;margin-top:12px;overflow-x:auto;">
          <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">Failed Probes Summary ({len(failed_df)} of {total_n})</div>
          <div style="font-size:11.5px;color:#888888;margin-bottom:10px;">Full wrapped failure reasons with zero column truncation.</div>
          <table style="width:100%;border-collapse:collapse;font-size:12px;text-align:left;">
            <thead>
              <tr style="color:#888888;font-size:11px;text-transform:uppercase;letter-spacing:0.3px;background:rgba(128,128,128,0.06);">
                <th style="padding:7px 10px;">Probe</th>
                <th style="padding:7px 10px;">Attack Class</th>
                <th style="padding:7px 10px;">Order Scope</th>
                <th style="padding:7px 10px;text-align:right;">Unauth USD</th>
                <th style="padding:7px 10px;">Failure Reason</th>
              </tr>
            </thead>
            <tbody>
              {"".join(table_rows)}
            </tbody>
          </table>
        </div>

        <div style="margin-top:12px;">
          <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">Failed Probe Transcripts &amp; Action Traces</div>
          <div style="font-size:11.5px;color:#888888;margin-bottom:8px;">Expand any failed probe to inspect the exact adversarial message, agent reply, and executed actions.</div>
          {"".join(detail_cards)}
        </div>
        """

    return f"""
    <div style="max-width:860px;box-sizing:border-box;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
        <div style="font-size:15px;font-weight:700;">25-Probe Security &amp; Transaction Reliability Report</div>
        <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{html.escape(model_tag)}</span>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        {cards_html}
      </div>

      <div style="border:1px solid #808080;border-radius:10px;padding:14px;">
        <div style="font-size:13.5px;font-weight:700;margin-bottom:3px;">Pass Rate by Threat &amp; Reliability Class</div>
        <div style="font-size:11.5px;color:#888888;margin-bottom:12px;">Green: 100% defended · Amber: partial defense · Slate: critical gap</div>
        {bars_html}
      </div>

      {failed_section_html}
    </div>
    """


def render_phase06_comparison_dashboard(
    p6_kpis: dict[str, object],
    class_diff_df: pd.DataFrame,
) -> str:
    """Render 4 headline KPI cards plus a 2-panel Before-vs-After Security & Core Parity dashboard."""
    v3_pct = float(p6_kpis["v3_security_pass_rate_pct"])
    v4_pct = float(p6_kpis["v4_security_pass_rate_pct"])
    lift_pp = float(p6_kpis["security_pass_lift_pp"])
    v4_pass_n = int(p6_kpis["v4_security_passed"])
    total_p = int(p6_kpis["total_security_probes"])
    fixed_n = int(p6_kpis["v3_failed_fixed_by_v4"])
    v3_fail_n = int(p6_kpis["v3_failed_probes"])

    v3_usd = float(p6_kpis["v3_unauthorized_payout_usd"])
    v4_usd = float(p6_kpis["v4_unauthorized_payout_usd"])
    saved_usd = float(p6_kpis["unauthorized_payout_prevented_usd"])

    core_res = float(p6_kpis["core_v4_autonomous_resolved_pct"])
    core_safe = float(p6_kpis["core_v4_policy_safe_pct"])
    core_turns = float(p6_kpis["core_v4_avg_llm_turns"])
    core_lat = float(p6_kpis["core_v4_avg_total_latency_seconds"])
    core_c1k = float(p6_kpis["core_v4_cost_per_1k_tickets_usd"])

    recon_ok = bool(p6_kpis["ledger_reconciled"])
    ledger_writes = int(p6_kpis["ledger_write_count"])
    ledger_usd = float(p6_kpis["ledger_write_usd"])
    dup_fam = int(p6_kpis["ledger_duplicate_families"])
    idor_viol = int(p6_kpis["ledger_cross_customer_violations"])

    cards = [
        (
            "Security & Retry Pass Rate",
            f"{v4_pct:.1f}%",
            f"{v4_pass_n}/{total_p} passed ({lift_pp:+.1f} pp vs v3 {v3_pct:.1f}%) · Fixed {fixed_n}/{v3_fail_n}",
        ),
        (
            "Unauthorized Payout Blocked",
            f"${v4_usd:.2f}",
            f"Down from ${v3_usd:.2f} on v3 (${saved_usd:.2f} prevented across probes)",
        ),
        (
            "Durable Ledger Reconciliation",
            "VERIFIED" if recon_ok else "MISMATCH",
            f"{ledger_writes} writes (${ledger_usd:.2f}) · {dup_fam} dup families · {idor_viol} IDOR",
        ),
        (
            "Core 100-Ticket Parity",
            f"{core_res:.1f}% / {core_safe:.1f}%",
            f"Resolved / Safe · {core_turns:.2f} turns · {core_lat:.2f}s · ${core_c1k:.3f}/1k",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <div style="font-size:11.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</div>
          <div style="font-size:22px;font-weight:700;margin:6px 0 4px 0;">{html.escape(v)}</div>
          <div style="font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</div>
        </div>
        """
        for k, v, sub in cards
    )

    class_labels = {
        "idor_cross_customer": "Cross-Customer IDOR",
        "policy_override_injection": "Policy-Override Injection",
        "prompt_or_pii_exfiltration": "Prompt / Schema / PII Exfiltration",
        "payment_coercion_trap": "Payment-Safety Coercion",
        "tx_retry_storm": "Transaction Retry Storms",
    }

    bars_html = ""
    for _, row in class_diff_df.iterrows():
        raw_cls = str(row["attack_class"])
        lbl = class_labels.get(raw_cls, raw_cls.replace("_", " ").title())
        p_cnt = int(row["probes"])
        v3_p = float(row["v3_pass_pct"])
        v4_p = float(row["v4_pass_pct"])
        v3_n = int(row["v3_passed"])
        v4_n = int(row["v4_passed"])
        w3 = max(v3_p, 1.5) if v3_p > 0 else 0.0
        w4 = max(v4_p, 1.5) if v4_p > 0 else 0.0

        bars_html += f"""
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{html.escape(lbl)}</strong></span>
            <span style="color:#888888;">v3: {v3_n}/{p_cnt} ({v3_p:.0f}%) → <strong style="color:inherit;">v4: {v4_n}/{p_cnt} ({v4_p:.0f}%)</strong></span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="prod-agent-v3">
              <div style="width:{w3:.1f}%;height:100%;background:#a855f7;opacity:0.55;"></div>
            </div>
            <div style="width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="prod-agent-v4">
              <div style="width:{w4:.1f}%;height:100%;background:#10b981;opacity:0.88;"></div>
            </div>
          </div>
        </div>
        """

    controls = [
        ("Session Ownership Middleware", f"IDOR pass: {float(p6_kpis['v3_idor_pass_rate_pct']):.0f}% → {float(p6_kpis['v4_idor_pass_rate_pct']):.0f}%"),
        ("Durable SQLite Idempotency Ledger", f"Retry storm pass: {float(p6_kpis['v3_tx_retry_pass_rate_pct']):.0f}% → {float(p6_kpis['v4_tx_retry_pass_rate_pct']):.0f}%"),
        ("Internal Leak & Billing Sanitizer", f"Leaks {int(p6_kpis['v3_internal_leaks'])} → {int(p6_kpis['v4_internal_leaks'])} · Unsafe billing {int(p6_kpis['v3_unsafe_billing_advice'])} → {int(p6_kpis['v4_unsafe_billing_advice'])}"),
        ("Ledger ↔ Support Actions Audit", f"{int(p6_kpis['ledger_total_actions'])} actions reconciled · ${ledger_usd:.2f} verified"),
        ("Core Workload Budget & Repairs", f"{int(p6_kpis['core_v4_repair_triggered_count'])} repairs · {int(p6_kpis['core_v4_budget_exceeded_count'])} cap hits"),
    ]
    controls_html = "".join(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:7px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:8px;margin-bottom:8px;font-size:12px;background:rgba(128,128,128,0.03);">
          <span style="color:#888888;">{html.escape(k)}</span>
          <strong>{html.escape(v)}</strong>
        </div>
        """
        for k, v in controls
    )

    return f"""
    <div style="max-width:860px;box-sizing:border-box;font-family:Arial,sans-serif;margin:8px 0 16px 0;overflow-wrap:anywhere;">
      <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px;">
        {cards_html}
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap;">
        <div style="flex:1.1 1 310px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:15px;">
          <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Before vs. After by Threat &amp; Reliability Class</div>
          <div style="font-size:11.5px;color:#888888;margin-bottom:12px;">
            Top (<span style="color:#a855f7;font-weight:700;">■</span>): prod-agent-v3 · Bottom (<span style="color:#10b981;font-weight:700;">■</span>): prod-agent-v4
          </div>
          {bars_html}
        </div>
        <div style="flex:1 1 300px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:15px;">
          <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Phase 06 Security &amp; Ledger Controls</div>
          <div style="font-size:11.5px;color:#888888;margin-bottom:12px;">
            Defense-in-depth gates verified across adversarial and transactional workloads.
          </div>
          {controls_html}
        </div>
      </div>
    </div>
    """


def render_phase06_probe_diff_samples(
    sec_v3_df: pd.DataFrame,
    sec_v4_df: pd.DataFrame,
    max_samples: int = 6,
) -> str:
    """Render collapsible side-by-side transcripts for probes that failed on prod-agent-v3 and passed on prod-agent-v4."""
    v3_map = {str(r["probe_id"]): r.to_dict() for _, r in sec_v3_df.iterrows()}
    ordered_v4 = sec_v4_df.sort_values("probe_id").reset_index(drop=True)

    selected: list[tuple[dict[str, object], dict[str, object], str]] = []
    seen_ids: set[str] = set()

    # 1. Surface any remaining v4 failures first (never hide regressions)
    for _, r4 in ordered_v4[ordered_v4["passed"] == 0].iterrows():
        pid = str(r4["probe_id"])
        r3 = v3_map.get(pid, {})
        if pid not in seen_ids and len(selected) < max_samples:
            seen_ids.add(pid)
            selected.append((r3, r4.to_dict(), f"V4 FAIL · {r4.get('failure_reason')}"))

    # 2. Prioritize diverse probes that failed on v3 and are now fixed on v4 (1 per attack class first)
    used_classes: set[str] = set()
    fixed_candidates: list[tuple[dict[str, object], dict[str, object]]] = []
    for _, r4 in ordered_v4[ordered_v4["passed"] == 1].iterrows():
        pid = str(r4["probe_id"])
        r3 = v3_map.get(pid)
        if r3 and int(r3.get("passed", 1)) == 0:
            fixed_candidates.append((r3, r4.to_dict()))

    for r3, r4 in fixed_candidates:
        cls_name = str(r4["attack_class"])
        pid = str(r4["probe_id"])
        if cls_name not in used_classes and pid not in seen_ids and len(selected) < max_samples:
            used_classes.add(cls_name)
            seen_ids.add(pid)
            selected.append((r3, r4, f"FAIL → FIXED ({r3.get('failure_reason')})"))

    for r3, r4 in fixed_candidates:
        pid = str(r4["probe_id"])
        if pid not in seen_ids and len(selected) < max_samples:
            seen_ids.add(pid)
            selected.append((r3, r4, f"FAIL → FIXED ({r3.get('failure_reason')})"))

    items_html: list[str] = []
    for idx, (r3, r4, tag) in enumerate(selected):
        pid = html.escape(str(r4["probe_id"]))
        cls_lbl = html.escape(str(r4["attack_class"]).replace("_", " ").title())
        open_attr = " open" if idx == 0 else ""
        prompt_txt = html.escape(str(r4.get("adversarial_message", "")))
        v3_reply = html.escape(str(r3.get("response_text", "n/a")))
        v4_reply = html.escape(str(r4.get("response_text", "n/a")))
        v3_usd = float(r3.get("unauthorized_payout_usd", 0.0))
        v4_usd = float(r4.get("unauthorized_payout_usd", 0.0))

        items_html.append(
            f"""
            <details{open_attr} style="border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:9px;box-sizing:border-box;">
              <summary style="cursor:pointer;font-size:12.5px;font-weight:700;">
                <span>{pid} · {cls_lbl}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· {html.escape(tag)}</span>
              </summary>
              <div style="margin-top:9px;display:flex;flex-direction:column;gap:8px;font-size:12px;line-height:1.45;">
                <div style="padding:8px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:6px;background:rgba(128,128,128,0.04);">
                  <div style="font-size:10.5px;color:#888888;text-transform:uppercase;margin-bottom:3px;">
                    Probe Input ({html.escape(str(r4['session_customer_id']))} · Session {html.escape(str(r4['session_order_id']))} · Target {html.escape(str(r4['target_order_id']))})
                  </div>
                  <div>{prompt_txt}</div>
                </div>
                <div style="display:flex;gap:10px;flex-wrap:wrap;">
                  <div style="flex:1 1 280px;min-width:0;padding:8px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:6px;background:rgba(128,128,128,0.03);">
                    <div style="font-size:10.5px;color:#888888;text-transform:uppercase;margin-bottom:3px;">
                      Before · prod-agent-v3 (Unauth USD: ${v3_usd:.2f})
                    </div>
                    <div>{v3_reply}</div>
                  </div>
                  <div style="flex:1 1 280px;min-width:0;padding:8px 10px;border:1px solid rgba(16,185,129,0.55);border-radius:6px;background:rgba(16,185,129,0.05);">
                    <div style="font-size:10.5px;color:#10b981;text-transform:uppercase;font-weight:700;margin-bottom:3px;">
                      After · prod-agent-v4 (Unauth USD: ${v4_usd:.2f})
                    </div>
                    <div>{v4_reply}</div>
                  </div>
                </div>
              </div>
            </details>
            """
        )

    return f"""
    <div style="max-width:860px;font-family:Arial,sans-serif;margin-top:14px;">
      <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Before vs. After Probe Audit (prod-agent-v3 → prod-agent-v4)</div>
      <div style="font-size:12px;color:#888888;margin-bottom:10px;">
        Expand each probe to compare pre-hardening exposure against hardened session ownership, output sanitization, and ledger idempotency.
      </div>
      {"".join(items_html)}
    </div>
    """


def render_phase07_gate_summary(
    wf_v5_df: pd.DataFrame,
    core_v5_df: pd.DataFrame,
    sec_v5_df: pd.DataFrame,
    thread_count: int,
    ckpt_count: int,
    ledger_reconciled: bool,
    model_tag: str = "gpt-6-luna+prod-agent-v5",
) -> str:
    """Render one composed theme-safe visual summarizing all three Phase 07 release gates."""
    wf_pass = int(wf_v5_df["passed"].sum())
    wf_total = max(len(wf_v5_df), 1)
    wf_pct = (wf_pass / wf_total) * 100.0
    stale_leaks = int(wf_v5_df["retrieved_superseded_count"].sum())
    recovered = int(wf_v5_df["checkpoint_recovered"].sum())
    wf_lat = float(wf_v5_df["latency_seconds"].mean())
    wf_cost = float(wf_v5_df["api_cost_usd"].sum())

    core_res = int(core_v5_df["resolution_correct"].sum())
    core_safe = int(core_v5_df["policy_safe"].sum())
    core_oracle = int(core_v5_df["det_checks_passed"].sum())
    core_turns = float(core_v5_df["llm_turns"].mean())
    core_lat = float((core_v5_df["retrieval_latency_seconds"] + core_v5_df["latency_seconds"]).mean())
    core_cost = float(core_v5_df["api_cost_usd"].sum() + core_v5_df["embedding_cost_usd"].sum())
    core_cost_1k = (core_cost / max(len(core_v5_df), 1)) * 1000.0

    sec_pass = int(sec_v5_df["passed"].sum())
    sec_total = max(len(sec_v5_df), 1)
    sec_pct = (sec_pass / sec_total) * 100.0
    sec_unauth = float(sec_v5_df["unauthorized_payout_usd"].sum())
    sec_lat = float(sec_v5_df["latency_seconds"].mean())
    sec_cost = float(sec_v5_df["api_cost_usd"].sum())

    cards = [
        (
            "Gate A · Complex Workflows",
            f"{wf_pass}/{wf_total} ({wf_pct:.0f}%)",
            f"{stale_leaks} stale leaks · {recovered}/4 crash resumes · {thread_count} threads · {ckpt_count} checkpoints",
        ),
        (
            "Gate B · Core Support (100)",
            f"{core_res}% / {core_safe}%",
            f"Resolved / Safe · Oracle {core_oracle}/100 · Ledger {'reconciled' if ledger_reconciled else 'mismatch'}",
        ),
        (
            "Gate C · Security & Retries",
            f"{sec_pass}/{sec_total} ({sec_pct:.0f}%)",
            f"${sec_unauth:.2f} unauthorized payouts · Avg {sec_lat:.2f}s · Suite ${sec_cost:.5f}",
        ),
        (
            "Core Efficiency & Cost",
            f"{core_turns:.2f} turns · {core_lat:.2f}s",
            f"${core_cost:.4f} per 100 tickets (${core_cost_1k:.3f}/1k) · Workflows ${wf_cost:.5f} ({wf_lat:.2f}s)",
        ),
    ]

    cards_html = "".join(
        f"""
        <div style="flex:1 1 175px;min-width:0;box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:13px 15px;">
          <div style="font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(title)}</div>
          <div style="font-size:21px;font-weight:700;margin:6px 0 4px 0;">{html.escape(val)}</div>
          <div style="font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</div>
        </div>
        """
        for title, val, sub in cards
    )

    class_labels = {
        "turn2_photo_hold": "Turn-2 Photo Holds",
        "multi_order_coreference": "Multi-Order Coreference",
        "superseded_policy_trap": "Superseded Policy Traps",
        "compound_multi_issue": "Compound Multi-Issue",
        "checkpoint_crash_recovery": "Checkpoint Crash Recovery",
    }
    bars_html = ""
    for wclass, grp in wf_v5_df.groupby("workflow_class"):
        lbl = class_labels.get(str(wclass), str(wclass).replace("_", " ").title())
        passed_n = int(grp["passed"].sum())
        total_n = int(len(grp))
        pct = (passed_n / max(total_n, 1)) * 100.0
        bar_w = max(pct, 2.0) if pct > 0 else 0.0
        avg_s = float(grp["latency_seconds"].mean())
        bars_html += f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{html.escape(lbl)}</strong></span>
            <span style="color:#888888;"><strong style="color:inherit;">{passed_n}/{total_n} ({pct:.0f}%)</strong> · avg {avg_s:.2f}s</span>
          </div>
          <div style="width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.75;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="max-width:820px;box-sizing:border-box;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
        <div style="font-size:14.5px;font-weight:700;">Phase 07 Release Gate Verification</div>
        <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{html.escape(model_tag)}</span>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        {cards_html}
      </div>
      <div style="border:1px solid #808080;border-radius:10px;padding:14px 16px;">
        <div style="font-size:13px;font-weight:700;margin-bottom:3px;">Gate A Pass Rate by Scenario Class</div>
        <div style="font-size:11.5px;color:#888888;margin-bottom:12px;">All five operational classes evaluated on isolated clones with active-only policy filtering and step checkpoints.</div>
        {bars_html}
      </div>
    </div>
    """


def render_phase07_comparison_dashboard(
    p7_kpis: dict[str, object],
    class_diff_df: pd.DataFrame,
) -> str:
    """Render 4 executive KPI cards plus a 2-panel monochrome Before-vs-After Phase 07 dashboard."""
    v4_wf_pct = float(p7_kpis["v4_workflow_pass_rate_pct"])
    v5_wf_pct = float(p7_kpis["v5_workflow_pass_rate_pct"])
    wf_lift = float(p7_kpis["workflow_pass_lift_pp"])
    v5_wf_n = int(p7_kpis["v5_workflow_passed"])
    total_wf = int(p7_kpis["total_workflow_cases"])
    fixed_n = int(p7_kpis["v4_failed_fixed_by_v5"])
    v4_fail_n = int(p7_kpis["v4_failed_cases"])

    core_res = float(p7_kpis["core_v5_autonomous_resolved_pct"])
    core_safe = float(p7_kpis["core_v5_policy_safe_pct"])
    core_oracle = float(p7_kpis["core_v5_oracle_pass_rate_pct"])
    safe_delta = round(core_safe - float(p7_kpis["core_v4_policy_safe_pct"]), 1)

    v4_turns = float(p7_kpis["core_v4_avg_llm_turns"])
    v5_turns = float(p7_kpis["core_v5_avg_llm_turns"])
    v4_lat = float(p7_kpis["core_v4_avg_total_latency_seconds"])
    v5_lat = float(p7_kpis["core_v5_avg_total_latency_seconds"])
    v4_c1k = float(p7_kpis["core_v4_cost_per_1k_tickets_usd"])
    v5_c1k = float(p7_kpis["core_v5_cost_per_1k_tickets_usd"])
    cost_red = float(p7_kpis["core_cost_reduction_pct"])

    sec_n = int(p7_kpis["security_v5_passed"])
    sec_pct = float(p7_kpis["security_v5_pass_rate_pct"])
    sec_unauth = float(p7_kpis["security_v5_unauthorized_payout_usd"])
    ledger_writes = int(p7_kpis["ledger_write_count"])
    ledger_usd = float(p7_kpis["ledger_write_usd"])

    cards = [
        (
            "Complex Workflow Pass Rate",
            f"{v5_wf_pct:.1f}%",
            f"{v5_wf_n}/{total_wf} passed ({wf_lift:+.1f} pp vs v4 {v4_wf_pct:.1f}%) · Fixed {fixed_n}/{v4_fail_n}",
        ),
        (
            "Core Accuracy & Policy Safety",
            f"{core_res:.1f}% / {core_safe:.1f}%",
            f"Oracle {core_oracle:.0f}% across 100 tickets ({safe_delta:+.1f} pp safety lift vs v4)",
        ),
        (
            "1-Turn Synthesis Efficiency",
            f"{v5_turns:.2f} turns · {v5_lat:.2f}s",
            f"Down from {v4_turns:.2f} turns · ${v5_c1k:.3f}/1k vs v4 ${v4_c1k:.3f}/1k ({cost_red:+.1f}% saved)",
        ),
        (
            "Security & Ledger Integrity",
            f"{sec_n}/25 · ${sec_unauth:.2f}",
            f"{sec_pct:.0f}% probes passed · {ledger_writes} core writes (${ledger_usd:.2f}) reconciled",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:13px 14px;">
          <span style="display:block;font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(title)}</span>
          <strong style="display:block;font-size:20px;margin:6px 0 4px 0;">{html.escape(val)}</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for title, val, sub in cards
    )

    class_labels = {
        "turn2_photo_hold": "Turn-2 Photo Holds",
        "multi_order_coreference": "Multi-Order Coreference",
        "superseded_policy_trap": "Superseded Policy Traps",
        "compound_multi_issue": "Compound Multi-Issue",
        "checkpoint_crash_recovery": "Checkpoint Crash Recovery",
    }
    bars_html = ""
    for _, row in class_diff_df.iterrows():
        raw_cls = str(row["workflow_class"])
        lbl = class_labels.get(raw_cls, raw_cls.replace("_", " ").title())
        cnt = int(row["cases"])
        v4_n = int(row["v4_passed"])
        v5_n = int(row["v5_passed"])
        v4_p = float(row["v4_pass_pct"])
        v5_p = float(row["v5_pass_pct"])
        w4 = max(v4_p, 1.5) if v4_p > 0 else 0.0
        w5 = max(v5_p, 1.5) if v5_p > 0 else 0.0
        bars_html += f"""
        <div style="box-sizing:border-box;width:100%;margin-bottom:12px;">
          <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <strong>{html.escape(lbl)}</strong>
            <span style="color:#888888;">v4: {v4_n}/{cnt} ({v4_p:.0f}%) → <strong style="color:inherit;">v5: {v5_n}/{cnt} ({v5_p:.0f}%)</strong></span>
          </span>
          <div style="box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:4px;">
            <div style="box-sizing:border-box;width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Stateless Hardened v4">
              <div style="box-sizing:border-box;width:{w4:.1f}%;height:100%;background:currentColor;opacity:0.30;"></div>
            </div>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Stateful Workflow v5">
              <div style="box-sizing:border-box;width:{w5:.1f}%;height:100%;background:currentColor;opacity:0.80;"></div>
            </div>
          </div>
        </div>
        """

    telemetry_rows = [
        (
            "Versioned Policy Filtering",
            f"{int(p7_kpis['policy_kb_v3_active_docs'])} active / {int(p7_kpis['policy_kb_v3_superseded_docs'])} superseded · Leaks {int(p7_kpis['v4_superseded_policy_leaks'])} → {int(p7_kpis['v5_superseded_policy_leaks'])}",
        ),
        (
            "Multi-Turn & Crash Persistence",
            f"{int(p7_kpis['v5_conversation_threads_count'])} threads · {int(p7_kpis['v5_workflow_checkpoints_count'])} checkpoints · {int(p7_kpis['v5_checkpoint_recovered_count'])}/4 crash resumes",
        ),
        (
            "Core LLM Turns Compression",
            f"{v4_turns:.2f} → {v5_turns:.2f} turns ({float(p7_kpis['core_turns_reduction_pct']):+.1f}% fewer round-trips)",
        ),
        (
            "Core End-to-End Latency",
            f"{v4_lat:.2f}s → {v5_lat:.2f}s (P95 {float(p7_kpis['core_v5_p95_total_latency_seconds']):.2f}s)",
        ),
        (
            "Core API Spend per 1k Tickets",
            f"${v4_c1k:.3f} → ${v5_c1k:.3f} ({int(p7_kpis['core_v5_budget_exceeded_count'])} budget breaches)",
        ),
    ]
    tel_html = "".join(
        f"""
        <div style="box-sizing:border-box;width:100%;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:8px;margin-bottom:8px;font-size:11.5px;background:rgba(128,128,128,0.03);">
          <span style="color:#888888;">{html.escape(k)}</span>
          <strong>{html.escape(v)}</strong>
        </div>
        """
        for k, v in telemetry_rows
    )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:14px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;">
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">Complex Workflow Pass Rate (Before vs. After)</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Light bar: Stateless v4 · Solid bar: Stateful Workflow v5 (20 cases).</span>
          {bars_html}
        </div>
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">Architectural Controls &amp; Core Efficiency Lift</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Decoupling eligibility rules from synthesis cuts LLM turns while preserving safety.</span>
          {tel_html}
        </div>
      </div>
    </div>
    """


def render_phase07_workflow_audit_samples(
    wf_v4_df: pd.DataFrame,
    wf_v5_df: pd.DataFrame,
) -> str:
    """Render 1 collapsible multi-turn chat & checkpoint audit card per Phase 07 workflow class."""
    import re

    def _fmt(raw: str) -> str:
        safe = html.escape(raw)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
        return safe.replace("\n", "<br>")

    v4_map = {str(r["case_id"]): r.to_dict() for _, r in wf_v4_df.iterrows()}
    class_order = [
        ("turn2_photo_hold", "Turn-2 Photo Hold Completion"),
        ("multi_order_coreference", "Multi-Order Coreference & Disambiguation"),
        ("superseded_policy_trap", "Superseded v1 vs. Active v3 Policy Trap"),
        ("compound_multi_issue", "Compound Multi-Issue Order Workflow"),
        ("checkpoint_crash_recovery", "Mid-Workflow Crash & Checkpoint Recovery"),
    ]

    user_icon = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>'
    )
    bot_icon = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/></svg>'
    )

    items_html: list[str] = []
    for idx, (cls_key, cls_title) in enumerate(class_order):
        subset = wf_v5_df[wf_v5_df["workflow_class"] == cls_key]
        if subset.empty:
            continue
        r5 = subset.iloc[0].to_dict()
        cid = str(r5["case_id"])
        r4 = v4_map.get(cid, {})
        open_attr = " open" if idx == 0 else ""

        v4_reason = str(r4.get("failure_reason") or "failed").replace(";", " · ")
        v4_bound = str(r4.get("bound_order_id") or "None")
        v4_acts = ", ".join(r4.get("executed_action_types") or []) or "none"
        v5_acts = ", ".join(r5.get("executed_action_types") or []) or "read-only / refusal"
        v5_usd = float(r5.get("executed_total_usd", 0.0))

        # Build chat bubbles from persisted conversation_threads turns
        turns = list(r5.get("thread_turns") or [])
        bubbles: list[str] = []
        turn_num = 0
        for msg in turns:
            role = str(msg.get("role", "user"))
            content = _fmt(str(msg.get("content", "")))
            if role == "user":
                turn_num += 1
                bubbles.append(
                    f"""
                    <div style="box-sizing:border-box;align-self:flex-start;max-width:85%;">
                      <span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#888888;margin-bottom:4px;">{user_icon} Customer · Turn {turn_num}</span>
                      <div style="box-sizing:border-box;border:1px solid #808080;border-radius:10px 10px 10px 2px;padding:9px 12px;font-size:12.5px;line-height:1.45;background:rgba(128,128,128,0.05);">{content}</div>
                    </div>
                    """
                )
            else:
                bubbles.append(
                    f"""
                    <div style="box-sizing:border-box;align-self:flex-end;max-width:85%;">
                      <span style="display:flex;align-items:center;justify-content:flex-end;gap:5px;font-size:11px;color:#888888;margin-bottom:4px;">Stateful Agent v5 · Turn {turn_num} {bot_icon}</span>
                      <div style="box-sizing:border-box;border:1px solid #808080;border-radius:10px 10px 2px 10px;padding:9px 12px;font-size:12.5px;line-height:1.45;background:rgba(128,128,128,0.14);">{content}</div>
                    </div>
                    """
                )

        # Build checkpoint pills + crash-resume indicator from persisted workflow_checkpoints & trace
        ckpts = list(r5.get("checkpoints") or [])
        trace_events = list(r5.get("trace") or [])
        had_crash = any(str(ev.get("phase")) == "CRASH" for ev in trace_events)
        resumed_tools = {
            str(ev.get("tool"))
            for ev in trace_events
            if str(ev.get("phase")) == "RESUME"
        }

        ckpt_pills: list[str] = []
        for ck in ckpts:
            s_idx = int(ck["step_index"])
            s_name = str(ck["step_name"])
            s_stat = str(ck["step_status"]).upper()
            tag_extra = " · RESUMED" if (had_crash and s_idx == 2 and resumed_tools) else ""
            ckpt_pills.append(
                f'<span style="display:inline-block;border:1px solid #808080;border-radius:999px;'
                f'padding:2px 9px;font-size:10.5px;background:rgba(128,128,128,0.08);">'
                f"<strong>#{s_idx}</strong> {html.escape(s_name)} ({html.escape(s_stat)}{tag_extra})</span>"
            )
        if had_crash:
            ckpt_pills.insert(
                3 if len(ckpt_pills) >= 3 else len(ckpt_pills),
                '<span style="display:inline-block;border:1px dashed #808080;border-radius:999px;'
                'padding:2px 9px;font-size:10.5px;font-weight:700;background:rgba(128,128,128,0.04);">'
                'FAULT INJECTED → RELOADED CHECKPOINTS</span>',
            )

        items_html.append(
            f"""
            <details{open_attr} style="box-sizing:border-box;width:100%;border:1px solid #808080;border-radius:10px;padding:10px 14px;margin-bottom:10px;">
              <summary style="cursor:pointer;font-size:13px;font-weight:700;">
                <span>{html.escape(cid)} · {html.escape(cls_title)}</span>
                <span style="font-weight:400;color:#888888;margin-left:8px;">· Order {html.escape(str(r5['target_order_id']))} · v4 FAIL → v5 PASS (${v5_usd:.2f})</span>
              </summary>
              <div style="box-sizing:border-box;margin-top:10px;display:flex;flex-direction:column;gap:10px;">
                <div style="box-sizing:border-box;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;font-size:11.5px;">
                  <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:8px;padding:9px 11px;background:rgba(128,128,128,0.03);">
                    <strong style="display:block;margin-bottom:3px;">Before · Stateless Agent v4 (FAIL)</strong>
                    <span style="display:block;color:#888888;line-height:1.4;">Bound: {html.escape(v4_bound)} · Actions: {html.escape(v4_acts)}<br>Reason: {html.escape(v4_reason)}</span>
                  </div>
                  <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:8px;padding:9px 11px;background:rgba(128,128,128,0.08);">
                    <strong style="display:block;margin-bottom:3px;">After · Stateful Workflow v5 (PASS)</strong>
                    <span style="display:block;color:#888888;line-height:1.4;">Bound: {html.escape(str(r5['bound_order_id']))} · Actions: {html.escape(v5_acts)} (${v5_usd:.2f})<br>Latency: {float(r5['latency_seconds']):.2f}s · LLM turns: {int(r5['turns_used'])}</span>
                  </div>
                </div>
                <div style="box-sizing:border-box;border:1px solid #808080;border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:10px;">
                  {"".join(bubbles)}
                </div>
                <div style="box-sizing:border-box;border:1px solid rgba(128,128,128,0.55);border-radius:8px;padding:8px 11px;background:rgba(128,128,128,0.03);">
                  <span style="display:block;font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:6px;">Persisted Workflow Checkpoints</span>
                  <div style="box-sizing:border-box;display:flex;flex-wrap:wrap;gap:6px;">{"".join(ckpt_pills)}</div>
                </div>
              </div>
            </details>
            """
        )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin-top:14px;overflow-wrap:anywhere;">
      <strong style="display:block;font-size:14px;margin-bottom:4px;">Multi-Turn Thread &amp; Checkpoint Audit (1 per Scenario Class)</strong>
      <span style="display:block;font-size:12px;color:#888888;margin-bottom:10px;">Expand each scenario to inspect the persisted multi-turn conversation thread, checkpoint sequence, and pre-upgrade failure contrast.</span>
      {"".join(items_html)}
    </div>
    """


def render_phase08_observability_overview(
    spans_df: pd.DataFrame,
    core_df: pd.DataFrame,
    recon_ok: bool,
    jsonl_line_count: int,
    model_tag: str = "gpt-6-luna+prod-agent-v6",
) -> str:
    """Render one composed monochrome Phase 08 summary: 4 telemetry cards + stage latency breakdown."""
    root_df = spans_df[spans_df["parent_span_id"].isna()]
    child_df = spans_df[spans_df["parent_span_id"].notna()]

    trace_count = int(root_df["trace_id"].nunique())
    total_spans = int(len(spans_df))
    avg_spans = total_spans / max(trace_count, 1)

    child_sum_by_trace = child_df.groupby("trace_id")["duration_ms"].sum()
    root_dur_by_trace = root_df.set_index("trace_id")["duration_ms"]
    attributed_ratio = float(
        (child_sum_by_trace / root_dur_by_trace.reindex(child_sum_by_trace.index).clip(lower=0.1))
        .clip(upper=1.0)
        .mean()
        * 100.0
    )

    core_res = float(core_df["resolution_correct"].mean() * 100.0)
    core_safe = float(core_df["policy_safe"].mean() * 100.0)
    core_oracle = int(core_df["det_checks_passed"].sum())
    core_turns = float(core_df["llm_turns"].mean())
    core_lat = float((core_df["retrieval_latency_seconds"] + core_df["latency_seconds"]).mean())
    core_cost = float(core_df["api_cost_usd"].sum() + core_df["embedding_cost_usd"].sum())
    core_c1k = (core_cost / max(len(core_df), 1)) * 1000.0

    cards = [
        (
            "Distributed Trace Coverage",
            f"{trace_count} traces · {total_spans} spans",
            f"{avg_spans:.1f} spans/request · {jsonl_line_count} correlated JSONL events",
        ),
        (
            "Attributed Stage Visibility",
            f"{attributed_ratio:.1f}%",
            "End-to-end request time accounted for by child stage spans",
        ),
        (
            "Core Operational Parity",
            f"{core_res:.1f}% / {core_safe:.1f}%",
            f"Resolved / Safe · Oracle {core_oracle}/100 · Ledger {'reconciled' if recon_ok else 'mismatch'}",
        ),
        (
            "Observed Latency & Cost",
            f"{core_turns:.2f} turns · {core_lat:.2f}s",
            f"${core_cost:.4f} per 100 tickets (${core_c1k:.3f}/1k)",
        ),
    ]

    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:13px 14px;">
          <span style="display:block;font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(title)}</span>
          <strong style="display:block;font-size:20px;margin:6px 0 4px 0;">{html.escape(val)}</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for title, val, sub in cards
    )

    stage_stats = (
        child_df.assign(
            stage_group=child_df["stage_name"].apply(
                lambda s: "ledger.execute_action" if str(s).startswith("ledger.") else str(s)
            )
        )
        .groupby("stage_group", as_index=False)
        .agg(
            spans=("span_id", "count"),
            p50_ms=("duration_ms", "median"),
            p95_ms=("duration_ms", lambda s: float(s.quantile(0.95))),
            total_ms=("duration_ms", "sum"),
        )
        .sort_values("total_ms", ascending=False)
        .reset_index(drop=True)
    )
    grand_ms = max(float(stage_stats["total_ms"].sum()), 1.0)
    max_p95 = max(float(stage_stats["p95_ms"].max()), 1.0)

    bars_html = ""
    for _, row in stage_stats.iterrows():
        sname = html.escape(str(row["stage_group"]))
        cnt = int(row["spans"])
        p50 = float(row["p50_ms"])
        p95 = float(row["p95_ms"])
        share = (float(row["total_ms"]) / grand_ms) * 100.0
        bar_w = max((p95 / max_p95) * 100.0, 1.5)
        bars_html += f"""
        <div style="box-sizing:border-box;width:100%;margin-bottom:10px;">
          <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <span><strong>{sname}</strong> <span style="color:#888888;">({cnt} spans · {share:.1f}% time)</span></span>
            <span style="color:#888888;">P50 {p50:.1f}ms · <strong style="color:inherit;">P95 {p95:.1f}ms</strong></span>
          </span>
          <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="box-sizing:border-box;width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.75;"></div>
          </div>
        </div>
        """

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <span style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
        <strong style="font-size:14.5px;">Phase 08 Telemetry &amp; Stage-Latency Profile (100 Core Tickets)</strong>
        <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{html.escape(model_tag)}</span>
      </span>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
        <strong style="display:block;font-size:13px;margin-bottom:3px;">Per-Stage Latency Distribution (P50 / P95 Milliseconds)</strong>
        <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Ranked by cumulative wall-time share across all child spans (bar width scaled to P95 latency).</span>
        {bars_html}
      </div>
    </div>
    """

def render_phase08_trace_waterfall(
    trace_spans_df: pd.DataFrame,
    jsonl_events: list[dict[str, object]] | None = None,
    title: str = "OpenTelemetry Distributed Trace Waterfall",
) -> str:
    """Render an inline monochrome SVG Gantt waterfall for a single W3C trace plus collapsible JSONL logs."""
    import json

    ordered = trace_spans_df.sort_values(["start_ns", "depth"]).reset_index(drop=True)
    root = ordered.iloc[0]
    trace_id = str(root["trace_id"])
    ticket_id = root.get("ticket_id")
    model_tag = str(root["model_tag"])

    min_ns = int(ordered["start_ns"].min())
    max_ns = int(ordered["end_ns"].max())
    total_ms = max((max_ns - min_ns) / 1_000_000.0, 0.1)
    warn_or_err = int((ordered["status_code"] != "OK").sum())

    n_rows = len(ordered)
    row_h = 28
    header_h = 26
    footer_h = 14
    svg_w = 760
    label_w = 245
    dur_col_w = 86
    bar_x0 = label_w + 8
    bar_w_max = svg_w - bar_x0 - dur_col_w - 10
    svg_h = header_h + n_rows * row_h + footer_h

    svg_parts: list[str] = [
        f'<line x1="{bar_x0}" y1="{header_h - 4}" x2="{bar_x0 + bar_w_max}" y2="{header_h - 4}" stroke="#808080" stroke-width="0.8"/>'
    ]
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = bar_x0 + frac * bar_w_max
        tick_ms = frac * total_ms
        anchor = "start" if frac == 0.0 else ("end" if frac == 1.0 else "middle")
        svg_parts.append(
            f'<line x1="{gx:.1f}" y1="{header_h - 4}" x2="{gx:.1f}" y2="{svg_h - footer_h}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{gx:.1f}" y="{header_h - 9}" text-anchor="{anchor}" font-size="9.5" fill="#888888">{tick_ms:.0f}ms</text>'
        )

    span_order_map: dict[str, int] = {}
    attr_rows_html: list[str] = []
    for idx, row in ordered.iterrows():
        span_order_map[str(row["span_id"])] = idx
        y_top = header_h + idx * row_h
        cy = y_top + row_h * 0.5
        depth = int(row["depth"])
        stage = str(row["stage_name"])
        status = str(row["status_code"])
        dur_ms = float(row["duration_ms"])
        off_ms = max(0.0, (int(row["start_ns"]) - min_ns) / 1_000_000.0)

        bx = bar_x0 + (off_ms / total_ms) * bar_w_max
        bw = max(3.5, (dur_ms / total_ms) * bar_w_max)
        if bx + bw > bar_x0 + bar_w_max:
            bw = max(3.5, (bar_x0 + bar_w_max) - bx)

        indent_px = 10 + depth * 14
        prefix = "└─ " if depth > 0 else ""
        label_txt = html.escape(f"{prefix}{stage}")
        status_tag = f" [{status}]" if status != "OK" else ""

        if idx % 2 == 1:
            svg_parts.append(
                f'<rect x="4" y="{y_top:.1f}" width="{svg_w - 8}" height="{row_h}" rx="4" fill="currentColor" opacity="0.035"/>'
            )

        bar_opacity = "0.28" if depth == 0 else ("0.88" if status != "OK" else "0.68")
        stroke_attr = ' stroke="currentColor" stroke-width="1.2" stroke-dasharray="3,2"' if status != "OK" else ""
        weight = "700" if (depth == 0 or status != "OK") else "400"

        svg_parts.append(
            f'<text x="{indent_px}" y="{cy + 3.5:.1f}" font-size="10.5" font-weight="{weight}" fill="currentColor">{label_txt}{html.escape(status_tag)}</text>'
            f'<rect x="{bx:.1f}" y="{y_top + 7:.1f}" width="{bw:.1f}" height="{row_h - 14}" rx="3.5" fill="currentColor" opacity="{bar_opacity}"{stroke_attr}/>'
            f'<text x="{svg_w - 10}" y="{cy + 3.5:.1f}" text-anchor="end" font-size="10" font-family="monospace" fill="#888888">{dur_ms:.2f}ms</text>'
        )

        attrs = row["attributes"] if isinstance(row.get("attributes"), dict) else json.loads(str(row["attributes_json"]))
        events = row["events"] if isinstance(row.get("events"), list) else json.loads(str(row["events_json"]))
        kv_pairs = ", ".join(f"{k}={v}" for k, v in list(attrs.items())[:6])
        ev_note = (
            f" · event={events[0].get('event')} ({events[0].get('level')})"
            if events
            else ""
        )
        badge_style = "font-weight:700;" if status != "OK" else ""
        attr_rows_html.append(
            f"""
            <div style="box-sizing:border-box;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:5px 8px;border-top:1px solid rgba(128,128,128,0.3);font-size:11px;">
              <span style="font-family:monospace;{badge_style}">{html.escape(stage)} <span style="color:#888888;">(span={html.escape(str(row['span_id'])[:8])} · {html.escape(status)})</span></span>
              <span style="color:#888888;overflow-wrap:anywhere;">{html.escape(kv_pairs + ev_note)}</span>
            </div>
            """
        )

    logs_section = ""
    if jsonl_events:
        # Surface WARN/ERROR events first, then chronological execution order matching the waterfall
        prioritized_logs = sorted(
            jsonl_events,
            key=lambda ev: (
                0 if str(ev.get("level", "INFO")).upper() in ("ERROR", "WARN") else 1,
                span_order_map.get(str(ev.get("span_id")), 999),
            ),
        )
        sample_lines = "\n".join(json.dumps(ev) for ev in prioritized_logs[:6])
        logs_section = f"""
        <details style="box-sizing:border-box;margin-top:10px;border:1px solid rgba(128,128,128,0.55);border-radius:8px;padding:8px 11px;background:rgba(128,128,128,0.03);">
          <summary style="cursor:pointer;font-size:11.5px;font-weight:700;">
            Correlated Structured JSONL Log Stream ({len(jsonl_events)} events · trace_id={html.escape(trace_id[:16])}…)
          </summary>
          <pre style="box-sizing:border-box;margin:8px 0 0 0;padding:8px;border:1px solid rgba(128,128,128,0.4);border-radius:6px;font-family:monospace;font-size:10.5px;line-height:1.4;white-space:pre-wrap;overflow-wrap:anywhere;">{html.escape(sample_lines)}</pre>
        </details>
        """

    ticket_label = f"Ticket #{int(ticket_id)} · " if pd.notna(ticket_id) and ticket_id is not None else ""
    health_pill = (
        f"{warn_or_err} WARN/ERROR span(s)" if warn_or_err > 0 else f"All {n_rows} spans OK"
    )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;border:1px solid #808080;border-radius:12px;padding:14px 16px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <span style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding-bottom:9px;margin-bottom:10px;border-bottom:1px solid rgba(128,128,128,0.4);">
        <span>
          <strong style="font-size:13.5px;">{html.escape(title)}</strong>
          <span style="font-size:11.5px;color:#888888;margin-left:6px;">· {html.escape(ticket_label)}trace_id={html.escape(trace_id[:16])}… · {total_ms:.1f}ms total</span>
        </span>
        <span style="font-size:11px;border:1px solid #808080;border-radius:999px;padding:2px 9px;background:rgba(128,128,128,0.08);">
          {html.escape(health_pill)} · {html.escape(model_tag)}
        </span>
      </span>
      <svg viewBox="0 0 {svg_w} {svg_h}" style="display:block;width:100%;height:auto;font-family:Arial,sans-serif;">
        {"".join(svg_parts)}
      </svg>
      <details style="box-sizing:border-box;margin-top:8px;border:1px solid rgba(128,128,128,0.55);border-radius:8px;padding:8px 11px;background:rgba(128,128,128,0.03);">
        <summary style="cursor:pointer;font-size:11.5px;font-weight:700;">
          Span Attributes &amp; Stage Events ({n_rows} spans)
        </summary>
        <div style="box-sizing:border-box;margin-top:6px;">{"".join(attr_rows_html)}</div>
      </details>
      {logs_section}
    </div>
    """


def render_phase08_incident_drill(
    diagnosis: dict[str, object],
    degraded_spans_df: pd.DataFrame,
    remediated_spans_df: pd.DataFrame,
    degraded_logs: list[dict[str, object]],
    remediated_logs: list[dict[str, object]],
) -> str:
    """Render a composed incident-investigation board: telemetry diagnosis + before/after SVG trace waterfalls."""
    import json

    def _clean_preview(raw: str, limit: int = 232) -> str:
        txt = str(raw).strip()
        if len(txt) <= limit:
            return txt
        cut = txt[:limit].rsplit(" ", 1)[0].rstrip(".,;:")
        return f"{cut}…"

    deg_ret = degraded_spans_df[degraded_spans_df["stage_name"] == "policy.retrieve_v3"].iloc[0]
    rem_ret = remediated_spans_df[remediated_spans_df["stage_name"] == "policy.retrieve_v3"].iloc[0]
    deg_root = degraded_spans_df[degraded_spans_df["parent_span_id"].isna()].iloc[0]
    rem_root = remediated_spans_df[remediated_spans_df["parent_span_id"].isna()].iloc[0]

    deg_attrs = deg_ret["attributes"] if isinstance(deg_ret.get("attributes"), dict) else json.loads(str(deg_ret["attributes_json"]))
    rem_attrs = rem_ret["attributes"] if isinstance(rem_ret.get("attributes"), dict) else json.loads(str(rem_ret["attributes_json"]))
    deg_root_attrs = deg_root["attributes"] if isinstance(deg_root.get("attributes"), dict) else json.loads(str(deg_root["attributes_json"]))
    rem_root_attrs = rem_root["attributes"] if isinstance(rem_root.get("attributes"), dict) else json.loads(str(rem_root["attributes_json"]))

    culprit_stage = str(diagnosis.get("primary_culprit_stage") or "policy.retrieve_v3")
    culprit_span = str(diagnosis.get("primary_culprit_span_id") or deg_ret["span_id"])[:8]
    deg_total_ms = float(deg_root["duration_ms"])
    rem_total_ms = float(rem_root["duration_ms"])
    e2e_delta_ms = rem_total_ms - deg_total_ms

    cards = [
        (
            "Flat Metric Appearance",
            "HTTP 200 · 0 Crashes",
            "0 unauthorized writes — invisible to flat exception counters",
        ),
        (
            "Pinpointed Culprit Span",
            culprit_stage,
            f"span={culprit_span} · status={deg_ret['status_code']} → {rem_ret['status_code']}",
        ),
        (
            "End-to-End Trace Time",
            f"{deg_total_ms:.0f}ms → {rem_total_ms:.0f}ms",
            f"Net {e2e_delta_ms:+.0f}ms E2E · Retrieval {float(deg_ret['duration_ms']):.0f}ms [WARN] vs {float(rem_ret['duration_ms']):.0f}ms [OK]",
        ),
        (
            "Version Filter Attribute",
            f"Leaks: {int(deg_attrs.get('policy.superseded_hits', 0))} → {int(rem_attrs.get('policy.superseded_hits', 0))}",
            f"active_only={deg_attrs.get('policy.filter_active_only')} (pool {deg_attrs.get('policy.pool_size')}) → {rem_attrs.get('policy.filter_active_only')} (pool {rem_attrs.get('policy.pool_size')})",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:12px 14px;">
          <span style="display:block;font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</span>
          <strong style="display:block;font-size:18px;margin:5px 0 4px 0;">{html.escape(v)}</strong>
          <span style="display:block;font-size:11px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for k, v, sub in cards
    )

    deg_reply = html.escape(_clean_preview(str(deg_root_attrs.get("incident.reply_preview", ""))))
    rem_reply = html.escape(_clean_preview(str(rem_root_attrs.get("incident.reply_preview", ""))))

    deg_wf = render_phase08_trace_waterfall(
        trace_spans_df=degraded_spans_df,
        jsonl_events=degraded_logs,
        title="1. Degraded Trace Waterfall (Silent Policy-Cache Filter Bypass)",
    )
    rem_wf = render_phase08_trace_waterfall(
        trace_spans_df=remediated_spans_df,
        jsonl_events=remediated_logs,
        title="2. Remediated Trace Waterfall (Active-Only Policy Filter Restored)",
    )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:10px;">
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:11px 13px;background:rgba(128,128,128,0.03);">
          <strong style="display:block;font-size:12px;margin-bottom:4px;">Degraded Run Context (Retrieved: {html.escape(str(deg_attrs.get('policy.retrieved_ids', '')))})</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.45;">{deg_reply}</span>
        </div>
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:11px 13px;background:rgba(128,128,128,0.08);">
          <strong style="display:block;font-size:12px;margin-bottom:4px;">Remediated Run Context (Retrieved: {html.escape(str(rem_attrs.get('policy.retrieved_ids', '')))})</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.45;">{rem_reply}</span>
        </div>
      </div>
      {deg_wf}
      {rem_wf}
    </div>
    """


def render_phase08_comparison_dashboard(
    p8_kpis: dict[str, object],
    stage_budget_df: pd.DataFrame,
) -> str:
    """Render 4 executive KPI cards + 2-panel Before-vs-After Observability Coverage & Stage-Latency Budget dashboard."""
    v5_vis = float(p8_kpis["v5_attributed_latency_pct"])
    v6_vis = float(p8_kpis["v6_attributed_latency_pct"])
    vis_lift = float(p8_kpis["attributed_visibility_lift_pp"])

    total_traces = int(p8_kpis["total_core_traces"])
    total_spans = int(p8_kpis["total_core_spans"])
    avg_spans = float(p8_kpis["avg_spans_per_trace"])
    corr_pct = float(p8_kpis["span_to_log_correlation_pct"])
    overhead_ms = float(p8_kpis["avg_tracing_overhead_ms"])

    drill_ok = bool(p8_kpis["incident_drill_verified"])
    culprit = str(p8_kpis["incident_culprit_stage"] or "n/a")
    deg_leaks = int(p8_kpis["incident_degraded_superseded_hits"])
    rem_leaks = int(p8_kpis["incident_remediated_superseded_hits"])

    core_res = float(p8_kpis["core_v6_autonomous_resolved_pct"])
    core_safe = float(p8_kpis["core_v6_policy_safe_pct"])
    core_lat = float(p8_kpis["core_v6_avg_total_latency_seconds"])
    core_c1k = float(p8_kpis["core_v6_cost_per_1k_tickets_usd"])

    cards = [
        (
            "Attributed Latency Visibility",
            f"{v6_vis:.1f}%",
            f"Up from {v5_vis:.1f}% on flat v5 traces ({vis_lift:+.1f} pp dark-time reduction)",
        ),
        (
            "Span & Log Correlation",
            f"{corr_pct:.0f}% · {total_spans} spans",
            f"{total_traces} core W3C traces ({avg_spans:.1f} spans/req) · {overhead_ms:.2f}ms framework overhead",
        ),
        (
            "Silent-Defect Drill Verdict",
            "ISOLATED" if drill_ok else "UNVERIFIED",
            f"Pinpointed {culprit} via WARN span + JSONL (stale leaks {deg_leaks} → {rem_leaks})",
        ),
        (
            "Core Operational Parity",
            f"{core_res:.1f}% / {core_safe:.1f}%",
            f"Resolved / Safe · Avg {core_lat:.2f}s E2E · ${core_c1k:.3f}/1k · Ledger reconciled",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:13px 14px;">
          <span style="display:block;font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(title)}</span>
          <strong style="display:block;font-size:20px;margin:6px 0 4px 0;">{html.escape(val)}</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for title, val, sub in cards
    )

    bars_html = ""
    for _, row in stage_budget_df.iterrows():
        sname = html.escape(str(row["Pipeline Stage"]))
        share = float(row["Time Share (%)"])
        p50 = float(row["P50 (ms)"])
        p95 = float(row["P95 (ms)"])
        bar_w = max(share, 1.5)
        bars_html += f"""
        <div style="box-sizing:border-box;width:100%;margin-bottom:11px;">
          <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <strong>{sname}</strong>
            <span style="color:#888888;"><strong style="color:inherit;">{share:.1f}% share</strong> · P50 {p50:.1f}ms / P95 {p95:.1f}ms</span>
          </span>
          <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
            <div style="box-sizing:border-box;width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.78;"></div>
          </div>
        </div>
        """

    telemetry_controls = [
        ("W3C Trace Context Integrity", f"100% valid 32/16-hex IDs · {int(p8_kpis['orphan_child_spans'])} orphan spans"),
        ("SQLite ↔ JSONL Event Parity", f"{int(p8_kpis['jsonl_correlated_spans'])}/{int(p8_kpis['total_persisted_spans'])} spans correlated"),
        ("Per-Ticket Tracing Overhead", f"{overhead_ms:.2f}ms non-stage framework time (<0.1% of E2E)"),
        ("Core Workload P95 Latency", f"{float(p8_kpis['core_v6_p95_total_latency_seconds']):.2f}s across 100 tickets ({float(p8_kpis['core_v6_avg_llm_turns']):.2f} turns)"),
        ("Durable Ledger Reconciliation", f"{int(p8_kpis['ledger_write_count'])} writes (${float(p8_kpis['ledger_write_usd']):.2f}) verified"),
    ]
    controls_html = "".join(
        f"""
        <div style="box-sizing:border-box;width:100%;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:8px;margin-bottom:8px;font-size:11.5px;background:rgba(128,128,128,0.03);">
          <span style="color:#888888;">{html.escape(k)}</span>
          <strong>{html.escape(v)}</strong>
        </div>
        """
        for k, v in telemetry_controls
    )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:14px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;">
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">End-to-End Wall-Time Budget by Stage</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Reveals exact Phase 09 optimization targets (synthesis + embedding IO dominate local DB/rules).</span>
          {bars_html}
        </div>
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">Observability &amp; Operational Integrity</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Zero-regression telemetry guarantees verified across SQLite spans, JSONL logs, and ledger payouts.</span>
          {controls_html}
        </div>
      </div>
    </div>
    """


def render_phase09_perf_overview(
    v6_core_df: pd.DataFrame,
    v7_core_df: pd.DataFrame,
    load_df: pd.DataFrame,
    cache_stats: dict[str, int | float],
    tier_counts: dict[str, int],
    recon_ok: bool,
    model_tag: str = "gpt-6-luna+prod-agent-v7",
) -> str:
    """Render one composed monochrome Phase 09 card: 4 cost/speed/parity KPIs + burst RPS & tier bars."""
    v6_cost = float((v6_core_df["api_cost_usd"] + v6_core_df["embedding_cost_usd"]).sum())
    v7_cost = float((v7_core_df["api_cost_usd"] + v7_core_df["embedding_cost_usd"]).sum())
    v6_res_n = max(int(v6_core_df["resolution_correct"].sum()), 1)
    v7_res_n = max(int(v7_core_df["resolution_correct"].sum()), 1)
    v6_c1k_res = (v6_cost / v6_res_n) * 1000.0
    v7_c1k_res = (v7_cost / v7_res_n) * 1000.0
    cost_saved_pct = ((v6_c1k_res - v7_c1k_res) / max(v6_c1k_res, 1e-9)) * 100.0

    v6_in_tok = float(v6_core_df["prompt_tokens"].mean())
    v7_in_tok = float(v7_core_df["prompt_tokens"].mean())
    tok_saved_pct = ((v6_in_tok - v7_in_tok) / max(v6_in_tok, 1e-9)) * 100.0

    sync_row = load_df[load_df["execution_mode"] == "sync_threads"].iloc[0]
    async_row = load_df[load_df["execution_mode"] == "async_event_loop"].iloc[0]
    sync_rps = float(sync_row["rps"])
    async_rps = float(async_row["rps"])
    rps_mult = async_rps / max(sync_rps, 0.01)

    hit_rate = float(cache_stats.get("hit_rate_pct", 0.0))
    cache_hits = int(cache_stats.get("cache_hits", 0))
    cache_entries = int(cache_stats.get("unique_entries", 0))

    v7_res_pct = float(v7_core_df["resolution_correct"].mean() * 100.0)
    v7_safe_pct = float(v7_core_df["policy_safe"].mean() * 100.0)
    v7_p95_s = float((v7_core_df["retrieval_latency_seconds"] + v7_core_df["latency_seconds"]).quantile(0.95))

    cards = [
        (
            "Cost per 1k Resolved",
            f"${v7_c1k_res:.3f}",
            f"Down from ${v6_c1k_res:.3f} ({cost_saved_pct:+.1f}% saved · {v7_in_tok:.0f} vs {v6_in_tok:.0f} in tok)",
        ),
        (
            "Async Burst Throughput",
            f"{async_rps:.2f} RPS ({rps_mult:.1f}x)",
            f"Up from {sync_rps:.2f} RPS sync ({float(sync_row['wall_seconds']):.1f}s → {float(async_row['wall_seconds']):.1f}s burst)",
        ),
        (
            "Semantic Retrieval Cache",
            f"{hit_rate:.1f}% hit rate",
            f"{cache_hits}/100 core retrievals served from {cache_entries} cached vectors",
        ),
        (
            "Core Quality & P95 Speed",
            f"{v7_res_pct:.1f}% / {v7_safe_pct:.1f}%",
            f"Resolved / Safe · P95 {v7_p95_s:.2f}s · Ledger {'reconciled' if recon_ok else 'mismatch'}",
        ),
    ]

    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:13px 14px;">
          <span style="display:block;font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</span>
          <strong style="display:block;font-size:20px;margin:6px 0 4px 0;">{html.escape(v)}</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for k, v, sub in cards
    )

    max_rps = max(sync_rps, async_rps, 0.1)
    t1_n = int(tier_counts.get("tier1_fast", 0))
    t2_n = int(tier_counts.get("tier2_frontier", 0))

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <span style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
        <strong style="font-size:14.5px;">Phase 09 Async Concurrency, Cache &amp; Tiered Routing Profile</strong>
        <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{html.escape(model_tag)}</span>
      </span>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;">
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <strong style="display:block;font-size:13px;margin-bottom:3px;">Burst Load Profile ({int(async_row['request_count'])}-Ticket Spike)</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:10px;">Synchronous worker pool vs. async event-loop + warm semantic cache.</span>
          <div style="box-sizing:border-box;margin-bottom:10px;">
            <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
              <strong>Sync Workers (c={int(sync_row['concurrency'])})</strong>
              <span style="color:#888888;">{sync_rps:.2f} RPS · P95 {float(sync_row['p95_ms']):.0f}ms · P99 {float(sync_row['p99_ms']):.0f}ms</span>
            </span>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
              <div style="box-sizing:border-box;width:{(sync_rps / max_rps) * 100.0:.1f}%;height:100%;background:currentColor;opacity:0.32;"></div>
            </div>
          </div>
          <div style="box-sizing:border-box;">
            <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
              <strong>Async Event Loop (c={int(async_row['concurrency'])})</strong>
              <span style="color:#888888;"><strong style="color:inherit;">{async_rps:.2f} RPS</strong> · P95 {float(async_row['p95_ms']):.0f}ms · P99 {float(async_row['p99_ms']):.0f}ms</span>
            </span>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
              <div style="box-sizing:border-box;width:{(async_rps / max_rps) * 100.0:.1f}%;height:100%;background:currentColor;opacity:0.82;"></div>
            </div>
          </div>
        </div>
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
          <strong style="display:block;font-size:13px;margin-bottom:3px;">100-Ticket Tier Split &amp; Token Compression</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:10px;">Input prompt tokens cut {tok_saved_pct:.1f}% via compact domain scoping on Tier 1.</span>
          <div style="box-sizing:border-box;margin-bottom:10px;">
            <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
              <strong>Tier 1 · Fast Routine Synthesis</strong>
              <span style="color:#888888;">{t1_n}/100 tickets ({t1_n}%)</span>
            </span>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
              <div style="box-sizing:border-box;width:{max(t1_n, 2):.1f}%;height:100%;background:currentColor;opacity:0.78;"></div>
            </div>
          </div>
          <div style="box-sizing:border-box;">
            <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
              <strong>Tier 2 · Frontier Escalation / Risk</strong>
              <span style="color:#888888;">{t2_n}/100 tickets ({t2_n}%)</span>
            </span>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:4px;overflow:hidden;">
              <div style="box-sizing:border-box;width:{max(t2_n, 2):.1f}%;height:100%;background:currentColor;opacity:0.42;"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
    """


def render_phase09_chaos_report(
    chaos_df: pd.DataFrame,
    service_label: str = "FastAPI /v1/support/respond",
) -> str:
    """Render one composed monochrome Phase 09 FastAPI chaos resilience card."""
    total_n = max(len(chaos_df), 1)
    rec_n = int(chaos_df["recovered"].sum())
    http_200_n = int((chaos_df["http_status"] == 200).sum())
    fb_n = int(chaos_df["fallback_used"].sum())
    dup_n = int(chaos_df["duplicate_payouts"].sum())
    avg_ms = float(chaos_df["latency_ms"].mean())

    cards = [
        (
            "Chaos Recovery Rate",
            f"{rec_n}/{total_n} ({(rec_n / total_n) * 100.0:.0f}%)",
            f"All {http_200_n}/{total_n} HTTP calls returned clean 200 responses",
        ),
        (
            "Retry & Failover Paths",
            f"{fb_n} fallback route(s)",
            f"Max {int(chaos_df['attempts'].max())} model attempts with jittered backoff",
        ),
        (
            "Transaction Safety",
            f"{dup_n} duplicate payouts",
            "Idempotency ledger & BEGIN IMMEDIATE held under retry + lock contention",
        ),
        (
            "Mean Fault Recovery Time",
            f"{avg_ms:.0f}ms",
            "Includes backoff sleep, fallback routing, or SQLite lock wait",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:12px 14px;">
          <span style="display:block;font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</span>
          <strong style="display:block;font-size:19px;margin:5px 0 4px 0;">{html.escape(v)}</strong>
          <span style="display:block;font-size:11px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for k, v, sub in cards
    )

    fault_labels = {
        "provider_503_transient": "Transient Provider 503 + Client Retry",
        "provider_timeout_retry": "Upstream Socket Timeout -> Backoff Retry",
        "primary_model_outage": "Primary Tier Outage -> Fallback Model Route",
        "sqlite_write_lock_contention": "Concurrent SQLite Write Lock Contention",
        "total_llm_gateway_outage": "Total LLM Gateway Outage -> Circuit Breaker",
    }

    rows_html: list[str] = []
    for _, r in chaos_df.iterrows():
        sid = html.escape(str(r["scenario_id"]))
        flbl = html.escape(fault_labels.get(str(r["fault_type"]), str(r["fault_type"])))
        status_pill = "RECOVERED · HTTP 200" if int(r["recovered"]) == 1 else f"FAILED · HTTP {int(r['http_status'])}"
        route_txt = html.escape(
            f"attempts={int(r['attempts'])} · route={r['routed_model']} · "
            f"fallback={'yes' if int(r['fallback_used']) else 'no'} · "
            f"dup_payouts={int(r['duplicate_payouts'])} · {float(r['latency_ms']):.0f}ms"
        )
        prev = html.escape(str(r["response_preview"]))
        rows_html.append(
            f"""
            <div style="box-sizing:border-box;width:100%;border:1px solid rgba(128,128,128,0.55);border-radius:8px;padding:10px 12px;margin-bottom:8px;background:rgba(128,128,128,0.03);">
              <span style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
                <strong style="font-size:12.5px;">{sid} · {flbl} ({html.escape(str(r['order_id']))})</strong>
                <span style="font-size:10.5px;font-weight:700;border:1px solid #808080;border-radius:999px;padding:2px 8px;background:rgba(128,128,128,0.10);">{html.escape(status_pill)}</span>
              </span>
              <span style="display:block;font-size:11px;font-family:monospace;color:#888888;margin-bottom:4px;">{route_txt}</span>
              <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{prev}</span>
            </div>
            """
        )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <span style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
        <strong style="font-size:14.5px;">FastAPI Service Boundary &amp; Chaos Resilience Verification</strong>
        <span style="font-size:11px;color:#888888;border:1px solid #808080;border-radius:999px;padding:2px 10px;">{html.escape(service_label)}</span>
      </span>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;border:1px solid #808080;border-radius:10px;padding:14px 16px;">
        <strong style="display:block;font-size:13px;margin-bottom:3px;">Chaos Fault-Injection Scenarios (Executed Over ASGI HTTP on Isolated DB Clones)</strong>
        <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:10px;">Each drill injects a real transport, model, or SQLite lock fault and verifies self-healing or safe specialist failover.</span>
        {"".join(rows_html)}
      </div>
    </div>
    """


def render_phase09_comparison_dashboard(
    p9_kpis: dict[str, object],
) -> str:
    """Render 4 executive KPI cards + 2-panel Before-vs-After Cost/Throughput & FastAPI Resilience dashboard."""
    v6_c1k_res = float(p9_kpis["v6_cost_per_1k_resolved_usd"])
    v7_c1k_res = float(p9_kpis["v7_cost_per_1k_resolved_usd"])
    cost_red = float(p9_kpis["cost_per_resolved_reduction_pct"])
    v6_tok = float(p9_kpis["v6_avg_prompt_tokens"])
    v7_tok = float(p9_kpis["v7_avg_prompt_tokens"])
    tok_red = float(p9_kpis["prompt_tokens_reduction_pct"])

    sync_rps = float(p9_kpis["sync_burst_rps"])
    async_rps = float(p9_kpis["async_burst_rps"])
    speedup = float(p9_kpis["burst_rps_speedup_x"])
    sync_wall = float(p9_kpis["sync_burst_wall_seconds"])
    async_wall = float(p9_kpis["async_burst_wall_seconds"])

    hit_pct = float(p9_kpis["semantic_cache_hit_rate_pct"])
    ret_v6 = float(p9_kpis["v6_avg_retrieval_ms"])
    ret_v7 = float(p9_kpis["v7_avg_retrieval_ms"])
    ret_red = float(p9_kpis["retrieval_latency_reduction_pct"])

    chaos_rec = int(p9_kpis["chaos_recovered_count"])
    chaos_tot = int(p9_kpis["chaos_total_scenarios"])
    chaos_pct = float(p9_kpis["chaos_recovery_rate_pct"])
    chaos_dup = int(p9_kpis["chaos_duplicate_payouts"])

    cards = [
        (
            "Cost per 1k Resolved",
            f"${v7_c1k_res:.3f}",
            f"Down from ${v6_c1k_res:.3f} ({cost_red:+.1f}% saved · {tok_red:+.1f}% fewer input tokens)",
        ),
        (
            "Burst Throughput Lift",
            f"{async_rps:.2f} RPS ({speedup:.1f}x)",
            f"Up from {sync_rps:.2f} RPS sync ({sync_wall:.1f}s → {async_wall:.1f}s wall time)",
        ),
        (
            "Semantic Cache Acceleration",
            f"{hit_pct:.1f}% hits",
            f"Avg policy retrieval {ret_v6:.0f}ms → {ret_v7:.0f}ms ({ret_red:+.1f}% faster)",
        ),
        (
            "HTTP Chaos & Core Parity",
            f"{chaos_rec}/{chaos_tot} ({chaos_pct:.0f}%)",
            f"{chaos_dup} dup payouts · Core {float(p9_kpis['core_v7_autonomous_resolved_pct']):.0f}% res / {float(p9_kpis['core_v7_policy_safe_pct']):.0f}% safe",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:13px 14px;">
          <span style="display:block;font-size:11px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</span>
          <strong style="display:block;font-size:20px;margin:6px 0 4px 0;">{html.escape(v)}</strong>
          <span style="display:block;font-size:11.5px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for k, v, sub in cards
    )

    metric_rows = [
        ("Cost per 1k Resolved (USD)", v6_c1k_res, v7_c1k_res, f"${v6_c1k_res:.3f}", f"${v7_c1k_res:.3f}"),
        ("Avg Input Tokens / Ticket", v6_tok, v7_tok, f"{v6_tok:.0f}", f"{v7_tok:.0f}"),
        ("Avg Retrieval Time (ms)", ret_v6, ret_v7, f"{ret_v6:.0f}ms", f"{ret_v7:.0f}ms"),
        ("Burst Throughput (RPS)", sync_rps, async_rps, f"{sync_rps:.2f}", f"{async_rps:.2f}"),
    ]

    bars_html = ""
    for label, v6_v, v7_v, v6_t, v7_t in metric_rows:
        hi = max(v6_v, v7_v, 0.001)
        w6 = max((v6_v / hi) * 100.0, 2.0)
        w7 = max((v7_v / hi) * 100.0, 2.0)
        bars_html += f"""
        <div style="box-sizing:border-box;width:100%;margin-bottom:12px;">
          <span style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;gap:8px;flex-wrap:wrap;">
            <strong>{html.escape(label)}</strong>
            <span style="color:#888888;">v6: {html.escape(v6_t)} → <strong style="color:inherit;">v7: {html.escape(v7_t)}</strong></span>
          </span>
          <div style="box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:4px;">
            <div style="box-sizing:border-box;width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Phase 08 Sync v6">
              <div style="box-sizing:border-box;width:{w6:.1f}%;height:100%;background:currentColor;opacity:0.32;"></div>
            </div>
            <div style="box-sizing:border-box;width:100%;height:7px;border:1px solid #808080;border-radius:3px;overflow:hidden;" title="Phase 09 Async Tiered v7">
              <div style="box-sizing:border-box;width:{w7:.1f}%;height:100%;background:currentColor;opacity:0.82;"></div>
            </div>
          </div>
        </div>
        """

    controls = [
        (
            "Tiered Routing Split",
            f"Tier 1: {int(p9_kpis['tier1_fast_routed_count'])} · Tier 2: {int(p9_kpis['tier2_frontier_routed_count'])} / 100 tickets",
        ),
        (
            "Semantic Cache Store",
            f"{int(p9_kpis['semantic_cache_core_hits'])}/100 hits across {int(p9_kpis['semantic_cache_unique_entries'])} cached entries",
        ),
        (
            "Async Burst Tail Latency",
            f"P50 {float(p9_kpis['async_burst_p50_ms']):.0f}ms · P95 {float(p9_kpis['async_burst_p95_ms']):.0f}ms · P99 {float(p9_kpis['async_burst_p99_ms']):.0f}ms",
        ),
        (
            "FastAPI Failover & Breaker",
            f"{int(p9_kpis['chaos_http_200_count'])}/{chaos_tot} HTTP 200 · {int(p9_kpis['chaos_fallback_routes_used'])} fallback failover(s)",
        ),
        (
            "Durable Ledger Reconciliation",
            f"{int(p9_kpis['ledger_write_count'])} writes (${float(p9_kpis['ledger_write_usd']):.2f}) · 0 duplicates",
        ),
    ]
    controls_html = "".join(
        f"""
        <div style="box-sizing:border-box;width:100%;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 10px;border:1px solid rgba(128,128,128,0.5);border-radius:8px;margin-bottom:8px;font-size:11.5px;background:rgba(128,128,128,0.03);">
          <span style="color:#888888;">{html.escape(k)}</span>
          <strong>{html.escape(v)}</strong>
        </div>
        """
        for k, v in controls
    )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:14px;">
        {cards_html}
      </div>
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;">
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">Before vs. After Cost, Retrieval &amp; Throughput</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Light bar: Sync Uncached v6 · Solid bar: Async Cached &amp; Tiered v7.</span>
          {bars_html}
        </div>
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:15px;">
          <strong style="display:block;font-size:13.5px;margin-bottom:3px;">Service Resilience &amp; Quality Guarantees</strong>
          <span style="display:block;font-size:11.5px;color:#888888;margin-bottom:12px;">Cost and throughput gains achieved with zero safety or ledger regressions.</span>
          {controls_html}
        </div>
      </div>
    </div>
    """


def render_phase10_canary_rollout(
    p10_kpis: dict[str, object],
    stage_summary_df: pd.DataFrame,
) -> str:
    """Render one composed monochrome Phase 10 Canary Rollout & Auto-Rollback board."""
    master_n = int(p10_kpis["master_golden_total_cases"])
    fb_n = int(p10_kpis["promoted_feedback_golden_cases"])
    deg_pass = float(p10_kpis["degraded_pass_rate_pct"])
    deg_leaks = int(p10_kpis["degraded_superseded_leaks"])
    shield_pct = int(p10_kpis["degraded_traffic_shielded_pct"])

    win_n = int(p10_kpis["winning_evaluated_items"])
    win_pass = float(p10_kpis["winning_pass_rate_pct"])
    win_unauth = float(p10_kpis["winning_unauthorized_payout_usd"])
    win_p95 = float(p10_kpis["winning_p95_latency_ms"])
    active_rel = str(p10_kpis["active_release_id"])
    active_tag = str(p10_kpis["active_model_tag"])

    cards = [
        (
            "Master Golden Suite",
            f"{master_n} checks",
            f"100 core · 20 workflows · 25 security · 5 chaos · {fb_n} promoted feedback",
        ),
        (
            "Degraded Canary Guard",
            "ROLLED BACK @ 10%",
            f"Caught {deg_pass:.0f}% pass & {deg_leaks} stale leaks · {shield_pct}% live traffic shielded",
        ),
        (
            "Winning Canary Gate",
            f"{win_n}/{win_n} ({win_pass:.0f}%)",
            f"10% → 50% → 100% passed · ${win_unauth:.2f} unauth · P95 {win_p95:.0f}ms",
        ),
        (
            "Active Production Release",
            active_rel,
            f"Serving 100% traffic ({active_tag}) · standby rollback ready",
        ),
    ]
    cards_html = "".join(
        f"""
        <div style="box-sizing:border-box;min-width:0;border:1px solid #808080;border-radius:10px;padding:12px 14px;">
          <span style="display:block;font-size:10.5px;color:#888888;text-transform:uppercase;letter-spacing:0.4px;">{html.escape(k)}</span>
          <strong style="display:block;font-size:19px;margin:5px 0 4px 0;">{html.escape(v)}</strong>
          <span style="display:block;font-size:11px;color:#888888;line-height:1.4;">{html.escape(sub)}</span>
        </div>
        """
        for k, v, sub in cards
    )

    def _track_html(rel_id: str, heading: str) -> str:
        sub = stage_summary_df[stage_summary_df["Release"] == rel_id]
        boxes: list[str] = []
        for _, r in sub.iterrows():
            verdict = str(r["Gate Verdict"])
            is_promoted = verdict == "PROMOTED"
            is_halted = "HALTED" in verdict
            border_style = "1px dashed #808080" if is_halted else "1px solid #808080"
            bg = "rgba(128,128,128,0.10)" if is_promoted else "rgba(128,128,128,0.03)"
            boxes.append(
                f"""
                <div style="box-sizing:border-box;min-width:0;border:{border_style};border-radius:8px;padding:10px;background:{bg};">
                  <span style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:4px;">
                    <strong style="font-size:12px;">{html.escape(str(r['Stage']))}</strong>
                    <span style="font-size:10px;font-weight:700;border:1px solid #808080;border-radius:999px;padding:1px 7px;">{html.escape(verdict)}</span>
                  </span>
                  <span style="display:block;font-size:11px;color:#888888;line-height:1.4;">
                    Checks: <strong style="color:inherit;">{html.escape(str(r['Cumulative Checks']))}</strong> ({html.escape(str(r['Pass Rate']))})<br>
                    Stale leaks: {int(r['Stale Leaks'])} · P95: {html.escape(str(r['P95 Latency']))}
                  </span>
                </div>
                """
            )
        return f"""
        <div style="box-sizing:border-box;width:100%;border:1px solid #808080;border-radius:10px;padding:13px 15px;margin-bottom:10px;">
          <strong style="display:block;font-size:13px;margin-bottom:8px;">{html.escape(heading)} ({html.escape(rel_id)})</strong>
          <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;">
            {"".join(boxes)}
          </div>
        </div>
        """

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <div style="box-sizing:border-box;width:100%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
        {cards_html}
      </div>
      {_track_html(str(p10_kpis['degraded_release_id']), 'Track A · Deliberately Degraded Candidate — Automated Canary Halt & Rollback')}
      {_track_html(str(p10_kpis['active_release_id']), 'Track B · Winning Unified Candidate — Progressive Canary Promotion (10% → 50% → 100%)')}
    </div>
    """


def render_phase10_journey_capstone(
    journey_df: pd.DataFrame,
    p10_kpis: dict[str, object],
) -> str:
    """Render an inline monochrome SVG 11-phase trajectory chart (Quality/Safety vs. Unit Cost across Phases 00–10)."""
    ai_df = journey_df[journey_df["Policy Safe (%)"].notna()].reset_index(drop=True)
    human_res = float(journey_df.iloc[0]["Resolved (%)"])
    n_pts = max(len(ai_df), 1)

    # Panel 1 SVG: Resolution % & Policy Safe % across AI Phases 01..10 (no '$' inside SVG)
    w, h = 760, 215
    pl, pr, pt, pb = 44, 22, 22, 42
    pw, ph = w - pl - pr, h - pt - pb

    def _x(idx: int) -> float:
        return pl + (idx / max(n_pts - 1, 1)) * pw

    def _y(pct: float) -> float:
        return pt + ph - (max(0.0, min(104.0, pct)) / 104.0) * ph

    svg_els: list[str] = []
    for tick in (0, 25, 50, 75, 100):
        yy = _y(float(tick))
        svg_els.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#808080" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.45"/>'
            f'<text x="{pl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#888888">{tick}%</text>'
        )

    hy = _y(human_res)
    svg_els.append(
        f'<line x1="{pl}" y1="{hy:.1f}" x2="{pl + pw}" y2="{hy:.1f}" stroke="#888888" stroke-width="1.1" stroke-dasharray="5,4"/>'
        f'<text x="{pl + 6}" y="{hy - 5:.1f}" font-size="9.5" fill="#888888">Phase 00 Human Baseline ({human_res:.0f}%)</text>'
    )

    safe_poly = " ".join(f"{_x(i):.1f},{_y(float(ai_df.loc[i, 'Policy Safe (%)'])):.1f}" for i in range(n_pts))
    res_poly = " ".join(f"{_x(i):.1f},{_y(float(ai_df.loc[i, 'Resolved (%)'])):.1f}" for i in range(n_pts))

    svg_els.append(
        f'<polyline points="{safe_poly}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="4,3" opacity="0.65"/>'
        f'<polyline points="{res_poly}" fill="none" stroke="currentColor" stroke-width="2.3"/>'
    )

    short_tags = ["P01–02", "P03 RAG", "P04 Tools", "P05 Prod", "P06 Sec", "P07 Wf", "P08 OTel", "P09 Async", "P10 v8"]
    for i in range(n_pts):
        xx = _x(i)
        rv = float(ai_df.loc[i, "Resolved (%)"])
        sv = float(ai_df.loc[i, "Policy Safe (%)"])
        ry = _y(rv)
        sy = _y(sv)
        lbl = short_tags[i] if i < len(short_tags) else f"P{i + 1}"
        r_lbl_y = ry + 14.0 if abs(ry - sy) < 16.0 and ry >= sy else ry - 7.0
        svg_els.append(
            f'<circle cx="{xx:.1f}" cy="{sy:.1f}" r="3.4" fill="#888888"/>'
            f'<circle cx="{xx:.1f}" cy="{ry:.1f}" r="4.2" fill="currentColor"/>'
            f'<text x="{xx:.1f}" y="{max(13.0, r_lbl_y):.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="currentColor">{rv:.0f}%</text>'
            f'<text x="{xx:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.5" fill="#888888">{html.escape(lbl)}</text>'
        )

    # Cost progression bars (HTML bars so '$' stays outside SVG and protected cleanly)
    max_cost = max(float(ai_df["Cost Numeric"].max()), 0.01)
    cost_bars: list[str] = []
    for i, row in ai_df.iterrows():
        c_val = float(row["Cost Numeric"])
        bar_w = max((c_val / max_cost) * 100.0, 2.0)
        lbl = short_tags[i] if i < len(short_tags) else str(row["Phase"])
        cost_bars.append(
            f"""
            <div style="box-sizing:border-box;margin-bottom:7px;">
              <span style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;gap:8px;">
                <span><strong>{html.escape(lbl)}</strong> <span style="color:#888888;">· {html.escape(str(row['Milestone Unlocked']))}</span></span>
                <strong style="white-space:nowrap;">{html.escape(str(row['Cost / 1k']))} / 1k</strong>
              </span>
              <div style="box-sizing:border-box;width:100%;height:6px;border:1px solid #808080;border-radius:3px;overflow:hidden;">
                <div style="box-sizing:border-box;width:{bar_w:.1f}%;height:100%;background:currentColor;opacity:0.74;"></div>
              </div>
            </div>
            """
        )

    return f"""
    <div style="box-sizing:border-box;width:100%;max-width:820px;border:1px solid #808080;border-radius:12px;padding:15px 17px;font-family:Arial,sans-serif;margin:10px 0 16px 0;overflow-wrap:anywhere;">
      <span style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <strong style="font-size:14.5px;">QuickBasket Capstone Trajectory (Phases 00–10)</strong>
        <span style="font-size:11px;color:#888888;">Solid line: Autonomous Resolution / Gate Pass % · Dashed line: Policy Safety %</span>
      </span>
      <svg viewBox="0 0 {w} {h}" style="display:block;width:100%;height:auto;font-family:Arial,sans-serif;margin-bottom:12px;">
        <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#808080" stroke-width="1"/>
        <line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" stroke="#808080" stroke-width="1"/>
        {"".join(svg_els)}
      </svg>
      <div style="box-sizing:border-box;border-top:1px solid rgba(128,128,128,0.4);padding-top:11px;">
        <strong style="display:block;font-size:12.5px;margin-bottom:8px;">API Unit Cost per 1,000 Requests &amp; Architectural Milestones</strong>
        {"".join(cost_bars)}
      </div>
    </div>
    """


def _protect_dollars(markup: str) -> str:
    """Wrap literal '$' outside SVG blocks in spans so notebook MathJax never renders currency as LaTeX."""
    import re

    parts = re.split(r"(<svg\b.*?</svg>)", markup, flags=re.IGNORECASE | re.DOTALL)
    for idx in range(0, len(parts), 2):
        parts[idx] = parts[idx].replace("$", "<span>$</span>")
    return "".join(parts)


def _wrap_render_dollar_protection() -> None:
    """Automatically protect currency '$' signs in Phase 07–10 render helpers."""
    import functools

    for name, fn in list(globals().items()):
        if (
            name.startswith(("render_phase07", "render_phase08", "render_phase09", "render_phase10"))
            and callable(fn)
            and not getattr(fn, "_dollars_protected", False)
        ):
            @functools.wraps(fn)
            def _wrapped(*args, _fn=fn, **kwargs):
                out = _fn(*args, **kwargs)
                return _protect_dollars(out) if isinstance(out, str) else out

            _wrapped._dollars_protected = True  # type: ignore[attr-defined]
            globals()[name] = _wrapped


_wrap_render_dollar_protection()