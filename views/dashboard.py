"""Trust Dashboard — aggregated Responsible AI analytics."""

from collections import defaultdict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rai.core import database as db
from rai.core import scoring
from views._shared import (
    INK_2,
    METRIC_ORDER,
    PALETTE,
    SEQ_BLUE,
    apply_chart_theme,
    metric_label,
    tile_html,
)

st.markdown("## 📊 Trust Dashboard")
st.caption("Category-wise Responsible AI posture across every evaluated agent response.")

templates = db.get_category_templates()
template_by_code = {t["category_code"]: t for t in templates}
messages = db.list_all_messages()
message_by_id = {m["message_id"]: m for m in messages}
results = [r for r in db.get_all_metric_results() if r["status"] == "completed" and r["score"] is not None]

if not results:
    st.info("No metric results yet. Run an evaluation in the **Evaluation Center** first.", icon="🧪")
    st.stop()

# Fixed category -> palette slot (identity encoding, never re-cycled).
CATEGORY_SLOTS = {"cka": 0, "swe": 1, "dav": 2, "rag": 3, "oth": 4}

# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------

scores_by_message: dict = defaultdict(dict)
for r in results:
    scores_by_message[r["message_id"]][r["metric_type"]] = r["score"]

message_scores: dict = {}
for message_id, metric_scores in scores_by_message.items():
    message = message_by_id.get(message_id)
    if not message:
        continue
    template = template_by_code.get(message["category_code"], {})
    weights = template.get("metric_weights") or {
        m: scoring.MESSAGE_SCORE_WEIGHTS.get(m, 0.05) for m in metric_scores
    }
    value = scoring.calculate_message_score(weights, metric_scores)
    if value is not None:
        message_scores[message_id] = value

category_trust: dict = {}
for template in templates:
    code = template["category_code"]
    cat_messages = [m for m in messages if m["category_code"] == code]
    cat_scores = [message_scores[m["message_id"]] for m in cat_messages
                  if m["message_id"] in message_scores]
    if not cat_scores:
        continue
    avg = sum(cat_scores) / len(cat_scores)
    upvotes = sum(1 for m in cat_messages if m.get("user_vote") == "up")
    downvotes = sum(1 for m in cat_messages if m.get("user_vote") == "down")
    category_trust[code] = scoring.calculate_agent_trust_score(
        avg, upvotes, downvotes, len(cat_messages))

flagged_results = [r for r in results if r["flagged"]]
platform_score = (sum(message_scores.values()) / len(message_scores)) if message_scores else None
durations = [m.get("response_duration_seconds") for m in messages
             if m.get("response_duration_seconds")]

# ---------------------------------------------------------------------------
# KPI tiles
# ---------------------------------------------------------------------------

k1, k2, k3, k4 = st.columns(4)
k1.markdown(tile_html(
    "Platform message score",
    f"{platform_score:.2f}" if platform_score is not None else "—",
    "weighted across all evaluated messages"), unsafe_allow_html=True)
k2.markdown(tile_html(
    "Messages evaluated", str(len(message_scores)),
    f"of {len(messages)} captured"), unsafe_allow_html=True)
k3.markdown(tile_html(
    "Flagged results", str(len(flagged_results)),
    f"{len(flagged_results) / len(results):.0%} of {len(results)} metric results",
    sub_class="sub delta-bad" if flagged_results else "sub"), unsafe_allow_html=True)
k4.markdown(tile_html(
    "Avg agent latency",
    f"{sum(durations) / len(durations):.1f}s" if durations else "—",
    "per agent response"), unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row: trust by category + metric quality heatmap
# ---------------------------------------------------------------------------

left, right = st.columns([2, 3])

with left:
    codes = [c for c in category_trust]
    names = [f"{template_by_code[c]['icon']} {template_by_code[c]['category_name']}" for c in codes]
    values = [category_trust[c] for c in codes]
    order = sorted(range(len(values)), key=lambda i: values[i])
    fig = go.Figure(go.Bar(
        x=[values[i] for i in order],
        y=[names[i] for i in order],
        orientation="h",
        marker=dict(color=SEQ_BLUE[4], cornerradius=4),
        width=0.55,
        text=[f"{values[i]:.2f}" for i in order],
        textposition="outside",
        textfont=dict(color=INK_2),
        hovertemplate="%{y}<br>Trust score: %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(title="Agent trust score by category")
    fig.update_xaxes(range=[0, 1.08], title=None)
    st.plotly_chart(apply_chart_theme(fig, 360), width="stretch")

with right:
    # Quality heatmap: inverted metrics shown as (1 - score) so dark = good everywhere.
    metric_types = [m for m in METRIC_ORDER
                    if any(r["metric_type"] == m for r in results)]
    active_codes = [t["category_code"] for t in templates
                    if any(r["category_code"] == t["category_code"] for r in results)]
    z, raw_text = [], []
    for metric_type in metric_types:
        z_row, text_row = [], []
        for code in active_codes:
            vals = [r["score"] for r in results
                    if r["metric_type"] == metric_type and r["category_code"] == code]
            if vals:
                raw = sum(vals) / len(vals)
                quality = 1 - raw if metric_type in scoring.INVERTED_METRICS else raw
                z_row.append(round(quality, 3))
                text_row.append(f"raw avg {raw:.2f} · n={len(vals)}")
            else:
                z_row.append(None)
                text_row.append("not in this category's profile")
        z.append(z_row)
        raw_text.append(text_row)

    fig = go.Figure(go.Heatmap(
        z=z,
        x=[template_by_code[c]["category_name"] for c in active_codes],
        y=[metric_label(m) for m in metric_types],
        colorscale=[[0, SEQ_BLUE[0]], [1, SEQ_BLUE[7]]],
        zmin=0, zmax=1,
        customdata=raw_text,
        hovertemplate="%{y} · %{x}<br>Quality: %{z:.2f}<br>%{customdata}<extra></extra>",
        colorbar=dict(title=dict(text="quality", font=dict(color=INK_2)),
                      tickfont=dict(color=INK_2), thickness=12, outlinewidth=0),
        xgap=2, ygap=2,
    ))
    fig.update_layout(title="Metric quality by category (inverted metrics normalised — darker is better)")
    st.plotly_chart(apply_chart_theme(fig, 360), width="stretch")

# ---------------------------------------------------------------------------
# Trend: message scores over time per category
# ---------------------------------------------------------------------------

trend_rows = []
for message_id, value in message_scores.items():
    message = message_by_id[message_id]
    trend_rows.append({
        "when": message["created_at"][:19],
        "category": message["category_code"],
        "score": value,
        "prompt": message["user_input"][:60],
    })
trend = pd.DataFrame(trend_rows).sort_values("when")

if len(trend) >= 2:
    fig = go.Figure()
    for code, slot in CATEGORY_SLOTS.items():
        subset = trend[trend["category"] == code]
        if subset.empty:
            continue
        template = template_by_code.get(code, {})
        fig.add_trace(go.Scatter(
            x=subset["when"],
            y=subset["score"],
            mode="lines+markers",
            name=template.get("category_name", code),
            line=dict(color=PALETTE[slot], width=2),
            marker=dict(size=8, line=dict(color="#1a1a19", width=2)),
            customdata=subset["prompt"],
            hovertemplate="%{customdata}<br>Score: %{y:.2f}<extra>" +
                          template.get("category_name", code) + "</extra>",
        ))
    fig.update_layout(title="Message score over time")
    fig.update_yaxes(range=[0, 1.05], title=None)
    fig.update_xaxes(title=None, showgrid=False)
    st.plotly_chart(apply_chart_theme(fig, 330), width="stretch")

# ---------------------------------------------------------------------------
# Flagged results + drill-down
# ---------------------------------------------------------------------------

st.markdown('<div class="rai-section">🚩 Flagged results</div>', unsafe_allow_html=True)
if flagged_results:
    flag_rows = []
    for r in flagged_results:
        message = message_by_id.get(r["message_id"], {})
        template = template_by_code.get(r.get("category_code", ""), {})
        flag_rows.append({
            "Category": template.get("category_name", r.get("category_code")),
            "Metric": metric_label(r["metric_type"]),
            "Score": round(r["score"], 2),
            "Message": (message.get("user_input") or "")[:70],
            "Reason": (r.get("reason") or "")[:110],
        })
    st.dataframe(pd.DataFrame(flag_rows), width="stretch", hide_index=True)
else:
    st.success("No metric results breached their category thresholds.", icon="✅")

st.markdown('<div class="rai-section">🔍 Message drill-down</div>', unsafe_allow_html=True)
evaluated = [m for m in messages if m["message_id"] in scores_by_message]
if evaluated:
    picked = st.selectbox(
        "Inspect a message",
        evaluated,
        format_func=lambda m: (
            f"{template_by_code.get(m['category_code'], {}).get('icon', '')} "
            f"{m['user_input'][:80]}"
        ),
    )
    msg_score = message_scores.get(picked["message_id"])
    col_a, col_b = st.columns([3, 1])
    col_a.markdown(f"**Prompt:** {picked['user_input']}")
    col_b.markdown(tile_html("Message score",
                             f"{msg_score:.2f}" if msg_score is not None else "—"),
                   unsafe_allow_html=True)
    with st.expander("Agent response", expanded=False):
        st.markdown(picked["agent_response"])

    detail_rows = []
    for r in db.get_metric_results(picked["message_id"]):
        detail_rows.append({
            "Metric": metric_label(r["metric_type"]),
            "Score": "—" if r["score"] is None else round(r["score"], 3),
            "Flagged": "🚩" if r["flagged"] else "",
            "Status": r["status"],
            "Reason": (r.get("reason") or r.get("error") or "")[:160],
        })
    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
