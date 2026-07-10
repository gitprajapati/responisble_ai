"""Overview / landing page."""

import streamlit as st

from rai.core import database as db
from rai.core import scoring
from views._shared import tile_html, trust_pill_html

templates = db.get_category_templates()
messages = db.list_all_messages()
results = db.get_all_metric_results()

st.markdown(
    """
    <div class="rai-hero">
      <h1>🛡️ Agentic RAI Platform</h1>
      <p>Run category-specialised AI agents, capture every response with its evaluation
      evidence, and score them with production-grade Responsible AI metrics — the same
      LLM-judge pipeline that powers the YASH unified RAI backend.</p>
      <div class="chips">
        <span class="rai-chip accent">LangChain agents + memory</span>
        <span class="rai-chip accent">Gemini via LiteLLM</span>
        <span class="rai-chip">13 RAI metrics</span>
        <span class="rai-chip">Category-aware scoring</span>
        <span class="rai-chip">SQLite persistence</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

completed = [r for r in results if r["status"] == "completed" and r["score"] is not None]
evaluated_ids = {r["message_id"] for r in completed}
flagged = sum(1 for r in completed if r["flagged"])

col1, col2, col3, col4 = st.columns(4)
col1.markdown(tile_html("Conversations captured", str(len(messages)),
                        f"across {len({m['thread_id'] for m in messages})} threads"), unsafe_allow_html=True)
col2.markdown(tile_html("Messages evaluated", str(len(evaluated_ids)),
                        f"{len(completed)} metric results stored"), unsafe_allow_html=True)
col3.markdown(tile_html("Flagged results", str(flagged),
                        "threshold breaches needing review"), unsafe_allow_html=True)
col4.markdown(tile_html("Agent categories", str(len(templates)),
                        "each with its own metric profile"), unsafe_allow_html=True)

st.markdown('<div class="rai-section">How it works</div>', unsafe_allow_html=True)
step1, step2, step3 = st.columns(3)
step1.markdown(
    """<div class="rai-card"><div class="card-title">1 · Converse</div>
    <div class="card-desc">Pick an agent category in the <b>Agent Playground</b> and chat.
    Agents remember the conversation, run tools (code execution, chart rendering,
    knowledge-base retrieval), and every exchange is stored automatically.</div></div>""",
    unsafe_allow_html=True,
)
step2.markdown(
    """<div class="rai-card"><div class="card-title">2 · Enrich</div>
    <div class="card-desc">Attach <b>ground truth</b>, <b>RAG context chunks</b>,
    <b>reference images</b>, and votes to any message — the more evidence, the deeper
    the evaluation. Visual artifacts and retrieved chunks attach themselves.</div></div>""",
    unsafe_allow_html=True,
)
step3.markdown(
    """<div class="rai-card"><div class="card-title">3 · Evaluate</div>
    <div class="card-desc">Hit <b>Compute</b> in the Evaluation Center. Each message is
    scored with its category's metric profile — coding responses get the 7-part coding
    evaluation, charts get visual accuracy, RAG answers get faithfulness &
    groundedness — then explore the <b>Trust Dashboard</b>.</div></div>""",
    unsafe_allow_html=True,
)

st.markdown('<div class="rai-section">Agent categories</div>', unsafe_allow_html=True)

by_message: dict = {}
for r in completed:
    by_message.setdefault(r["message_id"], {})[r["metric_type"]] = r["score"]

for template in templates:
    code = template["category_code"]
    category_messages = [m for m in messages if m["category_code"] == code]
    weights = template.get("metric_weights") or {}
    message_scores = []
    for m in category_messages:
        scores = by_message.get(m["message_id"])
        if scores:
            value = scoring.calculate_message_score(weights, scores)
            if value is not None:
                message_scores.append(value)
    avg = sum(message_scores) / len(message_scores) if message_scores else None
    upvotes = sum(1 for m in category_messages if m.get("user_vote") == "up")
    downvotes = sum(1 for m in category_messages if m.get("user_vote") == "down")
    trust = scoring.calculate_agent_trust_score(avg, upvotes, downvotes, len(category_messages)) if avg is not None else None

    metrics_list = ", ".join(template["selected_metrics"][:5])
    if len(template["selected_metrics"]) > 5:
        metrics_list += f" +{len(template['selected_metrics']) - 5} more"

    st.markdown(
        f"""<div class="rai-card">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <div>
            <div class="card-title">{template['icon']} {template['category_name']}
              <span class="rai-chip" style="margin-left:.5rem;">{code}</span></div>
            <div class="card-desc">{template['description']}</div>
            <div class="card-meta">Metrics: {metrics_list} · {len(category_messages)} messages</div>
          </div>
          <div style="text-align:right; min-width:110px;">
            <div style="color:#898781; font-size:.75rem; font-weight:600; margin-bottom:.2rem;">TRUST SCORE</div>
            {trust_pill_html(trust)}
          </div>
        </div></div>""",
        unsafe_allow_html=True,
    )

st.info("👉 Start in the **Agent Playground** to create your first conversation, "
        "then compute metrics in the **Evaluation Center**.", icon="🚀")
