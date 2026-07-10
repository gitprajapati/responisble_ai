"""Evaluation Center — batch metric computation over stored messages."""

import pandas as pd
import streamlit as st

from rai.core import database as db
from rai.evaluation import engine
from views._shared import category_option_label, evidence_summary, metric_label

st.markdown("## 🧪 Evaluation Center")
st.caption(
    "Compute Responsible AI metrics for stored agent responses. Each message is scored "
    "with its category's metric profile using the LLM judge, and results are persisted "
    "to SQLite for the Trust Dashboard."
)

templates = db.get_category_templates()
template_by_code = {t["category_code"]: t for t in templates}
all_messages = db.list_all_messages()

if not all_messages:
    st.info("No conversations yet — chat with an agent in the **Agent Playground** first.", icon="💬")
    st.stop()

# ---------------------------------------------------------------------------
# Scope selection
# ---------------------------------------------------------------------------

col_scope, col_missing = st.columns([3, 2])
with col_scope:
    scope_options = ["All categories"] + [t["category_code"] for t in templates]
    scope = st.selectbox(
        "Evaluation scope",
        scope_options,
        format_func=lambda v: v if v == "All categories"
        else category_option_label(template_by_code[v]),
    )
with col_missing:
    only_missing = st.toggle(
        "Only compute missing metrics", value=True,
        help="Skip metrics that already have a stored result for a message.",
    )

selected_messages = (
    all_messages if scope == "All categories"
    else [m for m in all_messages if m["category_code"] == scope]
)

# Work out what is pending per message.
rows = []
pending_messages = []
for message in selected_messages:
    template = template_by_code.get(message["category_code"], {})
    selected_metrics = template.get("selected_metrics", [])
    existing = {
        r["metric_type"] for r in db.get_metric_results(message["message_id"])
        if r["status"] == "completed"
    }
    missing = [m for m in selected_metrics if m not in existing]
    if missing or not only_missing:
        pending_messages.append(message)
    rows.append({
        "Category": f"{template.get('icon', '')} {template.get('category_name', message['category_code'])}",
        "Message": message["user_input"][:70],
        "Evidence": ", ".join(evidence_summary(message)) or "—",
        "Computed": f"{len(existing)}/{len(selected_metrics)}",
        "Pending metrics": ", ".join(metric_label(m) for m in missing) or "✓ complete",
    })

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

total_metric_calls = 0
for message in pending_messages:
    template = template_by_code.get(message["category_code"], {})
    selected_metrics = template.get("selected_metrics", [])
    if only_missing:
        existing = {
            r["metric_type"] for r in db.get_metric_results(message["message_id"])
            if r["status"] == "completed"
        }
        total_metric_calls += len([m for m in selected_metrics if m not in existing])
    else:
        total_metric_calls += len(selected_metrics)

st.markdown(
    f"**{len(pending_messages)}** message(s) queued · **{total_metric_calls}** metric "
    f"computation(s) will run"
)

# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

if st.button("⚡ Compute metrics", type="primary", disabled=not pending_messages):
    progress_bar = st.progress(0.0, text="Starting evaluation…")
    detail = st.empty()

    completed_messages = 0
    job_id = db.create_job(scope=scope, total_units=len(pending_messages))
    try:
        for message in pending_messages:
            template = template_by_code.get(message["category_code"], {})
            selected_metrics = template.get("selected_metrics", [])
            if only_missing:
                existing = {
                    r["metric_type"] for r in db.get_metric_results(message["message_id"])
                    if r["status"] == "completed"
                }
                metric_types = [m for m in selected_metrics if m not in existing]
            else:
                metric_types = selected_metrics

            def metric_progress(done: int, total: int, metric_type: str,
                                _msg=message) -> None:
                detail.caption(
                    f"Message “{_msg['user_input'][:48]}…” · "
                    f"{metric_label(metric_type)} ({done}/{total})"
                )

            engine.compute_metrics_for_message(message, metric_types=metric_types,
                                               progress=metric_progress)
            completed_messages += 1
            db.update_job(job_id, completed_units=completed_messages)
            progress_bar.progress(
                completed_messages / len(pending_messages),
                text=f"Evaluated {completed_messages}/{len(pending_messages)} messages",
            )
        db.update_job(job_id, status="completed")
        progress_bar.progress(1.0, text="Evaluation complete ✓")
        detail.empty()
        st.success(f"Computed metrics for {completed_messages} message(s).", icon="✅")
        st.balloons()
    except Exception as exc:
        db.update_job(job_id, status="failed", error=str(exc))
        st.error(f"Evaluation failed: {exc}")

# ---------------------------------------------------------------------------
# Job history
# ---------------------------------------------------------------------------

st.markdown('<div class="rai-section">Recent evaluation jobs</div>', unsafe_allow_html=True)
jobs = db.list_jobs()
if jobs:
    job_rows = [{
        "Started": j["started_at"][:19].replace("T", " "),
        "Scope": j["scope"],
        "Progress": f"{j['completed_units']}/{j['total_units']}",
        "Status": {"completed": "✅ completed", "failed": "❌ failed",
                   "running": "⏳ running"}.get(j["status"], j["status"]),
        "Error": (j.get("error") or "")[:80],
    } for j in jobs]
    st.dataframe(pd.DataFrame(job_rows), width="stretch", hide_index=True)
else:
    st.caption("No evaluation jobs yet.")
