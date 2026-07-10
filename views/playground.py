"""Agent Playground — chat with category agents and curate evaluation evidence."""

import time
import uuid
from pathlib import Path

import streamlit as st

from rai.agents.factory import run_agent_turn
from rai.core import config, storage
from rai.core import database as db
from rai.evaluation import engine
from views._shared import (
    category_option_label,
    evidence_summary,
    metric_label,
    score_pill_html,
)

templates = db.get_category_templates()
template_by_code = {t["category_code"]: t for t in templates}

# Apply any thread selection queued by the previous run (e.g. a thread created
# mid-turn). Widget keys can only be written BEFORE the widget is instantiated,
# so this must run before the sidebar selectbox is created.
for _key in [k for k in st.session_state if k.startswith("pending_thread_")]:
    _category = _key.removeprefix("pending_thread_")
    st.session_state[f"thread_pick_{_category}"] = st.session_state.pop(_key)


# ---------------------------------------------------------------------------
# Sidebar: category + thread management + knowledge base
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 💬 Playground")

    selected_template = st.selectbox(
        "Agent category",
        templates,
        format_func=category_option_label,
        key="playground_category",
    )
    category_code = selected_template["category_code"]

    st.caption(selected_template["description"])

    threads = db.list_threads(category_code)
    thread_options = ["➕ New conversation"] + [t["thread_id"] for t in threads]
    thread_titles = {t["thread_id"]: t["title"] for t in threads}

    picked = st.selectbox(
        "Conversation",
        thread_options,
        format_func=lambda v: v if v.startswith("➕") else thread_titles.get(v, v)[:48],
        key=f"thread_pick_{category_code}",
    )

    if picked.startswith("➕"):
        thread_id = None
    else:
        thread_id = picked
        if st.button("🗑️ Delete conversation", width="stretch"):
            db.delete_thread(thread_id)
            st.session_state[f"pending_thread_{category_code}"] = "➕ New conversation"
            st.rerun()

    # Knowledge base panel (RAG category)
    if category_code == "rag":
        st.divider()
        st.markdown("### 📚 Knowledge base")
        if thread_id:
            chunks = db.get_knowledge_chunks(thread_id)
            st.caption(f"{len(chunks)} chunks indexed for this conversation")
            uploaded = st.file_uploader(
                "Upload documents (.txt / .md)", type=["txt", "md"],
                accept_multiple_files=True, key=f"kb_upload_{thread_id}",
            )
            if uploaded and st.button("Index uploaded files", width="stretch"):
                total = 0
                for file in uploaded:
                    text = file.read().decode("utf-8", errors="replace")
                    # Paragraph-level chunking with a size cap.
                    parts, buffer = [], ""
                    for paragraph in text.split("\n\n"):
                        if len(buffer) + len(paragraph) > 900 and buffer:
                            parts.append(buffer)
                            buffer = paragraph
                        else:
                            buffer = f"{buffer}\n\n{paragraph}".strip()
                    if buffer:
                        parts.append(buffer)
                    total += db.add_knowledge_chunks(thread_id, file.name, parts)
                st.success(f"Indexed {total} chunks")
                st.rerun()
            pasted = st.text_area("…or paste content", key=f"kb_paste_{thread_id}", height=90)
            if pasted.strip() and st.button("Add to knowledge base", width="stretch"):
                db.add_knowledge_chunks(thread_id, "pasted content",
                                        [p for p in pasted.split("\n\n") if p.strip()])
                st.rerun()
            for chunk in chunks[:8]:
                with st.expander(f"📄 {chunk['source_name'] or 'chunk'} · {chunk['content'][:36]}…"):
                    st.caption(chunk["content"][:600])
                    if st.button("Remove", key=f"rm_{chunk['chunk_id']}"):
                        db.delete_knowledge_chunk(chunk["chunk_id"])
                        st.rerun()
        else:
            st.caption("Start the conversation first, then upload documents here.")

    st.divider()
    with st.expander("🧠 Agent profile"):
        st.markdown(f"**Model:** `{config.AGENT_MODEL}`")
        st.markdown("**Metrics on evaluation:**")
        for metric in selected_template["selected_metrics"]:
            st.markdown(f"- {metric_label(metric)}")


# ---------------------------------------------------------------------------
# Evidence + results panel per message
# ---------------------------------------------------------------------------

def render_evidence_panel(message: dict) -> None:
    message_id = message["message_id"]
    chips = evidence_summary(message)
    label = "📎 Evidence & evaluation"
    if chips:
        label += "  ·  " + ", ".join(chips)

    with st.expander(label):
        left, right = st.columns([3, 2])

        with left:
            ground_truth = st.text_area(
                "Ground truth / expected answer",
                value=message.get("ground_truth") or "",
                key=f"gt_{message_id}", height=90,
                help="Reference answer used by factual correctness, faithfulness and groundedness.",
            )
            instructions = st.text_area(
                "Agent instructions (for instruction adherence)",
                value=message.get("agent_instructions") or "",
                key=f"instr_{message_id}", height=70,
            )
            chunk_text = st.text_area(
                "RAG context chunks (one per line)",
                value="\n".join(message.get("rag_chunks") or []),
                key=f"chunks_{message_id}", height=90,
                help="Retrieved context used by faithfulness, groundedness and hallucination.",
            )
            image_file = st.file_uploader(
                "Reference image (visual accuracy)", type=["png", "jpg", "jpeg", "gif", "webp"],
                key=f"img_{message_id}",
            )

            col_save, col_vote_up, col_vote_down = st.columns([2, 1, 1])
            if col_save.button("💾 Save evidence", key=f"save_{message_id}", type="primary",
                               width="stretch"):
                image_path = message.get("image_path")
                if image_file is not None:
                    suffix = Path(image_file.name).suffix or ".png"
                    image_path = storage.save_bytes(
                        image_file.getvalue(),
                        f"ref_{uuid.uuid4().hex[:10]}{suffix}",
                        subdir="uploads",
                    )
                db.update_evidence(
                    message_id,
                    ground_truth=ground_truth.strip() or None,
                    agent_instructions=instructions.strip() or None,
                    rag_chunks=[c.strip() for c in chunk_text.splitlines() if c.strip()],
                    image_path=image_path,
                )
                st.toast("Evidence saved", icon="💾")
                st.rerun()

            vote = message.get("user_vote")
            if col_vote_up.button("👍" + (" ✓" if vote == "up" else ""), key=f"up_{message_id}",
                                  width="stretch"):
                db.update_evidence(message_id, user_vote=None if vote == "up" else "up")
                st.rerun()
            if col_vote_down.button("👎" + (" ✓" if vote == "down" else ""), key=f"down_{message_id}",
                                    width="stretch"):
                db.update_evidence(message_id, user_vote=None if vote == "down" else "down")
                st.rerun()

        with right:
            display_url = storage.resolve_display_url(message.get("image_path"))
            if display_url and storage.exists(message.get("image_path")):
                st.image(display_url, caption="Attached visual artifact")

            results = db.get_metric_results(message_id)
            if results:
                st.markdown("**Metric results**")
                for result in results:
                    pill = score_pill_html(result["metric_type"], result["score"])
                    flag = ' <span class="flag-badge">flagged</span>' if result["flagged"] else ""
                    status = "" if result["status"] == "completed" else f" · ⚠️ {result['status']}"
                    st.markdown(
                        f"{pill} **{metric_label(result['metric_type'])}**{flag}{status}",
                        unsafe_allow_html=True,
                    )
                    if result.get("reason"):
                        st.caption(str(result["reason"])[:260])
            else:
                st.caption("No metrics computed yet — use the button below or the Evaluation Center.")

            if st.button("🧪 Compute metrics now", key=f"compute_{message_id}",
                         width="stretch"):
                template = template_by_code[message["category_code"]]
                status_box = st.status(f"Evaluating with {len(template['selected_metrics'])} metrics…",
                                       expanded=True)
                fresh = [m for m in db.list_messages(message["thread_id"])
                         if m["message_id"] == message_id][0]
                for metric_type in template["selected_metrics"]:
                    status_box.write(f"→ {metric_label(metric_type)}")
                    engine.compute_metrics_for_message(fresh, metric_types=[metric_type])
                status_box.update(label="Evaluation complete", state="complete")
                st.rerun()


# ---------------------------------------------------------------------------
# Main chat surface
# ---------------------------------------------------------------------------

st.markdown(
    f"## {selected_template['icon']} {selected_template['category_name']}"
)
st.caption(
    "Every exchange is stored with room for ground truth, context chunks, and attachments — "
    "then scored with this category's metric profile."
)

messages = db.list_messages(thread_id) if thread_id else []

if not messages and not thread_id:
    suggestions = {
        "cka": ["Explain quantum entanglement in simple terms",
                "What were the main causes of the 2008 financial crisis?"],
        "swe": ["Write a Python function to validate email addresses with tests",
                "Implement a LRU cache in Python and verify it works"],
        "dav": ["Chart quarterly revenue: Q1 ₹4.2M, Q2 ₹5.1M, Q3 ₹4.8M, Q4 ₹6.3M",
                "Compare monthly signups vs churn for the last 6 months as a line chart"],
        "rag": ["Upload a document in the sidebar, then ask questions about it"],
        "oth": ["Draft a professional email requesting a project deadline extension",
                "Plan a 3-day team offsite agenda"],
    }
    st.markdown("**Try asking:**")
    for suggestion in suggestions.get(category_code, []):
        st.markdown(f"- _{suggestion}_")

for message in messages:
    with st.chat_message("user"):
        st.markdown(message["user_input"])
    with st.chat_message("assistant", avatar=selected_template["icon"]):
        st.markdown(message["agent_response"])
        message_image = storage.resolve_display_url(message.get("image_path"))
        if message_image:
            st.image(message_image, width=520)
        if message.get("tool_trace"):
            tool_names = [t.get("tool") for t in message["tool_trace"] if t.get("kind") == "call"]
            if tool_names:
                st.caption("🔧 tools: " + ", ".join(str(n) for n in tool_names)
                           + f" · ⏱ {message.get('response_duration_seconds') or 0:.1f}s")
    render_evidence_panel(message)

prompt = st.chat_input(f"Message the {selected_template['category_name']}…")

if prompt:
    if thread_id is None:
        thread_id = db.create_thread(category_code, prompt[:60])
        st.session_state[f"pending_thread_{category_code}"] = thread_id

    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=selected_template["icon"]):
        with st.spinner("Thinking…"):
            try:
                response, trace, duration, artifact, retrieved = run_agent_turn(
                    category_code, thread_id, prompt
                )
            except Exception as exc:
                st.error(f"Agent error: {exc}")
                st.stop()
        st.markdown(response)
        if artifact:
            st.image(storage.resolve_display_url(artifact), width=520)

    message_id = db.save_message(
        thread_id, category_code, prompt, response,
        tool_trace=trace, response_duration_seconds=duration,
        image_path=artifact,
        agent_instructions=template_by_code[category_code].get("system_prompt"),
    )
    if retrieved:
        db.update_evidence(message_id, rag_chunks=retrieved)
    time.sleep(0.2)
    st.rerun()
