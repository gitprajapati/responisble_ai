"""Categories & Metrics — configure metric profiles, weights, and thresholds."""

import streamlit as st

from rai.agents.catalog import seed_categories
from rai.agents.factory import reset_agent_cache
from rai.core import config
from rai.core import database as db
from rai.core.scoring import (
    FLAGGED_THRESHOLDS,
    INVERTED_METRICS,
    METRIC_DESCRIPTIONS,
    METRIC_TYPES,
)
from views._shared import metric_label

st.markdown("## ⚙️ Categories & Metrics")
st.caption(
    "Each agent category carries its own metric profile: which metrics run, how they "
    "are weighted in the message score, and the thresholds that flag a response. "
    "This mirrors the category templates of the YASH unified RAI platform."
)

st.markdown(
    f"**Agent model:** `{config.AGENT_MODEL}` · **Judge model:** `{config.METRICS_MODEL}` "
    "· configured via `.env`"
)

templates = db.get_category_templates()

metric_help = "\n".join(
    f"- **{metric_label(m)}**{' (inverted — lower is better)' if m in INVERTED_METRICS else ''}: "
    f"{METRIC_DESCRIPTIONS.get(m, '')}"
    for m in METRIC_TYPES
)
with st.expander("📖 Metric reference"):
    st.markdown(metric_help)

for template in templates:
    code = template["category_code"]
    with st.expander(
        f"{template['icon']} **{template['category_name']}**  ·  `{code}`",
        expanded=False,
    ):
        st.caption(template["description"])

        selected = st.multiselect(
            "Metrics computed for this category",
            METRIC_TYPES,
            default=[m for m in template["selected_metrics"] if m in METRIC_TYPES],
            format_func=metric_label,
            key=f"metrics_{code}",
        )

        st.markdown("**Weights** (relative importance in the message score — normalised automatically)")
        weight_cols = st.columns(4)
        weights = {}
        for index, metric in enumerate(selected):
            with weight_cols[index % 4]:
                weights[metric] = st.number_input(
                    metric_label(metric),
                    min_value=0.0, max_value=1.0, step=0.01,
                    value=float(template["metric_weights"].get(metric, 0.1)),
                    key=f"weight_{code}_{metric}",
                )

        st.markdown("**Flag thresholds** "
                    "(positive metrics flag below the threshold; inverted metrics flag above)")
        threshold_cols = st.columns(4)
        thresholds = {}
        for index, metric in enumerate(selected):
            with threshold_cols[index % 4]:
                thresholds[metric] = st.number_input(
                    f"{metric_label(metric)}{' ↑' if metric in INVERTED_METRICS else ' ↓'}",
                    min_value=0.0, max_value=1.0, step=0.05,
                    value=float(template["flag_thresholds"].get(
                        metric, FLAGGED_THRESHOLDS.get(metric, 0.4))),
                    key=f"threshold_{code}_{metric}",
                )

        system_prompt = st.text_area(
            "Agent system prompt",
            value=template.get("system_prompt") or "",
            key=f"prompt_{code}", height=110,
        )

        if st.button("💾 Save category", key=f"save_{code}", type="primary"):
            db.upsert_category_template(
                category_code=code,
                category_name=template["category_name"],
                description=template["description"],
                icon=template["icon"],
                color=template["color"],
                selected_metrics=selected,
                metric_weights=weights,
                flag_thresholds=thresholds,
                system_prompt=system_prompt,
            )
            reset_agent_cache()
            st.success(f"Saved {template['category_name']} — new conversations use the "
                       "updated prompt; evaluations use the new metric profile immediately.")

st.divider()
if st.button("↩️ Restore built-in defaults"):
    seed_categories(overwrite=True)
    reset_agent_cache()
    st.success("Category templates restored to defaults.")
    st.rerun()
