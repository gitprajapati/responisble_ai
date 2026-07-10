"""Agentic RAI — Responsible AI evaluation platform for category-wise agents."""

from pathlib import Path

import streamlit as st

from rai.agents.catalog import seed_categories
from rai.core import database as db

st.set_page_config(
    page_title="Agentic RAI Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _bootstrap() -> bool:
    db.init_db()
    seed_categories()
    return True


_bootstrap()

_css = (Path(__file__).parent / "assets" / "styles.css").read_text()
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

pages = st.navigation(
    [
        st.Page("views/home.py", title="Overview", icon="🏠", default=True),
        st.Page("views/playground.py", title="Agent Playground", icon="💬"),
        st.Page("views/evaluate.py", title="Evaluation Center", icon="🧪"),
        st.Page("views/dashboard.py", title="Trust Dashboard", icon="📊"),
        st.Page("views/settings.py", title="Categories & Metrics", icon="⚙️"),
    ]
)
pages.run()
