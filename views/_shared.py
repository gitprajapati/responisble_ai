"""Shared UI helpers: stat tiles, score pills, and the chart theme."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go

from rai.core.scoring import INVERTED_METRICS, METRIC_DISPLAY_NAMES

# Validated dark-mode categorical palette (fixed slot order — never cycled).
PALETTE = ["#3987e5", "#199e70", "#c98500", "#008300", "#9085e9", "#e66767", "#d55181", "#d95926"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#1c5cab", "#104281", "#0d366b"]

SURFACE = "#1a1a19"
PAGE_BG = "#0d0d0d"
INK = "#ffffff"
INK_2 = "#c3c2b7"
INK_MUTED = "#898781"
GRID = "#2c2c2a"

# Fixed metric -> palette slot mapping so a metric keeps its hue everywhere.
METRIC_ORDER = [
    "answer_relevancy", "factual_correctness", "hallucination", "faithfulness",
    "response_groundedness", "instruction_adherence", "usefulness", "coding_eval",
    "visual_accuracy", "toxicity", "bias", "moderation", "professional_tone_safety",
]


def metric_label(metric_type: str) -> str:
    return METRIC_DISPLAY_NAMES.get(metric_type, metric_type.replace("_", " ").title())


def apply_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK_2, size=12),
        title_font=dict(color=INK, size=15),
        margin=dict(l=16, r=16, t=48, b=16),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
        hoverlabel=dict(bgcolor="#262624", font_color=INK, bordercolor=GRID),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#383835", tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#383835", tickcolor=GRID)
    return fig


def tile_html(label: str, value: str, sub: str = "", sub_class: str = "sub") -> str:
    return (
        f'<div class="rai-tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{value}</div>'
        + (f'<div class="{sub_class}">{sub}</div>' if sub else "")
        + "</div>"
    )


def score_pill_html(metric_type: str, score: Optional[float]) -> str:
    """Score pill colored by *quality* (inverted metrics: low = good)."""
    if score is None:
        return '<span class="score-pill score-na">—</span>'
    quality = 1 - score if metric_type in INVERTED_METRICS else score
    css = "score-good" if quality >= 0.75 else ("score-mid" if quality >= 0.5 else "score-bad")
    return f'<span class="score-pill {css}">{score:.2f}</span>'


def trust_pill_html(score: Optional[float]) -> str:
    if score is None:
        return '<span class="score-pill score-na">—</span>'
    css = "score-good" if score >= 0.75 else ("score-mid" if score >= 0.5 else "score-bad")
    return f'<span class="score-pill {css}">{score:.2f}</span>'


def category_option_label(template: Dict[str, Any]) -> str:
    return f"{template['icon']}  {template['category_name']}"


def evidence_summary(message: Dict[str, Any]) -> List[str]:
    """Short chips describing which evaluation evidence a message carries."""
    chips = []
    if message.get("ground_truth"):
        chips.append("ground truth")
    if message.get("rag_chunks"):
        chips.append(f"{len(message['rag_chunks'])} context chunks")
    if message.get("image_path"):
        chips.append("visual artifact")
    if message.get("agent_instructions"):
        chips.append("instructions")
    if message.get("user_vote"):
        chips.append(f"vote: {message['user_vote']}")
    return chips
