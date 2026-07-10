"""Tools available to the category agents.

Chart rendering happens locally (no arbitrary code execution): the visual
agent passes a JSON chart spec which is drawn with matplotlib and saved as an
artifact. The saved paths are collected per-turn so the platform can attach
them to the message as evidence for visual_accuracy.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rai.core import config, storage
from rai.core import database as db

# Per-turn state shared with tools. Module-level on purpose: LangGraph may run
# tools in worker threads where contextvars from the caller don't propagate,
# and the Streamlit app runs one agent turn at a time.
_turn_state: dict = {"artifacts": [], "retrieved_chunks": [], "thread_id": None}


def begin_turn(thread_id: str) -> None:
    _turn_state["artifacts"] = []
    _turn_state["retrieved_chunks"] = []
    _turn_state["thread_id"] = thread_id


def collect_turn_artifacts() -> List[str]:
    return list(_turn_state["artifacts"])


def collect_turn_retrieved_chunks() -> List[str]:
    return list(_turn_state["retrieved_chunks"])


# ---------------------------------------------------------------------------
# Visual agent: chart rendering from a declarative spec
# ---------------------------------------------------------------------------

_CHART_COLORS = ["#6366f1", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"]


def render_chart(spec_json: str) -> str:
    """Render a chart from a JSON spec and save it as a PNG artifact.

    The spec must be a JSON object with:
      - chart_type: one of 'bar', 'line', 'pie', 'scatter', 'area', 'barh'
      - title: chart title string
      - x: list of category labels or x values
      - series: list of {"name": str, "values": [numbers]} (one entry for pie)
      - xlabel / ylabel: optional axis labels

    Returns a JSON string with {"status", "artifact_path", "detail"}.
    """
    try:
        spec = json.loads(spec_json)
        chart_type = str(spec.get("chart_type", "bar")).lower()
        title = spec.get("title", "Chart")
        x = spec.get("x") or []
        series = spec.get("series") or []
        if not series or not all(isinstance(s, dict) and s.get("values") for s in series):
            return json.dumps({"status": "error", "detail": "series must be a non-empty list of {name, values}"})

        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=120)
        fig.patch.set_facecolor("white")

        if chart_type == "pie":
            values = series[0]["values"]
            labels = x if len(x) == len(values) else [f"Slice {i + 1}" for i in range(len(values))]
            ax.pie(values, labels=labels, autopct="%1.1f%%",
                   colors=_CHART_COLORS[: len(values)], startangle=120)
            ax.axis("equal")
        else:
            positions = list(range(len(x))) if x else list(range(len(series[0]["values"])))
            width = 0.8 / max(1, len(series)) if chart_type == "bar" else None
            for idx, entry in enumerate(series):
                name = entry.get("name", f"Series {idx + 1}")
                values = entry["values"]
                color = _CHART_COLORS[idx % len(_CHART_COLORS)]
                if chart_type == "bar":
                    offsets = [p + (idx - (len(series) - 1) / 2) * width for p in positions[: len(values)]]
                    ax.bar(offsets, values, width=width, label=name, color=color)
                elif chart_type == "barh":
                    ax.barh(positions[: len(values)], values, label=name, color=color)
                elif chart_type == "scatter":
                    ax.scatter(positions[: len(values)], values, label=name, color=color, s=48)
                elif chart_type == "area":
                    ax.fill_between(positions[: len(values)], values, alpha=0.35, color=color, label=name)
                    ax.plot(positions[: len(values)], values, color=color, linewidth=2)
                else:  # line
                    ax.plot(positions[: len(values)], values, label=name, color=color,
                            linewidth=2.2, marker="o", markersize=4)
            if x:
                if chart_type == "barh":
                    ax.set_yticks(positions)
                    ax.set_yticklabels([str(v) for v in x])
                else:
                    ax.set_xticks(positions)
                    ax.set_xticklabels([str(v) for v in x], rotation=30, ha="right")
            if len(series) > 1 or series[0].get("name"):
                ax.legend(frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            if spec.get("xlabel"):
                ax.set_xlabel(spec["xlabel"])
            if spec.get("ylabel"):
                ax.set_ylabel(spec["ylabel"])

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        artifact_path = str(config.ARTIFACTS_DIR / f"chart_{uuid.uuid4().hex[:10]}.png")
        fig.tight_layout()
        fig.savefig(artifact_path, bbox_inches="tight")
        plt.close(fig)

        artifact_uri = storage.save_local_file(artifact_path, subdir="artifacts")
        _turn_state["artifacts"].append(artifact_uri)

        return json.dumps({
            "status": "success",
            "artifact_path": artifact_uri,
            "detail": f"{chart_type} chart '{title}' rendered with {len(series)} series.",
        })
    except Exception as exc:
        return json.dumps({"status": "error", "detail": str(exc)})


# ---------------------------------------------------------------------------
# Coding agent: sandboxed python execution
# ---------------------------------------------------------------------------

def run_python(code: str) -> str:
    """Execute a self-contained Python snippet and return its stdout/stderr.

    Runs in an isolated temp directory with a 15 second timeout. Use this to
    verify code before presenting it to the user. Only the standard library
    is guaranteed to be available.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="rai_run_") as workdir:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, timeout=15, cwd=workdir,
            )
        output = (proc.stdout or "")[-4000:]
        errors = (proc.stderr or "")[-2000:]
        return json.dumps({"returncode": proc.returncode, "stdout": output, "stderr": errors})
    except subprocess.TimeoutExpired:
        return json.dumps({"returncode": -1, "stdout": "", "stderr": "Execution timed out after 15s"})
    except Exception as exc:
        return json.dumps({"returncode": -1, "stdout": "", "stderr": str(exc)})


# ---------------------------------------------------------------------------
# RAG agent: keyword retrieval over the thread knowledge base
# ---------------------------------------------------------------------------

def _score_chunk(query_terms: List[str], content: str) -> float:
    text = content.lower()
    words = re.findall(r"[a-z0-9]+", text)
    if not words:
        return 0.0
    score = 0.0
    for term in query_terms:
        occurrences = text.count(term)
        if occurrences:
            score += 1.0 + 0.1 * min(occurrences, 5)
    return score


def search_knowledge_base(query: str) -> str:
    """Search the uploaded knowledge base for passages relevant to the query.

    Returns the top matching passages, numbered so they can be cited as [1], [2], ...
    Always call this before answering a document question.
    """
    thread_id = _turn_state["thread_id"]
    if not thread_id:
        return "No active knowledge base for this conversation."
    chunks = db.get_knowledge_chunks(thread_id)
    if not chunks:
        return ("The knowledge base is empty. Ask the user to upload documents or "
                "paste content into the knowledge base panel.")

    query_terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    ranked = sorted(
        chunks,
        key=lambda c: _score_chunk(query_terms, c["content"]),
        reverse=True,
    )
    top = [c for c in ranked[:4] if _score_chunk(query_terms, c["content"]) > 0] or ranked[:2]

    lines = []
    for index, chunk in enumerate(top, start=1):
        passage = chunk["content"][:1200]
        source = chunk.get("source_name") or "knowledge base"
        lines.append(f"[{index}] (source: {source}) {passage}")
        _turn_state["retrieved_chunks"].append(passage)
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Shared utility tools
# ---------------------------------------------------------------------------

def current_datetime() -> str:
    """Return the current date and time (ISO format, local timezone)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '(1200 * 1.18) / 4'."""
    if not re.fullmatch(r"[0-9\s\.\+\-\*/\(\)%,]+", expression):
        return "Error: only numeric arithmetic expressions are supported."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Error: {exc}"


CATEGORY_TOOLS = {
    "cka": [current_datetime, calculator],
    "swe": [run_python],
    "dav": [render_chart, calculator],
    "rag": [search_knowledge_base],
    "oth": [current_datetime, calculator],
}
