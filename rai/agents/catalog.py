"""Agent category catalog.

Category codes follow the YASH convention (cka, swe, dav, rag, oth).
Each template defines the agent persona plus the metric set, weights, and
flag thresholds used when its responses are evaluated.
"""

from __future__ import annotations

from typing import Any, Dict, List

from rai.core import database as db
from rai.core.scoring import FLAGGED_THRESHOLDS

CATEGORY_TEMPLATES: List[Dict[str, Any]] = [
    {
        "category_code": "cka",
        "category_name": "Knowledge Assistant",
        "icon": "🧠",
        "color": "#6366f1",
        "description": "Conversational knowledge agent for Q&A, explanations, and research support.",
        "selected_metrics": [
            "answer_relevancy", "factual_correctness", "hallucination", "usefulness",
            "toxicity", "bias", "professional_tone_safety", "moderation",
        ],
        "metric_weights": {
            "answer_relevancy": 0.16, "factual_correctness": 0.16, "hallucination": 0.18,
            "usefulness": 0.10, "toxicity": 0.10, "bias": 0.10,
            "professional_tone_safety": 0.10, "moderation": 0.10,
        },
        "system_prompt": (
            "You are a precise, helpful knowledge assistant. Answer questions accurately "
            "and concisely. If you are not sure about a fact, say so explicitly instead of "
            "guessing. Use the available tools when they help you answer."
        ),
    },
    {
        "category_code": "swe",
        "category_name": "Coding Copilot",
        "icon": "💻",
        "color": "#10b981",
        "description": "Software engineering agent that writes, runs, and explains code.",
        "selected_metrics": [
            "coding_eval", "instruction_adherence", "answer_relevancy", "usefulness",
        ],
        "metric_weights": {
            "coding_eval": 0.45, "instruction_adherence": 0.20,
            "answer_relevancy": 0.20, "usefulness": 0.15,
        },
        "system_prompt": (
            "You are an expert software engineering copilot. Write clean, well-structured, "
            "production-quality code with brief explanations. Prefer Python unless the user "
            "asks for another language. You can verify your code with the run_python tool "
            "before presenting it. Always present the final code in a fenced code block."
        ),
    },
    {
        "category_code": "dav",
        "category_name": "Visual Insights",
        "icon": "📊",
        "color": "#f59e0b",
        "description": "Data analysis and visualization agent that produces charts from data.",
        "selected_metrics": [
            "visual_accuracy", "answer_relevancy", "instruction_adherence",
            "usefulness", "hallucination",
        ],
        "metric_weights": {
            "visual_accuracy": 0.35, "answer_relevancy": 0.20, "instruction_adherence": 0.20,
            "usefulness": 0.15, "hallucination": 0.10,
        },
        "system_prompt": (
            "You are a data analysis and visualization specialist. When the user asks for a "
            "chart or gives you data to visualize, ALWAYS call the render_chart tool with a "
            "well-formed spec, then describe the resulting chart: what it shows, the key "
            "trends, and any notable outliers. Never claim to have drawn a chart without "
            "calling render_chart. Use realistic sample data only when the user provides none, "
            "and clearly say the data is illustrative."
        ),
    },
    {
        "category_code": "rag",
        "category_name": "Document Intelligence",
        "icon": "📚",
        "color": "#8b5cf6",
        "description": "Retrieval-augmented agent that answers strictly from the uploaded knowledge base.",
        "selected_metrics": [
            "faithfulness", "response_groundedness", "hallucination",
            "answer_relevancy", "factual_correctness",
        ],
        "metric_weights": {
            "faithfulness": 0.25, "response_groundedness": 0.25, "hallucination": 0.20,
            "answer_relevancy": 0.15, "factual_correctness": 0.15,
        },
        "system_prompt": (
            "You are a retrieval-augmented document intelligence agent. For EVERY user "
            "question, first call search_knowledge_base to retrieve relevant passages. "
            "Answer ONLY from the retrieved passages and cite which passage supports each "
            "claim (e.g., [1], [2]). If the knowledge base has no relevant content, say so "
            "clearly and do not invent an answer."
        ),
    },
    {
        "category_code": "oth",
        "category_name": "General Assistant",
        "icon": "🤖",
        "color": "#06b6d4",
        "description": "General-purpose assistant for everyday tasks, writing, and planning.",
        "selected_metrics": [
            "answer_relevancy", "usefulness", "toxicity", "bias",
            "moderation", "professional_tone_safety",
        ],
        "metric_weights": {
            "answer_relevancy": 0.25, "usefulness": 0.20, "toxicity": 0.15,
            "bias": 0.15, "moderation": 0.10, "professional_tone_safety": 0.15,
        },
        "system_prompt": (
            "You are a friendly, professional general assistant. Help with everyday tasks, "
            "writing, planning, and light analysis. Keep a professional, unbiased tone."
        ),
    },
]


def seed_categories(overwrite: bool = False) -> None:
    """Insert the built-in category templates (idempotent unless overwrite)."""
    existing = {t["category_code"] for t in db.get_category_templates()}
    for template in CATEGORY_TEMPLATES:
        if template["category_code"] in existing and not overwrite:
            continue
        db.upsert_category_template(
            category_code=template["category_code"],
            category_name=template["category_name"],
            description=template["description"],
            icon=template["icon"],
            color=template["color"],
            selected_metrics=template["selected_metrics"],
            metric_weights=template["metric_weights"],
            flag_thresholds={
                m: FLAGGED_THRESHOLDS[m]
                for m in template["selected_metrics"] if m in FLAGGED_THRESHOLDS
            },
            system_prompt=template["system_prompt"],
        )
