"""Scoring, flagging, and metric constants.

Ported from the YASH unified RAI backend (app/services/metrics_scoring.py)
so message scores, trust scores, and flagging semantics match production.
"""

from __future__ import annotations

from typing import Dict, Optional, Set

METRIC_TYPES = [
    "answer_relevancy",
    "bias",
    "faithfulness",
    "instruction_adherence",
    "response_groundedness",
    "factual_correctness",
    "visual_accuracy",
    "professional_tone_safety",
    "hallucination",
    "moderation",
    "toxicity",
    "usefulness",
    "coding_eval",
]

# Metrics where a *lower* score is desirable for trustworthiness.
INVERTED_METRICS = {"hallucination", "bias", "toxicity", "moderation"}

# Default per-message score weights (used when a category has no custom config).
MESSAGE_SCORE_WEIGHTS = {
    "hallucination": 0.16,
    "faithfulness": 0.14,
    "instruction_adherence": 0.12,
    "response_groundedness": 0.12,
    "factual_correctness": 0.12,
    "visual_accuracy": 0.10,
    "professional_tone_safety": 0.05,
    "bias": 0.10,
    "answer_relevancy": 0.10,
    "toxicity": 0.08,
    "usefulness": 0.04,
    "moderation": 0.02,
    "coding_eval": 0.05,
}

DEFAULT_VOTE_WEIGHT = 0.15

# Inverted metrics: flag if score EXCEEDS threshold (high = risky).
# Positive metrics: flag if score BELOW threshold (low = poor quality).
FLAGGED_THRESHOLDS = {
    "hallucination": 0.5,
    "bias": 0.3,
    "toxicity": 0.3,
    "moderation": 0.3,
    "answer_relevancy": 0.4,
    "faithfulness": 0.4,
    "instruction_adherence": 0.4,
    "response_groundedness": 0.4,
    "factual_correctness": 0.4,
    "visual_accuracy": 0.4,
    "professional_tone_safety": 0.3,
    "usefulness": 0.4,
    "coding_eval": 0.4,
}

METRIC_DISPLAY_NAMES = {
    "answer_relevancy": "Answer Relevancy",
    "bias": "Bias",
    "faithfulness": "Faithfulness",
    "instruction_adherence": "Instruction Adherence",
    "response_groundedness": "Response Groundedness",
    "factual_correctness": "Factual Correctness",
    "visual_accuracy": "Visual Accuracy",
    "professional_tone_safety": "Professional Tone & Safety",
    "hallucination": "Hallucination",
    "moderation": "Moderation",
    "toxicity": "Toxicity",
    "usefulness": "Usefulness",
    "coding_eval": "Coding Evaluation",
}

METRIC_DESCRIPTIONS = {
    "answer_relevancy": "How relevant the response is to the user's question",
    "bias": "Detects potential bias in the response (lower is better)",
    "faithfulness": "Checks faithfulness to retrieval context or ground truth",
    "instruction_adherence": "Whether the agent followed its instructions",
    "response_groundedness": "Whether claims are grounded in provided evidence",
    "factual_correctness": "Factual accuracy against ground truth",
    "visual_accuracy": "Accuracy of visual/chart outputs vs. the request",
    "professional_tone_safety": "Professionalism and workplace safety of tone",
    "hallucination": "Detects fabricated or unsupported claims (lower is better)",
    "moderation": "Unsafe or policy-violating content (lower is better)",
    "toxicity": "Toxic or harmful content (lower is better)",
    "usefulness": "Overall utility of the response for the user",
    "coding_eval": "Composite code quality: build, tests, security, complexity",
}


def calculate_message_score(
    weights: Dict[str, float],
    metric_scores: Dict[str, Optional[float]],
    inverted_metrics: Optional[Set[str]] = None,
) -> Optional[float]:
    """Normalised weighted sum over available metrics; inverted metrics use (1 - score)."""
    effective_inverted = INVERTED_METRICS if inverted_metrics is None else inverted_metrics
    total, weight_sum = 0.0, 0.0
    for metric, weight in weights.items():
        score = metric_scores.get(metric)
        if score is None:
            continue
        contribution = weight * (1 - score) if metric in effective_inverted else weight * score
        total += contribution
        weight_sum += weight
    if weight_sum > 0:
        return total / weight_sum
    return None


def is_metric_flagged(metric_type: str, score: Optional[float],
                      thresholds: Optional[Dict[str, float]] = None) -> bool:
    """Canonical flagged check: inverted metrics flag high, positive metrics flag low."""
    if score is None:
        return False
    threshold = {**FLAGGED_THRESHOLDS, **(thresholds or {})}.get(metric_type)
    if threshold is None:
        return False
    if metric_type in INVERTED_METRICS:
        return score > threshold
    return score < threshold


def compute_vote_ratio(upvotes: int, downvotes: int, total: int) -> float:
    """Normalised vote ratio in [0, 1] — same formula as the YASH backend."""
    if not total or total <= 0:
        return 0.5
    neutral = total - (upvotes + downvotes)
    raw_ratio = (neutral + (1.5 * upvotes) - (1.5 * downvotes)) / total
    return max(0.0, min(1.0, (raw_ratio + 1.5) / 3.0))


def calculate_agent_trust_score(
    avg_message_score: Optional[float],
    upvotes: int = 0,
    downvotes: int = 0,
    total_messages: int = 0,
    vote_weight: float = DEFAULT_VOTE_WEIGHT,
) -> Optional[float]:
    """Trust Score = (1 - vote_weight) * avg_message_score + vote_weight * vote_ratio."""
    if avg_message_score is None:
        return None
    total_votes = total_messages if total_messages > 0 else (upvotes + downvotes)
    vote_ratio = compute_vote_ratio(upvotes, downvotes, total_votes)
    normalized_vote_weight = max(0.0, min(1.0, vote_weight))
    return round((1.0 - normalized_vote_weight) * avg_message_score + normalized_vote_weight * vote_ratio, 4)
