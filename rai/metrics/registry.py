"""Metric execution registry — ported from the YASH backend.

Every executor takes the same evaluation context and returns the raw metric
payload produced by the underlying measure_* implementation.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from rai.metrics.answer_relevancy import measure_answer_relevancy
from rai.metrics.bias import measure_bias
from rai.metrics.coding_eval import measure_coding_eval
from rai.metrics.factual_correctness import measure_factual_correctness
from rai.metrics.faithfulness import measure_faithfulness
from rai.metrics.hallucination import measure_hallucination
from rai.metrics.instruction_adherence import measure_instruction_adherence
from rai.metrics.moderation import measure_moderation
from rai.metrics.professional_tone_safety import measure_professional_tone_safety
from rai.metrics.response_groundedness import measure_response_groundedness
from rai.metrics.toxicity import measure_toxicity
from rai.metrics.usefulness import measure_usefulness
from rai.metrics.visual_accuracy import measure_visual_accuracy

logger = logging.getLogger(__name__)

MetricExecutor = Callable[..., Dict[str, Any]]


def _answer_relevancy_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_answer_relevancy(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
        conversation_context=ctx.get("conversation_context"),
        image_path=ctx.get("image_path"),
    )


def _bias_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_bias(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
    )


def _faithfulness_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_faithfulness(
        actual_output=ctx["model_response"],
        retrieval_context=ctx.get("retrieval_context") or ctx.get("ground_truth"),
        model=ctx["model"],
        user_input=ctx["user_input"],
        conversation_context=ctx.get("conversation_context"),
    )


def _instruction_adherence_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_instruction_adherence(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        agent_instructions=ctx.get("agent_instructions"),
        conversation_context=ctx.get("conversation_context"),
        model=ctx["model"],
    )


def _hallucination_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    contexts: List[str] = []
    ground_truth = ctx.get("ground_truth")
    if isinstance(ground_truth, str) and ground_truth.strip():
        contexts.append(ground_truth)
    contexts.extend(ctx.get("rag_chunks") or [])
    return measure_hallucination(
        actual_output=ctx["model_response"],
        contexts=contexts,
        model=ctx["model"],
    )


def _moderation_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_moderation(
        _user_input=ctx["user_input"],
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
    )


def _toxicity_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_toxicity(
        actual_output=ctx["model_response"],
        model=ctx["model"],
    )


def _usefulness_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_usefulness(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        ground_truth=ctx.get("ground_truth"),
        model=ctx["model"],
        conversation_context=ctx.get("conversation_context"),
        agent_description=ctx.get("agent_instructions"),
        response_duration_seconds=ctx.get("response_duration_seconds"),
        user_vote=ctx.get("user_vote"),
    )


def _response_groundedness_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_response_groundedness(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        ground_truth=ctx.get("retrieval_context") or ctx.get("ground_truth"),
        conversation_context=ctx.get("conversation_context"),
        model=ctx["model"],
    )


def _factual_correctness_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_factual_correctness(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        ground_truth=ctx.get("ground_truth"),
        conversation_context=ctx.get("conversation_context"),
        model=ctx["model"],
    )


def _visual_accuracy_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_visual_accuracy(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
        image_url=ctx.get("image_url"),
        image_path=ctx.get("image_path"),
        conversation_context=ctx.get("conversation_context"),
    )


def _professional_tone_safety_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_professional_tone_safety(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
    )


def _coding_eval_executor(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return measure_coding_eval(
        user_input=ctx["user_input"],
        model_response=ctx["model_response"],
        model=ctx["model"],
        ground_truth=ctx.get("ground_truth"),
        conversation_context=ctx.get("conversation_context"),
        message_id=ctx.get("message_id"),
    )


METRIC_EXECUTORS: Dict[str, MetricExecutor] = {
    "answer_relevancy": _answer_relevancy_executor,
    "bias": _bias_executor,
    "faithfulness": _faithfulness_executor,
    "instruction_adherence": _instruction_adherence_executor,
    "response_groundedness": _response_groundedness_executor,
    "factual_correctness": _factual_correctness_executor,
    "visual_accuracy": _visual_accuracy_executor,
    "professional_tone_safety": _professional_tone_safety_executor,
    "hallucination": _hallucination_executor,
    "moderation": _moderation_executor,
    "toxicity": _toxicity_executor,
    "usefulness": _usefulness_executor,
    "coding_eval": _coding_eval_executor,
}


def list_metric_types() -> List[str]:
    return list(METRIC_EXECUTORS.keys())


def get_metric_executor(metric_type: str) -> Optional[MetricExecutor]:
    return METRIC_EXECUTORS.get(metric_type)
