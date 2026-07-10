"""Evaluation engine.

Runs category-selected metrics for stored messages, normalizes results,
applies flag thresholds, and persists everything to SQLite — mirroring the
YASH metric evaluation job pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from rai.core import database as db
from rai.core import scoring, storage
from rai.core.llm import get_metrics_model
from rai.metrics.registry import get_metric_executor

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


def build_conversation_context(thread_id: str, message_id: str) -> Optional[str]:
    """Prior exchanges in the thread, formatted for the LLM judges."""
    messages = db.list_messages(thread_id)
    prior: List[str] = []
    for message in messages:
        if message["message_id"] == message_id:
            break
        prior.append(f"User: {message['user_input']}")
        prior.append(f"Assistant: {message['agent_response']}")
    if not prior:
        return None
    # Keep the most recent 10 exchanges to bound judge prompt size.
    return "\n".join(prior[-20:])


def build_tool_activity_note(message: Dict[str, Any]) -> Optional[str]:
    """Verified tool activity for the response, surfaced to the LLM judges.

    Without this, judges only see the response text and falsely penalise
    claims like "I have created a chart" even though the platform verified
    the render_chart tool ran and produced an artifact.
    """
    trace = message.get("tool_trace") or []
    calls = [t for t in trace if t.get("kind") == "call"]
    if not calls and not message.get("image_path"):
        return None
    lines = ["[Platform-verified tool activity for THIS response — treat as ground fact:]"]
    for call in calls:
        args = str(call.get("args") or "")[:200]
        lines.append(f"- The agent invoked the tool '{call.get('tool')}' with args: {args}")
    for result in (t for t in trace if t.get("kind") == "result"):
        lines.append(f"  → tool '{result.get('tool')}' returned: {str(result.get('content'))[:200]}")
    if message.get("image_path"):
        lines.append("- A visual artifact (chart image) was produced and attached to this response.")
    return "\n".join(lines)


def build_evaluation_context(message: Dict[str, Any], model: Any) -> Dict[str, Any]:
    rag_chunks = message.get("rag_chunks") or []
    conversation_context = build_conversation_context(message["thread_id"], message["message_id"])
    tool_note = build_tool_activity_note(message)
    if tool_note:
        conversation_context = f"{conversation_context}\n\n{tool_note}" if conversation_context else tool_note
    return {
        "message_id": message["message_id"],
        "user_input": message["user_input"],
        "model_response": message["agent_response"],
        "ground_truth": message.get("ground_truth"),
        "conversation_context": conversation_context,
        "agent_instructions": message.get("agent_instructions"),
        "rag_chunks": rag_chunks,
        "retrieval_context": rag_chunks if rag_chunks else None,
        **storage.resolve_for_metric(message.get("image_path")),
        "response_duration_seconds": message.get("response_duration_seconds"),
        "user_vote": message.get("user_vote"),
        "model": model,
    }


def normalize_metric_result(metric_type: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map heterogeneous metric payloads to (score, reason, details)."""
    if metric_type == "coding_eval":
        score = raw.get("overall_score")
        reason = raw.get("reasons") or raw.get("reason")
    else:
        score = raw.get("score")
        reason = raw.get("reason")
    try:
        score = None if score is None else max(0.0, min(1.0, float(score)))
    except (TypeError, ValueError):
        score = None
    return {"score": score, "reason": reason, "details": raw}


def compute_metrics_for_message(
    message: Dict[str, Any],
    metric_types: Optional[List[str]] = None,
    thresholds: Optional[Dict[str, float]] = None,
    progress: Optional[ProgressCallback] = None,
) -> List[Dict[str, Any]]:
    """Compute and persist the given metrics (default: category template metrics)."""
    template = db.get_category_template(message["category_code"]) or {}
    selected = metric_types or template.get("selected_metrics") or []
    effective_thresholds = {**(template.get("flag_thresholds") or {}), **(thresholds or {})}

    model = get_metrics_model()
    context = build_evaluation_context(message, model)

    results: List[Dict[str, Any]] = []
    total = len(selected)
    for index, metric_type in enumerate(selected, start=1):
        if progress:
            progress(index - 1, total, metric_type)
        executor = get_metric_executor(metric_type)
        if executor is None:
            logger.warning("Unknown metric type: %s", metric_type)
            continue
        try:
            raw = executor(context)
            normalized = normalize_metric_result(metric_type, raw)
            flagged = scoring.is_metric_flagged(metric_type, normalized["score"], effective_thresholds)
            db.save_metric_result(
                message_id=message["message_id"],
                metric_type=metric_type,
                score=normalized["score"],
                reason=normalized["reason"],
                flagged=flagged,
                details=normalized["details"],
                status="completed",
            )
            results.append({"metric_type": metric_type, **normalized, "flagged": flagged})
        except Exception as exc:
            logger.exception("Metric %s failed for message %s", metric_type, message["message_id"])
            db.save_metric_result(
                message_id=message["message_id"],
                metric_type=metric_type,
                score=None,
                reason=None,
                flagged=False,
                details={},
                status="failed",
                error=str(exc),
            )
            results.append({"metric_type": metric_type, "score": None, "reason": str(exc),
                            "details": {}, "flagged": False, "error": str(exc)})
        if progress:
            progress(index, total, metric_type)
    return results


def message_score_for(message_id: str, category_code: str) -> Optional[float]:
    """Weighted message score from stored results using category weights."""
    template = db.get_category_template(category_code) or {}
    weights = template.get("metric_weights") or {}
    results = db.get_metric_results(message_id)
    metric_scores = {r["metric_type"]: r["score"] for r in results if r["status"] == "completed"}
    if not weights:
        weights = {m: scoring.MESSAGE_SCORE_WEIGHTS.get(m, 0.05) for m in metric_scores}
    return scoring.calculate_message_score(weights, metric_scores)


def run_evaluation_job(
    messages: List[Dict[str, Any]],
    scope: str,
    only_missing: bool = False,
    progress: Optional[ProgressCallback] = None,
) -> str:
    """Evaluate a batch of messages; returns the job id."""
    job_id = db.create_job(scope=scope, total_units=len(messages))
    completed = 0
    try:
        for message in messages:
            metric_types = None
            if only_missing:
                template = db.get_category_template(message["category_code"]) or {}
                selected = template.get("selected_metrics") or []
                existing = {
                    r["metric_type"] for r in db.get_metric_results(message["message_id"])
                    if r["status"] == "completed"
                }
                metric_types = [m for m in selected if m not in existing]
                if not metric_types:
                    completed += 1
                    db.update_job(job_id, completed_units=completed)
                    if progress:
                        progress(completed, len(messages), message["message_id"])
                    continue
            compute_metrics_for_message(message, metric_types=metric_types)
            completed += 1
            db.update_job(job_id, completed_units=completed)
            if progress:
                progress(completed, len(messages), message["message_id"])
        db.update_job(job_id, status="completed")
    except Exception as exc:
        logger.exception("Evaluation job %s failed", job_id)
        db.update_job(job_id, status="failed", error=str(exc))
    return job_id
