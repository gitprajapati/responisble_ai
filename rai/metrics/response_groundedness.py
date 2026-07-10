import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Union


logger = logging.getLogger(__name__)


def _coerce_score(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _normalize_retrieved_contexts(
    ground_truth: Optional[Union[str, Sequence[str]]],
) -> List[str]:
    if ground_truth is None:
        return []

    if isinstance(ground_truth, str):
        cleaned = ground_truth.strip()
        return [cleaned] if cleaned else []

    contexts: List[str] = []
    for item in ground_truth:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            contexts.append(cleaned)
    return contexts


def _run_async(coro_factory: Callable[[], Any]) -> Any:
    """Run async scoring in both normal sync and already-running event loop contexts."""
    try:
        return asyncio.run(coro_factory())
    except RuntimeError as exc:
        if "cannot be called from a running event loop" not in str(exc):
            raise

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: asyncio.run(coro_factory()))
            return future.result(timeout=180)


def _build_single_turn_sample(
    sample_cls: Any,
    user_input: Optional[str],
    model_response: str,
    retrieved_contexts: List[str],
) -> Any:
    try:
        return sample_cls(
            user_input=(user_input or ""),
            response=model_response,
            retrieved_contexts=retrieved_contexts,
        )
    except Exception:
        return sample_cls(
            response=model_response,
            retrieved_contexts=retrieved_contexts,
        )


def measure_response_groundedness(
    user_input: str,
    model_response: str,
    model: Any,
    ground_truth: Optional[Union[str, Sequence[str]]] = None,
    conversation_context: Optional[str] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure how well the response is grounded in provided ground truth context."""
    _ = conversation_context
    _ = image_path

    retrieved_contexts = _normalize_retrieved_contexts(ground_truth)
    if not retrieved_contexts:
        return {
            "score": 1.0,
            "reason": "No ground truth context provided; treated as not applicable.",
            "contexts": [],
        }

    try:
        import rai.metrics._ragas_compat  # noqa: F401  (must precede ragas imports)
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import ResponseGroundedness

        wrapped_llm = LangchainLLMWrapper(model)
        metric = ResponseGroundedness(llm=wrapped_llm)
        sample = _build_single_turn_sample(
            sample_cls=SingleTurnSample,
            user_input=user_input,
            model_response=model_response,
            retrieved_contexts=retrieved_contexts,
        )

        if hasattr(metric, "single_turn_score"):
            raw_score = metric.single_turn_score(sample)
        elif hasattr(metric, "single_turn_ascore"):
            raw_score = _run_async(lambda: metric.single_turn_ascore(sample))
        else:
            raise AttributeError("ResponseGroundedness metric does not expose a scoring method")

        score = _coerce_score(raw_score)
        if score >= 0.8:
            verdict = "well grounded"
        elif score >= 0.5:
            verdict = "partially grounded"
        else:
            verdict = "weakly grounded"

        return {
            "score": score,
            "reason": f"Response groundedness is {score:.2f}; verdict: {verdict}.",
            "contexts": retrieved_contexts,
        }
    except Exception as exc:
        logger.exception("ResponseGroundedness evaluation failed")
        return {
            "score": 0.0,
            "reason": f"ResponseGroundedness evaluation failed: {exc}",
            "contexts": retrieved_contexts,
        }