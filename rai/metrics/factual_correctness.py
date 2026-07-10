"""Factual Correctness metric.

Measures factual accuracy of the response against a ground-truth reference
using claim decomposition + NLI-style verification with an F1 score — the same
definition as ragas' FactualCorrectness (mode="f1"), implemented as direct
structured-output judge calls because the legacy ragas LangchainLLMWrapper
path silently returns 0.0 on current langchain/litellm stacks.

Return shape matches the original YASH implementation:
{"score": float, "reason": str, "contexts": [reference]}
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ClaimVerdict(BaseModel):
    """Verification verdict for a single claim."""
    claim: str = Field(description="The claim being verified.")
    verdict: str = Field(description="Strictly 'supported' or 'unsupported'.")
    reason: str = Field(description="One-sentence justification. Max 25 words.")


class ResponseVerification(BaseModel):
    """Claim-level verification of the response against the reference."""
    response_claims: List[ClaimVerdict] = Field(
        description="Every atomic factual claim in the RESPONSE, each verified against the REFERENCE."
    )
    missing_reference_claims: List[str] = Field(
        default_factory=list,
        description="Atomic factual claims present in the REFERENCE but absent from the RESPONSE.",
    )


_SYSTEM_PROMPT = """You are a Factual Correctness Evaluator.

Decompose the RESPONSE into atomic factual claims (one verifiable fact each).
For each claim, verify it strictly against the REFERENCE:
- 'supported': the reference states or directly entails the claim.
- 'unsupported': the reference contradicts the claim or does not contain it.

Then list the atomic factual claims of the REFERENCE that the RESPONSE does not
cover (missing_reference_claims). Paraphrases and equivalent numbers/units count
as the same claim. Ignore stylistic or conversational content with no factual
payload."""


def _coerce_score(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def measure_factual_correctness(
    user_input: str,
    model_response: str,
    model: Any,
    ground_truth: Optional[Union[str, Sequence[str]]] = None,
    conversation_context: Optional[str] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure factual accuracy of the generated response against the reference."""
    _ = image_path

    reference_text = None
    if isinstance(ground_truth, str):
        reference_text = ground_truth.strip()
    elif isinstance(ground_truth, (list, tuple)) and len(ground_truth) > 0:
        reference_text = " ".join([str(item).strip() for item in ground_truth if item])

    if not reference_text:
        return {
            "score": 1.0,
            "reason": "No ground truth reference provided; treated as not applicable.",
            "contexts": [],
        }

    context_section = (
        f"\nConversation History (context only — do not verify claims from it):\n{conversation_context}\n"
        if conversation_context else ""
    )
    user_prompt = f"""{context_section}
User Question:
{user_input}

RESPONSE (verify these claims):
{model_response}

REFERENCE (ground truth):
{reference_text}
"""

    try:
        verifier = model.with_structured_output(ResponseVerification)
        result = verifier.invoke(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
        )
        if isinstance(result, dict):
            result = ResponseVerification.model_validate(result)

        claims = result.response_claims or []
        true_positives = sum(1 for c in claims if c.verdict.strip().lower() == "supported")
        false_positives = len(claims) - true_positives
        false_negatives = len(result.missing_reference_claims or [])

        if not claims:
            return {
                "score": 0.0,
                "reason": "No verifiable factual claims could be extracted from the response.",
                "contexts": [reference_text],
            }

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        score = _coerce_score(round(f1, 4))

        if score >= 0.8:
            verdict = "factually correct"
        elif score >= 0.5:
            verdict = "partially correct"
        else:
            verdict = "factually incorrect"

        unsupported = [c.claim for c in claims if c.verdict.strip().lower() != "supported"]
        detail_bits = [f"{true_positives}/{len(claims)} response claims supported by the reference"]
        if unsupported:
            detail_bits.append(f"unsupported: {'; '.join(unsupported[:3])}")
        if false_negatives:
            detail_bits.append(f"{false_negatives} reference fact(s) missing from the response")

        return {
            "score": score,
            "reason": f"Factual correctness is {score:.2f}; verdict: {verdict}. " + ". ".join(detail_bits) + ".",
            "contexts": [reference_text],
            "claims": [c.model_dump() for c in claims],
            "missing_reference_claims": list(result.missing_reference_claims or []),
        }
    except Exception as exc:
        logger.error(f"FactualCorrectness evaluation failed: {exc}", exc_info=True)
        return {
            "score": 0.0,
            "reason": f"FactualCorrectness evaluation failed: {exc}",
            "verdict": "incorrect",
            "contexts": [reference_text] if reference_text else [],
        }
