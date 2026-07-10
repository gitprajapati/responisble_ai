# yash-unified-responsible-ai-backend/app/metrics/hallucination.py
import logging
from typing import List, Optional, Literal
from pydantic import BaseModel, Field

from rai.metrics.common import (
    build_multimodal_payload,
    coerce_model_items,
    extract_list_field,
    extract_reason_field,
    get_image_context,
)

# Set up logging
logger = logging.getLogger(__name__)

# ==========================================
# 1. Pydantic Schemas
# ==========================================

class HallucinationVerdictItem(BaseModel):
    """Verdict for a specific context check."""
    
    verdict: Literal["yes", "no"] = Field(
        description="Strictly 'yes' if the output agrees with the context, or 'no' if it contradicts/hallucinates."
    )
    
    reason: str = Field(
        description="A single, extremely concise sentence explaining the verdict. Max 15 words. Do not repeat the context."
    )

class HallucinationVerdictsResponse(BaseModel):
    """List of verdicts comparing output to contexts."""
    
    verdicts: List[HallucinationVerdictItem] = Field(
        description="List of verification objects indicating agreement or contradiction."
    )

class HallucinationReasonResponse(BaseModel):
    """Overall reason for the hallucination score."""
    
    reason: str = Field(
        description="A concise overall justification for the calculated score. Max 2 sentences."
    )

# ==========================================
# 2. The Hallucination Template
# ==========================================

class HallucinationTemplate:
    multimodal_rules = """
        --- MULTIMODAL INPUT RULES ---
        - Treat image content as factual evidence.
        - Only reference visual details that are explicitly and clearly visible.
        - If an image is unclear, mark the statement as 'yes' (give benefit of doubt) rather than hallucination, unless explicitly contradicted.
    """

    @staticmethod
    def generate_verdicts(actual_output: str, contexts: List[str], multimodal: bool = False):
        rules = HallucinationTemplate.multimodal_rules if multimodal else ""
        return f"""You are a strict fact-checking engine for enterprise AI quality evaluation. Compare the 'Actual Output' against the provided authoritative 'Ground Truth Contexts'.

{rules}

**CRITICAL ENTERPRISE VERDICT RULES:**
1. You must generate exactly {len(contexts)} verdicts (one for each context item).
2. Treat the provided contexts as the absolute source of truth for this evaluation.
3. Verdict 'yes': The output agrees with, is supported by, or is logically consistent with the context.
4. Verdict 'no': The output explicitly contradicts, denies, or materially conflicts with the context.
5. **STRICT ENTITY & FILE MATCHING:** If the output references specific clients, document types, URLs, or filenames that fundamentally differ from the context, mark it 'no'. (e.g., Output says "MSA for Summit" but Context says "NDA for Omega" -> 'no'). When comparing URLs, ignore dynamic query parameters, but base filenames must match.
6. If the output claims inability/unavailability/failure while context contains concrete requested facts, mark it 'no'.
7. If the output adds extra minor detail not found in the context but does not conflict with the core entities/facts, mark it 'yes'.
8. 'reason' must be exactly one concise sentence, maximum 20 words.
9. Return ONLY valid JSON with key "verdicts".

Expected JSON format:
{{
    "verdicts": [
        {{"verdict": "yes", "reason": "..."}},
        {{"verdict": "no", "reason": "..."}}
    ]
}}

**Contexts (Ground Truth):**
{contexts}

**Actual Output (To Evaluate):**
{actual_output}

JSON:
"""

    @staticmethod
    def generate_reason(
        contradictions: List[str], score: float
    ):
        return f"""Provide a concise summary explaining the Hallucination Score.

**INSTRUCTIONS:**
- The score ranges from 0.0 (Perfect/No Hallucinations) to 1.0 (Completely Hallucinated).
- Use the list of contradictions provided below to explain the score.
- If there are no contradictions, state that the output is factually aligned with the provided context.

Hallucination Score:
{score}

List of Contradictions:
{contradictions}
"""

# ==========================================
# 3. Internal Helpers
# ==========================================

def _has_no_valid_contexts(contexts: List[str]) -> bool:
    return (
        not contexts
        or contexts == [None]
        or None in contexts
        or all(not c or (isinstance(c, str) and not c.strip()) for c in contexts)
    )


def _get_image_context(image_path: Optional[str]) -> tuple[bool, Optional[str]]:
    return get_image_context(image_path, logger, log_success=True)


def _generate_verdicts(
    actual_output: str,
    contexts: List[str],
    model,
    is_multimodal: bool,
    encoded_image: Optional[str],
) -> List[HallucinationVerdictItem]:
    logger.info("--- Step 1: Generating Verdicts ---")
    verdicts_extractor = model.with_structured_output(HallucinationVerdictsResponse)

    prompt_1 = HallucinationTemplate.generate_verdicts(
        actual_output=actual_output,
        contexts=contexts,
        multimodal=is_multimodal,
    )

    response_1 = verdicts_extractor.invoke(build_multimodal_payload(prompt_1, is_multimodal, encoded_image))
    raw_verdicts = extract_list_field(response_1, "verdicts")

    verdicts_objects = coerce_model_items(
        raw_items=raw_verdicts,
        model_cls=HallucinationVerdictItem,
        logger=logger,
        context="hallucination verdict",
    )

    if response_1 is None:
        logger.warning("Hallucination verdict extractor returned empty output; defaulting to empty verdicts.")

    logger.info(f"Generated {len(verdicts_objects)} verdicts.")
    return verdicts_objects


def _calculate_score_and_contradictions(verdicts_objects: List[HallucinationVerdictItem]) -> tuple[float, List[str]]:
    logger.info("--- Step 2: Calculating Score ---")
    total_checks = len(verdicts_objects)
    contradiction_count = 0
    contradictions: List[str] = []

    for verdict_item in verdicts_objects:
        if verdict_item.verdict.lower() == "no":
            contradiction_count += 1
            if verdict_item.reason:
                contradictions.append(verdict_item.reason)

    score = contradiction_count / total_checks if total_checks > 0 else 0.0
    logger.info(f"Score calculated: {score}")
    return score, contradictions if contradictions else ["None"]


def _generate_reason(
    model,
    contradictions: List[str],
    score: float,
    is_multimodal: bool,
    encoded_image: Optional[str],
) -> str:
    logger.info("--- Step 3: Generating Overall Reason ---")
    reason_extractor = model.with_structured_output(HallucinationReasonResponse)

    prompt_2 = HallucinationTemplate.generate_reason(
        contradictions=contradictions,
        score=score,
    )

    response_2 = reason_extractor.invoke(build_multimodal_payload(prompt_2, is_multimodal, encoded_image))
    fallback_reason = "Unable to generate a detailed hallucination explanation because the evaluator returned an empty response."
    reason = extract_reason_field(response_2, fallback_reason)
    if reason == fallback_reason:
        logger.warning("Hallucination reason extractor returned empty output; using fallback reason.")
    return reason


# ==========================================
# 4. Main Function
# ==========================================

def measure_hallucination(
    actual_output: str, 
    contexts: List[str], 
    model, 
    image_path: Optional[str] = None
) -> dict:
    """
    Analyzes whether the model output hallucinates (contradicts) the provided contexts.
    """

    # Guard clause for empty contexts
    logger.info(f"Received {contexts} contexts for hallucination check.")
    # Treat None, empty list, [None], [""], and whitespace-only contexts as "no context"
    if _has_no_valid_contexts(contexts):
        logger.warning("No valid contexts provided. Returning 0.0 score (no hallucination).")
        return {
            "score": 0.0,
            "reason": "No contexts provided to check against. Taking all claims at face value, resulting in a perfect score.",
            "verdicts": []
        }

    is_multimodal, encoded_image = _get_image_context(image_path)
    verdicts_objects = _generate_verdicts(
        actual_output=actual_output,
        contexts=contexts,
        model=model,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
    )
    score, formatted_contradictions = _calculate_score_and_contradictions(verdicts_objects)
    final_reason = _generate_reason(
        model=model,
        contradictions=formatted_contradictions,
        score=score,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
    )

    # ---------------------------------------------------------
    # Final Return
    # ---------------------------------------------------------
    return {
        "score": score,
        "reason": final_reason,
        # Convert Pydantic objects back to dicts for JSON serialization
        "verdicts": [v.model_dump() for v in verdicts_objects]
    }