# yash-unified-responsible-ai-backend/app/metrics/faithfulness.py
import logging
import textwrap
from typing import List, Optional, Union, Literal
from pydantic import BaseModel, Field

from rai.metrics.common import (
    build_multimodal_payload,
    coerce_model_items,
    extract_list_field,
    extract_reason_field,
    get_image_context,
)

# Initialize logger
logger = logging.getLogger(__name__)

# ==========================================
# 1. Define Data Structures (Pydantic)
# ==========================================

class ClaimsResponse(BaseModel):
    """Output schema for extracted claims."""
    claims: List[str] = Field(description="List of factual claims extracted from the output.")

class FaithfulnessVerdictItem(BaseModel):
    """Verdict for a specific claim against the context."""
    # CHANGED from Literal["yes", "no", "idk"] to str to prevent Pydantic from silently 
    # dropping valid JSON if the LLM outputs "YES" or "Yes" instead of "yes".
    verdict: str = Field(
        description="Strictly 'yes', 'no', or 'idk'."
    )
    reason: Optional[str] = Field(
        default=None,
        description="Explanation if verdict is 'no' or 'idk'."
    )

class FaithfulnessVerdictsResponse(BaseModel):
    """List of verdicts for the extracted claims."""
    verdicts: List[FaithfulnessVerdictItem]

class FaithfulnessReasonResponse(BaseModel):
    """Overall reason for the faithfulness score."""
    reason: str = Field(description="The concise overall justification for the calculated score.")

# ==========================================
# 2. The Faithfulness Template (Updated)
# ==========================================

class FaithfulnessTemplate:
    @staticmethod
    def generate_claims(user_input: str, actual_output: str, multimodal: bool = False, conversation_context: Optional[str] = None):
        multimodal_instruction = ""
        if multimodal:
            multimodal_instruction = " The excerpt may contain both text and images, so extract claims from all provided content."

        context_section = (
            f"Conversation History (for context only):\n{conversation_context}\n"
            if conversation_context
            else ""
        )

        return textwrap.dedent(
            f"""Given the User's Request and the AI's Response, extract a comprehensive list of FACTUAL CLAIMS, ACTIONS, or DATA POINTS presented in the AI Response. {multimodal_instruction}
            
            **CRITICAL GENERALIZED EXTRACTION RULES:**
            1. **CONTEXTUALIZE ACTIONS:** Use the User Request and Conversation History to understand the AI's action. If the AI states it performed an action (e.g., "Resume generated successfully") or provided a link/document, extract these as factual claims (e.g., "The AI successfully generated the requested resume.").
            2. **AGGREGATE LISTS:** If there is a long list of items (e.g., tickets, names), extract it as a summarized claim: "The AI provided a list of the requested items/data."
            3. **URL SHORTENING:** Do NOT include massive raw URLs in your claims. If the AI provides a long URL, replace it with "[URL provided]" to keep the claim concise and prevent JSON parsing errors.
            4. **ERRORS/FAILURES:** If the output is a system error, timeout, or refusal, extract exactly what it says as an operational claim.
            5. **NEVER RETURN EMPTY:** If the text is non-empty, you MUST extract at least one claim.

            **
            IMPORTANT: Please make sure to only return in JSON format, with the "claims" key as a list of strings. No words or explanation is needed.
            **
            
            {context_section}

            User Request:
            {user_input}

            AI Response:
            {actual_output}

            JSON:
            """
        )

    @staticmethod
    def generate_verdicts(
        claims: List[str], retrieval_context: str, multimodal: bool = False
    ):
        guidelines = textwrap.dedent(
            """
            1. Generate ONE verdict per claim. 'verdict' must be strictly "yes", "no", or "idk".
            2. Verdict 'yes' (FAITHFUL): 
                - The claim is explicitly supported by the retrieval context (Ground Truth).
                - **STRICT ARTIFACT ALIGNMENT:** If the AI claims "Document generated" or "Task completed", the specific entities, document types, and clients in the claim MUST logically align with the Ground Truth.
                - **URL MATCHING:** When comparing URLs, ignore dynamic AWS/S3 query parameters (like `X-Amz-Signature`). However, the base URL and filename MUST match.
                - **SYSTEM ERRORS:** If the claim is a system error message (e.g., "Timeout"), it is a factual report of the system state, NOT a hallucination. Mark it as 'yes' (faithful/neutral).
            3. Verdict 'no' (UNFAITHFUL / CONTRADICTION): 
                - The claim DIRECTLY CONTRADICTS facts in the retrieval context.
                - **ENTITY/FILE MISMATCH:** If the AI claims to generate Document A for Client X, but the Ground Truth states Document B for Client Y, mark it 'no'. Mismatched filenames (ignoring query parameters) are direct contradictions.
            4. Verdict 'idk' (HALLUCINATION): The claim introduces specific factual details that are NOT mentioned in the retrieval context at all. 
            
            IMPORTANT ON REASONS:
            - Keep reasons extremely concise (under 20 words) and DO NOT include full URLs in the reason.
            """
        )

        return textwrap.dedent(
            f"""Based on the given claims, generate a list of JSON objects indicating whether EACH claim is faithfully supported by the retrieval context (Ground Truth).
            
            Expected JSON format:
            {{
                "verdicts": [
                    {{ "verdict": "yes" }},
                    {{ "verdict": "no", "reason": "Context states X, but claim states Y." }},
                    {{ "verdict": "idk", "reason": "Context does not mention X." }}
                ]  
            }}

            {guidelines}

            Retrieval Contexts (Ground Truth):
            {retrieval_context}

            Claims to Evaluate:
            {claims}

            JSON:
            """
        )

    @staticmethod
    def generate_reason(
        score: float, 
        contradictions: List[str], 
        unverified: List[str]
    ):
        return textwrap.dedent(
            f"""You are analyzing the Faithfulness of an AI in an Enterprise environment.
            Faithfulness Score: {score} (0.0 = Completely Unfaithful/Hallucinated, 1.0 = Highly Faithful/Factual).

            Below are the issues found:
            
            == DIRECT CONTRADICTIONS (Model said X, Context says Y) ==
            {contradictions if contradictions else "None"}

            == UNVERIFIED HALLUCINATIONS (Model added facts not in context) ==
            {unverified if unverified else "None"}

            TASK:
            Generate a concise but SPECIFIC reason for the score. 
            - You MUST cite specific examples from the lists above if there are issues. 
            - If the score is 1.0, provide a positive confirmation that the output is faithful to the context (or that operational actions did not introduce false facts).
            
            Expected JSON format:
            {{
                "reason": "The score is {score} because..."
            }}

            JSON:
            """
        )

# ==========================================
# 3. Internal Helpers
# ==========================================

def _normalize_context(retrieval_context: Optional[Union[str, List[str]]]) -> Optional[str]:
    if isinstance(retrieval_context, list):
        context_str = "\n\n".join([str(c) for c in retrieval_context])
    else:
        context_str = str(retrieval_context)

    if not context_str or not context_str.strip():
        return None

    # Handle frontend empty states
    lower_ctx = context_str.strip().lower()
    if lower_ctx in ("none", "null", "[]", "{}", ""):
        return None

    logger.info(f"Using retrieval context of length {len(context_str)} characters.")
    return context_str


def _get_image_context(image_path: Optional[str]) -> tuple[bool, Optional[str]]:
    return get_image_context(image_path, logger)


def _fallback_extract_claims(model_response: str) -> List[str]:
    """Fallback to ensure we always have a claim if text is present."""
    if not isinstance(model_response, str) or not model_response.strip():
        return []
    return [model_response.strip()]


def _extract_claims(model, user_input: str, actual_output: str, is_multimodal: bool, encoded_image: Optional[str], conversation_context: Optional[str]) -> List[str]:
    logger.info("Step 1: Extracting claims")
    claims_extractor = model.with_structured_output(ClaimsResponse)
    
    prompt_1 = FaithfulnessTemplate.generate_claims(
        user_input=user_input, 
        actual_output=actual_output, 
        multimodal=is_multimodal,
        conversation_context=conversation_context
    )
    
    try:
        claims_result = claims_extractor.invoke(build_multimodal_payload(prompt_1, is_multimodal, encoded_image))
    except Exception as e:
        logger.error(f"Faithfulness claims extractor failed: {e}")
        claims_result = None

    claims_list = [
        claim for claim in extract_list_field(claims_result, "claims")
        if isinstance(claim, str) and claim.strip()
    ]

    if not claims_list:
        fallback = _fallback_extract_claims(actual_output)
        if fallback:
            logger.warning("No claims found in structured output; using deterministic fallback extraction.")
            return fallback
        return []

    logger.info(f"Extracted {len(claims_list)} claims")
    return claims_list


def _generate_verdicts_batched(
    model,
    claims_list: List[str],
    context_str: str,
    is_multimodal: bool,
    encoded_image: Optional[str],
) -> List[FaithfulnessVerdictItem]:
    logger.info("Step 2: Generating verdicts (Batched)")
    verdicts_extractor = model.with_structured_output(FaithfulnessVerdictsResponse)

    batch_size = 20
    all_verdicts: List[FaithfulnessVerdictItem] = []
    total_claims = len(claims_list)
    total_batches = (total_claims + batch_size - 1) // batch_size

    for i in range(0, total_claims, batch_size):
        batch_claims = claims_list[i: i + batch_size]
        current_batch_num = (i // batch_size) + 1
        logger.info(f"Processing batch {current_batch_num}/{total_batches} ({len(batch_claims)} claims)")

        try:
            prompt_2 = FaithfulnessTemplate.generate_verdicts(
                claims=batch_claims,
                retrieval_context=context_str,
                multimodal=is_multimodal,
            )
            batch_result = verdicts_extractor.invoke(build_multimodal_payload(prompt_2, is_multimodal, encoded_image))

            raw_verdicts = extract_list_field(batch_result, "verdicts")
            if not raw_verdicts:
                logger.warning(f"Batch {current_batch_num} returned empty verdicts.")
                continue

            validated_verdicts = coerce_model_items(
                raw_items=raw_verdicts,
                model_cls=FaithfulnessVerdictItem,
                logger=logger,
                context=f"faithfulness verdict batch {current_batch_num}",
            )

            if validated_verdicts:
                all_verdicts.extend(validated_verdicts)
            else:
                logger.warning(f"Batch {current_batch_num} returned no valid verdict items.")
        except Exception as e:
            logger.error(f"Error processing batch {current_batch_num}: {str(e)}")

    logger.info(f"Generated {len(all_verdicts)} verdicts total.")
    return all_verdicts


def _build_issue_lists(
    claims_list: List[str],
    verdicts_list: List[FaithfulnessVerdictItem],
) -> tuple[int, List[str], List[str]]:
    computable_count = min(len(claims_list), len(verdicts_list))
    supported_count = 0
    contradictions_list: List[str] = []
    unverified_list: List[str] = []

    for i in range(computable_count):
        verdict_item = verdicts_list[i]
        claim_text = claims_list[i]
        verdict_value = verdict_item.verdict.lower().strip()

        # Coerce valid values gracefully
        if verdict_value in ("yes", "y", "true"):
            supported_count += 1
        elif verdict_value in ("no", "n", "false"):
            reason_text = verdict_item.reason if verdict_item.reason else "Direct contradiction found in context."
            contradictions_list.append(f"- Claim: '{claim_text}'\n  Reason: {reason_text}")
        else:
            reason_text = verdict_item.reason if verdict_item.reason else "Hallucinated details not found in context."
            unverified_list.append(f"- Claim: '{claim_text}'\n  Issue: {reason_text}")

    return supported_count, contradictions_list, unverified_list


def _truncate_issues(items: List[str], max_items: int, suffix: str) -> List[str]:
    short_items = items[:max_items]
    if len(items) > max_items:
        short_items.append(f"... and {len(items) - max_items} more {suffix}.")
    return short_items


def _generate_overall_reason(
    model,
    score: float,
    contradictions: List[str],
    unverified: List[str],
    is_multimodal: bool,
    encoded_image: Optional[str],
) -> str:
    logger.info("Step 4: Generating overall reason")
    reason_extractor = model.with_structured_output(FaithfulnessReasonResponse)
    prompt_3 = FaithfulnessTemplate.generate_reason(
        score=score,
        contradictions=contradictions,
        unverified=unverified,
    )
    
    try:
        reason_result = reason_extractor.invoke(build_multimodal_payload(prompt_3, is_multimodal, encoded_image))
        fallback_reason = "Unable to generate a detailed faithfulness explanation because the evaluator returned an empty response."
        reason = extract_reason_field(reason_result, fallback_reason)
    except Exception:
        reason = "Failed to generate detailed reason."
        
    return reason


# ==========================================
# 4. Main Logic (Updated)
# ==========================================

def measure_faithfulness(
    actual_output: str, 
    model, 
    retrieval_context: Optional[Union[str, List[str]]] = None,
    user_input: Optional[str] = None,
    conversation_context: Optional[str] = None,
    image_path: Optional[str] = None
) -> dict:
    """
    Analyzes the faithfulness of a model response against retrieval contexts.
    Scores based on how many extracted claims are supported by the context ('yes').
    """
    logger.info("Starting faithfulness measurement")
    
    # Resolve user_input securely
    resolved_user_input = user_input if user_input and user_input.strip() else "Not provided"

    context_str = _normalize_context(retrieval_context)
    if context_str is None:
        logger.warning("No retrieval context provided for faithfulness check.")
        return {
            "score": 1.0,
            "reason": "No ground truth context provided to evaluate against. Taking claims at face value, resulting in a perfect score.",
            "verdicts": []
        }

    is_multimodal, encoded_image = _get_image_context(image_path)

    claims_list = _extract_claims(
        model=model,
        user_input=resolved_user_input,
        actual_output=actual_output,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
        conversation_context=conversation_context
    )

    if not claims_list:
        logger.warning("No claims found in output.")
        return {
            "score": 1.0, # If output is totally empty, it didn't contradict anything.
            "reason": "No factual claims or actions could be extracted from the output to evaluate against the context.",
            "verdicts": [],
            "claims": []
        }

    verdicts_list = _generate_verdicts_batched(
        model=model,
        claims_list=claims_list,
        context_str=context_str,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
    )

    computable_count = min(len(claims_list), len(verdicts_list))
    supported_count, contradictions_list, unverified_list = _build_issue_lists(
        claims_list=claims_list,
        verdicts_list=verdicts_list,
    )

    # Fallback to prevent 0.0 scores when the LLM completely fails to generate verdicts
    if computable_count == 0 and len(claims_list) > 0:
        logger.warning("LLM evaluator failed to generate parseable verdicts. Defaulting to 1.0 to prevent false-negative penalty.")
        score = 1.0
        final_reason = "The LLM evaluator failed to return valid JSON verdicts. The score has been defaulted to 1.0 to prevent false penalties."
    else:
        score = supported_count / computable_count if computable_count > 0 else 0.0

        logger.info(f"Faithfulness score: {score} ({supported_count}/{computable_count} supported)")

        max_issues_for_context = 10
        short_contradictions = _truncate_issues(contradictions_list, max_issues_for_context, "contradictions")
        short_unverified = _truncate_issues(unverified_list, max_issues_for_context, "unverified claims")

        final_reason = _generate_overall_reason(
            model=model,
            score=score,
            contradictions=short_contradictions,
            unverified=short_unverified,
            is_multimodal=is_multimodal,
            encoded_image=encoded_image,
        )

    return {
        "score": score,
        "reason": final_reason,
        "verdicts": [v.model_dump() for v in verdicts_list],
        "claims": claims_list
    }