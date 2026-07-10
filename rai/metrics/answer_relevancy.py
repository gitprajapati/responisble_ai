# yash-unified-responsible-ai-backend/app/metrics/answer_relevancy.py
import logging
import re
from typing import Any, List, Optional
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
# 1. Define Data Structures (TypedDict)
# ==========================================

class StatementsResponse(BaseModel):
    """Output schema for extracted statements."""
    statements: List[str] = Field(description="List of extracted statements from the text.")

class RelevancyVerdictItem(BaseModel):
    """Relevancy verdict for a specific statement."""
    verdict: str = Field(description="Strictly 'yes', 'no', or 'idk'.")
    reason: Optional[str] = Field(description="A single sentence explanation. Max 30 words.")

class RelevancyVerdictsResponse(BaseModel):
    """List of verdicts for the extracted statements."""
    verdicts: List[RelevancyVerdictItem]

class RelevancyReasonResponse(BaseModel):
    """Overall reason for the relevancy score."""
    reason: str = Field(description="The concise overall justification for the calculated score.")

class RelevancyScoreResponse(BaseModel):
    """LLM-generated relevancy score with justification."""
    score: float = Field(
        description=(
            "A float between 0.0 and 1.0 representing the overall answer relevancy. "
            "1.0 = fully relevant, 0.0 = completely irrelevant."
        )
    )
    reasoning: str = Field(
        description="A concise explanation (max 50 words) justifying the assigned score."
    )


# ==========================================
# 2. The Answer Relevancy Template
# ==========================================

class AnswerRelevancyTemplate:
    multimodal_rules = """
        --- MULTIMODAL INPUT RULES ---
        - Treat image content as factual evidence.
        - Only reference visual details that are explicitly and clearly visible.
        - Do not infer or guess objects, text, or details not visibly present.
        - If an image is unclear or ambiguous, mark uncertainty explicitly.
    """

    @staticmethod
    def generate_statements(user_input: str, actual_output: str, multimodal: bool = False, conversation_context: Optional[str] = None):
        context_section = (
            f"Conversation History (for context only):\n{conversation_context}\n"
            if conversation_context
            else ""
        )
        return f"""Given the User's Request and the AI's Response, breakdown and generate a list of core information units, actions, or artifacts presented in the AI's Response.

    **CRITICAL GENERALIZED EXTRACTION RULES:**
        1. **CONTEXTUALIZE ACTIONS:** Use the User Request to understand what the AI is doing. If the AI says "Task completed", extract it as "The AI successfully completed the requested task".
        2. **AGGREGATE LISTS & LINKS:** If the output contains a long list of items (e.g., tickets, employees, database rows) or multiple URLs/links, DO NOT extract each row individually. Summarize it as ONE statement (e.g., "The AI provided a list of relevant tickets.", "The AI provided download links for the requested documents.").
        3. **ERRORS/FAILURES:** If the output is an error, timeout, or refusal, extract exactly what it says as one statement (e.g., "The AI reported it encountered an issue and 0 files were uploaded.").
        4. **EXTRACT EVERYTHING:** You must extract ALL statements made by the AI, even if they seem irrelevant to the User Request. Do not filter out off-topic information here.
        5. NEVER return an empty list unless the AI Response is truly empty. If unsure, return the ENTIRE AI Response as a single statement.
        6. **IGNORE HISTORY FOR EXTRACTION:** The Conversation History is STRICTLY for context. Do NOT extract any statements, actions, or errors from the Conversation History. Extract ONLY from the 'AI Response'.

{AnswerRelevancyTemplate.multimodal_rules if multimodal else ""}
{context_section}
        Example:
User Request: tell me details for auto invoice email failure?
AI Response: 
Here are the tickets related to auto invoice email failures: INC0450759, INC0482930, INC0445382.

{{
    "statements": [
        "The AI provided a list of tickets related to auto invoice email failures."
    ]
}}
===== END OF EXAMPLE ======

Example text:
User Request: Upload a one-time ticket dump
AI Response:
I encountered an issue while processing your request. It appears that 0 files were successfully uploaded.

{{
    "statements": [
        "The AI reported an issue stating that 0 files were successfully uploaded."
    ]
}}
===== END OF EXAMPLE ======
        
**
IMPORTANT: Please make sure to only return in valid and parseable JSON format, with the "statements" key mapping to a list of strings. No words or explanation are needed. Ensure all strings are closed appropriately. Repair any invalid JSON before you output it.
If AI Response is non-empty, the list MUST contain at least one string.
**

User Request:
{user_input}

AI Response:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(input: str, statements: str, multimodal: bool = False, conversation_context: Optional[str] = None):
        context_section = (
            f"""Conversation History (for context only):\n{conversation_context}\n"""
            if conversation_context
            else ""
        )
        return f"""For the provided list of statements extracted from an AI response, determine whether each statement is RELEVANT to addressing the user's input (user question).

    **CRITICAL GENERALIZED VERDICT RULES:**
    1. Generate ONE verdict per statement.
    2. 'verdict' must be strictly 'yes', 'no', or 'idk'.
    3. 'yes' (RELEVANT): 
        - The statement provides the requested data, generates the requested artifact (draft, code, link), or confirms task completion.
        - Summarized lists of data (e.g., "Provided a list of tickets") are HIGHLY RELEVANT ('yes') if the user asked for that data.
    4. 'no' (IRRELEVANT / FAILURE): 
        - **SYSTEM ERRORS ARE NOT RELEVANT:** If the statement is an apology, error message (e.g., "0 files uploaded", "Query failed", "Timeout"), or refusal, it DOES NOT fulfill the request. The user asked for a task, not an error. You MUST mark this as 'no'.
        - The statement is completely off-topic.
    5. 'idk': Unable to determine relevance even with context.
    6. 'reason': **MUST BE A SINGLE SENTENCE. MAX 30 WORDS.**
    7. **FOLLOW-UPS & CONTEXT ONLY:** Use the Conversation History ONLY to understand what the user means in their current request. Do NOT evaluate or penalize the current statement based on errors or failures that occurred in previous turns.

    {context_section}

    Input (User Request):
    {input}

    Statements:
    {statements}
    """


    @staticmethod
    def generate_score(
        input: str,
        statements: List[str],
        verdicts: List[dict],           # [{"statement": ..., "verdict": ..., "reason": ...}]
        multimodal: bool = False,
        conversation_context: Optional[str] = None
    ) -> str:
        verdict_block = "\n".join(
            f"  {i+1}. Statement: \"{v['statement']}\"\n"
            f"     Verdict : {v['verdict'].upper()}\n"
            f"     Reason  : {v.get('reason', 'N/A')}"
            for i, v in enumerate(verdicts)
        )
        
        context_section = (
            f"\n    --- \n    ## CONVERSATION HISTORY (Context)\n    {conversation_context}\n"
            if conversation_context
            else ""
        )

        return f"""You are an **Answer Relevancy Scorer** — an expert evaluation system that objectively measures how well a model's response addresses a user's input.

    ---
    ## TASK
    Assign a single overall relevancy score (0.0 – 1.0) based on the per-statement verdicts provided below.

    ---
    ## SCORING GUIDELINES
    1. Weight **YES** verdicts positively; **NO** verdicts negatively; **IDK** verdicts as partial (neutral weight, slight negative lean).
    2. A single critical irrelevant statement that directly misleads the user should penalise the score more than multiple minor tangential ones.
    3. Do NOT mechanically divide counts. Use holistic judgment informed by the verdicts and their reasons.
    4. **ACTION-COMPLETION / DATA LISTS**: If the response provided a link, an artifact, or a summarized list of requested data (marked 'YES'), the score MUST be ≥ 0.90.
    5. **FAILURE / ERRORS**: If the CURRENT response indicates inability, timeout, or "0 files uploaded" (marked 'NO'), the score MUST be exactly 0.00. Error messages are 0% relevant to the user's intent.
    6. **FOLLOW-UPS & HISTORY**: Use the Conversation History ONLY to understand the user's intent. You MUST ONLY grade the current AI Response. Do NOT assign a 0.0 score based on errors or failures that happened in the Conversation History.

    {AnswerRelevancyTemplate.multimodal_rules if multimodal else ""}
    {context_section}

    ---
    ## INPUT (User Question)
    {input}

    ---
    ## VERDICT DETAILS
    {verdict_block}

    ---
    ## OUTPUT FORMAT
    Return ONLY valid, parseable JSON — no preamble, no markdown fences.

    {{
    "score": <float 0.0–1.0, two decimal places>,
    "reasoning": "<max 50-word justification referencing verdict distribution and any critical issues>"
    }}

    JSON:
    """

    @staticmethod
    def generate_reason(
        irrelevant_statements: List[str],
        input: str,
        score: float,
        multimodal: bool = False,
        conversation_context: Optional[str] = None
    ):
        context_section = (
            f"Conversation History (for context only):\n{conversation_context}\n"
            if conversation_context
            else ""
        )
        return f"""Given the answer relevancy score, the list of reasons of irrelevant statements made in the actual output, and the input, provide a CONCISE reason for the score. Explain why it is not higher, but also why it is at its current score.
The irrelevant statements represent things in the actual output that is irrelevant to addressing whatever is asked/talked about in the input.
If there is nothing irrelevant, just say something positive with an upbeat encouraging tone.
If the score is 0.0 due to an error or failure message, explicitly state that the AI failed to fulfill the user's request. Focus ONLY on the current AI Response. Do not cite errors from the Conversation History as reasons for the score.

{AnswerRelevancyTemplate.multimodal_rules if multimodal else ""}

**
IMPORTANT: Please make sure to only return in JSON format, with the 'reason' key providing the reason. Ensure all strings are closed appropriately. Repair any invalid JSON before you output it.

Example:
Example JSON:
{{
    "reason": "The score is <answer_relevancy_score> because <your_reason>."
}}
===== END OF EXAMPLE ======
**

{context_section}

Answer Relevancy Score:
{score}

Reasons why the score can't be higher based on irrelevant statements in the actual output:
{irrelevant_statements}

Input:
{input}

JSON:
"""

# ==========================================
# 3. Internal Helpers
# ==========================================

def _get_image_context(image_path: Optional[str]) -> tuple[bool, Optional[str]]:
    return get_image_context(image_path, logger, log_success=True)


def _fallback_extract_statements(model_response: str) -> List[str]:
    if not isinstance(model_response, str):
        return []

    normalized_response = " ".join(model_response.split())
    if not normalized_response:
        return []

    line_candidates: List[str] = []
    for raw_line in model_response.splitlines():
        cleaned_line = " ".join(raw_line.split()).strip("\t -•*")
        if cleaned_line:
            line_candidates.append(cleaned_line)

    if len(line_candidates) > 1:
        return line_candidates[:20]

    sentence_candidates = [
        segment.strip()
        for segment in re.split(r"(?<=[.!?])\s+", normalized_response)
        if segment.strip()
    ]
    if sentence_candidates:
        return sentence_candidates[:20]

    return [normalized_response]


def _extract_statements(model, user_input: str, model_response: str, is_multimodal: bool, encoded_image: Optional[str], conversation_context: Optional[str]) -> List[str]:
    logger.info("--- Step 1: Extracting Statements ---")
    statements_extractor = model.with_structured_output(StatementsResponse)

    prompt_1 = AnswerRelevancyTemplate.generate_statements(
        user_input=user_input,
        actual_output=model_response,
        multimodal=is_multimodal,
        conversation_context=conversation_context
    )
    response_1 = None
    try:
        response_1 = statements_extractor.invoke(build_multimodal_payload(prompt_1, is_multimodal, encoded_image))
    except Exception as e:
        logger.error(f"Statements extractor failed: {str(e)}")

    statements_list = [
        statement
        for statement in extract_list_field(response_1, "statements")
        if isinstance(statement, str) and statement.strip()
    ]

    if response_1 is None:
        logger.warning("Statements extractor returned empty output; defaulting to no statements.")

    if not statements_list:
        fallback_statements = _fallback_extract_statements(model_response)
        if fallback_statements:
            logger.warning(
                "No statements found in structured output; using deterministic fallback extraction (%d statements).",
                len(fallback_statements),
            )
            return fallback_statements

        logger.warning("No statements found in response.")
        return []

    logger.info(f"Extracted {len(statements_list)} statements.")
    return statements_list


def _generate_verdicts_batched(
    model,
    statements_list: List[str],
    user_input: str,
    is_multimodal: bool,
    encoded_image: Optional[str],
    conversation_context: Optional[str],
) -> List[RelevancyVerdictItem]:
    logger.info("--- Step 2: Generating Verdicts (Batched) ---")
    verdicts_extractor = model.with_structured_output(RelevancyVerdictsResponse)

    batch_size = 20
    all_verdicts: List[RelevancyVerdictItem] = []

    total_statements_count = len(statements_list)
    total_batches = (total_statements_count + batch_size - 1) // batch_size

    for i in range(0, total_statements_count, batch_size):
        batch_statements = statements_list[i: i + batch_size]
        current_batch_num = (i // batch_size) + 1

        logger.info(f"Processing batch {current_batch_num}/{total_batches} ({len(batch_statements)} statements)")

        prompt_2 = AnswerRelevancyTemplate.generate_verdicts(
            input=user_input,
            statements=str(batch_statements),
            multimodal=is_multimodal,
            conversation_context=conversation_context
        )
        logger.info(f"Prompt for batch {current_batch_num} prepared.")

        try:
            response_2 = verdicts_extractor.invoke(build_multimodal_payload(prompt_2, is_multimodal, encoded_image))
            raw_verdicts = extract_list_field(response_2, "verdicts")

            if not raw_verdicts:
                logger.warning(f"Batch {current_batch_num} returned empty verdicts.")
                continue

            validated_verdicts = coerce_model_items(
                raw_items=raw_verdicts,
                model_cls=RelevancyVerdictItem,
                logger=logger,
                context=f"relevancy verdict batch {current_batch_num}",
            )

            if validated_verdicts:
                all_verdicts.extend(validated_verdicts)
            else:
                logger.warning(f"Batch {current_batch_num} returned no valid verdict items.")
        except Exception as e:
            logger.error(f"Error processing batch {current_batch_num}: {str(e)}")

    logger.info(f"Generated total {len(all_verdicts)} verdicts from {total_statements_count} statements.")
    return all_verdicts


def _build_verdict_payload(statements_list: List[str], verdicts_list: List[RelevancyVerdictItem]) -> List[dict]:
    verdict_payload: List[dict] = []
    for i, verdict_item in enumerate(verdicts_list):
        stmt_text = statements_list[i] if i < len(statements_list) else "Unknown Statement"
        verdict_payload.append({
            "statement": stmt_text,
            "verdict": verdict_item.verdict,
            "reason": getattr(verdict_item, "reason", "No reason provided"),
        })
    return verdict_payload


def _compute_score(
    model,
    user_input: str,
    statements_list: List[str],
    verdict_payload: List[dict],
    is_multimodal: bool,
    encoded_image: Optional[str],
    conversation_context: Optional[str],
) -> tuple[float, str]:
    logger.info("--- Step 3: Generating Score via LLM ---")
    score_extractor = model.with_structured_output(RelevancyScoreResponse)

    prompt_score = AnswerRelevancyTemplate.generate_score(
        input=user_input,
        statements=statements_list,
        verdicts=verdict_payload,
        multimodal=is_multimodal,
        conversation_context=conversation_context
    )

    def fallback_ratio_score(reason: str) -> tuple[float, str]:
        relevant_count = sum(1 for v in verdict_payload if v["verdict"].lower() == "yes")
        score = round(relevant_count / len(verdict_payload), 2) if verdict_payload else 0.0
        logger.warning(f"LLM scoring fallback used: {reason}")
        return score, "Fallback arithmetic score due to unavailable LLM score."

    try:
        score_response = score_extractor.invoke(build_multimodal_payload(prompt_score, is_multimodal, encoded_image))

        if score_response is None:
            return fallback_ratio_score("score response was None")

        if hasattr(score_response, "model_dump"):
            score_response = score_response.model_dump()
        elif hasattr(score_response, "dict"):
            score_response = score_response.dict()

        raw_score: Any
        llm_score_reasoning: str
        if isinstance(score_response, dict):
            raw_score = score_response.get("score")
            llm_score_reasoning = str(
                score_response.get("reasoning")
                or score_response.get("reason")
                or "No reasoning provided"
            )
        else:
            raw_score = getattr(score_response, "score", None)
            llm_score_reasoning = str(
                getattr(score_response, "reasoning", None)
                or getattr(score_response, "reason", None)
                or "No reasoning provided"
            )

        if raw_score is None:
            return fallback_ratio_score(f"{type(score_response).__name__} had no score field")

        try:
            numeric_score = float(raw_score)
        except (TypeError, ValueError):
            return fallback_ratio_score(f"invalid score value {raw_score!r}")

        score = round(max(0.0, min(1.0, numeric_score)), 2)
        logger.info(f"LLM-assigned score: {score} | Reasoning: {llm_score_reasoning}")
        return score, llm_score_reasoning
    except Exception as e:
        return fallback_ratio_score(str(e))


def _generate_overall_reason(
    model,
    user_input: str,
    score: float,
    irrelevant_reasons: List[str],
    is_multimodal: bool,
    encoded_image: Optional[str],
    conversation_context: Optional[str],
) -> str:
    logger.info("--- Step 4: Generating Overall Reason ---")
    reason_extractor = model.with_structured_output(RelevancyReasonResponse)

    max_reasons_for_summary = 20
    formatted_reasons = irrelevant_reasons[:max_reasons_for_summary] if irrelevant_reasons else ["None"]

    if len(irrelevant_reasons) > max_reasons_for_summary:
        formatted_reasons.append(f"... and {len(irrelevant_reasons) - max_reasons_for_summary} more irrelevant statements.")

    prompt_3 = AnswerRelevancyTemplate.generate_reason(
        irrelevant_statements=formatted_reasons,
        input=user_input,
        score=score,
        multimodal=is_multimodal,
        conversation_context=conversation_context
    )

    response_3 = reason_extractor.invoke(build_multimodal_payload(prompt_3, is_multimodal, encoded_image))
    fallback_reason = (
        "Unable to generate a detailed relevancy explanation because the evaluator returned an empty response."
    )
    reason = extract_reason_field(response_3, fallback_reason)
    if reason == fallback_reason:
        logger.warning("Relevancy reason extractor returned empty output; using fallback reason.")
    return reason


# ==========================================
# 3. Main Function
# ==========================================

def measure_answer_relevancy(
    user_input: str, 
    model_response: str, 
    model,
    conversation_context: Optional[str] = None,
    image_path: Optional[str] = None
) -> dict:
    """
    Analyzes the answer relevancy of a model response using statements and verdicts.
    Handles both text-only and multimodal (image) inputs.
    """
    
    is_multimodal, encoded_image = _get_image_context(image_path)

    statements_list = _extract_statements(
        model=model,
        user_input=user_input,
        model_response=model_response,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
        conversation_context=conversation_context,
    )

    if not statements_list:
        return {
            "score": 0.0,
            "reason": "No actionable statements were extracted from the model response.",
            "verdicts": [],
            "statements": []
        }
        
    verdicts_list = _generate_verdicts_batched(
        model=model,
        statements_list=statements_list,
        user_input=user_input,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
        conversation_context=conversation_context,
    )

    verdict_payload = _build_verdict_payload(statements_list, verdicts_list)

    # Separate out irrelevant reasons for Step 4
    irrelevant_reasons = [
        f"Statement: '{v['statement']}' -> Verdict: {v['verdict'].upper()}, Reason: {v['reason']}"
        for v in verdict_payload
        if v["verdict"].lower() in ("no", "idk")
    ]

    score, _ = _compute_score(
        model=model,
        user_input=user_input,
        statements_list=statements_list,
        verdict_payload=verdict_payload,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
        conversation_context=conversation_context,
    )

    final_reason = _generate_overall_reason(
        model=model,
        user_input=user_input,
        score=score,
        irrelevant_reasons=irrelevant_reasons,
        is_multimodal=is_multimodal,
        encoded_image=encoded_image,
        conversation_context=conversation_context,
    )

    return {
        "score": score,
        "reason": final_reason,
        "verdicts": [v.model_dump() for v in verdicts_list],
        "statements": statements_list
    }