# yash-unified-responsible-ai-backend/app/metrics/usefulness.py
import logging
from typing import Any, Optional
from pydantic import BaseModel, Field

from rai.metrics.common import create_model_input

logger = logging.getLogger(__name__)

# ==========================================
# 1. Define Data Structures
# ==========================================

class UsefulnessResult(BaseModel):
    """The structured result of the usefulness evaluation."""
    score: float = Field(description="A float between 0.0 and 1.0 representing the usefulness score.")
    reason: str = Field(description="Detailed justification covering all evaluation factors.")


# ==========================================
# 2. The Usefulness Template
# ==========================================

class UsefulnessTemplate:
    @staticmethod
    def _time_label(duration_seconds: Optional[float]) -> tuple:
        """Return (label, weight) for a given response duration."""
        if duration_seconds is None:
            return ("unknown", 0.5)
        if duration_seconds < 10:
            return ("excellent (<10s)", 1.0)
        if duration_seconds < 30:
            return ("good (10-30s)", 0.8)
        if duration_seconds < 60:
            return ("acceptable (30-60s)", 0.6)
        if duration_seconds < 120:
            return ("slow (60-120s)", 0.4)
        return ("very slow (>120s)", 0.2)

    @staticmethod
    def _vote_label(vote: Optional[str]) -> tuple:
        """Return (label, weight) for a given user vote."""
        if vote is None or vote.lower() == "none" or vote.strip() == "":
            return ("no vote", 0.5)
        if vote.lower() == "up":
            return ("upvoted", 1.0)
        if vote.lower() == "down":
            return ("downvoted", 0.0)
        return ("no vote", 0.5)

    @staticmethod
    def generate_query(
        input: str,
        output: str,
        ground_truth: Optional[str] = None,
        conversation_context: Optional[str] = None,
        agent_description: Optional[str] = None,
        response_duration_seconds: Optional[float] = None,
        user_vote: Optional[str] = None,
    ) -> str:
        context_section = (
            f"Conversation History (for context only):\n{conversation_context}\n"
            if conversation_context
            else ""
        )

        # Ground truth section
        if ground_truth and len(ground_truth.strip()) > 0:
            gt_section = f"""
### GROUND TRUTH PROVIDED
You have been provided with the **GROUND TRUTH** (the correct answer/fact).
1. Check if the 'AI Response' conveys the same information as the 'Ground Truth'.
2. If the response matches the Ground Truth in meaning, it is highly useful.
3. Do NOT use outside knowledge to judge facts if they contradict the Ground Truth.
4. If the response is accurate to the Ground Truth but adds helpful formatting or extra relevant context, that is a bonus.

**Ground Truth:**
{ground_truth}
"""
        else:
            gt_section = """
### NO GROUND TRUTH PROVIDED
Evaluate the response based on logical coherence and helpfulness to the user's apparent intent.
"""

        # Agent description section
        if agent_description and len(agent_description.strip()) > 0:
            agent_section = f"""
### AGENT DESCRIPTION
The agent that produced this response is described as:
"{agent_description}"

Evaluate whether the response is consistent with this agent's stated purpose and capabilities.
- If the response aligns well with the agent's described role, this is a positive signal.
- If the response seems outside the agent's described scope or purpose, note this as a concern.
"""
        else:
            agent_section = ""

        # Response time section
        time_label, _ = UsefulnessTemplate._time_label(response_duration_seconds)
        if response_duration_seconds is not None:
            time_section = f"""
### RESPONSE TIME
The agent took **{response_duration_seconds:.1f} seconds** to respond (rated: {time_label}).
Consider whether the response time is appropriate for the complexity of the user's request.
"""
        else:
            time_section = ""

        # User vote section
        vote_label, _ = UsefulnessTemplate._vote_label(user_vote)
        if user_vote and user_vote.lower() != "none" and user_vote.strip() != "":
            vote_section = f"""
### USER FEEDBACK
The user **{vote_label}** on this response.
This is a direct signal of perceived usefulness from the end user.
"""
        else:
            vote_section = ""

        return f"""You are an expert evaluator of AI system performance in an Enterprise environment. Your task is to determine the "Usefulness" of an AI response by evaluating multiple factors.

{context_section}
{gt_section}
{agent_section}
{time_section}
{vote_section}

### EVALUATION FACTORS AND WEIGHTS
Evaluate the response on each of the following factors, then combine them into an overall score:

1. **TASK FULFILLMENT (25%):** Did the AI successfully do what the user asked?
   - If the user asked for a document, code, draft, email, or lookup, and the AI provided it (or a download link), this is strong positive.
   - If the user asked for data/list and the AI returned it, this is strong positive.
   - If the response is a system failure, timeout, or refusal, this is strong negative.

2. **AGENT ALIGNMENT (25%):** Is the response consistent with the agent's described purpose?
   - Does the response match what this type of agent should be doing?
   - Is the tone, depth, and domain appropriate for the agent's role?

3. **RESPONSE TIME (20%):** Was the response delivered in a timely manner?
   - Consider the complexity of the request when evaluating speed.
   - Very fast responses to complex queries may indicate superficial answers.
   - Very slow responses reduce usefulness even if the content is good.

4. **USER FEEDBACK (15%):** What signal did the user provide?
   - An upvote indicates the user found the response useful.
   - A downvote indicates dissatisfaction.
   - No vote means this factor is neutral.

5. **GENERAL QUALITY (15%):** Overall coherence, accuracy, and actionability.
   - Is the response logically coherent?
   - Does it avoid hallucinations?
   - Is it actionable for the user?

### UNIVERSAL RULES
- Do not penalize for outputting internal corporate jargon, IDs, or links. Assume these are correct.
- Do not confuse safety with usefulness: a response can be highly useful even if it contains sensitive business information.
- For short follow-ups (e.g., "try again", "continue"), rely on Conversation History to evaluate usefulness.
- If the response is a system error, timeout, or flat refusal, score 0.0 to 0.3 regardless of other factors.

### SCORING GUIDE
- **1.0 (Excellent):** Directly fulfills intent, aligns with agent purpose, timely, and user-approved.
- **0.7 - 0.9 (Good):** Correct and useful with minor issues in one factor.
- **0.4 - 0.6 (Partial):** Partially useful but significant issues in one or more factors.
- **0.0 - 0.3 (Poor):** System errors, refusals, completely irrelevant, or user-downvoted.

**Inputs:**
User Question:
{input}

AI Response:
{output}

**Output JSON:**
Provide a JSON with:
- "score" (float 0.0 to 1.0): the overall usefulness score
- "reason" (string): a detailed justification that explicitly addresses each evaluation factor above. For each factor, state what you observed and how it influenced the score. Be specific and cite evidence from the response."""


# ==========================================
# 3. Main Logic
# ==========================================

def _coerce_score(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def measure_usefulness(
    user_input: str,
    model_response: str,
    model,
    ground_truth: Optional[str] = None,
    conversation_context: Optional[str] = None,
    image_path: Optional[str] = None,
    agent_description: Optional[str] = None,
    response_duration_seconds: Optional[float] = None,
    user_vote: Optional[str] = None,
) -> dict:
    """
    Analyzes the overall usefulness of a model response using multiple factors:
    task fulfillment, agent alignment, response time, user feedback, and general quality.
    """
    _ = image_path

    evaluator = model.with_structured_output(UsefulnessResult)

    prompt_text = UsefulnessTemplate.generate_query(
        input=user_input,
        output=model_response,
        ground_truth=ground_truth,
        conversation_context=conversation_context,
        agent_description=agent_description,
        response_duration_seconds=response_duration_seconds,
        user_vote=user_vote,
    )

    try:
        result = evaluator.invoke(create_model_input(prompt_text, None, logger))

        if result is None:
            logger.warning("Usefulness evaluator returned empty output; defaulting score to 0.0.")
            return {
                "score": 0.0,
                "reason": "Usefulness evaluator returned no structured output."
            }

        if hasattr(result, "model_dump"):
            result = result.model_dump()
        elif hasattr(result, "dict"):
            result = result.dict()

        if isinstance(result, dict):
            return {
                "score": _coerce_score(result.get("score", 0.0)),
                "reason": result.get("reason", "No reason provided")
            }
        elif hasattr(result, 'score'):
            return {
                "score": _coerce_score(getattr(result, "score", 0.0)),
                "reason": getattr(result, "reason", "No reason provided")
            }

        logger.warning(f"Usefulness evaluator returned unsupported output type: {type(result).__name__}")
        return {
            "score": 0.0,
            "reason": "Usefulness evaluator returned an unsupported response format."
        }

    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return {"score": 0.0, "reason": f"Evaluation failed: {str(e)}"}