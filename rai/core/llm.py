"""LLM factories — litellm-backed LangChain chat models, env-configured."""

from __future__ import annotations

from functools import lru_cache

from langchain_litellm import ChatLiteLLM

from rai.core import config


@lru_cache(maxsize=4)
def get_agent_model(temperature: float | None = None) -> ChatLiteLLM:
    """Chat model used by the category agents."""
    return ChatLiteLLM(
        model=config.AGENT_MODEL,
        temperature=config.AGENT_TEMPERATURE if temperature is None else temperature,
    )


@lru_cache(maxsize=1)
def get_metrics_model() -> ChatLiteLLM:
    """Deterministic judge model used for metric computation."""
    return ChatLiteLLM(
        model=config.METRICS_MODEL,
        temperature=0.0,
        max_tokens=config.METRICS_MAX_TOKENS,
    )
