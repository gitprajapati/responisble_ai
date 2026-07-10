"""Category agent factory — LangChain v1 create_agent with LangGraph memory.

Each conversation thread gets durable short-term memory via a shared
InMemorySaver checkpointer keyed by thread_id.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from rai.agents.tools import (
    CATEGORY_TOOLS,
    begin_turn,
    collect_turn_artifacts,
    collect_turn_retrieved_chunks,
)
from rai.core import database as db
from rai.core.llm import get_agent_model

_checkpointer = InMemorySaver()
_agent_cache: Dict[str, Any] = {}


def get_agent(category_code: str) -> Any:
    """Build (or reuse) the agent for a category."""
    if category_code in _agent_cache:
        return _agent_cache[category_code]

    template = db.get_category_template(category_code) or {}
    agent = create_agent(
        model=get_agent_model(),
        tools=CATEGORY_TOOLS.get(category_code, []),
        system_prompt=template.get("system_prompt") or "You are a helpful assistant.",
        checkpointer=_checkpointer,
    )
    _agent_cache[category_code] = agent
    return agent


def reset_agent_cache() -> None:
    _agent_cache.clear()


def _extract_turn_trace(messages: List[Any]) -> List[Dict[str, Any]]:
    """Tool calls and results from the current turn (after the last human message)."""
    last_human_index = 0
    for index, message in enumerate(messages):
        if getattr(message, "type", None) == "human":
            last_human_index = index

    trace: List[Dict[str, Any]] = []
    for message in messages[last_human_index:]:
        message_type = getattr(message, "type", None)
        if message_type == "ai":
            for tool_call in getattr(message, "tool_calls", None) or []:
                trace.append({
                    "kind": "call",
                    "tool": tool_call.get("name"),
                    "args": tool_call.get("args"),
                })
        elif message_type == "tool":
            content = message.content
            if isinstance(content, list):
                content = " ".join(str(part) for part in content)
            trace.append({
                "kind": "result",
                "tool": getattr(message, "name", None),
                "content": str(content)[:2000],
            })
    return trace


def run_agent_turn(
    category_code: str,
    thread_id: str,
    user_input: str,
) -> Tuple[str, List[Dict[str, Any]], float, Optional[str], List[str]]:
    """Run one conversational turn.

    Returns (response_text, tool_trace, duration_seconds, artifact_image_path,
    retrieved_chunks).
    """
    agent = get_agent(category_code)
    begin_turn(thread_id)

    started = time.time()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        {"configurable": {"thread_id": thread_id}},
    )
    duration = time.time() - started

    messages = result.get("messages", [])
    response_text = ""
    if messages:
        content = messages[-1].content
        if isinstance(content, list):
            response_text = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ).strip()
        else:
            response_text = str(content)

    tool_trace = _extract_turn_trace(messages)
    artifacts = collect_turn_artifacts()
    retrieved_chunks = collect_turn_retrieved_chunks()

    return (
        response_text,
        tool_trace,
        round(duration, 3),
        artifacts[-1] if artifacts else None,
        retrieved_chunks,
    )
