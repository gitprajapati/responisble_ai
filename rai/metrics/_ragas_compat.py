"""Compatibility shim for ragas on langchain-community 1.x.

ragas 0.4.x imports ChatVertexAI from langchain_community.chat_models.vertexai,
a module that langchain-community 1.x removed. ragas only uses the symbol for
isinstance checks, so registering a placeholder module keeps the import working.

Import this module before importing anything from ragas.
"""

from __future__ import annotations

import sys
import types

_MODULE_NAME = "langchain_community.chat_models.vertexai"

if _MODULE_NAME not in sys.modules:
    try:
        import langchain_community.chat_models  # noqa: F401
        __import__(_MODULE_NAME)
    except ImportError:
        shim = types.ModuleType(_MODULE_NAME)

        class ChatVertexAI:  # placeholder — only used in isinstance checks
            pass

        shim.ChatVertexAI = ChatVertexAI
        sys.modules[_MODULE_NAME] = shim
