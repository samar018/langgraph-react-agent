"""
Simple in-memory conversation store.

In production you'd swap this for Redis, a database, or LangGraph's
built-in checkpointing (MemorySaver / SqliteSaver).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from langchain_core.messages import BaseMessage


class ConversationMemory:
    """
    Holds per-session message history in a plain dict.
    Thread-safe enough for a single-process FastAPI server; use a
    proper store for multi-process deployments.
    """

    def __init__(self) -> None:
        self._store: Dict[str, List[BaseMessage]] = defaultdict(list)

    def get(self, session_id: str) -> List[BaseMessage]:
        return list(self._store[session_id])

    def append(self, session_id: str, messages: List[BaseMessage]) -> None:
        self._store[session_id].extend(messages)

    def clear(self, session_id: str) -> None:
        self._store[session_id] = []

    def all_sessions(self) -> List[str]:
        return list(self._store.keys())


# Singleton used throughout the app
memory = ConversationMemory()
