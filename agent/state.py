"""
Agent State — the shared memory structure that flows through every node
in the LangGraph state machine.
"""

from __future__ import annotations

from typing import Annotated, Any
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """
    The state that is passed between nodes in the LangGraph graph.

    - messages: the full conversation history (user + AI + tool calls).
      `add_messages` is a LangGraph reducer that *appends* new messages
      rather than replacing the list — so every node just returns the
      new messages it wants to add.
    - session_id: optional identifier so the API can track multiple
      concurrent users.
    - metadata: a free-form dict for anything extra (e.g. tool timings).
    """

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    session_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True
