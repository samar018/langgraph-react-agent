"""
LangGraph Agent Graph
─────────────────────
Implements a ReAct-style (Reason + Act) loop using LangGraph's StateGraph.

Graph topology:

    ┌──────────┐
    │  START   │
    └────┬─────┘
         │
         ▼
    ┌──────────┐     tool call?    ┌──────────────┐
    │  agent   │ ────────────────► │  tool_node   │
    │  (LLM)   │ ◄──────────────── │  (executor)  │
    └──────────┘    loop back      └──────────────┘
         │
         │ no tool call → END
         ▼
    ┌──────────┐
    │   END    │
    └──────────┘

The `agent` node calls the LLM with the full conversation + tool schemas.
The `tool_node` runs whichever tools the LLM requested and appends the
results as ToolMessages. Control returns to `agent` until the LLM stops
calling tools.
"""

from __future__ import annotations

import os
import sys
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.tools import ALL_TOOLS

load_dotenv()

# ──────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful, intelligent assistant with access to four tools:

1. **calculator** — evaluate any mathematical or arithmetic expression.
2. **wikipedia_search** — look up factual information from Wikipedia.
3. **web_search** — search the live web for current news and recent information.
4. **weather** — get real-time weather for any city.

Guidelines:
- Choose the most appropriate tool(s) for each question.
- You may call multiple tools in sequence if needed.
- For math problems, always use the calculator rather than doing arithmetic in your head.
- For factual encyclopaedia-style questions, prefer Wikipedia over web search.
- For recent events (news, scores, prices), use web search.
- After receiving tool results, synthesise a clear, concise answer.
- If a tool returns an error (e.g. missing API key), inform the user politely and
  answer as best you can from your own knowledge.
- Be conversational and cite sources where relevant.
"""

# ──────────────────────────────────────────────
# LLM + tool binding
# ──────────────────────────────────────────────

def _build_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        temperature=0,
        max_tokens=4096,
    ).bind_tools(ALL_TOOLS)


# ──────────────────────────────────────────────
# Node: agent (LLM)
# ──────────────────────────────────────────────

def agent_node(state: AgentState) -> dict:
    """
    Call the LLM with the current message history.
    Prepend the system prompt on every call so it's always in context.
    """
    llm = _build_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state.messages)
    response: AIMessage = llm.invoke(messages)
    return {"messages": [response]}


# ──────────────────────────────────────────────
# Routing function
# ──────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """
    If the last AI message contains tool calls → run tools.
    Otherwise → we're done.
    """
    last = state.messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


# ──────────────────────────────────────────────
# Build the graph
# ──────────────────────────────────────────────

def build_graph() -> StateGraph:
    tool_node = ToolNode(ALL_TOOLS)

    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    # Edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")   # loop back after tool execution

    return graph.compile()


# Singleton compiled graph (created once at import time)
graph = build_graph()
