#!/usr/bin/env python3
"""
Quick CLI to test the agent without starting the FastAPI server.
Run: python run_cli.py
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

if not os.getenv("ANTHROPIC_API_KEY"):
    print("ERROR: ANTHROPIC_API_KEY is not set. Copy .env.example → .env and fill it in.")
    sys.exit(1)

from agent import graph, memory, AgentState  # noqa: E402 — after env check


def run():
    session = "cli"
    print("\n🤖 Multi-Tool AI Agent (type 'quit' to exit)\n" + "─" * 48)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        if user_input.lower() == "clear":
            memory.clear(session)
            print("Session cleared.")
            continue

        history = memory.get(session)
        state = AgentState(
            messages=history + [HumanMessage(content=user_input)],
            session_id=session,
        )

        print("\nAgent: ", end="", flush=True)
        result = graph.invoke(state)
        new_msgs = result["messages"][len(history):]
        memory.append(session, new_msgs)

        for msg in new_msgs:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                tools_used = [tc["name"] for tc in msg.tool_calls]
                print(f"[🔧 Tools: {', '.join(tools_used)}]")
            elif isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content:
                print(msg.content)


if __name__ == "__main__":
    run()
