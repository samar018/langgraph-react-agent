# Multi-Tool AI Agent with LangGraph

A production-ready ReAct agent that automatically selects from four tools
(calculator, Wikipedia, web search, weather) based on the user's question.
Built with LangGraph, LangChain, and FastAPI.

---

## Architecture

```
User question
      │
      ▼
┌─────────────┐    tool calls?    ┌──────────────────────────────────────┐
│  agent node │ ────────────────► │           tool_node                  │
│  (Claude)   │ ◄──────────────── │  calculator │ wikipedia │ web │ wthr │
└─────────────┘   tool results    └──────────────────────────────────────┘
      │
      │ no more tool calls
      ▼
 Final answer
```

**LangGraph state machine:**
- `AgentState` — typed Pydantic model flowing through nodes; messages accumulate via the `add_messages` reducer.
- `agent` node — calls the LLM with the system prompt + conversation history + tool schemas (function calling).
- `tool_node` — executes whichever tools the LLM requested in parallel, appends `ToolMessage`s.
- Conditional edge — routes back to `agent` if there are tool calls, otherwise exits.

---

## Project Layout

```
langgraph-agent/
├── agent/
│   ├── __init__.py
│   ├── state.py       ← AgentState (LangGraph)
│   ├── tools.py       ← calculator, wikipedia, web_search, weather
│   ├── graph.py       ← StateGraph definition + compiled graph
│   └── memory.py      ← In-memory per-session conversation store
├── api/
│   ├── __init__.py
│   └── server.py      ← FastAPI app with /chat, /chat/stream, /sessions
├── ui/
│   └── index.html     ← Standalone chat UI (no build step)
├── run_cli.py         ← CLI for quick testing
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quickstart

### 1 · Clone & install

```bash
git clone <repo-url> && cd langgraph-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 · Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in:
#   ANTHROPIC_API_KEY   (required)
#   TAVILY_API_KEY      (optional — enables web search)
#   OPENWEATHER_API_KEY (optional — enables weather)
```

### 3 · Start the backend

```bash
uvicorn api.server:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

### 4 · Open the UI

Open `ui/index.html` in your browser — it talks to `localhost:8000`.

### CLI mode (no server needed)

```bash
python run_cli.py
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send a message, get a full response |
| POST | `/chat/stream` | Server-Sent Events streaming |
| DELETE | `/chat/{session_id}` | Clear session history |
| GET | `/sessions` | List active sessions |
| GET | `/health` | Liveness probe |

### Request body

```json
{
  "message": "What is 2^32?",
  "session_id": "my-session"
}
```

### Response body

```json
{
  "session_id": "my-session",
  "message": "2^32 equals 4,294,967,296.",
  "tool_calls": [
    {
      "tool": "calculator",
      "input": { "expression": "2 ** 32" },
      "output": "Result: 4294967296"
    }
  ],
  "duration_ms": 1234
}
```

---

## Tools

| Tool | Trigger examples | Requires API key |
|------|-----------------|-----------------|
| `calculator` | "What is 15% of 320?", "sqrt(2) * pi" | No |
| `wikipedia_search` | "Who was Ada Lovelace?", "Explain quantum entanglement" | No |
| `web_search` | "Latest AI news", "Who won the Champions League?" | Tavily |
| `weather` | "Weather in Berlin", "Is it raining in Tokyo?" | OpenWeatherMap |

---

## Adding a new tool

1. Open `agent/tools.py` and add a `@tool` decorated function.
2. Append it to `ALL_TOOLS` at the bottom of the file.
3. Restart the server — LangGraph picks it up automatically.

Example:

```python
@tool
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units of measurement."""
    ...

ALL_TOOLS = [calculator, wikipedia_search, web_search, weather, unit_converter]
```

---

## Production upgrades

| Feature | How |
|---------|-----|
| Persistent memory | Replace `ConversationMemory` with `SqliteSaver` from `langgraph.checkpoint.sqlite` |
| True streaming | Use `graph.astream_events()` and forward token deltas via SSE |
| Auth | Add FastAPI `Depends` with JWT or API key middleware |
| Horizontal scaling | Use Redis checkpointer + stateless FastAPI workers |
| Observability | Add `langsmith` tracing: `LANGCHAIN_TRACING_V2=true` in `.env` |
