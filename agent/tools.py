"""
Tools available to the agent.

Each tool is a plain Python function decorated with @tool so LangChain /
LangGraph can automatically generate the JSON schema that the LLM uses
for function-calling.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Optional

import httpx
from langchain_core.tools import tool


# ──────────────────────────────────────────────
# 1. Calculator
# ──────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.

    Supports: +, -, *, /, **, %, sqrt(), sin(), cos(), tan(),
    log(), log10(), pi, e, abs(), round(), floor(), ceil().

    Args:
        expression: A mathematical expression string, e.g. "2 ** 10 + sqrt(144)"

    Returns:
        The numeric result as a string, or an error message.
    """
    # Allowlist of safe names exposed to eval
    safe_globals = {
        "__builtins__": {},
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "pi": math.pi,
        "e": math.e,
        "abs": abs,
        "round": round,
        "floor": math.floor,
        "ceil": math.ceil,
        "pow": pow,
        "factorial": math.factorial,
    }

    # Strip anything that looks dangerous before eval
    cleaned = re.sub(r"[^0-9+\-*/().,%^\s_a-zA-Z]", "", expression)
    try:
        result = eval(cleaned, safe_globals)  # noqa: S307 — deliberately sandboxed
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


# ──────────────────────────────────────────────
# 2. Wikipedia Search
# ──────────────────────────────────────────────

@tool
def wikipedia_search(query: str, sentences: int = 5) -> str:
    """
    Search Wikipedia and return a summary of the most relevant article.

    Args:
        query:     The topic to look up, e.g. "Large Language Models"
        sentences: How many summary sentences to return (default 5).

    Returns:
        A plain-text summary, or an error/disambiguation message.
    """
    try:
        import wikipediaapi  # imported lazily to keep startup fast

        wiki = wikipediaapi.Wikipedia(
            language="en",
            user_agent="MultiToolAgent/1.0 (educational project)",
        )
        page = wiki.page(query)

        if not page.exists():
            # Try a looser search via the Wikipedia REST API
            resp = httpx.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "opensearch",
                    "search": query,
                    "limit": 3,
                    "format": "json",
                },
                timeout=10,
            )
            suggestions = resp.json()[1]
            if suggestions:
                page = wiki.page(suggestions[0])
            if not page.exists():
                return f"No Wikipedia article found for '{query}'."

        summary_sentences = page.summary.split(". ")
        trimmed = ". ".join(summary_sentences[:sentences])
        if not trimmed.endswith("."):
            trimmed += "."

        return f"**{page.title}**\n\n{trimmed}\n\nSource: {page.fullurl}"

    except Exception as exc:
        return f"Wikipedia search error: {exc}"


# ──────────────────────────────────────────────
# 3. Web Search (Tavily)
# ──────────────────────────────────────────────

@tool
def web_search(query: str, max_results: int = 4) -> str:
    """
    Search the live web using the Tavily API and return summarised results.

    Use this for current events, recent news, or anything Wikipedia
    wouldn't cover.

    Args:
        query:       What to search for.
        max_results: How many results to include (1–10, default 4).

    Returns:
        A formatted string with titles, URLs, and snippets.
    """
    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return (
            "Web search is unavailable: TAVILY_API_KEY is not set. "
            "Add your key to the .env file and restart."
        )

    try:
        from tavily import TavilyClient  # lazy import

        client = TavilyClient(api_key=api_key)
        response = client.search(query, max_results=max_results)
        results = response.get("results", [])

        if not results:
            return "No web results found."

        lines = [f"Web search results for: **{query}**\n"]
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. [{r['title']}]({r['url']})")
            lines.append(f"   {r.get('content', '')[:300]}…\n")

        return "\n".join(lines)

    except Exception as exc:
        return f"Web search error: {exc}"


# ──────────────────────────────────────────────
# 4. Weather
# ──────────────────────────────────────────────

@tool
def weather(city: str, units: str = "metric") -> str:
    """
    Get the current weather for a city using the OpenWeatherMap API.

    Args:
        city:  City name, optionally with country code: "Berlin,DE"
        units: "metric" (°C), "imperial" (°F), or "standard" (K).

    Returns:
        A weather summary string or an error message.
    """
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if not api_key:
        return (
            "Weather is unavailable: OPENWEATHER_API_KEY is not set. "
            "Add your key to the .env file and restart."
        )

    unit_symbols = {"metric": "°C", "imperial": "°F", "standard": "K"}
    symbol = unit_symbols.get(units, "°C")

    try:
        resp = httpx.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": units},
            timeout=10,
        )
        if resp.status_code == 404:
            return f"City '{city}' not found. Try adding a country code, e.g. 'London,GB'."
        resp.raise_for_status()
        data = resp.json()

        name = data["name"]
        country = data["sys"]["country"]
        desc = data["weather"][0]["description"].title()
        temp = data["main"]["temp"]
        feels = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]
        wind_unit = "m/s" if units == "metric" else "mph"

        return (
            f"Weather in {name}, {country}:\n"
            f"• Condition: {desc}\n"
            f"• Temperature: {temp}{symbol} (feels like {feels}{symbol})\n"
            f"• Humidity: {humidity}%\n"
            f"• Wind: {wind_speed} {wind_unit}"
        )

    except httpx.HTTPStatusError as exc:
        return f"Weather API error {exc.response.status_code}: {exc.response.text}"
    except Exception as exc:
        return f"Weather error: {exc}"


# ──────────────────────────────────────────────
# Exported list used by the agent
# ──────────────────────────────────────────────

ALL_TOOLS = [calculator, wikipedia_search, web_search, weather]
