"""
tools.py
--------
Shared tool implementations used by both single-agent and multi-agent systems.
"""

import os
import math
from tavily import TavilyClient

# ── Tavily client (lazy init) ────────────────────────────────────────
_tavily_client = None

def _get_tavily():
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return _tavily_client


# ── Tool: Web Search ─────────────────────────────────────────────────
def web_search(query: str, max_results: int = 3) -> str:
    """Search the web using Tavily and return a concise summary."""
    try:
        client = _get_tavily()
        response = client.search(query, max_results=max_results, search_depth="basic")
        results = []
        for r in response.get("results", []):
            results.append(f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content']}")
        if not results:
            return "No results found."
        return "\n\n---\n\n".join(results)
    except Exception as e:
        return f"Search Error: {e}"


# ── Tool: Python Calculator ──────────────────────────────────────────
def calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Supports: +, -, *, /, **, %, and common math functions.
    """
    try:
        allowed_names = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow, "int": int, "float": float,
            "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
            "pi": math.pi, "e": math.e,
            "ceil": math.ceil, "floor": math.floor,
        }
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Calculation Error: {e}"

import re

def _sanitize_tool_name(name: str) -> str:
    """Strip Llama control tokens like <|channel|>commentary from tool names."""
    return re.split(r"<\|", name)[0].strip()

def execute_tool(name: str, arguments: dict) -> str:
    """Route a tool call to the correct function."""
    name = _sanitize_tool_name(name)          # ← ADD THIS LINE
    if name == "web_search":
        return web_search(arguments.get("query", ""))
    elif name == "calculator":
        return calculator(arguments.get("expression", ""))
    else:
        return f"Unknown tool: {name}"

# ── Tool dispatch (used by single agent) ─────────────────────────────
def execute_tool(name: str, arguments: dict) -> str:
    """Route a tool call to the correct function."""
    if name == "web_search":
        return web_search(arguments.get("query", ""))
    elif name == "calculator":
        return calculator(arguments.get("expression", ""))
    else:
        return f"Unknown tool: {name}"


# ── Tool schemas for Groq function-calling ───────────────────────────
SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for up-to-date information. Use this for facts, statistics, current events, etc.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string"
                }
            },
            "required": ["query"]
        }
    }
}

CALCULATOR_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a mathematical expression. Use this for any arithmetic or math computation.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate, e.g. '(1400000000 + 215000000) / 8000000000 * 100'"
                }
            },
            "required": ["expression"]
        }
    }
}