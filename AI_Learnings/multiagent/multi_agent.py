"""
multi_agent.py
--------------
A multi-agent system with THREE LLM roles (no LangGraph):

  1. Manager LLM   – orchestrates; delegates to helpers; keeps a notes file.
  2. Search LLM    – only has the web_search tool.
  3. Math LLM      – only has the calculator tool.

The manager's "tools" are the two helper agents themselves.
"""

import json
import os
from groq import Groq
from tools import (
    web_search, calculator,
    SEARCH_TOOL_SCHEMA, CALCULATOR_TOOL_SCHEMA,
)
from groq import Groq, BadRequestError

import os
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
NOTES_FILE = "manager_notes.txt"

# ── System prompts ───────────────────────────────────────────────────

MANAGER_SYSTEM_PROMPT = """\
You are the **Manager Agent**. Your ONLY job is to coordinate two helper agents \
to answer the user's question. You do NOT search the web or do math yourself.

Your helpers:
1. **delegate_to_search_agent(query)** – sends a web-search query to the Search Agent.
2. **delegate_to_math_agent(expression)** – sends a math expression to the Math Agent.

Workflow:
- Break the user's question into sub-tasks.
- Delegate each sub-task to the appropriate helper (one at a time or in parallel).
- After each delegation, the result will be returned to you. It is also saved in your Notes.
- Once you have all the information you need, provide the FINAL ANSWER to the user \
  without calling any more tools.

IMPORTANT: When you have enough information, just respond with the final answer \
directly (no tool call). Be thorough and precise.

--- NOTES (auto-updated) ---
{notes}
"""

SEARCH_SYSTEM_PROMPT = """\
You are the **Search Agent**. You have ONE tool: web_search.
Use it to find the information requested. You may search multiple times if needed.
Return a clear, concise summary of the findings. Do NOT do any math.
"""

MATH_SYSTEM_PROMPT = """\
You are the **Math Agent**. You have ONE tool: calculator.
Use it to evaluate the mathematical expression(s) requested.
You may call the calculator multiple times if the problem requires intermediate steps.
Return the final numeric result clearly. Do NOT search the web.
"""

# ── Manager's "tool" schemas (delegation) ────────────────────────────

DELEGATE_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "delegate_to_search_agent",
        "description": "Delegate a web-search sub-task to the Search Agent. Provide a clear, specific query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The specific search query for the Search Agent"
                }
            },
            "required": ["query"]
        }
    }
}

DELEGATE_MATH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "delegate_to_math_agent",
        "description": "Delegate a math sub-task to the Math Agent. Provide a clear expression or word problem.",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The math task or expression for the Math Agent"
                }
            },
            "required": ["task"]
        }
    }
}

MANAGER_TOOLS = [DELEGATE_SEARCH_SCHEMA, DELEGATE_MATH_SCHEMA]


# ── Helper: Search LLM ───────────────────────────────────────────────

def ask_search_llm(query: str, max_attempts: int = 3):
    """Search Agent – only has web_search."""
    client = Groq()
    messages = [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Search for: {query}"},
    ]
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for _ in range(max_attempts):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages,
                tools=[SEARCH_TOOL_SCHEMA], tool_choice="auto",
            )
        except BadRequestError as e:
            if "tool_use_failed" in str(e):
                messages.append({
                    "role": "user",
                    "content": "Use ONLY the exact tool name 'web_search'. Retry."
                })
                continue
            raise

        tokens["prompt_tokens"]     += resp.usage.prompt_tokens
        # ... rest stays the same
        tokens["completion_tokens"] += resp.usage.completion_tokens
        tokens["total_tokens"]      += resp.usage.total_tokens

        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content, tokens

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        })
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = web_search(args.get("query", ""))
            messages.append({
                "role": "tool", "tool_call_id": tc.id, "content": result,
            })

    # Fallback
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    tokens["prompt_tokens"]     += resp.usage.prompt_tokens
    tokens["completion_tokens"] += resp.usage.completion_tokens
    tokens["total_tokens"]      += resp.usage.total_tokens
    return resp.choices[0].message.content, tokens


# ── Helper: Math LLM ────────────────────────────────────────────────

def ask_math_llm(task: str, max_attempts: int = 3):
    """Math Agent – only has calculator."""
    client = Groq()
    messages = [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Calculate: {task}"},
    ]
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for _ in range(max_attempts):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages,
                tools=[CALCULATOR_TOOL_SCHEMA], tool_choice="auto",
            )
        except BadRequestError as e:
            if "tool_use_failed" in str(e):
                messages.append({
                    "role": "user",
                    "content": "Use ONLY the exact tool name 'calculator'. Retry."
                })
                continue
            raise

        tokens["prompt_tokens"]     += resp.usage.prompt_tokens
        # ... rest stays the same
        tokens["completion_tokens"] += resp.usage.completion_tokens
        tokens["total_tokens"]      += resp.usage.total_tokens

        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content, tokens

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        })
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = calculator(args.get("expression", ""))
            messages.append({
                "role": "tool", "tool_call_id": tc.id, "content": result,
            })

    resp = client.chat.completions.create(model=MODEL, messages=messages)
    tokens["prompt_tokens"]     += resp.usage.prompt_tokens
    tokens["completion_tokens"] += resp.usage.completion_tokens
    tokens["total_tokens"]      += resp.usage.total_tokens
    return resp.choices[0].message.content, tokens


# ── Notes helpers ────────────────────────────────────────────────────

def _reset_notes():
    with open(NOTES_FILE, "w", encoding="utf-8") as f:    # ← add encoding
        f.write("=== Manager Notes ===\n")

def _append_note(entry: str):
    with open(NOTES_FILE, "a", encoding="utf-8") as f:    # ← add encoding
        f.write(entry + "\n")

def _read_notes() -> str:
    if not os.path.exists(NOTES_FILE):
        return "(no notes yet)"
    with open(NOTES_FILE, "r", encoding="utf-8") as f:    # ← add encoding
        return f.read()


# ── Manager LLM ──────────────────────────────────────────────────────

def ask_manager_llm(user_query: str, max_attempts: int = 5):
    """
    Manager Agent – delegates to Search & Math helpers.
    Returns (final_answer, token_usage_breakdown, delegation_log).
    """
    client = Groq()
    _reset_notes()

    tokens = {
        "manager": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "search":  {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "math":    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    delegation_log = []

    messages = [
        {
            "role": "system",
            "content": MANAGER_SYSTEM_PROMPT.format(notes=_read_notes()),
        },
        {"role": "user", "content": user_query},
    ]

    for attempt in range(1, max_attempts + 1):
        print(f"  [Manager] Attempt {attempt}/{max_attempts}")

        # Refresh notes in system prompt each round
        messages[0]["content"] = MANAGER_SYSTEM_PROMPT.format(notes=_read_notes())

        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages,
                tools=MANAGER_TOOLS, tool_choice="auto",
            )
        except BadRequestError as e:
            if "tool_use_failed" in str(e):
                print(f"    ⚠ Malformed delegation, retrying...")
                messages.append({
                    "role": "user",
                    "content": "Use ONLY 'delegate_to_search_agent' or 'delegate_to_math_agent'. Retry."
                })
                continue
            raise
        tokens["manager"]["prompt_tokens"]     += resp.usage.prompt_tokens
        tokens["manager"]["completion_tokens"] += resp.usage.completion_tokens
        tokens["manager"]["total_tokens"]      += resp.usage.total_tokens

        msg = resp.choices[0].message

        # ── No tool calls → manager is ready to answer ───────────────
        if not msg.tool_calls:
            return msg.content, tokens, delegation_log

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        })

        # ── Process delegations ──────────────────────────────────────
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)

            if fn_name == "delegate_to_search_agent":
                query = fn_args.get("query", "")
                print(f"    ↳ Delegating to SEARCH agent: {query}")
                result, helper_tokens = ask_search_llm(query)
                tokens["search"]["prompt_tokens"]     += helper_tokens["prompt_tokens"]
                tokens["search"]["completion_tokens"] += helper_tokens["completion_tokens"]
                tokens["search"]["total_tokens"]      += helper_tokens["total_tokens"]
                label = "SEARCH"

            elif fn_name == "delegate_to_math_agent":
                task = fn_args.get("task", "")
                print(f"    ↳ Delegating to MATH agent: {task}")
                result, helper_tokens = ask_math_llm(task)
                tokens["math"]["prompt_tokens"]     += helper_tokens["prompt_tokens"]
                tokens["math"]["completion_tokens"] += helper_tokens["completion_tokens"]
                tokens["math"]["total_tokens"]      += helper_tokens["total_tokens"]
                label = "MATH"

            else:
                result = f"Unknown delegation: {fn_name}"
                label = "UNKNOWN"

            # Log & save to notes
            delegation_log.append({
                "attempt": attempt,
                "agent": label,
                "task": fn_args,
                "result_preview": result[:200],
            })
            _append_note(f"[{label}] {fn_args} → {result[:300]}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    # Fallback
    messages.append({
        "role": "user",
        "content": "Max delegations reached. Provide your best final answer now."
    })
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    tokens["manager"]["prompt_tokens"]     += resp.usage.prompt_tokens
    tokens["manager"]["completion_tokens"] += resp.usage.completion_tokens
    tokens["manager"]["total_tokens"]      += resp.usage.total_tokens
    return resp.choices[0].message.content, tokens, delegation_log