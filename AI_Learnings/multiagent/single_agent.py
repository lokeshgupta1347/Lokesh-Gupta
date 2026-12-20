"""
single_agent.py
---------------
A single LLM agent with access to BOTH tools (web_search + calculator).
"""

import json
from groq import Groq, BadRequestError
from tools import execute_tool, SEARCH_TOOL_SCHEMA, CALCULATOR_TOOL_SCHEMA

import os
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = """\
You are a helpful research assistant. You have two tools at your disposal:

1. **web_search** – search the web for facts, numbers, and current information.
2. **calculator** – evaluate mathematical expressions.

When the user asks a question:
- First, gather any facts you need via web_search. Try to combine related \
  searches into a single query when possible (e.g. "population of India Brazil \
  Nigeria 2024").
- Then, use the calculator for any arithmetic.
- Finally, synthesize a clear, complete answer.

IMPORTANT: Always use the EXACT tool names "web_search" and "calculator". \
Never modify or append anything to the tool name.

You may call tools multiple times. Be thorough but efficient.
"""

TOOLS = [SEARCH_TOOL_SCHEMA, CALCULATOR_TOOL_SCHEMA]


def ask_llm(user_query: str, max_attempts: int = 8):
    """
    Single-agent loop.
    Returns (final_answer, token_usage, tool_call_log).
    """
    client = Groq()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query},
    ]

    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tool_call_log = []

    for attempt in range(1, max_attempts + 1):
        print(f"  [Single Agent] Attempt {attempt}/{max_attempts}")

        # ── API call with retry on malformed tool names ──────────────
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except BadRequestError as e:
            err_msg = str(e)
            if "tool_use_failed" in err_msg or "not in request.tools" in err_msg:
                print(f"    ⚠ Malformed tool call detected, retrying...")
                messages.append({
                    "role": "user",
                    "content": (
                        "ERROR: You used an invalid tool name. "
                        "Use ONLY the exact names 'web_search' or 'calculator'. "
                        "Please retry with the correct tool name."
                    ),
                })
                continue
            else:
                raise

        # ── Track tokens ─────────────────────────────────────────────
        token_usage["prompt_tokens"]     += response.usage.prompt_tokens
        token_usage["completion_tokens"] += response.usage.completion_tokens
        token_usage["total_tokens"]      += response.usage.total_tokens

        choice = response.choices[0]
        message = choice.message

        # ── If no tool calls → final answer ──────────────────────────
        if not message.tool_calls:
            return message.content, token_usage, tool_call_log

        # ── Append clean assistant message ───────────────────────────
        messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in message.tool_calls
            ]
        })

        # ── Execute each tool call ───────────────────────────────────
        for tc in message.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            print(f"    ↳ Tool: {fn_name}({fn_args})")

            result = execute_tool(fn_name, fn_args)
            tool_call_log.append({
                "attempt": attempt,
                "tool": fn_name,
                "args": fn_args,
                "result_preview": result[:200],
            })

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    # If we exhaust attempts, ask for a final answer without tools
    messages.append({
        "role": "user",
        "content": "You've reached the maximum number of tool calls. "
                   "Please provide your best answer now."
    })
    response = client.chat.completions.create(
        model=MODEL, messages=messages
    )
    token_usage["prompt_tokens"]     += response.usage.prompt_tokens
    token_usage["completion_tokens"] += response.usage.completion_tokens
    token_usage["total_tokens"]      += response.usage.total_tokens

    return response.choices[0].message.content, token_usage, tool_call_log