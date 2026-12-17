import os
import ast
import json
import operator

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
load_dotenv()

groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 5  # safety limit on tool-calling rounds


# ---------------------------------------------------------------------------
# Tool 1: web search (Tavily)
# ---------------------------------------------------------------------------
def web_search(query: str) -> str:
    """Search the web with Tavily and return an answer plus top sources."""
    try:
        response = tavily.search(
            query=query,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
        result = {
            "answer": response.get("answer"),
            "sources": [
                {
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "content": r.get("content"),
                }
                for r in response.get("results", [])
            ],
        }
        return json.dumps(result)
    except Exception as e:
        return f"Error while searching the web: {e}"


# ---------------------------------------------------------------------------
# Tool 2: calculator (safe evaluation, no eval())
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> str:
    """Evaluate a basic math expression like '2*2' or '(10+5)/3'."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_eval_node(tree))
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Error: could not evaluate '{expression}' ({e})"


# ---------------------------------------------------------------------------
# Tool definitions (standard OpenAI-style function calling format)
# ---------------------------------------------------------------------------
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current or factual information. Use this for "
                "news, recent events, facts, people, places, or anything that "
                "needs up-to-date knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a basic math expression. Supports +, -, *, /, //, %, "
                "** and parentheses. Example: '2*2' or '(15+5)/4'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g. '2*2'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# Maps tool name -> actual python function
available_functions = {
    "web_search": web_search,
    "calculate": calculate,
}


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def run_agent(user_query: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with two tools: web_search for "
                "up-to-date or factual information, and calculate for math. "
                "Use a tool only when needed, and give a clear final answer."
            ),
        },
        {"role": "user", "content": user_query},
    ]

    for _ in range(MAX_STEPS):
        response = groq.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        # No tool requested -> this is the final answer
        if not msg.tool_calls:
            return msg.content

        # Add the assistant's tool-call message to the history
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # Run each requested tool and feed the result back
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                func = available_functions[name]
                print(f"[tool call] {name}({args})")
                result = func(**args)
            except KeyError:
                result = f"Error: unknown tool '{name}'"
            except Exception as e:
                result = f"Error running tool '{name}': {e}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": name,
                    "content": result,
                }
            )

    return "Sorry, I couldn't finish within the step limit."


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    query = input("Ask me anything: ").strip()
    print("\nAnswer:", run_agent(query))