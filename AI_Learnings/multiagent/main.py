"""
main.py
-------
Runs the single-agent and multi-agent systems on the same complex query,
then compares token usage side by side.
"""

import os
from dotenv import load_dotenv

load_dotenv()

from single_agent import ask_llm
from multi_agent import ask_manager_llm

# ── Test query (requires multiple searches + calculations) ───────────
TEST_QUERY = (
    "What are the current populations of India, Brazil, and Nigeria? "
    "Calculate their combined population, and then determine what percentage "
    "of the total world population they represent together. "
    "Also, calculate how many times larger India's population is compared to Nigeria's."
)


def print_tokens(label: str, tokens: dict):
    """Pretty-print a token dict."""
    print(f"    Prompt tokens:     {tokens.get('prompt_tokens', 0):>8,}")
    print(f"    Completion tokens: {tokens.get('completion_tokens', 0):>8,}")
    print(f"    Total tokens:      {tokens.get('total_tokens', 0):>8,}")


def main():
    print("=" * 72)
    print("  TEST QUERY")
    print("=" * 72)
    print(f"  {TEST_QUERY}\n")

    # ──────────────────────────────────────────────────────────────────
    # PHASE 1: Single Agent
    # ──────────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  PHASE 1 — SINGLE AGENT (1 LLM, 2 tools)")
    print("=" * 72)

    single_answer, single_tokens, single_log = ask_llm(TEST_QUERY, max_attempts=8)
    print(f"\n  ✅ Single-Agent Answer:\n")
    for line in single_answer.split("\n"):
        print(f"    {line}")
    print(f"\n  Tool calls made: {len(single_log)}")
    for entry in single_log:
        print(f"    [{entry['attempt']}] {entry['tool']}({entry['args']})")
    print(f"\n  📊 Token Usage:")
    print_tokens("Single", single_tokens)

    # ──────────────────────────────────────────────────────────────────
    # PHASE 2: Multi-Agent
    # ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  PHASE 2 — MULTI-AGENT (Manager + Search + Math)")
    print("=" * 72)

    multi_answer, multi_tokens, multi_log = ask_manager_llm(TEST_QUERY, max_attempts=5)

    print(f"\n  ✅ Multi-Agent Answer:\n")
    for line in multi_answer.split("\n"):
        print(f"    {line}")
    print(f"\n  Delegations made: {len(multi_log)}")
    for entry in multi_log:
        print(f"    [{entry['attempt']}] → {entry['agent']} agent: {entry['task']}")
    print(f"\n  📊 Token Usage (by agent):")
    for agent in ("manager", "search", "math"):
        t = multi_tokens[agent]
        if t["total_tokens"] > 0:
            print(f"    {agent.upper():>8}:")
            print_tokens(agent, t)

    multi_total = {
        "prompt_tokens":     sum(multi_tokens[a]["prompt_tokens"] for a in multi_tokens),
        "completion_tokens": sum(multi_tokens[a]["completion_tokens"] for a in multi_tokens),
        "total_tokens":      sum(multi_tokens[a]["total_tokens"] for a in multi_tokens),
    }
    print(f"    {'COMBINED':>8}:")
    print_tokens("Combined", multi_total)

    # ──────────────────────────────────────────────────────────────────
    # COMPARISON
    # ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  📈 COMPARISON")
    print("=" * 72)
    print(f"  {'Metric':<25} {'Single':>10} {'Multi':>10} {'Diff':>10}")
    print(f"  {'-'*55}")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        s = single_tokens[key]
        m = multi_total[key]
        diff = m - s
        sign = "+" if diff >= 0 else ""
        print(f"  {key:<25} {s:>10,} {m:>10,} {sign}{diff:>9,}")

    print(f"\n  Tool calls  (single): {len(single_log)}")
    print(f"  Delegations (multi):  {len(multi_log)}")
    print(f"\n  💡 The multi-agent system typically uses MORE tokens because:")
    print(f"     • The manager adds an orchestration layer (extra LLM calls)")
    print(f"     • Each helper has its own system prompt & context")
    print(f"     • Notes are re-injected into the manager's prompt each round")
    print(f"     But it offers better modularity, scalability, and separation of concerns.")
    print()


if __name__ == "__main__":
    main()