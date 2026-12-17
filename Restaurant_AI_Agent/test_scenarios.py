"""
Offline simulation of the test cases. No API key needed:
 - the LLM is replaced by a small rule-based stand-in (same interface as LangChainLLM)
 - user inputs, cook outcomes and serve outcomes are scripted

Run:  python test_scenarios.py
"""
import re
import sys
from dataclasses import dataclass

from restaurant_agent import SITUATIONS, ParsedTurn, Runtime, run_order


class RuleBasedLLM:
    ORDER_RE = re.compile(
        r"(\d+)\s+(?:x\s+|of\s+)?([a-z][a-z ]*?)(?=\s+(?:please|instead|now|again|and|thanks)\b|[.!?,]|$)"
    )

    def parse(self, text, pending_offer):
        t = text.lower()
        m = self.ORDER_RE.search(t)
        if m:
            return ParsedTurn(intent="order", dish_name=m.group(2).strip(), quantity=int(m.group(1)))
        if pending_offer and re.search(r"\b(yes|ok|okay|go ahead|accept|fine|confirm)\b", t):
            return ParsedTurn(intent="accept_partial")
        if re.search(r"\b(no|nope|don't|dont|cancel)\b", t):
            return ParsedTurn(intent="decline")
        return ParsedTurn(intent="unrelated")

    def say(self, kind, facts):
        return SITUATIONS[kind][1].format(**{"invite": "", "reason_text": "", **facts})


class Script:
    """Hands out scripted values one by one and fails loudly if the graph asks for too many."""

    def __init__(self, name, values):
        self.name, self.values, self.used = name, list(values), 0

    def __call__(self, *_):
        if self.used >= len(self.values):
            raise AssertionError(f"graph asked for more '{self.name}' values than scripted")
        v = self.values[self.used]
        self.used += 1
        return v


@dataclass
class Scenario:
    name: str
    inputs: list
    cook: list
    serve: list
    expect: dict


SCENARIOS = [
    Scenario(
        "TC1: unrelated -> partial -> reorder -> not available => END (order retries)",
        inputs=["What is the capital of France?",
                "I want 8 pizzas",
                "No, I don't want that. I'd like 2 sandwiches instead"],
        cook=[], serve=[],
        expect=dict(final_result="FAILED", failure_reason="ORDER_RETRIES_EXHAUSTED",
                    order_retries=0, cook_calls=0, serve_calls=0),
    ),
    Scenario(
        "TC2: available -> cook F,T -> serve F -> cook T -> serve T => SUCCESS",
        inputs=["I'd like 2 burgers please"],
        cook=[False, True, True], serve=[False, True],
        expect=dict(final_result="COMPLETED", failure_reason=None, status="COMPLETE",
                    cook_calls=3, serve_calls=2),
    ),
    Scenario(
        "TC3: partial -> reorder -> cook F,T -> serve F -> cook T -> serve F -> no recook => FAIL",
        inputs=["I want 5 pastas", "No thanks, I'd rather have 2 burgers"],
        cook=[False, True, True], serve=[False, False],
        expect=dict(final_result="FAILED", failure_reason="COOK_RETRIES_EXHAUSTED",
                    cook_retries=0, cook_calls=3, serve_calls=2),
    ),
    # ---- extras: cover paths your three cases don't ---- #
    Scenario(
        "EXTRA-A: partial accepted -> cook T -> serve T => SUCCESS with partial qty",
        inputs=["I want 8 pizzas", "yes go ahead"],
        cook=[True], serve=[True],
        expect=dict(final_result="COMPLETED", required_qty=5, order_retries=2, cook_calls=1, serve_calls=1),
    ),
    Scenario(
        "EXTRA-B: cook fails 3x in a row => FAIL (cook retries)",
        inputs=["3 burgers"],
        cook=[False, False, False], serve=[],
        expect=dict(final_result="FAILED", failure_reason="COOK_RETRIES_EXHAUSTED",
                    cook_calls=3, serve_calls=0),
    ),
]


def run(sc: Scenario) -> bool:
    transcript = []
    inputs = Script("user input", sc.inputs)
    cook = Script("cook roll", sc.cook)
    serve = Script("serve roll", sc.serve)

    def get_input(prompt):
        text = inputs()
        transcript.append(f"You: {text}")
        return text

    rt = Runtime(llm=RuleBasedLLM(), get_input=get_input, output=transcript.append,
                 cook_roll=cook, serve_roll=serve)
    print(f"\n{'=' * 78}\n{sc.name}\n{'=' * 78}")
    try:
        final = run_order(rt)
    except AssertionError as e:
        print("\n".join(transcript))
        print(f"RESULT: FAIL ({e})")
        return False
    print("\n".join(transcript))

    actual = dict(final, cook_calls=cook.used, serve_calls=serve.used)
    problems = [f"{k}: expected {v!r}, got {actual.get(k)!r}" for k, v in sc.expect.items()
                if actual.get(k) != v]
    if inputs.used != len(sc.inputs):
        problems.append(f"only {inputs.used}/{len(sc.inputs)} scripted inputs were consumed")
    print(f"\nfinal_result={final['final_result']}  failure_reason={final['failure_reason']}  "
          f"counters(order/cook/serve)={final['order_retries']}/{final['cook_retries']}/{final['serve_retries']}")
    print("RESULT:", "PASS" if not problems else "FAIL -> " + "; ".join(problems))
    return not problems


if __name__ == "__main__":
    results = [run(s) for s in SCENARIOS]
    print(f"\n{sum(results)}/{len(results)} scenarios passed")
    sys.exit(0 if all(results) else 1)