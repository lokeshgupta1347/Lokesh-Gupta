"""
Restaurant order-management agent built with LangGraph.

Graph:
    START -> greet -> intake -> order_confirm -> cook -> serve -> end_success -> END
                         ^  |         |  |         ^  |      |
                         |  v         |  v         +--+      +--> cook (serve failed, retry)
                         +--+---------+  end_failed -> END

Install:  pip install langgraph langchain langchain-anthropic pydantic
Run:      ANTHROPIC_API_KEY=... python restaurant_agent.py
          (any provider works: set LLM_MODEL="openai:gpt-4o-mini" etc.)
"""
import difflib
import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Annotated, Callable, Literal, Optional, TypedDict
from dotenv import load_dotenv




from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel


load_dotenv()


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MENU = {"pizza": 5, "burger": 10, "pasta": 3, "sandwich": 0}  # dish -> units in stock

ORDER_RETRIES = 3
COOK_RETRIES = 2
SERVE_RETRIES = 2
COOK_SUCCESS_PROB = 0.6   # 40% chance of failure
SERVE_SUCCESS_PROB = 0.6  # not specified in the brief; same as cook

# Status values written to state["status"]
PENDING = "PENDING"
CONFIRMED = "CONFIRMED"            # fully available
PARTIAL = "PARTIAL"                # stock < requested
NOT_AVAILABLE = "NOT_AVAILABLE"    # not on menu, or 0 in stock
COOK_RETRY = "COOK_RETRY"          # cook failed, retry granted
COOK_FAILED = "COOK_FAILED"        # cook failed, no retries left
READY = "READY"                    # cooked
SERVE_RETRY = "SERVE_RETRY"        # serve failed, re-cook granted
SERVE_FAILED = "SERVE_FAILED"      # serve failed, cannot retry
COMPLETE = "COMPLETE"
FAILED = "FAILED"

# Failure reasons
ORDER_EXHAUSTED = "ORDER_RETRIES_EXHAUSTED"
COOK_EXHAUSTED = "COOK_RETRIES_EXHAUSTED"
SERVE_EXHAUSTED = "SERVE_RETRIES_EXHAUSTED"
REASON_TEXT = {
    ORDER_EXHAUSTED: "we couldn't settle on an order that matches what we have in stock",
    COOK_EXHAUSTED: "our kitchen wasn't able to prepare your dish",
    SERVE_EXHAUSTED: "we weren't able to deliver your dish to you",
}


# --------------------------------------------------------------------------- #
# LangGraph state
# --------------------------------------------------------------------------- #
class OrderState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # user + LLM messages
    dish_name: Optional[str]
    required_qty: int
    available_qty: int          # written by order_confirm (0 if dish not on menu)
    status: str
    order_retries: int          # attempts left for the ordering phase
    cook_retries: int           # retries left for cooking
    serve_retries: int          # retries left for serving
    intent: str                 # last parsed user intent (used for routing)
    final_result: Optional[str]     # "COMPLETED" / "FAILED"
    failure_reason: Optional[str]


def initial_state() -> OrderState:
    return {
        "messages": [],
        "dish_name": None,
        "required_qty": 0,
        "available_qty": 0,
        "status": PENDING,
        "order_retries": ORDER_RETRIES,
        "cook_retries": COOK_RETRIES,
        "serve_retries": SERVE_RETRIES,
        "intent": "",
        "final_result": None,
        "failure_reason": None,
    }


# --------------------------------------------------------------------------- #
# LLM layer: (1) parse the user's message, (2) write user-facing messages
# --------------------------------------------------------------------------- #
class ParsedTurn(BaseModel):
    intent: Literal["order", "accept_partial", "decline", "unrelated"]
    dish_name: Optional[str] = None
    quantity: Optional[int] = None


# kind -> (instruction for the LLM, fallback template used by offline/fake LLMs)
SITUATIONS = {
    "greeting": (
        "Greet the customer, say you are a restaurant ordering assistant, and ask which dish "
        "and how many they would like.",
        "Welcome! What would you like to order, and how many?",
    ),
    "unrelated": (
        "The customer said something unrelated to food ordering. Politely say you are an AI agent "
        "for restaurant food ordering and not a general-purpose assistant, and do not answer their "
        "question. If attempts_left > 0, invite them to place an order.",
        "I'm an AI agent for restaurant food ordering, not a general-purpose assistant, "
        "so I can't help with that.{invite}",
    ),
    "incomplete": (
        "The customer's message did not clearly contain both a dish and a quantity. Ask for both.",
        "I need both a dish and a quantity, for example '2 burgers'. What would you like?",
    ),
    "decline": (
        "The customer turned down the offer. Ask what they would like to order instead.",
        "No problem. What would you like to order instead?",
    ),
    "partial": (
        "Only available_qty of the dish are in stock but the customer asked for required_qty. "
        "Offer two options: go ahead with the available quantity, or place a new order. "
        "Mention how many attempts are left (order_retries).",
        "Sorry, we only have {available_qty} {dish} (you asked for {required_qty}). Would you like "
        "to go ahead with {available_qty}, or place a new order? ({order_retries} attempt(s) left)",
    ),
    "partial_last_chance": (
        "Only available_qty of the dish are in stock but the customer asked for required_qty. "
        "This is the customer's final attempt: they can only accept the available quantity or the "
        "order will be cancelled. No new orders are possible.",
        "Sorry, we only have {available_qty} {dish} (you asked for {required_qty}). This is your "
        "last attempt: would you like to go ahead with {available_qty}, or should we cancel?",
    ),
    "not_available": (
        "The dish is not available at all. Apologise briefly and ask for a different dish. "
        "Mention how many attempts are left (order_retries).",
        "Sorry, {dish} isn't available right now. Would you like to order something else? "
        "({order_retries} attempt(s) left)",
    ),
    "confirmed": (
        "Tell the customer their order of required_qty x dish is confirmed and going to the kitchen.",
        "Great, {required_qty} x {dish} is confirmed. Sending it to the kitchen!",
    ),
    "complete": (
        "Tell the customer their order of required_qty x dish is complete and wish them well.",
        "Your order of {required_qty} x {dish} is complete. Enjoy your meal!",
    ),
    "apology": (
        "Apologise sincerely: the order could not be completed because of reason_text. "
        "Keep it short and kind.",
        "I'm very sorry. Your order could not be completed because {reason_text}.",
    ),
}


class LangChainLLM:
    """Real LLM backend (any LangChain chat model)."""

    PERSONA = (
        "You are a friendly AI agent for a restaurant's food-ordering system. You only handle "
        "food orders; you are not a general-purpose assistant."
    )

    def __init__(self, model: Optional[str] = None):
        from langchain.chat_models import init_chat_model

        name = model or os.getenv("LLM_MODEL","openai/gpt-oss-20b")
        self.model = init_chat_model(
    name,
    model_provider="groq",
    temperature=0
)
        self.parser = self.model.with_structured_output(ParsedTurn)

    def parse(self, user_text: str, pending_offer: Optional[str]) -> ParsedTurn:
        system = (
            f"{self.PERSONA}\nClassify the customer's message.\n"
            "- order: they name a dish and a quantity. Extract dish_name (singular, lowercase) and quantity.\n"
            "- accept_partial: they agree to the pending partial offer (only valid if one is pending).\n"
            "- decline: they refuse the pending offer without naming a new dish.\n"
            "- unrelated: anything not about ordering food.\n"
            f"Pending partial offer: {pending_offer or 'none'}"
        )
        return self.parser.invoke([SystemMessage(content=system), HumanMessage(content=user_text)])

    def say(self, kind: str, facts: dict) -> str:
        instruction = SITUATIONS[kind][0]
        prompt = (
            f"{instruction}\n\nFacts (JSON): {json.dumps(facts, default=str)}\n"
            "Reply with only the message for the customer, 1-3 sentences."
        )
        out = self.model.invoke([SystemMessage(content=self.PERSONA), HumanMessage(content=prompt)])
        content = out.content
        if isinstance(content, list):
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return str(content).strip()


# --------------------------------------------------------------------------- #
# Runtime: everything with side effects is injectable so tests are deterministic
# --------------------------------------------------------------------------- #
@dataclass
class Runtime:
    llm: object
    get_input: Callable[[str], str] = input
    output: Callable[[str], None] = print
    cook_roll: Callable[[], bool] = lambda: random.random() < COOK_SUCCESS_PROB
    serve_roll: Callable[[], bool] = lambda: random.random() < SERVE_SUCCESS_PROB
    menu: dict = field(default_factory=lambda: dict(MENU))


def match_dish(name: Optional[str], menu: dict) -> Optional[str]:
    """Map what the user typed (e.g. 'pizzas') to a menu item, or None."""
    if not name:
        return None
    n = re.sub(r"\s+", " ", name.strip().lower())
    hit = difflib.get_close_matches(n, list(menu), n=1, cutoff=0.8)
    return hit[0] if hit else None


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
def build_graph(rt: Runtime):
    def say(kind: str, state: OrderState, **extra) -> AIMessage:
        facts = {
            "dish": state.get("dish_name"),
            "required_qty": state.get("required_qty"),
            "available_qty": state.get("available_qty"),
            "order_retries": state.get("order_retries"),
            "attempts_left": state.get("order_retries"),
            **extra,
        }
        text = rt.llm.say(kind, facts)
        rt.output(f"AI : {text}")
        return AIMessage(content=text)

    # ---- nodes ----------------------------------------------------------- #
    def greet(state: OrderState):
        return {"messages": [say("greeting", state)]}

    def intake(state: OrderState):
        """Read the user's message; the LLM extracts dish/quantity or classifies it."""
        text = rt.get_input("You: ")
        partial_pending = state["status"] == PARTIAL
        offer = (
            f"{state['available_qty']} x {state['dish_name']} (they asked for {state['required_qty']})"
            if partial_pending else None
        )
        parsed = rt.llm.parse(text, offer)

        intent = parsed.intent
        if intent == "accept_partial" and not partial_pending:
            intent = "incomplete"
        if intent == "order" and not (parsed.dish_name and parsed.quantity and parsed.quantity > 0):
            intent = "incomplete"

        msgs: list = [HumanMessage(content=text)]
        upd: dict = {"intent": intent}
        retries = state["order_retries"]

        if intent == "accept_partial":
            upd.update(required_qty=state["available_qty"], status=CONFIRMED)
            msgs.append(say("confirmed", state, required_qty=state["available_qty"]))
            upd["messages"] = msgs
            return upd

        if intent == "order":
            upd.update(dish_name=parsed.dish_name.strip().lower(), required_qty=parsed.quantity)
        elif intent in ("unrelated", "incomplete"):
            retries = max(0, retries - 1)           # a wasted attempt
            upd["order_retries"] = retries
            if intent == "unrelated":
                invite = " What would you like to order?" if retries > 0 else ""
                msgs.append(say("unrelated", state, order_retries=retries, attempts_left=retries, invite=invite))
            elif retries > 0:
                msgs.append(say("incomplete", state, order_retries=retries))
        elif intent == "decline" and retries > 0:
            msgs.append(say("decline", state))

        if retries <= 0:
            upd["failure_reason"] = ORDER_EXHAUSTED
        upd["messages"] = msgs
        return upd

    def order_confirm(state: OrderState):
        """Check the menu and write available_qty + status."""
        canon = match_dish(state["dish_name"], rt.menu)
        avail = rt.menu.get(canon, 0) if canon else 0
        dish = canon or state["dish_name"]
        req = state["required_qty"]
        upd: dict = {"dish_name": dish, "available_qty": avail}

        if avail >= req and avail > 0:
            upd["status"] = CONFIRMED
            upd["messages"] = [say("confirmed", {**state, "dish_name": dish})]
            return upd

        retries = state["order_retries"] - 1        # partial / not available = failed attempt
        upd["order_retries"] = retries
        view = {**state, "dish_name": dish, "available_qty": avail, "order_retries": retries}
        if avail == 0:
            upd["status"] = NOT_AVAILABLE
            if retries > 0:
                upd["messages"] = [say("not_available", view)]
            else:
                upd["failure_reason"] = ORDER_EXHAUSTED
        else:
            upd["status"] = PARTIAL
            upd["messages"] = [say("partial" if retries > 0 else "partial_last_chance", view)]
        return upd

    def cook(state: OrderState):
        if rt.cook_roll():
            rt.output("[cook ] success -> READY")
            return {"status": READY}
        if state["cook_retries"] > 0:
            left = state["cook_retries"] - 1
            rt.output(f"[cook ] FAILED, retrying ({left} retries left after this one)")
            return {"status": COOK_RETRY, "cook_retries": left}
        rt.output("[cook ] FAILED, no retries left")
        return {"status": COOK_FAILED, "failure_reason": COOK_EXHAUSTED}

    def serve(state: OrderState):
        if rt.serve_roll():
            rt.output("[serve] success -> COMPLETE")
            return {"status": COMPLETE}
        # Serve failed: need a serve retry AND a cook retry (dish is re-cooked first).
        if state["serve_retries"] > 0 and state["cook_retries"] > 0:
            s_left, c_left = state["serve_retries"] - 1, state["cook_retries"] - 1
            rt.output(f"[serve] FAILED, re-cooking (serve retries left: {s_left}, cook retries left: {c_left})")
            return {"status": SERVE_RETRY, "serve_retries": s_left, "cook_retries": c_left}
        reason = COOK_EXHAUSTED if state["cook_retries"] <= 0 else SERVE_EXHAUSTED
        rt.output(f"[serve] FAILED, cannot retry ({reason})")
        return {"status": SERVE_FAILED, "failure_reason": reason}

    def end_success(state: OrderState):
        return {"final_result": "COMPLETED", "messages": [say("complete", state)]}

    def end_failed(state: OrderState):
        reason = state.get("failure_reason") or ORDER_EXHAUSTED
        msg = say("apology", state, reason=reason, reason_text=REASON_TEXT[reason])
        return {"status": FAILED, "final_result": "FAILED", "failure_reason": reason, "messages": [msg]}

    # ---- routers (read state only) --------------------------------------- #
    def route_after_intake(state: OrderState):
        if state["intent"] == "accept_partial":
            return "cook"
        if state["order_retries"] <= 0:
            return "end_failed"
        if state["intent"] == "order":
            return "order_confirm"
        return "intake"

    def route_after_confirm(state: OrderState):
        if state["status"] == CONFIRMED:
            return "cook"
        if state["status"] == NOT_AVAILABLE and state["order_retries"] <= 0:
            return "end_failed"
        return "intake"  # PARTIAL (incl. last chance) or NOT_AVAILABLE with attempts left

    def route_after_cook(state: OrderState):
        return {READY: "serve", COOK_RETRY: "cook"}.get(state["status"], "end_failed")

    def route_after_serve(state: OrderState):
        return {COMPLETE: "end_success", SERVE_RETRY: "cook"}.get(state["status"], "end_failed")

    g = StateGraph(OrderState)
    for name, fn in [("greet", greet), ("intake", intake), ("order_confirm", order_confirm),
                     ("cook", cook), ("serve", serve), ("end_success", end_success),
                     ("end_failed", end_failed)]:
        g.add_node(name, fn)

    g.add_edge(START, "greet")
    g.add_edge("greet", "intake")
    g.add_conditional_edges("intake", route_after_intake,
                            ["cook", "order_confirm", "intake", "end_failed"])
    g.add_conditional_edges("order_confirm", route_after_confirm, ["cook", "intake", "end_failed"])
    g.add_conditional_edges("cook", route_after_cook, ["serve", "cook", "end_failed"])
    g.add_conditional_edges("serve", route_after_serve, ["end_success", "cook", "end_failed"])
    g.add_edge("end_success", END)
    g.add_edge("end_failed", END)
    return g.compile()


def run_order(rt: Runtime) -> OrderState:
    return build_graph(rt).invoke(initial_state(), config={"recursion_limit": 60})


if __name__ == "__main__":
    final = run_order(Runtime(llm=LangChainLLM()))
    print("\n=== FINAL STATE ===")
    for k in ("final_result", "failure_reason", "status", "dish_name", "required_qty",
              "available_qty", "order_retries", "cook_retries", "serve_retries"):
        print(f"{k:15}: {final[k]}")