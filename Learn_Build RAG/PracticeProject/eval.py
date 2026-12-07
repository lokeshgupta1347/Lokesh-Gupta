# eval.py
import json
import time
import app          # your app.py (loads the DB, retriever, and LLM client)

REFUSAL_PHRASES = ["couldn't find relevant", "don't know based on", "do not know based on"]


def load_set(path="eval_set.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- Retrieval evaluation ----------
def eval_retrieval(items, use_hybrid):
    app.USE_HYBRID = use_hybrid            # switch retrieval mode
    hits, rr_total, n = 0, 0.0, 0
    failures = []

    for it in items:
        if not it["answerable"]:
            continue
        n += 1
        chunks, _ = app.retrieve(it["question"])

        rank = None
        for i, c in enumerate(chunks, start=1):
            if it["must_contain"].lower() in c["text"].lower():
                rank = i
                break

        if rank:
            hits += 1
            rr_total += 1 / rank
        else:
            failures.append(it["question"])

    return {
        "hit_rate": hits / n if n else 0,
        "mrr": rr_total / n if n else 0,
        "failures": failures,
        "n": n,
    }


# ---------- Generation evaluation ----------
def judge(question, answer, chunks, reference):
    """Ask the LLM to grade one answer. Returns {'faithful': 0/1, 'correct': 0/1}."""
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"""You are grading a question-answering system. Be strict.

Question: {question}

Retrieved context:
{context}

Reference answer (ground truth): {reference}

System answer: {answer}

Grade two things:
1. faithful: 1 if every claim in the system answer is supported by the retrieved context, else 0.
2. correct: 1 if the system answer agrees with the reference answer, else 0.

Reply with ONLY JSON, like: {{"faithful": 1, "correct": 0}}"""

    raw = app.generate(prompt, max_tokens=1500)
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        return {"faithful": int(data["faithful"]), "correct": int(data["correct"])}
    except Exception:
        return None            # judge reply could not be parsed


def eval_generation(items, use_hybrid, pause=2.0):
    app.USE_HYBRID = use_hybrid
    faithful = correct = judged = 0
    refused_ok = refused_total = 0           # unanswerable questions correctly refused
    over_refused = answerable_total = 0      # answerable questions wrongly refused

    for it in items:
        answer, chunks, _ = app.ask(it["question"])       # no history, so no rewriting
        refused = any(p in answer.lower() for p in REFUSAL_PHRASES)

        if not it["answerable"]:
            refused_total += 1
            refused_ok += refused
        else:
            answerable_total += 1
            over_refused += refused
            if not refused:
                g = judge(it["question"], answer, chunks, it["reference"])
                if g:
                    judged += 1
                    faithful += g["faithful"]
                    correct += g["correct"]
                time.sleep(pause)             # be gentle with free-tier rate limits

    return {
        "faithfulness": faithful / judged if judged else 0,
        "correctness": correct / judged if judged else 0,
        "refusal_accuracy": refused_ok / refused_total if refused_total else None,
        "over_refusal_rate": over_refused / answerable_total if answerable_total else 0,
    }


# ---------- Run and compare ----------
if __name__ == "__main__":
    items = load_set()
    print(f"Loaded {len(items)} questions\n")

    for use_hybrid in (False, True):
        label = "hybrid + rerank" if use_hybrid else "vector only"
        print("=" * 50)
        print("Config:", label)

        r = eval_retrieval(items, use_hybrid)
        print(f"  Retrieval  hit_rate@{app.TOP_K}: {r['hit_rate']:.2f}   MRR: {r['mrr']:.2f}   (n={r['n']})")
        for q in r["failures"]:
            print("    MISSED:", q)

        g = eval_generation(items, use_hybrid)
        print(f"  Generation faithfulness: {g['faithfulness']:.2f}   correctness: {g['correctness']:.2f}")
        ra = g["refusal_accuracy"]
        print(f"  Refusal accuracy (unanswerable): {ra if ra is None else round(ra, 2)}   "
              f"over-refusal (answerable): {g['over_refusal_rate']:.2f}")