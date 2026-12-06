# app.py
import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()

# ================== SETTINGS ==================
DB_PATH = "./rag_db"
TOP_K = 4
MAX_DISTANCE = 0.6          # cosine distance; above this = "not relevant" (tune it!)
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

# ---- Part 7 switches: set to False to get your original Part 6 behavior ----
USE_HYBRID = True           # hybrid search + reranking (retrieval.py)
USE_REWRITE = True          # rewrite follow-up questions using chat history

# ================== DATABASE ==================
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"          # must match ingest.py
)
collection = chromadb.PersistentClient(path=DB_PATH).get_collection(
    name="docs", embedding_function=embed_fn
)

# ================== LLM CLIENT (Groq) ==================
llm = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

# ================== PART 7: load the hybrid retriever (only if enabled) ==================
retriever = None
if USE_HYBRID:
    from retrieval import HybridRetriever
    retriever = HybridRetriever(collection)     # slow setup, runs once at startup


# ================== 1. RETRIEVE ==================
def retrieve_basic(question, k=TOP_K):
    """Part 6 retrieval: vector search only."""
    res = collection.query(query_texts=[question], n_results=k)
    chunks = [
        {"text": doc, "source": meta["source"], "page": meta["page"], "distance": dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
    best_distance = chunks[0]["distance"] if chunks else 1.0
    return chunks, best_distance


def retrieve(question):
    """Picks basic or hybrid retrieval. Always returns (chunks, best_distance)."""
    if USE_HYBRID:
        return retriever.retrieve(question, candidates=20, top_n=TOP_K)
    return retrieve_basic(question)


# ================== 2. BUILD PROMPT ==================
def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i+1}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"""Answer the question using ONLY the context below.

Rules:
- If the answer is not in the context, say "I don't know based on the provided documents."
- Cite sources with their numbers, like [1] or [2].
- Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""


# ================== 3. GENERATE ==================
def generate(prompt, max_tokens=1500):
    response = llm.chat.completions.create(
        model=MODEL,
        max_tokens=max_tokens,     # high, because reasoning models spend tokens thinking
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


# ================== PART 7: QUERY REWRITING ==================
def rewrite_query(question, history):
    """history = list of (user_question, bot_answer). Turns follow-ups into standalone questions."""
    if not USE_REWRITE or not history:
        return question                      # nothing to resolve, no extra LLM call

    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    prompt = f"""Given the conversation and the follow-up question, rewrite the follow-up
as a single standalone question that can be understood without the conversation.
Return ONLY the rewritten question, nothing else.

Conversation:
{convo}

Follow-up question: {question}

Standalone question:"""
    return generate(prompt, max_tokens=300).strip() or question


# ================== FULL PIPELINE ==================
def ask(question, history=None):
    standalone = rewrite_query(question, history or [])     # Part 7
    chunks, best_distance = retrieve(standalone)

    # Guard: nothing relevant found, so don't even call the LLM
    if not chunks or best_distance > MAX_DISTANCE:
        return "I couldn't find relevant information in the documents.", chunks, standalone

    answer = generate(build_prompt(standalone, chunks))
    return answer, chunks, standalone


# ================== TERMINAL CHAT ==================
if __name__ == "__main__":
    mode = "hybrid + rerank" if USE_HYBRID else "vector only"
    print(f"RAG chat ready ({mode}). Type 'quit' to exit.\n")

    history = []
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue

        answer, chunks, standalone = ask(q, history)
        history.append((q, answer))

        if standalone != q:
            print(f"\n(searched for: {standalone})")
        print("\nAnswer:", answer)
        print("\nSources:")
        for i, c in enumerate(chunks, start=1):
            extra = f", rerank {c['rerank_score']:.2f}" if "rerank_score" in c else ""
            print(f"  [{i}] {c['source']} p.{c['page']} (distance {c['distance']:.2f}{extra})")
        print()