import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()   # reads GROQ_API_KEY from the .env file

# ---------- Database setup ----------
client_db = chromadb.PersistentClient(path="./my_db")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = client_db.get_or_create_collection(
    name="handbook",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

collection.upsert(          # upsert = safe to run many times
    ids=["c1", "c2", "c3", "c4", "c5"],
    documents=[
        "Employees get 24 days of paid leave per year.",
        "The office is open from 9 AM to 6 PM.",
        "Laptops are replaced every 3 years.",
        "Remote work is allowed two days per week.",
        "Unused leave can be carried over, up to 5 days, to the next year.",
    ],
    metadatas=[
        {"source": "handbook.pdf", "page": 3},
        {"source": "handbook.pdf", "page": 1},
        {"source": "it_policy.pdf", "page": 7},
        {"source": "handbook.pdf", "page": 5},
        {"source": "handbook.pdf", "page": 3},
    ],
)

# ---------- LLM setup (Groq) ----------
llm = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")   # if you get "model not found", copy a current name from console.groq.com


def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i+1}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"""You are a helpful assistant. Answer the question using ONLY the context below.

Rules:
- If the answer is not in the context, say "I don't know based on the provided documents."
- Cite sources using the numbers in brackets, like [1] or [2].
- Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""


def generate(prompt):
    response = llm.chat.completions.create(
        model=MODEL,
        max_tokens=500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def ask(question, k=4, debug=True):
    res = collection.query(query_texts=[question], n_results=k)
    chunks = [
        {"text": doc, "source": meta["source"], "page": meta["page"]}
        for doc, meta in zip(res["documents"][0], res["metadatas"][0])
    ]

    if debug:
        print("\nRetrieved:")
        for c, d in zip(chunks, res["distances"][0]):
            print(f"  {d:.3f} | {c['text']}")

    if res["distances"][0][0] > 0.6:
        return "I couldn't find relevant information in the documents."

    return generate(build_prompt(question, chunks))


# ---------- The three test questions ----------
tests = [
    "How many vacation days do I get?",                       # answerable
    "Can I carry over leave, and will I get paid for it?",    # partly answerable
    "What is the capital of France?",                         # unrelated
]

for q in tests:
    print("\n" + "=" * 60)
    print("Q:", q)
    print("A:", ask(q))