# app.py for normal rag full pipeline system 

import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()   # reads GROQ_API_KEY from the .env file

DB_PATH="./rag_db"
TOP_K=4
MAX_DISTANCE=0.6     # cosine distance; above this = "not relevant" (tune it!)


llm = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

# --- Connect to existing DB (same embedding model as ingest.py!) ---
embed_fn=embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection=chromadb.PersistentClient(path=DB_PATH).get_collection(
    name="docs",embedding_function=embed_fn
)



# --- 1. Retrieve ---
def retrieve(question,k=TOP_K):
    res=collection.query(query_texts=[question],n_results=k)

    return [
        {"text":doc,"source":meta["source"],"page":meta["page"],"distance":dist}
        for doc,meta,dist in zip(
            res["documents"][0],res["metadatas"][0],res["distances"][0]
        )
    ]

# --- 2. Build prompt ---

def build_prompt(question,chunks):
    context="\n\n".join(
        f"[{i+1}] (source:{c['source']},page {c['page']})\n{c['text']}"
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


# --- 3. Generate ---
def generate(prompt):
    response = llm.chat.completions.create(
        model=MODEL,
        max_tokens=1500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or "(The model returned an empty answer.)"

# --- Full pipeline ---
def ask(question):
    chunks=retrieve(question)

    # Guard: nothing relevant found, so don't even call the LLM
    if not chunks or chunks[0]["distance"]>MAX_DISTANCE:
        return "I couldn't find relevant information in the documents.",chunks

    answer=generate(build_prompt(question,chunks))
    return answer,chunks


if __name__ == "__main__":
    print("RAG chat ready. Type 'quit' to exit.\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer, chunks = ask(q)
        print("\nAnswer:", answer)
        print("\nSources:")
        for i, c in enumerate(chunks, start=1):
            print(f"  [{i}] {c['source']} p.{c['page']} (distance {c['distance']:.2f})")
        print()