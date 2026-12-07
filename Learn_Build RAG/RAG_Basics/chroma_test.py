import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./my_db")

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="practice",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# Three topics: HR, Cooking, Space
data = [
    # (id, text, topic)
    ("h1", "Employees get 24 days of paid leave per year.", "hr"),
    ("h2", "Remote work is allowed two days per week.", "hr"),
    ("h3", "Health insurance covers dental and eye care.", "hr"),
    ("h4", "Salaries are paid on the last working day of the month.", "hr"),
    ("c1", "To make pasta, boil water and add a pinch of salt.", "cooking"),
    ("c2", "Bake the cake at 180 degrees Celsius for 35 minutes.", "cooking"),
    ("c3", "Fry the onions until golden brown before adding spices.", "cooking"),
    ("s1", "Mars is the fourth planet from the Sun.", "space"),
    ("s2", "A light year is the distance light travels in one year.", "space"),
    ("s3", "The Moon orbits the Earth roughly every 27 days.", "space"),
]

collection.upsert(
    ids=[d[0] for d in data],
    documents=[d[1] for d in data],
    metadatas=[{"topic": d[2]} for d in data],
)

def search(question, topic=None, k=3):
    kwargs = {"query_texts": [question], "n_results": k}
    if topic:
        kwargs["where"] = {"topic": topic}
    res = collection.query(**kwargs)

    label = f"(filter: {topic})" if topic else "(no filter)"
    print(f"\nQ: {question} {label}")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"  {dist:.3f} | {meta['topic']:8} | {doc}")

# ---- Experiments ----
search("Can I work from home?")
search("How long should I cook a cake?")
search("How far is Mars?")
search("Can I work from home?", topic="cooking")   # wrong filter on purpose
search("What is the capital of France?")            # unrelated