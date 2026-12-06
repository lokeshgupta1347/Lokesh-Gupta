import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./my_db")

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="handbook",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# ---- Indexing: add chunks ----
collection.add(
    ids=["c1", "c2", "c3"],
    documents=[
        "Employees get 24 days of paid leave per year.",
        "The office is open from 9 AM to 6 PM.",
        "Laptops are replaced every 3 years.",
    ],
    metadatas=[
        {"source": "handbook.pdf", "page": 3},
        {"source": "handbook.pdf", "page": 1},
        {"source": "it_policy.pdf", "page": 7},
    ],
)

# ---- Querying ----
results = collection.query(
    query_texts=["How many vacation days do I get?"],
    n_results=2,
)

# results = collection.query(
#     query_texts=["How many vacation days do I get?"],
#     n_results=2,
#     where={"source": "handbook.pdf"},
# )

print(results["documents"][0])
print(results["metadatas"][0])
print(results["distances"][0])

# print(results)