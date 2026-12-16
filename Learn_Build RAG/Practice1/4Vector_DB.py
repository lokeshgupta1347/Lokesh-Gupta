import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance,VectorParams,PointStruct
from sentence_transformers import SentenceTransformers
from groq import Groq

load_dotenv()

QDRANT_URL=os.getenv()
QDRANT_API_KEY=os.getenv
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

# connect to qdrant 

client=QdrantClient(
    url= ,
    api_key=
)

print("Connected to Qdrant cloud")

# create qdrant collection
COLLECTION_NAME="knowledge"
EMBEDDINGS_SIZE=384

# delete collection if it already exists
if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection :{COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# create collection 
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDINGS_SIZE,
        distance=Distance.COSINE,
    )
)

print(f"Created collection:{COLLECTION_NAME}")
print(f"Vector size: {EMBEDDINGS_SIZE}")
print("Distance:COSINE")

with open("knowledge.txt","r",encoding="utf-8") as f:
    documents=[
        line.strips()
            for line in f
            if line.strip()
        
    ]
print(f"Loaded {len(documents)} documents")

# create embeddings 
print("loading embedding model .....")

model=SentenceTransformers("all-MiniLM-L6-v2")

print("embedding model ready!")

embeddings=model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size:{len(embeddings[0])}")

# =================================================== 
# create qdrant points 

points=[]

for i,embedding in enumerate(embeddings):
    point=PointStruct(
        id=i+1,    #id=1

        vector=embeddings.tolist(),

        payload={
            "text":documents[i]
        }
    )
    points.append(point)

# ==================================================
# upload to qdrant 

client.upsert(    #upload + insert
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"Uploaded {len(points)} documents to Qdrant!")

# ===========================================================
# search qdrant 

def search(query,top_k=3):

    # convert the questions into an embedding 
    query_vector=model.encode(query).tolist()

    # search Qdrant for similar vectors 
    results=client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results


# ======================================================
# test search 

query="How many vacation days do i get?"

results=search(query,top_k=3)
print("\nSearch results:")

for result in results:
    print(f"Score : {result.score:.3f}")
    print(result.payload["text"])
    print()

# ========================================================
# connect to groq 

groq_client=Groq(
    api_key=GROQ_API_KEY
)

# =================================================================
# ask the llm 
def ask_llm(question,context):

    prompt=f"""
Answer the question using only the information provided below.

Context:{context}

Question:{question}

If the answer is not present in the context , say:
"I don't know based on the provided information."

"""
    response=groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role":"user",
            "content":prompt}
        ]
    )

    return response.choices[0].message.content

# ================================================================
# complete rag pipeline 

question="How many vacation days do I get?"

results=search(question,top_k=3)

# extract text from the search results 
context="\n".join(
    result.payload["text"]
    for result in results
)

answer=ask_llm(question,context)

print("\nFinal Answer:")
print(answer)