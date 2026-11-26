from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cafeteria serves lunch from 12 to 2 PM.",
    "Remote work is allowed two days per week.",
    "Health insurance covers dental and eye care.",
]

question = "What time can I eat lunch?"

doc_vectors = model.encode(sentences)

q_vector = model.encode(question)

def cosine(a,b):
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))

for s, v in zip(sentences, doc_vectors):
        print(round(cosine(q_vector, v), 3), "|", s)


# questions = [
#     "Can I work from home?",
#     "What time can I eat lunch?",
#     "What is the capital of France?",
# ]

# for question in questions:
#     q_vector = model.encode(question)
#     print("\nQuestion:", question)
#     scores = [(cosine(q_vector, v), s) for s, v in zip(sentences, doc_vectors)]
#     for score, s in sorted(scores, reverse=True):   # highest first
#         print(f"  {score:.3f} | {s}")