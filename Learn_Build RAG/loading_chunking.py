from pypdf import PdfReader

reader = PdfReader("handbook1.pdf")

pages = []

for i, page in enumerate(reader.pages):
        pages.append({
        "text": page.extract_text(),
        "metadata": {"source": "handbook1.pdf", "page": i + 1}
    })

# print(pages)
print("Total pages:", len(pages))
# print(pages[0]["metadata"])
print(pages[0])

# print(pages[0]["text"][:500])    # first 500 characters of page 1

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = []

for page in pages:
            for piece in splitter.split_text(page["text"]):
                            chunks.append({"text": piece, "metadata": page["metadata"]})

print(len(chunks), "chunks")
print(chunks[0])
print(chunks[1])


# print("Pages with text:", len(pages))
# print("Total chunks:", len(chunks))

# ---- Step 3: inspect 5 chunks ----
# for n, chunk in enumerate(chunks[:5], start=1):
#     print(f"\n===== CHUNK {n} | {chunk['metadata']} | {len(chunk['text'])} chars =====")
#     print(chunk["text"])

# import random

# for chunk in random.sample(chunks, 5):
#     print(f"\n===== {chunk['metadata']} | {len(chunk['text'])} chars =====")
#     print(chunk["text"])