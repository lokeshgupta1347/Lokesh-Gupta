from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb 
from chromadb.utils import embedding_functions

DOCS_DIR=Path("docs")
DB_PATH="./rag_db"

# --- Setup: vector DB + embedding model ---
client=chromadb.PersistentClient(path=DB_PATH)
embed_fn=embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection=client.get_or_create_collection(
    name="docs",
    embedding_function=embed_fn,
    metadata={"hnsw:space" : "cosine"},
)

splitter=RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n","\n",". "," ",""],
)

def ingest_pdf(path:Path):
    # Remove old chunks of this file so re-running never creates duplicates
    collection.delete(where={"source":path.name})

    reader=PdfReader(path)
    ids, texts,metas=[],[],[]

    for page_num,page in enumerate(reader.pages,start=1):
        text=(page.extract_text() or "").strip()
        if not text:
            continue       # skip empty or scanned pages

        for i, piece in enumerate(splitter.split_text(text)):
            ids.append(f"{path.name}_p{page_num}_c{i}")
            texts.append(piece)
            metas.append({"source":path.name,"page":page_num})

        if texts:
            collection.add(ids=ids,documents=texts,metadatas=metas)
        print(f"{path.name}:{len(texts)} chunks indexed")

if __name__=="__main__":
    pdfs=list(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in /docs")
    for pdf in pdfs:
        ingest_pdf(pdf)
    print("Total chunks in DB:", collection.count())