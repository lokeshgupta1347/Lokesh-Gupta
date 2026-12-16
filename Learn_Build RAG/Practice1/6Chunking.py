from langchain_text_splitters import (CharacterTextSplitter,RecursiveCharacterTextSplitter)

text="""Artificial Intelligence (AI) is a branch of computer science that focuses on creating machines capable of performing tasks that typically require human intelligence. These tasks include problem-solving, decision-making, language understanding, image recognition, and learning from experience. AI systems use algorithms and mathematical models to analyze data, identify patterns, and generate predictions. Artificial Intelligence is widely used in healthcare, education, banking, transportation, e-commerce, and cybersecurity."""

# fixed size chunking

fixed=CharacterTextSplitter(
    separator="",
    chunk_size=100,
    chunk_overlap=0
)

print("\n==============fixed size=========")

for i,chunk in enumerate(fixed.split_text(text),1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("==================")

# paragraph chunking
paragraph=CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=0
)

print("\n===============paragraph==============")

for i,chunk in enumerate(paragraph.split_text(text),1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("-----------------------")

# recursive chunking

recursive=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

print("\n====================recursive===============")

for i , chunk in enumerate(recursive.split_text(text),1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("----------------------------")