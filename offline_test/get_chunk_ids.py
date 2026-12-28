
from langchain_chroma import Chroma
from app.config import VECTOR_DB_PATH, COLLECTION_NAME

# Connect directly to existing Chroma DB
# No embedding model required for reading stored data
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(VECTOR_DB_PATH),
    embedding_function=None
)

# Fetch existing chunks
data = vector_store.get(
    include=["documents", "metadatas"]
)

print(f"Total chunks: {len(data['ids'])}")

print("\nevaluation_data = [")

for chunk_id, content, metadata in zip(
    data["ids"],
    data["documents"],
    data["metadatas"]
):
    print("    {")
    print('        "query": "ADD YOUR QUESTION HERE",')
    print('        "relevant_chunk_ids": [')
    print(f'            "{chunk_id}"')
    print("        ]")
    print("    },")

    print(f"    # Content: {content[:150]!r}")
    
print("]")
