from app.retriever import get_vector_store

vector_store = get_vector_store()

count = vector_store._collection.count()

print(f"Number of documents in the vector store: {count}")
print(f"Collection name: {vector_store._collection.name}")
#print(f"Persist directory: {vector_store.persist_directory}")
print(f"Embedding model: {vector_store.embeddings.model_name}")  
print(f"Vector store type: {type(vector_store)}")
print(f"Total stored chunks: {count}")

assert count > 0, "No documents found in the vector store."

print("PASS: Offline ingestion test completed successfully.")