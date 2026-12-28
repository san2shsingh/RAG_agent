from app.retriever import retrieve_documents

query = "What is the candidate's full name?"

documents = retrieve_documents(query, k=5)

print(f"Retrieved {len(documents)} documents for the query: '{query}'")
for i, doc in enumerate(documents, start=1):
    print(f"\nDocument {i}:")
    print(f"source: {doc.metadata.get('source', 'N/A')}")
    print(f"Content: {doc.page_content[:50]}")
    print(f"Metadata: {doc.metadata}")

assert len(documents) > 0, "No documents retrieved for the query."
print("PASS: Offline retrieval test completed successfully.")