from app.retriever import get_vector_store, get_hybrid_retriever

query = "What is the candidate's full name?"

store = get_vector_store()
hybrid = get_hybrid_retriever()

vector_docs = store.similarity_search(query, k=20)

print("\n=== VECTOR RESULTS ===")

for i, doc in enumerate(vector_docs, 1):
    print(i, doc.metadata, repr(doc.page_content[:150]))

print("\n=== BM25 RESULTS ===")

bm25_docs = hybrid.retrievers[1].invoke(query)

for i, doc in enumerate(bm25_docs, 1):
    print(i, doc.metadata, repr(doc.page_content[:150]))

print("\n=== HYBRID RESULTS ===")

hybrid_docs = hybrid.invoke(query)

for i, doc in enumerate(hybrid_docs[:10], 1):
    print(i, doc.metadata, repr(doc.page_content[:150]))