from functools import lru_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from app.config import VECTOR_DB_PATH, COLLECTION_NAME, CHAT_MODEL, EMBEDDING_MODEL

@lru_cache(maxsize=1)
def get_vector_store():
    """Load the vector store from the specified directory."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH)
    )
    return vector_store 

@lru_cache(maxsize=1)
def get_hybrid_retriever(): #Hybrid retrieval using BM25 and vector store
    """Create hybrid retriever using BM25 + Vector Search."""
    vector_store = get_vector_store()
    #Vector search
    vector_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
    #Load stored chunks for BM25 retrieval
    stored_chunks = vector_store.get(include=["metadatas", "documents"])

    documents = [
        Document(
            page_content=text,
            metadata={**(metadata or {}), "chunk_id": chunk_id}
        )
        for chunk_id, text, metadata in zip(
            stored_chunks["ids"],
            stored_chunks["documents"],
            stored_chunks["metadatas"]
        )
        ]        
    if not documents:
        raise ValueError("No documents found in the vector store.")
    # BM25 retrieval
    bm25_retriever = BM25Retriever.from_documents(documents=documents)
    bm25_retriever.k = 20

    #combine using RRF
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
        search_type="reciprocal_rank_fusion",
        search_kwargs={"k": 20}
        )

    return hybrid_retriever

# Load Cross Encoder only once
@lru_cache(maxsize=1)
def get_reranker():

    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

def retrieve_documents(query, k=20):
    """Retrieve relevant chunks using Hybrid Search + RRF."""

    retriever = get_hybrid_retriever()

    documents = retriever.invoke(query)

    if not documents:
        return []

    # Step 2: Cross Encoder scoring
    reranker = get_reranker()

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    # Step 3: Attach relevance scores
    ranked_documents = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Step 4: Return final top K
    final_documents = []

    for doc, score in ranked_documents[:k]:

        doc.metadata["rerank_score"] = float(score)

        final_documents.append(doc)

    return final_documents
