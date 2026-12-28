from langchain_core.tools import tool

from app.retriever import retrieve_documents

@tool
def retrieve_tool(query: str, k: int = 5):
    """Retrieve documents from the vector store based on the query."""
    documents = retrieve_documents(query, k=k)
    results = []
    for doc in documents:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        results.append(f"Source: {source}\nPage: {page}\nContent: {doc.page_content[:200]}...")
    return "\n---\n".join(results)
