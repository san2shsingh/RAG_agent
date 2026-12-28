import hashlib

import re

from pypdf import PdfReader
from langchain_core.documents import Document
#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import DOC_FILE_PATH, VECTOR_DB_PATH, COLLECTION_NAME, CHAT_MODEL, EMBEDDING_MODEL

def load_pdf():
    """Load a PDF file and return its text content."""
    docmuents = []
    for pdf_path in sorted(DOC_FILE_PATH.glob("*.pdf")):
        print(f"Loading PDF: {pdf_path.name}")
        reader = PdfReader(str(pdf_path))
        text = ""
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue  # Skip empty pages
            print(f"Extracted text from page {page_number} of {pdf_path.name}") 
            docmuents.append(
                Document(
                    page_content=text, 
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                        }
                    )
                )
    return docmuents

def split_documents(documents):
    """Split documents by headings, subheadings and clauses."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    heading_pattern = re.compile(
        r"^(?:"
        r"#{1,3}\s+.+|"             # Markdown headings
        r"\d+(?:\.\d+)+[.)]?\s+.+|" # Clauses: 1.1, 1.2.1
        r"[A-Z][A-Z\s/&-]{3,}"     # Uppercase headings
        r")$"
    )

    sections = []

    for doc in documents:

        current_heading = "General"
        current_lines = []

        def save_section():
            if not current_lines:
                return

            content = "\n".join(current_lines).strip()

            if content:
                sections.append(
                    Document(
                        page_content=(
                            f"Section: {current_heading}\n"
                            f"{content}"
                        ),
                        metadata={
                            **doc.metadata,
                            "section": current_heading
                        }
                    )
                )

        for line in doc.page_content.splitlines():

            line = line.strip()

            if not line:
                continue

            if heading_pattern.fullmatch(line):

                save_section()

                current_heading = line
                current_lines = []

            else:
                current_lines.append(line)

        save_section()

    # Split large sections into manageable chunks
    return splitter.split_documents(sections)


def injest_documents():
    documents = load_pdf()
    if not documents:
        print("No PDF documents found in the specified directory.")
        return
    
    chunks = split_documents(documents)
    """Ingest documents into the vector database."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma(
        collection_name= COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH)
    )
    # Delete the existing collection, then reconnect to a fresh one.
    vector_store.delete_collection()
    vector_store = Chroma(
        collection_name= COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH)
    )
    unique_chunks ={} #stable hash ids to prevent duplicates on re-ingestion.
    for chunk in chunks:
        content = f"{chunk.metadata['source']}|{chunk.metadata['page']}|{chunk.page_content}"
        chunk_id = hashlib.sha256(content.encode('utf-8')).hexdigest()
        chunk.metadata["chunk_id"] = chunk_id
        unique_chunks[chunk_id] = chunk
    ids = list(unique_chunks.keys())
    docs = list(unique_chunks.values())
    for i in range(0, len(docs), 100):
        batch_docs = docs[i:i + 100]
        batch_ids = ids[i:i + 100]
        vector_store.add_documents(batch_docs, ids=batch_ids)
    print(f"Ingested {len(docs)} document chunks into the vector database.")

if __name__ == "__main__":
    injest_documents()