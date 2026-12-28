
# RAG Agent – Retrieval Augmented Generation

A Python-based Retrieval Augmented Generation (RAG) application designed to retrieve relevant information from custom documents and generate context-aware responses using Large Language Models (LLMs).

## Overview

This project implements a RAG pipeline that combines semantic search and keyword-based retrieval to improve document retrieval accuracy and response relevance.

It uses a hybrid retrieval approach with vector search and BM25, followed by Cross-Encoder reranking to prioritize the most relevant document chunks before generating responses.

## Key Features

- **Document Ingestion:** Load and process custom documents.
- **Text Chunking:** Split documents into smaller, meaningful chunks.
- **Embeddings:** Convert text into vector representations.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Hybrid Search:** Combine semantic vector search and BM25 keyword retrieval.
- **Cross-Encoder Reranking:** Reorder retrieved documents based on relevance.
- **LLM Integration:** Generate context-aware responses using an LLM.
- **Modular Architecture:** Separate ingestion, retrieval, and generation components.

## Architecture

```text
             User Query
                 |
                 v
          Query Processing
                 |
                 v
          Hybrid Retrieval
           /          \
          v            v
     Vector Search   BM25 Search
          \            /
           \          /
                 |
                 v
          Result Fusion
                 |
                 v
        Cross-Encoder Reranking
                 |
                 v
          Relevant Context
                 |
                 v
           LLM Generation
                 |
                 v
            Final Answer
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| LLM | Configurable LLM |
| Version Control | Git / GitHub |

## Project Structure

```text
RAG_Agent/
│
├── app/
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   └── ...
│
├── chroma_db/
│
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── main.py
```

*Update this structure to match the actual project files.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/san2shsingh/RAG_agent.git
cd RAG_agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Add the required API keys and configuration values.

### 5. Run the application

```bash
python main.py
```

*Adjust the execution command based on your application entry point.*

## Retrieval Pipeline

The retrieval pipeline follows these steps:

1. Convert documents into chunks.
2. Generate embeddings for document chunks.
3. Store embeddings in ChromaDB.
4. Retrieve relevant chunks using vector similarity search.
5. Retrieve keyword matches using BM25.
6. Combine retrieval results using hybrid search.
7. Apply Cross-Encoder reranking.
8. Pass the most relevant context to the LLM.
9. Generate the final response.

## Future Improvements

- Query expansion and rewriting.
- Advanced retrieval evaluation.
- Metadata filtering.
- Contextual compression.
- Agentic retrieval workflows.
- Retrieval performance optimization.
- Response faithfulness and citation evaluation.

## Author

**Santosh Singh**

Python Backend Engineer | Generative AI | RAG | Agentic AI

GitHub: https://github.com/san2shsingh
