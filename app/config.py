import os
from dotenv import load_dotenv

os.environ["HF_HUB_OFFLINE"] = "1"

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOC_FILE_PATH = BASE_DIR / "documents"
VECTOR_DB_PATH = BASE_DIR / "vector_db"

COLLECTION_NAME = "rag_documents"

CHAT_MODEL = os.getenv("OPEN_AI_MODEL", "gpt-4o-mini")
# EMBEDDING_MODEL = os.getenv("OPEN_AI_EMBEDDING_MODEL", "text-embedding-3-small")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)