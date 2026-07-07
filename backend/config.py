"""Central configuration. Reads secrets from the .env file in the project root."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root is the parent of the backend/ folder.
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Folders ---
DATA_DIR = BASE_DIR / "data"          # drop your PDF / Word files here
CHROMA_DIR = BASE_DIR / "chroma_db"   # local vector database (auto-created)
FRONTEND_DIR = BASE_DIR / "frontend"

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-004")

# --- RAG tuning ---
CHUNK_SIZE = 1200        # characters per chunk
CHUNK_OVERLAP = 200      # characters shared between neighbouring chunks
TOP_K = 5                # how many chunks to feed the model per question
COLLECTION_NAME = "mf_docs"


def require_api_key() -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and paste your key "
            "from https://aistudio.google.com/app/apikey"
        )
    return GEMINI_API_KEY
