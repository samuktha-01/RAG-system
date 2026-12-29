import os
from dotenv import load_dotenv

load_dotenv()


def get_env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_env_float(name: str, default: float) -> float:
    """Read a float environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "resume_collection")

CHUNK_SIZE: int = get_env_int("CHUNK_SIZE", 700)
CHUNK_OVERLAP: int = get_env_int("CHUNK_OVERLAP", 100)
TOP_K: int = get_env_int("TOP_K", 3)

# Phase 2 Hybrid Retrieval, Reranking & Confidence Settings
VECTOR_TOP_K: int = get_env_int("VECTOR_TOP_K", 5)
BM25_TOP_K: int = get_env_int("BM25_TOP_K", 5)
HYBRID_TOP_K: int = get_env_int("HYBRID_TOP_K", 5)
RRF_K: int = get_env_int("RRF_K", 60)

RERANK_MODEL: str = os.getenv("RERANK_MODEL", "lightweight-lexical-hybrid")
RERANK_TOP_K: int = get_env_int("RERANK_TOP_K", 3)

CONFIDENCE_THRESHOLD: float = get_env_float("CONFIDENCE_THRESHOLD", 0.20)
MIN_CONTEXT_CHUNKS: int = get_env_int("MIN_CONTEXT_CHUNKS", 1)

MAX_UPLOAD_SIZE_BYTES: int = get_env_int("MAX_UPLOAD_SIZE_BYTES", 10 * 1024 * 1024)  # 10 MB

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash")
