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


GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "resume_collection")

CHUNK_SIZE: int = get_env_int("CHUNK_SIZE", 700)
CHUNK_OVERLAP: int = get_env_int("CHUNK_OVERLAP", 100)
TOP_K: int = get_env_int("TOP_K", 3)

MAX_UPLOAD_SIZE_BYTES: int = get_env_int("MAX_UPLOAD_SIZE_BYTES", 10 * 1024 * 1024)  # 10 MB

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash")
