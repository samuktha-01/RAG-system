import hashlib
from pathlib import Path
import sys
import fitz
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import vector_store


def make_pdf_bytes(pages: list[str], password: str | None = None) -> bytes:
    """Create an in-memory PDF from a list of page strings using PyMuPDF."""
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page()
        if page_text:
            page.insert_text((72, 72), page_text)
    if password:
        raw = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw=password,
            user_pw=password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def deterministic_embedding(text: str, dim: int = 8) -> list[float]:
    """Produce a deterministic unit-ish embedding vector without calling Gemini."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [((digest[i] / 255.0) * 2.0 - 1.0) for i in range(dim)]


@pytest.fixture()
def isolated_chroma_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a temporary, isolated ChromaDB collection per test."""
    db_dir = str(tmp_path / "test_chroma_db")
    collection_name = "test_resume_collection"

    monkeypatch.setattr(vector_store, "CHROMA_DB_PATH", db_dir)
    monkeypatch.setattr(vector_store, "CHROMA_COLLECTION_NAME", collection_name)
    vector_store._clients.clear()

    collection = vector_store.get_collection(db_path=db_dir, collection_name=collection_name)
    yield collection

    client = vector_store._clients.pop(db_dir, None)
    if client is not None:
        try:
            client.clear_system_cache()
        except Exception:
            pass
