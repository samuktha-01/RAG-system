from typing import Any
import uuid
import chromadb

from config import CHROMA_COLLECTION_NAME, CHROMA_DB_PATH, TOP_K


class VectorStoreError(Exception):
    """Raised when a ChromaDB operation fails."""


class DocumentNotFoundError(VectorStoreError):
    """Raised when the requested document_id does not exist in ChromaDB."""


_clients: dict[str, chromadb.ClientAPI] = {}


def generate_document_id() -> str:
    """Generate a globally unique UUID string for an uploaded document."""
    return str(uuid.uuid4())


def get_client(db_path: str | None = None) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client without clearing existing records."""
    resolved_path = db_path or CHROMA_DB_PATH
    if resolved_path not in _clients:
        try:
            _clients[resolved_path] = chromadb.PersistentClient(path=resolved_path)
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB client: {exc}") from exc
    return _clients[resolved_path]


def get_collection(
    db_path: str | None = None,
    collection_name: str | None = None,
) -> chromadb.Collection:
    """Get or create the ChromaDB collection while preserving existing records."""
    resolved_name = collection_name or CHROMA_COLLECTION_NAME
    client = get_client(db_path=db_path)
    try:
        return client.get_or_create_collection(name=resolved_name)
    except Exception as exc:
        raise VectorStoreError(f"Failed to access ChromaDB collection '{resolved_name}': {exc}") from exc


def store_embeddings(
    chunks: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]] | None = None,
    ids: list[str] | None = None,
    document_id: str | None = None,
    filename: str | None = None,
    collection: chromadb.Collection | None = None,
) -> list[str]:
    """Store document chunks, embeddings, and metadata in ChromaDB using unique IDs."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")
    if not chunks:
        raise ValueError("Cannot store empty chunks list.")

    doc_id = document_id or generate_document_id()
    chunk_ids = ids or [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]

    if len(chunk_ids) != len(chunks):
        raise ValueError("ids and chunks must have the same length.")

    if metadatas is None:
        chunk_metadatas: list[dict[str, Any]] = [
            {
                "document_id": doc_id,
                "filename": filename or "unknown.pdf",
                "page_number": 1,
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ]
    else:
        if len(metadatas) != len(chunks):
            raise ValueError("metadatas and chunks must have the same length.")
        chunk_metadatas = metadatas

    target_collection = collection or get_collection()
    try:
        target_collection.add(
            ids=chunk_ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )
        return chunk_ids
    except Exception as exc:
        raise VectorStoreError(f"Failed to store embeddings in ChromaDB: {exc}") from exc


def document_exists(
    document_id: str,
    collection: chromadb.Collection | None = None,
) -> bool:
    """Return True if at least one chunk exists for the given document_id."""
    if not document_id or not document_id.strip():
        return False

    target_collection = collection or get_collection()
    try:
        existing = target_collection.get(
            where={"document_id": document_id},
            limit=1,
        )
        return bool(existing and existing.get("ids"))
    except Exception as exc:
        raise VectorStoreError(f"Failed to check document existence in ChromaDB: {exc}") from exc


def search_embeddings(
    query_embedding: list[float],
    top_k: int = TOP_K,
    document_id: str | None = None,
    collection: chromadb.Collection | None = None,
) -> dict[str, Any]:
    """Retrieve top-k chunks strictly filtered by document_id.

    Never falls back to global retrieval when document_id is missing.
    """
    if not document_id or not document_id.strip():
        raise ValueError("document_id is required for document-specific retrieval.")

    target_collection = collection or get_collection()
    if not document_exists(document_id=document_id, collection=target_collection):
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    try:
        return target_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"document_id": document_id},
            include=["documents", "metadatas", "distances"],
        )
    except DocumentNotFoundError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"ChromaDB similarity search failed: {exc}") from exc
