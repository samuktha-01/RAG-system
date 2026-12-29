import re
from typing import Any
import chromadb
from rank_bm25 import BM25Okapi

from config import BM25_TOP_K
from vector_store import DocumentNotFoundError, VectorStoreError, get_collection

STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "has", "have", "he", "her", "his", "how", "i", "in", "is",
    "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
    "they", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "will", "with",
}


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into lowercase alphanumeric/technical terms."""
    tokens = re.findall(r"[a-z0-9_+#.-]+", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def retrieve_bm25(
    query: str,
    document_id: str,
    top_k: int = BM25_TOP_K,
    collection: chromadb.Collection | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a specific document_id using BM25 keyword scoring."""
    if not document_id or not document_id.strip():
        raise ValueError("document_id is required for BM25 retrieval.")
    if not query or not query.strip():
        return []

    target_collection = collection or get_collection()
    try:
        doc_records = target_collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to fetch chunks for BM25 retrieval: {exc}") from exc

    ids = doc_records.get("ids") or []
    documents = doc_records.get("documents") or []
    metadatas = doc_records.get("metadatas") or []

    if not ids:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    tokenized_corpus = [tokenize(doc or "") for doc in documents]
    query_tokens = tokenize(query, remove_stopwords=True) or tokenize(query)
    if not query_tokens:
        return []

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)

    scored_candidates: list[tuple[float, int, int]] = []
    for idx, raw_score in enumerate(scores):
        overlap_count = len(query_token_set.intersection(tokenized_corpus[idx]))
        if overlap_count > 0 or float(raw_score) > 0.0:
            scored_candidates.append((float(raw_score), overlap_count, idx))

    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    results: list[dict[str, Any]] = []
    for rank, (score, _overlap, idx) in enumerate(scored_candidates[:top_k], start=1):
        meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
        results.append(
            {
                "chunk_id": ids[idx],
                "text": documents[idx],
                "metadata": meta,
                "bm25_score": score,
                "bm25_rank": rank,
            }
        )

    return results
