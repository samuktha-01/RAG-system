from typing import Any
import chromadb

from bm25_retriever import retrieve_bm25
from config import BM25_TOP_K, HYBRID_TOP_K, RRF_K, VECTOR_TOP_K
from vector_store import search_embeddings


def _format_vector_results(raw_results: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert ChromaDB query output into standardized candidate dicts."""
    ids = (raw_results.get("ids") or [[]])[0]
    documents = (raw_results.get("documents") or [[]])[0]
    metadatas = (raw_results.get("metadatas") or [[]])[0]
    distances = (raw_results.get("distances") or [[]])[0]

    candidates: list[dict[str, Any]] = []
    for rank, chunk_id in enumerate(ids, start=1):
        idx = rank - 1
        distance = float(distances[idx]) if idx < len(distances) and distances[idx] is not None else 1.0
        vector_score = 1.0 / (1.0 + max(0.0, distance))
        meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
        text = documents[idx] if idx < len(documents) else ""
        candidates.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": meta,
                "vector_score": vector_score,
                "vector_distance": distance,
                "vector_rank": rank,
            }
        )
    return candidates


def reciprocal_rank_fusion(
    vector_candidates: list[dict[str, Any]],
    bm25_candidates: list[dict[str, Any]],
    rrf_k: int = RRF_K,
    top_k: int = HYBRID_TOP_K,
) -> list[dict[str, Any]]:
    """Fuse vector and BM25 candidate lists using Reciprocal Rank Fusion (RRF).

    Deduplicates candidates by chunk_id and preserves all retrieval metadata.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")

    fused: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(vector_candidates, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "vector_score": None,
                "vector_distance": None,
                "vector_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["vector_score"] = item.get("vector_score")
        entry["vector_distance"] = item.get("vector_distance")
        entry["vector_rank"] = item.get("vector_rank", rank)
        entry["rrf_score"] += 1.0 / (rrf_k + entry["vector_rank"])

    for rank, item in enumerate(bm25_candidates, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "vector_score": None,
                "vector_distance": None,
                "vector_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_score"] = item.get("bm25_score")
        entry["bm25_rank"] = item.get("bm25_rank", rank)
        entry["rrf_score"] += 1.0 / (rrf_k + entry["bm25_rank"])

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    return ranked[:top_k]


def retrieve_hybrid(
    query: str,
    query_embedding: list[float],
    document_id: str,
    vector_top_k: int = VECTOR_TOP_K,
    bm25_top_k: int = BM25_TOP_K,
    hybrid_top_k: int = HYBRID_TOP_K,
    rrf_k: int = RRF_K,
    collection: chromadb.Collection | None = None,
) -> list[dict[str, Any]]:
    """Run document-isolated vector + BM25 retrieval and combine with RRF."""
    if not document_id or not document_id.strip():
        raise ValueError("document_id is required for hybrid retrieval.")

    raw_vector = search_embeddings(
        query_embedding=query_embedding,
        top_k=vector_top_k,
        document_id=document_id,
        collection=collection,
    )
    vector_candidates = _format_vector_results(raw_vector)
    bm25_candidates = retrieve_bm25(
        query=query,
        document_id=document_id,
        top_k=bm25_top_k,
        collection=collection,
    )

    return reciprocal_rank_fusion(
        vector_candidates=vector_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=rrf_k,
        top_k=hybrid_top_k,
    )
