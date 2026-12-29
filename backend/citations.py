from typing import Any

from schemas import SourceChunk


def build_citations(candidates: list[dict[str, Any]]) -> list[SourceChunk]:
    """Build traceable source citations strictly from retrieved candidate metadata."""
    citations: list[SourceChunk] = []
    for item in candidates:
        meta = item.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
        citations.append(
            SourceChunk(
                chunk_id=item.get("chunk_id"),
                filename=meta.get("filename"),
                page_number=meta.get("page_number"),
                chunk_index=meta.get("chunk_index"),
                text=item.get("text", ""),
                score=item.get("rerank_score") or item.get("rrf_score") or item.get("vector_score"),
            )
        )
    return citations
