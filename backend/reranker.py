from typing import Any

from bm25_retriever import tokenize
from config import RERANK_MODEL, RERANK_TOP_K


class RerankerError(Exception):
    """Raised when candidate reranking fails."""


def _compute_lexical_overlap(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Compute query-term coverage and bigram proximity score in [0.0, 1.0]."""
    if not query_tokens or not doc_tokens:
        return 0.0

    query_set = set(query_tokens)
    doc_set = set(doc_tokens)
    exact_coverage = len(query_set.intersection(doc_set)) / len(query_set)

    # Bigram proximity bonus when consecutive query terms appear together
    bigram_bonus = 0.0
    if len(query_tokens) >= 2 and len(doc_tokens) >= 2:
        query_bigrams = set(zip(query_tokens, query_tokens[1:]))
        doc_bigrams = set(zip(doc_tokens, doc_tokens[1:]))
        if query_bigrams:
            bigram_bonus = len(query_bigrams.intersection(doc_bigrams)) / len(query_bigrams)

    return min(1.0, 0.8 * exact_coverage + 0.2 * bigram_bonus)


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = RERANK_TOP_K,
    model_name: str = RERANK_MODEL,
) -> list[dict[str, Any]]:
    """Rerank hybrid retrieval candidates using a lightweight query-chunk scorer.

    Trade-off note:
    A neural cross-encoder (e.g., sentence-transformers) requires PyTorch (~2 GB+)
    and adds significant CPU memory/latency overhead. This lightweight scorer
    combines query-term coverage, bigram proximity, and normalized RRF/vector
    retrieval signals while preserving all original metadata and scores.
    """
    if not candidates:
        return []

    if not query or not query.strip():
        raise RerankerError("Query must not be empty during reranking.")

    try:
        query_tokens = tokenize(query, remove_stopwords=True) or tokenize(query)
        max_rrf = max((float(c.get("rrf_score") or 0.0) for c in candidates), default=0.0)

        reranked: list[dict[str, Any]] = []
        for item in candidates:
            doc_tokens = tokenize(item.get("text", ""), remove_stopwords=False)
            lexical_score = _compute_lexical_overlap(query_tokens, doc_tokens)
            raw_rrf = float(item.get("rrf_score") or 0.0)
            norm_rrf = (raw_rrf / max_rrf) if max_rrf > 0 else 0.0
            vector_score = float(item.get("vector_score") or 0.0)

            # Weight lexical relevance highest while retaining semantic/RRF signal
            rerank_score = round(0.60 * lexical_score + 0.25 * norm_rrf + 0.15 * vector_score, 6)

            enriched = dict(item)
            enriched["lexical_score"] = round(lexical_score, 6)
            enriched["rerank_score"] = rerank_score
            enriched["rerank_model"] = model_name
            reranked.append(enriched)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
    except RerankerError:
        raise
    except Exception as exc:
        raise RerankerError(f"Failed to rerank candidates: {exc}") from exc
