from dataclasses import dataclass
from typing import Any

from bm25_retriever import tokenize
from config import CONFIDENCE_THRESHOLD, MIN_CONTEXT_CHUNKS

INSUFFICIENT_CONTEXT_MESSAGE = (
    "The requested information is not available in the uploaded resume."
)


@dataclass(frozen=True)
class ConfidenceResult:
    """Result of evaluating whether retrieved context supports answering the query."""

    is_sufficient: bool
    score: float
    threshold: float
    reason: str


def evaluate_confidence(
    query: str,
    candidates: list[dict[str, Any]],
    threshold: float = CONFIDENCE_THRESHOLD,
    min_chunks: int = MIN_CONTEXT_CHUNKS,
) -> ConfidenceResult:
    """Evaluate retrieved candidate relevance against a configurable threshold.

    Note: Retrieval and rerank scores are heuristic relevance signals, not
    calibrated probabilities. A chunk with zero meaningful query-term overlap
    and low vector similarity is treated as insufficient context.
    """
    if not candidates or len(candidates) < min_chunks:
        return ConfidenceResult(
            is_sufficient=False,
            score=0.0,
            threshold=threshold,
            reason="no_candidates",
        )

    best_score = max(
        float(c.get("rerank_score", c.get("rrf_score", c.get("vector_score", 0.0))) or 0.0)
        for c in candidates
    )

    query_tokens = set(tokenize(query, remove_stopwords=True))
    has_lexical_match = True
    if query_tokens:
        has_lexical_match = any(
            bool(query_tokens.intersection(tokenize(c.get("text", ""))))
            for c in candidates
        )

    # Require either lexical match or strong semantic score, and meet threshold
    best_vector = max(float(c.get("vector_score") or 0.0) for c in candidates)
    if not has_lexical_match and best_vector < 0.75:
        return ConfidenceResult(
            is_sufficient=False,
            score=round(best_score, 4),
            threshold=threshold,
            reason="no_relevant_keyword_or_strong_semantic_match",
        )

    if best_score < threshold:
        return ConfidenceResult(
            is_sufficient=False,
            score=round(best_score, 4),
            threshold=threshold,
            reason="below_confidence_threshold",
        )

    return ConfidenceResult(
        is_sufficient=True,
        score=round(best_score, 4),
        threshold=threshold,
        reason="sufficient_context",
    )
