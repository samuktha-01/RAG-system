import importlib.util
from typing import Any

from bm25_retriever import tokenize


def ragas_is_available() -> bool:
    """Return True if the optional ragas package is installed."""
    return importlib.util.find_spec("ragas") is not None


def compute_context_precision(
    retrieved_texts: list[str],
    expected_keywords: list[str],
    is_unanswerable: bool = False,
) -> float:
    """Fraction of retrieved chunks that contain at least one expected keyword."""
    if is_unanswerable:
        return 1.0 if not retrieved_texts else 0.0
    if not retrieved_texts or not expected_keywords:
        return 0.0

    lowered_kw = [kw.lower() for kw in expected_keywords]
    relevant_count = sum(
        1 for text in retrieved_texts if any(kw in text.lower() for kw in lowered_kw)
    )
    return round(relevant_count / len(retrieved_texts), 4)


def compute_context_recall(
    retrieved_texts: list[str],
    ground_truth_facts: list[str],
    is_unanswerable: bool = False,
) -> float:
    """Fraction of ground-truth facts present across the retrieved chunks."""
    if is_unanswerable:
        return 1.0 if not retrieved_texts else 0.0
    if not ground_truth_facts:
        return 1.0 if retrieved_texts else 0.0

    combined = "\n".join(retrieved_texts).lower()
    matched = sum(1 for fact in ground_truth_facts if fact.lower() in combined)
    return round(matched / len(ground_truth_facts), 4)


def compute_faithfulness(
    answer: str,
    retrieved_texts: list[str],
    is_unanswerable: bool = False,
    insufficient_context: bool = False,
) -> float:
    """Measure whether answer content tokens are grounded in retrieved context."""
    if is_unanswerable:
        return 1.0 if insufficient_context else 0.0
    if insufficient_context or not retrieved_texts:
        return 0.0

    answer_tokens = set(tokenize(answer, remove_stopwords=True))
    if not answer_tokens:
        return 0.0
    context_tokens = set(tokenize(" ".join(retrieved_texts), remove_stopwords=True))
    overlap = len(answer_tokens.intersection(context_tokens))
    return round(overlap / len(answer_tokens), 4)


def compute_answer_relevancy(
    question: str,
    answer: str,
    is_unanswerable: bool = False,
    insufficient_context: bool = False,
) -> float:
    """Measure whether the answer addresses the question or properly declines."""
    if is_unanswerable:
        return 1.0 if insufficient_context else 0.0
    if insufficient_context or not answer.strip():
        return 0.0

    q_tokens = set(tokenize(question, remove_stopwords=True))
    a_tokens = set(tokenize(answer, remove_stopwords=True))
    if not q_tokens:
        return 1.0 if a_tokens else 0.0
    # Combine question overlap with non-trivial answer presence
    overlap = len(q_tokens.intersection(a_tokens)) / len(q_tokens)
    return round(min(1.0, 0.5 + 0.5 * overlap), 4)


def evaluate_sample(sample: dict[str, Any]) -> dict[str, float]:
    """Compute all 4 RAG metrics for a single evaluated benchmark item."""
    retrieved = sample.get("retrieved_texts", [])
    is_unanswerable = bool(sample.get("is_unanswerable", False))
    insufficient = bool(sample.get("insufficient_context", False))
    answer = sample.get("answer", "")

    return {
        "context_precision": compute_context_precision(
            retrieved, sample.get("expected_keywords", []), is_unanswerable
        ),
        "context_recall": compute_context_recall(
            retrieved, sample.get("ground_truth_facts", []), is_unanswerable
        ),
        "faithfulness": compute_faithfulness(
            answer, retrieved, is_unanswerable, insufficient
        ),
        "answer_relevancy": compute_answer_relevancy(
            sample.get("question", ""), answer, is_unanswerable, insufficient
        ),
    }
