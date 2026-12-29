from types import SimpleNamespace
import pytest

from citations import build_citations
from confidence import INSUFFICIENT_CONTEXT_MESSAGE, evaluate_confidence
from embedding_service import GeminiServiceError
from rag_service import build_cited_context, generate_answer
from reranker import RerankerError, rerank_candidates


def test_reranker_ranks_relevant_chunk_first_and_preserves_metadata():
    candidates = [
        {
            "chunk_id": "doc_chunk_0",
            "text": "Hobbies: hiking, photography, and cooking.",
            "metadata": {"document_id": "doc", "filename": "cv.pdf", "page_number": 2, "chunk_index": 0},
            "rrf_score": 0.032,
            "vector_score": 0.55,
        },
        {
            "chunk_id": "doc_chunk_1",
            "text": "Skills: Python, FastAPI, ChromaDB, and React.",
            "metadata": {"document_id": "doc", "filename": "cv.pdf", "page_number": 1, "chunk_index": 1},
            "rrf_score": 0.030,
            "vector_score": 0.52,
        },
    ]

    reranked = rerank_candidates("What Python and FastAPI skills?", candidates, top_k=2)
    assert reranked[0]["chunk_id"] == "doc_chunk_1"
    assert reranked[0]["metadata"]["page_number"] == 1
    assert "rerank_score" in reranked[0]


def test_reranker_empty_and_invalid_query_handling():
    assert rerank_candidates("Python", []) == []
    with pytest.raises(RerankerError):
        rerank_candidates("", [{"chunk_id": "c1", "text": "Python"}])


def test_confidence_threshold_sufficient_and_insufficient():
    relevant = [
        {
            "chunk_id": "c1",
            "text": "Skills: Python, PyTorch, FastAPI.",
            "rerank_score": 0.65,
            "vector_score": 0.72,
        }
    ]
    ok = evaluate_confidence("What Python skills?", relevant, threshold=0.20)
    assert ok.is_sufficient is True

    irrelevant = [
        {
            "chunk_id": "c2",
            "text": "Education: B.S. in Computer Science.",
            "rerank_score": 0.10,
            "vector_score": 0.30,
        }
    ]
    low = evaluate_confidence("What is the candidate's current salary?", irrelevant, threshold=0.20)
    assert low.is_sufficient is False
    assert INSUFFICIENT_CONTEXT_MESSAGE

    empty = evaluate_confidence("Anything", [], threshold=0.20)
    assert empty.is_sufficient is False
    assert empty.reason == "no_candidates"


def test_build_citations_preserves_exact_metadata():
    candidates = [
        {
            "chunk_id": "d1_chunk_0",
            "text": "Python and React",
            "metadata": {"filename": "resume.pdf", "page_number": 1, "chunk_index": 0},
            "rerank_score": 0.78,
        },
        {
            "chunk_id": "d1_chunk_3",
            "text": "M.S. Computer Science",
            "metadata": {"filename": "resume.pdf", "page_number": 2, "chunk_index": 3},
            "rerank_score": 0.61,
        },
    ]

    citations = build_citations(candidates)
    assert len(citations) == 2
    assert citations[0].filename == "resume.pdf"
    assert citations[0].page_number == 1
    assert citations[0].chunk_index == 0
    assert citations[1].page_number == 2
    assert citations[1].chunk_index == 3


def test_generate_answer_success_and_gemini_failure_handling():
    class FakeModels:
        def __init__(self, text=None, exc=None):
            self._text = text
            self._exc = exc

        def generate_content(self, **_kwargs):
            if self._exc:
                raise self._exc
            return SimpleNamespace(text=self._text)

    fake_client = SimpleNamespace(models=FakeModels(text="Explicitly stated: Python (Page 1)."))
    ctx = build_cited_context([
        {"text": "Python developer", "metadata": {"filename": "cv.pdf", "page_number": 1, "chunk_index": 0}}
    ])
    ans = generate_answer("What language?", ctx, client=fake_client)
    assert "Python" in ans

    malformed_client = SimpleNamespace(models=FakeModels(text="   "))
    with pytest.raises(GeminiServiceError):
        generate_answer("What language?", ctx, client=malformed_client)

    failing_client = SimpleNamespace(models=FakeModels(exc=RuntimeError("API down")))
    with pytest.raises(GeminiServiceError):
        generate_answer("What language?", ctx, client=failing_client)
