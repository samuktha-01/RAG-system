import pytest

import vector_store
from bm25_retriever import retrieve_bm25
from hybrid_retriever import reciprocal_rank_fusion, retrieve_hybrid
from tests.conftest import deterministic_embedding


def test_bm25_retrieval_and_document_isolation(isolated_chroma_collection):
    doc_a = vector_store.generate_document_id()
    doc_b = vector_store.generate_document_id()

    chunks_a = [
        "Alice has 5 years of Python and FastAPI experience.",
        "Alice holds an M.S. in Computer Science.",
    ]
    chunks_b = [
        "Bob has 6 years of Java and Spring Boot experience.",
        "Bob holds a B.S. in Mathematics.",
    ]

    vector_store.store_embeddings(
        chunks=chunks_a,
        embeddings=[deterministic_embedding(c) for c in chunks_a],
        metadatas=[
            {"document_id": doc_a, "filename": "alice.pdf", "page_number": 1, "chunk_index": 0},
            {"document_id": doc_a, "filename": "alice.pdf", "page_number": 2, "chunk_index": 1},
        ],
        document_id=doc_a,
        filename="alice.pdf",
        collection=isolated_chroma_collection,
    )
    vector_store.store_embeddings(
        chunks=chunks_b,
        embeddings=[deterministic_embedding(c) for c in chunks_b],
        metadatas=[
            {"document_id": doc_b, "filename": "bob.pdf", "page_number": 1, "chunk_index": 0},
            {"document_id": doc_b, "filename": "bob.pdf", "page_number": 2, "chunk_index": 1},
        ],
        document_id=doc_b,
        filename="bob.pdf",
        collection=isolated_chroma_collection,
    )

    res_a = retrieve_bm25("FastAPI Python", document_id=doc_a, collection=isolated_chroma_collection)
    assert len(res_a) >= 1
    assert "FastAPI" in res_a[0]["text"]
    assert all(r["metadata"]["document_id"] == doc_a for r in res_a)

    res_b = retrieve_bm25("Java Spring", document_id=doc_b, collection=isolated_chroma_collection)
    assert len(res_b) >= 1
    assert "Spring" in res_b[0]["text"]
    assert all(r["metadata"]["document_id"] == doc_b for r in res_b)


def test_reciprocal_rank_fusion_deduplicates_and_combines_scores():
    vec = [
        {"chunk_id": "c1", "text": "Python FastAPI", "metadata": {"page_number": 1}, "vector_score": 0.9, "vector_rank": 1},
        {"chunk_id": "c2", "text": "Docker", "metadata": {"page_number": 1}, "vector_score": 0.7, "vector_rank": 2},
    ]
    bm25 = [
        {"chunk_id": "c2", "text": "Docker", "metadata": {"page_number": 1}, "bm25_score": 3.5, "bm25_rank": 1},
        {"chunk_id": "c3", "text": "Kubernetes", "metadata": {"page_number": 2}, "bm25_score": 2.0, "bm25_rank": 2},
    ]

    fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60, top_k=5)
    ids = [item["chunk_id"] for item in fused]
    assert len(ids) == len(set(ids)) == 3
    # c2 appears in both lists so its combined RRF score is highest
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["vector_rank"] == 2
    assert fused[0]["bm25_rank"] == 1


def test_hybrid_retrieval_respects_document_id(isolated_chroma_collection):
    doc_a = vector_store.generate_document_id()
    doc_b = vector_store.generate_document_id()

    vector_store.store_embeddings(
        chunks=["Elena built Kubernetes operators in Go."],
        embeddings=[deterministic_embedding("Elena built Kubernetes operators in Go.")],
        metadatas=[{"document_id": doc_a, "filename": "elena.pdf", "page_number": 1, "chunk_index": 0}],
        document_id=doc_a,
        filename="elena.pdf",
        collection=isolated_chroma_collection,
    )
    vector_store.store_embeddings(
        chunks=["Marcus built Kubernetes pipelines in Python."],
        embeddings=[deterministic_embedding("Marcus built Kubernetes pipelines in Python.")],
        metadatas=[{"document_id": doc_b, "filename": "marcus.pdf", "page_number": 1, "chunk_index": 0}],
        document_id=doc_b,
        filename="marcus.pdf",
        collection=isolated_chroma_collection,
    )

    results = retrieve_hybrid(
        query="Kubernetes",
        query_embedding=deterministic_embedding("Kubernetes"),
        document_id=doc_a,
        collection=isolated_chroma_collection,
    )
    assert len(results) == 1
    assert "Elena" in results[0]["text"]
    assert results[0]["metadata"]["document_id"] == doc_a
