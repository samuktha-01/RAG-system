import pytest

import vector_store
from rag_service import build_context
from tests.conftest import deterministic_embedding


def test_unique_document_ids_and_chunk_ids(isolated_chroma_collection):
    doc_a = vector_store.generate_document_id()
    doc_b = vector_store.generate_document_id()
    assert doc_a != doc_b

    ids_a = vector_store.store_embeddings(
        chunks=["Alice knows Python and FastAPI."],
        embeddings=[deterministic_embedding("Alice knows Python and FastAPI.")],
        document_id=doc_a,
        filename="alice.pdf",
        collection=isolated_chroma_collection,
    )
    ids_b = vector_store.store_embeddings(
        chunks=["Bob knows Java and Spring Boot."],
        embeddings=[deterministic_embedding("Bob knows Java and Spring Boot.")],
        document_id=doc_b,
        filename="bob.pdf",
        collection=isolated_chroma_collection,
    )

    assert set(ids_a).isdisjoint(set(ids_b))
    assert isolated_chroma_collection.count() == 2


def test_document_specific_retrieval_isolates_multiple_resumes(isolated_chroma_collection):
    doc_a = vector_store.generate_document_id()
    doc_b = vector_store.generate_document_id()

    chunks_a = ["Alice worked at Acme Robotics as a Machine Learning Engineer."]
    chunks_b = ["Bob worked at Globex Bank as a Financial Analyst."]

    vector_store.store_embeddings(
        chunks=chunks_a,
        embeddings=[deterministic_embedding(c) for c in chunks_a],
        document_id=doc_a,
        filename="alice.pdf",
        collection=isolated_chroma_collection,
    )
    vector_store.store_embeddings(
        chunks=chunks_b,
        embeddings=[deterministic_embedding(c) for c in chunks_b],
        document_id=doc_b,
        filename="bob.pdf",
        collection=isolated_chroma_collection,
    )

    res_a = vector_store.search_embeddings(
        query_embedding=deterministic_embedding("Where did they work?"),
        top_k=3,
        document_id=doc_a,
        collection=isolated_chroma_collection,
    )
    docs_a = res_a["documents"][0]
    assert docs_a == chunks_a
    assert all("Bob" not in d for d in docs_a)

    res_b = vector_store.search_embeddings(
        query_embedding=deterministic_embedding("Where did they work?"),
        top_k=3,
        document_id=doc_b,
        collection=isolated_chroma_collection,
    )
    docs_b = res_b["documents"][0]
    assert docs_b == chunks_b
    assert all("Alice" not in d for d in docs_b)


def test_missing_or_invalid_document_id_never_falls_back_to_global(isolated_chroma_collection):
    doc_a = vector_store.generate_document_id()
    vector_store.store_embeddings(
        chunks=["Existing resume chunk."],
        embeddings=[deterministic_embedding("Existing resume chunk.")],
        document_id=doc_a,
        filename="alice.pdf",
        collection=isolated_chroma_collection,
    )

    with pytest.raises(ValueError):
        vector_store.search_embeddings(
            query_embedding=deterministic_embedding("query"),
            document_id=None,
            collection=isolated_chroma_collection,
        )

    with pytest.raises(vector_store.DocumentNotFoundError):
        vector_store.search_embeddings(
            query_embedding=deterministic_embedding("query"),
            document_id="nonexistent-doc-id",
            collection=isolated_chroma_collection,
        )


def test_preserves_legacy_records_without_metadata(isolated_chroma_collection):
    # Simulate legacy chunk_0 record with no metadata
    isolated_chroma_collection.add(
        ids=["chunk_0"],
        documents=["Legacy resume text"],
        embeddings=[deterministic_embedding("Legacy resume text")],
    )

    doc_new = vector_store.generate_document_id()
    vector_store.store_embeddings(
        chunks=["New resume text"],
        embeddings=[deterministic_embedding("New resume text")],
        document_id=doc_new,
        filename="new.pdf",
        collection=isolated_chroma_collection,
    )

    assert isolated_chroma_collection.count() == 2
    res = vector_store.search_embeddings(
        query_embedding=deterministic_embedding("resume"),
        document_id=doc_new,
        collection=isolated_chroma_collection,
    )
    assert res["documents"][0] == ["New resume text"]


def test_build_context_joins_non_empty_chunks():
    context = build_context(["  Chunk one  ", "", "   ", "Chunk two"])
    assert context == "Chunk one\n\nChunk two"
