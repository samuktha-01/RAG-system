from fastapi.testclient import TestClient
import pytest

import main
import validators
from embedding_service import GeminiServiceError
from tests.conftest import deterministic_embedding, make_pdf_bytes


@pytest.fixture()
def api_client(isolated_chroma_collection, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a FastAPI TestClient wired to an isolated ChromaDB and mocked Gemini."""
    monkeypatch.setattr(main, "generate_embedding", lambda text: deterministic_embedding(text))
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question, context: f"Mocked answer for '{question}' based on: {context[:60]}",
    )
    return TestClient(main.app)


def test_health_endpoint(api_client: TestClient):
    response = api_client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "AI Resume Assistant API is running"}


def test_upload_and_query_single_resume(api_client: TestClient):
    pdf_bytes = make_pdf_bytes(["Alice Johnson\nSkills: Python, FastAPI, ChromaDB."])

    upload_res = api_client.post(
        "/upload",
        files={"file": ("alice_resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    data = upload_res.json()
    assert set(data.keys()) == {"document_id", "filename", "status", "total_pages", "total_chunks"}
    assert data["filename"] == "alice_resume.pdf"
    assert data["status"] == "processed"
    assert data["total_pages"] == 1
    assert data["total_chunks"] >= 1

    query_res = api_client.post(
        f"/documents/{data['document_id']}/query",
        json={"question": "What are Alice's skills?"},
    )
    assert query_res.status_code == 200
    qdata = query_res.json()
    assert qdata["document_id"] == data["document_id"]
    assert "Python" in qdata["context"][0]
    assert qdata["sources"][0]["page_number"] == 1


def test_multi_resume_upload_and_isolation_via_api(api_client: TestClient):
    pdf_a = make_pdf_bytes(["Candidate A: Elena Rostova. Expert in Kubernetes and Go."])
    pdf_b = make_pdf_bytes(["Candidate B: Marcus Vance. Expert in PyTorch and CUDA."])

    res_a = api_client.post(
        "/upload",
        files={"file": ("elena.pdf", pdf_a, "application/pdf")},
    )
    res_b = api_client.post(
        "/upload",
        files={"file": ("marcus.pdf", pdf_b, "application/pdf")},
    )
    doc_a = res_a.json()["document_id"]
    doc_b = res_b.json()["document_id"]
    assert doc_a != doc_b

    query_a = api_client.post(
        f"/documents/{doc_a}/query",
        json={"question": "What skills does the candidate have?"},
    )
    assert query_a.status_code == 200
    assert any("Elena" in c for c in query_a.json()["context"])
    assert all("Marcus" not in c for c in query_a.json()["context"])

    query_b = api_client.post(
        f"/documents/{doc_b}/query",
        json={"question": "What skills does the candidate have?"},
    )
    assert query_b.status_code == 200
    assert any("Marcus" in c for c in query_b.json()["context"])
    assert all("Elena" not in c for c in query_b.json()["context"])

    # Backward-compatible /search endpoint with explicit document_id
    search_a = api_client.post(
        "/search",
        params={"question": "What skills?", "document_id": doc_a},
    )
    assert search_a.status_code == 200
    assert all("Marcus" not in c for c in search_a.json()["context"])


def test_query_nonexistent_document_returns_404(api_client: TestClient):
    res = api_client.post(
        "/documents/nonexistent-uuid/query",
        json={"question": "What is the experience?"},
    )
    assert res.status_code == 404
    assert res.json()["status_code"] == 404


def test_search_without_document_id_returns_422(api_client: TestClient):
    res = api_client.post("/search", params={"question": "What is the experience?"})
    assert res.status_code == 422


def test_upload_validation_errors(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Wrong extension -> 415
    res_ext = api_client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res_ext.status_code == 415

    # Wrong MIME type -> 415
    res_mime = api_client.post(
        "/upload",
        files={"file": ("resume.pdf", b"%PDF-1.4\n...", "text/plain")},
    )
    assert res_mime.status_code == 415

    # Empty file -> 400
    res_empty = api_client.post(
        "/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert res_empty.status_code == 400

    # Invalid PDF signature -> 415
    res_sig = api_client.post(
        "/upload",
        files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")},
    )
    assert res_sig.status_code == 415

    # Corrupted PDF -> 400
    res_corrupt = api_client.post(
        "/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.4\ncorrupted-body", "application/pdf")},
    )
    assert res_corrupt.status_code == 400

    # Oversized upload -> 413
    monkeypatch.setattr(validators, "MAX_UPLOAD_SIZE_BYTES", 20)
    monkeypatch.setattr(main, "validate_and_read_pdf", validators.validate_and_read_pdf)
    pdf_bytes = make_pdf_bytes(["Oversized resume content"])
    res_large = api_client.post(
        "/upload",
        files={"file": ("large.pdf", pdf_bytes, "application/pdf")},
    )
    assert res_large.status_code == 413


def test_query_validation_error_on_empty_question(api_client: TestClient):
    res = api_client.post(
        "/documents/some-id/query",
        json={"question": ""},
    )
    assert res.status_code == 422


def test_embedding_failure_returns_502(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def fail_embedding(_text: str):
        raise GeminiServiceError("Simulated Gemini outage")

    monkeypatch.setattr(main, "generate_embedding", fail_embedding)
    pdf_bytes = make_pdf_bytes(["Valid resume content"])

    res = api_client.post(
        "/upload",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 502
    assert res.json()["status_code"] == 502


def test_insufficient_context_and_citations_via_api(api_client: TestClient):
    pdf_bytes = make_pdf_bytes(["Alice Johnson\nSkills: Python, FastAPI, ChromaDB."])
    upload_res = api_client.post(
        "/upload",
        files={"file": ("alice_cv.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = upload_res.json()["document_id"]

    # Supported question -> citations present, insufficient_context=False
    ok_res = api_client.post(
        f"/documents/{doc_id}/query",
        json={"question": "What Python skills does Alice have?"},
    )
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["insufficient_context"] is False
    assert ok_data["sources"][0]["filename"] == "alice_cv.pdf"
    assert ok_data["sources"][0]["page_number"] == 1
    assert ok_data["sources"][0]["chunk_index"] == 0

    # Absent information -> insufficient_context=True, no fabricated citations
    missing_res = api_client.post(
        f"/documents/{doc_id}/query",
        json={"question": "What is the candidate's current salary?"},
    )
    assert missing_res.status_code == 200
    missing_data = missing_res.json()
    assert missing_data["insufficient_context"] is True
    assert missing_data["sources"] == []
    assert "not available" in missing_data["answer"].lower()
