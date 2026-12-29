import pytest

from pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    PasswordProtectedPDFError,
    ScannedPDFError,
    clean_text,
    extract_pages_from_pdf,
)
from tests.conftest import make_pdf_bytes


def test_extract_multipage_pdf_preserves_page_numbers_and_cleans_text():
    pdf_bytes = make_pdf_bytes([
        "Alice   Smith\r\n\r\n\r\nSenior   Python   Developer",
        "",
        "Experience:\tAcme Corp\nBuilt RAG pipelines.",
    ])

    result = extract_pages_from_pdf(pdf_bytes)

    assert result.total_pages == 3
    assert result.non_empty_pages == 2
    assert result.empty_pages == 1
    assert [p.page_number for p in result.pages] == [1, 3]
    assert "Alice Smith" in result.pages[0].text
    assert "\r" not in result.pages[0].text
    assert "Experience: Acme Corp" in result.pages[1].text


def test_clean_text_normalizes_whitespace():
    raw = "Line  one\t\twith   spaces\r\n\r\n\r\n\r\nLine two  "
    assert clean_text(raw) == "Line one with spaces\n\nLine two"


def test_extract_empty_bytes_raises_empty_pdf_error():
    with pytest.raises(EmptyPDFError):
        extract_pages_from_pdf(b"")


def test_extract_corrupted_pdf_raises_corrupted_pdf_error():
    with pytest.raises(CorruptedPDFError):
        extract_pages_from_pdf(b"%PDF-1.4\nnot-actually-a-valid-pdf-structure")


def test_extract_non_pdf_signature_raises_corrupted_pdf_error():
    with pytest.raises(CorruptedPDFError):
        extract_pages_from_pdf(b"plain text file")


def test_extract_password_protected_pdf_raises_error():
    pdf_bytes = make_pdf_bytes(["Secret Resume"], password="my-password")
    with pytest.raises(PasswordProtectedPDFError):
        extract_pages_from_pdf(pdf_bytes)


def test_extract_scanned_pdf_without_text_raises_error():
    pdf_bytes = make_pdf_bytes(["", "   "])
    with pytest.raises(ScannedPDFError):
        extract_pages_from_pdf(pdf_bytes)
