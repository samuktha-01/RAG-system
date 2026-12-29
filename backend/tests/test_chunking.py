from chunking import RecursiveCharacterTextSplitter, chunk_pages, chunk_text
from pdf_extractor import ExtractedPage


def test_chunk_text_handles_empty_and_short_documents():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []
    assert chunk_text("Short resume summary.") == ["Short resume summary."]


def test_recursive_splitter_respects_size_and_overlap():
    paragraphs = [
        f"Project {i}: Built a distributed Python service with FastAPI and ChromaDB for document search."
        for i in range(15)
    ]
    text = "\n\n".join(paragraphs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_text(text)

    assert len(chunks) >= 2
    assert all(len(chunk) <= 700 for chunk in chunks)
    # Overlap means the end of chunk 0 shares content with the start of chunk 1
    assert any(line in chunks[1] for line in chunks[0].split(". ") if line.strip())


def test_chunk_pages_preserves_metadata_and_unique_ids():
    pages = [
        ExtractedPage(page_number=1, text="Summary\n\nExperienced ML Engineer. " * 30),
        ExtractedPage(page_number=2, text="Education\n\nB.S. in Computer Science."),
    ]

    records = chunk_pages(
        pages=pages,
        document_id="doc-uuid-123",
        filename="alice_resume.pdf",
        chunk_size=700,
        chunk_overlap=100,
    )

    assert len(records) >= 2
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert all(r["id"].startswith("doc-uuid-123_chunk_") for r in records)
    assert records[0]["metadata"] == {
        "document_id": "doc-uuid-123",
        "filename": "alice_resume.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }
    assert records[-1]["metadata"]["page_number"] == 2
    assert records[-1]["metadata"]["chunk_index"] == len(records) - 1
