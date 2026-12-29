from typing import Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""

    message: str


class UploadResponse(BaseModel):
    """Concise response returned after uploading and indexing a PDF resume."""

    document_id: str
    filename: str
    status: str
    total_pages: int
    total_chunks: int


class QueryRequest(BaseModel):
    """Request body for querying an uploaded resume document."""

    question: str = Field(..., min_length=1, max_length=2000, description="Question about the resume")


class SourceChunk(BaseModel):
    """Metadata and text snippet for a retrieved resume chunk."""

    chunk_id: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None
    text: str


class QueryResponse(BaseModel):
    """Response returned for a document-specific RAG query."""

    document_id: str
    question: str
    context: list[str]
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standardized error response schema."""

    error: str
    detail: str
    status_code: int
    extra: dict[str, Any] | None = None
