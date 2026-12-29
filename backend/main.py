import logging
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from chunking import chunk_pages
from config import TOP_K
from embedding_service import GeminiServiceError, generate_embedding
from logging_config import get_logger, log_event
from pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    PDFExtractionError,
    PasswordProtectedPDFError,
    ScannedPDFError,
    extract_pages_from_pdf,
)
from rag_service import build_context, generate_answer
from schemas import (
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    UploadResponse,
)
from validators import validate_and_read_pdf
from vector_store import (
    DocumentNotFoundError,
    VectorStoreError,
    generate_document_id,
    search_embeddings,
    store_embeddings,
)

logger = get_logger("rag_system.api")

app = FastAPI(title="AI Resume Assistant API", version="1.1.0")


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException) -> JSONResponse:
    """Return consistent JSON error payloads for HTTP exceptions."""
    payload = ErrorResponse(
        error="http_error",
        detail=str(exc.detail),
        status_code=exc.status_code,
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump())


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, exc: RequestValidationError) -> JSONResponse:
    """Return consistent 422 JSON error payloads for request validation errors."""
    payload = ErrorResponse(
        error="validation_error",
        detail="Request validation failed.",
        status_code=422,
        extra={"errors": exc.errors()},
    )
    return JSONResponse(status_code=422, content=payload.model_dump())


@app.get("/", response_model=HealthResponse)
def home() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(message="AI Resume Assistant API is running")


@app.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_resume(file: UploadFile = File(...)) -> UploadResponse:
    """Validate, extract, chunk, embed, and store an uploaded PDF resume."""
    file_bytes = await validate_and_read_pdf(file)
    filename = (file.filename or "resume.pdf").strip()

    try:
        extraction = extract_pages_from_pdf(file_bytes)
    except EmptyPDFError as exc:
        log_event(logger, logging.WARNING, "upload_empty_pdf", status_code=400)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (CorruptedPDFError, PasswordProtectedPDFError) as exc:
        log_event(logger, logging.WARNING, "upload_invalid_pdf", status_code=400, error_type=type(exc).__name__)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ScannedPDFError as exc:
        log_event(logger, logging.WARNING, "upload_scanned_pdf", status_code=422)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PDFExtractionError as exc:
        log_event(logger, logging.ERROR, "upload_extraction_error", status_code=500)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    document_id = generate_document_id()
    chunk_records = chunk_pages(
        pages=extraction.pages,
        document_id=document_id,
        filename=filename,
    )
    if not chunk_records:
        raise HTTPException(status_code=422, detail="No text chunks could be created from PDF.")

    chunks = [record["text"] for record in chunk_records]
    chunk_ids = [record["id"] for record in chunk_records]
    metadatas = [record["metadata"] for record in chunk_records]

    try:
        embeddings = [generate_embedding(chunk) for chunk in chunks]
    except GeminiServiceError as exc:
        log_event(
            logger,
            logging.ERROR,
            "embedding_generation_failed",
            document_id=document_id,
            status_code=502,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        store_embeddings(
            chunks=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=chunk_ids,
            document_id=document_id,
            filename=filename,
        )
    except VectorStoreError as exc:
        log_event(
            logger,
            logging.ERROR,
            "vector_store_write_failed",
            document_id=document_id,
            status_code=503,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    log_event(
        logger,
        logging.INFO,
        "resume_uploaded",
        document_id=document_id,
        total_pages=extraction.total_pages,
        total_chunks=len(chunks),
        status_code=201,
    )

    return UploadResponse(
        document_id=document_id,
        filename=filename,
        status="processed",
        total_pages=extraction.total_pages,
        total_chunks=len(chunks),
    )


def _execute_document_query(document_id: str, question: str) -> QueryResponse:
    """Run isolated RAG retrieval and answer generation for a specific document_id."""
    cleaned_doc_id = document_id.strip()
    cleaned_question = question.strip()

    if not cleaned_doc_id:
        raise HTTPException(status_code=400, detail="document_id must not be empty.")
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="question must not be empty.")

    try:
        query_embedding = generate_embedding(cleaned_question)
    except GeminiServiceError as exc:
        log_event(
            logger,
            logging.ERROR,
            "query_embedding_failed",
            document_id=cleaned_doc_id,
            status_code=502,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        results = search_embeddings(
            query_embedding=query_embedding,
            top_k=TOP_K,
            document_id=cleaned_doc_id,
        )
    except DocumentNotFoundError as exc:
        log_event(
            logger,
            logging.WARNING,
            "document_not_found",
            document_id=cleaned_doc_id,
            status_code=404,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VectorStoreError as exc:
        log_event(
            logger,
            logging.ERROR,
            "vector_store_query_failed",
            document_id=cleaned_doc_id,
            status_code=503,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    ids = (results.get("ids") or [[]])[0]

    context = build_context(documents)
    if not context:
        raise HTTPException(
            status_code=404,
            detail=f"No relevant chunks found for document '{cleaned_doc_id}'.",
        )

    try:
        answer = generate_answer(cleaned_question, context)
    except GeminiServiceError as exc:
        log_event(
            logger,
            logging.ERROR,
            "answer_generation_failed",
            document_id=cleaned_doc_id,
            status_code=502,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    sources: list[SourceChunk] = []
    for idx, chunk_text_value in enumerate(documents):
        meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
        chunk_id = ids[idx] if idx < len(ids) else None
        sources.append(
            SourceChunk(
                chunk_id=chunk_id,
                page_number=meta.get("page_number"),
                chunk_index=meta.get("chunk_index"),
                text=chunk_text_value,
            )
        )

    log_event(
        logger,
        logging.INFO,
        "document_queried",
        document_id=cleaned_doc_id,
        retrieved_chunks=len(documents),
        status_code=200,
    )

    return QueryResponse(
        document_id=cleaned_doc_id,
        question=cleaned_question,
        context=documents,
        answer=answer,
        sources=sources,
    )


@app.post("/documents/{document_id}/query", response_model=QueryResponse)
def query_document(document_id: str, payload: QueryRequest) -> QueryResponse:
    """Query a specific uploaded resume using its unique document_id."""
    return _execute_document_query(document_id=document_id, question=payload.question)


@app.post("/search", response_model=QueryResponse)
def search_resume(
    question: str = Query(..., min_length=1, max_length=2000),
    document_id: str = Query(..., min_length=1),
) -> QueryResponse:
    """Backward-compatible search endpoint requiring an explicit document_id."""
    return _execute_document_query(document_id=document_id, question=question)
