# AI Resume Assistant (RAG System)

A Retrieval-Augmented Generation (RAG) application for uploading PDF resumes, indexing their content into a persistent vector database with document-level isolation, and answering natural-language questions grounded strictly in the uploaded resume text.

---

## Project Overview

### What the Project Does
**AI Resume Assistant** extracts and cleans text page-by-page from PDF resumes using PyMuPDF, splits the text along natural paragraph/sentence boundaries with overlap, generates vector embeddings using Google's `gemini-embedding-001` model, stores each chunk with a unique `document_id` and rich metadata in a local ChromaDB collection, and answers user questions by retrieving only the chunks belonging to the requested resume and passing them to Google's `gemini-3.5-flash` model.

The repository provides two independent entry points over the same core RAG pipeline:
1. **FastAPI REST API** (`backend/main.py`) for validated PDF ingestion and document-isolated question answering.
2. **Streamlit Web Application** (`backend/streamlit_app.py`) for interactive PDF upload, progress tracking, Q&A, and source-chunk inspection.

### Problem It Solves & Why RAG Is Used
Resumes vary widely in layout and length, and passing an entire document into an LLM prompt on every query increases token usage and can dilute focus. By using **Retrieval-Augmented Generation (RAG)** with **document-level isolation**:
- Multiple resumes can be uploaded and stored in ChromaDB without ID collisions or cross-resume data leakage.
- Only the top-`k` (`k = 3`) semantically relevant chunks from the target `document_id` are retrieved per query and injected into the prompt.
- The LLM is explicitly instructed to answer **only** from the retrieved resume context and to state when information is unavailable, reducing hallucinations.
- Embeddings are persisted locally in ChromaDB (`./chroma_db`), preserving existing records across restarts.

---

## Key Features

- **Unique Document & Chunk Identification:** Assigns a UUID `document_id` per uploaded resume and globally unique chunk IDs (`{document_id}_chunk_{chunk_index}`), storing `document_id`, `filename`, `page_number`, and `chunk_index` in ChromaDB metadata.
- **Document-Specific Retrieval:** Filters ChromaDB queries by `where={"document_id": document_id}`, validates document existence (`404` if missing), and never falls back to global retrieval when `document_id` is omitted.
- **Robust PDF Extraction (`PyMuPDF`):** Page-by-page text extraction with page number preservation, whitespace normalization, empty-page detection, and explicit handling for corrupted, password-protected, empty, and scanned (no-text) PDFs.
- **Recursive Text Chunking with Overlap:** Uses `RecursiveCharacterTextSplitter` (`CHUNK_SIZE = 700`, `CHUNK_OVERLAP = 100`) to split along paragraph, line, sentence, and word boundaries while deduplicating identical chunks.
- **Strict API Validation & Error Handling:** Validates `.pdf` extension, MIME type, `%PDF-` signature, non-empty payload, and max upload size (`MAX_UPLOAD_SIZE_BYTES`), returning standardized JSON error responses (`400`, `404`, `413`, `415`, `422`, `502`, `503`).
- **Structured Logging:** Emits JSON operational logs (`backend/logging_config.py`) without exposing resume text or personal information.
- **Automated Test Suite (`pytest`):** 23 unit and API integration tests using `FastAPI TestClient`, isolated temporary ChromaDB directories, and mocked Gemini calls.

---

## Technology Stack

| Category | Technology | Usage in Repository |
| :--- | :--- | :--- |
| **Programming Language** | Python 3.12 | Core backend, services, API, UI, and tests |
| **Backend Framework** | FastAPI, Uvicorn | REST API (`backend/main.py`) and ASGI server |
| **Frontend Framework** | Streamlit | Interactive web UI (`backend/streamlit_app.py`) |
| **LLM Provider & Model** | Google GenAI (`google-genai`), `gemini-3.5-flash` | Grounded answer generation (`backend/rag_service.py`) |
| **Embedding Model** | Google GenAI (`google-genai`), `gemini-embedding-001` | Chunk and query vector embeddings (`backend/embedding_service.py`) |
| **Vector Database** | ChromaDB (`chromadb`) | Persistent local vector storage and metadata-filtered search (`backend/vector_store.py`) |
| **Document Processing** | PyMuPDF (`pymupdf`) | Page-by-page PDF text extraction and validation (`backend/pdf_extractor.py`) |
| **Validation & Schemas** | Pydantic (`pydantic`), `python-multipart` | Request/response models (`backend/schemas.py`) and multipart upload parsing |
| **Configuration** | `python-dotenv` | Environment-based configuration (`backend/config.py`) |
| **Testing** | `pytest`, `httpx` (via `TestClient`) | Automated unit and API integration tests (`backend/tests/`) |

---

## RAG Architecture & Data Flow

```
┌──────────────────────────────────────────────────────────────────────┐
│                        1. UPLOAD & VALIDATION                        │
│  POST /upload (main.py + validators.py) OR Streamlit (streamlit_app) │
│  Checks: .pdf ext, MIME type, non-empty, max size, %PDF- signature   │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ valid PDF bytes
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                  2. PDF EXTRACTION & TEXT CLEANING                   │
│  extract_pages_from_pdf() (PyMuPDF) -> clean_text() per page         │
│  Detects: empty, corrupted, password-protected, and scanned PDFs     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ list[ExtractedPage(page_number, text)]
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                3. RECURSIVE CHUNKING & METADATA TAGGING              │
│  chunk_pages() -> RecursiveCharacterTextSplitter (700 / 100 overlap) │
│  Assigns: {document_id}_chunk_{i} + {document_id, filename, page, i} │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ chunk records
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                  4. EMBEDDING & VECTOR STORAGE                       │
│  generate_embedding() (gemini-embedding-001)                         │
│  store_embeddings() -> ChromaDB PersistentClient ("resume_collection")│
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                   5. DOCUMENT-ISOLATED RETRIEVAL                     │
│  POST /documents/{document_id}/query  (or POST /search)              │
│  Validates document_exists(document_id) -> 404 if missing            │
│  collection.query(..., where={"document_id": document_id}, n=3)      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ top-k chunks for document_id only
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                 6. CONTEXT & GROUNDED GENERATION                     │
│  build_context(chunks) -> generate_answer(question, context)         │
│  gemini-3.5-flash -> returns answer + context + source metadata      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure & Module Breakdown

```text
RAG-system/
├── README.md
└── backend/
    ├── .env                  # Local environment variables (gitignored; GEMINI_API_KEY)
    ├── .gitignore            # Ignores venv/, .env, __pycache__/, *.pyc, chroma_db/
    ├── requirements.txt      # Python package dependencies
    ├── config.py             # Environment-based configuration constants
    ├── logging_config.py     # Structured JSON logger (no PII / resume text logged)
    ├── schemas.py            # Pydantic request, response, and error schemas
    ├── validators.py         # PDF upload validation (ext, MIME, size, signature)
    ├── pdf_extractor.py      # PyMuPDF extraction, text cleaning, custom exceptions
    ├── chunking.py           # RecursiveCharacterTextSplitter and page-aware chunking
    ├── embedding_service.py  # Lazy Google GenAI client & embedding generation
    ├── vector_store.py       # ChromaDB persistent client, unique IDs, filtered search
    ├── rag_service.py        # Context builder, prompt template, Gemini generation
    ├── main.py               # FastAPI application, endpoints, and exception handlers
    ├── streamlit_app.py      # Streamlit web UI entry point
    ├── chroma_db/            # Local ChromaDB SQLite & vector index (gitignored)
    └── tests/                # Pytest suite (isolated tmp_path DB + mocked Gemini)
        ├── conftest.py
        ├── test_api.py
        ├── test_chunking.py
        ├── test_pdf_extractor.py
        └── test_vector_store.py
```

---

## API Reference (`backend/main.py`)

### `GET /`
Health check endpoint.
- **Response (`200 OK`):**
  ```json
  {
    "message": "AI Resume Assistant API is running"
  }
  ```

### `POST /upload`
Validates and processes an uploaded PDF resume, returning concise indexing metadata.
- **Request:** `multipart/form-data` with field `file` (`UploadFile`, `.pdf`).
- **Response (`201 Created`):**
  ```json
  {
    "document_id": "550e8400-e29b-41d4-a716-446655440000",
    "filename": "resume.pdf",
    "status": "processed",
    "total_pages": 2,
    "total_chunks": 5
  }
  ```
- **Error Status Codes:** `400` (empty/corrupted/password-protected PDF), `413` (exceeds `MAX_UPLOAD_SIZE_BYTES`), `415` (non-PDF extension, MIME type, or signature), `422` (scanned PDF with no extractable text), `502` (Gemini API failure), `503` (ChromaDB failure).

### `POST /documents/{document_id}/query`
Queries a specific uploaded resume using its unique `document_id`.
- **Request Body (`application/json`):**
  ```json
  {
    "question": "What are the candidate's technical skills?"
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "document_id": "550e8400-e29b-41d4-a716-446655440000",
    "question": "What are the candidate's technical skills?",
    "context": ["..."],
    "answer": "...",
    "sources": [
      {
        "chunk_id": "550e8400-e29b-41d4-a716-446655440000_chunk_0",
        "page_number": 1,
        "chunk_index": 0,
        "text": "..."
      }
    ]
  }
  ```
- **Error Status Codes:** `404` (document not found), `422` (invalid/empty question), `502` (Gemini failure), `503` (ChromaDB failure).

### `POST /search`
Backward-compatible query endpoint requiring both `question` and `document_id` query parameters (never falls back to global retrieval).
- **Query Parameters:** `question` (`str`), `document_id` (`str`)
- **Response (`200 OK`):** Same `QueryResponse` schema as `POST /documents/{document_id}/query`.

---

## Configuration & Environment Variables

Configured in `backend/config.py` (loaded from `backend/.env` via `python-dotenv`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `CHROMA_DB_PATH` | `./chroma_db` | Path to persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `resume_collection` | ChromaDB collection name |
| `CHUNK_SIZE` | `700` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap characters between consecutive chunks |
| `TOP_K` | `3` | Number of chunks retrieved per query |
| `MAX_UPLOAD_SIZE_BYTES` | `10485760` (10 MB) | Maximum allowed PDF upload size |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `LLM_MODEL` | `gemini-3.5-flash` | Gemini generative model |

---

## Setup, Usage & Testing

All commands should be run from `RAG-system/backend`.

### 1. Install Dependencies
```bash
cd RAG-system/backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the FastAPI Backend
```bash
uvicorn main:app --reload
```
Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 3. Run the Streamlit Web UI
```bash
streamlit run streamlit_app.py
```

### 4. Run Automated Tests
Tests use isolated temporary ChromaDB directories and mocked Gemini calls (no real `GEMINI_API_KEY` required, and production `chroma_db/` is untouched):
```bash
pytest -v
```
