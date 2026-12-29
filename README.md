# AI Resume Assistant (RAG System)

A Retrieval-Augmented Generation (RAG) application for uploading PDF resumes, indexing their content into a persistent vector database with strict document-level isolation, and answering natural-language questions using **hybrid retrieval (ChromaDB vector search + BM25)**, **Reciprocal Rank Fusion (RRF)**, **reranking**, **confidence gating**, and **traceable source citations**.

---

## Project Overview

### What the Project Does
**AI Resume Assistant** extracts and cleans text page-by-page from PDF resumes using PyMuPDF, splits the text along natural paragraph/sentence boundaries with overlap, generates vector embeddings using Google's `gemini-embedding-001` model, and stores each chunk with a unique `document_id` and page/chunk metadata in ChromaDB.

When queried, the system:
1. Retrieves candidates independently from **ChromaDB vector search** and **BM25 keyword search**, both strictly scoped to the target `document_id`.
2. Combines and deduplicates candidates using **Reciprocal Rank Fusion (RRF)**.
3. **Reranks** the fused candidates using a lightweight query-chunk relevance scorer.
4. Evaluates **confidence thresholds** to detect insufficient context and prevent hallucinated answers.
5. Generates grounded answers with **Google `gemini-3.5-flash`** and returns **traceable source citations** (`filename`, `page_number`, `chunk_index`).

The repository provides two entry points over the same core pipeline:
1. **FastAPI REST API** (`backend/main.py`)
2. **Streamlit Web Application** (`backend/streamlit_app.py`)

---

## Key Features

- **Unique Document & Chunk Identification:** UUID `document_id` per uploaded resume and globally unique chunk IDs (`{document_id}_chunk_{chunk_index}`) with `document_id`, `filename`, `page_number`, and `chunk_index` metadata.
- **Document-Specific Hybrid Retrieval:** Combines semantic vector search (ChromaDB) and lexical keyword search (`rank-bm25`) filtered by `document_id`, fused via Reciprocal Rank Fusion (RRF). Never falls back to global retrieval when `document_id` is missing.
- **Lightweight Reranking:** Re-scores fused candidates using query-term coverage, bigram proximity, and normalized RRF/vector signals while preserving metadata.
- **Confidence Thresholds & Insufficient-Context Handling:** Evaluates candidate relevance against `CONFIDENCE_THRESHOLD` and declines to fabricate answers when the resume lacks supporting evidence (`insufficient_context: true`).
- **Traceable Source Citations:** Returns `filename`, `page_number`, `chunk_index`, `chunk_id`, and `score` for retrieved chunks in the API response and displays them below the answer in Streamlit.
- **Robust PDF Extraction (`PyMuPDF`):** Page-by-page extraction, whitespace cleaning, empty-page detection, and explicit error handling for corrupted, password-protected, empty, and scanned (no-text) PDFs.
- **Recursive Text Chunking:** `RecursiveCharacterTextSplitter` (`CHUNK_SIZE = 700`, `CHUNK_OVERLAP = 100`) with deduplication.
- **Offline & Live RAG Evaluation:** Standalone evaluation suite (`backend/evaluation/`) measuring Context Precision, Context Recall, Faithfulness, and Answer Relevancy.
- **Automated Test Suite (`pytest`):** Unit and FastAPI `TestClient` integration tests using isolated temporary ChromaDBs and mocked Gemini calls.

---

## Technology Stack

| Category | Technology | Usage in Repository |
| :--- | :--- | :--- |
| **Programming Language** | Python 3.12 | Core backend, retrieval, evaluation, UI, and tests |
| **Backend Framework** | FastAPI, Uvicorn | REST API (`backend/main.py`) and ASGI server |
| **Frontend Framework** | Streamlit | Interactive web UI (`backend/streamlit_app.py`) |
| **LLM Provider & Model** | Google GenAI (`google-genai`), `gemini-3.5-flash` | Grounded answer generation (`backend/rag_service.py`) |
| **Embedding Model** | Google GenAI (`google-genai`), `gemini-embedding-001` | Chunk and query vector embeddings (`backend/embedding_service.py`) |
| **Vector Database** | ChromaDB (`chromadb`) | Persistent local vector storage and metadata-filtered search |
| **Keyword Retrieval** | `rank-bm25` (`BM25Okapi`) | Document-scoped lexical retrieval (`backend/bm25_retriever.py`) |
| **Document Processing** | PyMuPDF (`pymupdf`) | Page-by-page PDF text extraction and validation (`backend/pdf_extractor.py`) |
| **Validation & Schemas** | Pydantic (`pydantic`), `python-multipart` | Request/response models (`backend/schemas.py`) and upload parsing |
| **Configuration** | `python-dotenv` | Environment-based configuration (`backend/config.py`, `backend/.env.example`) |
| **Testing** | `pytest`, `httpx` (via `TestClient`) | Automated unit and API integration tests (`backend/tests/`) |

---

## Phase 2 Architecture & Retrieval Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                        1. UPLOAD & INGESTION                         │
│  POST /upload -> validate_and_read_pdf() -> PyMuPDF extract & clean  │
│  -> RecursiveCharacterTextSplitter (700/100) -> gemini-embedding-001 │
│  -> ChromaDB PersistentClient ("resume_collection")                  │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                   2. DOCUMENT-ISOLATED HYBRID RETRIEVAL              │
│  Query -> generate_embedding(query)                                  │
│    ├── Vector Search (ChromaDB where={"document_id": doc_id}, k=5)   │
│    └── BM25 Search (BM25Okapi on doc_id chunks only, k=5)            │
│  -> Reciprocal Rank Fusion (RRF, k=60) -> top 5 unique candidates    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    3. RERANKING & CONFIDENCE GATING                  │
│  rerank_candidates() -> top 3 chunks (lexical + bigram + RRF signal) │
│  evaluate_confidence() -> if below CONFIDENCE_THRESHOLD:             │
│     return insufficient_context=True (no hallucinated answer/cites)  │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│               4. GROUNDED GENERATION & SOURCE CITATIONS              │
│  build_cited_context() -> gemini-3.5-flash -> build_citations()      │
│  Returns answer, context, sources (filename, page, chunk_index)      │
└──────────────────────────────────────────────────────────────────────┘
```

### How Each Stage Works
1. **Hybrid Retrieval (`bm25_retriever.py`, `hybrid_retriever.py`):** Vector search captures semantic similarity, while `BM25Okapi` captures exact technical terms (e.g., `FastAPI`, `PostgreSQL`, `PyTorch`). Both run strictly against chunks matching `document_id`. **Reciprocal Rank Fusion (RRF)** combines both ranked lists using $\text{RRF}(d) = \sum \frac{1}{k + \text{rank}(d)}$ ($k=60$) and deduplicates by `chunk_id`.
2. **Reranking (`reranker.py`):** Re-scores the fused candidates using query-term coverage, bigram proximity, and normalized RRF/vector signals. *Trade-off:* A neural cross-encoder (`sentence-transformers` + `torch`) was avoided to prevent ~2 GB+ dependency and CPU latency overhead; `RERANK_MODEL` is configurable if a cross-encoder is added later.
3. **Confidence Thresholds (`confidence.py`):** Checks whether retrieved chunks meet `CONFIDENCE_THRESHOLD` (`0.20` default) and contain meaningful query-term or strong semantic overlap. *Limitation:* Heuristic retrieval/rerank scores are **not** calibrated probabilities; threshold tuning depends on embedding and document characteristics.
4. **Source Citations (`citations.py`):** Constructs `SourceChunk` citations strictly from retrieved ChromaDB metadata (`filename`, `page_number`, `chunk_index`, `chunk_id`), never inventing unretrieved references.

---

## Repository Structure

```text
RAG-system/
├── README.md
└── backend/
    ├── .env.example          # Template for required & Phase 2 environment variables
    ├── .gitignore            # Ignores venv/, .env, __pycache__/, *.pyc, chroma_db/
    ├── requirements.txt      # Python dependencies
    ├── config.py             # Environment-based configuration
    ├── logging_config.py     # Structured JSON logger (no PII / resume text logged)
    ├── schemas.py            # Pydantic request, response, citation, error schemas
    ├── validators.py         # PDF upload validation (ext, MIME, size, signature)
    ├── pdf_extractor.py      # PyMuPDF extraction and text cleaning
    ├── chunking.py           # RecursiveCharacterTextSplitter and page-aware chunking
    ├── embedding_service.py  # Google GenAI embedding service
    ├── vector_store.py       # ChromaDB persistent client and metadata-filtered search
    ├── bm25_retriever.py     # Document-isolated BM25 keyword retrieval
    ├── hybrid_retriever.py   # Vector + BM25 RRF fusion
    ├── reranker.py           # Lightweight candidate reranker
    ├── confidence.py         # Confidence threshold & insufficient-context gating
    ├── citations.py          # Traceable source citation builder
    ├── rag_service.py        # Grounded Gemini prompt & answer generation
    ├── main.py               # FastAPI endpoints & exception handlers
    ├── streamlit_app.py      # Streamlit web UI
    ├── evaluation/           # Standalone RAG evaluation suite
    │   ├── dataset.json
    │   ├── metrics.py
    │   └── run_evaluation.py
    └── tests/                # Pytest suite (isolated tmp_path DB + mocked Gemini)
        ├── conftest.py
        ├── test_api.py
        ├── test_chunking.py
        ├── test_evaluation.py
        ├── test_hybrid_retrieval.py
        ├── test_pdf_extractor.py
        ├── test_rerank_confidence_citations.py
        └── test_vector_store.py
```

---

## API Reference (`backend/main.py`)

- **`GET /`** — Health check (`200 OK`).
- **`POST /upload`** — Validates and indexes a PDF resume, returning `UploadResponse` (`document_id`, `filename`, `status`, `total_pages`, `total_chunks`).
- **`POST /documents/{document_id}/query`** — Accepts `{"question": "..."}` and returns `QueryResponse` (`document_id`, `question`, `context`, `answer`, `sources`, `insufficient_context`, `confidence_score`).
- **`POST /search`** — Backward-compatible endpoint requiring `question` and `document_id` query parameters.

---

## Configuration & Environment Variables

See `backend/.env.example` for all supported variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `CHROMA_DB_PATH` | `./chroma_db` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `resume_collection` | ChromaDB collection name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `100` | Recursive chunking parameters |
| `VECTOR_TOP_K` / `BM25_TOP_K` | `5` / `5` | Per-retriever candidate counts |
| `HYBRID_TOP_K` / `RRF_K` | `5` / `60` | RRF fusion output count and constant |
| `RERANK_MODEL` / `RERANK_TOP_K` | `lightweight-lexical-hybrid` / `3` | Reranker configuration |
| `CONFIDENCE_THRESHOLD` / `MIN_CONTEXT_CHUNKS` | `0.20` / `1` | Insufficient-context gating thresholds |
| `MAX_UPLOAD_SIZE_BYTES` | `10485760` (10 MB) | Maximum PDF upload size |

---

## Setup, Testing & Evaluation

All commands should be run from `RAG-system/backend`.

### 1. Installation
```bash
cd RAG-system/backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Run Automated Tests (`pytest`)
Tests use isolated temporary ChromaDB directories and mocked Gemini API calls (no real `GEMINI_API_KEY` required):
```bash
pytest -v
```

### 3. Run RAG Evaluation
Run the standalone offline evaluation against synthetic resumes in `evaluation/dataset.json`:
```bash
python -m evaluation.run_evaluation
```
To evaluate with live Gemini embeddings and generation (requires `GEMINI_API_KEY` in `.env`):
```bash
python -m evaluation.run_evaluation --use-live-gemini
```
*(Optional: if `ragas` is installed separately, `evaluation/metrics.py` exposes `ragas_is_available()`, while keeping the runtime application free of any `ragas` dependency.)*
