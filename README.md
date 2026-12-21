# AI Resume Assistant (RAG System)

A Retrieval-Augmented Generation (RAG) application for uploading PDF resumes, indexing their content into a persistent vector database, and answering natural-language questions grounded strictly in the uploaded resume text.

---

## Project Overview

### What the Project Does
**AI Resume Assistant** extracts text from PDF resumes, splits the text into fixed-size chunks, generates vector embeddings using Google's `gemini-embedding-001` model, stores those embeddings in a local ChromaDB collection, and answers user questions by retrieving the most relevant resume chunks and passing them as context to Google's `gemini-3.5-flash` model.

The repository provides two independent entry points over the same core RAG pipeline:
1. **FastAPI REST API** (`backend/main.py`) for programmatic PDF ingestion and question answering.
2. **Streamlit Web Application** (`backend/streamlit_app.py`) for interactive PDF upload, progress tracking, Q&A, and source-chunk inspection.

### Problem It Solves & Why RAG Is Used
Resumes vary widely in layout and length, and passing an entire document into an LLM prompt on every query increases token usage and can dilute focus. By using **Retrieval-Augmented Generation (RAG)**:
- Only the top-`k` (`k = 3`) semantically relevant chunks are retrieved per query and injected into the prompt.
- The LLM is explicitly instructed to answer **only** from the retrieved resume context and to state when information is unavailable, reducing hallucinations.
- Embeddings are persisted locally in ChromaDB (`./chroma_db`), avoiding re-embedding the document for every question.

---

## Key Features

- **PDF Resume Ingestion:** Upload `.pdf` resumes via the Streamlit UI or `POST /upload` API endpoint, with page-by-page text extraction using `PyPDF2.PdfReader`.
- **Fixed-Size Text Chunking:** Splits extracted resume text into 500-character segments (`chunk_text`).
- **Google GenAI Embeddings:** Generates dense vector representations using `gemini-embedding-001` via the `google-genai` SDK.
- **Persistent Vector Storage:** Stores document chunks and embeddings in a local ChromaDB `PersistentClient` (`./chroma_db`, collection `resume_collection`).
- **Semantic Top-K Retrieval:** Converts user questions into embeddings and queries ChromaDB for the top 3 matching chunks (`top_k=3`).
- **Grounded Answer Generation:** Uses `gemini-3.5-flash` with a constrained prompt so answers rely solely on retrieved resume context.
- **Source Context Attribution:** Returns retrieved chunks in the `/search` API response and displays them in an expandable **View Source Context** panel in Streamlit.
- **Dual Interface:** Supports both a REST API (FastAPI + Uvicorn) and an interactive web UI (Streamlit).

---

## Technology Stack

| Category | Technology | Usage in Repository |
| :--- | :--- | :--- |
| **Programming Language** | Python | Core backend, services, API, and UI |
| **Backend Framework** | FastAPI, Uvicorn | REST API (`backend/main.py`) and ASGI server (`requirements.txt`) |
| **Frontend Framework** | Streamlit | Interactive web UI (`backend/streamlit_app.py`) |
| **LLM Provider & Model** | Google GenAI (`google-genai`), `gemini-3.5-flash` | Grounded answer generation (`backend/rag_service.py`) |
| **Embedding Model** | Google GenAI (`google-genai`), `gemini-embedding-001` | Chunk and query vector embeddings (`backend/embedding_service.py`) |
| **Vector Database** | ChromaDB (`chromadb`) | Persistent local vector storage and similarity search (`backend/vector_store.py`) |
| **Document Processing** | PyPDF2 (`PdfReader`) | Page-by-page PDF text extraction (`backend/main.py`, `backend/streamlit_app.py`) |
| **API Utilities** | `python-multipart` | Multipart file upload support for FastAPI (`requirements.txt`) |
| **Configuration** | `python-dotenv` | Loading `GEMINI_API_KEY` from `.env` (`embedding_service.py`, `rag_service.py`) |

---

## RAG Architecture & Data Flow

The application implements a modular RAG pipeline across dedicated service files. Both `main.py` and `streamlit_app.py` orchestrate these modules directly (the Streamlit app calls the Python service functions directly rather than making HTTP requests to FastAPI).

```
┌──────────────────────────────────────────────────────────────────────┐
│                        1. DOCUMENT INGESTION                         │
│  FastAPI POST /upload (main.py)  OR  Streamlit UI (streamlit_app.py) │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ PDF file
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     2. TEXT EXTRACTION & CHUNKING                    │
│  PyPDF2.PdfReader -> page.extract_text() -> chunk_text(chunk_size=500│
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ list[str] chunks (non-overlapping)
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                       3. EMBEDDING GENERATION                        │
│  generate_embedding(chunk) -> gemini-embedding-001 (google-genai)    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ list[list[float]] vectors
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                         4. VECTOR STORAGE                            │
│  store_embeddings() -> ChromaDB PersistentClient ("resume_collection")│
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                        5. QUERY & RETRIEVAL                          │
│  User Question -> generate_embedding(question) -> search_embeddings() │
│  ChromaDB collection.query(..., n_results=3) -> top 3 chunks         │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ "\n\n".join(relevant_chunks)
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      6. PROMPT & ANSWER GENERATION                   │
│  generate_answer(question, context) -> gemini-3.5-flash              │
│  Returns grounded answer + retrieved source chunks                   │
└──────────────────────────────────────────────────────────────────────┘
```

### Component-by-Component Details

1. **Document Ingestion & Supported Formats:** Accepts PDF files only (`type=["pdf"]` in Streamlit; `UploadFile = File(...)` parsed by `PdfReader` in FastAPI).
2. **Text Extraction:** Iterates through `reader.pages` with `PyPDF2.PdfReader` and concatenates non-empty `page.extract_text()` strings. No text cleaning or normalization is applied.
3. **Chunking & Overlap Strategy:** `chunk_text(text, chunk_size=500)` slices `text[i:i + chunk_size]` with step `chunk_size` (non-overlapping, 0-character overlap).
4. **Embedding Generation:** `generate_embedding(text)` calls `client.models.embed_content(model="gemini-embedding-001", contents=text)` and returns `response.embeddings[0].values`. In `streamlit_app.py`, a `time.sleep(2)` pause is placed between chunk embedding requests while updating `st.progress`.
5. **Vector Database & Storage:** `chromadb.PersistentClient(path="./chroma_db")` initializes or loads the `"resume_collection"` collection. `store_embeddings(chunks, embeddings)` stores chunks with sequential IDs `chunk_0`, `chunk_1`, ..., `chunk_{n-1}`.
6. **Similarity Search & Retrieval Strategy:** `search_embeddings(query_embedding, top_k=3)` executes `collection.query(query_embeddings=[query_embedding], n_results=top_k)` and extracts `results["documents"][0]`.
7. **Context Construction & Prompt Engineering:** Retrieved chunks are joined with `"\n\n".join(relevant_chunks)` and injected into a prompt in `generate_answer(question, context)` that instructs `gemini-3.5-flash` to act as an AI Resume Assistant and answer strictly from the provided context.
8. **Source Attribution:** Both `/search` and the Streamlit UI expose the exact retrieved chunks (`relevant_chunks`) alongside the generated answer.

---

## Repository Structure & Module Breakdown

```text
RAG-system/
└── backend/
    ├── .env                  # Local environment variables (gitignored; contains GEMINI_API_KEY)
    ├── .gitignore            # Ignores venv/, .env, __pycache__/, *.pyc, chroma_db/
    ├── requirements.txt      # Python package dependencies
    ├── main.py               # FastAPI application entry point and REST endpoints
    ├── streamlit_app.py      # Streamlit web UI entry point
    ├── chunking.py           # Fixed-size text chunking utility
    ├── embedding_service.py  # Google GenAI embedding client and helper
    ├── vector_store.py       # ChromaDB persistent client, storage, and query helpers
    ├── rag_service.py        # Prompt construction and Gemini answer generation
    └── chroma_db/            # Local ChromaDB SQLite & vector index files (gitignored)
```

### Key Modules & Functions

| File | Symbol(s) | Responsibility |
| :--- | :--- | :--- |
| `backend/main.py` | `app`, `home()`, `upload_resume()`, `search_resume()` | Exposes FastAPI endpoints for health check, PDF upload/indexing, and RAG search. |
| `backend/streamlit_app.py` | Streamlit UI & `st.session_state` | Provides sidebar PDF upload, progress bar, question input, answer display, and source context expander. |
| `backend/chunking.py` | `chunk_text(text, chunk_size=500)` | Splits input text into a `list[str]` of 500-character non-overlapping chunks. |
| `backend/embedding_service.py` | `client`, `generate_embedding(text)` | Loads `GEMINI_API_KEY` via `dotenv`, initializes `genai.Client`, and generates embeddings with `gemini-embedding-001`. |
| `backend/vector_store.py` | `client`, `collection`, `store_embeddings(chunks, embeddings)`, `search_embeddings(query_embedding, top_k=3)` | Manages `PersistentClient(path="./chroma_db")` and `"resume_collection"` for adding and querying embeddings. |
| `backend/rag_service.py` | `client`, `generate_answer(question, context)` | Builds the grounded resume prompt and calls `gemini-3.5-flash` via `client.models.generate_content`. |

---

## API Reference (`backend/main.py`)

### `GET /`
Health check endpoint.
- **Response:**
  ```json
  {
    "message": "AI Resume Assistant API is running"
  }
  ```

### `POST /upload`
Uploads a PDF resume, extracts text, chunks it, generates embeddings, and stores them in ChromaDB.
- **Request:** `multipart/form-data` with field `file` (`UploadFile`, PDF).
- **Response:**
  ```json
  {
    "filename": "resume.pdf",
    "pages": 2,
    "text": "...",
    "chunks": ["..."],
    "chunk_count": 6,
    "embedding_count": 6
  }
  ```

### `POST /search`
Embeds a user question, retrieves the top 3 matching chunks from ChromaDB, and returns a Gemini-generated answer with source context.
- **Query Parameter:** `question` (`str`)
- **Response:**
  ```json
  {
    "question": "What are my technical skills?",
    "context": ["chunk 1...", "chunk 2...", "chunk 3..."],
    "answer": "..."
  }
  ```

---

## Configuration & Environment Variables

Environment variables are loaded from `backend/.env` using `python-dotenv` (`load_dotenv()`) in both `embedding_service.py` and `rag_service.py`.

| Variable | Required | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | Google Gemini API key used by `google.genai.Client` for `gemini-embedding-001` and `gemini-3.5-flash`. |

Create `backend/.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## Setup & Usage

All commands should be run from the `RAG-system/backend` directory so relative imports and `./chroma_db` resolve correctly.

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
The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### 3. Run the Streamlit Web UI
```bash
streamlit run streamlit_app.py
```

---

## Implementation Notes, Error Handling & Limitations

- **Error Handling & Validation:**
  - `streamlit_app.py` wraps both PDF processing/embedding and question answering in `try/except` blocks, surfacing errors via `st.error(...)` and updating `st.sidebar.status` / `st.session_state.upload_status`.
  - `streamlit_app.py` checks for empty retrieved context (`if not context:`) and displays a warning before calling `generate_answer`.
  - `main.py` relies on FastAPI's default exception handling and does not currently include custom `try/except` blocks or file-type validation beyond `PdfReader`.
- **Sequential Chunk IDs:** `store_embeddings` assigns IDs as `chunk_0`, `chunk_1`, etc. Uploading a new resume into the same persistent `./chroma_db` collection without clearing it may collide with existing IDs.
- **Rate-Limit Pacing:** `streamlit_app.py` includes `time.sleep(2)` between chunk embedding calls, whereas `main.py` embeds chunks sequentially without delay.
- **Testing Status:** There are currently no automated unit or integration tests in the repository.
