import streamlit as st
import time

from chunking import chunk_pages
from citations import build_citations
from confidence import INSUFFICIENT_CONTEXT_MESSAGE, evaluate_confidence
from config import BM25_TOP_K, HYBRID_TOP_K, RERANK_TOP_K, RRF_K, VECTOR_TOP_K
from embedding_service import generate_embedding
from hybrid_retriever import retrieve_hybrid
from pdf_extractor import extract_pages_from_pdf
from reranker import rerank_candidates
from vector_store import generate_document_id, store_embeddings
from rag_service import build_cited_context, generate_answer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(
            135deg,
            #667eea 0%,
            #764ba2 100%
        );
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }

    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
    }

    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }

    .section-header {
        color: #667eea;
        font-size: 1.5rem;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #667eea;
        padding-bottom: 0.5rem;
    }

    .info-box {
        background-color: #e7f3ff;
        border-left: 4px solid #0066cc;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }

    .answer-box {
        background-color: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        border-radius: 5px;
        margin: 1rem 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "resume_uploaded" not in st.session_state:
    st.session_state.resume_uploaded = False

if "upload_status" not in st.session_state:
    st.session_state.upload_status = None

if "resume_filename" not in st.session_state:
    st.session_state.resume_filename = None

if "document_id" not in st.session_state:
    st.session_state.document_id = None

if "resume_text" not in st.session_state:
    st.session_state.resume_text = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>📄 AI Resume Assistant</h1>
        <p>
            Upload your resume and ask questions using AI-powered search
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR - UPLOAD RESUME
# --------------------------------------------------

st.sidebar.markdown("## 📤 Upload Resume")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Upload your resume in PDF format"
)


if uploaded_file is not None:

    process_button = st.sidebar.button(
        "📤 Process Resume",
        use_container_width=True
    )

    if process_button:

        with st.sidebar.status(
            "Processing...",
            expanded=True
        ) as status:

            try:

                # ------------------------------------------
                # READ PDF
                # ------------------------------------------

                st.write("📖 Reading PDF...")

                file_bytes = uploaded_file.getvalue()
                extraction = extract_pages_from_pdf(file_bytes)
                text = extraction.full_text

                st.write(
                    f"✅ Extracted text from {extraction.total_pages} pages"
                )


                # ------------------------------------------
                # CHUNK TEXT
                # ------------------------------------------

                st.write("✂️ Chunking text...")

                document_id = generate_document_id()
                chunk_records = chunk_pages(
                    pages=extraction.pages,
                    document_id=document_id,
                    filename=uploaded_file.name,
                )
                chunks = [record["text"] for record in chunk_records]
                chunk_ids = [record["id"] for record in chunk_records]
                metadatas = [record["metadata"] for record in chunk_records]

                st.write(
                    f"✅ Created {len(chunks)} chunks"
                )


                # ------------------------------------------
                # GENERATE EMBEDDINGS
                # ------------------------------------------

                st.write("🔢 Generating embeddings...")

                embeddings = []

                progress_bar = st.progress(0)

                for i, chunk in enumerate(chunks):

                    vector = generate_embedding(chunk)

                    embeddings.append(vector)

                    progress_bar.progress(
                        (i + 1) / len(chunks)
                    )
                    time.sleep(2)
                

                st.write(
                    f"✅ Generated {len(embeddings)} embeddings"
                )


                # ------------------------------------------
                # STORE IN CHROMADB
                # ------------------------------------------

                st.write(
                    "💾 Storing in vector database..."
                )

                store_embeddings(
                    chunks=chunks,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    ids=chunk_ids,
                    document_id=document_id,
                    filename=uploaded_file.name,
                )

                st.write(
                    "✅ Stored successfully"
                )


                # ------------------------------------------
                # SAVE SESSION STATE
                # ------------------------------------------

                st.session_state.resume_uploaded = True
                st.session_state.upload_status = "success"
                st.session_state.document_id = document_id
                st.session_state.resume_filename = uploaded_file.name
                st.session_state.resume_text = text
                st.session_state.chunks = chunks


                status.update(
                    label="✅ Processing Complete",
                    state="complete"
                )


            except Exception as e:

                st.session_state.upload_status = "error"

                status.update(
                    label="❌ Processing Failed",
                    state="error"
                )

                st.error(
                    f"Error processing file: {str(e)}"
                )


# --------------------------------------------------
# UPLOAD STATUS
# --------------------------------------------------

if st.session_state.resume_uploaded:

    st.sidebar.markdown("---")

    st.sidebar.success(
        f"✅ **Resume Uploaded**\n\n"
        f"📄 {st.session_state.resume_filename}"
    )

    st.sidebar.info(
        f"📊 Chunks: {len(st.session_state.chunks)}"
    )


# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------

col1, col2 = st.columns([2, 1])


# ==================================================
# LEFT COLUMN
# ==================================================

with col1:

    st.markdown(
        '<h2 class="section-header">❓ Ask Questions</h2>',
        unsafe_allow_html=True
    )


    # ----------------------------------------------
    # IF RESUME IS UPLOADED
    # ----------------------------------------------

    if st.session_state.resume_uploaded:

        st.markdown(
            """
            <div class="info-box">
                <strong>💡 Tip:</strong>
                Ask questions about your resume, such as
                "What are my main skills?" or
                "What companies have I worked for?"
            </div>
            """,
            unsafe_allow_html=True
        )


        # ------------------------------------------
        # QUESTION INPUT
        # ------------------------------------------

        question = st.text_input(
            "Enter your question:",
            placeholder="E.g., What are my technical skills?",
            help="Type a question about your resume"
        )


        # ------------------------------------------
        # SEARCH AND ANSWER
        # ------------------------------------------

        if question:

            search_button = st.button(
                "🔍 Search & Answer",
                use_container_width=True
            )


            if search_button:

                with st.spinner("🤖 Thinking..."):

                    try:

                        # ----------------------------------
                        # QUESTION EMBEDDING
                        # ----------------------------------

                        question_embedding = generate_embedding(
                            question
                        )


                        # ----------------------------------
                        # HYBRID SEARCH & RERANKING
                        # ----------------------------------

                        hybrid_candidates = retrieve_hybrid(
                            query=question,
                            query_embedding=question_embedding,
                            document_id=st.session_state.document_id,
                            vector_top_k=VECTOR_TOP_K,
                            bm25_top_k=BM25_TOP_K,
                            hybrid_top_k=HYBRID_TOP_K,
                            rrf_k=RRF_K,
                        )

                        reranked = rerank_candidates(
                            query=question,
                            candidates=hybrid_candidates,
                            top_k=RERANK_TOP_K,
                        )

                        confidence = evaluate_confidence(
                            query=question,
                            candidates=reranked,
                        )


                        # ----------------------------------
                        # CHECK CONFIDENCE & CONTEXT
                        # ----------------------------------

                        if not confidence.is_sufficient:

                            st.warning(
                                f"⚠️ {INSUFFICIENT_CONTEXT_MESSAGE}"
                            )

                        else:

                            context = build_cited_context(
                                reranked
                            )

                            # ------------------------------
                            # GENERATE AI ANSWER
                            # ------------------------------

                            answer = generate_answer(
                                question,
                                context
                            )

                            citations = build_citations(reranked)


                            # ------------------------------
                            # DISPLAY ANSWER
                            # ------------------------------

                            st.markdown(
                                """
                                <div class="answer-box">
                                    <h3>✨ Answer</h3>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            st.markdown(answer)


                            # ------------------------------
                            # SOURCE CITATIONS & CONTEXT
                            # ------------------------------

                            st.markdown("**📌 Sources:**")
                            for src in citations:
                                st.markdown(
                                    f"- `{src.filename or 'resume.pdf'}` — "
                                    f"Page {src.page_number or '?'}, "
                                    f"Chunk {src.chunk_index if src.chunk_index is not None else '?'}"
                                )

                            with st.expander(
                                "📚 View Source Context",
                                expanded=False
                            ):

                                st.markdown(
                                    "**Relevant sections from your resume:**"
                                )


                                for i, src in enumerate(
                                    citations,
                                    1
                                ):

                                    st.markdown(
                                        f"**Chunk {i} "
                                        f"({src.filename or 'resume.pdf'}, "
                                        f"Page {src.page_number or '?'}, "
                                        f"Index {src.chunk_index if src.chunk_index is not None else '?'}):**"
                                    )

                                    st.text(src.text)

                                    st.divider()


                    except Exception as e:

                        st.error(
                            f"❌ Error generating answer: {str(e)}"
                        )


    # ----------------------------------------------
    # IF RESUME NOT UPLOADED
    # ----------------------------------------------

    else:

        st.markdown(
            """
            <div class="info-box">
                <strong>📌 Getting Started:</strong><br><br>
                1. Upload a PDF resume using the sidebar<br>
                2. Wait for processing to complete<br>
                3. Ask questions about your resume<br>
                4. Get AI-powered answers instantly
            </div>
            """,
            unsafe_allow_html=True
        )


# ==================================================
# RIGHT COLUMN
# ==================================================

with col2:

    st.markdown(
        '<h2 class="section-header">ℹ️ About</h2>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        ### How it Works

        1. **Upload** - Submit your PDF resume
        2. **Process** - Text is chunked and embedded
        3. **Store** - Embeddings saved in vector DB
        4. **Query** - Ask questions about your resume
        5. **Answer** - AI generates contextual responses

        ### Tech Stack

        - 📚 **ChromaDB** - Vector database
        - 🔢 **Google Embeddings** - Text embeddings
        - 🤖 **Gemini** - Answer generation
        - ⚡ **Streamlit** - UI framework
        """
    )

    st.markdown("---")

    st.markdown(
        """
        ### Tips

        - Be specific with questions
        - Use resume keywords
        - Ask follow-up questions
        - Review source context
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <p style='text-align: center; color: #666;'>
        AI Resume Assistant © 2024 | Powered by Google AI
    </p>
    """,
    unsafe_allow_html=True
)