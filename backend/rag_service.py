from typing import Any

from config import LLM_MODEL
from embedding_service import GeminiServiceError, get_genai_client

SYSTEM_PROMPT_TEMPLATE = """You are an AI Resume Assistant.

Rules:
1. Answer the user's question using ONLY the information provided in the Resume Context below.
2. Clearly distinguish between explicitly stated facts in the resume and any reasonable interpretation (prefer quoting or referencing exact details).
3. Do NOT fabricate, assume, or extrapolate skills, dates, companies, salaries, or qualifications not present in the context.
4. When citing evidence, reference the page and chunk number shown in the context when available.
5. If the answer is not available in the Resume Context, state clearly that the information is not available in the uploaded resume.

Resume Context:
{context}

Question:
{question}
"""


def build_context(chunks: list[str]) -> str:
    """Combine retrieved non-empty resume chunks into a single prompt context."""
    cleaned = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
    return "\n\n".join(cleaned)


def build_cited_context(candidates: list[dict[str, Any]]) -> str:
    """Format retrieved/reranked candidates with page and chunk labels for grounded generation."""
    blocks: list[str] = []
    for item in candidates:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        filename = meta.get("filename", "resume.pdf")
        page = meta.get("page_number", "?")
        chunk_idx = meta.get("chunk_index", "?")
        blocks.append(f"[Source: {filename} | Page {page} | Chunk {chunk_idx}]\n{text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, context: str) -> str:
    """Construct the grounded AI Resume Assistant prompt."""
    return SYSTEM_PROMPT_TEMPLATE.format(context=context, question=question)


def generate_answer(
    question: str,
    context: str,
    client: Any | None = None,
    model: str = LLM_MODEL,
) -> str:
    """Generate a grounded answer from Gemini using retrieved resume context."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not context or not context.strip():
        raise ValueError("Context cannot be empty.")

    active_client = client or get_genai_client()
    prompt = build_prompt(question=question.strip(), context=context)

    try:
        response = active_client.models.generate_content(
            model=model,
            contents=prompt,
        )
        answer_text = getattr(response, "text", None)
        if not isinstance(answer_text, str) or not answer_text.strip():
            raise GeminiServiceError("Gemini returned an empty or malformed response.")
        return answer_text.strip()
    except GeminiServiceError:
        raise
    except Exception as exc:
        raise GeminiServiceError(f"Gemini answer generation failed: {exc}") from exc
