from typing import Any

from config import LLM_MODEL
from embedding_service import GeminiServiceError, get_genai_client


def build_context(chunks: list[str]) -> str:
    """Combine retrieved non-empty resume chunks into a single prompt context."""
    cleaned = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
    return "\n\n".join(cleaned)


def build_prompt(question: str, context: str) -> str:
    """Construct the grounded AI Resume Assistant prompt."""
    return f"""You are an AI Resume Assistant.

Answer the user's question using only the information
provided in the resume context.

Resume Context:
{context}

Question:
{question}

If the answer is not available in the resume context,
say that the information is not available in the resume.
"""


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
        if not answer_text:
            raise GeminiServiceError("Gemini returned an empty response.")
        return answer_text
    except GeminiServiceError:
        raise
    except Exception as exc:
        raise GeminiServiceError(f"Gemini answer generation failed: {exc}") from exc
