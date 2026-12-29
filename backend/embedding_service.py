from typing import Any
from google import genai

from config import EMBEDDING_MODEL, GEMINI_API_KEY


class GeminiServiceError(Exception):
    """Raised when an external Gemini API call fails or is misconfigured."""


_client: genai.Client | None = None


def get_genai_client() -> genai.Client:
    """Return a lazily initialized Google GenAI client."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise GeminiServiceError("GEMINI_API_KEY is not configured.")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def generate_embedding(
    text: str,
    client: Any | None = None,
    model: str = EMBEDDING_MODEL,
) -> list[float]:
    """Generate a dense embedding vector for the given text using Gemini."""
    if not text or not text.strip():
        raise ValueError("Cannot generate embedding for empty text.")

    active_client = client or get_genai_client()
    try:
        response = active_client.models.embed_content(
            model=model,
            contents=text,
        )
        embeddings = getattr(response, "embeddings", None)
        if not embeddings or not getattr(embeddings[0], "values", None):
            raise GeminiServiceError("Gemini embedding response returned no vector values.")
        return list(embeddings[0].values)
    except GeminiServiceError:
        raise
    except Exception as exc:
        raise GeminiServiceError(f"Gemini embedding generation failed: {exc}") from exc
