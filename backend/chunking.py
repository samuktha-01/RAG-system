from typing import Any

from config import CHUNK_OVERLAP, CHUNK_SIZE


class RecursiveCharacterTextSplitter:
    """Split text recursively along paragraph, line, sentence, and word boundaries."""

    DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators if separators is not None else list(self.DEFAULT_SEPARATORS)

    def split_text(self, text: str) -> list[str]:
        """Split input text into overlapping chunks respecting natural boundaries."""
        if not text or not text.strip():
            return []

        stripped = text.strip()
        if len(stripped) <= self.chunk_size:
            return [stripped]

        raw_chunks = self._split_recursive(stripped, self.separators)
        return self._deduplicate(raw_chunks)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        final_chunks: list[str] = []
        separator = separators[-1]
        remaining_separators: list[str] = []

        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator = candidate
                remaining_separators = separators[idx + 1 :]
                break

        splits = self._split_with_separator(text, separator)

        good_splits: list[str] = []
        for piece in splits:
            if len(piece) <= self.chunk_size:
                good_splits.append(piece)
            else:
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits))
                    good_splits = []
                if remaining_separators:
                    final_chunks.extend(self._split_recursive(piece, remaining_separators))
                else:
                    final_chunks.extend(self._hard_split(piece))

        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits))

        return final_chunks

    @staticmethod
    def _split_with_separator(text: str, separator: str) -> list[str]:
        if separator == "":
            return list(text)
        parts = text.split(separator)
        result: list[str] = []
        for idx, part in enumerate(parts):
            piece = part if idx == len(parts) - 1 else part + separator
            if piece.strip():
                result.append(piece.strip())
        return result

    def _merge_splits(self, splits: list[str]) -> list[str]:
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for part in splits:
            part_len = len(part)
            join_len = 1 if current_parts else 0
            if current_parts and current_len + join_len + part_len > self.chunk_size:
                chunk = " ".join(current_parts).strip()
                if chunk:
                    chunks.append(chunk)

                # Retain trailing parts up to chunk_overlap
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev in reversed(current_parts):
                    added = len(prev) + (1 if overlap_parts else 0)
                    if overlap_len + added > self.chunk_overlap:
                        break
                    overlap_parts.insert(0, prev)
                    overlap_len += added

                if not overlap_parts and self.chunk_overlap > 0 and chunk:
                    tail = chunk[-self.chunk_overlap :].strip()
                    if tail and len(tail) + 1 + part_len <= self.chunk_size:
                        overlap_parts = [tail]
                        overlap_len = len(tail)

                current_parts = overlap_parts
                current_len = overlap_len

            current_parts.append(part)
            current_len += (1 if len(current_parts) > 1 else 0) + part_len

        if current_parts:
            chunk = " ".join(current_parts).strip()
            if chunk:
                chunks.append(chunk)

        return chunks

    def _hard_split(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + self.chunk_size >= len(text):
                break
        return chunks

    @staticmethod
    def _deduplicate(chunks: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for chunk in chunks:
            if chunk and chunk not in seen:
                seen.add(chunk)
                unique.append(chunk)
        return unique


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split raw text into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def chunk_pages(
    pages: list[Any],
    document_id: str,
    filename: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Chunk extracted PDF pages while preserving page numbers and document metadata.

    Args:
        pages: List of ExtractedPage objects or dicts with 'page_number' and 'text'.
        document_id: Unique UUID string identifying the parent document.
        filename: Original uploaded filename.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        List of dicts with 'id', 'text', and 'metadata' keys.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunk_records: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    chunk_index = 0

    for page in pages:
        page_number = page.page_number if hasattr(page, "page_number") else page["page_number"]
        page_text = page.text if hasattr(page, "text") else page["text"]

        for piece in splitter.split_text(page_text):
            if piece in seen_texts:
                continue
            seen_texts.add(piece)
            chunk_records.append(
                {
                    "id": f"{document_id}_chunk_{chunk_index}",
                    "text": piece,
                    "metadata": {
                        "document_id": document_id,
                        "filename": filename,
                        "page_number": int(page_number),
                        "chunk_index": chunk_index,
                    },
                }
            )
            chunk_index += 1

    return chunk_records
