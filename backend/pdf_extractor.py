from dataclasses import dataclass
import re
import pymupdf as fitz


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class EmptyPDFError(PDFExtractionError):
    """Raised when the PDF file is empty or has zero pages."""


class CorruptedPDFError(PDFExtractionError):
    """Raised when the PDF is malformed, unreadable, or lacks a valid PDF header."""


class PasswordProtectedPDFError(PDFExtractionError):
    """Raised when the PDF is encrypted or requires a password."""


class ScannedPDFError(PDFExtractionError):
    """Raised when the PDF contains no extractable text (e.g., scanned images)."""


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted and cleaned text for a single PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result of extracting text from a PDF document."""

    total_pages: int
    non_empty_pages: int
    empty_pages: int
    pages: list[ExtractedPage]

    @property
    def full_text(self) -> str:
        """Return combined cleaned text across all non-empty pages."""
        return "\n\n".join(page.text for page in self.pages)


def clean_text(text: str) -> str:
    """Normalize line endings and whitespace in extracted PDF text."""
    if not text:
        return ""
    normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pages_from_pdf(file_bytes: bytes) -> PDFExtractionResult:
    """Extract and clean text page-by-page from raw PDF bytes using PyMuPDF.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        PDFExtractionResult containing page counts and cleaned non-empty pages.

    Raises:
        EmptyPDFError: If the byte payload is empty or the PDF has 0 pages.
        CorruptedPDFError: If the PDF header is invalid or PyMuPDF fails to parse it.
        PasswordProtectedPDFError: If the PDF is encrypted / password-protected.
        ScannedPDFError: If no extractable text exists on any page.
    """
    if not file_bytes:
        raise EmptyPDFError("Uploaded PDF file is empty.")

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise CorruptedPDFError("Invalid PDF signature: file does not start with %PDF-.")

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError(f"Unable to open PDF document: {exc}") from exc

    try:
        if doc.is_encrypted or doc.needs_pass:
            raise PasswordProtectedPDFError(
                "Password-protected or encrypted PDFs are not supported."
            )

        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyPDFError("PDF document contains zero pages.")

        extracted_pages: list[ExtractedPage] = []
        empty_pages = 0

        for index in range(total_pages):
            page = doc.load_page(index)
            raw_text = page.get_text("text") or ""
            cleaned = clean_text(raw_text)
            if not cleaned:
                empty_pages += 1
                continue
            extracted_pages.append(
                ExtractedPage(page_number=index + 1, text=cleaned)
            )

        if not extracted_pages:
            raise ScannedPDFError(
                "No extractable text found in PDF. The document may be a scanned or image-only PDF."
            )

        return PDFExtractionResult(
            total_pages=total_pages,
            non_empty_pages=len(extracted_pages),
            empty_pages=empty_pages,
            pages=extracted_pages,
        )
    finally:
        doc.close()
