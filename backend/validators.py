from pathlib import Path
from fastapi import HTTPException, UploadFile

from config import MAX_UPLOAD_SIZE_BYTES

ALLOWED_MIME_TYPES: set[str] = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


async def validate_and_read_pdf(
    file: UploadFile,
    max_size_bytes: int | None = None,
) -> bytes:
    """Validate uploaded PDF extension, MIME type, size, and signature, then return bytes."""
    limit_bytes = MAX_UPLOAD_SIZE_BYTES if max_size_bytes is None else max_size_bytes
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a valid filename.")

    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Only .pdf files are accepted.",
        )

    content_type = (file.content_type or "").lower().strip()
    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{content_type}'. Expected application/pdf.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    if len(content) > limit_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {limit_bytes} bytes.",
        )

    if not content.lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="Invalid PDF file signature. Content does not appear to be a valid PDF.",
        )

    return content
