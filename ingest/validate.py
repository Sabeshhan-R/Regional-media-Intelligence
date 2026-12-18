"""PDF validation, SHA-256 hashing, and deduplication checks."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from db import fetch_all

MIN_PDF_BYTES = 1024


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a downloaded PDF."""

    valid: bool
    is_duplicate: bool
    sha256: str
    page_count: int
    file_size: int
    reason: str


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_duplicate(
    sha256: str,
    publication_id: int,
    edition_date: str,
    db_path: str | Path | None = None,
    check_pub_date: bool = True,
) -> tuple[bool, str]:
    """Check whether a document already exists by SHA-256 or (optionally) (publication_id, edition_date)."""
    by_hash = fetch_all(
        "SELECT id, edition_date FROM documents WHERE sha256 = ?",
        (sha256,),
        db_path=db_path,
    )
    if by_hash:
        return True, f"Duplicate SHA-256 (matches document id={by_hash[0]['id']})"

    if check_pub_date:
        by_pub_date = fetch_all(
            """
            SELECT id, sha256 FROM documents
            WHERE publication_id = ? AND edition_date = ?
              AND COALESCE(source_url, '') NOT LIKE 'precomputed://%'
            """,
            (publication_id, edition_date),
            db_path=db_path,
        )
        if by_pub_date:
            return True, (
                f"Duplicate edition for publication_id={publication_id} and date={edition_date} "
                f"(matches document id={by_pub_date[0]['id']})"
            )

    return False, ""


def validate_pdf(
    file_path: str | Path,
    publication_id: int | None = None,
    edition_date: str | None = None,
    db_path: str | Path | None = None,
    min_bytes: int = MIN_PDF_BYTES,
    check_pub_date: bool = True,
) -> ValidationResult:
    """Validate PDF header, PyMuPDF open, page count, file size, and deduplication."""
    path = Path(file_path)
    if not path.is_file():
        return ValidationResult(
            valid=False,
            is_duplicate=False,
            sha256="",
            page_count=0,
            file_size=0,
            reason=f"File does not exist: {path}",
        )

    file_size = path.stat().st_size
    if file_size < min_bytes:
        return ValidationResult(
            valid=False,
            is_duplicate=False,
            sha256="",
            page_count=0,
            file_size=file_size,
            reason=f"File size {file_size} bytes is below minimum {min_bytes} bytes",
        )

    try:
        with path.open("rb") as f:
            header = f.read(4)
        if header != b"%PDF":
            return ValidationResult(
                valid=False,
                is_duplicate=False,
                sha256="",
                page_count=0,
                file_size=file_size,
                reason="Invalid PDF header (missing %PDF signature)",
            )
    except Exception as exc:
        return ValidationResult(
            valid=False,
            is_duplicate=False,
            sha256="",
            page_count=0,
            file_size=file_size,
            reason=f"Failed to read PDF header: {exc}",
        )

    try:
        doc = fitz.open(str(path))
        page_count = doc.page_count
        doc.close()
    except Exception as exc:
        return ValidationResult(
            valid=False,
            is_duplicate=False,
            sha256="",
            page_count=0,
            file_size=file_size,
            reason=f"PyMuPDF failed to open PDF: {exc}",
        )

    if page_count <= 0:
        return ValidationResult(
            valid=False,
            is_duplicate=False,
            sha256="",
            page_count=0,
            file_size=file_size,
            reason="PDF has 0 pages",
        )

    sha256 = compute_sha256(path)
    is_dup = False
    dup_reason = ""
    if publication_id is not None and edition_date is not None:
        is_dup, dup_reason = check_duplicate(
            sha256=sha256,
            publication_id=publication_id,
            edition_date=edition_date,
            db_path=db_path,
            check_pub_date=check_pub_date,
        )

    return ValidationResult(
        valid=True,
        is_duplicate=is_dup,
        sha256=sha256,
        page_count=page_count,
        file_size=file_size,
        reason=dup_reason if is_dup else "Valid PDF",
    )
