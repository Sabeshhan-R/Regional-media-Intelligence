"""PDF download helper for Google Drive and direct links using gdown."""

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gdown

DownloadStatus = Literal["success", "unavailable", "error"]

DRIVE_ID_PATTERNS = (
    re.compile(r"/file/d/([A-Za-z0-9_-]+)"),
    re.compile(r"[?&]id=([A-Za-z0-9_-]+)"),
)


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of downloading an edition PDF."""

    status: DownloadStatus
    file_path: Path | None
    reason: str


def slugify_publication(name: str) -> str:
    """Convert a publication name into a safe directory slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "publication"


def extract_drive_file_id(url: str) -> str | None:
    """Extract Google Drive file ID from common Drive URL formats."""
    for pattern in DRIVE_ID_PATTERNS:
        match = pattern.search(url)
        if match:
            return match.group(1)
    return None


def _classify_download_error(exc: Exception) -> tuple[DownloadStatus, str]:
    msg = str(exc).lower()
    if "quota" in msg or "too many users" in msg or "rate limit" in msg:
        return "error", f"Google Drive quota exceeded: {exc}"
    if "permission" in msg or "access denied" in msg or "403" in msg or "unauthorized" in msg:
        return "error", f"Google Drive permission denied: {exc}"
    if "404" in msg or "not found" in msg or "no longer available" in msg:
        return "unavailable", f"Remote file not found: {exc}"
    return "error", f"Download failed: {exc}"


def download_pdf(
    url: str,
    publication_name: str,
    edition_date: str,
    raw_dir: str | Path = "data/raw",
    max_retries: int = 3,
    base_backoff: float = 2.0,
) -> DownloadResult:
    """Download a PDF from Google Drive (via gdown) with exponential backoff retries."""
    pub_slug = slugify_publication(publication_name)
    target_dir = Path(raw_dir) / pub_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{edition_date}.pdf"

    file_id = extract_drive_file_id(url)
    download_url = f"https://drive.google.com/uc?id={file_id}" if file_id else url

    last_status: DownloadStatus = "error"
    last_reason = "Unknown download error"

    for attempt in range(1, max_retries + 1):
        try:
            if target_path.exists():
                target_path.unlink()

            output = gdown.download(
                url=download_url,
                output=str(target_path),
                quiet=True,
            )
            if output and Path(output).is_file() and Path(output).stat().st_size > 0:
                return DownloadResult(
                    status="success",
                    file_path=Path(output),
                    reason="Downloaded successfully",
                )
            last_status = "error"
            last_reason = "gdown returned empty or missing file (possible Drive quota or permission block)"
        except Exception as exc:
            last_status, last_reason = _classify_download_error(exc)

        if attempt < max_retries:
            time.sleep(base_backoff ** attempt)

    return DownloadResult(status=last_status, file_path=None, reason=last_reason)
