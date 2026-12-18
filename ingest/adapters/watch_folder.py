"""Watch-folder fallback adapter that ingests PDFs dropped into data/inbox/."""

import shutil
from datetime import date
from pathlib import Path

from config import PublicationConfig
from ingest.adapters.base import FetchResult, SourceAdapter
from ingest.download import slugify_publication


class WatchFolderAdapter(SourceAdapter):
    """Fallback adapter that picks up manually dropped PDFs from data/inbox/."""

    def __init__(
        self,
        inbox_dir: str | Path = "data/inbox",
        raw_dir: str | Path = "data/raw",
    ) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir = Path(raw_dir)

    def _find_candidate(self, pub_slug: str, date_str: str) -> Path | None:
        candidates = [
            self.inbox_dir / f"{pub_slug}_{date_str}.pdf",
            self.inbox_dir / f"{pub_slug}-{date_str}.pdf",
            self.inbox_dir / pub_slug / f"{date_str}.pdf",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        # Also check case-insensitive prefix match in inbox root
        for pdf_file in sorted(self.inbox_dir.glob("*.pdf")):
            stem = pdf_file.stem.lower()
            if pub_slug in stem and date_str in stem:
                return pdf_file
        return None

    def fetch_edition(self, publication: PublicationConfig, edition_date: date) -> FetchResult:
        """Look for a matching PDF in data/inbox/ and move it to data/raw/."""
        date_str = edition_date.isoformat()
        pub_slug = slugify_publication(publication.name)
        try:
            candidate = self._find_candidate(pub_slug, date_str)
            if candidate is None:
                return FetchResult(
                    status="unavailable",
                    edition_date=date_str,
                    reason=f"No matching PDF in {self.inbox_dir} for {pub_slug} ({date_str})",
                )

            target_dir = self.raw_dir / pub_slug
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / f"{date_str}.pdf"
            shutil.move(str(candidate), str(target_path))

            return FetchResult(
                status="success",
                edition_date=date_str,
                file_path=target_path,
                source_url=f"file://{candidate.resolve()}",
                reason=f"Ingested from watch folder ({candidate.name})",
            )
        except Exception as exc:
            return FetchResult(
                status="error",
                edition_date=date_str,
                reason=f"WatchFolder adapter error: {exc}",
            )
