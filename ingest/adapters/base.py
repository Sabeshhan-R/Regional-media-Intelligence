"""Source adapter base classes and shared types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from config import PublicationConfig

FetchStatus = Literal["success", "unavailable", "error", "duplicate"]


@dataclass(frozen=True)
class FetchResult:
    """Outcome of attempting to fetch a newspaper edition."""

    status: FetchStatus
    edition_date: str
    file_path: Path | None = None
    source_url: str | None = None
    reason: str = ""


class SourceAdapter(ABC):
    """Abstract base class for ePaper source adapters."""

    @abstractmethod
    def fetch_edition(self, publication: PublicationConfig, edition_date: date) -> FetchResult:
        """Fetch an edition PDF for the given publication and date."""
        raise NotImplementedError
