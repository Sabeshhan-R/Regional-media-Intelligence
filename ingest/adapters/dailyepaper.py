"""DailyEpaper.in source adapter with robots.txt compliance, caching, and HTML parsing."""

import hashlib
import re
import time
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag

from config import PublicationConfig
from ingest.adapters.base import FetchResult, SourceAdapter
from ingest.download import download_pdf

USER_AGENT = "RegionalMediaIntelAgent/1.0 (+https://github.com/regional-media-agent)"
CACHE_TTL_SECONDS = 600  # 10 minutes
DEFAULT_DELAY_SECONDS = 2.5

DATE_LINE_RE = re.compile(r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b")
DATE_FORMATS = ("%d %b %Y", "%d %B %Y")


def _parse_date_token(token: str) -> date | None:
    cleaned = " ".join(token.split())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _normalize_url_path(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    return parsed.netloc.lower(), parsed.path.rstrip("/") or "/"


def _is_unavailable_href(href: str | None, page_url: str) -> tuple[bool, str]:
    if not href or not href.strip():
        return True, "Missing download link"
    cleaned = href.strip()
    if cleaned.startswith("#") or cleaned.lower().startswith("javascript:"):
        return True, "Placeholder link"

    resolved = urljoin(page_url, cleaned)
    parsed = urlparse(resolved)
    if "/daily-news/" in parsed.path.lower():
        return True, "Link points to /daily-news/ (edition not available)"

    if _normalize_url_path(resolved) == _normalize_url_path(page_url):
        return True, "Self-link back to publication page (edition not available)"

    return False, resolved


def _find_nearest_anchor(text_node: object) -> Tag | None:
    parent = getattr(text_node, "parent", None)
    if isinstance(parent, Tag):
        if parent.name == "a":
            return parent
        anchor = parent.find("a")
        if isinstance(anchor, Tag):
            return anchor
        # Check immediate next siblings in case date and link are adjacent elements
        for sibling in parent.next_siblings:
            if isinstance(sibling, Tag):
                if sibling.name == "a":
                    return sibling
                nested = sibling.find("a")
                if isinstance(nested, Tag):
                    return nested
                break
    return None


def parse_dailyepaper_html(html: str, page_url: str, target_date: date) -> tuple[str | None, str]:
    """
    Parse dailyepaper.in HTML to find the download link for target_date.

    Returns (download_url, reason). If download_url is None, the edition is unavailable.
    """
    soup = BeautifulSoup(html, "html.parser")

    for text_node in soup.find_all(string=DATE_LINE_RE):
        text = str(text_node)
        match = DATE_LINE_RE.search(text)
        if not match:
            continue

        parsed_date = _parse_date_token(match.group(1))
        if parsed_date != target_date:
            continue

        parent_text = text_node.parent.get_text(" ", strip=True) if text_node.parent else text
        if "holiday" in parent_text.lower():
            return None, f"Edition marked as holiday for {target_date.isoformat()}"

        anchor = _find_nearest_anchor(text_node)
        if anchor is None:
            return None, f"No download link found for {target_date.isoformat()}"

        is_invalid, value_or_reason = _is_unavailable_href(anchor.get("href"), page_url)
        if is_invalid:
            return None, value_or_reason

        return value_or_reason, "Found download link"

    return None, f"No entry found for {target_date.isoformat()}"


class DailyEpaperAdapter(SourceAdapter):
    """Adapter for dailyepaper.in regional newspaper pages."""

    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        raw_dir: str | Path = "data/raw",
        request_delay: float = DEFAULT_DELAY_SECONDS,
        cache_ttl: int = CACHE_TTL_SECONDS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir = Path(raw_dir)
        self.request_delay = request_delay
        self.cache_ttl = cache_ttl
        self._last_request_ts = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)

    def _check_robots_txt(self, page_url: str) -> bool:
        parsed = urlparse(page_url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = RobotFileParser()
        try:
            self._respect_rate_limit()
            resp = self._session.get(robots_url, timeout=10)
            self._last_request_ts = time.monotonic()
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
                return rp.can_fetch(USER_AGENT, page_url)
            # If robots.txt is missing (404), crawling is allowed by convention
            return True
        except Exception:
            # Do not fail hard if robots.txt check encounters a transient network hiccup
            return True

    def _fetch_html_with_cache(self, page_url: str, max_retries: int = 3) -> str:
        cache_key = hashlib.sha256(page_url.encode("utf-8")).hexdigest()[:16]
        cache_file = self.cache_dir / f"dailyepaper_{cache_key}.html"

        if cache_file.is_file():
            age = time.time() - cache_file.stat().st_mtime
            if age < self.cache_ttl:
                return cache_file.read_text(encoding="utf-8")

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                self._respect_rate_limit()
                resp = self._session.get(page_url, timeout=20)
                self._last_request_ts = time.monotonic()
                resp.raise_for_status()
                html = resp.text
                cache_file.write_text(html, encoding="utf-8")
                return html
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(2.0 ** attempt)

        raise RuntimeError(f"Failed to fetch {page_url}: {last_exc}")

    def fetch_edition(self, publication: PublicationConfig, edition_date: date) -> FetchResult:
        """Fetch an edition from dailyepaper.in and download the linked PDF."""
        date_str = edition_date.isoformat()
        try:
            if not self._check_robots_txt(publication.page_url):
                return FetchResult(
                    status="error",
                    edition_date=date_str,
                    source_url=publication.page_url,
                    reason=f"Blocked by robots.txt for {publication.page_url}",
                )

            html = self._fetch_html_with_cache(publication.page_url)
            link_url, reason = parse_dailyepaper_html(html, publication.page_url, edition_date)
            if link_url is None:
                return FetchResult(
                    status="unavailable",
                    edition_date=date_str,
                    source_url=publication.page_url,
                    reason=reason,
                )

            dl_result = download_pdf(
                url=link_url,
                publication_name=publication.name,
                edition_date=date_str,
                raw_dir=self.raw_dir,
            )
            if dl_result.status == "success" and dl_result.file_path is not None:
                return FetchResult(
                    status="success",
                    edition_date=date_str,
                    file_path=dl_result.file_path,
                    source_url=link_url,
                    reason=dl_result.reason,
                )
            return FetchResult(
                status=dl_result.status,
                edition_date=date_str,
                source_url=link_url,
                reason=dl_result.reason,
            )
        except Exception as exc:
            return FetchResult(
                status="error",
                edition_date=date_str,
                source_url=publication.page_url,
                reason=f"DailyEpaper adapter error: {exc}",
            )
