"""Unit tests for ePaper ingestion, HTML parsing, validation, dedupe, watch folder, and scheduler."""

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import fitz  # PyMuPDF

from config import PublicationConfig
from db import fetch_all, init_db
from ingest.adapters.base import FetchResult
from ingest.adapters.dailyepaper import parse_dailyepaper_html
from ingest.adapters.watch_folder import WatchFolderAdapter
from ingest.run import ingest_edition
from ingest.scheduler import run_publication_poll
from ingest.validate import validate_pdf

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "dailyepaper_sample.html"
PAGE_URL = "https://www.dailyepaper.in/daily-thanthi-epaper-today/"
IST = ZoneInfo("Asia/Kolkata")


def _create_sample_pdf(path: Path, text: str = "Sample Tamil newspaper page content") -> Path:
    """Create a valid PDF larger than 1024 bytes using PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Repeat text to ensure file size comfortably exceeds MIN_PDF_BYTES (1024)
    for idx in range(25):
        page.insert_text((72, 72 + idx * 24), f"{text} - line {idx + 1}")
    doc.save(str(path))
    doc.close()
    return path


class TestIngestPipeline(unittest.TestCase):
    """Test DailyEpaper HTML parsing, validation, deduplication, and audit logging."""

    def setUp(self) -> None:
        self.html = FIXTURE_PATH.read_text(encoding="utf-8")
        self.pub = PublicationConfig(
            name="Daily Thanthi",
            language="ta",
            page_url=PAGE_URL,
            adapter="dailyepaper",
            reach_weight=0.9,
        )

    def test_parse_valid_drive_link(self) -> None:
        url, reason = parse_dailyepaper_html(self.html, PAGE_URL, date(2026, 12, 17))
        self.assertEqual(
            url,
            "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz123456/view?usp=sharing",
        )
        self.assertIn("Found", reason)

    def test_parse_self_link_is_unavailable(self) -> None:
        url, reason = parse_dailyepaper_html(self.html, PAGE_URL, date(2026, 12, 16))
        self.assertIsNone(url)
        self.assertIn("Self-link", reason)

    def test_parse_daily_news_link_is_unavailable(self) -> None:
        url, reason = parse_dailyepaper_html(self.html, PAGE_URL, date(2026, 12, 15))
        self.assertIsNone(url)
        self.assertIn("/daily-news/", reason)

    def test_parse_sunday_holiday_is_unavailable(self) -> None:
        url, reason = parse_dailyepaper_html(self.html, PAGE_URL, date(2026, 12, 14))
        self.assertIsNone(url)
        self.assertIn("holiday", reason.lower())

    def test_parse_missing_link_is_unavailable(self) -> None:
        url, reason = parse_dailyepaper_html(self.html, PAGE_URL, date(2026, 12, 13))
        self.assertIsNone(url)
        self.assertIn("No download link", reason)

    def test_validate_pdf_and_invalid_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid_pdf = _create_sample_pdf(tmp / "valid.pdf")
            res = validate_pdf(valid_pdf)
            self.assertTrue(res.valid)
            self.assertEqual(res.page_count, 1)
            self.assertEqual(len(res.sha256), 64)

            bad_pdf = tmp / "bad.pdf"
            bad_pdf.write_bytes(b"NOT_A_PDF" * 200)
            bad_res = validate_pdf(bad_pdf)
            self.assertFalse(bad_res.valid)
            self.assertIn("%PDF", bad_res.reason)

    def test_watch_folder_and_dedupe_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            inbox_dir = data_dir / "inbox"
            inbox_dir.mkdir(parents=True, exist_ok=True)
            db_path = tmp / "test.db"
            init_db(db_path)

            # 1. Drop valid PDF in inbox and ingest
            _create_sample_pdf(inbox_dir / "daily_thanthi_2026-12-17.pdf")
            res1 = ingest_edition(
                publication=self.pub,
                edition_date=date(2026, 12, 17),
                adapter_name="watch_folder",
                data_dir=data_dir,
                db_path=db_path,
                auto_process=False,
            )
            self.assertEqual(res1.status, "success")
            docs = fetch_all("SELECT * FROM documents", db_path=db_path)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["status"], "downloaded")

            # 2. Drop identical PDF again -> should detect duplicate
            _create_sample_pdf(inbox_dir / "daily_thanthi_2026-12-17.pdf")
            res2 = ingest_edition(
                publication=self.pub,
                edition_date=date(2026, 12, 17),
                adapter_name="watch_folder",
                data_dir=data_dir,
                db_path=db_path,
            )
            self.assertEqual(res2.status, "duplicate")

            # 3. Missing file -> unavailable + audit log
            res3 = ingest_edition(
                publication=self.pub,
                edition_date=date(2026, 12, 18),
                adapter_name="watch_folder",
                data_dir=data_dir,
                db_path=db_path,
            )
            self.assertEqual(res3.status, "unavailable")

            logs = fetch_all("SELECT status FROM audit_logs ORDER BY id", db_path=db_path)
            statuses = [row["status"] for row in logs]
            self.assertIn("success", statuses)
            self.assertIn("duplicate", statuses)
            self.assertIn("unavailable", statuses)

    def test_scheduler_gave_up_at_10am_ist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "sched.db"
            init_db(db_path)

            unavail = FetchResult(
                status="unavailable",
                edition_date="2026-12-17",
                reason="Not posted yet",
            )
            with patch("ingest.scheduler.ingest_edition", return_value=unavail):
                outcome = run_publication_poll(
                    publication=self.pub,
                    data_dir=tmp / "data",
                    db_path=db_path,
                    now_ist=datetime(2026, 12, 17, 10, 0, tzinfo=IST),
                )
            self.assertEqual(outcome, "gave_up")
            logs = fetch_all(
                "SELECT status, detail FROM audit_logs WHERE step = 'scheduler'",
                db_path=db_path,
            )
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["status"], "gave up")

    def test_manual_upload_allows_different_pdf_same_pub_date(self) -> None:
        from db import insert_document, upsert_publication

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "manual.db"
            init_db(db_path)
            pub_id = upsert_publication(
                name="Daily Thanthi",
                language="ta",
                page_url=PAGE_URL,
                adapter="manual_upload",
                reach_weight=0.9,
                db_path=db_path,
            )

            pdf1 = _create_sample_pdf(tmp / "demo.pdf", text="Existing demo edition")
            val1 = validate_pdf(pdf1, publication_id=pub_id, edition_date="2026-12-17", db_path=db_path)
            self.assertTrue(val1.valid)
            self.assertFalse(val1.is_duplicate)
            insert_document(
                publication_id=pub_id,
                edition_date="2026-12-17",
                source_url="precomputed://demo",
                path=str(pdf1),
                sha256=val1.sha256,
                status="complete",
                db_path=db_path,
            )

            pdf2 = _create_sample_pdf(tmp / "manual.pdf", text="Different manually uploaded PDF")
            # Precomputed demo rows do not block real fetches on the same (publication_id, edition_date)
            not_blocked_by_demo = validate_pdf(
                pdf2, publication_id=pub_id, edition_date="2026-12-17", db_path=db_path
            )
            self.assertFalse(not_blocked_by_demo.is_duplicate)

            # A real (non-demo) document on the same (publication_id, edition_date) blocks default check
            insert_document(
                publication_id=pub_id,
                edition_date="2026-12-17",
                source_url="https://dailyepaper.in/real.pdf",
                path=str(pdf2),
                sha256=not_blocked_by_demo.sha256,
                status="downloaded",
                db_path=db_path,
            )
            pdf3 = _create_sample_pdf(tmp / "manual2.pdf", text="Another manually uploaded PDF")
            blocked = validate_pdf(pdf3, publication_id=pub_id, edition_date="2026-12-17", db_path=db_path)
            self.assertTrue(blocked.is_duplicate)

            # Manual upload mode (check_pub_date=False) allows different PDF on same date
            allowed = validate_pdf(
                pdf3,
                publication_id=pub_id,
                edition_date="2026-12-17",
                db_path=db_path,
                check_pub_date=False,
            )
            self.assertTrue(allowed.valid)
            self.assertFalse(allowed.is_duplicate)

            # Identical SHA-256 is still caught as duplicate
            same_hash = validate_pdf(
                pdf1,
                publication_id=pub_id,
                edition_date="2026-12-17",
                db_path=db_path,
                check_pub_date=False,
            )
            self.assertTrue(same_hash.is_duplicate)


if __name__ == "__main__":
    unittest.main()
