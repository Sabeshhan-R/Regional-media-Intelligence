"""APScheduler job runner for automated morning ePaper fetching in Asia/Kolkata."""

import signal
import sys
from datetime import datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config import PublicationConfig, load_config
from db import fetch_all
from ingest.run import ingest_edition
from pipeline.audit import log as audit_log

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dt_time(7, 15)
WINDOW_END = dt_time(10, 0)


def _is_already_downloaded(
    publication_name: str,
    edition_date: str,
    db_path: str | Path | None = None,
) -> bool:
    rows = fetch_all(
        """
        SELECT d.id FROM documents d
        JOIN publications p ON p.id = d.publication_id
        WHERE p.name = ? AND d.edition_date = ?
        """,
        (publication_name, edition_date),
        db_path=db_path,
    )
    return len(rows) > 0


def run_publication_poll(
    publication: PublicationConfig,
    data_dir: str | Path = "data",
    db_path: str | Path | None = None,
    now_ist: datetime | None = None,
) -> str:
    """
    Poll one publication during the 07:15-10:00 IST window.

    Returns 'skipped' | 'success' | 'duplicate' | 'retrying' | 'gave_up'.
    """
    current = now_ist or datetime.now(IST)
    date_str = current.date().isoformat()
    current_time = current.time()

    if _is_already_downloaded(publication.name, date_str, db_path=db_path):
        return "skipped"

    if current_time < WINDOW_START:
        return "skipped"

    result = ingest_edition(
        publication=publication,
        edition_date=current.date(),
        data_dir=data_dir,
        db_path=db_path,
    )
    if result.status in {"success", "duplicate"}:
        return result.status

    if current_time >= WINDOW_END:
        audit_log(
            document_id=None,
            article_id=None,
            step="scheduler",
            detail=f"Gave up fetching {publication.name} ({date_str}) after 10:00 IST window.",
            status="gave up",
            db_path=db_path,
        )
        return "gave_up"

    return "retrying"


def run_all_polls() -> None:
    """Poll all configured publications once."""
    try:
        cfg = load_config()
        for pub in cfg.publications:
            outcome = run_publication_poll(pub, data_dir=cfg.app.data_dir)
            print(f"[scheduler] {pub.name}: {outcome}")
    except Exception as exc:
        audit_log(None, None, "scheduler", f"Scheduler poll failed: {exc}", status="error")
        print(f"[scheduler] Error: {exc}", file=sys.stderr)


def start_scheduler() -> None:
    """Start BlockingScheduler running every 15 minutes from 07:15 to 10:00 IST."""
    scheduler = BlockingScheduler(timezone=IST)
    # Run at 07:15, 07:30, 07:45, ..., 10:00 IST daily
    scheduler.add_job(
        run_all_polls,
        trigger=CronTrigger(hour="7-10", minute="0,15,30,45", timezone=IST),
        id="epaper_morning_poll",
        replace_existing=True,
    )

    def _shutdown(signum: int, _frame: object) -> None:
        print(f"Stopping scheduler (signal {signum})...")
        scheduler.shutdown(wait=False)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("Starting ePaper scheduler (Asia/Kolkata, 07:15-10:00 every 15 min)...")
    scheduler.start()


if __name__ == "__main__":
    start_scheduler()
