"""CLI and orchestration for fetching, validating, and recording ePaper editions."""

import argparse
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import PublicationConfig, load_config
from db import init_db, insert_document, upsert_publication
from ingest.adapters.base import FetchResult, SourceAdapter
from ingest.adapters.dailyepaper import DailyEpaperAdapter
from ingest.adapters.watch_folder import WatchFolderAdapter
from ingest.validate import validate_pdf
from pipeline.audit import log as audit_log

IST = ZoneInfo("Asia/Kolkata")


def get_adapter(adapter_name: str, data_dir: str | Path = "data") -> SourceAdapter:
    """Instantiate the requested source adapter."""
    base = Path(data_dir)
    if adapter_name == "dailyepaper":
        return DailyEpaperAdapter(cache_dir=base / "cache", raw_dir=base / "raw")
    if adapter_name == "watch_folder":
        return WatchFolderAdapter(inbox_dir=base / "inbox", raw_dir=base / "raw")
    raise ValueError(f"Unsupported adapter: {adapter_name}")


def find_publication(publications: tuple[PublicationConfig, ...], name: str) -> PublicationConfig:
    """Find a publication in config by case-insensitive name."""
    target = name.strip().lower()
    for pub in publications:
        if pub.name.lower() == target:
            return pub
    available = ", ".join(p.name for p in publications)
    raise ValueError(f"Unknown publication '{name}'. Available: {available}")


def ingest_edition(
    publication: PublicationConfig,
    edition_date: date,
    adapter_name: str | None = None,
    data_dir: str | Path = "data",
    db_path: str | Path | None = None,
    auto_process: bool = True,
    engine_name: str | None = None,
) -> FetchResult:
    """Fetch, validate, deduplicate, and record a single ePaper edition."""
    date_str = edition_date.isoformat()
    chosen_adapter = adapter_name or publication.adapter

    try:
        init_db(db_path)
        pub_id = upsert_publication(
            name=publication.name,
            language=publication.language,
            page_url=publication.page_url,
            adapter=publication.adapter,
            reach_weight=publication.reach_weight,
            db_path=db_path,
        )
    except Exception as exc:
        detail = f"DB setup failed for {publication.name} ({date_str}): {exc}"
        audit_log(None, None, "ingest", detail, status="error", db_path=db_path)
        return FetchResult(status="error", edition_date=date_str, reason=detail)

    try:
        adapter = get_adapter(chosen_adapter, data_dir=data_dir)
        result = adapter.fetch_edition(publication, edition_date)
    except Exception as exc:
        detail = f"Adapter '{chosen_adapter}' failed for {publication.name} ({date_str}): {exc}"
        audit_log(None, None, "ingest", detail, status="error", db_path=db_path)
        return FetchResult(status="error", edition_date=date_str, reason=detail)

    if result.status != "success" or result.file_path is None:
        audit_log(
            document_id=None,
            article_id=None,
            step="ingest",
            detail=f"{publication.name} ({date_str}) [{chosen_adapter}]: {result.reason}",
            status=result.status,
            db_path=db_path,
        )
        return result

    try:
        validation = validate_pdf(
            file_path=result.file_path,
            publication_id=pub_id,
            edition_date=date_str,
            db_path=db_path,
        )
        if not validation.valid:
            if result.file_path.exists():
                result.file_path.unlink()
            detail = f"{publication.name} ({date_str}): invalid PDF - {validation.reason}"
            audit_log(None, None, "ingest", detail, status="error", db_path=db_path)
            return FetchResult(
                status="error",
                edition_date=date_str,
                source_url=result.source_url,
                reason=detail,
            )

        if validation.is_duplicate:
            detail = f"{publication.name} ({date_str}): {validation.reason}"
            audit_log(None, None, "ingest", detail, status="duplicate", db_path=db_path)
            return FetchResult(
                status="duplicate",
                edition_date=date_str,
                file_path=result.file_path,
                source_url=result.source_url,
                reason=validation.reason,
            )

        doc_id = insert_document(
            publication_id=pub_id,
            edition_date=date_str,
            source_url=result.source_url,
            path=str(result.file_path),
            sha256=validation.sha256,
            status="downloaded",
            db_path=db_path,
        )
        detail = (
            f"Downloaded {publication.name} ({date_str}): {validation.page_count} pages, "
            f"sha256={validation.sha256[:12]}..."
        )
        audit_log(doc_id, None, "ingest", detail, status="success", db_path=db_path)

        if auto_process:
            try:
                from pipeline.orchestrator import process_document

                summary = process_document(doc_id, db_path=db_path, engine_name=engine_name)
                if summary.get("status") != "complete":
                    err = summary.get("error") or f"status={summary.get('status')}"
                    return FetchResult(
                        status="error",
                        edition_date=date_str,
                        file_path=result.file_path,
                        source_url=result.source_url,
                        reason=f"{detail} | Processing failed: {err}",
                    )
                detail = (
                    f"{detail} | Processed: {summary.get('pages_processed', 0)} pages, "
                    f"{summary.get('articles_segmented', 0)} articles, "
                    f"{summary.get('mentions_found', 0)} mentions, "
                    f"{len(summary.get('alerts', []))} alerts"
                )
            except Exception as proc_exc:
                err_msg = f"Auto-processing failed after download: {proc_exc}"
                audit_log(
                    doc_id,
                    None,
                    "orchestrator",
                    err_msg,
                    status="error",
                    db_path=db_path,
                )
                return FetchResult(
                    status="error",
                    edition_date=date_str,
                    file_path=result.file_path,
                    source_url=result.source_url,
                    reason=f"{detail} | {err_msg}",
                )

        return FetchResult(
            status="success",
            edition_date=date_str,
            file_path=result.file_path,
            source_url=result.source_url,
            reason=detail,
        )
    except Exception as exc:
        detail = f"Validation/DB error for {publication.name} ({date_str}): {exc}"
        audit_log(None, None, "ingest", detail, status="error", db_path=db_path)
        return FetchResult(status="error", edition_date=date_str, reason=detail)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ingest.run."""
    parser = argparse.ArgumentParser(description="Fetch a regional newspaper ePaper edition.")
    parser.add_argument(
        "--publication",
        required=True,
        help="Publication name from config.yaml (e.g. 'Daily Thanthi').",
    )
    parser.add_argument(
        "--date",
        default=datetime.now(IST).date().isoformat(),
        help="Edition date in YYYY-MM-DD (default: today in IST).",
    )
    parser.add_argument(
        "--source",
        choices=["dailyepaper", "watch_folder"],
        default=None,
        help="Override source adapter (default: publication's configured adapter).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entry point."""
    try:
        args = parse_args()
        cfg = load_config()
        pub = find_publication(cfg.publications, args.publication)
        target_date = date.fromisoformat(args.date)
        result = ingest_edition(
            publication=pub,
            edition_date=target_date,
            adapter_name=args.source,
            data_dir=cfg.app.data_dir,
        )
        print(f"[{result.status.upper()}] {pub.name} ({result.edition_date}): {result.reason}")
        if result.file_path:
            print(f"Saved at: {result.file_path}")
        return 0 if result.status in {"success", "duplicate"} else 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
