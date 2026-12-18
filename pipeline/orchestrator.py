"""End-to-end document processing orchestrator and CLI."""

import argparse
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from config import load_config
from db import fetch_all, insert_page, update_document_status
from ingest.validate import validate_pdf
from pipeline.alerts import maybe_create_alert
from pipeline.analyze import analyze_article
from pipeline.articles import split_page_into_articles
from pipeline.audit import log as audit_log
from pipeline.classify import classify_and_render_pdf
from pipeline.ocr import OCRBlock, OCRResult, detect_script_ratio, run_ocr_with_cache
from pipeline.prefilter import match_watchlist
from pipeline.scoring import compute_crisis_score

ProgressCallback = Callable[[str, str, float], None]


def _notify(cb: ProgressCallback | None, stage: str, message: str, progress: float) -> None:
    if cb is not None:
        try:
            cb(stage, message, max(0.0, min(1.0, progress)))
        except Exception:
            pass


def _analyze_and_score_articles(
    articles_rows: list[dict[str, Any]],
    cfg: Any,
    default_lang: str,
    reach_weight: float,
    document_id: int | None,
    progress_callback: ProgressCallback | None = None,
    db_path: str | Path | None = None,
    skip_existing_mentions: bool = False,
) -> int:
    """Prefilter articles against cfg.watchlist, run parallel LLM analysis, score, and create alerts."""
    watchlist_map = {w.brand: w.aliases for w in cfg.watchlist}
    matched_tasks: list[tuple[int, str, str, float, Any, int | None]] = []

    for art in articles_rows:
        art_id = int(art["id"])
        art_doc_id = int(art.get("document_id") or document_id or 0) or None
        art_text = f"{art.get('headline') or ''}\n{art.get('body_text') or ''}".strip()
        art_lang = str(art.get("language") or default_lang)
        ocr_conf = float(art.get("ocr_confidence") or 0.85)
        try:
            matches = match_watchlist(
                text=art_text,
                watchlist=cfg.watchlist,
                fuzzy_threshold=cfg.thresholds.fuzzy_match,
                document_id=art_doc_id,
                article_id=art_id,
                db_path=db_path,
            )
            for m in matches:
                if skip_existing_mentions:
                    existing = fetch_all(
                        "SELECT id FROM mentions WHERE article_id = ? AND LOWER(brand) = LOWER(?) LIMIT 1",
                        (art_id, m.brand),
                        db_path=db_path,
                    )
                    if existing:
                        continue
                matched_tasks.append((art_id, art_text, art_lang, ocr_conf, m, art_doc_id))
        except Exception as exc:
            audit_log(
                art_doc_id,
                art_id,
                "prefilter",
                f"Prefilter failed: {exc}",
                status="error",
                db_path=db_path,
            )

    def _run_llm(
        task: tuple[int, str, str, float, Any, int | None],
    ) -> tuple[tuple[int, str, str, float, Any, int | None], Any]:
        art_id, art_text, art_lang, _, m, art_doc_id = task
        aliases = watchlist_map.get(m.brand, (m.brand,))
        analysis = analyze_article(
            text=art_text,
            brand=m.brand,
            aliases=aliases,
            language=art_lang,
            match_type=m.match_type,
            article_id=art_id,
            document_id=art_doc_id,
            db_path=db_path,
        )
        return task, analysis

    analyzed_results: list[tuple[tuple[int, str, str, float, Any, int | None], Any]] = []
    if len(matched_tasks) == 1:
        _notify(progress_callback, "analyze", "Analyzing 1 matched article...", 0.80)
        try:
            analyzed_results.append(_run_llm(matched_tasks[0]))
        except Exception as exc:
            audit_log(
                matched_tasks[0][5],
                matched_tasks[0][0],
                "analyze_article",
                str(exc),
                status="error",
                db_path=db_path,
            )
    elif len(matched_tasks) > 1:
        _notify(progress_callback, "analyze", f"Analyzing {len(matched_tasks)} matched articles in parallel...", 0.80)
        with ThreadPoolExecutor(max_workers=min(4, len(matched_tasks))) as pool:
            for fut in [pool.submit(_run_llm, t) for t in matched_tasks]:
                try:
                    analyzed_results.append(fut.result())
                except Exception as exc:
                    audit_log(
                        document_id,
                        None,
                        "analyze_article",
                        f"Parallel LLM call failed: {exc}",
                        status="error",
                        db_path=db_path,
                    )

    mentions_count = 0
    for (art_id, art_text, _, ocr_conf, m, art_doc_id), analysis in analyzed_results:
        if analysis is None:
            continue
        try:
            mentions_count += 1
            mention_rows = fetch_all(
                "SELECT id FROM mentions WHERE article_id = ? AND brand = ? ORDER BY id DESC LIMIT 1",
                (art_id, m.brand),
                db_path=db_path,
            )
            if not mention_rows:
                continue
            mention_id = int(mention_rows[0]["id"])

            art_reach = reach_weight
            for row in articles_rows:
                if int(row["id"]) == art_id and row.get("reach_weight") is not None:
                    art_reach = float(row["reach_weight"])
                    break

            score_res = compute_crisis_score(
                sentiment=analysis.sentiment,
                sentiment_severity=analysis.sentiment_severity,
                brand_relevance=analysis.brand_relevance,
                topic_severity=analysis.topic_severity,
                publication_reach=art_reach,
                ocr_confidence=ocr_conf,
                translation_confidence=analysis.translation_confidence,
                article_id=art_id,
                document_id=art_doc_id,
                db_path=db_path,
            )
            maybe_create_alert(
                mention_id=mention_id,
                brand=m.brand,
                sentiment=analysis.sentiment,
                score_result=score_res,
                article_text=analysis.english_translation or art_text,
                article_id=art_id,
                document_id=art_doc_id,
                db_path=db_path,
            )
        except Exception as exc:
            audit_log(
                art_doc_id,
                art_id,
                "score_alert",
                f"Failed scoring/alerting brand '{m.brand}': {exc}",
                status="error",
                db_path=db_path,
            )

    return mentions_count


def reprocess_watchlist(
    document_id: int | None = None,
    progress_callback: ProgressCallback | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Re-run watchlist prefilter, LLM analysis, scoring, and alerting on already-OCR'd
    articles in the database, skipping (article_id, brand) pairs already analyzed.
    """
    cfg = load_config()
    where_clause = "WHERE d.id = ?" if document_id is not None else "WHERE COALESCE(d.source_url, '') NOT LIKE 'precomputed://%'"
    params: tuple[Any, ...] = (document_id,) if document_id is not None else ()
    articles_rows = fetch_all(
        f"""
        SELECT a.id, a.headline, a.body_text, a.language, a.ocr_confidence,
               d.id AS document_id, pub.reach_weight AS reach_weight
        FROM articles a
        JOIN pages p ON p.id = a.page_id
        JOIN documents d ON d.id = p.document_id
        JOIN publications pub ON pub.id = d.publication_id
        {where_clause}
        ORDER BY a.id
        """,
        params,
        db_path=db_path,
    )
    new_mentions = _analyze_and_score_articles(
        articles_rows=articles_rows,
        cfg=cfg,
        default_lang="ta",
        reach_weight=0.7,
        document_id=document_id,
        progress_callback=progress_callback,
        db_path=db_path,
        skip_existing_mentions=True,
    )
    return {
        "articles_scanned": len(articles_rows),
        "new_mentions": new_mentions,
    }


def process_document(
    document_id: int,
    progress_callback: ProgressCallback | None = None,
    db_path: str | Path | None = None,
    engine_name: str | None = None,
) -> dict[str, Any]:
    """
    Run the full pipeline for a downloaded document:
    validate -> classify pages -> render -> OCR -> article segmentation ->
    prefilter -> LLM analysis -> score -> alert -> save.
    """
    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    cfg = load_config()
    watchlist_map = {w.brand: w.aliases for w in cfg.watchlist}

    docs = fetch_all(
        """
        SELECT d.*, p.name AS pub_name, p.language AS pub_lang, p.reach_weight AS reach_weight
        FROM documents d
        JOIN publications p ON p.id = d.publication_id
        WHERE d.id = ?
        """,
        (document_id,),
        db_path=db_path,
    )
    if not docs:
        raise ValueError(f"Document id={document_id} not found.")

    doc_row = docs[0]
    pdf_path = Path(doc_row["path"])
    lang = str(doc_row["pub_lang"] or "hi")
    reach_weight = float(doc_row["reach_weight"] or 0.5)
    sha256 = str(doc_row["sha256"])

    # 1. Validate PDF
    _notify(progress_callback, "validate", f"Validating {pdf_path.name}...", 0.05)
    t0 = time.perf_counter()
    try:
        val = validate_pdf(pdf_path, db_path=db_path)
        if not val.valid:
            update_document_status(document_id, "failed", db_path=db_path)
            audit_log(document_id, None, "orchestrator_validate", val.reason, status="error", db_path=db_path)
            return {
                "document_id": document_id,
                "status": "failed",
                "error": val.reason,
                "timings": {"validate": round(time.perf_counter() - t0, 3)},
                "alerts": [],
            }
        audit_log(
            document_id,
            None,
            "orchestrator_validate",
            f"Validated {pdf_path.name} ({val.page_count} pages).",
            status="ok",
            db_path=db_path,
        )
    except Exception as exc:
        update_document_status(document_id, "failed", db_path=db_path)
        audit_log(document_id, None, "orchestrator_validate", str(exc), status="error", db_path=db_path)
        return {
            "document_id": document_id,
            "status": "failed",
            "error": str(exc),
            "timings": {"validate": round(time.perf_counter() - t0, 3)},
            "alerts": [],
        }
    timings["validate"] = round(time.perf_counter() - t0, 3)

    # 2. Classify pages & render PNGs
    _notify(progress_callback, "classify_render", "Classifying and rendering PDF pages...", 0.15)
    t0 = time.perf_counter()
    try:
        classified_pages = classify_and_render_pdf(
            pdf_path=pdf_path,
            pages_dir=Path(cfg.app.data_dir) / "pages",
            dpi=cfg.ocr.dpi,
            doc_tag=f"doc_{document_id}_{pdf_path.stem}",
        )
        audit_log(
            document_id,
            None,
            "orchestrator_classify",
            f"Classified and rendered {len(classified_pages)} pages.",
            status="ok",
            db_path=db_path,
        )
    except Exception as exc:
        update_document_status(document_id, "failed", db_path=db_path)
        audit_log(document_id, None, "orchestrator_classify", str(exc), status="error", db_path=db_path)
        return {
            "document_id": document_id,
            "status": "failed",
            "error": str(exc),
            "timings": timings,
            "alerts": [],
        }
    timings["classify_render"] = round(time.perf_counter() - t0, 3)

    # 3. OCR per page
    t0 = time.perf_counter()
    page_records: list[tuple[int, Path, OCRResult]] = []
    total_pages = max(1, len(classified_pages))

    for idx, p_info in enumerate(classified_pages, start=1):
        _notify(
            progress_callback,
            "ocr",
            f"Running OCR on page {p_info.page_no}/{total_pages}...",
            0.20 + 0.35 * (idx / total_pages),
        )
        try:
            use_text_layer = p_info.page_type == "text"
            if use_text_layer and lang in {"ta", "hi"}:
                script_ratio = detect_script_ratio(p_info.text_layer, lang)
                if script_ratio < 0.15:
                    use_text_layer = False
                    audit_log(
                        document_id,
                        None,
                        "ocr_page",
                        f"Page {p_info.page_no} text layer is non-Unicode ({lang} script_ratio={script_ratio:.2f}); running OCR.",
                        status="ok",
                        db_path=db_path,
                    )

            if use_text_layer:
                ocr_res = OCRResult(
                    text=p_info.text_layer,
                    blocks=[OCRBlock(text=p_info.text_layer, bbox_fractions=None)],
                    engine_name="text_layer",
                    raw_output=p_info.text_layer,
                    confidence=1.0,
                    elapsed=0.0,
                    is_heuristic_confidence=False,
                )
                audit_log(
                    document_id,
                    None,
                    "ocr_page",
                    f"Page {p_info.page_no} skipped OCR (text layer, {p_info.char_count} chars).",
                    status="ok",
                    db_path=db_path,
                )
            else:
                ocr_res = run_ocr_with_cache(
                    image_path=p_info.image_path,
                    lang=lang,
                    sha256=sha256,
                    page_no=p_info.page_no,
                    engine_name=engine_name,
                    cache_dir=Path(cfg.app.data_dir) / "cache" / "ocr",
                    document_id=document_id,
                    db_path=db_path,
                )

            page_id = insert_page(
                document_id=document_id,
                page_no=p_info.page_no,
                image_path=str(p_info.image_path),
                page_type=p_info.page_type,
                ocr_engine=ocr_res.engine_name,
                ocr_text=ocr_res.text,
                ocr_confidence=ocr_res.confidence,
                db_path=db_path,
            )
            page_records.append((page_id, p_info.image_path, ocr_res))
        except Exception as exc:
            audit_log(
                document_id,
                None,
                "ocr_page",
                f"Page {p_info.page_no} failed: {exc}",
                status="error",
                db_path=db_path,
            )

    update_document_status(document_id, "ocr_done", db_path=db_path)
    timings["ocr"] = round(time.perf_counter() - t0, 3)

    # 4. Article segmentation
    t0 = time.perf_counter()
    segmented_count = 0
    for idx, (page_id, image_path, ocr_res) in enumerate(page_records, start=1):
        _notify(
            progress_callback,
            "segmentation",
            f"Segmenting articles on page {idx}/{max(1, len(page_records))}...",
            0.55 + 0.15 * (idx / max(1, len(page_records))),
        )
        try:
            regions = split_page_into_articles(
                image_path=image_path,
                ocr_result=ocr_res,
                lang=lang,
                page_id=page_id,
                document_id=document_id,
                db_path=db_path,
            )
            segmented_count += len(regions)
        except Exception as exc:
            audit_log(
                document_id,
                None,
                "segment_page",
                f"Segmentation failed for page_id={page_id}: {exc}",
                status="error",
                db_path=db_path,
            )
    timings["segmentation"] = round(time.perf_counter() - t0, 3)

    # 5. Prefilter (skip non-matching) -> Parallel LLM Analysis -> Deterministic Score & Alert
    t0 = time.perf_counter()
    articles_rows = fetch_all(
        """
        SELECT a.id, a.headline, a.body_text, a.language, a.ocr_confidence
        FROM articles a
        JOIN pages p ON p.id = a.page_id
        WHERE p.document_id = ?
        ORDER BY a.id
        """,
        (document_id,),
        db_path=db_path,
    )

    mentions_count = _analyze_and_score_articles(
        articles_rows=articles_rows,
        cfg=cfg,
        default_lang=lang,
        reach_weight=reach_weight,
        document_id=document_id,
        progress_callback=progress_callback,
        db_path=db_path,
        skip_existing_mentions=False,
    )

    timings["analyze_score_alert"] = round(time.perf_counter() - t0, 3)
    update_document_status(document_id, "analysed", db_path=db_path)

    alerts = fetch_all(
        """
        SELECT al.id, m.brand, m.sentiment, al.crisis_score, al.priority, al.status,
               m.summary, m.suggested_action, al.created_at
        FROM alerts al
        JOIN mentions m ON m.id = al.mention_id
        JOIN articles a ON a.id = m.article_id
        JOIN pages p ON p.id = a.page_id
        WHERE p.document_id = ?
        ORDER BY al.id DESC
        """,
        (document_id,),
        db_path=db_path,
    )

    update_document_status(document_id, "complete", db_path=db_path)
    timings["total"] = round(time.perf_counter() - t_total, 3)

    audit_log(
        document_id,
        None,
        "orchestrator_complete",
        (
            f"Completed document_id={document_id}: pages={len(page_records)}, "
            f"articles={segmented_count}, mentions={mentions_count}, alerts={len(alerts)}, "
            f"total={timings['total']:.2f}s"
        ),
        status="ok",
        db_path=db_path,
    )
    _notify(progress_callback, "complete", "Processing complete.", 1.0)

    return {
        "document_id": document_id,
        "status": "complete",
        "pages_processed": len(page_records),
        "articles_segmented": segmented_count,
        "mentions_found": mentions_count,
        "alerts": alerts,
        "timings": timings,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process a downloaded document end-to-end.")
    parser.add_argument("--document-id", type=int, required=True, help="Document ID in SQLite.")
    parser.add_argument("--engine", default=None, choices=["auto", "unlimited_ocr2", "tesseract"], help="Override OCR engine.")
    return parser.parse_args()


def main() -> int:
    try:
        args = parse_args()
        summary = process_document(args.document_id, engine_name=args.engine)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=" * 80)
    print(f"Document ID : {summary['document_id']} | Status: {summary['status']}")
    print(
        f"Pages: {summary.get('pages_processed', 0)} | "
        f"Articles: {summary.get('articles_segmented', 0)} | "
        f"Mentions: {summary.get('mentions_found', 0)}"
    )
    print("Stage Timings (s):", summary.get("timings", {}))
    print("-" * 80)
    alerts = summary.get("alerts", [])
    if not alerts:
        print("No alerts raised.")
    else:
        print(f"Alerts ({len(alerts)}):")
        for al in alerts:
            print(
                f"  [#{al['id']}] {al['priority']} | {al['brand']} ({al['sentiment']}) "
                f"score={al['crisis_score']} | {al['summary']} -> {al['suggested_action']}"
            )
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
