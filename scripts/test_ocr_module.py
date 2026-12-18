"""Test script for pipeline.classify and pipeline.ocr on one downloaded PDF."""

import argparse
import sys
from pathlib import Path

from config import load_config
from ingest.validate import compute_sha256
from pipeline.audit import log as audit_log
from pipeline.classify import classify_and_render_pdf
from pipeline.ocr import detect_script_ratio, run_ocr_with_cache


def infer_lang(pdf_path: Path) -> str:
    lowered = str(pdf_path).lower()
    if any(k in lowered for k in ("thanthi", "dinamani", "tamil", "_ta")):
        return "ta"
    return "hi"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test OCR pipeline on one downloaded PDF.")
    parser.add_argument("--pdf", default=None, help="Path to PDF (default: first PDF in data/raw/).")
    parser.add_argument("--lang", default=None, choices=["ta", "hi", "en"], help="Language code.")
    parser.add_argument("--engine", default=None, choices=["auto", "unlimited_ocr2", "tesseract"], help="OCR engine.")
    parser.add_argument("--max-pages", type=int, default=3, help="Max pages to run (default: 3).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()

    if args.pdf:
        pdf_path = Path(args.pdf)
    else:
        pdfs = sorted(Path(cfg.app.data_dir, "raw").rglob("*.pdf"))
        if not pdfs:
            print("No PDFs found in data/raw/. Run ingest.run first.", file=sys.stderr)
            return 1
        pdf_path = pdfs[0]

    if not pdf_path.is_file():
        print(f"PDF not found: {pdf_path}", file=sys.stderr)
        return 1

    lang = args.lang or infer_lang(pdf_path)
    sha256 = compute_sha256(pdf_path)

    try:
        pages = classify_and_render_pdf(
            pdf_path=pdf_path,
            pages_dir=Path(cfg.app.data_dir) / "pages",
            dpi=cfg.ocr.dpi,
        )
    except Exception as exc:
        print(f"Classification/rendering failed: {exc}", file=sys.stderr)
        return 1

    print(f"PDF: {pdf_path} | lang={lang} | total_pages={len(pages)}")
    print("-" * 95)

    for page in pages[: args.max_pages]:
        if page.page_type == "text":
            ratio = detect_script_ratio(page.text_layer, lang)
            audit_log(
                None,
                None,
                "ocr_page",
                f"Page {page.page_no} skipped OCR (text layer, {page.char_count} chars).",
                status="ok",
            )
            print(
                f"Page {page.page_no:02d} | type=text    | engine=text_layer      | "
                f"chars={page.char_count:5d} | script={ratio * 100:5.1f}% | conf=1.00 | time=0.00s"
            )
            continue

        try:
            res = run_ocr_with_cache(
                image_path=page.image_path,
                lang=lang,
                sha256=sha256,
                page_no=page.page_no,
                engine_name=args.engine,
                cache_dir=Path(cfg.app.data_dir) / "cache" / "ocr",
            )
            ratio = detect_script_ratio(res.text, lang)
            conf_tag = "heuristic" if res.is_heuristic_confidence else "engine"
            print(
                f"Page {page.page_no:02d} | type=scanned | engine={res.engine_name:<15} | "
                f"chars={len(res.text):5d} | script={ratio * 100:5.1f}% | "
                f"conf={res.confidence:.2f} ({conf_tag}) | blocks={len(res.blocks)} | time={res.elapsed:.2f}s"
            )
        except Exception as exc:
            audit_log(None, None, "ocr_page", f"Page {page.page_no} OCR failed: {exc}", status="error")
            print(f"Page {page.page_no:02d} | ERROR: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
