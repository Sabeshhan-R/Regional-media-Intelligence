"""Test script for page-to-article segmentation and annotated bounding box output."""

import argparse
import sys
from pathlib import Path

from config import load_config
from ingest.validate import compute_sha256
from pipeline.articles import draw_all_bboxes, split_page_into_articles
from pipeline.classify import classify_and_render_pdf
from pipeline.ocr import run_ocr_with_cache


def infer_lang(pdf_path: Path) -> str:
    lowered = str(pdf_path).lower()
    if any(k in lowered for k in ("thanthi", "dinamani", "tamil", "_ta")):
        return "ta"
    return "hi"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment one PDF page into articles and save annotated image.")
    parser.add_argument("--pdf", default=None, help="Path to PDF (default: first PDF in data/raw/).")
    parser.add_argument("--page", type=int, default=1, help="1-based page number (default: 1).")
    parser.add_argument("--engine", default=None, choices=["auto", "unlimited_ocr2", "tesseract"], help="OCR engine.")
    parser.add_argument("--out", default="output/articles_annotated.png", help="Output annotated PNG path.")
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

    lang = infer_lang(pdf_path)
    sha256 = compute_sha256(pdf_path)
    pages = classify_and_render_pdf(pdf_path, pages_dir=Path(cfg.app.data_dir) / "pages", dpi=cfg.ocr.dpi)
    if args.page < 1 or args.page > len(pages):
        print(f"Invalid page {args.page}; PDF has {len(pages)} pages.", file=sys.stderr)
        return 1

    target = pages[args.page - 1]
    ocr_res = run_ocr_with_cache(
        image_path=target.image_path,
        lang=lang,
        sha256=sha256,
        page_no=target.page_no,
        engine_name=args.engine,
        cache_dir=Path(cfg.app.data_dir) / "cache" / "ocr",
    )
    articles = split_page_into_articles(
        image_path=target.image_path,
        ocr_result=ocr_res,
        lang=lang,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_all_bboxes(target.image_path, articles)
    annotated.save(str(out_path))

    print(f"Segmented {len(articles)} articles from {pdf_path.name} page {target.page_no}.")
    for idx, art in enumerate(articles, start=1):
        print(f"  [{idx}] bbox={art.bbox_fractions} | {art.headline[:70]} ({len(art.body_text)} chars)")
    print(f"Annotated image saved to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
