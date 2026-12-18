"""Page classification (text-layer vs scanned) and parallel PNG rendering with PyMuPDF."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

TEXT_LAYER_MIN_CHARS = 50


@dataclass(frozen=True)
class PageClassification:
    """Classification and rendered image path for a single PDF page."""

    page_no: int
    page_type: str  # "text" | "scanned"
    image_path: Path
    text_layer: str
    char_count: int


def _render_single_page(
    pdf_path: str, page_idx: int, png_path: Path, dpi: int
) -> None:
    """Open PDF in worker thread and render a single page to PNG."""
    doc = fitz.open(pdf_path)
    try:
        pix = doc.load_page(page_idx).get_pixmap(dpi=dpi)
        pix.save(str(png_path))
    finally:
        doc.close()


def classify_and_render_pdf(
    pdf_path: str | Path,
    pages_dir: str | Path = "data/pages",
    dpi: int = 250,
    min_text_chars: int = TEXT_LAYER_MIN_CHARS,
    doc_tag: str | None = None,
) -> list[PageClassification]:
    """
    Classify each page of a PDF as 'text' or 'scanned' and render missing PNGs
    to data/pages/ in parallel.
    """
    pdf = Path(pdf_path)
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf}")

    tag = doc_tag or f"{pdf.parent.name}_{pdf.stem}"
    out_dir = Path(pages_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[PageClassification] = []
    render_tasks: list[tuple[int, Path]] = []

    doc = fitz.open(str(pdf))
    try:
        for idx in range(doc.page_count):
            page_no = idx + 1
            page = doc.load_page(idx)
            raw_text = (page.get_text("text") or "").strip()
            char_count = len(raw_text)
            page_type = "text" if char_count >= min_text_chars else "scanned"

            png_path = out_dir / f"page_{page_no:03d}.png"
            if not png_path.is_file():
                render_tasks.append((idx, png_path))

            results.append(
                PageClassification(
                    page_no=page_no,
                    page_type=page_type,
                    image_path=png_path,
                    text_layer=raw_text,
                    char_count=char_count,
                )
            )
    finally:
        doc.close()

    if len(render_tasks) == 1:
        idx, png_path = render_tasks[0]
        _render_single_page(str(pdf), idx, png_path, dpi)
    elif len(render_tasks) > 1:
        workers = min(4, os.cpu_count() or 2, len(render_tasks))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_render_single_page, str(pdf), idx, png_path, dpi)
                for idx, png_path in render_tasks
            ]
            for fut in futures:
                fut.result()

    return results
