"""Compare Unlimited-OCR-2 vs Tesseract on 300 DPI pages from data/raw/ PDFs."""

import argparse
import re
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "baidu/Unlimited-OCR-2"

SCRIPT_RANGES = {
    "ta": (0x0B80, 0x0BFF, "Tamil (U+0B80-0BFF)", "tam+eng"),
    "hi": (0x0900, 0x097F, "Devanagari (U+0900-097F)", "hin+eng"),
}

COORD_RE = re.compile(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]")
MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+\S")
TABLE_RE = re.compile(r"(?m)^\|.+\|\s*$|<table>", re.IGNORECASE)


def infer_language(pdf_path: Path) -> str:
    """Infer 'ta' or 'hi' from the PDF path or parent folder name."""
    lowered = str(pdf_path).lower()
    if any(k in lowered for k in ("thanthi", "dinamani", "tamil", "_ta")):
        return "ta"
    if any(k in lowered for k in ("jagran", "hindi", "bhaskar", "amar_ujala", "_hi")):
        return "hi"
    return "hi"


def script_percentage(text: str, lang: str) -> float:
    """Compute percentage of non-whitespace characters in the expected Unicode block."""
    low, high, _, _ = SCRIPT_RANGES[lang]
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    in_script = sum(1 for ch in chars if low <= ord(ch) <= high)
    return (in_script / len(chars)) * 100.0


def inspect_format(raw_text: str) -> dict[str, bool]:
    """Detect structural markers in raw Unlimited-OCR-2 output."""
    return {
        "coordinates": bool(COORD_RE.search(raw_text)),
        "<|det|>": "<|det|>" in raw_text,
        "<|ref|>": "<|ref|>" in raw_text,
        "markdown_headings": bool(MD_HEADING_RE.search(raw_text)),
        "tables": bool(TABLE_RE.search(raw_text)),
        "<PAGE>": "<PAGE>" in raw_text,
    }


def _extract_model_output(result: object, output_dir: Path) -> str:
    """Extract raw string output from model.infer return value or saved files."""
    if isinstance(result, str):
        return result
    if result is not None:
        return str(result)
    for ext in ("*.mmd", "*.md", "*.txt"):
        files = sorted(output_dir.glob(ext), key=lambda p: p.stat().st_mtime, reverse=True)
        if files:
            return files[0].read_text(encoding="utf-8", errors="replace")
    return ""


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run Unlimited-OCR-2 vs Tesseract language comparison on data/raw/ PDFs."
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Root folder containing downloaded PDFs.")
    parser.add_argument("--pages", type=int, default=2, help="Number of pages to sample per PDF (default: 2).")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI for PyMuPDF (default: 300).")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Hugging Face OCR model ID.")
    return parser.parse_args()


def main() -> int:
    """Render PDF pages, run Unlimited-OCR-2 and Tesseract, save outputs, and print comparison."""
    args = parse_args()
    raw_root = Path(args.raw_dir)
    pdfs = sorted(raw_root.rglob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found under {raw_root}. Download at least one edition first.", file=sys.stderr)
        return 1

    if not torch.cuda.is_available():
        print("Error: CUDA GPU is required to run Unlimited-OCR-2.", file=sys.stderr)
        return 1

    pages_dir = Path("samples/ocr_pages")
    raw_out_dir = Path("samples/ocr_raw")
    tess_out_dir = Path("samples/ocr_tesseract")
    model_tmp_dir = Path("output/ocr_language_test")
    for d in (pages_dir, raw_out_dir, tess_out_dir, model_tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Loading {args.model} on CUDA (bfloat16)...")
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = (
            AutoModel.from_pretrained(
                args.model,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        torch.cuda.synchronize()
        print(f"Model loaded in {time.perf_counter() - t0:.2f} s.\n")
    except Exception as exc:
        print(f"Failed to load Unlimited-OCR-2: {exc}", file=sys.stderr)
        return 1

    rows: list[dict[str, object]] = []
    all_raw_texts: list[tuple[str, str]] = []

    for pdf_path in pdfs:
        lang = infer_language(pdf_path)
        _, _, script_label, tess_lang = SCRIPT_RANGES[lang]
        pub_tag = pdf_path.parent.name

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            print(f"Skipping unreadable PDF {pdf_path}: {exc}", file=sys.stderr)
            continue

        num_pages = min(args.pages, doc.page_count)
        for page_idx in range(num_pages):
            page_name = f"{pub_tag}_{pdf_path.stem}_p{page_idx + 1}"
            png_path = pages_dir / f"{page_name}.png"
            try:
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(dpi=args.dpi)
                pix.save(str(png_path))
            except Exception as exc:
                print(f"Failed rendering {page_name}: {exc}", file=sys.stderr)
                continue

            # Unlimited-OCR-2 inference
            uocr_text = ""
            uocr_time = 0.0
            try:
                page_tmp_dir = model_tmp_dir / page_name
                page_tmp_dir.mkdir(parents=True, exist_ok=True)
                t_start = time.perf_counter()
                result = model.infer(
                    tokenizer,
                    image_file=str(png_path),
                    output_path=str(page_tmp_dir),
                    save_results=True,
                )
                torch.cuda.synchronize()
                uocr_time = time.perf_counter() - t_start
                uocr_text = _extract_model_output(result, page_tmp_dir)
                (raw_out_dir / f"{page_name}.txt").write_text(uocr_text, encoding="utf-8")
            except Exception as exc:
                print(f"Unlimited-OCR-2 error on {page_name}: {exc}", file=sys.stderr)

            # Tesseract baseline inference
            tess_text = ""
            tess_time = 0.0
            try:
                t_start = time.perf_counter()
                with Image.open(png_path) as img:
                    tess_text = pytesseract.image_to_string(img, lang=tess_lang)
                tess_time = time.perf_counter() - t_start
                (tess_out_dir / f"{page_name}.txt").write_text(tess_text, encoding="utf-8")
            except Exception as exc:
                print(f"Tesseract error on {page_name}: {exc}", file=sys.stderr)

            rows.append(
                {
                    "page": page_name,
                    "script": script_label,
                    "uocr_chars": len(uocr_text),
                    "uocr_pct": script_percentage(uocr_text, lang),
                    "uocr_time": uocr_time,
                    "uocr_preview": uocr_text[:400].replace("\n", " "),
                    "tess_chars": len(tess_text),
                    "tess_pct": script_percentage(tess_text, lang),
                    "tess_time": tess_time,
                    "tess_preview": tess_text[:400].replace("\n", " "),
                }
            )
            all_raw_texts.append((page_name, uocr_text))

        doc.close()

    if not rows:
        print("No pages were processed.", file=sys.stderr)
        return 1

    print("=" * 100)
    print("OCR LANGUAGE COMPARISON (Unlimited-OCR-2 vs Tesseract)")
    print("=" * 100)
    header = (
        f"{'Page':<30} | {'Engine':<15} | {'Chars':>7} | {'Script%':>7} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{str(r['page']):<30} | {'Unlimited-OCR-2':<15} | {int(r['uocr_chars']):>7} | "
            f"{float(r['uocr_pct']):>6.1f}% | {float(r['uocr_time']):>7.2f}"
        )
        print(
            f"{'':<30} | {'Tesseract':<15} | {int(r['tess_chars']):>7} | "
            f"{float(r['tess_pct']):>6.1f}% | {float(r['tess_time']):>7.2f}"
        )
        print("-" * len(header))

    print("\n=== First 400 Characters Preview ===")
    for r in rows:
        print(f"\n[{r['page']} | Expected: {r['script']}]")
        print(f"  Unlimited-OCR-2: {r['uocr_preview']}")
        print(f"  Tesseract      : {r['tess_preview']}")

    print("\n=== Raw Unlimited-OCR-2 Output Format Inspection ===")
    agg_flags: dict[str, bool] = {}
    for page_name, raw_text in all_raw_texts:
        flags = inspect_format(raw_text)
        for k, v in flags.items():
            agg_flags[k] = agg_flags.get(k, False) or v
        present = [k for k, v in flags.items() if v]
        print(f"  {page_name}: markers_found={present or ['plain_text_only']}")

    print("\nSummary of observed markers across all pages:")
    for marker, found in agg_flags.items():
        print(f"  - {marker:<18}: {'YES' if found else 'NO'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
