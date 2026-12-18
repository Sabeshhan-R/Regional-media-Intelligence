"""Split newspaper pages into individual articles with bounding boxes and visual overlays."""

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pytesseract
from PIL import Image, ImageDraw

from config import load_config
from db import insert_article
from pipeline.audit import log as audit_log
from pipeline.ocr import OCRBlock, OCRResult, TesseractEngine


@dataclass(frozen=True)
class ArticleRegion:
    """Segmented article with headline, body text, normalized [x, y, w, h] bbox, and confidence."""

    headline: str
    body_text: str
    bbox_fractions: list[float]  # [x, y, w, h] in 0.0-1.0
    confidence: float
    language: str


def _clamp_bbox(bbox: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox[:4]]
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.01, min(1.0 - x, w))
    h = max(0.01, min(1.0 - y, h))
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]


def _merge_bboxes(boxes: list[list[float]]) -> list[float]:
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[0] + b[2] for b in boxes)
    y2 = max(b[1] + b[3] for b in boxes)
    return _clamp_bbox([x1, y1, x2 - x1, y2 - y1])


def _looks_like_headline(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    return len(lines) <= 2 and len(stripped) <= 110


def _group_blocks_strategy_a(blocks: list[OCRBlock], lang: str, confidence: float) -> list[ArticleRegion]:
    """
    Strategy A: Group OCR blocks with coordinates into articles using
    column alignment, reading order, and headline detection.
    """
    coord_blocks = [b for b in blocks if b.bbox_fractions is not None and b.text.strip()]
    if not coord_blocks:
        return []

    # Sort by column bucket (5-column grid) then top-to-bottom y
    def _sort_key(blk: OCRBlock) -> tuple[int, float, float]:
        bx, by, bw, _ = blk.bbox_fractions  # type: ignore[misc]
        col = int((bx + bw * 0.5) * 5)
        return (col, by, bx)

    ordered = sorted(coord_blocks, key=_sort_key)
    articles: list[ArticleRegion] = []
    current_group: list[OCRBlock] = []

    for blk in ordered:
        bx, by, bw, _ = blk.bbox_fractions  # type: ignore[misc]
        if not current_group:
            current_group.append(blk)
            continue

        prev = current_group[-1]
        px, py, pw, ph = prev.bbox_fractions  # type: ignore[misc]
        same_col = abs((bx + bw * 0.5) - (px + pw * 0.5)) < 0.18
        vertical_gap = by - (py + ph)
        starts_new_headline = _looks_like_headline(blk.text) and len(current_group) >= 2

        if same_col and -0.02 <= vertical_gap <= 0.06 and not starts_new_headline:
            current_group.append(blk)
        else:
            articles.append(_finalize_group(current_group, lang, confidence))
            current_group = [blk]

    if current_group:
        articles.append(_finalize_group(current_group, lang, confidence))

    return [a for a in articles if len(a.body_text.strip()) >= 15]


def _finalize_group(group: list[OCRBlock], lang: str, confidence: float) -> ArticleRegion:
    first_text = group[0].text.lstrip("#").strip()
    if len(group) > 1 and _looks_like_headline(group[0].text):
        headline = first_text.splitlines()[0][:160]
        body = "\n".join(b.text.lstrip("#").strip() for b in group[1:])
    else:
        lines = [ln.strip() for ln in first_text.splitlines() if ln.strip()]
        headline = (lines[0][:160] if lines else "Untitled Article")
        body = "\n".join(b.text.lstrip("#").strip() for b in group)

    merged_bbox = _merge_bboxes([b.bbox_fractions for b in group if b.bbox_fractions is not None])
    return ArticleRegion(
        headline=headline,
        body_text=body.strip(),
        bbox_fractions=merged_bbox,
        confidence=confidence,
        language=lang,
    )


def _extract_tesseract_words(image_path: Path, lang: str) -> list[tuple[str, list[float]]]:
    """Return list of (word, [x, y, w, h] fractions) using Tesseract."""
    tess_lang = {"ta": "tam+eng", "hi": "hin+eng", "en": "eng"}.get(lang, "hin+tam+eng")
    processed, img_w, img_h = TesseractEngine._preprocess(image_path)
    data = pytesseract.image_to_data(
        processed, lang=tess_lang, output_type=pytesseract.Output.DICT
    )
    words: list[tuple[str, list[float]]] = []
    for i in range(len(data["text"])):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        x = int(data["left"][i]) / max(1, img_w)
        y = int(data["top"][i]) / max(1, img_h)
        w = int(data["width"][i]) / max(1, img_w)
        h = int(data["height"][i]) / max(1, img_h)
        words.append((word, [x, y, w, h]))
    return words


def _text_inside_bbox(words: list[tuple[str, list[float]]], bbox: list[float]) -> str:
    bx, by, bw, bh = bbox
    bx2, by2 = bx + bw, by + bh
    selected = []
    for word, (wx, wy, ww, wh) in words:
        cx, cy = wx + ww * 0.5, wy + wh * 0.5
        if bx <= cx <= bx2 and by <= cy <= by2:
            selected.append(word)
    return " ".join(selected).strip()


def _segment_with_claude_vision(image_path: Path) -> list[dict]:
    """Call configured vision LLM (Gemini or Anthropic) to segment page into article/ad/image boxes."""
    cfg = load_config()
    prompt = (
        "Analyze this newspaper page image and return ONLY a strict JSON array of regions. "
        "Each element must have: "
        '{"headline": string, "bbox": [x, y, w, h], "type": "article"|"ad"|"image"} '
        "where x, y, w, h are fractions from 0.0 to 1.0 relative to page width and height. "
        "Do not include markdown fences or any text outside the JSON array."
    )

    if cfg.llm.provider == "gemini":
        from google import genai
        from google.genai import types

        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        client = genai.Client(vertexai=True, api_key=api_key) if api_key.startswith("AQ.") else genai.Client(api_key=api_key)
        with Image.open(image_path) as img:
            resp = client.models.generate_content(
                model=cfg.llm.model,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                ),
            )
        raw_text = (resp.text or "").strip()
    else:
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        img_bytes = image_path.read_bytes()
        b64 = base64.standard_b64encode(img_bytes).decode("ascii")
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=cfg.llm.model,
            max_tokens=2048,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        raw_text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        ).strip()

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("Vision LLM response was not a JSON array.")
    return parsed


def _segment_strategy_b(
    image_path: Path, ocr_result: OCRResult, lang: str
) -> list[ArticleRegion]:
    """
    Strategy B: Use Claude vision JSON boxes + Tesseract word boxes for body text,
    falling back to Tesseract column-block splitting if Claude fails.
    """
    try:
        regions = _segment_with_claude_vision(image_path)
        words = _extract_tesseract_words(image_path, lang)
        articles: list[ArticleRegion] = []
        for reg in regions:
            if str(reg.get("type", "")).lower() != "article":
                continue
            bbox = _clamp_bbox(reg.get("bbox", [0.0, 0.0, 1.0, 1.0]))
            headline = str(reg.get("headline", "Untitled Article")).strip()[:160]
            body = _text_inside_bbox(words, bbox)
            if not body:
                body = headline
            articles.append(
                ArticleRegion(
                    headline=headline,
                    body_text=body,
                    bbox_fractions=bbox,
                    confidence=ocr_result.confidence,
                    language=lang,
                )
            )
        if articles:
            return articles
    except Exception:
        pass

    # Fallback: column-block splitting from Tesseract geometry
    tess_res = TesseractEngine().ocr_page(image_path, lang=lang)
    grouped = _group_blocks_strategy_a(tess_res.blocks, lang, tess_res.confidence)
    if grouped:
        return grouped

    # Final fallback: single full-page article if text exists
    if ocr_result.text.strip():
        first_line = ocr_result.text.strip().splitlines()[0][:160]
        return [
            ArticleRegion(
                headline=first_line,
                body_text=ocr_result.text.strip(),
                bbox_fractions=[0.0, 0.0, 1.0, 1.0],
                confidence=ocr_result.confidence,
                language=lang,
            )
        ]
    return []


def split_page_into_articles(
    image_path: str | Path,
    ocr_result: OCRResult,
    lang: str = "hi",
    page_id: int | None = None,
    document_id: int | None = None,
    db_path: str | Path | None = None,
) -> list[ArticleRegion]:
    """
    Split a page into ArticleRegion items using Strategy A (if coordinates exist)
    or Strategy B (Claude vision + Tesseract fallback), persisting to DB if page_id is set.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Page image not found: {path}")

    has_coords = any(b.bbox_fractions is not None for b in ocr_result.blocks)
    if has_coords:
        articles = _group_blocks_strategy_a(ocr_result.blocks, lang, ocr_result.confidence)
        strategy_used = "strategy_a_coords"
    else:
        articles = _segment_strategy_b(path, ocr_result, lang)
        strategy_used = "strategy_b_vision_fallback"

    if page_id is not None:
        with Image.open(path) as img:
            img_w, img_h = img.size

        for idx, art in enumerate(articles, start=1):
            fx, fy, fw, fh = art.bbox_fractions
            px = int(round(fx * img_w))
            py = int(round(fy * img_h))
            pw = max(1, int(round(fw * img_w)))
            ph = max(1, int(round(fh * img_h)))
            try:
                art_id = insert_article(
                    page_id=page_id,
                    headline=art.headline,
                    body_text=art.body_text,
                    language=art.language,
                    x=px,
                    y=py,
                    w=pw,
                    h=ph,
                    ocr_confidence=art.confidence,
                    db_path=db_path,
                )
                audit_log(
                    document_id=document_id,
                    article_id=art_id,
                    step="segment_article",
                    detail=f"Article {idx} ({strategy_used}): '{art.headline[:60]}' bbox={art.bbox_fractions}",
                    status="ok",
                    db_path=db_path,
                )
            except Exception as exc:
                audit_log(
                    document_id=document_id,
                    article_id=None,
                    step="segment_article",
                    detail=f"Failed saving article {idx}: {exc}",
                    status="error",
                    db_path=db_path,
                )
    else:
        audit_log(
            document_id=document_id,
            article_id=None,
            step="segment_page",
            detail=f"Segmented {len(articles)} articles via {strategy_used}.",
            status="ok",
            db_path=db_path,
        )

    return articles


def draw_bbox(
    image_path: str | Path,
    bbox_fractions: list[float],
    color: tuple[int, int, int] = (255, 193, 7),
    alpha: int = 80,
    outline_width: int = 4,
) -> Image.Image:
    """Return a PIL Image with a semi-transparent highlight and border for bbox_fractions [x,y,w,h]."""
    base = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w_img, h_img = base.size
    fx, fy, fw, fh = _clamp_bbox(bbox_fractions)
    x1 = int(fx * w_img)
    y1 = int(fy * h_img)
    x2 = int((fx + fw) * w_img)
    y2 = int((fy + fh) * h_img)

    draw.rectangle([x1, y1, x2, y2], fill=(*color, alpha), outline=(*color, 255), width=outline_width)
    combined = Image.alpha_composite(base, overlay)
    return combined.convert("RGB")


def draw_all_bboxes(
    image_path: str | Path,
    articles: list[ArticleRegion],
) -> Image.Image:
    """Draw numbered semi-transparent highlights for all articles on a page."""
    palette = [
        (255, 193, 7),
        (33, 150, 243),
        (76, 175, 80),
        (233, 30, 99),
        (156, 39, 176),
    ]
    base = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w_img, h_img = base.size

    for idx, art in enumerate(articles):
        color = palette[idx % len(palette)]
        fx, fy, fw, fh = _clamp_bbox(art.bbox_fractions)
        x1, y1 = int(fx * w_img), int(fy * h_img)
        x2, y2 = int((fx + fw) * w_img), int((fy + fh) * h_img)
        draw.rectangle([x1, y1, x2, y2], fill=(*color, 65), outline=(*color, 255), width=4)
        draw.text((x1 + 6, y1 + 6), f"#{idx + 1}", fill=(255, 255, 255, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")
