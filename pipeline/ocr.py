"""OCR abstraction layer: Unlimited-OCR-2, Tesseract with OpenCV preprocessing, auto-fallback, and caching."""

import inspect
import json
import re
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

from config import load_config
from pipeline.audit import log as audit_log

SCRIPT_BLOCKS = {
    "ta": (0x0B80, 0x0BFF),
    "hi": (0x0900, 0x097F),
}

DET_BLOCK_RE = re.compile(
    r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>\s*\[\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\]\s*<\|/det\|>\s*(.*?)(?=(?:<\|ref\|>|$))",
    re.DOTALL,
)
UOCR2_BLOCK_RE = re.compile(
    r"<BLOCK>\s*([A-Za-z_]+)(?:<[^>]+>)?\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*<FORK>\s*(.*?)(?=(?:<BLOCK>|<PAGE>|$))",
    re.DOTALL,
)
COORD_PREFIX_RE = re.compile(r"^\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*(.*)$")
REPETITION_RE = re.compile(r"(\S+(?:\s+\S+)?)(?:\s+\1){4,}")

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: tuple[str, object, object] | None = None


@dataclass(frozen=True)
class OCRBlock:
    """Single OCR text block with optional normalized [x, y, w, h] page fractions."""

    text: str
    bbox_fractions: list[float] | None = None


@dataclass(frozen=True)
class OCRResult:
    """Result of running OCR on a single page image."""

    text: str
    blocks: list[OCRBlock]
    engine_name: str
    raw_output: str
    confidence: float
    elapsed: float
    is_heuristic_confidence: bool = False


def detect_script_ratio(text: str, lang: str) -> float:
    """Return fraction [0.0, 1.0] of non-whitespace characters in the expected Unicode script."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    if lang in SCRIPT_BLOCKS:
        low, high = SCRIPT_BLOCKS[lang]
        matches = sum(1 for ch in chars if low <= ord(ch) <= high)
        return matches / len(chars)
    ascii_alpha = sum(1 for ch in chars if ("a" <= ch.lower() <= "z"))
    return ascii_alpha / len(chars)


def compute_heuristic_confidence(text: str, lang: str) -> float:
    """
    Compute heuristic OCR confidence in [0.0, 1.0] from script ratio, length, and garbage rate.
    """
    stripped = text.strip()
    if not stripped:
        return 0.0

    script_ratio = detect_script_ratio(stripped, lang)
    length_score = min(1.0, len(stripped) / 200.0)

    non_ws = [ch for ch in stripped if not ch.isspace()]
    garbage_count = sum(
        1 for ch in non_ws if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t")
    )
    garbage_rate = garbage_count / max(1, len(non_ws))

    # Weighted blend favoring script fidelity, clean characters, and lexical diversity
    words = stripped.split()
    diversity = (len(set(words)) / len(words)) if len(words) >= 15 else 1.0
    score = (
        (0.50 * script_ratio)
        + (0.20 * length_score)
        + (0.15 * max(0.0, 1.0 - garbage_rate * 5.0))
        + (0.15 * min(1.0, diversity * 2.0))
    )
    return round(max(0.0, min(1.0, score)), 4)


def _normalize_box_to_fractions(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
) -> list[float]:
    """Convert [x1, y1, x2, y2] (0..1000 normalized or pixel coords) to [x, y, w, h] fractions."""
    if max(x1, y1, x2, y2) <= 1000 and (img_w > 1000 or img_h > 1000):
        fx1, fy1, fx2, fy2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    else:
        fx1, fy1 = x1 / max(1, img_w), y1 / max(1, img_h)
        fx2, fy2 = x2 / max(1, img_w), y2 / max(1, img_h)

    fx1 = max(0.0, min(1.0, fx1))
    fy1 = max(0.0, min(1.0, fy1))
    fx2 = max(fx1, min(1.0, fx2))
    fy2 = max(fy1, min(1.0, fy2))
    return [round(fx1, 4), round(fy1, 4), round(fx2 - fx1, 4), round(fy2 - fy1, 4)]


def _clean_block_text(text: str) -> str:
    """Collapse extreme token-repetition loops (e.g. from stylized masthead logos)."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = REPETITION_RE.sub(r"\1", cleaned).strip()
    words = cleaned.split()
    if len(words) > 20 and (len(set(words)) / len(words)) < 0.15:
        return " ".join(words[:3])
    return cleaned


def parse_unlimited_ocr_output(raw_text: str, img_w: int, img_h: int) -> tuple[str, list[OCRBlock]]:
    """Parse Unlimited-OCR-2 raw output into clean full text and OCRBlock list."""
    if not raw_text.strip():
        return "", []

    uocr2_matches = list(UOCR2_BLOCK_RE.finditer(raw_text))
    if uocr2_matches:
        blocks: list[OCRBlock] = []
        texts: list[str] = []
        for m in uocr2_matches:
            btype = m.group(1).strip().lower()
            x1, y1, x2, y2 = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            body = _clean_block_text(m.group(6))
            if not body or btype == "image":
                continue
            bbox = _normalize_box_to_fractions(x1, y1, x2, y2, img_w, img_h)
            blocks.append(OCRBlock(text=body, bbox_fractions=bbox))
            texts.append(body)
        if blocks:
            return "\n\n".join(texts), blocks

    det_matches = list(DET_BLOCK_RE.finditer(raw_text))
    if det_matches:
        blocks: list[OCRBlock] = []
        texts: list[str] = []
        for m in det_matches:
            x1, y1, x2, y2 = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            body = m.group(6).strip() or m.group(1).strip()
            if not body:
                continue
            bbox = _normalize_box_to_fractions(x1, y1, x2, y2, img_w, img_h)
            blocks.append(OCRBlock(text=body, bbox_fractions=bbox))
            texts.append(body)
        if blocks:
            return "\n\n".join(texts), blocks

    blocks = []
    texts = []
    for chunk in re.split(r"\n{2,}", raw_text.strip()):
        line = chunk.strip()
        if not line:
            continue
        cm = COORD_PREFIX_RE.match(line)
        if cm:
            x1, y1, x2, y2 = int(cm.group(1)), int(cm.group(2)), int(cm.group(3)), int(cm.group(4))
            body = cm.group(5).strip()
            if body:
                bbox = _normalize_box_to_fractions(x1, y1, x2, y2, img_w, img_h)
                blocks.append(OCRBlock(text=body, bbox_fractions=bbox))
                texts.append(body)
        else:
            blocks.append(OCRBlock(text=line, bbox_fractions=None))
            texts.append(line)

    return "\n\n".join(texts), blocks


def _load_unlimited_ocr2_singleton(model_name: str) -> tuple[object, object]:
    """Load Unlimited-OCR-2 once per process (and register with st.cache_resource if available)."""
    global _CACHED_MODEL

    def _actually_load(name: str) -> tuple[object, object]:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available for Unlimited-OCR-2.")
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = (
            AutoModel.from_pretrained(
                name,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        return tokenizer, model

    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            @st.cache_resource(show_spinner="Loading Unlimited-OCR-2 model...")
            def _st_cached_loader(name: str) -> tuple[object, object]:
                return _actually_load(name)

            return _st_cached_loader(model_name)
    except Exception:
        pass

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL[0] == model_name:
            return _CACHED_MODEL[1], _CACHED_MODEL[2]
        tokenizer, model = _actually_load(model_name)
        _CACHED_MODEL = (model_name, tokenizer, model)
        return tokenizer, model


class OCREngine(ABC):
    """Abstract base class for OCR engines."""

    engine_name: str = "base"

    @abstractmethod
    def ocr_page(self, image_path: str | Path, lang: str = "hi") -> OCRResult:
        """Run OCR on a single page image and return structured OCRResult."""
        raise NotImplementedError


class UnlimitedOCR2Engine(OCREngine):
    """Local GPU OCR using baidu/Unlimited-OCR-2."""

    engine_name = "unlimited_ocr2"

    def __init__(
        self,
        model_name: str = "baidu/Unlimited-OCR-2",
        infer_timeout: float = 90.0,
    ) -> None:
        self.model_name = model_name
        self.infer_timeout = infer_timeout

    def _infer_once(self, tokenizer: object, model: object, image_path: Path) -> str:
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            infer_fn = model.infer  # type: ignore[attr-defined]
            kwargs: dict[str, object] = {
                "image_file": str(image_path),
                "output_path": str(out_dir),
                "save_results": True,
            }
            try:
                sig = inspect.signature(infer_fn)
                if "max_new_tokens" in sig.parameters:
                    kwargs["max_new_tokens"] = 3072
                if "no_repeat_ngram_size" in sig.parameters:
                    kwargs["no_repeat_ngram_size"] = 6
                if "ngram_window" in sig.parameters:
                    kwargs["ngram_window"] = 64
                if "max_crops" in sig.parameters:
                    kwargs["max_crops"] = 6
            except Exception:
                pass

            def _run() -> object:
                res = infer_fn(tokenizer, **kwargs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                return res

            pool = ThreadPoolExecutor(max_workers=1)
            future = pool.submit(_run)
            try:
                result = future.result(timeout=self.infer_timeout)
            except FuturesTimeoutError as exc:
                pool.shutdown(wait=False, cancel_futures=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise TimeoutError(
                    f"Unlimited-OCR-2 inference stalled/timed out after {self.infer_timeout:.0f}s on {image_path.name}."
                ) from exc
            finally:
                pool.shutdown(wait=False)

            if isinstance(result, str):
                return result
            if result is not None:
                return str(result)
            for ext in ("*.mmd", "*.md", "*.txt"):
                files = sorted(out_dir.glob(ext), key=lambda p: p.stat().st_mtime, reverse=True)
                if files:
                    return files[0].read_text(encoding="utf-8", errors="replace")
            return ""

    def ocr_page(self, image_path: str | Path, lang: str = "hi") -> OCRResult:
        import torch

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Page image not found: {path}")

        with Image.open(path) as img:
            img_w, img_h = img.size

        tokenizer, model = _load_unlimited_ocr2_singleton(self.model_name)
        t0 = time.perf_counter()

        try:
            raw_output = self._infer_once(tokenizer, model, path)
        except Exception as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            if not is_oom:
                raise
            torch.cuda.empty_cache()
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    scaled_path = Path(tmpdir) / "scaled.png"
                    with Image.open(path) as img:
                        new_size = (max(1, int(img.width * 0.7)), max(1, int(img.height * 0.7)))
                        img.resize(new_size, Image.Resampling.LANCZOS).save(scaled_path)
                    raw_output = self._infer_once(tokenizer, model, scaled_path)
            except Exception as retry_exc:
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"Unlimited-OCR-2 failed after CUDA OOM retry at 70% resolution: {retry_exc}"
                ) from retry_exc

        elapsed = time.perf_counter() - t0
        clean_text, blocks = parse_unlimited_ocr_output(raw_output, img_w, img_h)
        confidence = compute_heuristic_confidence(clean_text, lang)

        return OCRResult(
            text=clean_text,
            blocks=blocks,
            engine_name=self.engine_name,
            raw_output=raw_output,
            confidence=confidence,
            elapsed=round(elapsed, 3),
            is_heuristic_confidence=True,
        )


class TesseractEngine(OCREngine):
    """Fallback CPU OCR using OpenCV preprocessing + Tesseract."""

    engine_name = "tesseract"

    def __init__(self, lang_map: dict[str, str] | None = None) -> None:
        self.lang_map = lang_map or {"ta": "tam+eng", "hi": "hin+eng", "en": "eng"}

    @staticmethod
    def _preprocess(image_path: Path) -> tuple[np.ndarray, int, int]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")
        img_h, img_w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Deskew using minimum-area bounding box of foreground pixels
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(inv > 0))
        if len(coords) > 50:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if 0.2 < abs(angle) < 15.0:
                center = (img_w // 2, img_h // 2)
                mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                gray = cv2.warpAffine(
                    gray, mat, (img_w, img_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )

        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )
        return binary, img_w, img_h

    def ocr_page(self, image_path: str | Path, lang: str = "hi") -> OCRResult:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Page image not found: {path}")

        tess_lang = self.lang_map.get(lang, "hin+tam+eng")
        t0 = time.perf_counter()
        processed, img_w, img_h = self._preprocess(path)

        data = pytesseract.image_to_data(
            processed, lang=tess_lang, output_type=pytesseract.Output.DICT
        )

        # Group words into (block_num, par_num) paragraph blocks
        grouped: dict[tuple[int, int], list[tuple[str, int, int, int, int]]] = {}
        confs: list[float] = []
        n_boxes = len(data["text"])
        for i in range(n_boxes):
            word = (data["text"][i] or "").strip()
            if not word:
                continue
            conf_val = float(data["conf"][i])
            if conf_val >= 0:
                confs.append(conf_val / 100.0)
            key = (int(data["block_num"][i]), int(data["par_num"][i]))
            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            grouped.setdefault(key, []).append((word, x, y, w, h))

        blocks: list[OCRBlock] = []
        texts: list[str] = []
        for items in grouped.values():
            para_text = " ".join(it[0] for it in items)
            x1 = min(it[1] for it in items)
            y1 = min(it[2] for it in items)
            x2 = max(it[1] + it[3] for it in items)
            y2 = max(it[2] + it[4] for it in items)
            bbox = [
                round(max(0.0, x1 / max(1, img_w)), 4),
                round(max(0.0, y1 / max(1, img_h)), 4),
                round(min(1.0, (x2 - x1) / max(1, img_w)), 4),
                round(min(1.0, (y2 - y1) / max(1, img_h)), 4),
            ]
            blocks.append(OCRBlock(text=para_text, bbox_fractions=bbox))
            texts.append(para_text)

        full_text = "\n\n".join(texts)
        mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        elapsed = time.perf_counter() - t0

        return OCRResult(
            text=full_text,
            blocks=blocks,
            engine_name=self.engine_name,
            raw_output=full_text,
            confidence=mean_conf,
            elapsed=round(elapsed, 3),
            is_heuristic_confidence=False,
        )


class AutoOCREngine(OCREngine):
    """Try Unlimited-OCR-2 first and fall back to Tesseract on failure, empty output, or bad script."""

    engine_name = "auto"

    def __init__(self, primary: UnlimitedOCR2Engine, fallback: TesseractEngine) -> None:
        self.primary = primary
        self.fallback = fallback

    def ocr_page(self, image_path: str | Path, lang: str = "hi") -> OCRResult:
        try:
            res = self.primary.ocr_page(image_path, lang=lang)
            ratio = detect_script_ratio(res.text, lang)
            if res.text.strip() and (len(res.text.strip()) < 20 or ratio >= 0.15):
                return res
            reason = (
                f"Unlimited-OCR-2 returned low-quality output "
                f"(chars={len(res.text.strip())}, script_ratio={ratio:.2f}); falling back to Tesseract."
            )
            print(f"[ocr] {reason}", file=sys.stderr)
            audit_log(None, None, "ocr_fallback", reason, status="error")
        except Exception as exc:
            reason = f"Unlimited-OCR-2 failed ({type(exc).__name__}: {exc}); falling back to Tesseract."
            print(f"[ocr] {reason}", file=sys.stderr)
            audit_log(None, None, "ocr_fallback", reason, status="error")
        return self.fallback.ocr_page(image_path, lang=lang)


def get_engine(name: str | None = None) -> OCREngine:
    """Factory returning the configured OCREngine ('unlimited_ocr2', 'tesseract', or 'auto')."""
    cfg = load_config()
    selected = (name or cfg.ocr.engine).strip().lower()
    primary = UnlimitedOCR2Engine(model_name=cfg.ocr.model_name)
    fallback = TesseractEngine()

    if selected == "unlimited_ocr2":
        return primary
    if selected == "tesseract":
        return fallback
    if selected == "auto":
        return AutoOCREngine(primary=primary, fallback=fallback)
    raise ValueError(f"Unsupported OCR engine: {selected}")


def run_ocr_with_cache(
    image_path: str | Path,
    lang: str,
    sha256: str,
    page_no: int,
    engine_name: str | None = None,
    cache_dir: str | Path = "data/cache/ocr",
    document_id: int | None = None,
    db_path: str | Path | None = None,
) -> OCRResult:
    """Run OCR with disk caching by (sha256, page_no, engine) and write an audit_logs entry."""
    cfg = load_config()
    requested_engine = (engine_name or cfg.ocr.engine).strip().lower()
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{sha256}_p{page_no}_{requested_engine}.json"

    if cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            blocks = [OCRBlock(**b) for b in payload.get("blocks", [])]
            res = OCRResult(
                text=payload["text"],
                blocks=blocks,
                engine_name=payload["engine_name"],
                raw_output=payload["raw_output"],
                confidence=float(payload["confidence"]),
                elapsed=float(payload["elapsed"]),
                is_heuristic_confidence=bool(payload.get("is_heuristic_confidence", False)),
            )
            audit_log(
                document_id=document_id,
                article_id=None,
                step="ocr_page",
                detail=f"Page {page_no} loaded from OCR cache ({res.engine_name}, conf={res.confidence:.2f}).",
                status="ok",
                db_path=db_path,
            )
            return res
        except Exception:
            pass

    engine = get_engine(requested_engine)
    res = engine.ocr_page(image_path, lang=lang)

    cache_payload = {
        "text": res.text,
        "blocks": [asdict(b) for b in res.blocks],
        "engine_name": res.engine_name,
        "raw_output": res.raw_output,
        "confidence": res.confidence,
        "elapsed": res.elapsed,
        "is_heuristic_confidence": res.is_heuristic_confidence,
    }
    cache_file.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    conf_note = "heuristic" if res.is_heuristic_confidence else "engine"
    audit_log(
        document_id=document_id,
        article_id=None,
        step="ocr_page",
        detail=(
            f"Page {page_no} OCR via {res.engine_name} ({conf_note} confidence={res.confidence:.2f}, "
            f"chars={len(res.text)}, elapsed={res.elapsed:.2f}s)."
        ),
        status="ok",
        db_path=db_path,
    )
    return res
