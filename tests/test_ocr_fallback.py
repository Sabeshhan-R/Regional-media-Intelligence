"""Unit tests for Unlimited-OCR-2 block parsing, runtime timeout watchdog, and auto fallback."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from pipeline.ocr import (
    AutoOCREngine,
    OCRResult,
    TesseractEngine,
    UnlimitedOCR2Engine,
    parse_unlimited_ocr_output,
)


class _StuckModel:
    def infer(self, tokenizer, **kwargs):
        time.sleep(0.5)
        return "never_reached"


class TestOCRFallbackAndParsing(unittest.TestCase):
    """Verify <BLOCK>+<LEVEL> parsing, repetition collapse, timeout detection, and auto fallback."""

    def test_parse_uocr2_level_and_repetition_collapse(self) -> None:
        raw = (
            "<PAGE><BLOCK>header[11, 3, 179, 12]<FORK>REGD. No: TN/CCN/358\n"
            "<BLOCK>image[11, 32, 198, 113]<FORK>\n"
            "<BLOCK>title<LEVEL2>[25, 96, 103, 111]<FORK>"
            + " ".join(["கரி"] * 40)
        )
        text, blocks = parse_unlimited_ocr_output(raw, img_w=2000, img_h=3000)
        self.assertEqual(len(blocks), 2)  # empty image block skipped
        self.assertEqual(blocks[0].bbox_fractions, [0.011, 0.003, 0.168, 0.009])
        self.assertLess(len(blocks[1].text.split()), 10)
        self.assertIn("REGD.", text)

    def test_infer_timeout_detects_stuck_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "page.png"
            Image.new("RGB", (200, 200), color="white").save(img_path)

            engine = UnlimitedOCR2Engine(infer_timeout=0.05)
            with self.assertRaises(TimeoutError):
                engine._infer_once(tokenizer=object(), model=_StuckModel(), image_path=img_path)

    def test_auto_engine_falls_back_on_timeout(self) -> None:
        primary = MagicMock(spec=UnlimitedOCR2Engine)
        primary.ocr_page.side_effect = TimeoutError("Unlimited-OCR-2 stalled after 90s")

        expected = OCRResult(
            text="Fallback text",
            blocks=[],
            engine_name="tesseract",
            raw_output="Fallback text",
            confidence=0.85,
            elapsed=0.2,
        )
        fallback = MagicMock(spec=TesseractEngine)
        fallback.ocr_page.return_value = expected

        auto = AutoOCREngine(primary=primary, fallback=fallback)
        with patch("pipeline.ocr.audit_log") as mock_log:
            res = auto.ocr_page("dummy.png", lang="ta")

        self.assertEqual(res.engine_name, "tesseract")
        self.assertEqual(res.text, "Fallback text")
        mock_log.assert_called_once()
        self.assertEqual(mock_log.call_args.kwargs["status"], "error")


if __name__ == "__main__":
    unittest.main()
