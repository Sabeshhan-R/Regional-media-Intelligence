"""Unit tests for SQLite schema, data helpers, config loader, and audit logging."""

import json
import tempfile
import unittest
from pathlib import Path

from config import load_config
from db import (
    fetch_all,
    init_db,
    insert_alert,
    insert_article,
    insert_document,
    insert_mention,
    insert_page,
    insert_review,
    insert_translation,
    upsert_publication,
)
from pipeline.audit import log as audit_log

EXPECTED_TABLES = {
    "publications",
    "documents",
    "pages",
    "articles",
    "translations",
    "mentions",
    "alerts",
    "reviews",
    "audit_logs",
}


class TestDatabaseAndConfig(unittest.TestCase):
    """Verify config validation, table creation, and row insertion."""

    def test_load_config(self) -> None:
        cfg = load_config()
        self.assertEqual(len(cfg.publications), 4)
        self.assertIn("The Hindu", [p.name for p in cfg.publications])
        self.assertEqual(cfg.watchlist[0].brand, "PayU")
        self.assertIn("पेयू", cfg.watchlist[0].aliases)
        self.assertIn("பேயூ", cfg.watchlist[0].aliases)
        self.assertEqual(sum(cfg.scoring.weights.values()), 100)
        self.assertAlmostEqual(cfg.thresholds.review_confidence, 0.90)
        self.assertEqual(cfg.thresholds.fuzzy_match, 85)

    def test_schema_and_inserts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_media_intel.db"
            init_db(db_path)

            tables = {
                row["name"]
                for row in fetch_all(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
                    db_path=db_path,
                )
            }
            self.assertTrue(EXPECTED_TABLES.issubset(tables))

            pub_id = upsert_publication(
                name="Daily Thanthi",
                language="ta",
                page_url="https://www.dailyepaper.in/daily-thanthi-epaper-today/",
                adapter="dailyepaper",
                reach_weight=0.9,
                db_path=db_path,
            )
            doc_id = insert_document(
                publication_id=pub_id,
                edition_date="2026-12-17",
                source_url="https://example.com/edition.pdf",
                path="data/raw/edition.pdf",
                sha256="a" * 64,
                status="ingested",
                db_path=db_path,
            )
            page_id = insert_page(
                document_id=doc_id,
                page_no=1,
                image_path="data/pages/page_1.png",
                page_type="front",
                ocr_engine="unlimited_ocr2",
                ocr_text="பேயூ செய்தி",
                ocr_confidence=0.96,
                db_path=db_path,
            )
            article_id = insert_article(
                page_id=page_id,
                headline="பேயூ அறிவிப்பு",
                body_text="பேயூ நிறுவனம் புதிய சேவை தொடங்கியது.",
                language="ta",
                x=10,
                y=20,
                w=300,
                h=400,
                ocr_confidence=0.95,
                db_path=db_path,
            )
            trans_id = insert_translation(
                article_id=article_id,
                english_text="PayU launched a new service.",
                confidence=0.94,
                db_path=db_path,
            )
            mention_id = insert_mention(
                article_id=article_id,
                brand="PayU",
                match_type="exact",
                sentiment="positive",
                sentiment_score=0.82,
                sentiment_reason="Announces new service launch.",
                evidence_quote="PayU launched a new service.",
                topic="product_launch",
                severity="low",
                suggested_action="Monitor coverage.",
                summary="PayU launched a new service in Tamil Nadu.",
                entities_json=json.dumps(["PayU", "Tamil Nadu"]),
                db_path=db_path,
            )
            alert_id = insert_alert(
                mention_id=mention_id,
                crisis_score=22.5,
                priority="low",
                status="open",
                score_breakdown_json=json.dumps({"severity": 5, "sentiment": 5}),
                db_path=db_path,
            )
            review_id = insert_review(
                article_id=article_id,
                reason="spot_check",
                status="pending",
                db_path=db_path,
            )
            audit_id = audit_log(
                document_id=doc_id,
                article_id=article_id,
                step="test_pipeline",
                detail="Inserted full test chain.",
                status="ok",
                db_path=db_path,
            )

            self.assertGreater(trans_id, 0)
            self.assertGreater(alert_id, 0)
            self.assertGreater(review_id, 0)
            self.assertIsNotNone(audit_id)

            logs = fetch_all("SELECT * FROM audit_logs WHERE id = ?", (audit_id,), db_path=db_path)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["step"], "test_pipeline")
            self.assertEqual(logs[0]["status"], "ok")

    def test_upsert_and_remove_watchlist_brand(self) -> None:
        import shutil
        from config import DEFAULT_CONFIG_PATH, load_config, remove_watchlist_brand, upsert_watchlist_brand

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.yaml"
            shutil.copy2(DEFAULT_CONFIG_PATH, tmp_cfg)

            updated = upsert_watchlist_brand("Swiggy", ["Swiggy", "ஸ்விக்கி", "स्विगी"], config_path=tmp_cfg)
            brands = [w.brand for w in updated]
            self.assertIn("Swiggy", brands)

            reloaded = load_config(tmp_cfg)
            swiggy = next(w for w in reloaded.watchlist if w.brand == "Swiggy")
            self.assertIn("ஸ்விக்கி", swiggy.aliases)
            self.assertIn("स्विगी", swiggy.aliases)

            after_remove = remove_watchlist_brand("Swiggy", config_path=tmp_cfg)
            self.assertNotIn("Swiggy", [w.brand for w in after_remove])


if __name__ == "__main__":
    unittest.main()
