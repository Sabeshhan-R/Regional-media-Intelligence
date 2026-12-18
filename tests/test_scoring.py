"""Unit tests for crisis scoring bands, confidence gate, and alert deduplication."""

import tempfile
import unittest
from pathlib import Path

from db import (
    fetch_all,
    init_db,
    insert_article,
    insert_document,
    insert_mention,
    insert_page,
    insert_translation,
    upsert_publication,
)
from pipeline.alerts import maybe_create_alert
from pipeline.scoring import compute_crisis_score


class TestScoringAndAlerts(unittest.TestCase):
    """Verify crisis score formula, bands, opportunity flag, review gate, and alert dedupe."""

    def test_crisis_score_bands(self) -> None:
        # Low: 0-30 (neutral uses 0 for sentiment_severity -> 0 + 5 + 4 + 6 + 9.5 = 24.5)
        low = compute_crisis_score(
            sentiment="neutral",
            sentiment_severity=0.9,
            brand_relevance=0.2,
            topic_severity=0.2,
            publication_reach=0.4,
            ocr_confidence=0.95,
            translation_confidence=0.95,
        )
        self.assertEqual(low.band, "Low")
        self.assertFalse(low.is_opportunity)
        self.assertAlmostEqual(low.crisis_score, 24.5, places=2)

        low2 = compute_crisis_score(
            sentiment="negative",
            sentiment_severity=0.2,
            brand_relevance=0.2,
            topic_severity=0.2,
            publication_reach=0.3,
            ocr_confidence=0.95,
            translation_confidence=0.95,
        )
        self.assertEqual(low2.band, "Low")
        self.assertAlmostEqual(low2.crisis_score, 29.0, places=2)

    def test_exact_band_boundaries(self) -> None:
        # Low (<=30): 30*0.1 + 25*0.2 + 20*0.2 + 15*0.4 + 10*0.9 = 3+5+4+6+9 = 27.0
        s_low = compute_crisis_score("negative", 0.1, 0.2, 0.2, 0.4, 0.9, 0.95)
        self.assertEqual(s_low.crisis_score, 27.0)
        self.assertEqual(s_low.band, "Low")

        # Medium (31-60): 30*0.5 + 25*0.6 + 20*0.5 + 15*0.8 + 10*0.9 = 15+15+10+12+9 = 61? Wait:
        # Use 0.4, 0.6, 0.5, 0.6, 0.9 -> 12+15+10+9+9 = 55.0
        s_med = compute_crisis_score("negative", 0.4, 0.6, 0.5, 0.6, 0.9, 0.95)
        self.assertEqual(s_med.crisis_score, 55.0)
        self.assertEqual(s_med.band, "Medium")

        # High (61-80): 30*0.8 + 25*0.8 + 20*0.7 + 15*0.8 + 10*0.9 = 24+20+14+12+9 = 79.0
        s_high = compute_crisis_score("negative", 0.8, 0.8, 0.7, 0.8, 0.9, 0.95)
        self.assertEqual(s_high.crisis_score, 79.0)
        self.assertEqual(s_high.band, "High")

        # Critical (81-100): 30*1.0 + 25*1.0 + 20*0.9 + 15*0.9 + 10*0.95 = 30+25+18+13.5+9.5 = 96.0
        s_crit = compute_crisis_score("negative", 1.0, 1.0, 0.9, 0.9, 0.95, 0.98)
        self.assertEqual(s_crit.crisis_score, 96.0)
        self.assertEqual(s_crit.band, "Critical")

        # Opportunity (positive)
        s_opp = compute_crisis_score("positive", 0.9, 0.9, 0.8, 0.9, 0.95, 0.95)
        self.assertTrue(s_opp.is_opportunity)
        self.assertEqual(s_opp.band, "Opportunity")
        self.assertEqual(s_opp.crisis_score, 0.0)

    def test_confidence_gate_and_alert_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "scoring_test.db"
            init_db(db_path)

            pub_id = upsert_publication(
                "Daily Thanthi", "ta", "https://example.com", "dailyepaper", 0.9, db_path=db_path
            )
            doc_id = insert_document(
                pub_id, "2026-12-17", "https://example.com/1.pdf", "raw/1.pdf", "b" * 64, db_path=db_path
            )
            page_id = insert_page(doc_id, 1, "pages/p1.png", db_path=db_path)

            # Article 1: low confidence -> triggers review gate + High negative alert
            art1 = insert_article(page_id, "PayU outage hits merchants.", 0, 0, 100, 100, db_path=db_path)
            insert_translation(art1, "PayU payment gateway outage impacted merchants across the city.", 0.85, db_path=db_path)
            m1 = insert_mention(art1, "PayU", "exact", sentiment="negative", db_path=db_path)

            score1 = compute_crisis_score(
                "negative", 0.8, 0.9, 0.7, 0.9,
                ocr_confidence=0.92,
                translation_confidence=0.85,
                article_id=art1,
                document_id=doc_id,
                db_path=db_path,
            )
            self.assertTrue(score1.needs_review)
            self.assertAlmostEqual(score1.overall_confidence, 0.85)
            reviews = fetch_all("SELECT * FROM reviews WHERE article_id = ?", (art1,), db_path=db_path)
            self.assertEqual(len(reviews), 1)

            dec1 = maybe_create_alert(
                m1, "PayU", "negative", score1,
                "PayU payment gateway outage impacted merchants across the city.",
                article_id=art1, document_id=doc_id, db_path=db_path,
            )
            self.assertTrue(dec1.created)

            # Article 2: near-identical text within 24h -> deduped
            art2 = insert_article(page_id, "PayU outage hits merchants!", 0, 0, 100, 100, db_path=db_path)
            insert_translation(art2, "PayU payment gateway outage impacted merchants across the city!", 0.95, db_path=db_path)
            m2 = insert_mention(art2, "PayU", "exact", sentiment="negative", db_path=db_path)

            dec2 = maybe_create_alert(
                m2, "PayU", "negative", score1,
                "PayU payment gateway outage impacted merchants across the city!",
                article_id=art2, document_id=doc_id, db_path=db_path,
            )
            self.assertFalse(dec2.created)
            self.assertIn("Duplicate alert suppressed", dec2.reason)


if __name__ == "__main__":
    unittest.main()
