"""Precomputed sample snapshot generator and offline demo restorer."""

import json
import shutil
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw

from config import load_config
from db import (
    connection_scope,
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
from ingest.validate import compute_sha256
from pipeline.articles import ArticleRegion, draw_all_bboxes
from pipeline.audit import log as audit_log
from pipeline.scoring import compute_crisis_score

PRECOMPUTED_DIR = Path("samples/precomputed")


def _render_synthetic_newspaper_page(
    out_png: Path,
    out_pdf: Path,
    title: str,
    headline: str,
    body_lines: list[str],
) -> tuple[int, int]:
    """Create a crisp 1240x1754 synthetic newspaper page PNG and matching 1-page PDF."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), color=(250, 248, 242))
    draw = ImageDraw.Draw(img)

    # Masthead & column dividers
    draw.rectangle([40, 40, w - 40, 130], fill=(25, 35, 55))
    draw.text((65, 72), title, fill=(255, 255, 255))
    draw.line([(40, 150), (w - 40, 150)], fill=(40, 40, 40), width=3)

    # Main article box
    draw.rectangle([60, 180, 780, 780], outline=(80, 80, 80), width=2)
    draw.text((80, 200), headline, fill=(10, 10, 10))
    y = 250
    for line in body_lines:
        draw.text((80, y), line, fill=(30, 30, 30))
        y += 32

    # Side column filler
    draw.rectangle([820, 180, w - 60, 780], outline=(160, 160, 160), width=1)
    draw.text((840, 200), "Regional Briefs & Market Watch", fill=(90, 90, 90))

    img.save(str(out_png))

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), filename=str(out_png))
    doc.save(str(out_pdf))
    doc.close()
    return w, h


def build_precomputed_samples(base_dir: Path | None = None) -> Path:
    """
    Generate the 3 prepared sample pages (Tamil negative Critical, Hindi positive Opportunity,
    Hindi decoy no-brand), snapshot page images, OCR text, annotated images, and JSON bundle.
    """
    root = base_dir or PRECOMPUTED_DIR
    pages_dir = root / "pages"
    ocr_dir = root / "ocr"
    annotated_dir = root / "annotated"
    pdfs_dir = root / "pdfs"
    for d in (pages_dir, ocr_dir, annotated_dir, pdfs_dir):
        d.mkdir(parents=True, exist_ok=True)

    samples_spec = [
        {
            "key": "tamil_negative_critical",
            "publication": "Daily Thanthi",
            "language": "ta",
            "reach_weight": 0.9,
            "edition_date": "2026-12-17",
            "title": "DAILY THANTHI - CHENNAI EDITION",
            "headline": "PayU Payment Outage & RBI Regulatory Notice",
            "ocr_text": (
                "சென்னை: பேயூ (PayU) கட்டணத் தளத்தில் நேற்று நான்கு மணி நேரம் ஏற்பட்ட "
                "தொழில்நுட்பக் கோளாறால் ஆயிரக்கணக்கான ஆன்லைன் வணிகர்களின் பரிவர்த்தனைகள் "
                "நிறுத்தப்பட்டன. இது குறித்து இந்திய ரிசர்வ் வங்கி (RBI) விளக்கம் கேட்டு "
                "நோட்டீஸ் அனுப்பியுள்ளதாகத் தகவல்கள் தெரிவிக்கின்றன."
            ),
            "english_text": (
                "Chennai: Due to a four-hour technical outage on the PayU payment platform yesterday, "
                "transactions for thousands of online merchants were halted. Reports indicate that "
                "the Reserve Bank of India (RBI) has issued a show-cause notice seeking an explanation."
            ),
            "brand": "PayU",
            "match_type": "exact",
            "sentiment": "negative",
            "sentiment_score": -0.88,
            "sentiment_severity": 0.95,
            "brand_relevance": 0.95,
            "topic": "regulatory",
            "topic_severity": 0.90,
            "ocr_confidence": 0.95,
            "translation_confidence": 0.94,
            "sentiment_reason": "Reports a major 4-hour PayU outage and an RBI regulatory notice.",
            "evidence_quote": "பேயூ (PayU) கட்டணத் தளத்தில் நேற்று நான்கு மணி நேரம் ஏற்பட்ட தொழில்நுட்பக் கோளாறால்",
            "summary": (
                "A four-hour technical outage on PayU disrupted thousands of merchants in Chennai. "
                "The RBI has reportedly issued a regulatory notice seeking an explanation."
            ),
            "suggested_action": "Issue an immediate holding statement and brief the regulatory affairs team.",
            "entities": {"people": [], "organizations": ["PayU", "RBI"], "locations": ["Chennai"]},
            "needs_review": False,
        },
        {
            "key": "hindi_positive_opportunity",
            "publication": "Dainik Jagran",
            "language": "hi",
            "reach_weight": 0.9,
            "edition_date": "2026-12-17",
            "title": "DAINIK JAGRAN - MUMBAI EDITION",
            "headline": "PayU Wins Fintech Innovation Award 2026",
            "ocr_text": (
                "मुंबई: डिजिटल भुगतान कंपनी पेयू (PayU) को छोटे व्यापारियों के लिए त्वरित "
                "सेटलमेंट सेवा शुरू करने पर 'फिनटेक इनोवेशन अवार्ड 2026' से सम्मानित किया गया। "
                "कंपनी ने बताया कि पिछले तिमाही में उसके नेटवर्क से 2 लाख नए दुकानदार जुड़े हैं।"
            ),
            "english_text": (
                "Mumbai: Digital payments company PayU was honoured with the 'Fintech Innovation Award 2026' "
                "for launching instant settlement services for small merchants. The company reported adding "
                "200,000 new merchants to its network last quarter."
            ),
            "brand": "PayU",
            "match_type": "exact",
            "sentiment": "positive",
            "sentiment_score": 0.91,
            "sentiment_severity": 0.10,
            "brand_relevance": 0.95,
            "topic": "award",
            "topic_severity": 0.80,
            "ocr_confidence": 0.87,
            "translation_confidence": 0.93,
            "sentiment_reason": "Highlights PayU winning a major fintech award and rapid merchant growth.",
            "evidence_quote": "पेयू (PayU) को 'फिनटेक इनोवेशन अवार्ड 2026' से सम्मानित किया गया",
            "summary": (
                "PayU received the Fintech Innovation Award 2026 for instant merchant settlements. "
                "The company added 200,000 new merchants in the previous quarter."
            ),
            "suggested_action": "Amplify this positive coverage across PR and social channels.",
            "entities": {"people": [], "organizations": ["PayU"], "locations": ["Mumbai"]},
            "needs_review": True,  # ocr_confidence 0.87 < 0.90 seeds Review Queue!
        },
        {
            "key": "hindi_decoy_no_brand",
            "publication": "Dainik Jagran",
            "language": "hi",
            "reach_weight": 0.9,
            "edition_date": "2026-12-17",
            "title": "DAINIK JAGRAN - DELHI EDITION",
            "headline": "Monsoon Crop Outlook Remains Strong Across North India",
            "ocr_text": (
                "नई दिल्ली: कृषि मंत्रालय की ताजा रिपोर्ट के अनुसार इस वर्ष खरीफ फसलों की "
                "बुवाई पिछले साल की तुलना में 6 प्रतिशत अधिक रही है। मौसम विभाग ने अगले सप्ताह "
                "सामान्य वर्षा का अनुमान जताया है।"
            ),
            "english_text": None,
            "brand": None,
            "ocr_confidence": 0.96,
        },
    ]

    snapshot_items = []
    for spec in samples_spec:
        key = spec["key"]
        png_path = pages_dir / f"{key}.png"
        pdf_path = pdfs_dir / f"{key}.pdf"
        w, h = _render_synthetic_newspaper_page(
            out_png=png_path,
            out_pdf=pdf_path,
            title=spec["title"],
            headline=spec["headline"],
            body_lines=[
                spec["headline"],
                "Regional print edition sample page.",
                f"Language: {spec['language']} | Date: {spec['edition_date']}",
            ],
        )
        (ocr_dir / f"{key}.txt").write_text(spec["ocr_text"], encoding="utf-8")

        bbox_frac = [60 / w, 180 / h, 720 / w, 600 / h]
        art_region = ArticleRegion(
            headline=spec["headline"],
            body_text=spec["ocr_text"],
            bbox_fractions=bbox_frac,
            confidence=spec["ocr_confidence"],
            language=spec["language"],
        )
        annotated_img = draw_all_bboxes(png_path, [art_region])
        annotated_path = annotated_dir / f"{key}_annotated.png"
        annotated_img.save(str(annotated_path))

        spec_copy = dict(spec)
        spec_copy["png_path"] = str(png_path)
        spec_copy["pdf_path"] = str(pdf_path)
        spec_copy["annotated_path"] = str(annotated_path)
        spec_copy["sha256"] = compute_sha256(pdf_path)
        spec_copy["bbox_px"] = [60, 180, 720, 600]
        snapshot_items.append(spec_copy)

    snapshot_file = root / "snapshot.json"
    snapshot_file.write_text(
        json.dumps(snapshot_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return snapshot_file


def restore_precomputed_demo(
    snapshot_path: Path | None = None,
    db_path: str | Path | None = None,
    clear_existing: bool = True,
) -> dict[str, int]:
    """Restore precomputed sample documents, pages, articles, mentions, alerts, and reviews."""
    snap = snapshot_path or (PRECOMPUTED_DIR / "snapshot.json")
    if not snap.is_file():
        snap = build_precomputed_samples()

    items = json.loads(snap.read_text(encoding="utf-8"))
    cfg = load_config()
    init_db(db_path)

    if clear_existing:
        with connection_scope(db_path) as conn:
            for tbl in (
                "audit_logs",
                "reviews",
                "alerts",
                "mentions",
                "translations",
                "articles",
                "pages",
                "documents",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    # Ensure configured publications exist
    pub_ids: dict[str, int] = {}
    for pub in cfg.publications:
        pub_ids[pub.name] = upsert_publication(
            pub.name, pub.language, pub.page_url, pub.adapter, pub.reach_weight, db_path=db_path
        )

    counts = {"documents": 0, "articles": 0, "alerts": 0, "reviews": 0}
    raw_demo_dir = Path(cfg.app.data_dir) / "raw" / "demo"
    pages_demo_dir = Path(cfg.app.data_dir) / "pages" / "demo"
    raw_demo_dir.mkdir(parents=True, exist_ok=True)
    pages_demo_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        key = item["key"]
        pub_name = item["publication"]
        pub_id = pub_ids.get(pub_name) or upsert_publication(
            pub_name, item["language"], "https://dailyepaper.in", "precomputed", item["reach_weight"], db_path=db_path
        )
        dest_pdf = raw_demo_dir / f"{key}.pdf"
        dest_png = pages_demo_dir / f"{key}.png"
        shutil.copy2(item["pdf_path"], dest_pdf)
        shutil.copy2(item["png_path"], dest_png)

        doc_id = insert_document(
            publication_id=pub_id,
            edition_date=item["edition_date"],
            source_url=f"precomputed://{key}",
            path=str(dest_pdf),
            sha256=item["sha256"],
            status="complete",
            db_path=db_path,
        )
        counts["documents"] += 1

        page_id = insert_page(
            document_id=doc_id,
            page_no=1,
            image_path=str(dest_png),
            page_type="scanned",
            ocr_engine="unlimited_ocr2",
            ocr_text=item["ocr_text"],
            ocr_confidence=item["ocr_confidence"],
            db_path=db_path,
        )

        bx, by, bw, bh = item["bbox_px"]
        art_id = insert_article(
            page_id=page_id,
            headline=item["headline"],
            body_text=item["ocr_text"],
            language=item["language"],
            x=bx,
            y=by,
            w=bw,
            h=bh,
            ocr_confidence=item["ocr_confidence"],
            db_path=db_path,
        )
        counts["articles"] += 1
        audit_log(doc_id, art_id, "precompute_restore", f"Restored sample '{key}'.", status="ok", db_path=db_path)

        if item.get("brand"):
            insert_translation(
                article_id=art_id,
                english_text=item["english_text"],
                confidence=item["translation_confidence"],
                db_path=db_path,
            )
            mention_id = insert_mention(
                article_id=art_id,
                brand=item["brand"],
                match_type=item["match_type"],
                sentiment=item["sentiment"],
                sentiment_score=item["sentiment_score"],
                sentiment_reason=item["sentiment_reason"],
                evidence_quote=item["evidence_quote"],
                topic=item["topic"],
                severity=str(item["sentiment_severity"]),
                suggested_action=item["suggested_action"],
                summary=item["summary"],
                entities_json=json.dumps(item["entities"], ensure_ascii=False),
                db_path=db_path,
            )
            score_res = compute_crisis_score(
                sentiment=item["sentiment"],
                sentiment_severity=item["sentiment_severity"],
                brand_relevance=item["brand_relevance"],
                topic_severity=item["topic_severity"],
                publication_reach=item["reach_weight"],
                ocr_confidence=item["ocr_confidence"],
                translation_confidence=item["translation_confidence"],
                article_id=art_id,
                document_id=doc_id,
                db_path=db_path,
            )
            insert_alert(
                mention_id=mention_id,
                crisis_score=score_res.crisis_score,
                priority=score_res.band,
                score_breakdown_json=json.dumps(score_res.breakdown),
                status="open",
                db_path=db_path,
            )
            counts["alerts"] += 1
            if score_res.needs_review:
                counts["reviews"] += 1
        else:
            audit_log(doc_id, art_id, "prefilter", "No watchlist match; skipped LLM call.", status="skipped", db_path=db_path)

    return counts
