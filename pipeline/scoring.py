"""Crisis risk scoring, opportunity flagging, and confidence gate."""

from dataclasses import dataclass
from pathlib import Path

from config import load_config
from db import insert_review
from pipeline.audit import log as audit_log


@dataclass(frozen=True)
class ScoreResult:
    """Crisis score breakdown, band/opportunity flag, and confidence-gate status."""

    crisis_score: float
    band: str  # "Low" | "Medium" | "High" | "Critical" | "Opportunity"
    is_opportunity: bool
    overall_confidence: float
    needs_review: bool
    breakdown: dict[str, float]


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def score_band(crisis_score: float) -> str:
    """Map numeric crisis score (0-100) to severity band."""
    if crisis_score <= 30.0:
        return "Low"
    if crisis_score <= 60.0:
        return "Medium"
    if crisis_score <= 80.0:
        return "High"
    return "Critical"


def compute_crisis_score(
    sentiment: str,
    sentiment_severity: float,
    brand_relevance: float,
    topic_severity: float,
    publication_reach: float,
    ocr_confidence: float,
    translation_confidence: float,
    article_id: int | None = None,
    document_id: int | None = None,
    review_threshold: float | None = None,
    db_path: str | Path | None = None,
) -> ScoreResult:
    """
    Compute 0-100 crisis score:
      30% sentiment_severity (0 for positive/neutral)
    + 25% brand_relevance
    + 20% topic_severity
    + 15% publication_reach
    + 10% overall_confidence (min of OCR and translation confidence)

    Positive coverage receives an Opportunity flag instead of a crisis score.
    """
    if review_threshold is None:
        try:
            review_threshold = load_config().thresholds.review_confidence
        except Exception:
            review_threshold = 0.90

    overall_conf = round(min(_clamp01(ocr_confidence), _clamp01(translation_confidence)), 4)
    needs_review = overall_conf < review_threshold

    if needs_review and article_id is not None:
        try:
            insert_review(
                article_id=article_id,
                reason=f"low_confidence ({overall_conf:.2f} < {review_threshold:.2f})",
                status="pending",
                db_path=db_path,
            )
        except Exception:
            pass

    sent_clean = sentiment.strip().lower()
    is_opportunity = sent_clean == "positive"
    eff_sent_sev = _clamp01(sentiment_severity) if sent_clean == "negative" else 0.0

    rel = _clamp01(brand_relevance)
    top = _clamp01(topic_severity)
    reach = _clamp01(publication_reach)

    c_sent = round(30.0 * eff_sent_sev, 2)
    c_rel = round(25.0 * rel, 2)
    c_top = round(20.0 * top, 2)
    c_reach = round(15.0 * reach, 2)
    c_conf = round(10.0 * overall_conf, 2)

    breakdown = {
        "sentiment_severity_30": c_sent,
        "brand_relevance_25": c_rel,
        "topic_severity_20": c_top,
        "publication_reach_15": c_reach,
        "overall_confidence_10": c_conf,
    }

    if is_opportunity:
        total_score = 0.0
        band = "Opportunity"
    else:
        total_score = round(min(100.0, max(0.0, sum(breakdown.values()))), 2)
        band = score_band(total_score)

    audit_log(
        document_id=document_id,
        article_id=article_id,
        step="score_mention",
        detail=(
            f"sentiment={sent_clean} score={total_score:.2f} band={band} "
            f"conf={overall_conf:.2f} needs_review={needs_review}"
        ),
        status="ok",
        db_path=db_path,
    )

    return ScoreResult(
        crisis_score=total_score,
        band=band,
        is_opportunity=is_opportunity,
        overall_confidence=overall_conf,
        needs_review=needs_review,
        breakdown=breakdown,
    )
