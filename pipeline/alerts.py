"""Alert creation and 24-hour brand+text-similarity deduplication."""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rapidfuzz import fuzz

from db import fetch_all, insert_alert
from pipeline.audit import log as audit_log
from pipeline.scoring import ScoreResult

DEDUPE_WINDOW_HOURS = 24
SIMILARITY_THRESHOLD = 0.90


@dataclass(frozen=True)
class AlertDecision:
    """Result of evaluating a scored mention for alerting."""

    created: bool
    alert_id: int | None
    priority: str
    reason: str


def _is_recent_similar_alert(
    brand: str,
    article_text: str,
    db_path: str | Path | None = None,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    window_hours: int = DEDUPE_WINDOW_HOURS,
) -> tuple[bool, str]:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=window_hours)).isoformat()
    recent = fetch_all(
        """
        SELECT al.id AS alert_id, ar.body_text AS body_text, tr.english_text AS english_text
        FROM alerts al
        JOIN mentions m ON m.id = al.mention_id
        JOIN articles ar ON ar.id = m.article_id
        LEFT JOIN translations tr ON tr.article_id = ar.id
        WHERE m.brand = ? AND al.created_at >= ?
        """,
        (brand, cutoff),
        db_path=db_path,
    )
    candidate = " ".join(article_text.split()).lower()
    if not candidate:
        return False, ""

    for row in recent:
        existing_raw = row.get("english_text") or row.get("body_text") or ""
        existing = " ".join(str(existing_raw).split()).lower()
        if not existing:
            continue
        sim = fuzz.ratio(candidate, existing) / 100.0
        if sim > similarity_threshold:
            return True, (
                f"Duplicate alert suppressed for '{brand}' "
                f"(similarity={sim:.2f} > {similarity_threshold:.2f} with alert id={row['alert_id']})"
            )
    return False, ""


def maybe_create_alert(
    mention_id: int,
    brand: str,
    sentiment: str,
    score_result: ScoreResult,
    article_text: str,
    article_id: int | None = None,
    document_id: int | None = None,
    db_path: str | Path | None = None,
) -> AlertDecision:
    """
    Create an alert for Medium+ negative mentions and positive Opportunity mentions,
    deduplicating same-brand alerts with >0.90 text similarity within 24 hours.
    """
    sent_clean = sentiment.strip().lower()
    should_alert = score_result.is_opportunity or (
        sent_clean == "negative" and score_result.band in {"Medium", "High", "Critical"}
    )

    if not should_alert:
        reason = f"No alert needed for sentiment={sent_clean}, band={score_result.band}"
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="create_alert",
            detail=reason,
            status="skipped",
            db_path=db_path,
        )
        return AlertDecision(created=False, alert_id=None, priority=score_result.band, reason=reason)

    is_dup, dup_reason = _is_recent_similar_alert(
        brand=brand,
        article_text=article_text,
        db_path=db_path,
    )
    if is_dup:
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="create_alert",
            detail=dup_reason,
            status="duplicate",
            db_path=db_path,
        )
        return AlertDecision(
            created=False,
            alert_id=None,
            priority=score_result.band,
            reason=dup_reason,
        )

    alert_id = insert_alert(
        mention_id=mention_id,
        crisis_score=score_result.crisis_score,
        priority=score_result.band,
        score_breakdown_json=json.dumps(score_result.breakdown),
        status="open",
        db_path=db_path,
    )
    detail = (
        f"Created {score_result.band} alert id={alert_id} for brand='{brand}' "
        f"(crisis_score={score_result.crisis_score:.2f})"
    )
    audit_log(
        document_id=document_id,
        article_id=article_id,
        step="create_alert",
        detail=detail,
        status="ok",
        db_path=db_path,
    )
    return AlertDecision(
        created=True,
        alert_id=alert_id,
        priority=score_result.band,
        reason=detail,
    )
