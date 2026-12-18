"""RapidFuzz watchlist prefilter on original-language OCR text."""

from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from config import WatchlistEntry, load_config
from pipeline.audit import log as audit_log


@dataclass(frozen=True)
class PrefilterMatch:
    """Matched brand from watchlist prefiltering."""

    brand: str
    alias_matched: str
    match_type: str  # "exact" | "fuzzy"
    score: float


def match_watchlist(
    text: str,
    watchlist: tuple[WatchlistEntry, ...] | None = None,
    fuzzy_threshold: int | None = None,
    document_id: int | None = None,
    article_id: int | None = None,
    db_path: str | Path | None = None,
) -> list[PrefilterMatch]:
    """
    Check original-language OCR text against every watchlist alias using exact
    substring check and RapidFuzz partial_ratio >= threshold (default 85).
    """
    cfg = load_config()
    entries = watchlist if watchlist is not None else cfg.watchlist
    threshold = fuzzy_threshold if fuzzy_threshold is not None else cfg.thresholds.fuzzy_match

    cleaned = (text or "").strip()
    if not cleaned:
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="prefilter",
            detail="Skipped empty article text.",
            status="skipped",
            db_path=db_path,
        )
        return []

    lowered = cleaned.lower()
    matches: list[PrefilterMatch] = []

    for entry in entries:
        best_match: PrefilterMatch | None = None
        for alias in entry.aliases:
            alias_clean = alias.strip()
            if not alias_clean:
                continue
            if alias_clean.lower() in lowered:
                best_match = PrefilterMatch(
                    brand=entry.brand,
                    alias_matched=alias_clean,
                    match_type="exact",
                    score=100.0,
                )
                break

            score = float(fuzz.partial_ratio(alias_clean.lower(), lowered))
            if score >= threshold:
                if best_match is None or score > best_match.score:
                    best_match = PrefilterMatch(
                        brand=entry.brand,
                        alias_matched=alias_clean,
                        match_type="fuzzy",
                        score=round(score, 2),
                    )
        if best_match is not None:
            matches.append(best_match)

    if matches:
        summary = ", ".join(f"{m.brand}({m.match_type}:{m.score:.0f})" for m in matches)
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="prefilter",
            detail=f"Matched watchlist: {summary}",
            status="ok",
            db_path=db_path,
        )
    else:
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="prefilter",
            detail="No watchlist match; skipped LLM call.",
            status="skipped",
            db_path=db_path,
        )

    return matches
