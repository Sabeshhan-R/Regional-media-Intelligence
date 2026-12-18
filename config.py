"""Configuration loader and validator for Regional Media Intelligence Agent."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_OCR_ENGINES = {"unlimited_ocr2", "tesseract", "auto"}
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


@dataclass(frozen=True)
class AppConfig:
    """Application paths and metadata."""

    name: str
    data_dir: str
    db_path: str


@dataclass(frozen=True)
class PublicationConfig:
    """Monitored newspaper publication configuration."""

    name: str
    language: str
    page_url: str
    adapter: str
    reach_weight: float


@dataclass(frozen=True)
class WatchlistEntry:
    """Monitored brand and its multilingual aliases."""

    brand: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class OcrConfig:
    """OCR engine configuration."""

    engine: str
    model_name: str
    tesseract_langs: str
    dpi: int


@dataclass(frozen=True)
class LlmConfig:
    """LLM client configuration."""

    provider: str
    model: str
    max_tokens: int


@dataclass(frozen=True)
class ThresholdsConfig:
    """Pipeline quality and matching thresholds."""

    review_confidence: float
    fuzzy_match: int


@dataclass(frozen=True)
class ScoringConfig:
    """Crisis risk scoring weights and alert threshold."""

    weights: dict[str, int]
    crisis_threshold: int


@dataclass(frozen=True)
class Config:
    """Validated root configuration."""

    app: AppConfig
    publications: tuple[PublicationConfig, ...]
    watchlist: tuple[WatchlistEntry, ...]
    ocr: OcrConfig
    llm: LlmConfig
    thresholds: ThresholdsConfig
    scoring: ScoringConfig


def _require_dict(data: Any, section: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{section}' must be a mapping.")
    return data


def load_config(config_path: str | Path | None = None) -> Config:
    """Load and validate config.yaml into a typed Config object."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    root = _require_dict(raw, "root")

    app_raw = _require_dict(root.get("app"), "app")
    app = AppConfig(
        name=str(app_raw.get("name", "")).strip(),
        data_dir=str(app_raw.get("data_dir", "data")).strip(),
        db_path=str(app_raw.get("db_path", "data/media_intel.db")).strip(),
    )
    if not app.name or not app.db_path:
        raise ValueError("Config 'app.name' and 'app.db_path' must be non-empty.")

    pubs_raw = root.get("publications")
    if not isinstance(pubs_raw, list) or not pubs_raw:
        raise ValueError("Config 'publications' must be a non-empty list.")
    publications: list[PublicationConfig] = []
    for idx, item in enumerate(pubs_raw):
        p = _require_dict(item, f"publications[{idx}]")
        reach = float(p.get("reach_weight", 0.0))
        if not (0.0 < reach <= 1.0):
            raise ValueError(f"Publication '{p.get('name')}' reach_weight must be in (0, 1].")
        pub = PublicationConfig(
            name=str(p.get("name", "")).strip(),
            language=str(p.get("language", "")).strip(),
            page_url=str(p.get("page_url", "")).strip(),
            adapter=str(p.get("adapter", "")).strip(),
            reach_weight=reach,
        )
        if not all([pub.name, pub.language, pub.page_url, pub.adapter]):
            raise ValueError(f"Publication at index {idx} is missing required fields.")
        publications.append(pub)

    watch_raw = root.get("watchlist")
    if not isinstance(watch_raw, list) or not watch_raw:
        raise ValueError("Config 'watchlist' must be a non-empty list.")
    watchlist: list[WatchlistEntry] = []
    for idx, item in enumerate(watch_raw):
        w = _require_dict(item, f"watchlist[{idx}]")
        brand = str(w.get("brand", "")).strip()
        aliases_raw = w.get("aliases", [])
        if not brand or not isinstance(aliases_raw, list) or not aliases_raw:
            raise ValueError(f"Watchlist entry at index {idx} must define 'brand' and non-empty 'aliases'.")
        aliases = tuple(str(a).strip() for a in aliases_raw if str(a).strip())
        if not aliases:
            raise ValueError(f"Watchlist entry '{brand}' has no valid aliases.")
        watchlist.append(WatchlistEntry(brand=brand, aliases=aliases))

    ocr_raw = _require_dict(root.get("ocr"), "ocr")
    engine = str(ocr_raw.get("engine", "auto")).strip()
    if engine not in VALID_OCR_ENGINES:
        raise ValueError(f"Invalid ocr.engine '{engine}'. Must be one of {sorted(VALID_OCR_ENGINES)}.")
    ocr = OcrConfig(
        engine=engine,
        model_name=str(ocr_raw.get("model_name", "baidu/Unlimited-OCR-2")).strip(),
        tesseract_langs=str(ocr_raw.get("tesseract_langs", "hin+tam+eng")).strip(),
        dpi=int(ocr_raw.get("dpi", 200)),
    )
    if ocr.dpi <= 0:
        raise ValueError("Config 'ocr.dpi' must be positive.")

    llm_raw = _require_dict(root.get("llm"), "llm")
    llm = LlmConfig(
        provider=str(llm_raw.get("provider", "anthropic")).strip(),
        model=str(llm_raw.get("model", "claude-sonnet-4-6")).strip(),
        max_tokens=int(llm_raw.get("max_tokens", 1024)),
    )
    if not llm.provider or not llm.model or llm.max_tokens <= 0:
        raise ValueError("Config 'llm' fields must be valid and 'max_tokens' > 0.")

    thresh_raw = _require_dict(root.get("thresholds"), "thresholds")
    review_conf = float(thresh_raw.get("review_confidence", 0.90))
    fuzzy_match = int(thresh_raw.get("fuzzy_match", 85))
    if not (0.0 <= review_conf <= 1.0):
        raise ValueError("Config 'thresholds.review_confidence' must be between 0.0 and 1.0.")
    if not (0 <= fuzzy_match <= 100):
        raise ValueError("Config 'thresholds.fuzzy_match' must be between 0 and 100.")
    thresholds = ThresholdsConfig(review_confidence=review_conf, fuzzy_match=fuzzy_match)

    scoring_raw = _require_dict(root.get("scoring"), "scoring")
    weights_raw = _require_dict(scoring_raw.get("weights"), "scoring.weights")
    weights = {str(k): int(v) for k, v in weights_raw.items()}
    if not weights or any(v < 0 for v in weights.values()) or sum(weights.values()) != 100:
        raise ValueError("Config 'scoring.weights' must contain non-negative integers summing to 100.")
    crisis_threshold = int(scoring_raw.get("crisis_threshold", 70))
    if not (0 <= crisis_threshold <= 100):
        raise ValueError("Config 'scoring.crisis_threshold' must be between 0 and 100.")
    scoring = ScoringConfig(weights=weights, crisis_threshold=crisis_threshold)

    return Config(
        app=app,
        publications=tuple(publications),
        watchlist=tuple(watchlist),
        ocr=ocr,
        llm=llm,
        thresholds=thresholds,
        scoring=scoring,
    )


def save_watchlist(
    entries: list[WatchlistEntry] | tuple[WatchlistEntry, ...],
    config_path: str | Path | None = None,
) -> tuple[WatchlistEntry, ...]:
    """Persist updated watchlist entries to config.yaml with Unicode support."""
    if not entries:
        raise ValueError("Watchlist must contain at least one company.")

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    serialized: list[dict[str, Any]] = []
    normalized: list[WatchlistEntry] = []
    for entry in entries:
        brand = entry.brand.strip()
        if not brand:
            raise ValueError("Company/brand name cannot be empty.")
        deduped_aliases: list[str] = []
        seen_lower: set[str] = set()
        for alias in (brand, *entry.aliases):
            cleaned = str(alias).strip()
            if cleaned and cleaned.lower() not in seen_lower:
                deduped_aliases.append(cleaned)
                seen_lower.add(cleaned.lower())
        serialized.append({"brand": brand, "aliases": deduped_aliases})
        normalized.append(WatchlistEntry(brand=brand, aliases=tuple(deduped_aliases)))

    raw["watchlist"] = serialized
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)

    return tuple(normalized)


def upsert_watchlist_brand(
    brand: str,
    aliases: list[str] | tuple[str, ...] = (),
    config_path: str | Path | None = None,
) -> tuple[WatchlistEntry, ...]:
    """Add a new company or update an existing company's aliases in config.yaml."""
    brand_clean = brand.strip()
    if not brand_clean:
        raise ValueError("Company/brand name cannot be empty.")

    cfg = load_config(config_path)
    updated: list[WatchlistEntry] = []
    replaced = False
    new_entry = WatchlistEntry(
        brand=brand_clean,
        aliases=tuple(a.strip() for a in aliases if str(a).strip()) or (brand_clean,),
    )
    for existing in cfg.watchlist:
        if existing.brand.lower() == brand_clean.lower():
            updated.append(new_entry)
            replaced = True
        else:
            updated.append(existing)
    if not replaced:
        updated.append(new_entry)
    return save_watchlist(updated, config_path=config_path)


def remove_watchlist_brand(
    brand: str,
    config_path: str | Path | None = None,
) -> tuple[WatchlistEntry, ...]:
    """Remove a company from the watchlist in config.yaml."""
    brand_clean = brand.strip()
    cfg = load_config(config_path)
    remaining = [w for w in cfg.watchlist if w.brand.lower() != brand_clean.lower()]
    if len(remaining) == len(cfg.watchlist):
        raise ValueError(f"Company '{brand_clean}' not found in watchlist.")
    if not remaining:
        raise ValueError("Cannot remove the last company from the watchlist.")
    return save_watchlist(remaining, config_path=config_path)
