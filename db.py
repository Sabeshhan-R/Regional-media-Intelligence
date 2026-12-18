"""SQLite schema and data access helpers for Regional Media Intelligence Agent."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import load_config

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "media_intel.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS publications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    page_url TEXT NOT NULL,
    adapter TEXT NOT NULL,
    reach_weight REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    publication_id INTEGER NOT NULL,
    edition_date TEXT NOT NULL,
    source_url TEXT,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    FOREIGN KEY (publication_id) REFERENCES publications(id)
);

CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    page_no INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    page_type TEXT,
    ocr_engine TEXT,
    ocr_text TEXT,
    ocr_confidence REAL,
    FOREIGN KEY (document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL,
    headline TEXT,
    body_text TEXT NOT NULL,
    language TEXT,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    w INTEGER NOT NULL,
    h INTEGER NOT NULL,
    ocr_confidence REAL,
    FOREIGN KEY (page_id) REFERENCES pages(id)
);

CREATE TABLE IF NOT EXISTS translations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL,
    english_text TEXT NOT NULL,
    confidence REAL,
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE TABLE IF NOT EXISTS mentions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL,
    brand TEXT NOT NULL,
    match_type TEXT NOT NULL,
    sentiment TEXT,
    sentiment_score REAL,
    sentiment_reason TEXT,
    evidence_quote TEXT,
    topic TEXT,
    severity TEXT,
    suggested_action TEXT,
    summary TEXT,
    entities_json TEXT,
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mention_id INTEGER NOT NULL,
    crisis_score REAL NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    score_breakdown_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (mention_id) REFERENCES mentions(id)
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    corrected_text TEXT,
    reviewed_at TEXT,
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER,
    article_id INTEGER,
    step TEXT NOT NULL,
    detail TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    timestamp TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id),
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
CREATE INDEX IF NOT EXISTS idx_pages_document_id ON pages(document_id);
CREATE INDEX IF NOT EXISTS idx_articles_page_id ON articles(page_id);
CREATE INDEX IF NOT EXISTS idx_mentions_article_id ON mentions(article_id);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_audit_logs_document_id ON audit_logs(document_id);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from argument or config.yaml."""
    if db_path is not None:
        return Path(db_path)
    try:
        cfg = load_config()
        base_dir = Path(__file__).resolve().parent
        configured = Path(cfg.app.db_path)
        return configured if configured.is_absolute() else base_dir / configured
    except Exception:
        return DEFAULT_DB_PATH


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def connection_scope(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and closes connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Initialize all database tables and indexes."""
    path = resolve_db_path(db_path)
    with connection_scope(path) as conn:
        conn.executescript(SCHEMA_SQL)
    return path


def upsert_publication(
    name: str,
    language: str,
    page_url: str,
    adapter: str,
    reach_weight: float,
    db_path: str | Path | None = None,
) -> int:
    """Insert or update a publication by name and return its row id."""
    with connection_scope(db_path) as conn:
        conn.execute(
            """
            INSERT INTO publications (name, language, page_url, adapter, reach_weight)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                language = excluded.language,
                page_url = excluded.page_url,
                adapter = excluded.adapter,
                reach_weight = excluded.reach_weight
            """,
            (name, language, page_url, adapter, reach_weight),
        )
        row = conn.execute("SELECT id FROM publications WHERE name = ?", (name,)).fetchone()
        conn.commit()
        return int(row["id"])


def insert_document(
    publication_id: int,
    edition_date: str,
    source_url: str | None,
    path: str,
    sha256: str,
    status: str = "pending",
    created_at: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a document row and return its id."""
    ts = created_at or utc_now_iso()
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (publication_id, edition_date, source_url, path, sha256, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (publication_id, edition_date, source_url, path, sha256, status, ts),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_document_status(
    document_id: int,
    status: str,
    db_path: str | Path | None = None,
) -> None:
    """Update the processing status of a document."""
    with connection_scope(db_path) as conn:
        conn.execute("UPDATE documents SET status = ? WHERE id = ?", (status, document_id))
        conn.commit()


def insert_page(
    document_id: int,
    page_no: int,
    image_path: str,
    page_type: str | None = None,
    ocr_engine: str | None = None,
    ocr_text: str | None = None,
    ocr_confidence: float | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a page row and return its id."""
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO pages (document_id, page_no, image_path, page_type, ocr_engine, ocr_text, ocr_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (document_id, page_no, image_path, page_type, ocr_engine, ocr_text, ocr_confidence),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_article(
    page_id: int,
    body_text: str,
    x: int,
    y: int,
    w: int,
    h: int,
    headline: str | None = None,
    language: str | None = None,
    ocr_confidence: float | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an article region row and return its id."""
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO articles (page_id, headline, body_text, language, x, y, w, h, ocr_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (page_id, headline, body_text, language, x, y, w, h, ocr_confidence),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_translation(
    article_id: int,
    english_text: str,
    confidence: float | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an article translation row and return its id."""
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO translations (article_id, english_text, confidence)
            VALUES (?, ?, ?)
            """,
            (article_id, english_text, confidence),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_mention(
    article_id: int,
    brand: str,
    match_type: str,
    sentiment: str | None = None,
    sentiment_score: float | None = None,
    sentiment_reason: str | None = None,
    evidence_quote: str | None = None,
    topic: str | None = None,
    severity: str | None = None,
    suggested_action: str | None = None,
    summary: str | None = None,
    entities_json: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a brand mention row and return its id."""
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO mentions (
                article_id, brand, match_type, sentiment, sentiment_score,
                sentiment_reason, evidence_quote, topic, severity,
                suggested_action, summary, entities_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                article_id,
                brand,
                match_type,
                sentiment,
                sentiment_score,
                sentiment_reason,
                evidence_quote,
                topic,
                severity,
                suggested_action,
                summary,
                entities_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_alert(
    mention_id: int,
    crisis_score: float,
    priority: str,
    score_breakdown_json: str,
    status: str = "open",
    created_at: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an alert row and return its id."""
    ts = created_at or utc_now_iso()
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO alerts (mention_id, crisis_score, priority, status, score_breakdown_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (mention_id, crisis_score, priority, status, score_breakdown_json, ts),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_review(
    article_id: int,
    reason: str,
    status: str = "pending",
    corrected_text: str | None = None,
    reviewed_at: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a human-review queue row and return its id."""
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO reviews (article_id, reason, status, corrected_text, reviewed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (article_id, reason, status, corrected_text, reviewed_at),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_audit_log(
    step: str,
    detail: str,
    status: str = "ok",
    document_id: int | None = None,
    article_id: int | None = None,
    timestamp: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an audit_logs row and return its id."""
    ts = timestamp or utc_now_iso()
    with connection_scope(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (document_id, article_id, step, detail, status, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (document_id, article_id, step, detail, status, ts),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_all(
    query: str,
    params: tuple[Any, ...] = (),
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run a SELECT query and return rows as dictionaries."""
    with connection_scope(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
