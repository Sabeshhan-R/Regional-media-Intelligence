"""Initialize SQLite schema and seed publications from config.yaml."""

import sys

from config import load_config
from db import init_db, upsert_publication
from pipeline.audit import log as audit_log


def main() -> int:
    """Create database tables, seed publications, and record an audit log."""
    try:
        cfg = load_config()
        db_path = init_db()
        for pub in cfg.publications:
            upsert_publication(
                name=pub.name,
                language=pub.language,
                page_url=pub.page_url,
                adapter=pub.adapter,
                reach_weight=pub.reach_weight,
                db_path=db_path,
            )
        audit_log(
            document_id=None,
            article_id=None,
            step="init_db",
            detail=f"Initialized database at {db_path} with {len(cfg.publications)} publications.",
            status="ok",
            db_path=db_path,
        )
        print(f"Database initialized: {db_path}")
        print(f"Seeded publications : {len(cfg.publications)}")
        return 0
    except Exception as exc:
        print(f"Database initialization failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
