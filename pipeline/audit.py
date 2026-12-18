"""Audit logging helper for pipeline stages."""

import sys
from pathlib import Path

from db import insert_audit_log


def log(
    document_id: int | None,
    article_id: int | None,
    step: str,
    detail: str,
    status: str = "ok",
    db_path: str | Path | None = None,
) -> int | None:
    """Write a timestamped row to audit_logs without raising on DB errors."""
    try:
        return insert_audit_log(
            step=step,
            detail=detail,
            status=status,
            document_id=document_id,
            article_id=article_id,
            db_path=db_path,
        )
    except Exception as exc:
        print(f"[audit] Failed to write audit log for step '{step}': {exc}", file=sys.stderr)
        return None
