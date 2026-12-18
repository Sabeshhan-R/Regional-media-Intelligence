"""Ingestion status, manual fetch triggers, and retry/audit log."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from config import load_config
from db import fetch_all
from ingest.run import ingest_edition
from ui.helpers import ensure_db_ready

IST = ZoneInfo("Asia/Kolkata")


def _derive_pub_status(pub_name: str, today_str: str) -> tuple[str, str]:
    docs = fetch_all(
        """
        SELECT d.status, d.created_at
        FROM documents d
        JOIN publications p ON p.id = d.publication_id
        WHERE p.name = ? AND d.edition_date = ?
        ORDER BY d.id DESC LIMIT 1
        """,
        (pub_name, today_str),
    )
    if docs:
        return str(docs[0]["status"]), str(docs[0]["created_at"])

    logs = fetch_all(
        """
        SELECT status, detail, timestamp
        FROM audit_logs
        WHERE step IN ('ingest', 'scheduler') AND detail LIKE ?
        ORDER BY id DESC LIMIT 1
        """,
        (f"%{pub_name}%",),
    )
    if logs:
        raw_status = str(logs[0]["status"]).lower()
        if raw_status == "unavailable":
            return "not yet published / unavailable", str(logs[0]["timestamp"])
        if raw_status in {"error", "gave up"}:
            return "failed", str(logs[0]["timestamp"])
    return "not yet published", "-"


def main() -> None:
    st.set_page_config(page_title="Ingestion Monitor", page_icon="📥", layout="wide")
    ensure_db_ready()
    cfg = load_config()

    st.title("ePaper Ingestion Monitor")
    today_ist = datetime.now(IST).date()
    st.caption(f"Edition date (IST): {today_ist.isoformat()}")

    for pub in cfg.publications:
        status_str, ts_str = _derive_pub_status(pub.name, today_ist.isoformat())
        c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
        c1.markdown(f"**{pub.name}** (`{pub.language}`)")
        c2.markdown(f"Status: `{status_str}`")
        c3.markdown(f"Last update: `{ts_str[:19].replace('T', ' ')}`")
        if c4.button("Fetch now", key=f"fetch_{pub.name}"):
            with st.spinner(f"Fetching {pub.name}..."):
                try:
                    res = ingest_edition(
                        publication=pub,
                        edition_date=today_ist,
                        data_dir=cfg.app.data_dir,
                        auto_process=True,
                    )
                    if res.status in {"success", "duplicate"}:
                        st.success(f"{pub.name}: {res.reason}")
                    else:
                        st.warning(f"{pub.name} ({res.status}): {res.reason}")
                except Exception as exc:
                    st.error(f"Fetch failed for {pub.name}: {exc}")

    st.divider()
    st.subheader("Ingestion & Retry Log")
    try:
        logs = fetch_all(
            """
            SELECT id, document_id, step, status, detail, timestamp
            FROM audit_logs
            WHERE step IN ('ingest', 'scheduler', 'manual_upload')
            ORDER BY id DESC
            LIMIT 100
            """
        )
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        else:
            st.info("No ingestion logs recorded yet.")
    except Exception as exc:
        st.error(f"Could not load ingestion logs: {exc}")


if __name__ == "__main__":
    main()
