"""Alerts dashboard with metrics, colour-coded table, sentiment charts, and alert cards."""

import pandas as pd
import streamlit as st

from db import fetch_all
from ui.helpers import PRIORITY_COLORS, ensure_db_ready, render_alert_card


def _style_priority(val: str) -> str:
    color = PRIORITY_COLORS.get(str(val), "#475569")
    return f"background-color: {color}; color: white; font-weight: bold;"


def main() -> None:
    st.set_page_config(page_title="Media Alerts", page_icon="🚨", layout="wide")
    ensure_db_ready()
    st.title("Media Alerts & Sentiment Dashboard")

    try:
        counts = {
            "Documents": fetch_all("SELECT COUNT(*) AS c FROM documents")[0]["c"],
            "Pages": fetch_all("SELECT COUNT(*) AS c FROM pages")[0]["c"],
            "Articles": fetch_all("SELECT COUNT(*) AS c FROM articles")[0]["c"],
            "Mentions": fetch_all("SELECT COUNT(*) AS c FROM mentions")[0]["c"],
            "Alerts": fetch_all("SELECT COUNT(*) AS c FROM alerts")[0]["c"],
            "Review Queue": fetch_all("SELECT COUNT(*) AS c FROM reviews WHERE status = 'pending'")[0]["c"],
        }
        cols = st.columns(6)
        for col, (label, val) in zip(cols, counts.items()):
            col.metric(label, val)
    except Exception as exc:
        st.error(f"Failed to load metrics: {exc}")

    st.divider()

    try:
        alerts = fetch_all(
            """
            SELECT al.id AS alert_id, al.crisis_score, al.priority, al.status AS alert_status,
                   al.created_at, m.brand, m.sentiment, m.topic, m.summary, m.suggested_action,
                   a.id AS article_id, p.page_no, pub.name AS publication_name, pub.language
            FROM alerts al
            JOIN mentions m ON m.id = al.mention_id
            JOIN articles a ON a.id = m.article_id
            JOIN pages p ON p.id = a.page_id
            JOIN documents d ON d.id = p.document_id
            JOIN publications pub ON pub.id = d.publication_id
            ORDER BY al.crisis_score DESC, al.id DESC
            """
        )
    except Exception as exc:
        st.error(f"Failed to load alerts: {exc}")
        alerts = []

    st.subheader("Alerts Table")
    if alerts:
        df = pd.DataFrame(alerts)
        display_cols = [
            "alert_id", "priority", "brand", "publication_name", "language",
            "page_no", "sentiment", "crisis_score", "topic", "alert_status", "created_at",
        ]
        styled = df[display_cols].style.map(_style_priority, subset=["priority"])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.subheader("Alert Cards")
        for row in alerts:
            render_alert_card(row, key_prefix="alerts_page")
    else:
        st.info("No alerts raised yet. Upload or fetch an edition on the Home page.")

    st.divider()
    st.subheader("Sentiment Breakdown by Publication & Language")
    try:
        mentions = fetch_all(
            """
            SELECT pub.name AS publication, pub.language AS language,
                   COALESCE(m.sentiment, 'neutral') AS sentiment
            FROM mentions m
            JOIN articles a ON a.id = m.article_id
            JOIN pages p ON p.id = a.page_id
            JOIN documents d ON d.id = p.document_id
            JOIN publications pub ON pub.id = d.publication_id
            """
        )
        if mentions:
            mdf = pd.DataFrame(mentions)
            mdf["pub_lang"] = mdf["publication"] + " (" + mdf["language"] + ")"
            pivot = pd.crosstab(mdf["pub_lang"], mdf["sentiment"])
            st.bar_chart(pivot)
        else:
            st.info("No brand mentions analyzed yet.")
    except Exception as exc:
        st.error(f"Could not render sentiment chart: {exc}")


if __name__ == "__main__":
    main()
