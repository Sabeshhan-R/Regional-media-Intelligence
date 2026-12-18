"""Evidence viewer: page region highlight, OCR/translation/AI tabs, score bars, chain, and audit."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from db import fetch_all
from pipeline.articles import draw_bbox
from ui.helpers import ensure_db_ready


def main() -> None:
    st.set_page_config(page_title="Evidence Viewer", page_icon="🔍", layout="wide")
    ensure_db_ready()
    st.title("Evidence & Provenance Viewer")

    try:
        articles = fetch_all(
            """
            SELECT a.id AS article_id, a.headline, a.body_text, a.language,
                   a.x, a.y, a.w, a.h, a.ocr_confidence,
                   p.id AS page_id, p.page_no, p.image_path, p.ocr_engine,
                   d.id AS document_id, d.edition_date, d.path AS pdf_path,
                   pub.name AS publication_name,
                   (SELECT m.brand FROM mentions m WHERE m.article_id = a.id ORDER BY m.id DESC LIMIT 1) AS brand,
                   (SELECT m.sentiment FROM mentions m WHERE m.article_id = a.id ORDER BY m.id DESC LIMIT 1) AS sentiment,
                   (SELECT al.priority FROM alerts al JOIN mentions m ON m.id = al.mention_id WHERE m.article_id = a.id ORDER BY al.id DESC LIMIT 1) AS alert_priority,
                   (SELECT al.crisis_score FROM alerts al JOIN mentions m ON m.id = al.mention_id WHERE m.article_id = a.id ORDER BY al.id DESC LIMIT 1) AS crisis_score
            FROM articles a
            JOIN pages p ON p.id = a.page_id
            JOIN documents d ON d.id = p.document_id
            JOIN publications pub ON pub.id = d.publication_id
            ORDER BY a.id DESC
            """
        )
    except Exception as exc:
        st.error(f"Failed to load articles: {exc}")
        return

    if not articles:
        st.info("No segmented articles available yet. Process an edition first.")
        return

    analyzed_articles = [r for r in articles if r.get("brand")]
    only_analyzed = st.checkbox(
        "Show only watchlist-matched / analyzed articles",
        value=bool(analyzed_articles),
        help="Uncheck to also inspect mastheads and non-matching articles skipped by the watchlist prefilter.",
    )
    visible_articles = analyzed_articles if (only_analyzed and analyzed_articles) else articles

    def _format_article_label(r: dict) -> str:
        if r.get("alert_priority"):
            score_val = float(r.get("crisis_score") or 0.0)
            tag = f"[{r['alert_priority']} {score_val:.0f} | {r['brand']}]"
        elif r.get("brand"):
            tag = f"[{r['sentiment'] or 'analyzed'} | {r['brand']}]"
        else:
            tag = "[Skipped]"
        return (
            f"{tag} Article #{r['article_id']} | {r['publication_name']} ({r['edition_date']}) "
            f"P.{r['page_no']} — {(r['headline'] or '')[:50]}"
        )

    options = {int(r["article_id"]): _format_article_label(r) for r in visible_articles}
    ids = list(options.keys())
    preselected = st.session_state.get("selected_article_id")
    default_idx = ids.index(preselected) if preselected in ids else 0
    selected_id = st.selectbox(
        "Select Article",
        ids,
        index=default_idx,
        format_func=lambda aid: options[aid],
    )
    st.session_state["selected_article_id"] = selected_id

    art = next(r for r in articles if int(r["article_id"]) == selected_id)
    translations = fetch_all(
        "SELECT * FROM translations WHERE article_id = ? ORDER BY id DESC LIMIT 1",
        (selected_id,),
    )
    mentions = fetch_all(
        "SELECT * FROM mentions WHERE article_id = ? ORDER BY id DESC LIMIT 1",
        (selected_id,),
    )
    alerts = []
    if mentions:
        alerts = fetch_all(
            "SELECT * FROM alerts WHERE mention_id = ? ORDER BY id DESC LIMIT 1",
            (mentions[0]["id"],),
        )

    trans = translations[0] if translations else {}
    ment = mentions[0] if mentions else {}
    alert = alerts[0] if alerts else {}

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Original Page Region")
        img_path = Path(str(art["image_path"]))
        if img_path.is_file():
            try:
                with Image.open(img_path) as im:
                    iw, ih = im.size
                bbox_frac = [
                    float(art["x"]) / max(1, iw),
                    float(art["y"]) / max(1, ih),
                    float(art["w"]) / max(1, iw),
                    float(art["h"]) / max(1, ih),
                ]
                highlighted = draw_bbox(img_path, bbox_frac)
                st.image(highlighted, caption=f"{art['publication_name']} — Page {art['page_no']}", use_container_width=True)
            except Exception as exc:
                st.error(f"Could not render page highlight: {exc}")
        else:
            st.warning(f"Page image not found on disk: {img_path}")

    with col_right:
        tab_ocr, tab_trans, tab_ai, tab_score = st.tabs(
            ["Original OCR Text", "English Translation", "AI Analysis", "Crisis Score Breakdown"]
        )

        with tab_ocr:
            st.markdown(f"**Headline:** {art.get('headline') or '-'}")
            st.markdown(
                f"**OCR Engine:** `{art.get('ocr_engine') or '-'}` | "
                f"**OCR Confidence:** `{float(art.get('ocr_confidence') or 0.0):.2f}`"
            )
            st.text_area("OCR Body Text", value=str(art.get("body_text") or ""), height=320, disabled=True)

        with tab_trans:
            if trans:
                st.markdown(f"**Translation Confidence:** `{float(trans.get('confidence') or 0.0):.2f}`")
                st.text_area(
                    "English Translation",
                    value=str(trans.get("english_text") or ""),
                    height=320,
                    disabled=True,
                )
            else:
                st.info("No translation recorded (article may not have matched the watchlist).")

        with tab_ai:
            if ment:
                st.markdown(
                    f"**Brand:** {ment.get('brand')} (`{ment.get('match_type')}`) | "
                    f"**Sentiment:** `{ment.get('sentiment')}` (`{ment.get('sentiment_score')}`)"
                )
                st.markdown(f"**Topic:** `{ment.get('topic')}` | **Severity:** `{ment.get('severity')}`")
                st.markdown(f"**Reason:** {ment.get('sentiment_reason') or '-'}")
                st.markdown(f"**Evidence Quote (Original):** {ment.get('evidence_quote') or '-'}")
                st.markdown(f"**Summary:** {ment.get('summary') or '-'}")
                st.markdown(f"**Suggested Action:** {ment.get('suggested_action') or '-'}")
                try:
                    entities = json.loads(ment.get("entities_json") or "{}")
                    st.json(entities)
                except Exception:
                    st.text(str(ment.get("entities_json") or ""))
            else:
                st.info("No AI brand analysis recorded for this article.")

        with tab_score:
            if alert:
                st.markdown(
                    f"**Priority:** `{alert.get('priority')}` | "
                    f"**Crisis Score:** `{float(alert.get('crisis_score') or 0.0):.2f}/100`"
                )
                try:
                    breakdown = json.loads(alert.get("score_breakdown_json") or "{}")
                    max_weights = {
                        "sentiment_severity_30": 30.0,
                        "brand_relevance_25": 25.0,
                        "topic_severity_20": 20.0,
                        "publication_reach_15": 15.0,
                        "overall_confidence_10": 10.0,
                    }
                    for key, val in breakdown.items():
                        denom = max_weights.get(key, 30.0)
                        st.write(f"{key}: **{val:.2f} / {denom:.0f}**")
                        st.progress(min(1.0, max(0.0, float(val) / denom)))
                except Exception as exc:
                    st.error(f"Could not parse score breakdown: {exc}")
            else:
                st.info("No alert score breakdown for this article.")

    st.divider()
    st.subheader("Provenance Chain & Audit Timeline")
    chain_str = (
        f"**Alert #{alert.get('id', '-')}** → "
        f"**Analysis (Mention #{ment.get('id', '-')})** → "
        f"**Translation #{trans.get('id', '-')}** → "
        f"**OCR ({art.get('ocr_engine', '-')})** → "
        f"**Article Region #{selected_id} ({art['x']},{art['y']},{art['w']},{art['h']})** → "
        f"**Page {art['page_no']}** → "
        f"**PDF `{art['pdf_path']}`**"
    )
    st.markdown(chain_str)

    evidence_bundle = {
        "article": art,
        "translation": trans,
        "mention": ment,
        "alert": alert,
    }
    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        "Download Evidence JSON",
        data=json.dumps(evidence_bundle, ensure_ascii=False, indent=2),
        file_name=f"evidence_article_{selected_id}.json",
        mime="application/json",
    )
    pdf_path = Path(str(art["pdf_path"]))
    if pdf_path.is_file():
        dl_col2.download_button(
            "Download Original PDF",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
        )

    audit_rows = fetch_all(
        """
        SELECT id, step, status, detail, timestamp
        FROM audit_logs
        WHERE article_id = ? OR (document_id = ? AND article_id IS NULL)
        ORDER BY id ASC
        """,
        (selected_id, art["document_id"]),
    )
    if audit_rows:
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No audit events found for this article.")


if __name__ == "__main__":
    main()
