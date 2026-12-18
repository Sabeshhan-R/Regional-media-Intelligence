"""Human review queue for low-confidence or failed-analysis articles."""

import streamlit as st

from db import connection_scope, fetch_all, utc_now_iso
from pipeline.audit import log as audit_log
from ui.helpers import ensure_db_ready


def main() -> None:
    st.set_page_config(page_title="Review Queue", page_icon="📝", layout="wide")
    ensure_db_ready()
    st.title("Human Review Queue")

    try:
        pending = fetch_all(
            """
            SELECT r.id AS review_id, r.article_id, r.reason, r.status, r.corrected_text,
                   a.headline, a.body_text, a.ocr_confidence,
                   p.page_no, d.id AS document_id, d.edition_date, pub.name AS publication_name,
                   t.id AS translation_id, t.english_text, t.confidence AS trans_confidence
            FROM reviews r
            JOIN articles a ON a.id = r.article_id
            JOIN pages p ON p.id = a.page_id
            JOIN documents d ON d.id = p.document_id
            JOIN publications pub ON pub.id = d.publication_id
            LEFT JOIN translations t ON t.article_id = a.id
            WHERE r.status = 'pending'
            ORDER BY r.id DESC
            """
        )
    except Exception as exc:
        st.error(f"Failed to load review queue: {exc}")
        return

    if not pending:
        st.success("No pending items in the review queue.")
        return

    st.caption(f"{len(pending)} pending item(s) requiring review.")

    for item in pending:
        rev_id = int(item["review_id"])
        art_id = int(item["article_id"])
        doc_id = int(item["document_id"])

        with st.container(border=True):
            st.markdown(
                f"**Review #{rev_id}** | Article #{art_id} — {item['publication_name']} "
                f"({item['edition_date']}, P.{item['page_no']}) | Reason: `{item['reason']}`"
            )
            c1, c2 = st.columns(2)
            with c1:
                st.text_area(
                    "Original OCR Text",
                    value=str(item.get("body_text") or ""),
                    height=180,
                    disabled=True,
                    key=f"ocr_{rev_id}",
                )
            with c2:
                edited_text = st.text_area(
                    "English Translation (editable)",
                    value=str(item.get("english_text") or ""),
                    height=180,
                    key=f"edit_{rev_id}",
                )

            b1, b2, b3 = st.columns(3)
            if b1.button("Approve", key=f"app_{rev_id}"):
                try:
                    with connection_scope() as conn:
                        conn.execute(
                            "UPDATE reviews SET status = 'approved', reviewed_at = ? WHERE id = ?",
                            (utc_now_iso(), rev_id),
                        )
                    audit_log(doc_id, art_id, "review_queue", f"Approved review #{rev_id}.", status="ok")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Approve failed: {exc}")

            if b2.button("Edit translation & Save", key=f"save_{rev_id}"):
                try:
                    with connection_scope() as conn:
                        conn.execute(
                            "UPDATE reviews SET status = 'edited', corrected_text = ?, reviewed_at = ? WHERE id = ?",
                            (edited_text, utc_now_iso(), rev_id),
                        )
                        if item.get("translation_id"):
                            conn.execute(
                                "UPDATE translations SET english_text = ?, confidence = 1.0 WHERE id = ?",
                                (edited_text, int(item["translation_id"])),
                            )
                    audit_log(doc_id, art_id, "review_queue", f"Edited translation for review #{rev_id}.", status="ok")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Save translation failed: {exc}")

            if b3.button("Reject", key=f"rej_{rev_id}"):
                try:
                    with connection_scope() as conn:
                        conn.execute(
                            "UPDATE reviews SET status = 'rejected', reviewed_at = ? WHERE id = ?",
                            (utc_now_iso(), rev_id),
                        )
                    audit_log(doc_id, art_id, "review_queue", f"Rejected review #{rev_id}.", status="ok")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Reject failed: {exc}")


if __name__ == "__main__":
    main()
