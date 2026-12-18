"""Home / Upload page for Regional Media Intelligence Agent."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import fitz  # PyMuPDF
import streamlit as st

from config import load_config, remove_watchlist_brand, upsert_watchlist_brand
from db import insert_document, upsert_publication
from ingest.download import slugify_publication
from ingest.run import ingest_edition
from ingest.validate import validate_pdf
from pipeline.audit import log as audit_log
from pipeline.demo_data import restore_precomputed_demo
from pipeline.orchestrator import process_document, reprocess_watchlist
from ui.helpers import ensure_db_ready, get_health_status, render_health_panel, warm_unlimited_ocr2_model

IST = ZoneInfo("Asia/Kolkata")


def _save_uploaded_as_pdf(uploaded_bytes: bytes, filename: str, target_pdf: Path) -> None:
    target_pdf.parent.mkdir(parents=True, exist_ok=True)
    if filename.lower().endswith(".pdf"):
        target_pdf.write_bytes(uploaded_bytes)
        return

    # Wrap uploaded PNG/JPG image into a 1-page PDF for uniform pipeline processing
    img_doc = fitz.open(stream=uploaded_bytes, filetype=Path(filename).suffix.lstrip("."))
    pdf_bytes = img_doc.convert_to_pdf()
    img_doc.close()
    pdf_doc = fitz.open("pdf", pdf_bytes)
    pdf_doc.save(str(target_pdf))
    pdf_doc.close()


def main() -> None:
    st.set_page_config(
        page_title="Regional Media Intelligence Agent",
        page_icon="📰",
        layout="wide",
    )
    ensure_db_ready()
    cfg = load_config()

    st.title("Regional Media Intelligence Agent")
    st.caption("Automated regional ePaper ingestion, local GPU OCR, brand sentiment, and crisis alerting.")

    health = get_health_status()
    missing_deps: list[str] = []
    if not health["gpu_found"]:
        missing_deps.append("CUDA GPU")
    if not health["api_key_set"]:
        missing_deps.append("GEMINI_API_KEY" if cfg.llm.provider == "gemini" else "ANTHROPIC_API_KEY")

    if missing_deps:
        if health["doc_count"] == 0:
            try:
                restore_precomputed_demo()
            except Exception:
                pass
        st.warning(
            f"Demo Fallback Mode Active ({', '.join(missing_deps)} unavailable): "
            "Showing precomputed sample results with no GPU, internet, or API key required."
        )

    render_health_panel()
    st.divider()

    with st.expander("Monitored Companies (Watchlist)", expanded=False):
        st.caption(
            "Add or update companies and their regional-language aliases (English, Tamil, Hindi). "
            "New uploads, fetched editions, and re-scans will use this list."
        )
        for entry in cfg.watchlist:
            w_col1, w_col2 = st.columns([5, 1])
            w_col1.markdown(f"**{entry.brand}** — {', '.join(f'`{a}`' for a in entry.aliases)}")
            if w_col2.button(
                "Remove",
                key=f"remove_brand_{entry.brand}",
                disabled=len(cfg.watchlist) <= 1,
                use_container_width=True,
            ):
                try:
                    remove_watchlist_brand(entry.brand)
                    st.success(f"Removed '{entry.brand}' from watchlist.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not remove '{entry.brand}': {exc}")

        with st.form("add_company_form", clear_on_submit=True):
            f_col1, f_col2 = st.columns([1, 2])
            new_brand = f_col1.text_input("Company / Brand Name", placeholder="e.g. Swiggy")
            new_aliases_raw = f_col2.text_input(
                "Aliases (comma-separated, optional)",
                placeholder="e.g. Swiggy, ஸ்விக்கி, स्विगी",
            )
            submitted = st.form_submit_button("Add / Update Company")
            if submitted:
                if not new_brand.strip():
                    st.error("Please enter a company / brand name.")
                else:
                    aliases = [a.strip() for a in new_aliases_raw.split(",") if a.strip()]
                    try:
                        upsert_watchlist_brand(new_brand.strip(), aliases)
                        st.success(f"Saved '{new_brand.strip()}' to watchlist.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save company: {exc}")

        if st.button("Re-scan existing documents for watchlist", use_container_width=False):
            with st.spinner("Scanning existing OCR'd articles against updated watchlist..."):
                try:
                    res = reprocess_watchlist()
                    st.success(
                        f"Scanned {res['articles_scanned']} articles and found "
                        f"{res['new_mentions']} new brand mention(s)."
                    )
                except Exception as exc:
                    st.error(f"Re-scan failed: {exc}")

    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.subheader("Pipeline Controls")
        ocr_options = ["auto", "unlimited_ocr2", "tesseract"]
        default_idx = ocr_options.index(cfg.ocr.engine) if cfg.ocr.engine in ocr_options else 0
        selected_engine = st.selectbox("OCR Engine", ocr_options, index=default_idx)

        if st.button("Preload Unlimited-OCR-2 Model", use_container_width=True):
            try:
                warm_unlimited_ocr2_model(cfg.ocr.model_name)
                st.success("Unlimited-OCR-2 model loaded into GPU memory.")
            except Exception as exc:
                st.error(f"Could not load OCR model: {exc}")

        if st.button("Load saved sample result", use_container_width=True):
            try:
                counts = restore_precomputed_demo()
                st.success(
                    f"Loaded demo snapshot: {counts['documents']} docs, "
                    f"{counts['alerts']} alerts (Critical + Opportunity), "
                    f"{counts['reviews']} pending review."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load saved sample result: {exc}")

        st.markdown("---")
        if st.button("Fetch today's editions", type="primary", use_container_width=True):
            today_ist = datetime.now(IST).date()
            with st.status(f"Fetching editions for {today_ist.isoformat()}...", expanded=True) as status_box:
                for pub in cfg.publications:
                    st.write(f"Fetching **{pub.name}**...")
                    try:
                        res = ingest_edition(
                            publication=pub,
                            edition_date=today_ist,
                            data_dir=cfg.app.data_dir,
                            auto_process=True,
                            engine_name=selected_engine,
                        )
                        st.write(f"• {pub.name}: `{res.status}` — {res.reason}")
                    except Exception as exc:
                        st.write(f"• {pub.name}: `error` — {exc}")
                status_box.update(label="Fetch & processing complete.", state="complete")

    with col_left:
        st.subheader("Manual PDF / Page Image Upload")
        pub_names = [p.name for p in cfg.publications]
        pub_name = st.selectbox("Publication", pub_names)
        pub_cfg = next(p for p in cfg.publications if p.name == pub_name)
        lang_override = st.selectbox(
            "Language",
            ["ta", "hi", "en"],
            index=["ta", "hi", "en"].index(pub_cfg.language) if pub_cfg.language in {"ta", "hi", "en"} else 0,
        )
        edition_date = st.date_input("Edition Date", value=datetime.now(IST).date())
        uploaded_file = st.file_uploader(
            "Upload ePaper PDF or Page Image (PNG/JPG)",
            type=["pdf", "png", "jpg", "jpeg"],
        )

        if st.button("Run Intelligence Pipeline", disabled=uploaded_file is None):
            if uploaded_file is not None:
                try:
                    pub_id = upsert_publication(
                        name=pub_cfg.name,
                        language=lang_override,
                        page_url=pub_cfg.page_url,
                        adapter="manual_upload",
                        reach_weight=pub_cfg.reach_weight,
                    )
                    date_str = edition_date.isoformat()
                    slug = slugify_publication(pub_cfg.name)
                    ts_suffix = datetime.now(IST).strftime("%H%M%S")
                    target_pdf = Path(cfg.app.data_dir) / "raw" / slug / f"{date_str}_{ts_suffix}.pdf"
                    _save_uploaded_as_pdf(uploaded_file.getvalue(), uploaded_file.name, target_pdf)

                    val = validate_pdf(
                        target_pdf,
                        publication_id=pub_id,
                        edition_date=date_str,
                        check_pub_date=False,
                    )
                    if not val.valid:
                        target_pdf.unlink(missing_ok=True)
                        st.error(f"Uploaded file is invalid: {val.reason}")
                    elif val.is_duplicate:
                        target_pdf.unlink(missing_ok=True)
                        st.warning(f"Duplicate document detected: {val.reason}")
                    else:
                        doc_id = insert_document(
                            publication_id=pub_id,
                            edition_date=date_str,
                            source_url=f"upload://{uploaded_file.name}",
                            path=str(target_pdf),
                            sha256=val.sha256,
                            status="downloaded",
                        )
                        audit_log(doc_id, None, "manual_upload", f"Uploaded {uploaded_file.name}", status="ok")

                        with st.status("Running pipeline stages...", expanded=True) as status_box:
                            prog_bar = st.progress(0.0)

                            def _cb(stage: str, msg: str, frac: float) -> None:
                                st.write(f"**[{stage}]** {msg}")
                                prog_bar.progress(frac)

                            summary = process_document(
                                document_id=doc_id,
                                progress_callback=_cb,
                                engine_name=selected_engine,
                            )
                            status_box.update(
                                label=f"Pipeline finished ({summary.get('status')})",
                                state="complete" if summary.get("status") == "complete" else "error",
                            )

                        st.success(
                            f"Processed document #{doc_id}: {summary.get('pages_processed', 0)} pages, "
                            f"{summary.get('articles_segmented', 0)} articles, "
                            f"{summary.get('mentions_found', 0)} brand mentions, "
                            f"{len(summary.get('alerts', []))} alerts."
                        )
                except Exception as exc:
                    st.error(f"Pipeline execution failed: {exc}")


if __name__ == "__main__":
    main()
