"""Shared UI helpers, health checks, priority styling, and alert cards."""

import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from db import fetch_all, init_db

load_dotenv(override=True)

PRIORITY_COLORS = {
    "Critical": "#dc2626",
    "High": "#ea580c",
    "Medium": "#ca8a04",
    "Low": "#16a34a",
    "Opportunity": "#2563eb",
}


def ensure_db_ready() -> None:
    """Initialize SQLite schema safely without exposing raw tracebacks."""
    try:
        init_db()
    except Exception as exc:
        st.error(f"Database initialization error: {exc}")


@st.cache_resource(show_spinner="Loading Unlimited-OCR-2 model into GPU memory...")
def warm_unlimited_ocr2_model(model_name: str = "baidu/Unlimited-OCR-2") -> bool:
    """Load Unlimited-OCR-2 once via st.cache_resource."""
    from pipeline.ocr import _load_unlimited_ocr2_singleton

    _load_unlimited_ocr2_singleton(model_name)
    return True


def get_health_status() -> dict[str, Any]:
    """Inspect GPU availability, OCR model cache, API key, and DB document count."""
    gpu_found = False
    gpu_name = "None"
    try:
        import torch

        gpu_found = torch.cuda.is_available()
        if gpu_found:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    model_loaded = False
    try:
        from pipeline import ocr as ocr_mod

        model_loaded = ocr_mod._CACHED_MODEL is not None
    except Exception:
        pass

    api_key_set = False
    try:
        from config import load_config

        provider = load_config().llm.provider
        if provider == "gemini":
            api_key_set = bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip())
        else:
            api_key_set = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    except Exception:
        api_key_set = bool((os.getenv("GEMINI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or "").strip())

    doc_count = 0
    try:
        rows = fetch_all("SELECT COUNT(*) AS cnt FROM documents")
        doc_count = int(rows[0]["cnt"]) if rows else 0
    except Exception:
        pass

    return {
        "gpu_found": gpu_found,
        "gpu_name": gpu_name,
        "model_loaded": model_loaded,
        "api_key_set": api_key_set,
        "doc_count": doc_count,
    }


def render_health_panel() -> None:
    """Render compact system health indicators."""
    health = get_health_status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GPU", "Ready" if health["gpu_found"] else "Unavailable", health["gpu_name"])
    c2.metric("OCR Model", "Loaded" if health["model_loaded"] else "Lazy / Standby")
    c3.metric("LLM API Key", "Configured" if health["api_key_set"] else "Missing")
    c4.metric("Documents in DB", health["doc_count"])


def render_alert_card(alert: dict[str, Any], key_prefix: str = "card") -> None:
    """Render a formatted alert card with an Evidence navigation button."""
    priority = str(alert.get("priority") or "Low")
    color = PRIORITY_COLORS.get(priority, "#475569")
    header_label = (
        "🚨 CRITICAL REGIONAL MEDIA ALERT"
        if priority == "Critical"
        else f"🚨 {priority.upper()} REGIONAL MEDIA ALERT"
    )
    score = float(alert.get("crisis_score") or 0.0)
    score_display = "Opportunity" if priority == "Opportunity" else f"{score:.1f}/100"

    with st.container(border=True):
        st.markdown(
            f"<div style='border-left: 6px solid {color}; padding-left: 12px;'>"
            f"<h4 style='margin:0; color:{color};'>{header_label}</h4>"
            f"</div>",
            unsafe_allow_html=True,
        )
        col1, col2, col3 = st.columns(3)
        col1.markdown(f"**Brand:** {alert.get('brand', '-')}")
        col1.markdown(f"**Publication:** {alert.get('publication_name', '-')}")
        col1.markdown(f"**Language:** {alert.get('language', '-')}")
        col2.markdown(f"**Page:** {alert.get('page_no', '-')}")
        col2.markdown(f"**Sentiment:** {alert.get('sentiment', '-')}")
        col2.markdown(f"**Crisis Score:** {score_display}")
        col3.markdown(f"**Topic:** {alert.get('topic', '-')}")
        col3.markdown(f"**Detected:** {str(alert.get('created_at', '-'))[:19].replace('T', ' ')}")
        st.markdown(f"**Summary:** {alert.get('summary') or '-'}")
        st.markdown(f"**Suggested action:** {alert.get('suggested_action') or '-'}")

        if st.button("View Evidence", key=f"{key_prefix}_ev_{alert.get('alert_id')}"):
            st.session_state["selected_article_id"] = int(alert["article_id"])
            st.switch_page("pages/3_Evidence.py")
