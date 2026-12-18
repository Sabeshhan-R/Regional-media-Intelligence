# Regional Media Intelligence Agent — 4-Minute Demo Script

## 0:00–0:35 | The Problem
- **Hook:** Indian PR & risk teams monitor English media in real time, yet 70%+ of regional impact happens in Tamil, Hindi, and vernacular print ePapers published every morning at 7 AM.
- **Pain:** Manual reading across Daily Thanthi, Dinamani, and Dainik Jagran is slow, expensive, and misses early regulatory or outage signals until they trend nationally.
- **Solution:** Regional Media Intelligence Agent automates fetching, local GPU OCR, multilingual brand detection, translation, brand-targeted sentiment, crisis scoring, and visual page-region evidence.

## 0:35–1:15 | Live Fetch & Ingestion Monitor
- Open **Ingestion** (`pages/1_Ingestion.py`) to show per-publication status (`Daily Thanthi`, `Dinamani`, `Dainik Jagran`), timestamps, and retry logs.
- Switch to **Home** (`app.py`): highlight the **System Health Panel** (GPU, OCR Model, API Key, DB count) and click **"Fetch today's editions"** (or **"Load saved sample result"** if offline).

## 1:15–1:50 | OCR Progress & Cost-Saving Prefilter
- Upload a regional ePaper PDF/image on **Home** and click **Run Intelligence Pipeline**.
- Point out the live `st.status` progress bar: PyMuPDF text-layer classification, 300 DPI rendering, local `Unlimited-OCR-2` on GPU (no cloud OCR cost), article bounding-box segmentation, and `RapidFuzz` (`>= 85`) prefiltering that skips decoy articles before calling Claude.

## 1:50–2:30 | Negative Crisis Alert
- Navigate to **Alerts** (`pages/2_Alerts.py`).
- Show the top metric cards and the colour-coded Alerts Table.
- Point out the **🚨 CRITICAL REGIONAL MEDIA ALERT** for **PayU** in *Daily Thanthi* (Tamil): negative sentiment on a 4-hour outage + RBI notice, Crisis Score `> 80/100`, and 1-line suggested PR action.

## 2:30–3:10 | View Evidence & Provenance Chain
- Click **View Evidence** on the Critical alert to open **Evidence** (`pages/3_Evidence.py`).
- **Left:** Original Tamil page image with the exact article bounding box highlighted.
- **Right:** Walk through the tabs — **Original OCR Text**, **English Translation**, **AI Analysis** (verbatim Tamil evidence quote + English quote + entities), and **Crisis Score Breakdown** progress bars (`30/25/20/15/10`).
- **Bottom:** Show the full provenance chain (`Alert → Analysis → Translation → OCR → Article Region → Page → PDF`) and audit timeline.

## 3:10–3:35 | Positive Opportunity Alert
- Return to **Alerts** (`pages/2_Alerts.py`) and highlight the blue **Opportunity** alert for **PayU** in *Dainik Jagran* (Hindi): Fintech Innovation Award 2026 & 200k new merchants, with PR amplification action.

## 3:35–3:50 | Human Review Queue
- Open **Review Queue** (`pages/4_Review_Queue.py`).
- Show how the `< 0.90` confidence gate automatically routes low-confidence items for human verification (Approve / Edit translation / Reject), updating `translations` and `audit_logs`.

## 3:50–4:00 | Close
- Summarize: **Local GPU OCR + RapidFuzz prefilter + Single-call Claude analysis + 0–100 Crisis Scoring + Pixel-level Evidence** — all running locally in Python, SQLite, and Streamlit.
