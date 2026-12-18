# Regional Media Intelligence Agent

Automated regional Indian newspaper ePaper ingestion, local GPU OCR (`baidu/Unlimited-OCR-2` with Tesseract fallback), article segmentation, multilingual watchlist prefiltering (`RapidFuzz`), English translation and brand-targeted sentiment analysis (`gemini-3.5-flash-lite` default, Anthropic optional), crisis risk scoring, alerting, and visual page-region evidence verification.

## Requirements

- **Python**: 3.10+ (tested on 3.11)
- **GPU**: NVIDIA CUDA GPU with >= 8–12 GB VRAM recommended for `baidu/Unlimited-OCR-2` in `bfloat16` (tested on NVIDIA RTX A2000 12GB). If no GPU is present, the app automatically degrades to Tesseract or precomputed demo mode.
- **Tesseract OCR** (optional fallback): install Tesseract with `tam`, `hin`, and `eng` traineddata.
- **LLM API Key**: `GEMINI_API_KEY` in `.env` for Gemini (default in `config.yaml`), or `ANTHROPIC_API_KEY` if switching `llm.provider` to `anthropic`.

## Setup

```powershell
cd regional-media-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

Initialize the database and precompute offline demo samples:

```powershell
python -m scripts.init_db
python -m scripts.precompute_samples --restore
```

## Useful Commands

| Purpose | Command |
|---|---|
| Check Python & CUDA GPU | `python scripts/check_env.py` |
| Run unit tests | `python -m unittest discover -s tests -v` |
| Fetch one ePaper edition | `python -m ingest.run --publication "Daily Thanthi" --date 2026-12-17` |
| Run morning scheduler (07:15–10:00 IST) | `python -m ingest.scheduler` |
| Process a document end-to-end | `python -m pipeline.orchestrator --document-id 1` |
| Launch Streamlit UI | `streamlit run app.py` |
