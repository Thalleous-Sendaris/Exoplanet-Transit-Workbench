# Exoplanet-Transition-Workbench
A screening and vetting workbench for TESS SPOC light curves built with FastAPI, vanilla JS/Chart.js, an optional Streamlit export tool, and a Supabase (`vetting_runs`) cache.

> **Scope & Disclaimer:** This tool is for **screening and triage only**—not exoplanet confirmation or full Bayesian validation (such as `triceratops` or `vespa`). Always verify candidates against multi-sector data, centroids, and follow-up observations.

## Features
- **Two-pass masked BLS** detrending and period search (`pipeline.py`).
- **Statistical & alias diagnostics:** white-noise and red-noise binned SNR, odd/even depth ratio + significance, V-shape ratio, secondary eclipse check, `P/2` and `2P` harmonic ratios, and jackknife stability.
- **Optional TPF / Gaia DR3 checks:** gated behind `include_tpf` to prevent request timeouts and TAP `503` errors from blocking standard runs.
- **Composite vetting summary:** deterministic `0–100` score and `PASS` / `REVIEW` / `FLAG` disposition.
- **Persistent caching & exports:** Supabase PostgREST caching (`supabase_store.py`), `/api/runs` history, JSON/Markdown downloads in the web UI, and a Streamlit export app (`app.py`).

## Project Layout
- `pipeline.py` — BLS vetting engine, diagnostics, scoring, and optional TPF/Gaia helpers.
- `api.py` — FastAPI backend, `/api/health`, `/api/analyze`, `/api/runs`, and static UI serving.
- `supabase_store.py` — Read/write/list helpers for Supabase `vetting_runs`.
- `index.html` + `assets/` — Static frontend UI and Chart.js visualizations.
- `app.py` — Streamlit side utility for interactive inspection and Markdown/JSON export.

## Local Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

