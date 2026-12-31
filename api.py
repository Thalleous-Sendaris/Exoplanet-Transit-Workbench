import math
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline import analyze_target
from supabase_store import get_cached_run, list_recent_runs, save_cached_run

app = FastAPI(title="Exoplanet Workbench API")

raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allow_origins = (
    ["*"]
    if raw_origins == "*"
    else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

assets_dir = Path("assets")
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


class AnalyzeRequest(BaseModel):
    target: str = "TIC 25155310"
    period_min: float = 1.0
    period_max: float = 10.0
    include_tpf: bool = False
    max_sectors: int = Field(4, ge=1, le=8)
    search_more: bool = False
    force_refresh: bool = False


def _clean_float(value) -> float | None:
    fv = float(value)
    return None if not math.isfinite(fv) else fv


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_pts: int = 900):
    if len(x) <= max_pts:
        xs, ys = x, y
    else:
        idx = np.linspace(0, len(x) - 1, max_pts).astype(int)
        xs, ys = x[idx], y[idx]

    return [_clean_float(v) for v in xs], [_clean_float(v) for v in ys]


def _downsample_peaks(x: np.ndarray, y: np.ndarray, buckets: int = 800):
    """Keep the highest point of each bucket so narrow BLS peaks survive."""
    y_safe = np.where(np.isfinite(y), y, -np.inf)
    idx = [c[np.argmax(y_safe[c])] for c in np.array_split(np.arange(len(x)), min(buckets, len(x)))]
    return [_clean_float(v) for v in x[idx]], [_clean_float(v) for v in y[idx]]


def _sanitize_json(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, (np.floating, np.integer)):
        return _clean_float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "exoplanet-workbench"}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    if req.period_max <= req.period_min:
        raise HTTPException(status_code=400, detail="period_max must be greater than period_min")

    target_clean = req.target.strip()
    cache_key = (
        f"v21|{req.max_sectors}|{req.search_more}|{target_clean.lower()}|{req.period_min}|{req.period_max}|{int(req.include_tpf)}"
    )

    if not req.force_refresh:
        cached = get_cached_run(cache_key)
        if cached is not None:
            return _sanitize_json(cached)

    try:
        res = analyze_target(
            target=target_clean,
            period_min=req.period_min,
            period_max=req.period_max,
            include_tpf=req.include_tpf,
            max_sectors=req.max_sectors,
            search_more=req.search_more,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    p_x, p_y = _downsample_peaks(res.period_grid, res.bls_power)
    ok = np.isfinite(res.binned_flux)  # empty phase bins (data gaps) are NaN
    b_x, b_y = _downsample_xy(res.binned_phase[ok], res.binned_flux[ok], 1500)
    f_x, f_y = _downsample_xy(res.folded_phase, res.folded_flux, 3000)
    c_x, c_y = _downsample_xy(res.clean_time, res.clean_flux, 4000)

    r_x, r_y = _downsample_xy(res.raw_time, res.raw_flux, 4000)
    t_x, t_y = _downsample_xy(res.raw_time, res.trend_flux, 4000)

    payload = _sanitize_json(
        {
            "target": res.target,
            "period_days": res.period_days,
            "period_measured": res.period_measured,
            "transits": res.transits,
            "checks": res.checks,
            "aperture": res.aperture,
            "eclipse": res.eclipse,
            "star": res.star,
            "planets": res.planets,
            "extra_signals": res.extra_signals,
            "baseline_spikes": res.baseline_spikes,
            "raw": {"x": r_x, "y": r_y},
            "trend": {"x": t_x, "y": t_y},
            "model_fit": res.model_fit,
            "t0_btjd": res.t0_btjd,
            "duration_days": res.duration_days,
            "depth_frac": res.depth_frac,
            "radius_ratio": res.radius_ratio,
            "half_period_ratio": res.half_period_ratio,
            "double_period_ratio": res.double_period_ratio,
            "odd_even_ratio": res.odd_even_ratio,
            "secondary_depth_ratio": res.secondary_depth_ratio,
            "boundary_hit": res.boundary_hit,
            "sector_label": res.sector_label,
            "n_cadences": res.n_cadences,
            "suggested_periods": res.suggested_periods,
            "n_transits_observed": res.n_transits_observed,
            "n_transits_detected": res.n_transits_detected,
            "v_shape_ratio": res.v_shape_ratio,
            "jackknife_max_shift": res.jackknife_max_shift,
            "transit_snr": res.transit_snr,
            "duration_period_ratio": res.duration_period_ratio,
            "split_depth_ratio": res.split_depth_ratio,
            "centroid_shift_px": res.centroid_shift_px,
            "neighbor_count_gaia": res.neighbor_count_gaia,
            "odd_even_sigma": res.odd_even_sigma,
            "red_noise_snr": res.red_noise_snr,
            "dilution_frac_gaia": res.dilution_frac_gaia,
            "vetting_score": res.vetting_score,
            "vetting_disposition": res.vetting_disposition,
            "elapsed_sec": res.elapsed_sec,
            "include_tpf_used": res.include_tpf_used,
            "gaia_status": res.gaia_status,
            "n_sectors_available": res.n_sectors_available,
            "warnings": res.warnings,
            "periodogram": {"x": p_x, "y": p_y},
            "folded": {"x": f_x, "y": f_y},
            "binned": {"x": b_x, "y": b_y},
            "detrended": {"x": c_x, "y": c_y},
            "cached": False,
        }
    )

    # Never cache a partial result: a later run should try again
    if not any("could not be loaded" in w or "diagnostics failed" in w for w in res.warnings):
        save_cached_run(
            cache_key=cache_key,
            target=res.target,
            period_min=req.period_min,
            period_max=req.period_max,
            include_tpf=req.include_tpf,
            payload=payload,
        )
    return payload


@app.get("/api/runs")
def recent_runs(limit: int = 20):
    return {"runs": list_recent_runs(min(max(limit, 1), 50))}
