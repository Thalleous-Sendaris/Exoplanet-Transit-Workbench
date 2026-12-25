import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pipeline import analyze_target

app = FastAPI(title="Exoplanet Workbench API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from pathlib import Path
from fastapi.staticfiles import StaticFiles

assets_dir = Path("assets")
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


class AnalyzeRequest(BaseModel):
    target: str = "TIC 25155310"
    period_min: float = 1.0
    period_max: float = 10.0
    include_tpf: bool = False

def _downsample_xy(x: np.ndarray, y: np.ndarray, max_pts: int = 900):
    if len(x) <= max_pts:
        return [float(v) for v in x], [float(v) for v in y]
    idx = np.linspace(0, len(x) - 1, max_pts).astype(int)
    return [float(v) for v in x[idx]], [float(v) for v in y[idx]]

from fastapi.responses import FileResponse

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
    try:
        res = analyze_target(
            target=req.target.strip(),
            period_min=req.period_min,
            period_max=req.period_max,
            include_tpf=req.include_tpf,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    p_x, p_y = _downsample_xy(res.period_grid, res.bls_power, 800)
    f_x, f_y = _downsample_xy(res.binned_phase, res.binned_flux, 500)
    c_x, c_y = _downsample_xy(res.clean_time, res.clean_flux, 900)

    return {
        "target": res.target,
        "period_days": res.period_days,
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
        "detrended": {"x": c_x, "y": c_y},
    }
