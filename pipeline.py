"""The science. analyze_target() is the entry point.

Steps: load TESS sectors, remove slow brightness changes, search for repeating dips
(box least squares), hide the dips and search again, then test the result and fit a
transit model. Screening only: nothing here confirms a planet.
Units: time in BTJD days, flux relative to 1, depth as a fraction.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import TypedDict
import numpy as np
from functools import lru_cache
import lightkurve as lk


class VettingDiagnostics(TypedDict):
    """Results of the checks on the light curve."""
    odd_even_ratio: float | None
    odd_even_sigma: float | None
    secondary_depth_ratio: float | None
    boundary_hit: bool
    sector_label: str | None
    n_cadences: int
    n_transits_observed: int
    n_transits_detected: int
    v_shape_ratio: float | None
    jackknife_max_shift: float | None
    transit_snr: float | None
    red_noise_snr: float | None
    duration_period_ratio: float | None
    split_depth_ratio: float | None
    centroid_shift_px: float | None
    neighbor_count_gaia: int | None
    dilution_frac_gaia: float | None


class TPFDiagnostics(TypedDict):
    """Results of the checks on the image pixels."""
    centroid_shift_px: float | None
    neighbor_count_gaia: int | None
    dilution_frac_gaia: float | None
    warnings: list[str]
    tpf_used: bool
    gaia_status: str


@dataclass
class TransitResult:
    """Everything one analysis produces."""
    target: str
    period_days: float
    t0_btjd: float
    duration_days: float
    depth_frac: float
    radius_ratio: float
    half_period_ratio: float | None
    double_period_ratio: float | None
    warnings: list[str]
    raw_time: np.ndarray
    raw_flux: np.ndarray
    clean_time: np.ndarray
    clean_flux: np.ndarray
    period_grid: np.ndarray
    bls_power: np.ndarray
    folded_phase: np.ndarray
    folded_flux: np.ndarray
    binned_phase: np.ndarray
    binned_flux: np.ndarray
    odd_even_ratio: float | None = None
    secondary_depth_ratio: float | None = None
    boundary_hit: bool = False
    sector_label: str | None = None
    n_cadences: int = 0
    suggested_periods: list[float] = field(default_factory=list)
    n_transits_observed: int = 0
    n_transits_detected: int = 0
    v_shape_ratio: float | None = None
    jackknife_max_shift: float | None = None
    transit_snr: float | None = None
    duration_period_ratio: float | None = None
    split_depth_ratio: float | None = None
    centroid_shift_px: float | None = None
    neighbor_count_gaia: int | None = None
    odd_even_sigma: float | None = None
    red_noise_snr: float | None = None
    dilution_frac_gaia: float | None = None
    vetting_score: int | None = None
    vetting_disposition: str | None = None
    elapsed_sec: float | None = None
    include_tpf_used: bool = False
    gaia_status: str | None = None
    n_sectors_available: int | None = None
    period_measured: bool = True
    transits: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    model_fit: dict | None = None
    aperture: dict | None = None
    eclipse: dict | None = None
    star: dict | None = None
    planets: list = field(default_factory=list)
    extra_signals: list = field(default_factory=list)
    baseline_spikes: list = field(default_factory=list)
    trend_flux: np.ndarray | None = None

def _ratio_near(periods: np.ndarray, power_grid: np.ndarray, max_pow: float, target_p: float) -> float | None:
    """Periodogram strength near a given period, relative to the peak."""
    if (
        periods.ndim != 1
        or power_grid.ndim != 1
        or periods.size == 0
        or periods.size != power_grid.size
        or not np.isfinite(target_p)
        or not np.isfinite(max_pow)
        or max_pow <= 0
    ):
        return None
    if target_p < periods[0] or target_p > periods[-1]:
        return None
    idx = int(np.argmin(np.abs(periods - target_p)))
    if abs(periods[idx] - target_p) < 0.05:
        power = float(power_grid[idx])
        return power / max_pow if np.isfinite(power) else None
    return 0.0


def _uniform_errors(lc):
    """Give every cadence the same robust error so one bad flux_err cannot dominate BLS."""
    flux = np.asarray(lc.flux.value, dtype=float)
    sigma = 1.4826 * float(np.nanmedian(np.abs(flux - np.nanmedian(flux))))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Light curve has no measurable scatter.")
    out = lc.copy()
    out.flux_err = np.full(flux.size, sigma) * out.flux.unit
    return out


def _load_sectors(target: str, max_sectors: int):
    """Download one 2-minute SPOC product per sector, normalize each, and stitch."""
    search = lk.search_lightcurve(target, mission="TESS", author="SPOC", exptime=120)
    if len(search) == 0:
        raise ValueError(f"No TESS SPOC 2-minute light curve found for '{target}'.")
    rows: dict[int, int] = {}
    for i, sector in enumerate(search.table["sequence_number"]):
        rows.setdefault(int(sector), i)

    times, fluxes, errors, used, warnings = [], [], [], [], []
    # One at a time: lightkurve swaps sys.stdout while downloading, which is not thread-safe
    for sector in sorted(rows)[:max_sectors]:
        try:
            lc = search[rows[sector]].download().remove_nans().normalize()
        except Exception as exc:
            warnings.append(f"Sector {sector} could not be loaded: {exc}")
            continue
        times.append(np.asarray(lc.time.value, dtype=float))
        fluxes.append(np.asarray(lc.flux.value, dtype=float))
        errors.append(np.asarray(lc.flux_err.value, dtype=float))
        used.append(sector)

    if not used:
        raise ValueError(f"Unable to download any TESS light curve for '{target}'.")
    time = np.concatenate(times)
    order = np.argsort(time)
    stitched = lk.LightCurve(
        time=time[order],
        flux=np.concatenate(fluxes)[order],
        flux_err=np.concatenate(errors)[order],
    )
    try:
        stitched.meta["TICID"] = int(search.table["target_name"][0])
    except Exception:
        pass
    return stitched, used, len(rows), warnings


def _period_grid(period_min, period_max, baseline, minimum, cap=60000):
    """Steps proportional to the period: the same timing accuracy everywhere, with far fewer trials."""
    needed = int(np.ceil(np.log(period_max / period_min) * 2 * baseline / 0.05))
    n = max(minimum, min(needed, cap))
    periods = np.geomspace(period_min, period_max, n)
    periods[0], periods[-1] = period_min, period_max
    return periods, needed > cap


def _bin_for_search(lc, minutes=10):
    """Average into short bins so the period search is faster."""
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    _, idx = np.unique(np.floor(t * 1440 / minutes), return_inverse=True)
    n = np.bincount(idx)
    return lk.LightCurve(
        time=np.bincount(idx, t) / n,
        flux=np.bincount(idx, f) / n,
        flux_err=np.ones(n.size),
    )


def _error_scale(time, flux, period, t0, duration, sigma):
    """Measure fake transits where none is expected: how much bigger is the real scatter?"""
    order = np.argsort(time)
    t, f = time[order], flux[order]
    scores = []
    for mid in np.linspace(t[0], t[-1], 1500):
        if abs((mid - t0 + 0.5 * period) % period - 0.5 * period) < 3.5 * duration:
            continue
        edges = mid + duration * np.array([-3, -0.5, 0.5, 3])
        a, b = np.searchsorted(t, edges[0]), np.searchsorted(t, edges[1])
        c, d = np.searchsorted(t, edges[2], "right"), np.searchsorted(t, edges[3], "right")
        n, nb, na = c - b, b - a, d - c
        if n < 2 or nb < n / 2 or na < n / 2:
            continue
        depth = 0.5 * (f[a:b].mean() + f[c:d].mean()) - f[b:c].mean()
        scores.append(depth / (sigma * np.sqrt(1 / n + 0.25 / nb + 0.25 / na)))
    if len(scores) < 30:
        return 1.0
    scores = np.array(scores)
    return max(1.0, 1.4826 * float(np.median(np.abs(scores - np.median(scores)))))


def _transit_table(time, flux, period, t0, duration):
    """Depth of every transit against its own local baseline, from both sides."""
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    inside = np.abs(phase) <= 0.5 * duration
    out = flux[~inside]
    sigma = 1.4826 * float(np.median(np.abs(out - np.median(out))))
    scale = _error_scale(time, flux, period, t0, duration, sigma)
    epochs = np.rint((time - t0) / period).astype(int)
    rows = []
    for e in np.unique(epochs[inside]):
        sel = inside & (epochs == e)
        near = (epochs == e) & ~inside & (np.abs(phase) <= 3 * duration)
        before, after = flux[near & (phase < 0)], flux[near & (phase > 0)]
        n = int(sel.sum())
        # A transit seen from one side only cannot be told apart from a slope
        if n < 2 or before.size < n / 2 or after.size < n / 2:
            continue
        base = 0.5 * float(before.mean() + after.mean())
        error = scale * sigma * float(np.sqrt(1 / n + 0.25 / before.size + 0.25 / after.size))
        rows.append({"mid_time": float(t0 + e * period), "depth": base - float(flux[sel].mean()),
                     "error": error, "points": n})
    return rows


def _aperture_test(target, sectors, period, t0, duration, window):
    """Transit depth in a small, standard and large pixel aperture."""
    from scipy.ndimage import binary_dilation
    rows = {"small": [], "standard": [], "large": []}
    for sector in sectors[:4]:
        try:
            tpf = lk.search_targetpixelfile(
                target, mission="TESS", author="SPOC", sector=sector, exptime=120)[0].download()
            standard = np.asarray(tpf.pipeline_mask, dtype=bool)
            bright = np.nanmedian(np.asarray(tpf.flux.value, dtype=float), axis=0)
            order = np.argsort(np.where(standard, bright, -np.inf).ravel())[::-1]
            small = np.zeros(standard.size, dtype=bool)
            small[order[:max(1, int(standard.sum()) // 2)]] = True
            masks = {"small": small.reshape(standard.shape), "standard": standard,
                     "large": binary_dilation(standard)}
            for name, mask in masks.items():
                lc = tpf.to_lightcurve(aperture_mask=mask).remove_nans().normalize()
                t = np.asarray(lc.time.value, dtype=float)
                near = np.abs((t - t0 + 0.5 * period) % period - 0.5 * period) <= 0.75 * duration
                flat = lc.flatten(window_length=window, mask=near)
                f = np.asarray(flat.flux.value, dtype=float)
                ok = np.isfinite(f) & (f < 1 + 5 * np.nanstd(f))
                rows[name] += _transit_table(t[ok], f[ok], period, t0, duration)
        except Exception as exc:
            print(f"[aperture] sector {sector} skipped: {exc}")
    if not all(rows.values()):
        return None
    out = {}
    for name, items in rows.items():
        w = np.array([1 / r["error"] ** 2 for r in items])
        out[name] = {"depth": float(np.average([r["depth"] for r in items], weights=w)),
                     "error": float(w.sum() ** -0.5)}
    small, large = out["small"], out["large"]
    combined = float(np.hypot(small["error"], large["error"]))
    base = out["standard"]["depth"]
    if base <= 5 * out["standard"]["error"]:
        status = "inconclusive"
    elif abs(large["depth"] - small["depth"]) > 3 * combined:
        status = "failed"
    else:
        status = "passed"
    out["status"] = status
    out["detectable"] = 3 * combined / base if base > 0 else None
    return out


@lru_cache(maxsize=32)
def _tic_row(ticid):
    """Fetch a star's TESS Input Catalog entry, remembered between calls."""
    from astroquery.mast import Catalogs
    return Catalogs.query_criteria(catalog="Tic", ID=ticid)[0]


def _stellar_properties(ticid):
    """Catalogue values with errors. Missing values stay missing: nothing is assumed."""
    try:
        row = _tic_row(int(ticid))
    except Exception as exc:
        print(f"[star] catalogue unavailable: {exc}")
        return None

    def value(key):
        """Read one catalogue number, or None if missing."""
        try:
            x = float(row[key])
        except Exception:
            return None
        return x if np.isfinite(x) else None

    out = {k: {"value": value(k), "error": value("e_" + k)}
           for k in ("rad", "mass", "Teff", "logg", "lum", "MH")}
    out["source"] = f"TESS Input Catalog (MAST), TIC {int(ticid)}"
    return out


def _planet_properties(star, label, period, rp, rp_err, from_model):
    """Physical values that follow from the radius ratio and the catalogue star."""
    if not star:
        return None
    get = lambda k: star[k]["value"]
    radius, mass, teff, lum = get("rad"), get("mass"), get("Teff"), get("lum")
    out = {"label": label, "from_model": from_model, "radius": None, "radius_error": None,
           "a_au": None, "insolation": None, "teq": None, "insolation_error": None, "teq_error": None}
    if radius:
        out["radius"] = rp * radius * 109.076
        if rp_err is not None and star["rad"]["error"] is not None:
            out["radius_error"] = out["radius"] * float(np.hypot(rp_err / rp, star["rad"]["error"] / radius))
    if mass:
        a = float((mass * (period / 365.25) ** 2) ** (1 / 3))
        out["a_au"] = a
        if lum:
            out["insolation"] = lum / a ** 2
            if star["lum"]["error"] is not None:
                out["insolation_error"] = out["insolation"] * float(np.hypot(
                    star["lum"]["error"] / lum, 2 / 3 * (star["mass"]["error"] or 0) / mass))
        if teff and radius:
            out["teq"] = teff * float(np.sqrt(radius * 0.00465047 / (2 * a)))
            if star["Teff"]["error"] is not None:
                out["teq_error"] = out["teq"] * float(np.hypot(
                    star["Teff"]["error"] / teff, 0.5 * (star["rad"]["error"] or 0) / radius))
    return out


def _stellar_a_rs(ticid, period):
    """Expected a/R* and its error from the TESS Input Catalog mass and radius."""
    try:
        row = _tic_row(int(ticid))
        mass, radius = float(row["mass"]), float(row["rad"])
        value = 4.2096 * mass ** (1 / 3) / radius * period ** (2 / 3)
        rel = np.hypot(float(row["e_mass"]) / mass / 3, float(row["e_rad"]) / radius)
        if not np.isfinite(value):
            return None
        return float(value), float(value * (rel if np.isfinite(rel) and rel > 0 else 0.1))
    except Exception as exc:
        print(f"[model fit] no stellar parameters: {exc}")
        return None


def _fit_transit(time, flux, period, t0, duration, depth, prior=None):
    """Fit a limb-darkened (Mandel-Agol) model. Limb darkening is fixed, orbit circular."""
    try:  # an optional extra: a missing library must not stop the whole analysis
        import setuptools  # noqa: F401  (supplies distutils on Python 3.12+)
        import batman
        from scipy.optimize import least_squares
    except ImportError as exc:
        print(f"[model fit] unavailable: {exc}")
        return None

    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    keep = np.abs(phase) < 2.5 * duration
    x, y = phase[keep], flux[keep]

    def model(x, rp, b, a, dt, base):
        """Predicted brightness of the transit for one set of parameters."""
        m = batman.TransitParams()
        m.t0, m.per, m.rp, m.a = dt, period, rp, a
        m.inc = np.degrees(np.arccos(min(b / a, 1.0)))
        m.ecc, m.w, m.u, m.limb_dark = 0.0, 90.0, [0.2, 0.3], "quadratic"
        return base * batman.TransitModel(m, x, supersample_factor=3, exp_time=2 / 1440).light_curve(m)

    rp0 = float(np.sqrt(max(depth, 1e-6)))
    a0 = float(np.clip(period / (np.pi * duration), 3, 400))
    sigma = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    def residuals(p):
        """Difference between data and model, in units of the noise."""
        r = (y - model(x, *p)) / sigma
        return r if prior is None else np.append(r, (p[2] - prior[0]) / prior[1])

    if prior is not None:
        a0 = prior[0]
    try:
        fit = least_squares(
            residuals, [rp0, 0.5, float(np.clip(a0, 3, 400)), 0.0, 1.0],
            bounds=([0.005, 0, 2, -duration, 0.99], [0.3, 1.2, 500, duration, 1.01]),
            x_scale=[0.01, 0.1, 5, 0.01, 0.001],
        )
        best, cov = fit.x, np.linalg.pinv(fit.jac.T @ fit.jac)
    except Exception:
        return None
    err = np.sqrt(np.abs(np.diag(cov)))
    grid = np.linspace(-2.5 * duration, 2.5 * duration, 200)
    curve = {"x": (grid * 24).tolist(), "y": model(grid, *best).tolist()}
    return {"curve": curve, "rp": float(best[0]), "rp_err": float(err[0]), "b": float(best[1]), "b_err": float(err[1]),
            "a_rs": float(best[2]), "a_rs_err": float(err[2]),
            "constrained": bool(err[1] < 0.3), "used_stellar_prior": prior is not None}


def _phase(t, period, t0):
    """Time from the nearest transit centre, in days."""
    return (t - t0 + 0.5 * period) % period - 0.5 * period


def _next_signal(found, periods, raw_lc, window):
    """Mask every signal already found, search what is left, and vet the winner."""
    raw_t = np.asarray(raw_lc.time.value, dtype=float)

    def flatten(protect):
        """Flatten with the given signals protected, then remove the ones already found."""
        mask = np.zeros(raw_t.size, dtype=bool)
        for per, start, width in protect:
            mask |= np.abs(_phase(raw_t, per, start)) <= width
        flat = np.asarray(raw_lc.flatten(window_length=window, mask=mask).flux.value, dtype=float)
        use = np.isfinite(flat) & (flat < 1 + 5 * np.nanstd(flat))
        # Drop the edges next to data gaps, where slopes mimic dips (chosen without looking at depth)
        breaks = np.flatnonzero(np.diff(raw_t) > 0.1)
        for edge in np.concatenate([[raw_t[0], raw_t[-1]], raw_t[breaks], raw_t[breaks + 1]]):
            use &= np.abs(raw_t - edge) > 0.25
        for per, start, width in found:
            use &= np.abs(_phase(raw_t, per, start)) > width
        return raw_t[use], flat[use]

    t, f = flatten(found)
    lc = lk.LightCurve(time=t, flux=f, flux_err=np.ones(t.size))
    wide = _uniform_errors(_bin_for_search(lc)).to_periodogram(
        method="bls", period=periods, frequency_factor=1e9, oversample=3)
    best = float(wide.period_at_max_power.value)
    near = np.linspace(max(periods[0], best * 0.998), min(periods[-1], best * 1.002), 201)
    fine = lc.to_periodogram(method="bls", period=near, frequency_factor=1e9)
    p = float(fine.period_at_max_power.value)
    start = float(fine.transit_time_at_max_power.value)
    dur = float(fine.duration_at_max_power.value)
    # Flatten again with the candidate protected too, so smoothing does not eat it
    t, f = flatten(found + [(p, start, 0.75 * dur)])
    rows = _transit_table(t, f, p, start, dur)
    if not rows:
        return None

    def mean(items):
        """Average depth weighted by each error."""
        w = np.array([1 / r["error"] ** 2 for r in items])
        return float(np.average([r["depth"] for r in items], weights=w)), float(w.sum() ** -0.5)

    depth, depth_error = mean(rows)
    snr = depth / depth_error
    parity = [int(np.rint((r["mid_time"] - start) / p)) % 2 for r in rows]
    even = [r for r, k in zip(rows, parity) if k == 0]
    odd = [r for r, k in zip(rows, parity) if k == 1]
    ratio = ratio_sigma = None
    if even and odd:
        (do, eo), (de, ee) = mean(odd), mean(even)
        if de > 0:
            ratio, ratio_sigma = do / de, abs(do - de) / float(np.hypot(eo, ee))
    half = _transit_table(t, f, p, start + p / 2, dur)
    secondary = mean(half)[0] / depth if half and depth > 0 else None
    if secondary is not None and secondary <= 0:
        secondary = None
    checks = _reliability(rows, snr, ratio, ratio_sigma, secondary, None)
    checks[4]["status"] = _secondary(t, f, p, start, dur, depth)["status"]
    # A leftover of an earlier signal matches its period family AND its timing
    related = any(
        any(abs(p / per / k - 1) < 0.01 for k in (1 / 3, 0.5, 1, 2, 3))
        and abs(_phase(start, min(p, per), other)) < 2 * width
        for per, other, width in found
    )
    failed = any(c["status"] == "failed" for c in checks)
    status = ("alias of an earlier signal" if related
              else "failed a check" if failed and snr >= 8
              else "worth following up" if snr >= 8 and len(rows) >= 3 else "not significant")
    fit = None
    if status == "worth following up":
        fit = _fit_transit(t, f, p, start, dur, depth,
                           prior=_stellar_a_rs(raw_lc.meta.get("TICID"), p))
    for r in rows:
        dt = t - r["mid_time"]
        keep = np.abs(dt) <= 2.5 * dur
        r["x"], r["y"] = np.round(dt[keep] * 24, 4).tolist(), np.round(f[keep], 6).tolist()
    return {"period": p, "t0": start, "duration": dur, "depth": depth, "snr": snr, "status": status,
            "checks": checks, "model_fit": fit, "transits": rows}


def _baseline_spikes(time, trend):
    """Largest sharp excursions of the removed baseline."""
    ok = np.isfinite(trend)
    t, d = time[ok], trend[ok] - np.nanmedian(trend)
    limit = 6 * 1.4826 * float(np.median(np.abs(d)))
    found = []
    for i in np.argsort(-np.abs(d)):
        if abs(d[i]) <= limit or len(found) == 5:
            break
        if all(abs(t[i] - s["time"]) > 0.5 for s in found):
            found.append({"time": float(t[i]), "ppm": float(d[i] * 1e6)})
    return found


def _secondary(time, flux, period, t0, duration, depth):
    """Look half an orbit later and say how deep an eclipse could still be hiding."""
    rows = _transit_table(time, flux, period, t0 + period / 2, duration)
    if not rows or depth <= 0:
        return {"status": "not evaluated", "depth": None, "limit": None}
    w = np.array([1 / r["error"] ** 2 for r in rows])
    found = float(np.average([r["depth"] for r in rows], weights=w))
    error = float(w.sum() ** -0.5)
    limit = max(found, 0.0) + 3 * error
    if found > 3 * error:
        status = "failed" if found / depth >= 0.35 else "passed"
    else:
        status = "passed" if limit / depth < 0.35 else "inconclusive"
    return {"status": status, "depth": found, "error": error, "limit": limit,
            "detected": bool(found > 3 * error), "fraction": limit / depth}


def _reliability(rows, snr, odd_even, oe_sigma, secondary, centroid):
    """Each check is passed, failed, inconclusive or not evaluated."""
    def check(name, status):
        """One named outcome."""
        return {"name": name, "status": status}

    def verdict(value, ok):
        """Passed, failed or not evaluated."""
        return "not evaluated" if value is None else "passed" if ok() else "failed"

    consistency = "not evaluated"
    if len(rows) >= 2:
        d = np.array([r["depth"] for r in rows])
        err = np.array([r["error"] for r in rows])
        mean = np.average(d, weights=1 / err ** 2)
        from scipy.stats import chi2
        p_value = chi2.sf(np.sum(((d - mean) / err) ** 2), len(d) - 1)
        consistency = "failed" if p_value < 0.001 else "inconclusive" if p_value < 0.05 else "passed"
    return [
        check("Repeated transits", "passed" if len(rows) >= 3 else "inconclusive" if len(rows) == 2 else "failed"),
        check("Signal to noise", verdict(snr, lambda: snr >= 7)),
        check("Depth consistency", consistency),
        check("Odd/even", verdict(odd_even, lambda: 0.7 <= odd_even <= 1.4 and not (
            (oe_sigma or 0) >= 3 and not 0.85 <= odd_even <= 1.18))),
        check("Secondary eclipse", "inconclusive" if secondary is None else "passed" if secondary < 0.35 else "failed"),
        check("Centroid", verdict(centroid, lambda: centroid < 0.25)),
    ]


def _format_sector_label(sectors: object) -> str | None:
    """Human-readable list of the sectors used."""
    if sectors is None:
        return None

    labels: list[str] = []
    for sector in np.asarray(sectors).reshape(-1):
        if sector is None or (isinstance(sector, (float, np.floating)) and not np.isfinite(sector)):
            continue
        label = str(sector)
        if label not in labels:
            labels.append(label)

    return f"Sector {', '.join(labels)}" if labels else None


def _first_sector(sectors: object) -> int | None:
    """First sector number from a value or list."""
    if sectors is None:
        return None

    for sector in np.asarray(sectors).reshape(-1):
        try:
            sector_number = float(sector)
        except (TypeError, ValueError):
            continue
        if np.isfinite(sector_number) and sector_number.is_integer():
            return int(sector_number)
    return None

_GAIA_CACHE: dict[tuple[float, float, float, float], tuple[int | None, float | None, str | None]] = {}

def _run_gaia_query(gaia, adql: str):
    """Ask the Gaia archive for stars near a position."""
    try:
        return gaia.launch_job_async(adql).get_results()
    except Exception:
        return gaia.launch_job(adql).get_results()

def _query_gaia_neighbors(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 60.0,
    delta_mag_max: float = 5.0,
) -> tuple[int | None, float | None, str | None]:
    """Query Gaia DR3 cone search for neighbors & estimate aperture dilution."""
    try:
        from astropy.coordinates import SkyCoord
        from astroquery.gaia import Gaia
    except ImportError as exc:
        return None, None, f"Gaia crowding diagnostics unavailable: {exc}"

    try:
        coord = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
        Gaia.ROW_LIMIT = 200
        adql = (
            f"SELECT TOP 200 source_id, ra, dec, phot_g_mean_mag "
            f"FROM gaiadr3.gaia_source "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_arcsec / 3600.0})) = 1 "
            f"AND phot_g_mean_mag IS NOT NULL"
        )
        cache_key = (ra_deg, dec_deg, radius_arcsec, delta_mag_max)
        if cache_key in _GAIA_CACHE:
            return _GAIA_CACHE[cache_key]
        tbl = _run_gaia_query(Gaia, adql)
        if tbl is None or len(tbl) == 0:
            return 0, 0.0, None

        nbr_coords = SkyCoord(ra=tbl["ra"], dec=tbl["dec"], frame="icrs")
        seps = np.asarray(coord.separation(nbr_coords).arcsec, dtype=float)
        mags = np.asarray(tbl["phot_g_mean_mag"], dtype=float)
        valid = np.isfinite(seps) & np.isfinite(mags)
        seps = seps[valid]
        mags = mags[valid]
        if seps.size == 0:
            return None, None, "Gaia returned no neighbors with valid positions and magnitudes."

        target_candidates = np.flatnonzero(seps <= 5.0)
        if target_candidates.size == 0:
            return None, None, "Could not match the target to a Gaia source within 5 arcsec."
        target_idx = int(target_candidates[np.argmin(seps[target_candidates])])
        target_mag = float(mags[target_idx])

        mask_nbr = (
            (np.arange(seps.size) != target_idx)  # never count the target itself
            & (seps <= radius_arcsec)
            & ((mags - target_mag) <= delta_mag_max)
        )
        n_nbr = int(np.count_nonzero(mask_nbr))

        # Gaussian PSF (sigma ~ 21" TESS pixel scale) flux-ratio dilution estimate
        sigma_psf = 21.0
        nbr_seps = seps[mask_nbr]
        nbr_mags = mags[mask_nbr]
        weights = np.exp(-0.5 * (nbr_seps / sigma_psf) ** 2)
        flux_target = 10.0 ** (-0.4 * target_mag)
        flux_nbrs = float(np.sum(weights * (10.0 ** (-0.4 * nbr_mags))))
        denom = flux_target + flux_nbrs
        dilution = float(flux_nbrs / denom) if denom > 0 else 0.0
        result = (n_nbr, dilution, None)
        _GAIA_CACHE[cache_key] = result
        return result
    except Exception as exc:
        return None, None, f"Gaia DR3 crowding query failed: {exc}"


def compute_tpf_diagnostics(
    target: str,
    period: float,
    t0: float,
    duration: float,
    sector: object = None,
) -> TPFDiagnostics:
    """Check whether the light's centre moves during transit."""
    result: TPFDiagnostics = {
        "centroid_shift_px": None,
        "neighbor_count_gaia": None,
        "dilution_frac_gaia": None,
        "warnings": [],
        "tpf_used": False,
        "gaia_status": "not_checked",
    }

    try:
        search_result = lk.search_targetpixelfile(
            target,
            mission="TESS",
            author="SPOC",
            sector=sector,
            limit=1,
        )
        if len(search_result) == 0:
            result["warnings"].append("No TESS SPOC target pixel file found for centroid diagnostics.")
            return result

        tpf = search_result[0].download()
        if tpf is None:
            result["warnings"].append("Unable to download a TESS SPOC target pixel file for centroid diagnostics.")
            return result
        result["tpf_used"] = True
    except Exception as exc:
        result["warnings"].append(f"TPF centroid diagnostics failed: {exc}")
        return result

    try:
        tpf_time = np.asarray(tpf.time.value, dtype=float)
        centroid_cols, centroid_rows = tpf.estimate_centroids(aperture_mask="pipeline")
        cols = np.asarray(centroid_cols.value, dtype=float)
        rows = np.asarray(centroid_rows.value, dtype=float)
        valid = np.isfinite(tpf_time) & np.isfinite(cols) & np.isfinite(rows)
        phase = (tpf_time - t0 + 0.5 * period) % period - 0.5 * period
        in_transit = valid & (np.abs(phase) <= 0.5 * duration)
        out_of_transit = valid & ~in_transit
        if np.count_nonzero(in_transit) < 2 or np.count_nonzero(out_of_transit) < 2:
            result["warnings"].append(
                "Not enough valid in-transit and out-of-transit TPF cadences for centroid diagnostics."
            )
        else:
            delta_col = float(np.median(cols[in_transit]) - np.median(cols[out_of_transit]))
            delta_row = float(np.median(rows[in_transit]) - np.median(rows[out_of_transit]))
            result["centroid_shift_px"] = float(np.hypot(delta_col, delta_row))
    except Exception as exc:
        result["warnings"].append(f"TPF centroid calculation failed: {exc}")

    try:
        ra_deg = float(tpf.ra)
        dec_deg = float(tpf.dec)
        if np.isfinite(ra_deg) and np.isfinite(dec_deg):
            n_nbr, dilution, warning = _query_gaia_neighbors(ra_deg, dec_deg)
            result["neighbor_count_gaia"] = n_nbr
            result["dilution_frac_gaia"] = dilution
            result["gaia_status"] = (
                "available"
                if n_nbr is not None and dilution is not None and warning is None
                else "unavailable"
            )
            if warning is not None:
                result["warnings"].append(warning)
        else:
            result["gaia_status"] = "unavailable"
            result["warnings"].append("TPF coordinates are invalid; Gaia crowding diagnostics were skipped.")
    except Exception as exc:
        result["gaia_status"] = "unavailable"
        result["warnings"].append(f"Gaia crowding diagnostics failed: {exc}")

    return result

def compute_vetting_diagnostics(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration: float,
    period_min: float,
    period_max: float,
    sectors: object = None,
) -> VettingDiagnostics:
    """Depth, odd/even, secondary and noise measurements."""
    times = np.asarray(time, dtype=float)
    fluxes = np.asarray(flux, dtype=float)
    if times.ndim != 1 or fluxes.ndim != 1 or times.size != fluxes.size:
        raise ValueError("time and flux must be one-dimensional arrays of equal length.")

    finite = np.isfinite(times) & np.isfinite(fluxes)
    times = times[finite]
    fluxes = fluxes[finite]

    diagnostics: VettingDiagnostics = {
        "odd_even_ratio": None,
        "secondary_depth_ratio": None,
        "boundary_hit": False,
        "sector_label": _format_sector_label(sectors),
        "n_cadences": int(times.size),
        "n_transits_observed": 0,
        "n_transits_detected": 0,
        "v_shape_ratio": None,
        "jackknife_max_shift": None,
        "transit_snr": None,
        "duration_period_ratio": None,
        "split_depth_ratio": None,
        "centroid_shift_px": None,
        "neighbor_count_gaia": None,
        "odd_even_sigma": None,
        "red_noise_snr": None,
        "dilution_frac_gaia": None,
    }

    search_span = period_max - period_min
    if (
        np.isfinite(period)
        and np.isfinite(period_min)
        and np.isfinite(period_max)
        and search_span > 0
    ):
        edge_tolerance = 0.05 * search_span
        diagnostics["boundary_hit"] = (
            abs(period - period_min) <= edge_tolerance
            or abs(period_max - period) <= edge_tolerance
        )

    if (
        times.size == 0
        or not np.all(np.isfinite([period, t0, duration]))
        or period <= 0
        or duration <= 0
        or duration >= period
    ):
        
        
        return diagnostics

    phase = (times - t0 + 0.5 * period) % period - 0.5 * period
    half_duration = 0.5 * duration
    primary_mask = np.abs(phase) <= half_duration
    secondary_mask = np.abs(np.abs(phase) - 0.5 * period) <= half_duration
    baseline_mask = ~(primary_mask | secondary_mask)
    if np.count_nonzero(primary_mask) < 2 or not np.any(baseline_mask):
        return diagnostics

    baseline_flux = float(np.median(fluxes[baseline_mask]))
    primary_depth = baseline_flux - float(np.median(fluxes[primary_mask]))
    if not np.isfinite(primary_depth) or primary_depth <= 0:
        return diagnostics

    if np.count_nonzero(secondary_mask) >= 2:
        secondary_depth = baseline_flux - float(np.median(fluxes[secondary_mask]))
        if np.isfinite(secondary_depth) and secondary_depth > 0:
            diagnostics["secondary_depth_ratio"] = secondary_depth / primary_depth

    transit_epochs = np.rint((times[primary_mask] - t0) / period).astype(np.int64)
    transit_fluxes = fluxes[primary_mask]
    epoch_depths: dict[int, float] = {}
    for epoch in np.unique(transit_epochs):
        epoch_flux = transit_fluxes[transit_epochs == epoch]
        if epoch_flux.size >= 2:
            epoch_depths[int(epoch)] = baseline_flux - float(np.median(epoch_flux))

    diagnostics["n_transits_observed"] = len(epoch_depths)
    diagnostics["n_transits_detected"] = sum(
        1 for depth_value in epoch_depths.values() if depth_value >= 0.35 * primary_depth
    )

    core_mask = np.abs(phase) <= 0.25 * duration
    if np.count_nonzero(core_mask) >= 2:
        core_depth = baseline_flux - float(np.median(fluxes[core_mask]))
        if np.isfinite(core_depth) and core_depth > 0:
            diagnostics["v_shape_ratio"] = core_depth / primary_depth

    odd_depths = [depth for epoch, depth in epoch_depths.items() if epoch % 2]
    even_depths = [depth for epoch, depth in epoch_depths.items() if epoch % 2 == 0]
    if len(odd_depths) >= 2 and len(even_depths) >= 2:
        odd_depth = float(np.median(odd_depths))
        even_depth = float(np.median(even_depths))
        if odd_depth > 0 and even_depth > 0:
            diagnostics["odd_even_ratio"] = odd_depth / even_depth
        odd_mad = 1.4826 * float(np.median(np.abs(np.asarray(odd_depths) - odd_depth)))
        even_mad = 1.4826 * float(np.median(np.abs(np.asarray(even_depths) - even_depth)))
        denom_oe = float(np.hypot(odd_mad / np.sqrt(len(odd_depths)), even_mad / np.sqrt(len(even_depths))))
        if denom_oe > 0 and np.isfinite(denom_oe):
            diagnostics["odd_even_sigma"] = abs(odd_depth - even_depth) / denom_oe


    # Batch 2a: Jackknife / leave-one-out epoch depth stability
    if len(epoch_depths) >= 3:
        epochs = list(epoch_depths.keys())
        full_med = float(np.median(list(epoch_depths.values())))
        if full_med > 0:
            shifts = [
                abs(float(np.median([epoch_depths[e] for e in epochs if e != drop])) - full_med) / full_med
                for drop in epochs
            ]
            diagnostics["jackknife_max_shift"] = float(max(shifts))

    # Batch 2b: Transit SNR (depth relative to baseline scatter * sqrt(N_in))
    baseline_fluxes = fluxes[baseline_mask]
    if baseline_fluxes.size >= 10:
        n_in = int(np.count_nonzero(primary_mask))
        mad = float(np.median(np.abs(baseline_fluxes - baseline_flux)))
        sigma = 1.4826 * mad
        if sigma > 0 and np.isfinite(sigma):
            diagnostics["transit_snr"] = float((primary_depth / sigma) * np.sqrt(n_in))
        dt = float(np.median(np.diff(np.sort(times))))
        per_dur = max(1.0, duration / dt) if dt > 0 and np.isfinite(dt) else 1.0
        block_n = max(1, int(round(per_dur)))
        n_blocks = baseline_fluxes.size // block_n
        if n_blocks >= 4:
            blocks = baseline_fluxes[: n_blocks * block_n].reshape(n_blocks, block_n).mean(axis=1)
            sigma_red = 1.4826 * float(np.median(np.abs(blocks - np.median(blocks))))
            if sigma_red > 0 and np.isfinite(sigma_red):
                n_ep = max(1.0, float(diagnostics["n_transits_observed"]) or (n_in / per_dur))
                diagnostics["red_noise_snr"] = float((primary_depth / sigma_red) * np.sqrt(n_ep))

    # Batch 3a: Duration-to-period ratio
    if period > 0 and duration > 0 and np.isfinite(period) and np.isfinite(duration):
        diagnostics["duration_period_ratio"] = float(duration / period)

    # Batch 3b: First-half vs second-half epoch depth stability
    if len(epoch_depths) >= 4:
        sorted_epochs = sorted(epoch_depths.keys())
        mid = len(sorted_epochs) // 2
        first_half = float(np.median([epoch_depths[e] for e in sorted_epochs[:mid]]))
        second_half = float(np.median([epoch_depths[e] for e in sorted_epochs[mid:]]))
        if first_half > 0 and second_half > 0:
            diagnostics["split_depth_ratio"] = float(first_half / second_half)

    return diagnostics

def compute_vetting_summary(
    *,
    transit_snr: float | None,
    red_noise_snr: float | None,
    jackknife_max_shift: float | None,
    n_transits_observed: int,
    n_transits_detected: int,
    v_shape_ratio: float | None,
    odd_even_ratio: float | None,
    odd_even_sigma: float | None,
    secondary_depth_ratio: float | None,
    half_period_ratio: float | None,
    double_period_ratio: float | None,
    boundary_hit: bool,
    centroid_shift_px: float | None,
    dilution_frac_gaia: float | None,
) -> tuple[int, str]:
    """Turn the measurements into a score and a label."""
    score = 100
    hard_flags = 0

    if transit_snr is not None:
        if transit_snr < 7.0:
            score -= 30
            hard_flags += 1
        elif transit_snr < 10.0:
            score -= 12

    if transit_snr is not None and red_noise_snr is not None and transit_snr >= 7.0 and red_noise_snr < 5.0:
        score -= 18

    if n_transits_observed >= 2 and n_transits_detected <= 1:
        score -= 35
        hard_flags += 1

    if jackknife_max_shift is not None and jackknife_max_shift >= 0.35:
        score -= 20

    if v_shape_ratio is not None and v_shape_ratio >= 1.25:
        score -= 15

    if odd_even_ratio is not None and (odd_even_ratio < 0.70 or odd_even_ratio > 1.40):
        score -= 25
        hard_flags += 1
    elif odd_even_ratio is not None and odd_even_sigma is not None and odd_even_sigma >= 3.0 and (
        odd_even_ratio < 0.85 or odd_even_ratio > 1.18
    ):
        score -= 10

    if secondary_depth_ratio is not None and secondary_depth_ratio >= 0.35:
        score -= 20
        if secondary_depth_ratio >= 0.75:
            hard_flags += 1

    if (half_period_ratio is not None and half_period_ratio >= 0.50) or (
        double_period_ratio is not None and double_period_ratio >= 0.50
    ):
        score -= 15

    if boundary_hit:
        score -= 10

    if centroid_shift_px is not None and centroid_shift_px >= 0.25:
        score -= 25
        hard_flags += 1

    if dilution_frac_gaia is not None and dilution_frac_gaia >= 0.20:
        score -= 12

    score = max(0, min(100, score))
    if hard_flags >= 1 or score < 55:
        disposition = "FLAG"
    elif score < 80:
        disposition = "REVIEW"
    else:
        disposition = "PASS"
    return score, disposition

def analyze_target(
    target: str,
    period_min: float = 1.0,
    period_max: float = 10.0,
    num_periods: int = 5000,
    window_length: int = 401,
    mask_scale: float = 0.75,
    bin_size: float = 0.01,
    include_tpf: bool = True,
    max_sectors: int = 4,
    search_more: bool = False,
) -> TransitResult:
    """Full pipeline: load sectors, flatten, search twice, vet, fit and summarise."""
    import time
    t_start = time.perf_counter()
    if not target.strip():
        raise ValueError("Target must not be empty.")
    if (
        not np.isfinite(period_min)
        or not np.isfinite(period_max)
        or period_min <= 0
        or period_max <= period_min
    ):
        raise ValueError("Period bounds must be finite, positive, and increasing.")
    if (
        isinstance(num_periods, bool)
        or not isinstance(num_periods, (int, np.integer))
        or num_periods < 2
    ):
        raise ValueError("num_periods must be an integer of at least 2.")
    if (
        isinstance(window_length, bool)
        or not isinstance(window_length, (int, np.integer))
        or window_length < 1
        or window_length % 2 == 0
    ):
        raise ValueError("window_length must be a positive odd integer.")
    if not np.isfinite(mask_scale) or mask_scale <= 0:
        raise ValueError("mask_scale must be finite and positive.")
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive.")

    raw_lc, used_sectors, n_sectors_available, load_warnings = _load_sectors(target, max_sectors)
    raw_time = np.asarray(raw_lc.time.value, dtype=float)
    raw_flux = np.asarray(raw_lc.flux.value, dtype=float)

    # Pass 1: coarse detrend + initial BLS scan
    coarse_lc = raw_lc.flatten(window_length=window_length).remove_outliers(sigma_upper=5, sigma_lower=50)
    if len(coarse_lc) < 3:
        raise ValueError(f"Not enough cadences remain to search for transits in '{target}'.")
    periods, grid_capped = _period_grid(
        period_min, period_max, float(np.ptp(raw_time)), num_periods
    )
    coarse_lc = _uniform_errors(coarse_lc)
    bls_1 = _uniform_errors(_bin_for_search(coarse_lc)).to_periodogram(method="bls", period=periods, frequency_factor=1e9, oversample=3)

    p1 = float(bls_1.period_at_max_power.value)
    t0_1 = float(bls_1.transit_time_at_max_power.value)
    dur_1 = float(bls_1.duration_at_max_power.value)
    if not np.all(np.isfinite([p1, t0_1, dur_1])) or p1 <= 0 or dur_1 <= 0:
        raise ValueError(f"Initial BLS pass did not produce a valid transit solution for '{target}'.")

    # Pass 2: transit-masked flattening using plain NumPy (avoids astropy masked-array bug)
    phase_dist = np.abs((raw_time - t0_1 + 0.5 * p1) % p1 - 0.5 * p1)
    transit_mask = phase_dist < (mask_scale * dur_1)
    clean_lc = raw_lc.flatten(window_length=window_length, mask=transit_mask).remove_outliers(
        sigma_upper=5, sigma_lower=50
    )
    if len(clean_lc) < 3:
        raise ValueError(f"Not enough cadences remain after transit masking for '{target}'.")

    clean_lc = _uniform_errors(clean_lc)
    bls_2 = _uniform_errors(_bin_for_search(clean_lc)).to_periodogram(
        method="bls", period=periods, frequency_factor=1e9, oversample=3
    )
    # Refine the winner on the unbinned data
    best = float(bls_2.period_at_max_power.value)
    near = np.linspace(max(period_min, best * 0.998), min(period_max, best * 1.002), 201)
    fine = clean_lc.to_periodogram(method="bls", period=near, frequency_factor=1e9)
    p2 = float(fine.period_at_max_power.value)
    t0_2 = float(fine.transit_time_at_max_power.value)
    dur_2 = float(fine.duration_at_max_power.value)
    depth = float(fine.depth_at_max_power.value)
    if not np.all(np.isfinite([p2, t0_2, dur_2, depth])) or p2 <= 0 or dur_2 <= 0:
        raise ValueError(f"BLS did not produce a valid transit solution for '{target}'.")
    radius_ratio = float(np.sqrt(max(depth, 0.0)))

    power_grid = np.asarray(bls_2.power.value, dtype=float)
    finite_power = power_grid[np.isfinite(power_grid)]
    if finite_power.size == 0:
        raise ValueError(f"BLS produced no finite periodogram power for '{target}'.")
    max_pow = float(np.max(finite_power))
    if np.ptp(finite_power) <= 1e-6 * abs(max_pow):
        raise ValueError("Periodogram is flat: bad cadences dominate, so no period can be trusted.")

    half_ratio = _ratio_near(periods, power_grid, max_pow, p2 / 2.0)
    double_ratio = _ratio_near(periods, power_grid, max_pow, p2 * 2.0)

    warnings: list[str] = list(load_warnings)
    if grid_capped:
        warnings.append("Period grid was capped; narrow the period range for full resolution.")
    baseline_days = float(np.ptp(raw_time))
    if period_max > baseline_days / 2:
        warnings.append(
            f"Data spans {baseline_days:.1f} d: periods above {baseline_days / 2:.1f} d cannot show two transits in every case."
        )
    clean_time_arr = np.asarray(clean_lc.time.value, dtype=float)
    clean_flux_arr = np.asarray(clean_lc.flux.value, dtype=float)
    first_sector_if_any = used_sectors[0]

    diagnostics = compute_vetting_diagnostics(
        time=clean_time_arr,
        flux=clean_flux_arr,
        period=float(p2),
        t0=float(t0_2),
        duration=float(dur_2),
        period_min=float(period_min),
        period_max=float(period_max),
        sectors=used_sectors,
    )

    tpf_diag: TPFDiagnostics = {
        "centroid_shift_px": None,
        "neighbor_count_gaia": None,
        "dilution_frac_gaia": None,
        "warnings": [],
        "tpf_used": False,
        "gaia_status": "not_requested",
    }
    gaia_status: str | None = "skipped_no_tpf"
    
    if include_tpf:
        tpf_diag = compute_tpf_diagnostics(
            target=target,
            period=float(p2),
            t0=float(t0_2),
            duration=float(dur_2),
            sector=first_sector_if_any,
        )
        gaia_status = "ok" if tpf_diag["neighbor_count_gaia"] is not None else "unavailable"
    warnings.extend(tpf_diag["warnings"])
    shift_px = tpf_diag["centroid_shift_px"]
    if shift_px is not None and shift_px >= 0.25:
        warnings.append(
            f"Centroid shift during transit ({shift_px:.2f} px) — check for blended background EB."
        )

    n_nbr = tpf_diag["neighbor_count_gaia"]
    dil_frac = tpf_diag["dilution_frac_gaia"]
    if n_nbr is not None and dil_frac is not None and (n_nbr >= 3 or dil_frac >= 0.20):
        warnings.append(
            f"Gaia DR3 crowding: {n_nbr} neighbor(s) within 60\", est. dilution {dil_frac:.0%} — verify depth on target."
        )

    n_obs = diagnostics["n_transits_observed"]
    n_det = diagnostics["n_transits_detected"]
    v_ratio = diagnostics["v_shape_ratio"]

    if n_obs >= 2 and n_det <= 1:
        warnings.append(
            f"Only {n_det}/{n_obs} predicted epochs show a clear dip — likely a single glitch or artifact."
        )
    if v_ratio is not None and v_ratio >= 1.25:
        warnings.append(
            f"V-shaped transit profile ({v_ratio:.2f}x core/full depth) — check for grazing EB."
        )
    jk_shift = diagnostics["jackknife_max_shift"]
    snr = diagnostics["transit_snr"]

    if jk_shift is not None and jk_shift >= 0.35:
        warnings.append(
            f"Single-epoch leverage ({jk_shift:.0%} depth shift on leave-one-out) — check for outliers or flares."
        )
    if snr is not None and snr < 7.0:
        warnings.append(
            f"Low transit SNR ({snr:.1f}) — treat period as tentative."
        )
    dur_p = diagnostics["duration_period_ratio"]
    split_ratio = diagnostics["split_depth_ratio"]

    if dur_p is not None and dur_p > 0.12:
        warnings.append(
            f"Long duration/period ratio ({dur_p:.3f}) — check grazing, eccentricity, or blend."
        )
    if split_ratio is not None and (split_ratio < 0.65 or split_ratio > 1.55):
        warnings.append(
            f"Time-split depth drift ({split_ratio:.2f}x first/second half) — check systematics."
        )

    odd_even = diagnostics["odd_even_ratio"]
    sec_ratio = diagnostics["secondary_depth_ratio"]

    if odd_even is not None and (odd_even < 0.70 or odd_even > 1.40):
        warnings.append(
            f"Odd/even depth mismatch ({odd_even:.2f}x) — check for eclipsing binary or 2P alias."
        )
    if sec_ratio is not None and sec_ratio >= 0.35:
        warnings.append(
            f"Notable secondary dip near phase 0.5 ({sec_ratio:.2f}x primary) — verify EB / thermal emission."
        )

    oe_sigma = diagnostics["odd_even_sigma"]
    if odd_even is not None and oe_sigma is not None and oe_sigma >= 3.0 and (odd_even < 0.85 or odd_even > 1.18):
        warnings.append(f"Statistically significant odd/even offset ({oe_sigma:.1f}σ) — prioritize EB check.")
    red_snr = diagnostics["red_noise_snr"]
    if snr is not None and red_snr is not None and snr >= 7.0 and red_snr < 5.0:
        warnings.append(
            f"Red-noise SNR ({red_snr:.1f}) is much lower than white-noise SNR ({snr:.1f}) — check correlated systematics."
        )

    if (
        sec_ratio is not None
        and sec_ratio >= 0.75
        and (half_ratio is None or half_ratio == 0.0)
        and (p2 / 2.0) < period_min
    ):
        warnings.append(
            f"Likely 2P alias — P/2 ({p2 / 2.0:.4f} d) sits below period_min ({period_min:g} d); re-run with a lower minimum period."
        )


    if (half_ratio is not None and half_ratio >= 0.50) or (double_ratio is not None and double_ratio >= 0.50):
        warnings.append("Strong harmonic alias detected (P/2 or 2P >= 0.50x peak power) — verify transit depth & odd/even dips.")
    if diagnostics["boundary_hit"]:
        warnings.append("Best period is near the search-range boundary; widen [P_min, P_max] to check for aliases.")
    if diagnostics["odd_even_ratio"] is None and (p2 * 2.0) > period_max:
        warnings.append(
            f"2P ({p2 * 2.0:.4f} d) lies outside period_max ({period_max:g} d) — re-run with a wider upper period or check odd/even depths."
        )


    folded = clean_lc.fold(period=p2, epoch_time=t0_2)
    binned = folded.bin(time_bin_size=bin_size)

    single_transit = n_obs < 2
    if single_transit:
        half_ratio = double_ratio = None
        warnings = [
            w for w in warnings
            if not any(k in w for k in ("2P", "P/2", "harmonic", "search-range boundary"))
        ]
    suggested_periods: list[float] = []
    if (
        sec_ratio is not None
        and sec_ratio >= 0.75
        and (half_ratio is None or half_ratio == 0.0)
        and (p2 / 2.0) < period_min
    ):
        suggested_periods.append(round(float(p2 / 2.0), 5))
    if diagnostics["odd_even_ratio"] is None and period_max < p2 * 2.0 <= baseline_days:
        suggested_periods.append(round(float(p2 * 2.0), 5))

    vetting_score, vetting_disposition = compute_vetting_summary(
        transit_snr=snr,
        red_noise_snr=diagnostics["red_noise_snr"],
        jackknife_max_shift=jk_shift,
        n_transits_observed=n_obs,
        n_transits_detected=n_det,
        v_shape_ratio=v_ratio,
        odd_even_ratio=odd_even,
        odd_even_sigma=diagnostics["odd_even_sigma"],
        secondary_depth_ratio=sec_ratio,
        half_period_ratio=half_ratio,
        double_period_ratio=double_ratio,
        boundary_hit=diagnostics["boundary_hit"],
        centroid_shift_px=shift_px,
        dilution_frac_gaia=tpf_diag["dilution_frac_gaia"],
    )
    if single_transit:
        suggested_periods = []
        vetting_score = min(vetting_score, 50)
        vetting_disposition = "REVIEW"
        warnings.insert(0, f"Single transit at BTJD {t0_2:.4f}: the period is NOT measured. Add more sectors.")
    transits = _transit_table(clean_time_arr, clean_flux_arr, p2, t0_2, dur_2)
    checks = _reliability(transits, snr, odd_even, diagnostics["odd_even_sigma"], sec_ratio, shift_px)
    eclipse = _secondary(clean_time_arr, clean_flux_arr, p2, t0_2, dur_2, depth)
    checks[4]["status"] = eclipse["status"]
    aperture = None
    if include_tpf and not single_transit:
        aperture = _aperture_test(target, used_sectors, p2, t0_2, dur_2, window_length)
    checks.append({"name": "Aperture depth", "status": aperture["status"] if aperture else "not evaluated"})
    if vetting_disposition == "PASS" and any(c["status"] != "passed" for c in checks):
        vetting_disposition = "REVIEW"
    model_fit = None if single_transit else _fit_transit(
        clean_time_arr, clean_flux_arr, p2, t0_2, dur_2, depth,
        prior=_stellar_a_rs(raw_lc.meta.get("TICID"), p2),
    )
    trend = np.asarray(raw_lc.flatten(
        window_length=window_length, mask=transit_mask, return_trend=True
    )[1].flux.value, dtype=float)
    for row in transits:
        dt = clean_time_arr - row["mid_time"]
        near = np.abs(dt) <= 2.5 * dur_2
        row["x"] = (dt[near] * 24).tolist()
        row["y"] = clean_flux_arr[near].tolist()
        base = trend[np.abs(raw_time - row["mid_time"]) <= 2.5 * dur_2]
        base = base[np.isfinite(base)]
        row["baseline_ppm"] = float(np.ptp(base) * 1e6) if base.size else None
    extra_signals = []
    if search_more and not single_transit:
        upper = max(period_max, min(50.0, float(np.ptp(raw_time)) / 3))
        wider, _ = _period_grid(period_min, upper, float(np.ptp(raw_time)), num_periods)
        found = [(p2, t0_2, dur_2)]
        for _ in range(3):
            signal = _next_signal(found, wider, raw_lc, window_length)
            if signal is None:
                break
            extra_signals.append(signal)
            # A rejected feature is masked generously, so its shoulders cannot win again
            wide = 0.75 if signal["status"] == "worth following up" else 2.0
            found.append((signal["period"], signal["t0"], wide * signal["duration"]))
    spikes = _baseline_spikes(raw_time, trend)
    star = _stellar_properties(raw_lc.meta.get("TICID"))
    planets = []
    candidates = [] if single_transit else [("Signal 1", p2, depth, model_fit)]
    candidates += [(f"Signal {i + 2}", s["period"], s["depth"], s["model_fit"])
                   for i, s in enumerate(extra_signals) if s["status"] == "worth following up"]
    for label, per, dip, fitted in candidates:
        good = bool(fitted and fitted["constrained"])
        rp = fitted["rp"] if good else float(np.sqrt(max(dip, 0)))
        if rp > 0:
            row = _planet_properties(star, label, per, rp, fitted["rp_err"] if good else None, good)
            if row:
                planets.append(row)
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    return TransitResult(
        target=target,
        period_days=p2,
        t0_btjd=t0_2,
        duration_days=dur_2,
        depth_frac=depth,
        radius_ratio=radius_ratio,
        half_period_ratio=half_ratio,
        double_period_ratio=double_ratio,
        warnings=warnings,
        raw_time=raw_time,
        raw_flux=raw_flux,
        clean_time=np.asarray(clean_lc.time.value, dtype=float),
        clean_flux=np.asarray(clean_lc.flux.value, dtype=float),
        period_grid=periods,
        bls_power=power_grid,
        folded_phase=np.asarray(folded.phase.value, dtype=float),
        folded_flux=np.asarray(folded.flux.value, dtype=float),
        binned_phase=np.asarray(binned.phase.value, dtype=float),
        binned_flux=np.asarray(binned.flux.value, dtype=float),
        odd_even_ratio=diagnostics["odd_even_ratio"],
        secondary_depth_ratio=diagnostics["secondary_depth_ratio"],
        boundary_hit=diagnostics["boundary_hit"],
        sector_label=diagnostics["sector_label"],
        n_cadences=diagnostics["n_cadences"],
        suggested_periods=suggested_periods,
        n_transits_observed=diagnostics["n_transits_observed"],
        n_transits_detected=diagnostics["n_transits_detected"],
        v_shape_ratio=diagnostics["v_shape_ratio"],
        jackknife_max_shift=diagnostics["jackknife_max_shift"],
        transit_snr=diagnostics["transit_snr"],
        duration_period_ratio=diagnostics["duration_period_ratio"],
        split_depth_ratio=diagnostics["split_depth_ratio"],
        centroid_shift_px=tpf_diag["centroid_shift_px"],
        neighbor_count_gaia=tpf_diag["neighbor_count_gaia"],
        odd_even_sigma=diagnostics["odd_even_sigma"],
        red_noise_snr=diagnostics["red_noise_snr"],
        dilution_frac_gaia=tpf_diag["dilution_frac_gaia"],
        vetting_score=vetting_score,
        vetting_disposition=vetting_disposition,
        elapsed_sec=elapsed_sec,
        include_tpf_used=tpf_diag["tpf_used"],
        gaia_status=tpf_diag["gaia_status"],
        n_sectors_available=n_sectors_available,
        period_measured=not single_transit,
        transits=transits,
        checks=checks,
        model_fit=model_fit,
        aperture=aperture,
        eclipse=eclipse,
        star=star,
        planets=planets,
        extra_signals=extra_signals,
        baseline_spikes=spikes,
        trend_flux=trend,
    )
    