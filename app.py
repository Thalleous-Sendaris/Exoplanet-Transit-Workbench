"""Alternative Streamlit interface, for local use: `streamlit run app.py`.

The public website is index.html served by api.py. This file is not part of it and
has none of the limits in security.py, so do not put it on a public server.
It needs streamlit and matplotlib installed.
"""
import json
import matplotlib.pyplot as plt
import streamlit as st
from pipeline import analyze_target

# Page setup
st.set_page_config(
    page_title="Exoplanet Transit Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme for the Streamlit widgets
st.markdown(
    """
    <style>
        .stApp { background-color: #0b0e14; color: #e6edf3; }
        [data-testid="stSidebar"] { background-color: #10151f; border-right: 1px solid #1f2937; }
        [data-testid="stMetric"] {
            background: #121824;
            border: 1px solid #222d3f;
            border-radius: 10px;
            padding: 12px 16px;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 24px; border-bottom: 1px solid #1f2937; }
        .stTabs [data-baseweb="tab"] { color: #94a3b8; font-weight: 500; }
        .stTabs [aria-selected="true"] { color: #38bdf8 !important; border-bottom-color: #38bdf8 !important; }
        .status-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(56, 189, 248, 0.12);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.3);
            margin-bottom: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Matching colours for the charts
plt.rcParams.update({
    "figure.facecolor": "#121824",
    "axes.facecolor": "#0d121b",
    "axes.edgecolor": "#2a364b",
    "axes.labelcolor": "#cbd5e1",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "text.color": "#e2e8f0",
    "axes.grid": True,
    "grid.color": "#1e293b",
    "grid.alpha": 0.6,
})

# Example stars: label -> (target, minimum period, maximum period) in days
PRESETS = {
    "WASP-126b (TIC 25155310)": ("TIC 25155310", 1.0, 10.0),
    "L 98-59 (TIC 307210830)": ("TIC 307210830", 1.0, 10.0),
    "TOI-700 (TIC 150428135)": ("TIC 150428135", 2.0, 20.0),
}

# Sidebar: collect the inputs
with st.sidebar:
    st.markdown("### Workbench Controls")
    preset_label = st.selectbox("Preset Target", ["Custom"] + list(PRESETS.keys()))
    if preset_label != "Custom":
        default_target, default_pmin, default_pmax = PRESETS[preset_label]
    else:
        default_target, default_pmin, default_pmax = "TIC 25155310", 1.0, 10.0

    target = st.text_input("TIC ID / Target", value=default_target)
    c1, c2 = st.columns(2)
    p_min = c1.number_input("Min P (d)", min_value=0.2, max_value=50.0, value=float(default_pmin), step=0.5)
    p_max = c2.number_input("Max P (d)", min_value=1.0, max_value=60.0, value=float(default_pmax), step=0.5)
    include_tpf = st.checkbox("Include TPF / Gaia DR3 check (slower)", value=False)
    run_btn = st.button("Run Pipeline", type="primary", use_container_width=True)

st.markdown('<div class="status-pill">TESS SPOC · BLS + MASKED DETRENDING</div>', unsafe_allow_html=True)
st.markdown("## Exoplanet Transit Workbench")

# Keep the last result while the page reruns
if "result" not in st.session_state:
    st.session_state.result = None

# Run the analysis when the button is pressed
if run_btn:
    if p_max <= p_min:
        st.error("Max Period must be greater than Min Period.")
    else:
        with st.spinner(f"Fetching & vetting {target.strip()}..."):
            try:
                st.session_state.result = analyze_target(
                    target=target.strip(),
                    period_min=p_min,
                    period_max=p_max,
                    include_tpf=include_tpf,  # follow the checkbox (the default is on)
                )
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")

# Nothing to show until a run has finished
res = st.session_state.result
if res is None:
    st.info("Choose a preset or TIC ID in the sidebar and click **Run Pipeline** to inspect a light curve.")
    st.stop()

# Headline numbers
m1, m2, m3, m4 = st.columns(4)
m1.metric("Orbital Period", f"{res.period_days:.5f} d" if res.period_measured else "Not measured")
m2.metric("Transit Depth", f"{res.depth_frac:.6f}")
m3.metric("Est. Rp / R*", f"{res.radius_ratio:.4f}")
h_txt = "—" if res.half_period_ratio is None else f"{res.half_period_ratio:.2f}"
d_txt = "—" if res.double_period_ratio is None else f"{res.double_period_ratio:.2f}"
m4.metric("Aliases (P/2 | 2P)", f"{h_txt} | {d_txt}")
s1, s2, s3, s4 = st.columns(4)
s1.metric("Transit SNR", "—" if res.transit_snr is None else f"{res.transit_snr:.1f}")
s2.metric("Red-Noise SNR", "—" if res.red_noise_snr is None else f"{res.red_noise_snr:.1f}")
s3.metric(
    "Jackknife Shift",
    "—" if res.jackknife_max_shift is None else f"{res.jackknife_max_shift * 100:.1f}%",
)
s4.metric(
    "Epochs Detected",
    f"{res.n_transits_detected}/{res.n_transits_observed}" if res.n_transits_observed else "—",
)

if res.vetting_score is not None and res.vetting_disposition is not None:
    st.caption(f"Vetting Summary: **{res.vetting_disposition}** ({res.vetting_score}/100 — screening only)")

for warning in res.warnings:
    st.warning(warning)

# Charts and notes
tab_fit, tab_lc, tab_notes = st.tabs(["Detection & Fold", "Detrended Curve", "Vetting Notes"])

with tab_fit:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    fig.patch.set_facecolor("#121824")

    ax1.plot(res.period_grid, res.bls_power, color="#38bdf8", lw=1.1)
    ax1.axvline(res.period_days, color="#f59e0b", ls="--", lw=1.5, label=f"P = {res.period_days:.3f} d")
    ax1.set_title("BLS Periodogram", pad=10)
    ax1.set_xlabel("Period [days]")
    ax1.set_ylabel("BLS Power")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False)

    ax2.scatter(res.folded_phase, res.folded_flux, s=2.2, alpha=0.22, color="#94a3b8", label="Unbinned")
    ax2.plot(res.binned_phase, res.binned_flux, color="#38bdf8", lw=2.0, label="Binned")
    ax2.set_title("Phase-Folded Transit", pad=10)
    ax2.set_xlabel("Phase from t0 [days]")
    ax2.set_ylabel("Normalized Flux")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False)

    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, use_container_width=True)

with tab_lc:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    fig.patch.set_facecolor("#121824")
    ax.plot(res.clean_time, res.clean_flux, color="#38bdf8", lw=0.7)
    ax.set_title(f"Transit-Masked Flattened Light Curve — {res.target}", pad=10)
    ax.set_xlabel("Time [BTJD days]")
    ax.set_ylabel("Normalized Flux")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, use_container_width=True)

with tab_notes:
    st.markdown(
        "- **Sector scope:** Uses up to four TESS SPOC sectors.\n"
        "- **Multi-planet caveat:** Single-pass BLS prioritizes the strongest periodic dip; companion transits can stay in residuals.\n"
        "- **Vetting screens:** Flags odd/even depth differences and phase-0.5 secondary dips; these are not planet confirmation or a substitute for centroid/EB checks.\n"
        "- **Approximate geometry:** Uses $\\sqrt{\\Delta F / F}$ without limb-darkening or dilution fits."
    )
    # All values in one place, for reuse by other tools
    export_payload = {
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
        "dilution_frac_gaia": res.dilution_frac_gaia,
        "vetting_score": res.vetting_score,
        "vetting_disposition": res.vetting_disposition,
        "odd_even_sigma": res.odd_even_sigma,
        "red_noise_snr": res.red_noise_snr,
        "elapsed_sec": res.elapsed_sec,
        "include_tpf_used": res.include_tpf_used,
        "gaia_status": res.gaia_status,
        "n_sectors_available": res.n_sectors_available,
        "warnings": res.warnings,
    }
    # Short text report offered as a download
    md_report = (
        f"# Vetting Report: {res.target}\n"
        f"- Period: {res.period_days:.5f} d | Depth: {res.depth_frac:.6f} | Rp/R*: {res.radius_ratio:.4f}\n"
        f"- SNR (white / red): {res.transit_snr} / {res.red_noise_snr}\n"
        f"- Odd/Even: {res.odd_even_ratio} (sigma={res.odd_even_sigma}) | Sector: {res.sector_label}\n"
        f"- TPF/Gaia: centroid={res.centroid_shift_px} px, neighbors={res.neighbor_count_gaia}, "
        f"dilution={res.dilution_frac_gaia}, status={res.gaia_status}\n"
        f"- Warnings: {'; '.join(res.warnings) if res.warnings else 'None'}\n"
    )
    st.download_button(
        "Download Vetting Markdown",
        data=md_report,
        file_name=f"{res.target.lower().replace(' ', '_')}_vetting.md",
        mime="text/markdown",
    )
