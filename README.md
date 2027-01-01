# Exoplanet Transit Workbench

Search NASA TESS observations for planets crossing in front of their stars, then test how much to trust what you find.
**Try it live:** [Exoplanet Transit Workbench](https://exoplanet-transition-workbench.onrender.com)

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Analysis page showing a TOI-700 result](screenshot.png)

*A four-sector result for TOI-700 (TIC 150428135). The form shows the WASP-18 b example selected for a next run.*

> **This is a screening tool.** It does not confirm or validate planets.

## What it does

When a planet passes in front of its star, the star dims slightly. This app downloads TESS brightness measurements, looks for dips that repeat on a regular schedule, and runs checks for common false alarms.

## Capabilities

| Area | What you get |
|---|---|
| Data | TESS SPOC 2-minute light curves, 1 to 8 sectors |
| Search | Two-pass Box Least Squares with transit-masked detrending |
| Checks | Repeat count, signal to noise, depth consistency, odd/even, secondary eclipse |
| Pixel checks (optional) | Centroid shift, aperture depth comparison, Gaia DR3 crowding |
| Modelling | Limb-darkened transit fit: radius ratio, impact parameter, orbit size |
| Properties | Catalogue star values; planet radius, distance, starlight, temperature |
| Extra planets (optional) | Up to three further searches after masking earlier signals |
| Output | Interactive charts, per-transit plots, downloadable report |

Each check reports **passed**, **failed**, **inconclusive** or **not evaluated**. The last two are not passes.

## Limitations

- **No confirmation or statistical validation.** Follow-up observations and dedicated tools are still needed.
- **Shallow planets are often missed.** Extra-planet searches can fail to find known planets. No injection-recovery study has been run, so the detection rate is unknown.
- **The signal-to-noise cutoff of 8** for extra signals rests on only a few simulations.
- **The period has no error estimate.**
- **One transit cannot give a period.** The app reports "Not measured".
- **Simplified model:** circular orbit and fixed limb darkening. The catalogue star guides the orbit size.
- **Blends:** TESS pixels are about 21″ wide, so very close stars cannot be separated.
- **Centroid and aperture checks apply to the first signal only.**
- **Known issue:** on TOI-700, the extra searches can repeatedly return weak signals near 31 days. They are rejected as not significant; the cause is unknown.
- **Speed:** one analysis runs at a time. On our hosted instance, a four-sector run without optional checks took about 109 s.

## Using the app

1. Pick an example star, or enter a star name or TIC number.
2. Set the period range in days (0.4 to 100) and the number of sectors.
3. Select **Analyze**. Keep the page open.
4. Read the **Reliability** tab first, then the charts.

Tick the pixel-level or extra-planet boxes only when needed; both are slower.

## Example output

TOI-700 c, sectors 1, 3, 4 and 5, search range 2 to 20 days:

| Quantity | This app | Published ([Gilbert et al. 2020](https://arxiv.org/abs/2001.00952)) |
|---|---|---|
| Period (days) | 16.0513 | 16.051 |
| Radius ratio | 0.0563 ± 0.0025 | 0.057 |
| Impact parameter | 0.90 ± 0.01 | 0.90 |
| Planet radius (Earth = 1) | 2.58 ± 0.14 | 2.63 |

Also from this app: 4 transits, about 358 K equilibrium temperature, and aperture depths of 2472, 2540 and 2616 ppm (small, standard, large). Values vary slightly between versions and sector choices. This is one well-studied star, not a general accuracy test.

## Run it locally

**Prerequisites:** Python 3.12, Git, a C compiler (may be needed to build `batman`), and internet access to the NASA archives.

```bash
git clone https://github.com/Thalleous-Sendaris/Exoplanet-Transit-Workbench.git
cd Exoplanet-Transit-Workbench
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app --reload
```

Open <http://127.0.0.1:8000>.

`app.py` is an optional local Streamlit interface (`streamlit run app.py`). It has no rate limits, so do not host it publicly.

## Configuration

Set these as environment variables. All are optional. `.env.example` lists them, but the app does not load `.env` files itself.

| Variable | Default | Purpose |
|---|---|---|
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | unset | Result caching. Create the table with `supabase_schema.sql` |
| `ALLOWED_ORIGINS` | none | Other websites allowed to call the API |
| `RATE_LIMIT` | 6 | Analysis requests per visitor per window |
| `RATE_WINDOW_SECONDS` | 600 | Length of that window |
| `MAX_CONCURRENT` | 1 | Keep at 1; downloads are not thread-safe |
| `PUBLIC_HISTORY` | 0 | Set to 1 to expose `/api/runs` |

Never commit the service key.

## Deploy on Render

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn api:app --host 0.0.0.0 --port $PORT --workers 1`
- Run a single instance. Rate limits are held in memory.

## API

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"target":"TIC 150428135","period_min":2,"period_max":20,"max_sectors":4}'
```

Optional fields: `include_tpf` and `search_more` (both default `false`). `GET /api/health` returns the server status.

## Troubleshooting

| Problem | What to do |
|---|---|
| Server is busy | Wait a minute and select **Try again** |
| Too many requests | Wait for the time shown |
| No TESS data found | Check the spelling or use the TIC number |
| Data could not be loaded | Retry. The NASA archive may be busy |
| Server error 502, 503 or 504 | Use fewer sectors and untick the optional boxes |
| Server error 500 | Check the server log |
| `No module named 'distutils'` | Run `pip install setuptools` |
| `batman` fails to install | Install a C compiler, then reinstall |
| "Model fit: not available" | Look for `[model fit]` in the server log |

## Project layout

| File | Role |
|---|---|
| `pipeline.py` | Analysis, checks and model fit |
| `api.py` | Web server |
| `security.py` | Rate limits, run lock, input rules |
| `supabase_store.py` | Optional result cache |
| `index.html`, `assets/` | Web interface |
| `app.py` | Optional Streamlit interface |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Release history is in [CHANGELOG.md](CHANGELOG.md).

## Acknowledgements

This project uses data from the TESS mission, obtained from the Mikulski Archive for Space Telescopes (MAST), and from ESA's Gaia mission. It is built on [Lightkurve](https://github.com/lightkurve/lightkurve), [Astropy](https://www.astropy.org/), [Astroquery](https://github.com/astropy/astroquery), [batman](https://github.com/lkreidberg/batman) ([Kreidberg 2015](https://arxiv.org/abs/1507.08285)), FastAPI and Chart.js. It is not affiliated with or endorsed by NASA or ESA.

## License

The project's own code is released under the [MIT License](LICENSE).

**Note on `batman`:** the transit model depends on `batman-package`, which is licensed under GPL-3.0. If you distribute this project together with `batman`, GPL-3.0 terms apply to that combined distribution. Other third-party material keeps its own license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
