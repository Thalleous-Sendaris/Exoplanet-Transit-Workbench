# Changelog

## 1.0.0 (2027-01-01)

First public release.

### Added
- Multi-sector analysis (1 to 8 sectors).
- Reliability report, per-transit plots and detrending view.
- Transit model fit, star and planet properties.
- Optional extra-planet search and pixel-level checks, including aperture comparison.
- Downloadable HTML report.
- Rate limits, single-run lock, input validation and security headers.
- Plain-language errors with a retry button.

### Fixed
- Data gaps drawn as zero brightness.
- Flat or misleading periodograms; single transits reported as measured periods.
- The target counted as its own Gaia neighbor.
- Failures on long multi-year baselines and full browser storage.

### Known issues
See Limitations in the README.
