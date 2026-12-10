# Magnetic spectrometer (magspec), e-beam profile and ICT

## Where the code lives

The numerics (a port of the facility's MATLAB magspec, e-beam profile and
ICT analysis) are **not** in this repo. They are in the private package
`pw_py_magspec`. PyGEECSPlotter keeps only the bridges:

| Module | Role |
|---|---|
| `analyzers/magspec/magspec_alle_analysis.py` | `MagSpecAllEAnalyzer(MultiDiagnosticAnalyzer)`: all magspec cameras of a shot → allE image, scalars, spectrum / divergence tables |
| `analyzers/magspec/magspec_alle_reader.py` | `MagSpecAllEReader`: reads saved outputs back (see `multi-diagnostic.md`) |
| `analyzers/magspec/ebeam_profile_analysis.py` | `EBeamProfileAnalyzer`: e-beam profile; its angle columns feed the magspec |
| `analyzers/magspec/turbo_ict_analysis.py` | `TurboICTAnalyzer`: ICT charge (needs `pw_py_magspec` >= 0.3.0) |
| `displayers/magspec/` | waterfall, per-bin spectra, image galleries, ICT views, the live magspec GUI |

Each bridge imports `pw_py_magspec` lazily and raises a clear `ImportError`
if it is missing; the rest of PyGEECSPlotter doesn't need it.

**Rules:**
- Never add ported numerics to this public repo. Numerics changes go to the
  private package (its own PRs, with a version bump); bridge and displayer
  changes go here.
- The MATLAB-parity rules and the validation procedure live with the
  numerics in the private package. Read them there before changing anything
  that affects output values.

## Using the bridges

- **Inputs.** `MagSpecAllEAnalyzer(calib_dir, day, bg_dir=None, ...)`. The
  calibration folder and calibration day come from the user. `bg_dir` is
  the day's `analysis\` folder (per-camera `_averaged.png` backgrounds).
- **The e-beam step is required.** The magspec needs each shot's vertical
  input angle: either MATLAB's `EBeamPrf ...` columns, or
  `EBeamProfileAnalyzer`'s `py-ebeam ...` columns with
  `analyzer_dict={'ebeam_columns': ('py-ebeam', label)}`. Without them it
  warns once and uses 0 mrad. The sfile also needs the magspec Hall-probe
  field column.
- **Run once, view many times.** The analysis is slow, so run
  `analyze_scan(..., write_analyzed=True)` once, then point displayers at
  `MagSpecAllEReader(load=...)`:
  - `'image'` for image grids;
  - `'spec'` for `MagSpecAllEWaterfall` / the lineout family on `axis='p'`;
  - `'div'` for `axis='angle'`;
  - `'all'` or `'infoE'` when needed.
- **Outputs** follow the GEECS stitcher layout under `analysis/ScanNNN/`:
  `<diag>/` (allE PNG), `<diag>-interpSpec/`, `<diag>-interpDiv/`,
  `<diag>-xray/` and `<diag>-infoE/`. The default `output_diagnostic` is
  `'py-magspec'`; the e-beam default is `'py-ebeam'`.
  `MagSpecAllEReader(diagnostic='allE')` reads MATLAB's outputs directly.
- **infoE.** `display_data` draws the infoE summary by default;
  `display_dict={'info': False}`, or passing `fig`/`ax`, gives the simple
  view. Use flat `pcolormesh` shading in figures (gouraud is very slow).
- **Filter-wheel gotcha.** `ScanDataAnalyzer` renames aliased sfile columns
  to their alias, so the filter-wheel column is its alias, not the raw
  device name. `filter_position_from` accepts either and raises if neither
  exists. Don't add a silent default: a wrong filter factor scales the
  charge by a large factor.

## Displayer notes

- Every magspec displayer subclasses an existing family and works with
  either the analyzer or the reader.
- The per-bin spectrum views read every shot's Spec table; the galleries
  read only the selected shots.
- Gallery momentum axis: exact with `MagSpecAllEReader(load='all')` or the
  full analyzer; `load='image'` falls back to `linspace(roi)` (slightly off
  at the ROI edges).
- A no-scan has a single bin. To exercise the per-bin views, rebin on a
  scalar, e.g. `scan.rebin('quantile', n_bins=5, scan_parameter='<diag> charge_pC')`.
- On the log per-bin plot, the ±1σ band legitimately leaves white under the
  peak (the relative spread is smallest there). It is not a rendering bug.
