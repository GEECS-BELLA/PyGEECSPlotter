---
name: pygeecsplotter-usage
description: Use when analysing, plotting or curating BELLA / GEECS experimental scan data with PyGEECSPlotter — loading a scan or sfile by date and scan number, filtering or rebinning shots, running an ImageAnalyzer or other analyzer over a scan, plotting a scalar against the scan parameter (with curve fits or linear regression), stats tables, correlations, comparing several scans, several diagnostics for one shot, mean images per bin, sampled or representative shots, lineout or FROG trace waterfalls, magnetic spectrometer (magspec) allE electron spectra, setting up or running online analysis during a run (ScanWatcher, LiveJob, scan tags in an experiment config, day trackers, LiveShotWatcher). Use it whenever the user mentions a scan number, an experiment day, an sfile or a BELLA diagnostic, even if they don't name the library.
---

# Analysing scans with PyGEECSPlotter

Use the library's existing analyzers and displayers before writing new
analysis code. If the task needs a new analyzer or displayer, or a change to
the library, switch to the `pygeecsplotter-dev` skill.

## Finding the data

Data for a day lives at `<root>\Y<yyyy>\<mm>-<Mon>\<yy>_<mm><dd>\` (year / month / day).
The sfile for scan N is `analysis\sN.txt`; per-shot diagnostic files are in
`scans\ScanNNN\<diagnostic>\`. The root (the experiment's data folder)
comes from the user — ask if it isn't known.

## Typical session

```python
from PyGEECSPlotter.scan_data_analyzers.scan_data_analysis import ScanDataAnalyzer
from PyGEECSPlotter.analyzers.image_analysis import ImageAnalyzer
from PyGEECSPlotter.displayers import (
    ScalarVsParameter, CorrelationHeatmap, MeanImagePerBin,
    SampledImages, RepresentativeImagePerBin,
)

a = ImageAnalyzer(diagnostic='CAM-HPD-CCD', file_ext='.png', analyzer_dict={...})
scan = ScanDataAnalyzer(sfilename=r'<root>\...\analysis\s20.txt')
scan.load_scan_data(analyzer=a)
scan.filter('some col', lo, hi)          # inclusive; low= / high= for one side
scan.rebin('kmeans', n_bins=8, scan_parameter='<column to bin on>')

scan.analyze_scan(a, write_columns_to_sfile=False)
scan.display_scan(MeanImagePerBin(a), save=True)
scan.display_scan(SampledImages(a, n_samples=12))
scan.display_scan(RepresentativeImagePerBin(a, mode='max', parameter='CAM-HPD-CCD max_counts'))
scan.display_scan(CorrelationHeatmap([...]))
```

## Perspective correction

Cameras viewing a screen at an angle can be resampled onto a regular
real-world grid with the `perspective_correct` pipeline step. It reads an
NI Vision "user-points" calibration PNG (made in Vision Assistant; they live
in the `Calibrations\Perspective Camera Calibrations` folder of the data
drive; ask the user which file matches the camera and date).

```python
cal = r'<data root>\Calibrations\Perspective Camera Calibrations\<camera calibration>.png'
a = ImageAnalyzer(diagnostic='IP2-CAM-Scatt2w', file_ext='.png', analyzer_dict={
    'dx': 0.2, 'dy': 0.2,                       # = pixel_size, for per-bin displays
    'pipeline': [('n_saturated', {}), ('subtract_bg', {}),
                 ('perspective_correct', {'file': cal, 'units': 'mm', 'pixel_size': 0.2}),
                 ('roi', {...}), ('counts', {}), ('second_moments', {})]})
```

Put it after `n_saturated` / `subtract_bg` and before ROI and analysis
steps. Options: `units` (default the calibration's), `calibration_units`
(for files saved without a unit), `pixel_size` (default keeps the camera
resolution), `extent` (`'image'`, `'points'` or `[x0, x1, y0, y1]`),
`image_offset` (the camera ROI's top-left pixel in the calibration image),
`conserve_counts` (default True: image totals are kept). Dot-grid
calibrations work too: every detected dot is used in a least-squares
perspective fit; **use `distortion='quadratic'` for grid calibrations**,
which matches the old NI correction to ~0.06 px (`'cubic'` also exists; the
term needs 12 / 20+ dots and is held at its edge value outside the dot
grid). `analysis_2d_utils.perspective_map(...)
['fit_rms']` gives the pixel residual at the dots, to compare the options.
On plain arrays:
`analysis_2d_utils.perspective_correct(data, cal['image_points'], cal['world_points'])`
with `cal = utils.ni_calibration.read_ni_calibration(path)`.

## Fits, stats and correlations

```python
from PyGEECSPlotter.displayers import ScalarVsParameter, ScanStatsTable

# presets: gaussian, gaussian_no_offset, super_gaussian, super_gaussian_no_offset,
# lorentzian, lorentzian_slope, boltzmann, extreme; also 'poly', 'linear', 'custom'
svp = ScalarVsParameter('CAM-HPD-CCD max_counts', bin_summary='mean',
                        fit='gaussian', fit_on='bins')       # or 'shots' (default)
scan.display_scan(svp, save=True)
svp.last_fit['params'], svp.last_fit['errors'], svp.last_fit['r2']

# linear regression (95% band, R², r, p) between two scalars
scan.display_scan(ScalarVsParameter('col_y', x_col='col_x', fit='linear'))
# custom model: names from the signature
ScalarVsParameter(y, fit='custom', fit_func=lambda x, w0, z0, zR: w0*np.sqrt(1+((x-z0)/zR)**2),
                  p0=[65, 232, 10], fit_on='bins')

scan.display_scan(ScanStatsTable([...columns...]))   # describe() as a table
```

Style via `display_dict`: `bin_color` (default blue), `fit_color` (black),
`legend` (off), `fit_text_loc`; `show_shots=False` hides individual shots.
`utils/fitting.py` functions (`fit_curve`, `poly_fit`, `linear_regression`) work
on plain arrays too.

## Several diagnostics for one shot

```python
from PyGEECSPlotter.analyzers.shot_compare_analysis import ShotCompareReader
from PyGEECSPlotter.displayers import ShotCompare

raw = ImageAnalyzer(diagnostic='CAM-HPD-HolyWedge', file_ext='.png',
                    analyzer_dict={'pipeline': [('counts', {})]}, display_dict={'cmap': 'viridis'})
reader = ShotCompareReader([focus_analyzer, raw])     # one analyzer per diagnostic
scan.display_scan(ShotCompare(reader, shots=('sample', 4), ncols=3, bg={'CAM-HPD-CCD': bg},
                              extra_panels=[ScalarVsParameter('CAM-HPD-CCD max_counts'),
                                            ('stats', [...columns...])]), save=True)
```

`shots`: `'first'`, `'last'`, a Shotnumber, a list, `'all'`, `('sample', n)`.
One PNG per shot; the scalar plot rings the shot; the stats table shows
the shot vs scan mean / std.

## Comparing scans

```python
from PyGEECSPlotter.displayers import (MultiScanScalarVsParameter,
                                      MultiScanLineoutMean, display_scans)

scans = [scan_a, scan_b]          # each loaded / filtered / analysed as usual
display_scans(MultiScanScalarVsParameter('col', label_by=('mean', 'other col'),
                                         fit='gaussian', fit_on='bins'), scans, save=True)
display_scans(MultiScanLineoutMean(fixed_roi_analyzer, per_bin=True, bg=bg), scans, save=True)
```

`label_by`: `'scan'` (number), `('mean'|'max'|'min'|'median', col)`, or a
list of labels. Output to `output_dir=` (default the first scan's analysis
dir), named `Scans023-031_...`. Lineout bins are matched by bin number.

## Magnetic spectrometer (allE)

`MagSpecAllEAnalyzer` loads all ten `CAM-TEA-MagSpec*` cameras per shot and
produces the full-range allE image, the momentum/angle scalars and the
spectrum/divergence tables (a validated port of the MATLAB `allE` analysis).
It needs the private `pw_py_magspec` package and is slow (a fraction of a
second per shot), so run it **once** with `write_analyzed=True`, then make
every scan-level view from the saved files with `MagSpecAllEReader`, which
is much faster. The order is e-beam profile → magspec → views.

```python
from PyGEECSPlotter.analyzers.magspec.magspec_alle_analysis import MagSpecAllEAnalyzer
from PyGEECSPlotter.analyzers.magspec.magspec_alle_reader import MagSpecAllEReader
from PyGEECSPlotter.displayers import MagSpecAllEWaterfall, RepresentativeImagePerBin

a = MagSpecAllEAnalyzer(calib_dir=r'<calib_dir>', day='<calib_day>',   # ask the user
                        bg_dir=r'<root>\...\<day>\analysis')
scan.load_scan_data(analyzer=a)
scan.analyze_scan(a, write_analyzed=True, write_columns_to_sfile=False)   # slow, once

spec = MagSpecAllEReader(load='spec', diagnostic='py-magspec')   # 'image', 'div', 'all', 'infoE'
fast = ScanDataAnalyzer(sfilename=sfile); fast.load_scan_data(analyzer=spec)
fast.display_scan(MagSpecAllEWaterfall(spec, display_dict={'xlims': (0.8, 2.5)}))
```

- Run the e-beam profile first. The magspec needs each shot's input angle:
  either MATLAB's `EBeamPrf ...` columns, or `EBeamProfileAnalyzer`'s
  `py-ebeam ...` columns with `analyzer_dict={'ebeam_columns': ('py-ebeam', label)}`.
  Without them it warns and uses 0 mrad. The sfile also needs
  `HALLPROBE-TEA-MAGSPEC Field`.
- Outputs follow the GEECS stitcher layout under `analysis/ScanNNN/`:
  `py-magspec/` (allE PNG), `py-magspec-interpSpec/`, `py-magspec-interpDiv/`,
  `py-magspec-xray/`, and `py-magspec-infoE/` for the infoE figures.
- Scalars are `py-magspec charge_pC`, `... peakMomentum_GeV/c`, etc.
  (named after `output_diagnostic`); with an `analysis_label` the label is
  appended to each column name.
- `MagSpecAllEReader(diagnostic='allE')` reads the MATLAB allE outputs
  directly. Older `py-magspec` runs (tables beside the PNG) also read.

## Laser alignment overview (PW 1BL / 2BL)

`AlignmentReader` reads one raw frame per alignment camera (no analysis)
plus each camera's ECS target crosshair; `MultiDiagnosticAlignment` draws
one shot of all of them side by side.

```python
from PyGEECSPlotter.analyzers.alignment_analysis import AlignmentReader
from PyGEECSPlotter.displayers import MultiDiagnosticAlignment

cams = [{'diagnostic': 'CAM-1BL-M1', 'file_ext': '.png', 'target_on': True,
         'crosshair': 1, 'cmap': 'viridis'}, ...]    # crosshair 2 -> Target2.*
reader = AlignmentReader(cams, alignment_name='1BL')
scan.load_scan_data(analyzer=reader, remove_missing_diagnostic_files=False)
scan.display_scan(MultiDiagnosticAlignment(reader, shot_selector='first'), save=True)
```

`DataReader(diagnostic=..., file_ext=...)` is the generic version for any
single diagnostic you only want to load and show (`.png` / `.txt`).

## Online analysis during a run

See `Examples/scripts/12_online_analysis.py` and the README. Both watchers block until
Ctrl+C, so run them as scripts, not in notebook cells.

- **`ScanWatcher(experiment_dir=..., jobs=[...] or classifier=...)`** analyses each scan
  once it ends, i.e. once `sN.txt` and `sNinfo.txt` exist and the sfile has stopped
  changing.
  - `reanalyze([n, ...])` does the same for finished scans.
  - `write=False` is a dry run: no sfile or per-shot writes. Add `output_dir=` to keep
    the figures out of the data folder as well.
- **`LiveJob(analyzer, displayers=[...])`** pairs an analyzer with its figures and write
  options. Its options default to the analyzer's old `analyzer_dict` flags.
- **Where things go** (`<day>\analysis\`):
  - figures: `ScanNNN\online\<diag>\`;
  - summaries: `ScanNNN\ScanNNN_<diag>_online_Summary.txt`, with
    `..._online_provenance.json` beside them.
  - The provenance record holds the analyzer settings, the code commit, the tags and
    the config.
- **Scan tags:** `#word`s in the scan info (`ScanInfoScanNNN.ini`) choose extra jobs
  through a `ScanClassifier(jobs, tags=[Tag(...)], day=[...], config_file=...)` built
  in the experiment's Python config (see `Examples/scripts/12_online_analysis.py`).
  - `Tag(name, jobs=[...], modify=fn, replace_default=False)`.
  - Job types:
    - `DisplayJob(displayers)`: figures only, from columns the default jobs just added;
    - `AveragedBackground([(camera, '.png')])`: writes `ScanNNN<camera>_averaged.png`,
      which later `use_bg` jobs pick up, and never overwrites an existing file;
    - `PlaceholderJob`.
  - `tweak_job(job, analyzer_dict={...}, use_bg=False)` makes a modified copy for one
    scan.
  - Unknown tags are reported in the log.
  - **Repeated scans:**
    - `#aborted` on a new scan gives it the previous scan's start info (N-1, resolved
      recursively);
    - `#repeat` / `#cont` give that text plus the new text.
    - The watcher rewrites the new scan's `ScanInfoScanNNN.ini` with the full text
      (`set_scan_info_text`, original kept as `.ini.orig`) before choosing its jobs.
    - Dry runs leave the `.ini` alone.
- **Day trackers**, updated after each scan into `analysis\today\`:
  - `DayImages(analyzer, select='first'|'max'|'representative', column=...)`: one shot
    per scan;
  - `DayScalars([cols])`: per-scan mean ± std;
  - `ScanSheet()`: placeholder.
- **`LiveShotWatcher(job=...)`** analyses one analyzer's shots *during* the scan, using
  the scan's `.tdms` as shot context.
  - The `.tdms` has raw channel names only; aliases come from an earlier sfile of the
    day.
  - Watchers on a PC whose SMB cache isn't disabled see camera files up to about 10 s
    late.

## Things to know

- Writing results back to the real sfile (`write_columns_to_sfile=True`)
  changes shared experimental data. Only do it when the user explicitly asks.
- Find column names with `scan.find_columns('moment', 'x')` (and
  `describe_columns`); `scan.summary()` prints the scan, shots, bins, filters.
- Brightest / dimmest shots: `scan.top(col, n)` (`per_bin=True` for each bin);
  shown with `SampledImages(a, n_samples=8, order_by=col, top=True)`.
  `scan.filter_outliers(col)` drops misfires (robust, per bin).
- Filters are named rules and never change the loaded data; `scan.active_data`
  holds the selected rows and `print(scan.filters)` lists the rules.
  `remove_filter(name)` / `clear_filters()` undo them, and
  `with scan.filtered(): ...` makes a selection temporary.
- Per-bin views use the `temp Bin number` column, set from `Bin #` at load and
  changed by `rebin`. Rebin methods: `unique`, `rounding`, `zscore`, `kmeans`,
  `edges`, `quantile`, `width`.
- Lineout waterfalls need a fixed ROI (`auto_roi=False`); FROG waterfalls need
  the analyzer to resample onto a common grid. A `ValueError` naming a shot
  means the analyzer config doesn't suit that view — fix the config.
- On large scans some shots legitimately fail (missing files, saturation).
  Report how many failed rather than treating it as a bug.
