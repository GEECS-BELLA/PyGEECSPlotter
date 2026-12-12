# PyGEECSPlotter architecture

## Contents
1. Domain model and data layout
2. The per-shot contract
3. `ScanDataAnalyzer` — the hub
4. Class hierarchy
5. Adding an analyzer
6. Supporting modules
7. Gotchas

## 1. Domain model and data layout

- **Scan** — either a "no scan" (N consecutive shots, `Bin # = 1` throughout,
  `scan_parameter = 'Shotnumber'`) or a real scan (a control parameter —
  motor position, gas pressure, B-field… — stepped; `Bin #` increments each
  step).
- **Shot** — one acquisition, one row in the sfile. ~100 per scan typical, up
  to a few thousand.
- **sfile** — `analysis/sN.txt`, tab-separated scalars, loaded as
  `ScanDataAnalyzer.data` (pandas DataFrame).
- **Diagnostic** — per-shot files `scans/ScanNNN/<diagnostic>/ScanNNN_<diagnostic>_SSS.png`
  (etc.). Some, like FROG traces, live under `analysis/ScanNNN/` instead —
  navigation code already falls back there. Analyzed outputs go to
  `analysis/ScanNNN/<diagnostic>_analyzed/`.

```
<root>/Y<yyyy>/<mm>-<Mon>/<yy>_<mm><dd>/
  ├── analysis/
  │   ├── sN.txt                      # sfile
  │   ├── ScanNNN/                    # per-scan analysis outputs
  │   └── ScanNNN_<diag>_averaged.png # backgrounds, etc.
  └── scans/ScanNNN/
      ├── <diagnostic>/ScanNNN_<diagnostic>_SSS.png
      ├── ScanDataScanNNN.txt
      └── ScanInfoScanNNN.ini
```

## 2. The per-shot contract (every analyzer)

```python
load_data(filename) -> data
analyze_data(data, bg=None, context=None) -> (data, results, aux)
display_data(data, return_dict=None, title=None, fig=None, ax=None) -> (fig, ax)
write_analyzed_data(data, analysis_dir, scan, shot_num, context=None)
register_with_scan(scan, remove_missing_files=True)  # adds '<diag> file_list' / 'file_exists'
```

- `analyze_data` always returns a **3-tuple**. Legacy/MATLAB-ported code
  sometimes returns 2 — fix it to 3 when you touch it.
- `results`: flat dict of scalars, merged into the sfile by `analyze_scan`.
- `aux`: auxiliary per-shot output. **Its shape determines which displayer
  family applies** (see `displayer-families.md`):
  - `ImageAnalyzer` with `generate_lineouts=True`: flat dict of coordinate /
    lineout pairs, e.g. `{'x': x, 'y': y, 'x_lo': x_lo, 'y_lo': y_lo}`.
  - Trace analyzers like `FrogAnalyzer`: `data` itself is a dict of named
    DataFrames, e.g. `{'temporal': df, 'spectral': df}`.
  - Plain `ImageAnalyzer` without lineouts: `aux` is `{}`, `data` is the
    processed 2D array.
- Single-diagnostic analyzers get an ndarray (or None) as `data`;
  `MultiDiagnosticAnalyzer` gets a dict keyed by diagnostic name, and a dict
  `bg`.

## 3. `ScanDataAnalyzer` (`scan_data_analyzers/scan_data_analysis.py`) — the hub

- **Filtering** is a set of named rules (`scan_data_analyzers/filters.py`),
  re-evaluated against `self.data`, so they survive merges and `rebin`:
  `filter(col, low, high)` (inclusive, one-sided OK), `filter_values`,
  `filter_rows`, `remove_filter`, `clear_filters`, `scan.filters` (summary).
  Missing diagnostic files are a `files: <diag>` rule. `active_data` keeps
  `self.data`'s index (use `.iloc` for positions). Temporary selections:
  `with scan.filtered():` / `with scan.temporary_filter(...)`, never
  hand-rolled save / restore. Legacy `filter_scan_data` (strict bounds,
  stacking), `filter_scan_data_by_array`, `reset_filters`, `save_mask` /
  `restore_mask` still work.
- **Bins**: `scan.bins()`, `scan.rows_in_bin(b)`, `scan.iter_bins()`; pass the
  rows as `rows=` to `_iter_shots` / `mean_std_diagnostic` instead of
  filtering on `temp Bin number`.
- **Ranking**: `scan.top(col, n, ascending=False, per_bin=False)` and
  `sorted_rows(col, ...)` return rows without changing the scan (use them for
  "top N" views, as `SampledImages(order_by=, top=True)` does);
  `order_by(col)` sets the order of `active_data` for every view until
  `order_by(None)`.
- **Look-ups**: `summary()`, `find_columns(*terms, regex=False)`,
  `describe_columns(cols)`, `shot(n)`, `shot_files(n)`;
  `filter_outliers(col, n_sigma=3, per_bin=True)` is a robust (MAD) rule.
- **Binning** works on `temp Bin number`: `rebin(method, scan_parameter=None, **kwargs)`
  and `reset_bins()`. Methods in `scan_data_analyzers/binning.py`: `unique`, `rounding`, `zscore`,
  `kmeans`, `edges`, `quantile`, `width`, or a callable.
- **Per-shot iteration**: `_iter_shots(analyzer, bg=None, show_progress=True, rows=None)`
  yields `(context, data, results, aux)`. It loads each shot's file, resolves
  the per-row background (via `_resolve_bg_for_multi` for multi analyzers)
  and calls `analyze_data`. **Everything per-shot goes through it** —
  `analyze_scan`, `mean_std_diagnostic`, `aggregate_per_bin`, and displayers.
  New code should call it rather than re-implement file loading. `rows=` takes
  a subset of `active_data` to avoid loading the whole scan; rows outside the
  current selection are dropped (with a warning).
- **Scan analysis**: `analyze_scan(analyzer, …)` runs the analyzer over all
  active shots, optionally displays/writes per shot, and merges `results`
  into the sfile.
- **Aggregation**: `mean_std_diagnostic`, `aggregate_per_bin`,
  `compute_bin_summary`. `aggregate_per_bin` calls `np.asarray()` on per-shot
  data, so it only works for array-like output — see `displayer-families.md`
  for the pattern used otherwise.
- **Display**: `display_scan(displayer, save=False, …)` dispatches to a
  `ScanDisplayer`.

## 4. Class hierarchy

```
ScanDataAnalyzer            # hub (above)

DiagnosticAnalyzer          # per-shot pipeline base (analyzers/diagnostic_analyzer.py)
├── ImageAnalyzer           # workhorse: bg, ROI, lowpass, centroids, super-Gaussian
│                           #   fits, fluence, lineouts (analyzers/image_analysis.py)
├── ScaledImageAnalyzer
├── ColumnMathAnalyzer      # new sfile columns from existing ones
├── OpticalSpectrumAnalyzer # 1-D spectrum (analyzers/spectrum_analysis.py)
├── FrogAnalyzer            # traces; data = dict of DataFrames
└── DataReader              # loads, analyses nothing (analyzers/data_reader.py): .png via
    │                       #   ni_imread, .txt via read_csv(sep='	'); returns
    │                       #   (data, {}, {})
    └── MagSpecAllEReader   # reads saved MagSpecAllE outputs (analyzers/magspec/magspec_alle_reader.py)

MultiDiagnosticAnalyzer(DiagnosticAnalyzer)
    # several diagnostics per shot: `sub_analyzers=[...]` (each with
    # diagnostic/file_ext); `inputs` derived from them. See multi-diagnostic.md.
├── CombinedVisNIRSpectrum  # VIS + NIR spectra stitched (analyzers/combined_vis_nir_spectra.py)
├── MagSpecAllEAnalyzer     # 10 magspec cameras -> allE (analyzers/magspec/magspec_alle_analysis.py,
│                           #   numerics in private pw_py_magspec; see magspec.md)
└── AlignmentReader         # raw frame per alignment camera + ECS target
                            #   crosshairs (analyzers/alignment_analysis.py); a reader

ScanDisplayer               # displayers/scan_displayer.py: display(scan, fig, ax)
│                           #   -> (fig, ax); save(); export(); self.last_export
├── ScalarVsParameter       # scalar column vs scan parameter
├── CorrelationHeatmap      # pairwise correlation of columns
├── MultiDiagnosticAlignment  # one shot of an AlignmentReader, cameras side by side
├── ImageGridDisplayer      # image-grid family (see displayer-families.md)
├── Trace*                  # trace family
└── Lineout*                # lineout family
```

## 5. Adding an analyzer

1. 2D image needing ROI/centroid/fluence? Subclass `ImageAnalyzer` (or add a
   pipeline step: `_step_<name>` + an entry in `STEPS`, with the maths in
   `utils/analysis_2d_utils.py`). Only
   loading files, no computation (raw views, reading saved outputs)? Use or
   subclass `DataReader`. Otherwise subclass `DiagnosticAnalyzer` directly,
   modelled on `OpticalSpectrumAnalyzer` or `FrogAnalyzer` for 1-D data.
2. One diagnostic's analysis depends on another's, per shot? Use
   `MultiDiagnosticAnalyzer` — read `multi-diagnostic.md` first (missing
   inputs, `aux` not reaching display/write, save-once-and-read-back for
   slow analyzers).
3. Set `diagnostic` / `file_ext`; implement `analyze_data` returning the
   3-tuple.
4. Decide the shape of `aux` up front — it decides the displayer family. Don't
   invent a new shape without checking whether an existing family fits.

Usage: `scan.load_scan_data(analyzer=a); scan.analyze_scan(a, write_columns_to_sfile=False)`
while testing.

## 6. Package layout and supporting modules

```
PyGEECSPlotter/
  scan_data_analyzers/  ScanDataAnalyzer + Parallel / DataDir variants, binning, sfile_frame;
                        online: live_analysis (LiveJob, ScanWatcher), scan_classifier
                        (ScanClassifier, Tag, DisplayJob, AveragedBackground), live_shot_analysis
  analyzers/            framework (DiagnosticAnalyzer, MultiDiagnosticAnalyzer, DataReader,
                        ImageAnalyzer, ColumnMathAnalyzer, ShotCompareReader) and the
                        diagnostic-specific analyzers; magspec/ = pw_py_magspec bridges
  displayers/           scan_displayer, multi_scan_displayer, _*_binning / _shot_selection
                        helpers; scalars/ lineouts/ images/ hybrid/ magspec/ day/
  utils/                analysis_2d_utils, analysis_1d_utils, fitting, io_utils,
                        navigation_utils, ecs_live_dumps, sfile_utils, ni_imread, ni_calibration,
                        plotting, geecs_cmaps, pix_cmaps, widgets, tdms_utils, provenance
  _legacy.py            old flat module paths -> new modules (DeprecationWarning)
```

Dependencies run one way: `scan_data_analyzers` → `analyzers` → `utils`;
`displayers` → `utils`. Old import paths (`PyGEECSPlotter.image_analysis`,
`from PyGEECSPlotter.utils import get_lineout_width`) still resolve via
`_legacy.py` / `utils/general.py` with a `DeprecationWarning`; new code uses
the new paths. Every new folder needs an `__init__.py`.

- `utils/analysis_2d_utils.py` — image maths behind `ImageAnalyzer`'s steps
  (ROI, threshold, outliers, median filter, `centroid` /
  `thresholded_centroid` / `find_beam_center`, masks, second moments,
  encircled energy, lineouts, fluence, rotations, 2-D fits,
  `subtract_background`). `ImageAnalyzer` keeps each as a static-method
  alias. **New image maths goes here**, with a thin `_step_*` in the
  analyzer calling it.
- `utils/analysis_1d_utils.py` — lineout / trace / spectrum maths:
  `get_lineout_width` (returns `(width, high_idx, low_idx)`, high first),
  `width_on_axis`, `centroid_1d`, `normalise`, super-Gaussian model and fit,
  moving average, FROG `valid_length` / `resolve_grid` / `resample_trace` /
  `get_TW_per_J`, spectrum `background_on_axis`, `window_mean`,
  `camera_response_ratio`, `compute_spectrum_shifts`,
  `compute_cumulative_spectrum_shifts`. **New 1-D maths goes here.**
- `utils/io_utils.py` — controls JSON, lineout txt save/load,
  `read_scaled_png` / `write_scaled_png` (16-bit PNG + min/max `.txt`).
- `scan_data_analyzers/binning.py` — binning strategies used by `rebin`.
- `utils/navigation_utils.py` — path resolution (top dir, sfile paths, analysis
  dirs, scan discovery).
- `utils/ni_imread.py` — 12-bit / IMAQ PNG reader (`read_imaq_image`).
- `utils/ni_calibration.py` — reads NI Vision perspective / dot-grid
  calibration PNGs for `ImageAnalyzer`'s `perspective_correct` step; the
  file format is reverse-engineered, see `perspective-correction.md`.
- `utils/ecs_live_dumps.py` — ECS Live dump values. `read_ecs_live_dump(path)`
  parses a dump once into `{device: {param: value}}`; prefer it over
  `get_ecs_live_dumps_parameter_value`, which re-reads the file per value.
- `utils/plotting.py`, `utils/geecs_cmaps.py`, `utils/pix_cmaps.py` — plotting config, colormaps.
- `utils/sfile_utils.py` — sfile helpers.
- Magspec numerics are **not** in this repo: they are the private
  `pw_py_magspec` package (BellaCenter/PW-py-magspec). The bridge modules
  import it; see `magspec.md`. Packages are found automatically
  (`pyproject.toml`, `find`), as long as the folder has an `__init__.py`.
- `utils/widgets.py` — ipywidgets file/date pickers.

### Online analysis (`live_analysis`, `scan_classifier`, `displayers/day`)

**Job protocol.** A job is anything with `name` plus `run(scan, output_dir=None, write=True)`.
Existing jobs: `LiveJob`, `DisplayJob`, `AveragedBackground`, `PlaceholderJob`.

**`LiveJob(analyzer, displayers, ...)`**
- Options left as `None` fall back to the old `analyzer_dict` flags: `add_columns_to_masterlog`,
  `update_scan_data_file`, `use_bg`, `write_analyzed`, `write_displayed`, `analysis_label`.
- The column prefix defaults to `analyzer.diagnostic`, which is what the old watcher wrote.
  The magspec chain needs `column_prefix='py-ebeam'` / `'py-magspec'`.
- `summary_label='online'` affects the summary / provenance file names only.
- `write=False` skips the sfile merge and the per-shot files.

**`ScanWatcher`**
- **Polling:** it polls `analysis/` (no watchdog). A scan has ended when `sNinfo.txt`
  exists and the sfile size is stable; with no info file, when the sfile hasn't changed
  for `settle_s`.
- **Day:** `experiment_dir` follows today's date.
- **Per scan:** `run_scan` asks `classifier.jobs_for(scan)` for `(jobs, tags)`, then runs
  each job inside `scan.filtered()`, so one job's missing-file rules don't leak into the
  next. It then runs `tracker.update(scan, today_dir, tags)` for each day tracker.
- **Output:** figures go through `online_output_dir` -> `analysis/ScanNNN/online/<name>/`,
  or `<output_dir>/ScanNNN/<name>` when `output_dir` is set.

**`ScanClassifier` / `Tag`**
- `scan_tags` gives lower-case `#\w+` tags from `get_scan_info_text()`.
- `jobs_for` order: the defaults (unless a tag has `replace_default=True`), then each
  tag's `modify(jobs) -> jobs`, then each tag's jobs.
- `tweak_job` copies a job and its analyzer, so config objects are never changed in
  place.
- `config_file` is recorded in provenance.

**`DisplayJob(displayers, register=())`** uses `run_displayers`. That shared loop
registers a displayer's own `analyzer` with the scan first.

**`AveragedBackground(cameras, overwrite=False)`**
- It writes the raw mean as a plain uint16 PNG named `analysis/ScanNNN<diag>_averaged.png`
  (no separator, as GEECS names them). The PNG reads back unchanged through
  `read_imaq_image`.
- `get_bg_file_path` sorts its glob, so `'last'` means the highest scan number.
- It never overwrites an existing file (GEECS writes some itself).

**Day trackers (`displayers/day`)**
- `DayImages`, `DayScalars` and `ScanSheet` each implement `update(scan, today_dir, tags)`.
- Per-scan cache in `analysis/today/.cache/`: each update analyses only the new scan, then
  redraws from the cache. Re-running a scan replaces its entry.

**Summary and provenance files**
- **Names:** `sfile_frame.summary_filename` / `provenance_filename` give
  `ScanNNN_<diag>[_<label>]_Summary.txt` / `_provenance.json`, with no `_None`.
- **Writing:** `merge_data_frame_to_sfile(summary_label=, provenance=)` writes the summary,
  plus the provenance JSON when it writes the sfile itself (not `target_filename`).
- **Contents:** `utils/provenance.analysis_provenance(analyzer, scan, extra)` records:
  - time, host, user;
  - `analyzer_dict`;
  - the analyzer's public plain-type attributes (constructor arguments), with arrays
    summarised;
  - version + git commit + modified flag of PyGEECSPlotter and of the analyzer's package.
- **Callers:** offline `analyze_scan(write_columns_to_sfile=True)` and `LiveJob.write`.
  The latter adds `scan.provenance_extra`: tags and config path + hash.

**`LiveShotWatcher`**
- One controller loop with a thread pool for analysis only.
- `utils/tdms_utils.read_scan_tdms` reads a `.tdms` mid-write: raw channel names, values
  as text, aliases taken from an earlier sfile via `latest_alias_map`.
- Mid-scan, GEECS numbers rows only by the `'<device> shot #'` channels.

## 7. Gotchas

- `temp Bin number` is the working bin column: initialised from the sfile's
  `Bin #` at load, changed by `rebin`. Everything per-bin reads it. NaN /
  unbinned rows get bin `0`.
- Filtering never mutates `self.data`; read `active_data`.
- Windows paths on a shared network drive. Data paths are always parameters.
- `analysis_label` is appended to every merged sfile column name
  (`'<diag> <scalar> <label>'`) — displayers that take a column
  (`RepresentativeImagePerBin(parameter=...)`, `ScalarVsParameter`) must use
  the labelled name.
- `add_file_list_to_scan_data` looks in `scans/ScanNNN/<diag>/` then
  `analysis/ScanNNN/<diag>/`, so an analyzer's own saved outputs can be
  registered as a diagnostic (the reader pattern in `multi-diagnostic.md`).
