# Review guide: `sbir_post_analysis` -> `main`

This PR covers `origin/main...sbir_post_analysis` after the `claude/integration` merge
(figures computed with git at `88d4439`, before this guide was added).

## 1. What this PR is

PyGEECSPlotter goes from flat modules to subpackages, and the old import paths keep
working through a deprecation shim. The PR also adds:

- **ScanDataAnalyzer:** named filters, ranking, and threaded `analyze_scan` by default.
- **Analyzers and displayers:** an `ImageAnalyzer` step pipeline, about 20 new
  displayers, and a fitting module.
- **Online analysis:** watchers, scan tags, a live Qt GUI, day trackers and
  provenance records.
- **Bridges** to private numerics packages: magspec, ICT and SHWFS.
- **Packaging:** `pyproject.toml` replaces `setup.py`, and the vendored WaveKit SDK
  is removed.
- **Examples:** 12 numbered example scripts.

| | |
|---|---|
| Commits | 106 (77 non-merge, 33 first-parent); merged PRs #32 to #57, plus #15 via a merge of `main` |
| Authors / dates | APicksleyLPA 105, ag6520 1; author dates 2026-10-01 to 2026-12-09 |
| Files | 371 changed: 95 added, 234 deleted, 33 renamed, 9 modified |
| Lines, all files | +21,662 / -24,724 |
| Lines, `.py` without the vendored SDK | 125 files, +17,272 / -4,533 |
| Deleted vendored SDK | 173 files in `PyGEECSPlotter/dlls/` (166 DLLs) and 31 `wavekit_py/*.py` (-13,660 lines) |

The SDK and the 13 old notebooks (11 deleted, 2 renamed) account for most of the
deletions. The real code change is about +17.3k / -4.5k lines of Python.

## 2. Package layout and backward compatibility

**Before (`main`):** flat `PyGEECSPlotter/*.py` modules, for example
`scan_data_analysis.py`, `image_analysis.py`, `diagnostic_analyzer.py`, `utils.py`,
`plotting.py` and `live_analysis.py`. There was also a flat `displayers/` folder, and
the vendored `dlls/` and `wavekit_py/`.

**After:**

```
PyGEECSPlotter/
  __init__.py            version 0.1.0; installs the legacy import finder
  _legacy.py             MOVED_MODULES: old path -> new module
  scan_data_analyzers/   ScanDataAnalyzer, filters, sfile_frame, binning, DataDirAnalyzer,
                         online analysis (live_*.py, scan_classifier.py)
  analyzers/             per-shot analyzers and readers; magspec/ and shwfs/ bridges
  displayers/            scan_displayer, multi_scan_displayer, live_gui*;
                         scalars/ lineouts/ images/ hybrid/ magspec/ day/
  utils/                 analysis_1d/2d_utils, fitting, io_utils, navigation_utils,
                         tdms_utils, provenance, plotting, colormaps
```

### How old imports keep working

- **Old module paths:** `_legacy.py` maps **53** of them. By destination:
  analyzers 15, utils 9, scan_data_analyzers 5, displayers 24 (lineouts 7, images 6,
  hybrid 5, scalars 3, magspec 3). A `sys.meta_path` finder returns the *new* module
  object under the old name, so classes, `isinstance` checks and pickles are
  unchanged. Each old path emits one `DeprecationWarning`.
- **Old `utils` names:** `PyGEECSPlotter.utils` is now a package. The old names are
  re-exported via `utils/general.py`, also with a warning. Two exceptions:
  `find_matching_row_index` and `polynomial_fit` were removed deliberately; they were
  unused, and `fitting.poly_fit` replaces `polynomial_fit`.
- **Moved analyzer methods:** `ImageAnalyzer` / `FrogAnalyzer` maths moved to `utils/`
  but stays available as staticmethod aliases.
- **Upgrade notes:** the README has an "Upgrading from 0.0.x" section.

## 3. Breaking or behaviour-changing items

Each item was checked against the code on both branches.

### Signatures and API

- **`MultiDiagnosticAnalyzer.__init__`**
  (`analyzers/multi_diagnostic_analyzer.py`): `(inputs, sub_analyzers=None, ...)`
  becomes `(sub_analyzers, inputs=None, ...)`. `inputs` is now derived from the
  sub-analyzers. Old positional calls `(inputs, sub_analyzers)` are detected and still
  work (including calls with only `inputs`), with a `DeprecationWarning`.
- **`MultiDiagnosticAlignment.__init__`** (`displayers/hybrid/`):
  `(diagnostic_dicts, analyzer=None, ..., alignment_name=None)` becomes
  `(analyzer, shot_selector='first', bg=None, ...)`, taking an `AlignmentReader`
  (`analyzers/alignment_analysis.py`).
- **Filter state** (`scan_data_analyzers/scan_data_analysis.py`, `filters.py`):
  - `_mask` is a read-only property, rebuilt from named `Filter` rules, so
    `scan._mask = ...` breaks.
  - `save_mask()` returns a dict of rules, and `restore_mask(saved_mask)` became
    `restore_mask(saved)`. Old boolean arrays don't round-trip.
  - `reset_filters()` keeps the missing-file rules; on main it re-included every row.
  - The legacy `filter_scan_data` / `filter_scan_data_by_array` keep their old
    semantics: strict bounds, and calls stack.
  - A column rule (`filter`, `filter_values`) never keeps NaN, including with
    `exclusive=True`.
  - `filter_outliers` uses median ± n·1.4826·MAD per bin. Where MAD is 0 it falls
    back to 1.2533 × the mean absolute deviation, and keeps the group if that is 0
    too. Shots with no bin are kept.
- **Live-analysis classes** (`scan_data_analyzers/live_analysis.py`):
  `DirectoryWatcherSFile`, `DirectoryWatcherSFileTester` and `SFileReanalyzer` are now
  thin subclasses of the polling `ScanWatcher`. The watchdog methods `on_created` and
  `transform_to_sfilename` are gone.
- **Unchanged contract:** `analyze_data -> (data, results, aux)` already existed on
  `main`. New on `DiagnosticAnalyzer`:
  - a default `load_data` for `.png` / `.txt`;
  - `thread_safe = True`;
  - `check_ready()` and `live_payload()`.

  `display_data` and `write_analyzed_data` receive `aux=` only if their signature
  accepts it.

### Changed defaults and behaviour

- **`analyze_scan(parallel=True)`:** shots are loaded and analysed in a thread pool,
  in batches of 2 × workers, with the next batch submitted while the current one is
  handed out. At most two batches of results are held at a time, and an error stops
  the scan after those two batches.
  Display, `write_displayed` and the merge stay on the main thread in row order.
  `thread_safe = False` analyzers (`WavefrontAnalyzer`) raise unless you pass
  `parallel=False`. Custom analyzers with shared mutable state need checking.
- **`keep_unanalysed=True`** (`analyze_scan`, `merge_data_frame_to_sfile`):
  re-running on a filtered subset replaces only the analysed shots. Main set the other
  shots to NaN, in memory and in the sfile. Merges now raise on duplicate
  `(scan, Shotnumber)` keys.
- **`merge_data_frame_to_sfile`:**
  - holds a lock file around the read-merge-write;
  - raises on repeated column names;
  - keeps the sfile's column order (main moved overwritten columns to the end);
  - writes a `*_provenance.json` beside the summary when `provenance=` is passed
    (`analyze_scan` passes it; a direct call does not).
- **Summary file names** (`sfile_frame.summary_filename`): empty parts are dropped,
  so `Scan003_<diag>__Summary.txt` (main, empty label) and `..._None_...` become
  `Scan003_<diag>_Summary.txt`.
- **`analyze_scan` labels** (`sfile_frame.combined_label`): `analysis_label` and
  `extra_info_str` make one label. Result columns are
  `'<diag> <column> <analysis_label> <extra_info_str>'`, the same in `self.data` and
  the sfile, and the summary / controls file names carry both parts. On main the
  in-memory columns used only `extra_info_str` and the sfile only `analysis_label`.
  An `extra_info_str` equal to `analysis_label` is not repeated.
- **Per-bin lineouts** (`displayers/_lineout_binning.py`, `align='snap'` default):
  main stacked lineouts by index, so shots with shifted axes were averaged
  misaligned without a warning. They are now re-registered on a common lattice;
  off-lattice axes raise unless `align='interp'`.
- **`parse_from='auto'`:** controls files are detected as JSON or LabVIEW dumps. The
  old defaults were `'labview'` or `'python'`, depending on the method.
- **Incomplete sfile rows:** rows with no `scan` / `Shotnumber` are dropped at load,
  with a warning (`sfile_frame.drop_incomplete_rows`).
- **Magspec output names:** `MagSpecAllEAnalyzer(output_diagnostic='py-magspec',
  ebeam_diagnostic='py-ebeam')`, `MagSpecAllEReader(diagnostic='py-magspec',
  ebeam_diagnostic='py-ebeam')` and `EBeamProfileAnalyzer(output_diagnostic='py-ebeam')`.
  These were `'MagSpecAllE'` / `'CAM-TEA-EBeam_ProfileA'`. Outputs written under the
  old names, including MATLAB's e-beam outputs, need the argument passed explicitly.
- **`ImageAnalyzer`:** flat `analyzer_dict` keys raise a `FutureWarning`. Use
  `analyzer_dict['pipeline']`; `legacy_to_pipeline()` converts old dicts.
  `display_dict['origin']` is now configurable (default `'lower'`, as before).
- **Magspec galleries:** `MagSpecAllESampledShots` and
  `MagSpecAllERepresentativePerBin` default to `ncols=1` (was 4).
- **VIS/NIR stitch** (`analyzers/combined_vis_nir_spectra.py`):
  `scale_method='legacy'` reproduces main's scale factor, but the NIR part after
  the overlap now starts one sample later, so stitched spectra are not identical to
  main's.
- **`ImageAnalyzer` coordinates:** `DEFAULT_ORIGIN='centroid'` and
  `round_centroid=True` set the coordinate axes; the legacy lineout step keeps
  `centroid_method='center'`. Numeric parity of `x` / `y` with main was not
  checked.
- **`OpticalSpectrumAnalyzer`:** the width columns (`fwhm (nm)`, `width at ... (nm)`,
  `lambda_b/lambda_r ...`) had swapped edges, so values came out negative. They are
  now correct, per the README.

### Dependencies and packaging

- **`pyproject.toml` replaces `setup.py`:** version 0.0.3 becomes 0.1.0, and Python
  >= 3.10 is required.
- **Core dependencies:** `imageio` and `tqdm` added; `scikit-image` dropped (no
  `skimage` import remains). `PyGEECSPlotter/requirements.txt` was deleted.
- **New `[live]` extra:** `nptdms`, `PyQt6`, `pyzmq`. `watchdog` and `filelock` are no
  longer used.
- **`environment.yml`:** a 177-line pinned export becomes a minimal conda-forge file.
- **WaveKit:** the vendored SDK is removed. `WavefrontAnalyzer` loads `wavekit_py`
  from `PYGEECS_WAVEKIT_PATH`, which must be set (main's hardcoded shared-drive
  default is gone).
- **Private packages:**
  - magspec, e-beam profile and ICT analyzers need the private `pw_py_magspec`
    (`>= 0.3.0` for ICT);
  - SHWFS needs the private `pw_py_shwfs`.

  Numerics live in those packages; this repo has only the bridges.

## 4. New features by area

Paths are relative to `PyGEECSPlotter/`.

- **Core** (`scan_data_analyzers/scan_data_analysis.py`, `filters.py`, `sfile_frame.py`):
  - filter rules: `filter` (inclusive bounds, one-sided allowed), `filter_values`,
    `filter_rows`, `remove_filter`, `clear_filters`, `temporary_filter`,
    `filtered`, `filters` (printable summary), `filter_outliers`;
  - ranking and selection: `order_by`, `top`, `sorted_rows`, `shot`, `shot_files`;
  - bins: `bins`, `rows_in_bin`, `iter_bins`;
  - discovery: `find_columns`, `describe_columns`, `summary`;
  - `analyze_scan(max_workers=, column_prefix=)`;
  - `merge_data_frame_to_sfile(target_filename=)`, `display_scan(output_dir=)`;
  - `DataDirAnalyzer(analyzer=, diagnostic=)`.
- **Analyzers** (`analyzers/`):
  - `ImageAnalyzer` step pipeline and physical `imshow_extent`; `ScaledImageAnalyzer`
    (`image_analysis.py`);
  - `DataReader` (`data_reader.py`), `ShotCompareReader` (`shot_compare_analysis.py`),
    `AlignmentReader` (`alignment_analysis.py`);
  - `CameraEnergyAnalyzer` (`camera_energy_analysis.py`);
  - optical-spectra port (`spectrum_analysis.py`, `combined_vis_nir_spectra.py`);
  - `ControlsAnalyzer` (`column_math_analysis.py`).
- **Displayers** (`displayers/`; all importable from the package):
  - `ScalarVsParameter(fit=...)` and `ScanStatsTable` (`scalars/`);
  - optical-spectrum displayers, and `align=` / `overlay_y_values=` on lineout views
    (`lineouts/`);
  - `PeakWidthImages`; ranking and labelling options on `SampledImages`,
    `MeanImagePerBin` and `RepresentativeImagePerBin` (`images/`);
  - `ShotCompare`, `FocalScanDisplayer`, `FocusStatsDisplayer`, and the multi-scan
    overlays with `MultiScanDisplayer` / `display_scans()` (`hybrid/`,
    `multi_scan_displayer.py`);
  - `DayImages`, `DayScalars`, `ScanSheet` / `make_scan_sheet` (`day/day_trackers.py`);
  - TurboICT views and the magspec live GUI (`magspec/`).
- **Fitting** (`utils/fitting.py`): preset models in `FIT_MODELS` (gaussian,
  super-gaussian, lorentzian with an optional slope, boltzmann, extreme; with or
  without offset), polynomial fits, linear regression with a confidence band, and any
  callable. Every fit returns one flat result dict.
- **Online analysis** (`scan_data_analyzers/`, plus `displayers/live_gui*.py` and
  `utils/`):
  - `ScanWatcher` + `LiveJob` run on each finished scan (`live_analysis.py`);
  - `ScanClassifier`, `Tag`, `AveragedBackground` (`#bg`), `DisplayJob`,
    `PlaceholderJob`, and scan-info inheritance for `#aborted` / `#repeat` / `#cont`
    (`scan_classifier.py`);
  - `LiveShotWatcher` analyses shots during a scan, reading the `.tdms` through
    `utils/tdms_utils.py` (`live_shot_analysis.py`);
  - shot clocks from the master-control multicast (`live_trigger.py`) and from the
    Python scanner's 0MQ document stream (`live_docstream.py`);
  - end-of-scan work in a subprocess (`live_end.py`) and matplotlib live windows
    (`live_view.py`);
  - a PyQt6 live GUI in its own process (`displayers/live_gui.py`,
    `live_gui_window.py`, `utils/live_payload.py`);
  - `analysis_provenance()`, which records settings, code version / commit, host and
    time (`utils/provenance.py`).
- **Bridges** (numerics in private packages):
  - `analyzers/magspec/`: `MagSpecAllEAnalyzer`, `MagSpecAllEReader`,
    `EBeamProfileAnalyzer`, `MagSpecEBeamAnalyzer` (both in one pass, for live use),
    `TurboICTAnalyzer`;
  - `analyzers/shwfs/`: `SHWFSAnalyzer`, `SHWFSPairAnalyzer`.
- **Examples** (`Examples/`):
  - `scripts/01..12_*.py` with `# %%` cells, indexed in `Examples/README.md`;
  - `notebooks/`, generated from the scripts by `build_notebooks.py`;
  - `legacy/`, the old notebooks with outputs stripped.

  Each script sets `DATA_ROOT` at the top. In example 12, `TRIGGER` and `TRIGGER_ROOT`
  are placeholders (`<multicast-group>`, `<host>`, `<share>`) to fill in for each
  experiment.

## 5. Suggested review order

1. **`scan_data_analyzers/scan_data_analysis.py`** (1,708 lines) with `filters.py`
   (112) and `sfile_frame.py` (360). This is the core: `_iter_shots`,
   `_iter_shots_parallel`, `analyze_scan`, `_finish_analyze_scan` and
   `merge_data_frame_to_sfile`. Highest risk: thread safety, `keep_unanalysed`
   merges, and the file lock.
2. **`analyzers/diagnostic_analyzer.py`** (192) and
   **`multi_diagnostic_analyzer.py`** (188): the per-shot contract.
3. **`_legacy.py`**, **`utils/__init__.py`** and **`utils/general.py`**: the
   compatibility layer.
4. **`analyzers/image_analysis.py`** (613) with **`utils/analysis_2d_utils.py`** (890)
   and **`analysis_1d_utils.py`** (488).
5. **`displayers/scan_displayer.py`**, then one per family, e.g.
   `scalars/scalar_vs_parameter.py`, `lineouts/lineout_waterfall.py`,
   `images/image_grid.py`.
6. **Online analysis**, if you run it: `live_analysis.py` (479),
   `scan_classifier.py` (394), `live_shot_analysis.py` (1,238).

**Skim or skip:**

- moved unchanged (rename similarity 100%): `geecs_cmaps.py`, `pix_cmaps.py`,
  `binning.py`, `ni_imread.py`, `widgets.py`, `correlation_heatmap.py`;
- all `.ipynb` files;
- the deleted `dlls/` and `wavekit_py/`;
- thin magspec / ICT displayer subclasses;
- `live_gui_window.py` (Qt layout).

## 6. How it was tested

- **The repo has no automated test suite and no CI.** There is no `tests/`, no
  pytest / tox config, and no `.github/`.
- **Example scripts:** each was run on real scan data when its feature was written.
  On the final branch, examples 01, 03 and 09 were re-run on real scans with the
  sfiles guarded (unchanged). They keep results in memory
  (`write_columns_to_sfile=False`).
- **Static checks:** every module compiles and imports (97 submodules). The two that
  don't import are bridges that need private packages: `analyzers/magspec/turbo_ict_analysis.py`
  (needs `pw_py_magspec >= 0.3.0`) and `analyzers/shwfs/shwfs_analysis.py` (needs
  `pw_py_shwfs`). All 53 legacy import paths import.
- **Manual parity checks:** commit messages describe some, e.g. parallel vs serial
  output in `3b1edf2`. They are not in the repo.
- **Suggested for the reviewer:** run examples 01, 02 and 11 on a scan you know, with
  and without `parallel=False`.

## 7. Known gaps and follow-ups

- **Deprecations to remove in a later release:** the 53 `MOVED_MODULES` aliases, the
  `utils.general` re-exports, `ParallelScanDataAnalyzer` (added and already
  deprecated within this PR), the
  `DirectoryWatcherSFile*` / `SFileReanalyzer` aliases, and flat `ImageAnalyzer`
  keys.
- **Hardcoded `N:\` paths:** none in library code. The examples default
  `DATA_ROOT` to `N:\data`.
- **No regression tests:** the filter model, merge semantics and parallel path are
  the best candidates for a first `tests/` folder.
