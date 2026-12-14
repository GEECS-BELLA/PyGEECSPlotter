# PyGEECSPlotter

Scan analysis and plotting for GEECS / BELLA experimental data.

A GEECS scan is a table of per-shot scalars (the **sfile**, `analysis/sN.txt`)
plus per-shot diagnostic files (camera images, spectra, traces). PyGEECSPlotter
loads the sfile, filters and bins the shots, runs a diagnostic **analyzer** over
each shot, writes the resulting scalars back as new columns, and makes
scan-level figures with **displayers**.

## Install

```
pip install -e .              # from this directory
pip install -e .[live]        # + nptdms, for LiveShotWatcher (reads the scan's .tdms)
```

Optional extras, installed separately:

- **Magnetic spectrometer / e-beam profile** analyzers (`analyzers/magspec/`)
  need the private `pw_py_magspec` package (BellaCenter/PW-py-magspec).
- **`WavefrontAnalyzer`** needs the Imagine Optic WaveKit SDK (`wavekit_py`).
  Set the `PYGEECS_WAVEKIT_PATH` environment variable to the SDK's
  `wavekit_dlls` folder (there is no default location).

## Quick start

```python
from PyGEECSPlotter.scan_data_analyzers import ScanDataAnalyzer
from PyGEECSPlotter.analyzers import ImageAnalyzer
from PyGEECSPlotter.displayers import ScalarVsParameter, MeanImagePerBin, SampledImages

a = ImageAnalyzer(diagnostic='CAM-HPD-CCD', file_ext='.png', analyzer_dict={
    'dx': 4.43, 'dy': 4.43,
    'pipeline': [('subtract_bg', {}), ('roi', {'roi': [80, 485, 143, 461]}),
                 ('threshold', {'low': 16, 'units': 'counts'}), ('counts', {}),
                 ('second_moments', {'r_max': 100})],
})

scan = ScanDataAnalyzer(sfilename=r'<data root>\Y2024\01-Jan\24_0131\analysis\s23.txt')
scan.load_scan_data(analyzer=a)
scan.filter('HPD stage position', 200, 260)                # a named rule; data is untouched
scan.rebin('kmeans', n_bins=8)                              # or unique / rounding / quantile ...

bg = a.load_data(r'<data root>\...\analysis\Scan003CAM-HPD-CCD_averaged.png')
scan.analyze_scan(a, bg=bg, write_columns_to_sfile=False)  # True writes to the real sfile

scan.display_scan(ScalarVsParameter('CAM-HPD-CCD max_counts', fit='gaussian', fit_on='bins'), save=True)
scan.display_scan(MeanImagePerBin(a, bg=bg), save=True)
scan.display_scan(SampledImages(a, n_samples=12))
```

`write_columns_to_sfile=True` changes shared experimental data. Leave it off
while exploring.

More worked examples (camera images, lineouts, FROG, spectra, multi-diagnostic
and multi-scan views, batch runs, magspec) are in [Examples/](Examples/README.md),
as scripts and notebooks.

## How it fits together

```
ScanDataAnalyzer  ──loads──▶ sfile (DataFrame), filters (mask), bins
      │
      ├─ analyze_scan(analyzer) ──▶ per shot: load_data → analyze_data → (data, results, aux)
      │                              results → new sfile columns
      └─ display_scan(displayer) ──▶ scan-level figure, re-running the analyzer as needed
```

Every analyzer implements the same per-shot contract:

```python
load_data(filename) -> data
analyze_data(data, bg=None, context=None) -> (data, results, aux)   # always a 3-tuple
display_data(data, return_dict=None, title=None, fig=None, ax=None) -> (fig, ax)
write_analyzed_data(data, analysis_dir, scan, shot_num, context=None)
```

`results` is a flat dict of scalars, merged into the sfile. The shape of `aux`
(or of `data`) decides which displayers apply: a 2-D array → image displayers,
`{'x': coords, 'x_lo': values, ...}` → lineout displayers, a dict of
DataFrames → trace displayers.

## Online analysis during a run

`ScanWatcher` runs a list of jobs on each scan as it finishes, i.e. when its
sfile appears. Each job is analysis, then the results merged into the sfile,
then the displayers. Figures go to `<day>/analysis/ScanNNN/online/<diagnostic>/`.

```python
from PyGEECSPlotter.scan_data_analyzers import ScanWatcher, LiveJob

watcher = ScanWatcher(experiment_dir=r'N:\data', jobs=[
    column_math_analyzer,                                   # a bare analyzer is fine
    LiveJob(camera_analyzer, displayers=[ScalarVsParameter('CAM-X max_counts'),
                                         SampledImages(camera_analyzer, n_samples=6)]),
])
watcher.start()          # Ctrl+C to stop; watcher.reanalyze([3, 4]) for past scans
```

Summaries are written as `analysis/ScanNNN/Scan003_<diag>_online_Summary.txt`, with a
`..._provenance.json` beside each: analyzer settings, code version and git commit,
scan tags and config file. Offline `analyze_scan(write_columns_to_sfile=True)` writes one too.

**Scan tags.** Hashtags in a scan's info text (`ScanInfoScanNNN.ini`, e.g.
`focus scan #focus #bg`) can add or change jobs for that scan. An experiment
keeps its tags in a Python config that builds a `ScanClassifier`:

```python
from PyGEECSPlotter.scan_data_analyzers import (ScanClassifier, Tag, LiveJob, DisplayJob,
                                                AveragedBackground)
from PyGEECSPlotter.displayers import FocalScanDisplayer, DayImages, DayScalars, ScanSheet

classifier = ScanClassifier(
    jobs=[LiveJob(camera, displayers=[...])],             # every scan
    tags=[Tag('focus', jobs=[DisplayJob([FocalScanDisplayer(camera, 'CAM-X max_counts')])]),
          Tag('bg', jobs=[AveragedBackground([('CAM-X', '.png')])], replace_default=True)],
    day=[DayImages(camera, select='max', column='CAM-X max_counts'),
         DayScalars(['CAM-X x0', 'CAM-X y0']), ScanSheet()],
)
ScanWatcher(experiment_dir=r'N:\data', classifier=classifier).start()
```

- **Tag jobs:** each `Tag` brings extra jobs. It can also change the default jobs
  for that scan with `modify=` (see `tweak_job`), or replace them entirely with
  `replace_default=True`.
- **Unknown tags** are reported in the log, which catches typos.
- **Repeated scans:** `#aborted` on a new scan gives it the previous scan's start info, and
  `#repeat` / `#cont` give the previous scan's text plus the new text. The new scan's
  `ScanInfoScanNNN.ini` is rewritten with the full text (original kept as `.ini.orig`), so
  its tags, scan sheet row and provenance follow. Change the markers with
  `ScanClassifier(inherit=...)`.
- **`AveragedBackground`** writes `analysis/ScanNNN<diag>_averaged.png`. Later scans
  that use `use_bg` pick it up, and an existing file is never overwritten.
- **Day trackers** update `analysis/today/` after every scan:
  - `<diag>_today.png`: one chosen shot per scan;
  - per-scan mean ± std of chosen columns;
  - `scan_sheet.tsv`.

`LiveShotWatcher` analyses one analyzer's shots *while the scan runs*:

- **Shot data:** each shot is analysed once its diagnostic file(s) and its row in
  `scans/ScanNNN/ScanNNN.tdms` are complete, and the results are appended to
  `analysis/ScanNNN/online/<name>_live.txt`.
- **End of scan:** any shot whose context never arrived in time is analysed with
  the sfile. The results are then merged into the sfile and the displayers run.

```python
from PyGEECSPlotter.scan_data_analyzers import LiveShotWatcher

LiveShotWatcher(experiment_dir=r'N:\data', job=LiveJob(analyzer, displayers=[...]),
                required_columns=['CAM-X FW setting']).start()
```

See `Examples/scripts/12_online_analysis.py`.

## Package layout

```
PyGEECSPlotter/
  scan_data_analyzers/   ScanDataAnalyzer (parallel analyze_scan), DataDirAnalyzer,
                         live_analysis (ScanWatcher), live_shot_analysis
                         (LiveShotWatcher), binning
  analyzers/             per-shot analyzers and readers (below)
    magspec/             MagSpecAllEAnalyzer / Reader, EBeamProfileAnalyzer (need pw_py_magspec)
  displayers/            scan-level figures (below)
    scalars/ lineouts/ images/ hybrid/ magspec/
  utils/
    analysis_2d_utils    image maths: ROI, threshold, centroids, moments, encircled energy, lineouts
    analysis_1d_utils    lineout / trace / spectrum maths: widths, centroids, resampling, spectral edges
    fitting              curve fits (presets, polynomial, linear regression, custom)
    navigation_utils     GEECS directory layout: top dirs, sfiles, scan / analysis dirs
    io_utils             controls JSON, lineout text files, scaled 16-bit PNGs
    ecs_live_dumps       ECS live dump files
    sfile_utils          masterlog helpers
    ni_imread            12-bit / IMAQ PNG reader
    ni_calibration       NI Vision perspective-calibration reader
    plotting, geecs_cmaps, pix_cmaps, widgets
```

### Analyzers

| Module | Class | What it does |
|---|---|---|
| `diagnostic_analyzer` | `DiagnosticAnalyzer` | Base class: the per-shot contract |
| `multi_diagnostic_analyzer` | `MultiDiagnosticAnalyzer` | Base for analyzers needing several diagnostics per shot |
| `data_reader` | `DataReader` | Load only (`.png`, `.txt`), no analysis |
| `image_analysis` | `ImageAnalyzer`, `ScaledImageAnalyzer` | Configurable image pipeline (bg, perspective correction, ROI, threshold, filters, centroids, moments, lineouts, fits, fluence) |
| `column_math_analysis` | `ColumnMathAnalyzer` | New sfile columns from existing ones |
| `shot_compare_analysis` | `ShotCompareReader` | Several analyzers on the same shot |
| `spectrum_analysis` | `OpticalSpectrumAnalyzer` | 1-D optical spectra |
| `combined_vis_nir_spectra` | `CombinedVisNIRSpectrum` | VIS + NIR spectrometers stitched |
| `frog_analysis` | `FrogAnalyzer` | FROG-retrieved temporal / spectral traces |
| `wavefront_analysis` | `WavefrontAnalyzer` | HASO / Phasics wavefronts (WaveKit) |
| `camera_energy_analysis` | `CameraEnergyAnalyzer` | Camera energy, corrected for spectral response |
| `alignment_analysis` | `AlignmentReader` | Raw frames of alignment cameras + ECS targets |
| `magspec/*` | `MagSpecAllEAnalyzer`, `MagSpecAllEReader`, `EBeamProfileAnalyzer` | Magnetic spectrometer allE, e-beam profile |

The first six are the generic framework; the rest are diagnostic-specific.
For slow analyzers, save outputs once (`write_analyzed=True`) and point
displayers at a reader (a `DataReader` subclass, e.g. `MagSpecAllEReader`).

### Displayers

All importable from `PyGEECSPlotter.displayers`.

| Folder | Displayers |
|---|---|
| `scalars/` | `ScalarVsParameter` (with fits), `CorrelationHeatmap`, `ScanStatsTable` |
| `lineouts/` | `LineoutWaterfall`, `LineoutMeanPerBin`, `LineoutMeanWaterfall`, `TraceWaterfall`, `TraceMeanPerBin`, `TraceMeanWaterfall`, `OpticalSpectrum{Waterfall,MeanPerBin,MeanWaterfall}` |
| `images/` | `MeanImagePerBin`, `SampledImages`, `RepresentativeImagePerBin`, `PeakWidthImages` (bases: `ImageGridDisplayer`, `ShotSelectionGrid`) |
| `hybrid/` | `ShotCompare`, `MultiDiagnosticAlignment`, `FocalScanDisplayer`, `MultiScanScalarVsParameter`, `MultiScanLineoutMean` |
| `magspec/` | `MagSpecAllEWaterfall`, `MagSpecAllESpectrumPerBin`, `MagSpecAllESpectrumMeanWaterfall`, `MagSpecAllESampledShots`, `MagSpecAllERepresentativePerBin` |

Single-scan displayers run with `scan.display_scan(d, save=True)`; multi-scan
ones with `display_scans(d, [scan_a, scan_b], save=True)`.

## Data layout

```
<root>/Y2026/05-May/26_0514/
  ├── analysis/
  │   ├── sN.txt                       # sfile
  │   ├── ScanNNN/<diag>_analyzed/     # analyzer outputs
  │   └── ScanNNN_<diag>_averaged.png  # backgrounds
  └── scans/ScanNNN/
      ├── <diagnostic>/ScanNNN_<diagnostic>_SSS.png
      ├── ScanDataScanNNN.txt
      └── ScanInfoScanNNN.ini
```

Data roots are always passed in as parameters; nothing in the library assumes
a drive letter.

## Adding an analyzer or displayer

- **Analyzer**: subclass `ImageAnalyzer` for 2-D images (or add a pipeline step:
  a `_step_<name>` method plus an entry in `STEPS`), `DataReader` for
  load-only views, `MultiDiagnosticAnalyzer` when one shot needs several
  diagnostics, else `DiagnosticAnalyzer`. Return `(data, results, aux)`, and
  choose `aux`'s shape so an existing displayer family fits. Put reusable
  maths in `utils/analysis_1d_utils.py` / `analysis_2d_utils.py`.
- **Displayer**: subclass the family member closest to what you need (e.g.
  `LineoutWaterfall`, `ShotSelectionGrid`) in the matching `displayers/`
  folder, then import it and add it to `__all__` in `displayers/__init__.py`.

Using Claude Code? `claude/` has skills for using and developing this
library; see `claude/README.md`.

## Upgrading from 0.0.x

Modules moved into subpackages in 0.1.0. The old flat import paths
(`PyGEECSPlotter.scan_data_analysis`, `PyGEECSPlotter.image_analysis`,
`PyGEECSPlotter.displayers.optical_spectrum`, `from PyGEECSPlotter.utils import
get_lineout_width`, ...) still work but emit a `DeprecationWarning` naming the
new location; `PyGEECSPlotter/_legacy.py` has the full map. Analyzer static
methods (`ImageAnalyzer.centroid`, ...) are kept as aliases of the functions in
`utils/`.

One behaviour change: `OpticalSpectrumAnalyzer`'s spectral width columns
(`fwhm (nm)`, `width at ... (nm)`, `lambda_b/lambda_r ...`) had their edges
swapped, so widths were negative; they are now correct.
