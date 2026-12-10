# Displayer families

Three families of `ScanDisplayer` subclasses exist, one per per-shot output
shape. When adding a displayer, first identify which family your analyzer's
output matches — don't write a fourth parallel implementation.

| Family | Analyzer output shape | Waterfall (all shots) | Per-bin grid | Per-bin-mean waterfall |
|---|---|---|---|---|
| Image-grid | `data` = 2D array | — (`ShotSelectionGrid` picks one real shot instead) | `MeanImagePerBin`, `RepresentativeImagePerBin` | — |
| Trace | `data` = `{name: DataFrame}` | `TraceWaterfall` | `TraceMeanPerBin` | `TraceMeanWaterfall` |
| Lineout | `aux` = `{axis: coord, f'{axis}_lo': lineout}` | `LineoutWaterfall` (+ `MagSpecAllEWaterfall`) | `LineoutMeanPerBin` (+ `MagSpecAllESpectrumPerBin`) | `LineoutMeanWaterfall` (+ `MagSpecAllESpectrumMeanWaterfall`) |

**Diagnostic-specific displayers** should subclass the family member and
only add labels/scales, not re-implement collection. `MagSpecAllEWaterfall`
is the example: a `LineoutWaterfall` on `axis='p'` with physical labels, a
log colour scale and zero bins shown as the lowest colour rather than
masked white. For image grids, `displayers/magspec/magspec_alle_gallery.py` shows the
pattern: a mixin overriding `_collect_panels` (to keep each shot's axes
from `aux`) and `_render_panel` (physical-units `pcolormesh`, one shared
colour scale), combined with `SampledImages` / `RepresentativeImagePerBin`
so their shot-selection logic is reused unchanged.

**Slow analyzers**: every displayer re-runs `analyze_data` per shot. If the
analyzer saves its outputs, point displayers at a reader analyzer instead
(a `DataReader` subclass such as `MagSpecAllEReader`; pattern in `multi-diagnostic.md`) — the displayers
need no changes.

## Image-grid family

```
ImageGridDisplayer(ScanDisplayer)          # displayers/images/image_grid.py — layout, render loop,
│                                          #   use_analyzer_display vs imshow,
│                                          #   suppress_labels (default True),
│                                          #   blank panels, suptitle
├── MeanImagePerBin                        # pixel-wise mean per bin
└── ShotSelectionGrid                      # one real shot per panel, loaded via
    │                                      #   _iter_shots(rows=...)
    ├── SampledImages                      # N evenly spaced shots across the scan
    └── RepresentativeImagePerBin          # one shot per bin; mode='first'|'last'|
                                           #   'max'|'min' (max/min need `parameter`)
```

To add one:
- Pick specific real shots → subclass `ShotSelectionGrid` and implement
  `_select_rows(scan) -> [(label, positional_index_into_active_data), ...]`.
- Compute panel content yourself → subclass `ImageGridDisplayer` and implement
  `_collect_panels(scan) -> [(label, data, return_dict), ...]`.

## Trace and lineout families: shared binning helpers

Per-bin averaging lives in a private module imported by both the grid and the
mean-waterfall displayer, so it exists exactly once:

- `_trace_binning.py` → `mean_traces_per_bin`, `bin_labels` — used by
  `TraceMeanPerBin` and `TraceMeanWaterfall`.
- `_lineout_binning.py` → `mean_lineouts_per_bin` — used by
  `LineoutMeanPerBin` and `LineoutMeanWaterfall`; reuses
  `_trace_binning.bin_labels` rather than duplicating it.

Both loop over the scan's bins and pass each bin's rows to `_iter_shots`:

```python
bins = scan.bins() if bins is None else np.asarray(list(bins))
per_bin = [_mean_over_active(scan, analyzer, bg, rows=rows) for _, rows in scan.iter_bins(bins)]
```

This is deliberately *not* `scan.aggregate_per_bin`, which calls
`np.asarray()` on per-shot data and chokes on a dict of DataFrames or a flat
aux dict. Any new per-bin aggregation over non-array output should use
`scan.iter_bins()` the same way rather than bending `aggregate_per_bin` to fit.
Never filter on `temp Bin number` and restore by hand.

## Waterfalls raise on shape mismatch — by design

`TraceWaterfall` and `LineoutWaterfall` need every shot on the *same* x-axis
(same `Time [fs]` / `Wavelength [nm]` samples, or same lineout coordinate) so
shots can be `np.vstack`ed. They raise a `ValueError` naming the offending
shot rather than padding or truncating. Known causes:

- **Trace family**: the analyzer isn't resampling onto a common grid. Give it
  one (e.g. `FrogAnalyzer`'s `t_grid` / `wl_grid` in `analyzer_dict`).
- **Lineout family**: `auto_roi=True` on an `ImageAnalyzer` moves the ROI,
  and so the lineout coordinate, per shot. Use `auto_roi=False` for
  `LineoutWaterfall` / `LineoutMeanWaterfall`. `LineoutMeanPerBin`'s overlay
  needs the same within each bin, though different bins may differ.

Don't "fix" this in the displayer. The error tells the user their analyzer
config is wrong for this view — surface it.

## Per-panel overlays (`LineoutMeanPerBin`, `TraceMeanPerBin(overlay=True)`)

To show several named series per panel (e.g. `x` and `y` lineouts), take a
`list[str]` parameter (`axes=['x', 'y']`), not a `component='both'` sentinel,
which doesn't generalise to arbitrary subsets. Assign each series a fixed
style up front (see `_AXIS_STYLE` in `displayers/lineouts/lineout_mean_per_bin.py`) so colours
match across panels, and add a legend only when a panel has more than one
series.

## Scalar, single-shot and multi-scan displayers

Not tied to an analyzer output shape, so outside the three families:

- **Fits** (`ScalarVsParameter(fit=...)`, `MultiScanScalarVsParameter`):
  models, `poly_fit`, `linear_regression`, `run_fit`, `draw_fit` and
  `fit_export` live in `PyGEECSPlotter/utils/fitting.py`. Every fit returns the
  same result dict and fails soft (`success=False`, NaN params) rather
  than raising. Add a preset to `FIT_MODELS` with a data-driven p0 guess
  taking `dip=` (peak shapes try both), not inside a displayer.
- **Tables** (`ScanStatsTable`, the `ShotCompare` stats panel): draw with
  `scan_stats_table.draw_table` — `fit_axes=False` sizes the figure to the
  table, `fit_axes=True` keeps it inside a shared-figure panel.
- **Single shot, several diagnostics**: the alignment pattern — a
  `MultiDiagnosticAnalyzer` reader (`ShotCompareReader` runs one analyzer
  per diagnostic; `AlignmentReader` reads raw frames) plus a displayer
  picking shots with `_shot_selection.select_position(s)`. A displayer
  that makes one figure per shot keeps `self.figures` and overrides
  `save` (see `ShotCompare`), so `display_scan(save=True)` saves them all.
  Extra scan-level panels go through `extra_panels`; a `ScalarVsParameter`
  is drawn with its own `display(scan, fig, ax)`, then the shot overlaid.
- **Multi-scan**: subclass `MultiScanDisplayer` (`display(scans)`, run with
  `display_scans(displayer, scans, save=True)`, not `scan.display_scan`).
  It owns `output_dir` (default first scan's analysis dir; never a
  hardcoded path), `Scans023-024_` stems and `scan_label` legends
  (`label_by='scan' | (stat, col) | list | callable`). Reuse the
  single-scan helpers per scan (`mean_lineouts_per_bin`,
  `mean_lineouts_over_active`, `compute_bin_summary`).

## Grid label conventions

Panel grids take `suppress_labels=True` by default and call
`ScanDisplayer._hide_ticks(a)` (axis labels, tick labels and tick marks
off); `suppress_labels=False` keeps them. `TraceMeanPerBin` and the
multi-scan lineout grid keep their ticks (physical axes worth reading).

## Registering a new displayer

1. Put it in its own module in the matching folder under
   `PyGEECSPlotter/displayers/`: `scalars/` (sfile columns), `lineouts/`
   (lineout / trace / spectrum output), `images/` (2-D output), `hybrid/`
   (several diagnostics or several scans), `magspec/`. Bases and shared
   helpers (`scan_displayer`, `multi_scan_displayer`, `_*_binning`,
   `_shot_selection`) stay at the top level.
2. Import it and add it to `__all__` in `displayers/__init__.py`.
3. Add it to the family description in that module's docstring.
4. Set `self.name` as `{diagnostic}_{detail}_{family-suffix}` (it drives the
   output filename via `_output_stem`). Copy the exact form from a sibling in
   the same family.
