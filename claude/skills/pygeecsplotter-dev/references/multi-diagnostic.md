# Multi-diagnostic analyzers

Use `MultiDiagnosticAnalyzer` (`analyzers/multi_diagnostic_analyzer.py`) when one
shot's analysis needs several diagnostics at once. Two worked examples:

| Example | Inputs | Output |
|---|---|---|
| `CombinedVisNIRSpectrum` (`analyzers/combined_vis_nir_spectra.py`) | 2 spectrometers | stitched spectrum |
| `MagSpecAllEAnalyzer` (`analyzers/magspec/magspec_alle_analysis.py`) | 10 magspec cameras | allE image + scalars; see `magspec.md` |
| `AlignmentReader` (`analyzers/alignment_analysis.py`) | N alignment cameras | raw frames + ECS targets; no computation |

## Construction

Pass the sub-analyzers as a list; each one's `diagnostic` / `file_ext`
declares its input, and `inputs` is derived from them:

```python
super().__init__(sub_analyzers=[DataReader(diagnostic=d, file_ext='.png') for d in cams],
                 output_diagnostic='my-combo', ...)
```

A dict `{diagnostic: analyzer}` also works. Pass `inputs` explicitly only
when it must differ from the sub-analyzers' own `diagnostic` / `file_ext`.
For inputs that only need loading, use `DataReader` (`.png` via
`ni_imread`, `.txt` via tab-separated `read_csv`) rather than a one-off
loader subclass; subclass it only for special formats (e.g.
`_MagSpecCamera`'s 12-bit decode).

## How the framework drives it

- `self.inputs = [(diagnostic, file_ext), ...]` declares the files per
  shot (derived from `sub_analyzers`, see above). `self.sub_analyzers =
  {diagnostic: DiagnosticAnalyzer}` supplies each input's `load_data`.
- `register_with_scan` calls `scan.add_file_list_to_scan_data(name, ext, ...)`
  once per input. That adds `'<name> file_list'` / `'<name> file_exists'`.
- `_iter_shots` detects the multi case and builds
  `paths = {name: context['<name> file_list']}`. It then calls
  `load_data(paths)`, which returns `{name: data}`, and passes that to
  `analyze_data(data, bg, context)`.
- **`bg`** is either `None` or a dict `{name: spec}`. Each spec is resolved
  per row by `_resolve_bg_for_multi`, and can be a path, an array, a callable
  `bg(context)` or an object with `.get(context)`. Use `self._bg_for(bg, name)`
  to pull out one input's background. If the analyzer has sensible defaults
  (e.g. averaged backgrounds on disk), fall back to them when `bg is None`.
- `diagnostic` is `None` on a multi analyzer. Set `output_diagnostic`: it
  prefixes the sfile columns and names the output folder
  `analysis/ScanNNN/<output_diagnostic>/`.

## Lessons from building one

- **Missing inputs.** The default `remove_missing_files=True` masks a shot
  if *any* input is missing. When the analysis tolerates a missing input,
  override `register_with_scan` to default to `False`, and handle `None`
  entries in `analyze_data`. If *every* input is missing, return
  `(None, {}, {})`.
- **Per-shot `aux` reaches display and write as an argument.** If an
  analyzer's `display_data` or `write_analyzed_data` has an `aux`
  parameter, `analyze_scan` passes that shot's `aux` (`_aux_kwarg` in
  `scan_data_analyzers/scan_data_analysis.py` checks the signature, so older analyzers without
  it are unaffected). **Never cache per-shot state on the analyzer
  instance** (the old `self._last_aux` workaround): it pairs the wrong shot's
  data with a figure once shots run in parallel. Shared, read-only state
  loaded once (e.g. default backgrounds) is fine, guarded by a
  `threading.Lock`, as in `MagSpecAllEAnalyzer.default_background`.
- `analyze_scan(write_displayed=True)` without `display_data=True` now
  warns: the saved figure is the one `display_data` draws.
- **Scalars.** Keep `results` flat and numeric. `_rename_add_columns` drops
  non-numeric values and prefixes the rest with `output_diagnostic` (plus
  `analysis_label` when one is given, e.g. `'py-magspec charge_pC py_test_v1'`).
  Prefix per-input scalars yourself (`'camA_pC'`, `'vis peak wl (nm)'`).
- **Heavy setup belongs in `__init__`.** Load calibration files once there,
  from paths passed in as parameters (never hardcoded). `analyze_data` is
  called once per shot.
- **Displayer-friendly `aux`.** If per-shot axes vary (e.g. they depend on
  an sfile value), also put the result on a *fixed* grid using existing
  family keys. For example, the lineout family's `{'p': grid, 'p_lo':
  values}` lets the existing waterfall and per-bin displayers work
  unchanged.
- `analyze_scan`'s per-shot display title uses
  `context['<diagnostic> file_list']`, which is empty for multi analyzers.

## Slow analyzers: save once, read back

A multi analyzer is often slow (the magspec, for example). Every
scan-level displayer re-runs `analyze_data` over every shot through
`_iter_shots`. Avoid repeating that work:

1. Implement `write_analyzed_data` to save everything a view needs per shot,
   using `get_analysed_shot_save_path(analysis_dir, output_diagnostic, scan,
   shot, ext, append_info)`.
2. Write a small **reader** — a `DataReader` subclass (`analyzers/data_reader.py`) —
   whose `diagnostic` is that `output_diagnostic`. If the saved files are
   plain camera PNGs or tab-separated `.txt`, `DataReader` itself may be
   enough. `add_file_list_to_scan_data` already falls back from
   `scans/ScanNNN/<diag>/` to `analysis/ScanNNN/<diag>/`, so the saved files
   are found with no new plumbing. Shots without saved outputs are masked.
3. Give the reader a `load=` mode that reads only the files a view needs,
   returning the same `data` / `aux` shapes as the full analyzer. That way
   every existing displayer works on it unchanged. It returns no `results`:
   the scalars are already sfile columns.

`MagSpecAllEReader` (`analyzers/magspec/magspec_alle_reader.py`) is the reference
implementation (`load='image' | 'spec' | 'div' | 'all'`); reading the saved
files is many times faster than re-analysing. Rank-by-scalar displayers (e.g.
`RepresentativeImagePerBin(mode='max', parameter=...)`) then read only the
chosen shots' files.
