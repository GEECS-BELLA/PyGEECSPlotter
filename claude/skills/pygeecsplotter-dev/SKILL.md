---
name: pygeecsplotter-dev
description: Use when adding or substantially changing PyGEECSPlotter, the BELLA laser-plasma accelerator scan-analysis library — a new or modified per-shot analyzer (DiagnosticAnalyzer, ImageAnalyzer, FrogAnalyzer, OpticalSpectrumAnalyzer, MultiDiagnosticAnalyzer), a ScanDisplayer (waterfall, per-bin mean, image grid, lineout or trace views, scalar fits / stats tables, single-shot multi-diagnostic or multi-scan comparisons), the fitting module, the magnetic spectrometer (magspec allE) port, online analysis (ScanWatcher / LiveShotWatcher, LiveJob, ScanClassifier scan tags, day trackers, provenance records), or core code in scan_data_analyzers/scan_data_analysis.py (binning, masks, _iter_shots, sfile handling, navigation). Not needed for small local edits (typos, a parameter, a docstring); those only need the rules and the static check below.
---

# PyGEECSPlotter development

This skill gives the rules, the architecture, the patterns new code should
follow, and how to verify a change. Local setup (Python interpreter, scratch
folder, data root) is in your own `CLAUDE.md`; ask if it isn't given.

## Rules

- No keyword-only `*` markers in function signatures, anywhere.
- Never write to a real sfile while testing: `write_columns_to_sfile=False`.
  Writing results back changes shared experimental data.
- Never hardcode data paths (e.g. a data drive) in library code; take them
  as parameters.
- Scratch and test scripts go outside the repo and are never committed.
- Per-shot analyzers return `(data, results, aux)` from `analyze_data`.
- Never print arrays or DataFrames; print shapes, summaries and counts.
- Don't commit, push or open a PR unless the user asks.

## Before writing code

Read only the reference that matches the task, not all of them:

- `references/architecture.md` — data layout, analyzer contract, class
  hierarchy, recipes, gotchas. Read for any new analyzer or core change.
- `references/displayer-families.md` — before writing or changing a
  `ScanDisplayer`. Pick the family matching the analyzer's per-shot output
  shape instead of inventing a new pattern. Also covers fits
  (`utils/fitting.py`), tables, `ShotCompare` and `MultiScanDisplayer`.
- `references/multi-diagnostic.md` — before writing or changing a
  `MultiDiagnosticAnalyzer`, or an analyzer slow enough that re-running it
  for every scan-level view hurts (the save-once / reader pattern).
- `references/perspective-correction.md` — before touching
  `perspective_correct`, `utils/ni_calibration.py` or the perspective /
  distortion maths. Covers the reverse-engineered NI calibration format,
  what isn't decoded, conventions and validation results.
- `references/magspec.md` — before touching the magnetic spectrometer, e-beam
  or ICT bridges. The numerics (and their MATLAB-parity rules) are in the
  private `pw_py_magspec` package, not here.

## Verification (tiered — keep output small)

**Tier 1, every change (cheap):** static checks — byte-compile, import test,
and conventions (keyword-only `*` markers, `analyze_data` not returning a
3-tuple):

`<python> scripts/verify.py check <changed .py files>`

**Tier 2, only when the change alters analyzer or displayer output, or when
the user asks to verify:** run against **real scan data**, not synthetic
arrays. Pick a scan from `references/test-scans.md` matching the family you
touched; ask the user only if none fits.

`<python> scripts/verify.py run --sfile <sfile> --png-dir <dir> -- <python> <test_script.py>`

This runs headless with tqdm disabled, guards the sfile (fails if its mtime
changes), writes the full log to a file, and prints only the exit code, the
last ~15 log lines, a PNG count and one downscaled preview.

Rules for Tier 2:

- Keep test scripts quiet: print shapes, counts and short summaries, never
  arrays or DataFrames. Thin big scans (e.g. every 10th shot) for tests.
- Look at the **one** preview that `verify.py` prints, using the Read tool.
  Only open further images (full-size or other outputs) if that preview looks
  wrong, or the user asks. A visual check catches bugs that "no exception"
  misses (a missing `last_export`, a doubled diagnostic name in a title), but
  one image is normally enough.
- If the change touches a different family or several displayers, run
  `--previews 2` (first and last) rather than viewing every output.
- On batch runs over real data, report failure counts rather than asserting
  zero failures. Some shots legitimately fail (missing files, saturation).
- Edit and re-run one scratch script in your scratch folder instead of
  creating numbered new ones.

## Git workflow

One feature per branch off `origin/main`, PR back against it (unless your
`CLAUDE.md` names a different branch to work from).
Don't commit, push or open a PR unless the user asks; building and verifying
code does not mean they want it committed. Never touch the user's own
checkout's uncommitted work: if needed, work in a separate `git worktree`.