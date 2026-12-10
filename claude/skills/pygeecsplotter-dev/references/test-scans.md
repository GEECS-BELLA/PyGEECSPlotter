# Known-good test scans

Real scans to verify changes against. Fill in this table with scans from
your own data (keep a small, fast scan, about 20–100 shots, for each row).
Use the one matching the family you touched; if none fits, ask the user.

Never write to these sfiles: use `write_columns_to_sfile=False`, and guard
them with `scripts/verify.py run --sfile ...`.

| Family / feature | sfile | Diagnostic | Notes |
|---|---|---|---|
| Image grid, plain `ImageAnalyzer`; scalar fits, stats table | | | e.g. a focal scan with a clear peak in `max_counts` |
| Lineout family (fixed ROI) | | | pipeline with `roi`, not `auto_roi` |
| Single-shot compare | | | two or more cameras on the same shots |
| Multi-scan | | | two scans of the same diagnostic |
| Trace family (FROG) | | | |
| Multi-diagnostic (e.g. VIS + NIR spectra) | | | |
| Multi-diagnostic (magspec allE) | | | needs `pw_py_magspec`; thin big scans (every 10th shot) |
| "No scan" (all `Bin # = 1`) | | | |
| Scan with missing / bad shots | | | exercises failure counting |
