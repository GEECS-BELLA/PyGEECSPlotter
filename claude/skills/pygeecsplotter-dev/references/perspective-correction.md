# Perspective correction and NI Vision calibrations

Read this before changing `utils/ni_calibration.py`, the perspective
functions in `utils/analysis_2d_utils.py` (`fit_homography`,
`apply_homography`, `fit_distortion`, `distortion_offset`, `perspective_map`,
`remap_image`, `perspective_correct`) or `ImageAnalyzer._step_perspective_correct`.

## Contents
1. What the calibration files are
2. File format (reverse-engineered)
3. How the format was confirmed, and what is not decoded
4. The correction: maths and conventions
5. The pipeline step
6. Validation results
7. Comparison with the old NI Vision correction, and recommended settings
8. Known problem files
9. Re-deriving or debugging the format

## 1. What the calibration files are

The calibrations are made by hand in NI Vision Assistant and saved as PNGs
in `Calibrations\Perspective Camera Calibrations` on the data drive (with
subfolders, e.g. `H20Jet2026\20260814\`). Each PNG is the camera's image of
the target, with the calibration stored in extra PNG chunks. The `.vascr`
files next to them are Vision Assistant scripts that only reference a PNG's
path; they are not read.

Two kinds, both reduced to matching pixel / real-world point pairs plus a
unit:

- **User points** (type 1): N hand-picked reference points, usually the 4
  corners of a card of known size (e.g. F3M7: a 12 x 6 inch card).
- **Grid** (type 2): a printed uniform dot grid. Vision Assistant detects
  the dots; the file keeps every dot's centroid and its grid position.

As of 2026-12, the folder has 59 PNGs: 38 user points, 20 grid and 1 with
no calibration. Nothing in the library matches a calibration file to a
camera; the user passes the path.

The date in a file name is when the calibration was taken. A camera is
usually calibrated once in its lifetime, so a calibration applies to every
scan after its date until the camera is moved or its ROI changes, not only
to scans from around that date. A quick check that one still applies: the
camera's current frame size equals the calibration image's `image_shape`
(e.g. CAM-1BL-M1 frames in 2026-12 are 304 x 484, matching the 2025-09-17
calibration, not the 309 x 406 grid one from 2023-04-07).

A good end-to-end check is CAM-1BL-CompInput (`CAM-1BL-CompInput.png`, a
400 x 300 mm mirror): after correction the mirror's edges should be
straight and axis-aligned. On 2026-12-11 Scan 024 (mean of 41 frames,
pixel_size 0.5 mm, extent [-40, 440, -40, 340]) the clean edges were
straight to 0.08-0.26 mm RMS over 190-275 mm, so no measurable lens
distortion. Tilts were bottom +0.18 deg (1.50 deg raw), top +0.21 / +0.34
deg and right -0.56 deg. The leftover tilt equals the raw edge angle minus
the raw angle of the matching calibration-quad side (right: 0.36 - 0.93 =
-0.57 deg; bottom: 1.50 - 1.29 = +0.21 deg), so it comes from where the four
points were clicked (a few px), not from the correction. The left edge is
too faint to measure.

## 2. File format (reverse-engineered)

NI does not document this format. Everything below was inferred from the
files in the folder; see section 3 for how far it was checked.

PNG chunks seen in every file: `IHDR`, `sBIT`, `bKGD`, usually `pHYs` and
`unIt`, `niEi`, a `zTXt` "Version", and `tEXt` chunks whose keys are
`NI Image Type`, `@NI Vision Calibration Extra Information@`,
`@NI Vision Calibration Parameters@`, `@NI Vision Calibration Version@`
(value `2016`), `NI_ImageCompatibility` and `NI_STRING_ENCODING`. A tEXt
chunk is `key \0 value`; offsets below count from the start of the value.

### `@NI Vision Calibration Parameters@` value, big-endian

Common:
- uint16 at 0: calibration type (1 = user points, 2 = grid).

User points (value is 573 bytes for N = 4):
- uint32 at 20: N.
- Point records of 30 bytes from 38: float64 x at 38 + 30k, float64 y at
  46 + 30k (pixels), then 14 bytes not decoded (all zero in the files
  seen; Vision Assistant's script format lists a step GUID, index and
  point ID per point, which may live there).
- uint32 at 24 + 30N: number of world points (equals N in every file).
- float32 (x, y) pairs at 28 + 30N + 8k: world point k, in the order of the
  image points.

Grid (value is 580 to 648 bytes):
- float32 dx, dy at 30: dot pitch (e.g. 0.25, 0.25 for the m3a grid in
  inches; 15.91, 22.46 mm for the LT Amp2 / Tel3 targets).
- uint32 at 38: unit (same enum as below). Present even in files without a
  `unIt` chunk.

### Unit

`unIt` chunk: float32 1.0, float32 1.0, one unit byte (offset 8), b'NIIMAQ'.
The unit byte is NI's IMAQ calibration unit enum: 0 undefined, 1 angstrom,
2 um, 3 mm, 4 cm, 5 m, 6 km, 7 microinch, 8 inch, 9 foot, 10 nautical mile,
11 ground mile, 12 step. The enum comes from NI's IMAQ API, not from these
files; 3, 4 and 8 are confirmed by targets of known size (CompInput's
400 x 300 points are mm, F3M7's 12 x 6 card is inch). Some user-points
files have no `unIt` chunk and so no unit; pass `calibration_units`.

### Grid dot list, in the `niEi` chunk

`niEi` = uint32 big-endian decompressed length, b'NIIMAQ', then zlib data.
The decompressed block is mixed-endian. At byte 754 (`_GRID_POINTS_OFFSET`),
little-endian:

- uint32 N;
- N float64 (x, y): dot centroids in pixels;
- uint32 N again;
- N float64 (x, y): the dots' grid positions in calibration units, exact
  multiples of the pitch.

The dots run outward from the dot nearest the grid centre. The same
N-dot structure appears a second time later in the block (an identical
copy, e.g. at byte 15524 in `m3a grid calibration.png`). The 754 is a
**fixed, observed offset**, not a parsed field; `_read_grid` checks that
the two counts match and raises ValueError otherwise. If a new file fails
there, look for the structure elsewhere (section 9) before anything else.

## 3. How the format was confirmed, and what is not decoded

Checks done on every file in the folder:
- All 38 user-points files parse. One has 5 points
  (`IP2-CAM-Transmission_Calibration_Cropped.png`), which confirms the
  30-byte record stride and the world-count offset for N other than 4.
  For 4-point files, the fitted transform maps the image points to the
  world points to ~1e-14.
- All 20 grid files have the dot list at byte 754, with matching counts.
  Grid positions are whole multiples of each file's pitch, and the
  perspective fit to the dots leaves 0.2 to 4 px RMS (section 6), which
  would not happen if pixels and grid positions were mis-paired.
- In every grid file, pixel x rises with world x and pixel y with world y
  (correlation +0.99 to +1.00). User-points files weren't checked this
  way; some have mirrored or negative world coordinates as entered.
- Visual check: a corrected F3M7 calibration image is a 305 x 152 mm
  rectangle with the card corners on the world points; corrected grid
  images put the dots on a square lattice.

Not decoded, not used:
- **NI's fitted grid model** (distortion coefficients). It is presumably in
  the rest of the `niEi` block. We fit our own model to the dots instead.
- The **axis definition** after the world points in the parameters value
  (origin = the first image point, an angle such as 359.88 deg, axis
  points), and a float32 (1.0, 1.0) pair at about byte 182. The correction
  uses the world coordinates as entered, so it doesn't need them.
- In grid parameters: the integers and doubles after the unit (threshold
  settings, dot-size limits, and an ROI rectangle, e.g. 546, 390, 1188, 940
  for m3a). They describe how Vision Assistant found the dots.
- The `@NI Vision Calibration Extra Information@` text (zeros in the files
  seen), and the rest of `niEi`. For user-points files `niEi` is ~6 kB
  decompressed and looks mostly like 16-bit image data; for grids it also includes the
  image size (uint32 1928, 1208 just before the dot list).

## 4. The correction: maths and conventions

- **Perspective fit:** `fit_homography(image_points, world_points)`, a
  normalised DLT. It is exact for 4 points and least squares for more,
  minimising the algebraic error in world coordinates. H maps image to world.
- **Output grid:** a regular world grid of `pixel_size` covering `extent`.
  The default pixel size is sqrt|det J| of H at the centroid of the image
  points, i.e. the camera's own resolution where the calibration is.
  'image' maps the frame's corners through H; it raises if a corner is
  beyond the horizon (w changes sign). `max_pixels` (default 4x the input)
  guards against huge outputs when a frame maps very wide.
- **Resampling:** each output pixel centre is mapped world -> image with
  H^-1, then `scipy.ndimage.map_coordinates` (order 1, `mode='nearest'`)
  samples it. Pixels outside the source frame or behind the horizon get
  `fill_value` (0, so totals don't change).
- **Counts:** `conserve_counts` multiplies by the source pixels per output
  pixel. Without distortion that is |det H^-1| / |w|^3 * pixel_size^2
  (analytic); with distortion it's the determinant of `np.gradient` of the
  rows / cols maps.
- **Distortion:** `fit_distortion` fits the pixel residuals left by the
  perspective fit, image_points - H^-1(world_points), as a polynomial
  (degree 2 or 3, all terms i + j <= degree) of the world coordinates
  scaled to [-1, 1] over the dots' bounding box. Outside that box the
  inputs are clipped to it, so the correction is held at its edge value
  instead of extrapolated. It needs at least 2x as many points as terms
  (12 quadratic, 20 cubic), so in practice it's for grid calibrations.
- **Pixel coordinates:** pixel centres are integers and (0, 0) is the
  top-left pixel, which is NI's convention and matches `map_coordinates`.
- **Orientation:** output row i is world y[i] and column j is world x[j], so
  the output keeps the camera's orientation when world y increases down the
  image (true for the usual Vision Assistant setup). If the user entered
  mirrored world coordinates (e.g. `CAM-PL1-SideViewNorth.png` starts at
  x = 13.5, `IP2-CAM-Transmission_*` uses negative y), the output is
  mirrored to match the world axes. `ImageAnalyzer.display_data`
  defaults to `origin='lower'`, which shows row 0 at the bottom, flipped
  relative to the camera; for a camera-way-up view use `imshow(...,
  origin='upper', extent=[x0, x1, y1, y0])`.

## 5. The pipeline step

`_step_perspective_correct(s, file, pixel_size, units, calibration_units,
extent, image_offset, order, fill_value, conserve_counts, distortion)`:

- Reads the file with `read_ni_calibration`. That is cached by (path, mtime)
  with `lru_cache`, and returns copies of the arrays.
- Converts world coordinates to `units` with `length_scale`.
- Shifts the image points into the current frame: earlier `roi` /
  `auto_roi` steps (`s['roi_offset']`) plus `image_offset` (a camera that
  saves an ROI of the calibration frame).
- Caches the `perspective_map` on the instance (`self._perspective_maps`,
  4 entries), keyed by file, mtime, data shape, shift, unit factor,
  pixel_size, extent and distortion. Building a map costs more than
  applying it (~0.17 s per 1920 x 1200 shot).
- After resampling: `s['ad']` becomes a copy with dx = dy = pixel_size and
  `spatial_units = units`, so later steps measure in world units. It warns
  once if the user's analyzer_dict dx/dy differ, because per-bin mean
  displays use the analyzer_dict values. `s['roi_offset']` resets to (0, 0)
  (later "frame" coordinates are in corrected pixels), and `s['x']`,
  `s['y']` hold the world coordinates, so `imshow_extent` is in world units
  unless a later step resets them.
- It must come after `n_saturated` / `subtract_bg` (the background must
  match the raw frame) and before ROI and measurement steps.

## 6. Validation results

Counts: a synthetic blob through F3M7, the F3M7 calibration image and 20
real shots of IP2-CAM-Scatt2w (2026-08-17 Scan 013) kept their totals to
within 0.002 %. A blob through every grid file with distortion='cubic'
kept its total to 4 significant figures (not run for
`CAM_LT_ShotControl-wrong.png`, see section 8).

Fit error at the grid dots (RMS px), using all dots, then held out (fit on a
random half, score the other half, mean of 20 splits; '-' = too few dots):

| File | N | persp. | quad | cubic | held-out persp. / quad / cubic |
|---|---|---|---|---|---|
| CAM-1BL-M1-20230407 | 99 | 0.41 | 0.35 | 0.27 | 0.44 / 0.38 / 0.34 |
| CAM-LT-AMP2Mode-20240823 | 25 | 0.54 | 0.32 | 0.16 | 0.79 / 0.62 / - |
| CAM-LT-Amp3Leak-20250129 | 82 | 0.41 | 0.24 | 0.17 | 0.46 / 0.28 / 0.23 |
| CAM-LT-Amp3Leak-20250130 | 36 | 1.48 | 1.12 | 0.94 | 1.78 / 1.72 / - |
| CAM-LT-Tel3L1-20240823 | 24 | 4.25 | 3.39 | 1.69 | 6.22 / 5.70 / - |
| CAM_1BL_ShotControl-ROI-20230306 | 25 | 0.21 | 0.09 | 0.05 | 0.28 / 0.19 / - |
| CAM_1BL_ShotControl-ROI-20250129 | 38 | 0.83 | 0.78 | 0.69 | 1.06 / 1.11 / - |
| CAM_2BL_M4A-newlocation20230331 | 58 | 2.04 | 1.99 | 0.63 | 2.46 / 2.60 / 1.49 |
| CAM_2BL_ShotShutter2-20230313 | 40 | 1.74 | 1.72 | 0.41 | 2.32 / 2.55 / 0.97 |
| CAM_2BL_ShotShutter2-20250130 | 30 | 0.68 | 0.60 | 0.53 | 0.94 / 0.85 / - |
| CAM_2BL_ShotShutter2_cropped-20230623 | 20 | 0.76 | 0.55 | 0.24 | 1.28 / - / - |
| CAM_LT_Amp3Leak-20230406 | 9 | 0.72 | - | - | - |
| CAM_LT_ShotControl-20230306 | 84 | 2.90 | 2.61 | 2.02 | 3.20 / 3.10 / 2.73 |
| CAM_LT_ShotControl-wrong | 199 | 0.64 | 0.61 | 0.42 | 0.65 / 0.66 / 0.47 |
| CAM_LT_ShotControl-wrongangle | 51 | 0.79 | 0.78 | 0.61 | 1.03 / 1.02 / 1.00 |
| CAM_PL1_Ceramic_20230710 | 60 | 3.91 | 3.21 | 2.99 | 4.35 / 4.13 / 4.53 |
| CAM_PL1_ProbeM2_20230724 | 26 | 1.84 | 1.30 | 1.04 | 2.55 / 2.13 / - |
| m3a grid calibration roi big | 306 | 1.25 | 1.08 | 0.79 | 1.31 / 1.12 / 0.81 |
| m3a grid calibration sauvola | 388 | 1.31 | 1.06 | 0.72 | 1.32 / 1.08 / 0.74 |
| m3a grid calibration | 293 | 1.07 | 0.89 | 0.58 | 1.11 / 0.91 / 0.62 |

Reading it: a distortion term helps on lens-distorted cameras (the
residuals form a smooth pattern). On held-out dots alone, quadratic is
sometimes slightly worse than perspective-only (e.g. 2BL ShotShutter2,
M4A), but the comparison with NI's own correction (section 7) settles the
choice: **use `distortion='quadratic'` for grid calibrations**. The code's
default stays `None` (needed for user-points files, which have too few
points). `perspective_map(...)['fit_rms']` reports the all-dots value.

## 7. Comparison with the old NI Vision correction, and recommended settings

**Recommended settings:**
- **Grid calibrations: `distortion='quadratic'`.** It reproduces NI's
  lens-distortion correction to ~0.06 px; perspective-only is off by up
  to ~0.7 px, and cubic is no closer to NI than quadratic.
- **User-points calibrations: no distortion** (4 points can't support it);
  the geometry is then identical to NI's.
- **To match NI's numbers** (rather than conserve totals), use
  `conserve_counts=False` and NI's pixel size and extent (below). NI keeps
  counts per pixel; the library default keeps the image total.

The old method is NI Vision's correction of the raw image with the same
calibration PNG, written as `analysis/ScanNNN/<camera>_pcor/` PNGs. Each
`_pcor` PNG records its own grid: the `unIt` chunk holds the pixel size
(float32 x, y) and unit byte, and its decompressed `niEi` chunk holds three
little-endian float64 at byte 74: the world (x, y) of the **centre** of
pixel (0, 0), then the pixel size. NI covers the whole raw frame. To put
the library on NI's grid: `pixel_size = ps`, `extent = [x0 - ps/2, x0 -
ps/2 + nx*ps, y0 - ps/2, y0 - ps/2 + ny*ps]`, with `conserve_counts=False`.

Results (2026-12, library on NI's grid; tile shifts by phase correlation
over 96 px tiles in the beam):

| Camera, scan | Calibration | Geometry vs NI | Intensity vs NI |
|---|---|---|---|
| CAM-1BL-CompInput, 2026-12-10 Scan 016 (100 shots) | `CAM-1BL-CompInput.png`, user points | shift 0.000 px; NI's frame matches the library's fit to < 0.5 px | NI = raw - 1 count (exactly, at pixels that land on raw pixels); otherwise ~0.4 count RMS, max 2 |
| CAM-LT-Amp3Leak (main), PWlaserData 2026-12-10 Scan 003 (10 shots) | `CAM-LT-Amp3Leak-20250129.png`, grid | quadratic: 0.06 px RMS, max 0.12 px (none: 0.24 / 0.72; cubic: 0.07 / 0.13) | NI = raw - 1 count (median); a few counts of speckle in the beam from the ~0.1 px model difference |
| CAM-LT-Amp3Leak-Sub, 2026-12-10 Scan 016 (100 shots) | same | quadratic: 0.07 px RMS, max 0.13 px (none: 0.24 / 0.73) | NI rounds down by 0-2 of this camera's coarse steps (516 units; ~7-bit data) |

Notes:
- Both Amp3Leak comparisons used the 2025-01-29 grid (82 dots), which is
  what NI used; its `_pcor` origin matches that file's frame, not 01-30's.
- The one-count drop is in NI's output, not the library's: where an output
  pixel lands exactly on a raw pixel, the library returns the raw value
  and NI returns raw - 1 count. Nobody knows which step of the old code
  does it; the library deliberately doesn't (add `('bg_const', {'value':
  1})` to imitate it).
- Not bit-identical: after the offset, ~0.4 count RMS remains on CompInput
  (bilinear interpolation matched best; nearest and bicubic are far worse;
  rounding and weight quantisation don't explain the rest). It's inside
  NI's resampler and was judged not worth chasing.
- Outside the dots, the library holds the distortion at its edge value and
  NI extrapolates its model, so they can differ by a fraction of a pixel
  there (seen on a bright spot below the Amp3Leak dot area).
- CAM-LT-Amp3Leak-Sub stores ~7-bit data (values in steps of 516, sBIT 7);
  the main CAM-LT-Amp3Leak is ~11-bit (steps of 32, sBIT 11). The library
  reader handles both correctly; use the main camera for tests.

## 8. Known problem files

- `H20Jet2026\20260814\IP2-CAM-Scatt2w_Calibration.png`: world points
  (0,0), (135,0), (135,171), (0,135) mm. The last is probably meant to be
  (0,171), so the correction for that camera is skewed until it's redone
  in Vision Assistant.
- `CAM_PL1_Ceramic_20230710.png`: ~3-4 px residuals that a cubic doesn't
  remove (worse held out); looks like noisy dot detection. Use without
  distortion.
- `CAM_LT_Amp3Leak-20230406.png`: only 9 dots, enough for perspective only.
- `IP2-CAM-Transmission_Calibration_Cropped.png`: 5 points that aren't
  consistent with one perspective (3.5 mm residual).
- `Cam_2BL_f3m5_cal_20250924.png`: no calibration in the file.
- `CAM_LT_ShotControl-wrong.png`: its whole frame maps very wide, so
  extent='image' at the default pixel size trips the max_pixels guard
  (use 'points'). Files with "wrong" in the name were presumably
  superseded.

## 9. Re-deriving or debugging the format

List chunks (the pixel data is skipped):

```python
from PyGEECSPlotter.utils.ni_calibration import _png_chunks
c = _png_chunks(path)
{k: [len(v) for v in vs] for k, vs in c.items()}
params = [t.partition(b'\0')[2] for t in c['tEXt']
          if t.startswith(b'@NI Vision Calibration Parameters@')][0]
```

Decompress a grid file's dot block and find the dot list wherever it is
(use this if the fixed 754 stops working):

```python
import zlib, struct, numpy as np
raw = zlib.decompress(c['niEi'][0][10:])
for o in range(len(raw) - 8):
    n = struct.unpack('<I', raw[o:o + 4])[0]
    e = o + 4 + 16 * n
    if 4 <= n <= 20000 and e + 4 + 16 * n <= len(raw) \
            and struct.unpack('<I', raw[e:e + 4])[0] == n:
        px = np.frombuffer(raw[o + 4:e], '<f8').reshape(-1, 2)
        if np.all(np.isfinite(px)) and np.all(np.abs(px) < 1e5):
            print(o, n)          # 754 and the duplicate copy in every file so far
```

This search also finds a couple of all-zero false matches with n = 64 in
some files; the real list has finite pixel values inside the image.

Useful ways to spot float data in an unknown block: try `>f8`, `<f8`, `>f4`,
`<f4` at every byte alignment and look for long runs of finite values of
plausible size (pixel coordinates, multiples of a known pitch).
