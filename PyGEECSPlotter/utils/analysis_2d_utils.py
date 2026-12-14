"""2-D (image) analysis functions.

Pure array maths used by ``ImageAnalyzer``'s pipeline steps, usable on their
own: ROI handling, thresholding and filtering, centroids and beam centres,
second moments, encircled energy, lineouts, masks, rotations, fits and
perspective correction.
``ImageAnalyzer`` keeps every name as a static-method alias, so
``ImageAnalyzer.centroid(...)`` and ``analysis_2d_utils.centroid(...)`` are
the same function.
"""

import numpy as np
from scipy.signal import medfilt2d
from scipy.ndimage import affine_transform, map_coordinates
from scipy.optimize import least_squares
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

import PyGEECSPlotter.utils.analysis_1d_utils as a1d


def subtract_background(data, bg, scale=1.0):
    """``data - scale * bg``; raises if the shapes differ (e.g. bg taken before an ROI)."""
    bg = np.asarray(bg, dtype=float)
    if bg.shape != np.shape(data):
        raise ValueError(f"background shape {bg.shape} != image shape {np.shape(data)}; "
                         f"subtract the background before any ROI step.")
    return data - scale * bg


def roi_data(data, roi):
    """
    Crop data to region of interest.
    ROI should be [row_start, row_end, col_start, col_end]; it is
    clipped to the image (see clip_roi), None ends mean the image edge.
    """
    r0, r1, c0, c1 = clip_roi(roi, data.shape)
    return data[r0:r1, c0:c1]


def clip_roi(roi, shape):
    """
    ROI [row_start, row_end, col_start, col_end] clipped to an image of
    `shape`. None ends mean the image edge; negative values count from
    the end, as in Python slicing.
    """
    N, M = shape[:2]
    r0, r1, c0, c1 = roi
    r0, r1, _ = slice(r0, r1).indices(N)
    c0, c1, _ = slice(c0, c1).indices(M)
    return r0, max(r0, r1), c0, max(c0, c1)


def extract_subarray(array, x0, y0, n, ny=None):
    """
    n x n (or ny x n) window centred on pixel (x0, y0), zero-padded where
    it runs off the image.
    """
    if ny is None:
        ny = n
    x0, y0 = int(x0), int(y0)
    N, M = array.shape

    # Clip center to nearest valid pixel
    x0 = np.clip(x0, 0, M - 1)
    y0 = np.clip(y0, 0, N - 1)

    row_start = y0 - ny // 2
    row_end   = row_start + ny
    col_start = x0 - n // 2
    col_end   = col_start + n

    row_start_clip = max(0, row_start)
    row_end_clip   = min(N, row_end)
    col_start_clip = max(0, col_start)
    col_end_clip   = min(M, col_end)

    subarray = array[row_start_clip:row_end_clip, col_start_clip:col_end_clip]

    pad_top    = row_start_clip - row_start
    pad_bottom = row_end - row_end_clip
    pad_left   = col_start_clip - col_start
    pad_right  = col_end - col_end_clip

    subarray = np.pad(
        subarray,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode='constant',
        constant_values=0
    )

    return subarray


def compute_data_counts(data):
    """
    Return max, mean, and sum of data ignoring NaNs.
    """
    return {
        'max_counts':  np.nanmax(data),
        'mean_counts': np.nanmean(data),
        'sum_counts':  np.nansum(data)
    }


def compute_n_saturated(data, bit_depth=12, saturation_threshold=None):
    """
    Count the number of saturated pixels in 'data'.
    """
    if saturation_threshold is None:
        saturation_threshold = (2**bit_depth) - 2
    return np.count_nonzero(data >= saturation_threshold)


def calculate_misalignment(data, 
                           target_x, target_y, 
                           measured_x0=None, measured_y0=None, 
                           analyzer_dict={}, 
                           offset_type='measured'):

    if measured_x0 is None and measured_y0 is None:
        measured_x0, measured_y0 = thresholded_centroid(data, 
                                                thresh_min=analyzer_dict.get('centroid_threshold_low', 0.85)
                                               )
        offset_type='measured'

    x_offset = (measured_x0 - target_x)*analyzer_dict.get('dx', 1)
    y_offset = (measured_y0 - target_y)*analyzer_dict.get('dy', 1)
    r_offset = np.sqrt(x_offset**2 + y_offset**2)

    return {f'{offset_type} x_offset' : x_offset, 
            f'{offset_type} y_offset' : y_offset, 
            f'{offset_type} r_offset' : r_offset
           }


def apply_threshold(data, threshold_low, threshold_high, units='auto'):
    """
    Zero‐out pixels outside [threshold_low, threshold_high): pixels equal
    to threshold_low are kept (as in the LabVIEW focus analysis).
    A negative threshold_low or non-positive threshold_high is ignored.

    units: 'auto' (legacy) — low > 1 / high >= 1 are counts, otherwise
    a fraction of the max; 'counts' — always counts; 'frac' — always a
    fraction of the max.
    """
    if units not in ('auto', 'counts', 'frac'):
        raise ValueError(f"apply_threshold: unknown units {units!r}")
    data_copy = np.copy(data)

    if units != 'auto':
        peak = np.nanmax(data) if units == 'frac' else 1.0
        if threshold_low >= 0:
            data_copy *= (data >= threshold_low*peak).astype(np.uint8)
        if threshold_high > 0:
            data_copy *= (data < threshold_high*peak).astype(np.uint8)
        return data_copy

    if threshold_low >= 0:
        if threshold_low > 1:
            data_copy *= (data >= threshold_low).astype(np.uint8)
        else:
            data_copy *= (data >= threshold_low * np.nanmax(data)).astype(np.uint8)

    if threshold_high > 0:
        if threshold_high < 1:
            data_copy *= (data < threshold_high * np.nanmax(data)).astype(np.uint8)
        else:
            data_copy *= (data < threshold_high).astype(np.uint8)

    return data_copy


def remove_outliers(data, threshold=3, mask=None):
    """
    Replace outliers (beyond threshold*std) with NaN.
    Optional 'mask' for partial application.
    """
    mean = np.nanmean(data)
    std_dev = np.nanstd(data)

    lower_bound = mean - threshold*std_dev
    upper_bound = mean + threshold*std_dev

    outliers = (data < lower_bound) | (data > upper_bound)
    if mask is not None:
        outliers = np.logical_and(outliers, mask)

    data_with_nans = np.where(outliers, np.nan, data)
    return data_with_nans


def median_filter(data, N=3):
    """N x N median filter (N odd). NaNs are treated as 0."""
    return medfilt2d(np.nan_to_num(np.asarray(data, dtype=np.float64)), [N, N])


def get_spatial_coords(data, method='center', x0=None, y0=None,
                       dx=1, dy=1, centroid_thresh=0.85, round_centroid=True):
    """
    Compute x, y arrays for data, using one of several 'method's to place origin:
      - 'center', 'pixel', 'manual', 'centroid'

    With method='centroid' and round_centroid=True (default), the axis
    origin is the centroid rounded to the nearest pixel, so every shot's
    axis lies on the same pixel lattice and lineouts from different shots
    line up by a whole-pixel shift. The returned x0, y0 stay sub-pixel.
    """
    if method == 'center':
        x0 = 0.5*data.shape[1]
        y0 = 0.5*data.shape[0]
    elif method == 'pixel':
        x0, y0 = 0, 0
        dx, dy = 1, 1
    elif method == 'manual':
        if x0 is None:
            x0 = 0.5*data.shape[1]
        if y0 is None:
            y0 = 0.5*data.shape[0]
    elif method == 'centroid':
        x0, y0 = thresholded_centroid(data, thresh_min=centroid_thresh)
    else:
        x0, y0 = 0.5*data.shape[1], 0.5*data.shape[0]

    x_origin, y_origin = x0, y0
    if method == 'centroid' and round_centroid:
        x_origin, y_origin = np.round(x0), np.round(y0)
    x = (np.arange(data.shape[1]) - x_origin) * dx
    y = (np.arange(data.shape[0]) - y_origin) * dy
    return x, y, x0, y0


def coords_for_origin(data, origin='centroid', dx=1, dy=1, centroid_thresh=0.85,
                      round_centroid=True):
    """
    Pixel-centre coordinates (x, y) of `data` and the origin (x0, y0, in
    pixels) for an analyzer_dict 'origin' setting:

      'centroid'  thresholded centroid (rounded to a whole pixel for the
                  axes if round_centroid); falls back to 'center' if the
                  image has no signal
      'center'    the image centre
      'pixel'     the image corner, in pixels (dx, dy ignored)
      (x0, y0)    fixed pixel position in this image

    Returns x, y, x0, y0 as get_spatial_coords does.
    """
    if isinstance(origin, str):
        if origin not in ('centroid', 'center', 'pixel'):
            raise ValueError(f"origin must be 'centroid', 'center', 'pixel' or (x0, y0), "
                             f"got {origin!r}")
        method, x0, y0 = origin, None, None
    else:
        method, (x0, y0) = 'manual', origin
    if method == 'centroid':
        with np.errstate(invalid='ignore', divide='ignore'):
            cx, cy = thresholded_centroid(np.asarray(data, float),
                                                 thresh_min=centroid_thresh)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            method = 'center'
    return get_spatial_coords(
        data, method=method, x0=x0, y0=y0, dx=dx, dy=dy,
        centroid_thresh=centroid_thresh, round_centroid=round_centroid)


def get_imshow_extent(x, y):
    """
    imshow extent [left, right, bottom, top] for pixel-centre coordinates
    x, y: the outer pixel edges, half a pixel beyond the first and last
    centres, so each pixel is drawn centred on its coordinate.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    hx = 0.5*(x[1] - x[0]) if x.size > 1 else 0.5
    hy = 0.5*(y[1] - y[0]) if y.size > 1 else 0.5
    return np.array([x[0] - hx, x[-1] + hx, y[0] - hy, y[-1] + hy])


def thresholded_centroid(data, thresh_min=0.85, thresh_max=4095):
    """
    Helper for centroid calculation. 
    Used by get_spatial_coords(method='centroid').
    """
    data_copy = np.copy(data)
    if thresh_min > 1:
        data_copy *= (data > thresh_min).astype(np.uint8)
    else:
        data_copy *= (data > thresh_min * np.nanmax(data)).astype(np.uint8)

    if thresh_max < 1:
        data_copy *= (data < thresh_max * np.nanmax(data)).astype(np.uint8)
    else:
        data_copy *= (data < thresh_max).astype(np.uint8)

    sum_counts = np.nansum(data_copy)
    x0 = np.nansum(np.arange(data_copy.shape[1]) * data_copy) / sum_counts
    y0 = np.nansum(np.arange(data_copy.shape[0]) * data_copy.T) / sum_counts
    return x0, y0


def centroid(data, x0=None, y0=None, r_max=None, n_iter=1):
    """
    Intensity-weighted centroid (x0, y0) in pixels, negative and NaN
    pixels counted as 0. With r_max, the centroid is recomputed n_iter
    times using only pixels within r_max pixels of the previous estimate
    (starting from x0, y0 if given), so isolated far-out pixels can't
    pull it.
    """
    w = np.clip(np.nan_to_num(np.asarray(data, dtype=float)), 0, None)
    N, M = w.shape
    xx, yy = np.arange(M)[None, :], np.arange(N)[:, None]
    total = w.sum()
    if total <= 0:
        return 0.5*M, 0.5*N
    if x0 is None or y0 is None:
        x0, y0 = (w*xx).sum()/total, (w*yy).sum()/total
    if r_max is not None:
        for _ in range(n_iter):
            wm = w*(((xx - x0)**2 + (yy - y0)**2) <= r_max**2)
            total = wm.sum()
            if total <= 0:
                break
            x0, y0 = (wm*xx).sum()/total, (wm*yy).sum()/total
    return x0, y0


def find_beam_center(data, method='centroid', thresh=0.85, presmooth=3):
    """
    Beam centre (x0, y0) in pixels, for placing an automatic ROI.

    method 'centroid': thresholded centroid (_get_centroid with
    thresh_min=thresh); 'peak': position of the maximum. presmooth > 1
    median-filters a copy first so single hot pixels can't move the
    centre (presmooth=0 reproduces the legacy auto_roi exactly). Falls
    back to the image centre if the result isn't finite.
    """
    d = np.asarray(data, dtype=float)
    if presmooth and presmooth > 1:
        d = median_filter(d, int(presmooth) | 1)
    N, M = d.shape
    if method == 'peak':
        if not np.any(np.isfinite(d)):
            return 0.5*M, 0.5*N
        y0, x0 = np.unravel_index(np.nanargmax(d), d.shape)
    elif method == 'centroid':
        with np.errstate(invalid='ignore', divide='ignore'):
            x0, y0 = thresholded_centroid(d, thresh_min=thresh)
    else:
        raise ValueError(f"find_beam_center: unknown method {method!r}")
    if not (np.isfinite(x0) and np.isfinite(y0)):
        return 0.5*M, 0.5*N
    return x0, y0


def apply_radial_mask(data, x0, y0, r_max, fill_value=0):
    """Copy of data with pixels further than r_max pixels from (x0, y0) set to fill_value."""
    N, M = data.shape
    r2 = (np.arange(M)[None, :] - x0)**2 + (np.arange(N)[:, None] - y0)**2
    return np.where(r2 <= r_max**2, data, fill_value)


def apply_elliptical_mask(array, x0, y0, a, b, fill_value=np.nan, invert=False):
    """
    Apply an elliptical mask to a 2D array, setting values inside or outside the ellipse to 'fill_value'
    based on the invert parameter. Optionally, return only the mask as 1s and 0s.

    Parameters:
        array (np.ndarray): The input 2D array to mask.
        x0 (int): The x-coordinate of the ellipse's center.
        y0 (int): The y-coordinate of the ellipse's center.
        a (int): The semi-major axis of the ellipse.
        b (int): The semi-minor axis of the ellipse.
        fill_value (float or np.nan): The value to assign to elements inside or outside the ellipse.
        invert (bool): If True, mask the inside of the ellipse; otherwise, mask the outside.
        return_mask_only (bool): If True, return the mask as a 2D array of 1s and 0s; otherwise, return the masked array.

    Returns:
        np.ndarray: The masked array or the mask (1s and 0s) depending on 'return_mask_only'.
    """
    # Create an index grid
    Y, X = np.ogrid[:array.shape[0], :array.shape[1]]
    # Calculate the distance from the center adjusted for the ellipse
    dist_from_center = ((X - x0)**2 / a**2) + ((Y - y0)**2 / b**2)
    # Determine whether to mask inside or outside the ellipse
    if invert:
        mask = dist_from_center <= 1  # Mask inside
    else:
        mask = dist_from_center > 1  # Mask outside

    # Copy the original array to not modify it
    masked_array = np.copy(array).astype(float)
    # Apply the mask
    masked_array[mask] = fill_value
    return masked_array


def compute_second_moments(data, dx=1, dy=1, x0=None, y0=None, r_max=None, n_iter=1):
    """
    Second-moment (ISO 11146) beam widths.

    Negative and NaN pixels count as 0. The centre is the intensity
    centroid unless x0, y0 (pixels) are given. With r_max (pixels), only
    pixels within r_max of the centre are used, and the centroid is
    re-found inside that circle n_iter times.

    Widths are 2*sigma (sigma = rms width), in dx/dy units, matching the
    LabVIEW focus analysis. Returns a dict:
      'x', 'y'          2*sigma along x and y
      'x45', 'y45'      2*sigma along the +45 deg (x=y) and -45 deg
                        diagonals: sigma45^2 = (sx^2 + sy^2)/2 +- sxy
      'major', 'minor'  2*sigma along the principal axes
      'angle'           deg, major axis from +x
      'cov xy'          the xy covariance sxy, in (dx units)^2
      'x0', 'y0'        centre used, pixels
    """
    w = np.clip(np.nan_to_num(np.asarray(data, dtype=float)), 0, None)
    N, M = w.shape
    cx, cy = centroid(w, x0=x0, y0=y0, r_max=r_max, n_iter=n_iter)
    if x0 is not None and y0 is not None:
        cx, cy = x0, y0
    xx = (np.arange(M)[None, :] - cx)
    yy = (np.arange(N)[:, None] - cy)
    if r_max is not None:
        w = w*((xx**2 + yy**2) <= r_max**2)
    total = w.sum()
    out = {'x0': cx, 'y0': cy}
    if total <= 0:
        for k in ('x', 'y', 'x45', 'y45', 'major', 'minor'):
            out[k] = np.nan
        out.update({'cov xy': np.nan, 'angle': np.nan})
        return out
    X, Y = xx*dx, yy*dy
    sxx = (w*X**2).sum()/total
    syy = (w*Y**2).sum()/total
    sxy = (w*X*Y).sum()/total
    mean = 0.5*(sxx + syy)
    diff = np.sqrt((0.5*(sxx - syy))**2 + sxy**2)
    var = {'x': sxx, 'y': syy, 'x45': mean + sxy, 'y45': mean - sxy,
           'major': mean + diff, 'minor': mean - diff}
    for k, v in var.items():
        out[k] = 2*np.sqrt(max(v, 0))
    out['cov xy'] = sxy
    out['angle'] = np.degrees(0.5*np.arctan2(2*sxy, sxx - syy))
    return out


def compute_encircled_energy(data, dx=1, dy=1, x0=None, y0=None, radii=(), fractions=(0.5, 0.865)):
    """
    Encircled energy about (x0, y0) (pixels; default: centroid).

    Returns 'ee r=<R>' (fraction of the total within radius R, R in dx
    units) for each of `radii`, 'ee radius <p>%' (radius holding a
    fraction p of the total) for each of `fractions`, and
    'peak fraction' (max pixel / total). Negative and NaN pixels count
    as 0.
    """
    w = np.clip(np.nan_to_num(np.asarray(data, dtype=float)), 0, None)
    r_sorted, cum = encircled_energy_curve(w, dx=dx, dy=dy, x0=x0, y0=y0)
    out = {}
    if not np.isfinite(cum).all():
        out.update({f'ee r={R:g}': np.nan for R in radii})
        out.update({f'ee radius {100*p:g}%': np.nan for p in fractions})
        out['peak fraction'] = np.nan
        return out
    for R in radii:
        # the cumulative sum includes every pixel up to the last one with r <= R
        out[f'ee r={R:g}'] = cum[np.searchsorted(r_sorted, R, side='right') - 1] if R >= r_sorted[0] else 0.0
    for p in fractions:
        out[f'ee radius {100*p:g}%'] = float(np.interp(p, cum, r_sorted))
    out['peak fraction'] = w.max()/w.sum()
    return out


def encircled_energy_curve(data, dx=1, dy=1, x0=None, y0=None):
    """
    Encircled-energy curve about (x0, y0) (pixels; default: centroid).

    Returns ``(r, fraction)``: every pixel's distance from the centre (dx
    units), sorted, and the fraction of the total energy within it.
    Negative and NaN pixels count as 0; an empty image gives NaN fractions.
    """
    w = np.clip(np.nan_to_num(np.asarray(data, dtype=float)), 0, None)
    N, M = w.shape
    if x0 is None or y0 is None:
        x0, y0 = centroid(w)
    r = np.sqrt(((np.arange(M)[None, :] - x0)*dx)**2 + ((np.arange(N)[:, None] - y0)*dy)**2)
    order = np.argsort(r, axis=None)
    total = w.sum()
    if total <= 0:
        return r.ravel()[order], np.full(r.size, np.nan)
    return r.ravel()[order], np.cumsum(w.ravel()[order])/total



def focal_spot_stats(data, dx=1, dy=1, energy=np.nan, tau_fs=40.0, wavelength_um=0.8,
                     x0=None, y0=None, norm_data=None):
    """
    Peak-intensity figures of merit for one focal-spot image, following the
    LabVIEW focus analysis.

    ``data`` is the processed (background-subtracted) image, dx / dy the
    pixel size in um, ``energy`` the pulse energy in J (NaN: the energy
    figures are NaN), ``tau_fs`` the FWHM pulse duration. Lineouts are the
    row and column through the centroid (or x0, y0, pixels).

    ``norm_data`` (default ``data``) is the image whose total counts hold
    ``energy`` and that the encircled energy is measured on, e.g. the same
    shot without a threshold, so energy in a low-level halo isn't credited
    to the peak. The peak and widths always come from ``data``. If the two
    images differ in shape, the encircled energy is centred on
    ``norm_data``'s own centroid.

    Returns a dict:
      'fwhm x', 'fwhm y'           FWHM of the lineouts (um, interpolated)
      'fw 1/e2 x', 'fw 1/e2 y'     full width at 1/e^2 of the lineouts (um)
      'w0 x', 'w0 y', 'w0'         Gaussian 1/e^2 radius from the FWHM,
                                   FWHM/sqrt(2 ln 2), and their mean (um)
      'x0', 'y0'                   centre used (pixels of ``data``)
      'ee w0'                      fraction of the energy within r = w0
      'ee w0 / gaussian'           that over a Gaussian's 1 - e^-2
      'ee radius 50%', 'ee radius 86.5%'   (um)
      'energy (J)', 'energy per count (J)'
      'total counts'               sum of ``norm_data`` (negatives as 0)
      'peak counts'                max of ``data``
      'peak fluence (J/cm^2)'      energy * max(data) / (total * pixel area)
      'peak intensity (W/cm^2)'    peak fluence / tau (no temporal shape factor)
      'a0'                         0.855 * lambda[um] * sqrt(I / 1e18 W/cm^2)
      'strehl'                     peak intensity over that of a Gaussian
                                   with the same w0 and energy,
                                   2 E / (pi w0^2 tau)
    """
    w = np.clip(np.nan_to_num(np.asarray(data, dtype=float)), 0, None)
    if x0 is None or y0 is None:
        x0, y0 = centroid(w)
    row = w[int(np.clip(round(y0), 0, w.shape[0] - 1)), :]
    col = w[:, int(np.clip(round(x0), 0, w.shape[1] - 1))]
    out = {
        'fwhm x': a1d.interpolated_width(row, 0.5)*dx,
        'fwhm y': a1d.interpolated_width(col, 0.5)*dy,
        'fw 1/e2 x': a1d.interpolated_width(row, np.exp(-2))*dx,
        'fw 1/e2 y': a1d.interpolated_width(col, np.exp(-2))*dy,
    }
    to_w0 = 1/np.sqrt(2*np.log(2))
    out['w0 x'] = out['fwhm x']*to_w0
    out['w0 y'] = out['fwhm y']*to_w0
    out['w0'] = 0.5*(out['w0 x'] + out['w0 y'])

    out['x0'], out['y0'] = x0, y0

    wn = w if norm_data is None else np.clip(np.nan_to_num(np.asarray(norm_data, dtype=float)), 0, None)
    nx0, ny0 = (x0, y0) if wn.shape == w.shape else (None, None)
    ee = compute_encircled_energy(wn, dx=dx, dy=dy, x0=nx0, y0=ny0, fractions=(0.5, 0.865),
                                  radii=(out['w0'],) if np.isfinite(out['w0']) else ())
    out['ee w0'] = ee.get(f"ee r={out['w0']:g}", np.nan)
    out['ee w0 / gaussian'] = out['ee w0']/(1 - np.exp(-2))
    out['ee radius 50%'] = ee['ee radius 50%']
    out['ee radius 86.5%'] = ee['ee radius 86.5%']

    total = wn.sum()
    out['total counts'] = total
    out['peak counts'] = w.max()
    pixel_area_cm2 = dx*dy*1e-8
    tau_s = tau_fs*1e-15
    out['energy (J)'] = energy
    out['energy per count (J)'] = energy/total if total > 0 else np.nan
    out['peak fluence (J/cm^2)'] = out['energy per count (J)']*w.max()/pixel_area_cm2
    out['peak intensity (W/cm^2)'] = out['peak fluence (J/cm^2)']/tau_s
    out['a0'] = 0.855*wavelength_um*np.sqrt(out['peak intensity (W/cm^2)']/1e18)
    w0_cm = out['w0']*1e-4
    out['strehl'] = out['peak intensity (W/cm^2)']/(2*energy/(np.pi*w0_cm**2*tau_s))
    return out


def adjust_data_to_fluence(image, energy, dx, dy, spatial_units='microns'):
    """
    Adjust image data to represent fluence in J/cm² based on total energy and pixel size.

    Parameters:
        image (ndarray): 2D image array.
        energy (float): Total energy of the laser pulse (Joules).
        dx (float): Pixel size in x (microns).
        dy (float): Pixel size in y (microns).

    Returns:
        calibrated_image (ndarray): Image calibrated to J/cm².
        fluence (float): Calibration factor in J/cm² per count.
    """

    if spatial_units == 'microns' or spatial_units == 'um':
        dx_cm = dx / 10000.0
        dy_cm = dy / 10000.0
    else:
        dx_cm = dx / 10.0
        dy_cm = dy / 10.0


    # Compute energy per count
    energy_per_count = energy / np.sum(image)

    # Convert to fluence
    fluence = energy_per_count / (dx_cm * dy_cm)

    # Apply scaling
    calibrated_image = image * fluence

    return calibrated_image, fluence


def get_lineouts(data, x0, y0, method='center', Nlo=2):
    """
    Return x_lo, y_lo lineouts from data around (x0,y0).
    method='center' takes vertical+horizontal strips of width Nlo.
    method='all' averages entire dimension.
    """
    if method == 'center':
        x_lo = np.nanmean(data[int(y0 - 0.5*Nlo):int(y0 + 0.5*Nlo), :], axis=0)
        y_lo = np.nanmean(data[:, int(x0 - 0.5*Nlo):int(x0 + 0.5*Nlo)], axis=1)
    elif method == 'all':
        x_lo = np.nanmean(data, axis=0)
        y_lo = np.nanmean(data, axis=1)
    else:
        x_lo = np.nanmean(data, axis=0)
        y_lo = np.nanmean(data, axis=1)
    return x_lo, y_lo


def rotate_around(image, angle, x0, y0):
    """
    Rotate 'image' around (x0, y0) in‐place via affine_transform.
    """
    angle_rad = np.deg2rad(angle)
    cos_t, sin_t = np.cos(angle_rad), np.sin(angle_rad)

    rot_mat = np.array([[cos_t, sin_t, 0],
                        [-sin_t, cos_t, 0],
                        [0, 0, 1]])
    trans1 = np.array([[1, 0, 0],
                       [0, 1, 0],
                       [-x0, -y0, 1]])
    trans2 = np.array([[1, 0, 0],
                       [0, 1, 0],
                       [x0, y0, 1]])
    transform_matrix = trans1 @ rot_mat @ trans2
    transform_linear = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]

    rotated = affine_transform(image, transform_linear, offset=offset,
                               output_shape=image.shape, order=1)
    return rotated


def rotational_average(image, x0, y0, interpolate_nans=True):
    """
    Compute radial average around (x0, y0).
    """
    Y, X = np.indices(image.shape)
    R = np.sqrt((X - x0)**2 + (Y - y0)**2)
    R = np.round(R).astype(int)

    max_r = np.max(R)
    avg = np.zeros(max_r+1)

    for r in range(max_r+1):
        mask = (R == r)
        avg[r] = np.nanmean(image[mask])

    if interpolate_nans:
        avg = a1d.interpolate_nan_values(avg)
    return avg


def rotational_average_sector(
    image, x0, y0,
    dtheta=360.0, theta0=0.0,
    interpolate_nans=True,
    r_rounding="round",
    return_counts=False,
):
    """
    Radial (rotational) average over a sector (wedge) of angular width dtheta (deg),
    centered at theta0 (deg), with:

    - 0° = up (toward decreasing y)
    - +angle = clockwise

    Example: top-right quadrant -> dtheta=90, theta0=45.
    """
    img = np.asarray(image, dtype=float)

    Y, X = np.indices(img.shape)
    dx = X - x0
    dy = Y - y0

    # Radius
    r = np.sqrt(dx**2 + dy**2)
    if r_rounding == "round":
        R = np.rint(r).astype(int)
    elif r_rounding == "floor":
        R = np.floor(r).astype(int)
    elif r_rounding == "ceil":
        R = np.ceil(r).astype(int)
    else:
        raise ValueError("r_rounding must be 'round', 'floor', or 'ceil'")

    # Angle in degrees, with 0=up and CW positive:
    # Start from arctan2(dy, dx) which is 0 on +x and CCW positive,
    # then convert to (0=up, CW positive) via:
    theta = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 360.0
    theta = (-theta) % 360.0  # flip to CW-positive while keeping 0=up

    # Sector mask
    if dtheta >= 360.0:
        ang_mask = np.ones_like(theta, dtype=bool)
    else:
        d = a1d.angular_difference_deg(theta, theta0)
        ang_mask = np.abs(d) <= (dtheta / 2.0)

    max_r = int(np.nanmax(R))
    avg = np.full(max_r + 1, np.nan)
    counts = np.zeros(max_r + 1, dtype=int)

    for rr in range(max_r + 1):
        mask = (R == rr) & ang_mask
        vals = img[mask]
        if vals.size:
            avg[rr] = np.nanmean(vals)
            counts[rr] = np.count_nonzero(np.isfinite(vals))

    if interpolate_nans:
        avg = a1d.interpolate_nan_values(avg)

    return (avg, counts) if return_counts else avg


def angle_deg_from_points(x0, y0, x1, y1):
    """
    Angle from (x0, y0) -> (x1, y1) in degrees with:
    - 0° = up (negative y direction)
    - +angle = clockwise
    Returns angle in [0, 360).
    """
    dx = x1 - x0
    dy = y1 - y0

    # If the point is identical, angle is undefined
    if np.isscalar(dx) and np.isscalar(dy) and dx == 0 and dy == 0:
        return np.nan

    # Start with standard: atan2(dy, dx) gives 0° on +x and CCW positive
    theta = (np.degrees(np.arctan2(dy, dx)) + 90.0) % 360.0  # 0° at up, still CCW-ish
    theta = (-theta) % 360.0  # make clockwise-positive
    return theta


def fit_2d_polynomial(data, roi_bounds=None, exclude_nan=False, degree=2):
    """
    Fits a 2D polynomial to the data, either excluding a region of interest (ROI)
    or ignoring NaN values.

    Parameters:
    data (np.ndarray): 2D array of shape (N1, M1).
    roi_bounds (tuple, optional): Bounds of the ROI in the format 
                                  (roi_x_start, roi_x_end, roi_y_start, roi_y_end).
                                  If None, the entire data is used.
    exclude_nan (bool): If True, the function ignores NaN values. Defaults to False.
    degree (int): Degree of the polynomial to fit.

    Returns:
    np.ndarray: 2D array with the 2D polynomial values.
    """
    N1, M1 = data.shape

    if exclude_nan:
        # Create a mask for NaN values
        mask = ~np.isnan(data)
    elif roi_bounds is not None:
        # Create a mask for the ROI
        roi_x_start, roi_x_end, roi_y_start, roi_y_end = roi_bounds
        mask = np.ones((N1, M1), dtype=bool)
        mask[roi_x_start:roi_x_end, roi_y_start:roi_y_end] = False
    else:
        # If no mask condition is applied, fit the entire dataset
        mask = np.ones((N1, M1), dtype=bool)

    # Extract the points based on the mask
    masked_data = data[mask]

    # Generate the coordinates for all points
    x_coords, y_coords = np.meshgrid(np.arange(N1), np.arange(M1), indexing='ij')
    x_coords_flat = x_coords.flatten()
    y_coords_flat = y_coords.flatten()

    # Generate the coordinates for the masked points
    x_coords_masked = x_coords[mask]
    y_coords_masked = y_coords[mask]

    # Fit a 2D polynomial
    input_pts = np.vstack((x_coords_masked, y_coords_masked)).T

    poly = PolynomialFeatures(degree)
    in_features = poly.fit_transform(input_pts)

    model = LinearRegression()
    model.fit(in_features, masked_data.flatten())

    # Predict values on the full grid
    full_grid_coords = np.vstack((x_coords_flat, y_coords_flat)).T
    full_in_features = poly.fit_transform(full_grid_coords)
    predicted_full_grid = model.predict(full_in_features)

    # Reshape the predicted values to the original grid shape
    predicted_data_full = predicted_full_grid.reshape(N1, M1)

    return predicted_data_full


def gaussian_2d(xydata, amplitude, center_x, center_y, sigma_x, sigma_y, offset):
    x, y = xydata
    if sigma_x <= 0 or sigma_y <= 0:
        return np.full_like(x, np.inf)
    exponent = -0.5 * ( ((x - center_x)/sigma_x)**2 + ((y - center_y)/sigma_y)**2 )
    return amplitude * np.exp(exponent) + offset

def fit_gaussian_2d(xdata, ydata, zdata, p0=None, bounds=None,
                    loss='linear', max_nfev=5000):
    xdata = np.array(xdata, dtype=float)
    ydata = np.array(ydata, dtype=float)
    zdata = np.array(zdata, dtype=float)
    if xdata.shape != ydata.shape or xdata.shape != zdata.shape:
        return {'success': False,
                'message': 'xdata, ydata, and zdata must have the same shape.'}

    valid_mask = np.isfinite(xdata) & np.isfinite(ydata) & np.isfinite(zdata)
    if not np.any(valid_mask):
        return {'success': False, 'message': 'No valid data'}

    x_valid = xdata[valid_mask]
    y_valid = ydata[valid_mask]
    z_valid = zdata[valid_mask]

    xy_valid = (x_valid, y_valid)

    def estimate_initial_params(x_arr, y_arr, z_arr):
        z_min, z_max = np.nanmin(z_arr), np.nanmax(z_arr)
        amp_guess = z_max - z_min
        offset_guess = z_min
        # center guess at the peak
        idx_max = np.argmax(z_arr)
        cx_guess = x_arr[idx_max]
        cy_guess = y_arr[idx_max]
        # rough sigma guesses
        half_level = z_min + 0.5 * amp_guess
        above_half = z_arr > half_level
        if not np.any(above_half):
            sigma_x_guess = (np.max(x_arr) - np.min(x_arr)) / 6.0
            sigma_y_guess = (np.max(y_arr) - np.min(y_arr)) / 6.0
        else:
            x_half = x_arr[above_half]
            y_half = y_arr[above_half]
            sigma_x_guess = np.sqrt(np.mean((x_half - cx_guess)**2)) or 1e-3
            sigma_y_guess = np.sqrt(np.mean((y_half - cy_guess)**2)) or 1e-3
        return [amp_guess, cx_guess, cy_guess, sigma_x_guess, sigma_y_guess, offset_guess]

    if p0 is None:
        p0 = estimate_initial_params(x_valid, y_valid, z_valid)

    if bounds is None:
        lower_bounds = [0.0, -np.inf, -np.inf, 1e-12, 1e-12, -np.inf]
        upper_bounds = [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]
        bounds = (lower_bounds, upper_bounds)

    def residual(params, xy, z):
        model = gaussian_2d(xy, *params)
        return z - model

    res = least_squares(residual, x0=p0, args=(xy_valid, z_valid),
                        bounds=bounds, loss=loss, max_nfev=max_nfev)

    amp, cx, cy, sx, sy, offset = res.x
    return {
        'success':    res.success,
        'message':    res.message,
        'cost':       res.cost,
        'params':     res.x,
        'amplitude':  amp,
        'center_x':   cx,
        'center_y':   cy,
        'sigma_x':    sx,
        'sigma_y':    sy,
        'offset':     offset
    }


# ---------------------------------------------------------------------------
# Perspective correction
# ---------------------------------------------------------------------------

def fit_homography(src, dst):
    """
    3x3 projective transform H taking points `src` (N, 2) to `dst` (N, 2),
    N >= 4 (exact for 4 points, least squares for more): dst ~ H @ [x, y, 1].
    Uses the normalised DLT, so pixel and real-world scales can differ widely.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError(f"need two matching (N >= 4, 2) point arrays, got {src.shape} and {dst.shape}")

    def normaliser(p):
        c = p.mean(axis=0)
        d = np.mean(np.hypot(*(p - c).T))
        if d == 0:
            raise ValueError("calibration points are all identical")
        k = np.sqrt(2) / d
        return np.array([[k, 0, -k*c[0]], [0, k, -k*c[1]], [0, 0, 1]])

    Ts, Td = normaliser(src), normaliser(dst)
    s = apply_homography(Ts, src)
    d = apply_homography(Td, dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u*x, u*y, u])
        A.append([0, 0, 0, -x, -y, -1, v*x, v*y, v])
    _, sv, vt = np.linalg.svd(np.asarray(A))
    if sv[-2] < 1e-10 * sv[0]:
        raise ValueError("degenerate calibration points (three or more on a line?)")
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def apply_homography(H, xy):
    """Map points `xy` (N, 2) through the 3x3 projective transform H."""
    xy = np.atleast_2d(np.asarray(xy, float))
    p = np.c_[xy, np.ones(len(xy))] @ np.asarray(H, float).T
    return p[:, :2] / p[:, 2:]


_DISTORTION_DEGREES = {'quadratic': 2, 'cubic': 3}


def _poly_terms(u, v, degree):
    """Monomials u**i * v**j, i + j <= degree, stacked on a new last axis."""
    return np.stack([u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)


def fit_distortion(image_points, world_points, H, degree=3):
    """
    Polynomial correction on top of a perspective fit: the pixel offsets
    image_points - H^-1(world_points), fitted as a polynomial of `degree` in
    the world coordinates (scaled to [-1, 1] over the points' bounding box).
    H maps image -> world (fit_homography(image_points, world_points)).

    Returns a model dict for distortion_offset, with 'rms_perspective' and
    'rms' (pixel residuals at the points before / after the correction).
    Needs at least twice as many points as polynomial terms (12 for
    quadratic, 20 for cubic), so it suits dot-grid calibrations.
    """
    image_points = np.asarray(image_points, float)
    world_points = np.asarray(world_points, float)
    degree = int(degree)
    n_terms = (degree + 1) * (degree + 2) // 2
    if degree < 1 or len(world_points) < 2 * n_terms:
        raise ValueError(f"a degree-{degree} distortion fit needs at least {2 * n_terms} "
                         f"calibration points, got {len(world_points)}")
    residual = image_points - apply_homography(np.linalg.inv(H), world_points)
    lo, hi = world_points.min(axis=0), world_points.max(axis=0)
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    half[half == 0] = 1.0
    model = {'degree': degree, 'centre': centre, 'half': half}
    u, v = ((world_points - centre) / half).T
    A = _poly_terms(u, v, degree)
    model['coef'], *_ = np.linalg.lstsq(A, residual, rcond=None)
    model['rms_perspective'] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    model['rms'] = float(np.sqrt(np.mean(np.sum((residual - A @ model['coef'])**2, axis=1))))
    return model


def distortion_offset(model, X, Y):
    """
    Pixel offsets (d_col, d_row) of the fit_distortion `model` at world
    coordinates X, Y. Outside the calibration points' bounding box the
    offset is held at its value on the box edge rather than extrapolated.
    """
    u = np.clip((np.asarray(X, float) - model['centre'][0]) / model['half'][0], -1, 1)
    v = np.clip((np.asarray(Y, float) - model['centre'][1]) / model['half'][1], -1, 1)
    d = _poly_terms(u, v, model['degree']) @ model['coef']
    return d[..., 0], d[..., 1]


def perspective_map(shape, image_points, world_points, pixel_size=None, extent='image',
                    max_pixels=None, distortion=None):
    """
    Resampling map from an image of `shape` (rows, cols) to a regular
    real-world grid, given matching image points (pixel x, y) and world
    points (N >= 4, see ``utils.ni_calibration.read_ni_calibration``).

    pixel_size: output pixel size in world units; default keeps the image's
    resolution at the calibration points. extent: 'image' (the whole image,
    mapped to the world), 'points' (bounding box of the world points) or
    [x_min, x_max, y_min, y_max] in world units. max_pixels caps the output
    size (default 4x the input). distortion: None (perspective only),
    'quadratic', 'cubic' or a polynomial degree, adding a lens-distortion
    correction fitted to the points (see fit_distortion; needs many points,
    e.g. a dot grid).

    Returns a dict: 'x', 'y' (world coordinates of the output pixel centres;
    output row i is world y[i]), 'rows', 'cols' (source pixel coordinates of
    every output pixel), 'scale' (source pixels per output pixel, for
    conserving counts), 'inside' (output pixels with a source pixel),
    'pixel_size', 'H' (image -> world), 'distortion' (the fit_distortion
    model or None) and 'fit_rms' (pixel residual at the calibration points).
    """
    image_points = np.asarray(image_points, float)
    world_points = np.asarray(world_points, float)
    H = fit_homography(image_points, world_points)
    Hi = np.linalg.inv(H)
    n_rows, n_cols = shape
    degree = _DISTORTION_DEGREES.get(distortion, distortion) if isinstance(distortion, str) \
        else distortion
    if isinstance(degree, str):
        raise ValueError(f"distortion must be None, 'quadratic', 'cubic' or a degree, got {distortion!r}")
    model = fit_distortion(image_points, world_points, H, degree) if degree else None

    # world area of one pixel at the calibration points: |det J| = |det H| / w**3
    centre = image_points.mean(axis=0)
    w_ref = H[2] @ [centre[0], centre[1], 1.0]
    if pixel_size is None:
        pixel_size = float(np.sqrt(abs(np.linalg.det(H)) / abs(w_ref)**3))
    if not pixel_size > 0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}")

    if isinstance(extent, str) and extent == 'points':
        (x0, y0), (x1, y1) = world_points.min(axis=0), world_points.max(axis=0)
    elif isinstance(extent, str) and extent == 'image':
        corners = np.array([[-0.5, -0.5], [n_cols - 0.5, -0.5],
                            [n_cols - 0.5, n_rows - 0.5], [-0.5, n_rows - 0.5]])
        w = np.c_[corners, np.ones(4)] @ H[2]
        if np.any(np.sign(w) != np.sign(w_ref)):
            raise ValueError("part of the image lies beyond the calibration's horizon; "
                             "use extent='points' or an explicit [x0, x1, y0, y1]")
        world = apply_homography(H, corners)
        (x0, y0), (x1, y1) = world.min(axis=0), world.max(axis=0)
    else:
        x0, x1, y0, y1 = map(float, extent)
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"extent must be [x_min, x_max, y_min, y_max], got {extent}")

    nx = max(int(round((x1 - x0) / pixel_size)), 1)
    ny = max(int(round((y1 - y0) / pixel_size)), 1)
    if max_pixels is None:
        max_pixels = 4 * n_rows * n_cols
    if nx * ny > max_pixels:
        raise ValueError(f"perspective-corrected image would be {ny} x {nx} pixels; "
                         f"use a larger pixel_size or a smaller extent")
    x = x0 + (np.arange(nx) + 0.5) * pixel_size
    y = y0 + (np.arange(ny) + 0.5) * pixel_size

    X, Y = np.meshgrid(x, y)
    p = np.tensordot(Hi, np.stack([X, Y, np.ones_like(X)]), axes=1)
    w = p[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        cols, rows = p[0] / w, p[1] / w
        scale = abs(np.linalg.det(Hi)) / np.abs(w)**3 * pixel_size**2
    if model is not None:
        d_col, d_row = distortion_offset(model, X, Y)
        cols, rows = cols + d_col, rows + d_row
        if nx > 1 and ny > 1:     # source pixels per output pixel, from the map itself
            dc_di, dc_dj = np.gradient(cols)
            dr_di, dr_dj = np.gradient(rows)
            scale = np.abs(dc_dj * dr_di - dc_di * dr_dj)
        fit_rms = model['rms']
    else:
        fit_rms = float(np.sqrt(np.mean(np.sum(
            (apply_homography(Hi, world_points) - image_points)**2, axis=1))))
    # output pixels behind the horizon have no source pixel
    w_ref_inv = Hi[2] @ [*apply_homography(H, centre)[0], 1.0]
    front = np.sign(w) == np.sign(w_ref_inv)
    inside = front & (rows >= -0.5) & (rows <= n_rows - 0.5) & (cols >= -0.5) & (cols <= n_cols - 0.5)
    rows[~front], cols[~front], scale[~front] = -2.0, -2.0, 0.0
    return {'x': x, 'y': y, 'rows': rows, 'cols': cols, 'scale': scale, 'inside': inside,
            'pixel_size': pixel_size, 'H': H, 'distortion': model, 'fit_rms': fit_rms}


def remap_image(data, pmap, order=1, fill_value=0, conserve_counts=True):
    """
    Resample `data` onto the grid of `pmap` (from perspective_map), with
    spline interpolation of `order` (1 = bilinear). conserve_counts scales
    each output pixel by the source area it covers, so the image total (e.g.
    charge or energy) is kept; otherwise values per pixel are kept. Output
    pixels outside the source image get fill_value.
    """
    data = np.asarray(data, float)
    out = map_coordinates(data, [pmap['rows'], pmap['cols']], order=order,
                          mode='nearest', prefilter=order > 1)
    if conserve_counts:
        out = out * pmap['scale']
    out[~pmap['inside']] = fill_value
    return out


def perspective_correct(data, image_points, world_points, pixel_size=None, extent='image',
                        order=1, fill_value=0, conserve_counts=True, distortion=None):
    """
    Perspective-correct an image to a regular real-world grid.

    image_points (pixel x, y) and world_points (N >= 4) are matching
    reference points, e.g. from ``utils.ni_calibration.read_ni_calibration``.
    See perspective_map for pixel_size, extent and distortion, and remap_image for
    order, fill_value and conserve_counts.

    Returns (corrected, x, y): x, y are the world coordinates of the output
    pixel centres (columns, rows).
    """
    pmap = perspective_map(np.shape(data), image_points, world_points,
                           pixel_size=pixel_size, extent=extent, distortion=distortion)
    out = remap_image(data, pmap, order=order, fill_value=fill_value,
                      conserve_counts=conserve_counts)
    return out, pmap['x'], pmap['y']
