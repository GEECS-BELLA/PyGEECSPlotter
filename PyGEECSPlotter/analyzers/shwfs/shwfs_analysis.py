# Home-made Shack-Hartmann wavefront sensor: per-shot tilt, defocus and
# astigmatism from one camera (SHWFSAnalyzer) or two cameras on the same
# shots (SHWFSPairAnalyzer). The numerics (fiber-scan calibration, spot
# centroids, slopes, mode fits, paired change statistics) live in the private
# pw_py_shwfs package; this module only wires them into the
# DiagnosticAnalyzer / MultiDiagnosticAnalyzer contract.

import numpy as np
import pandas as pd

from PyGEECSPlotter.analyzers.diagnostic_analyzer import DiagnosticAnalyzer
from PyGEECSPlotter.analyzers.multi_diagnostic_analyzer import MultiDiagnosticAnalyzer
try:
    import pw_py_shwfs  # noqa: F401  (private package, wavefront-sensors repo)
except ImportError as err:
    raise ImportError(
        "shwfs_analysis needs the private 'pw_py_shwfs' package (wavefront-sensors repo); "
        "put it on the Python path or pip install it."
    ) from err

from pw_py_shwfs import load_calibration, measure_slopes
from pw_py_shwfs.metrics import fit_shot, paired_changes, slopes_in_cal_order

# Column names follow WavefrontAnalyzer (WaveKit) where the quantity is the same.
TILT_X = 'geometric_tilt_x (mrad)'
TILT_Y = 'geometric_tilt_y (mrad)'
RADIUS = 'geometric_radius (mm)'
CURV = 'geometric_curvature (per m)'
ASTIG0 = 'astig_0 (per m)'
ASTIG45 = 'astig_45 (per m)'
MODE_COLUMNS = (TILT_X, TILT_Y, CURV, ASTIG0, ASTIG45)


class SHWFSAnalyzer(DiagnosticAnalyzer):
    """
    Tilt, defocus and astigmatism per shot from one Shack-Hartmann camera.

    The camera PNG is read by the default GEECS loader; the background (dark
    frame) comes in as ``bg``, as for any image analyzer. Spots are matched to
    the lenses of a dated fiber-scan calibration (``pw_py_shwfs``) and the
    slopes are fitted per shot about the calibration's fixed lens centre, so
    the tilt of every shot refers to the same point even when spots drop out.

    Units: tilt in mrad and curvatures in 1/m (``geometric_curvature`` = 1/R,
    astigmatism ``(1/Rx - 1/Ry)/2`` at 0 deg and the ``xy`` term at 45 deg),
    in the calibration's lattice frame. The names match WavefrontAnalyzer,
    but its sign and axis conventions have not been checked against these.

    Parameters
    ----------
    diagnostic : str
        GEECS camera device, e.g. ``'CAM-CR-WFS'``.
    calib_dir : str
        Directory of the dated ``<YYMMDD>_<sensor>_shwfs.json/.npz`` files.
    sensor : str
        Calibration label (no underscores), e.g. ``'CAM-CR-WFS-Haso'``.
    day : str
        Experiment day ``'YY_MMDD'``; the newest calibration on or before it is used.
    analyzer_dict : dict, optional
        ``bit_depth`` : camera bit depth; spots touching ``2**bit_depth - 1``
        are flagged (default: no saturation check).
        ``astig`` : fit astigmatism (default True).
        ``thresh_sigma`` : spot detection threshold (default 8).
    """

    def __init__(self, diagnostic, calib_dir, sensor, day, file_ext='.png', analyzer_dict=None,
                 display_dict=None, output_diagnostic=None):
        super().__init__(diagnostic=diagnostic, file_ext=file_ext, analyzer_dict=analyzer_dict,
                         display_dict=display_dict, output_diagnostic=output_diagnostic or diagnostic)
        self.cal = load_calibration(calib_dir, sensor, day)
        bits = self.analyzer_dict.get('bit_depth')
        self.sat_level = None if bits is None else float(2 ** int(bits) - 1)

    def analyze_data(self, data, bg=None, context=None):
        if data is None:
            return None, {}, {}
        ad = self.analyzer_dict
        meas = measure_slopes(np.asarray(data, float), self.cal, dark=bg, sat_level=self.sat_level,
                              thresh_sigma=ad.get('thresh_sigma', 8.0))
        m = fit_shot(slopes_in_cal_order(meas, self.cal), self.cal, astig=ad.get('astig', True))
        results = {
            TILT_X: m['tilt_x'] * 1e3,
            TILT_Y: m['tilt_y'] * 1e3,
            CURV: m['inv_R'],
            RADIUS: 1e3 / m['inv_R'] if m['inv_R'] != 0 else np.nan,
            ASTIG0: m['astig0'],
            ASTIG45: m['astig45'],
            'rotation (mrad)': m['rotation'] * 1e3,
            'n_lenses': m['n_lenses'],
            'slope_residual_rms (urad)': m['rms_residual'] * 1e6,
            'spot_peak_median (counts)': float(np.median(meas.extra['peak'])),
            'n_saturated_spots': int(np.sum(meas.extra['spot_saturated'])),
        }
        return data, results, {}

    def display_data(self, data, return_dict=None, title=None, fig=None, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots()
        ax.imshow(data, cmap=self.display_dict.get('cmap', 'gray'), origin='upper')
        if return_dict and CURV in return_dict:
            r = return_dict
            title = (title or '') + (f"  tilt {r[TILT_X] * 1e3:.1f}, {r[TILT_Y] * 1e3:.1f} urad"
                                     f"  1/R {r[CURV]:.5f} /m")
        if title:
            ax.set_title(title)
        return fig, ax


class SHWFSPairAnalyzer(MultiDiagnosticAnalyzer):
    """
    Two Shack-Hartmann cameras on the same shots (e.g. one fiber split to both).

    Each camera is analysed by its own ``SHWFSAnalyzer``; the per-shot columns
    are prefixed with the camera's label (``'<label> geometric_tilt_x (mrad)'``,
    ...). What the pair is for, separating the common change (beam, fiber)
    from each sensor's own noise, needs many shots: run ``paired_summary`` on
    the analysed scan table.

    Parameters
    ----------
    sub_analyzers : list of SHWFSAnalyzer
        Exactly two.
    labels : dict, optional
        ``{diagnostic: short label}`` for the column prefixes (default: the
        diagnostic names).
    output_diagnostic : str, optional
        Prefix for the sfile columns, default ``'shwfs-pair'``.
    """

    def __init__(self, sub_analyzers, labels=None, output_diagnostic='shwfs-pair', analyzer_dict=None,
                 display_dict=None):
        super().__init__(sub_analyzers=sub_analyzers, output_diagnostic=output_diagnostic,
                         analyzer_dict=analyzer_dict, display_dict=display_dict)
        if len(self.sub_analyzers) != 2:
            raise ValueError("SHWFSPairAnalyzer needs exactly two sub-analyzers")
        self.labels = {name: (labels or {}).get(name, name) for name in self.sub_analyzers}

    def analyze_data(self, data, bg=None, context=None):
        results = {}
        for name, sub in self.sub_analyzers.items():
            _, r, _ = sub.analyze_data(data.get(name), bg=self._bg_for(bg, name), context=context)
            results.update({f'{self.labels[name]} {k}': v for k, v in r.items()})
        return data, results, {}


def paired_summary(table, label_a, label_b, betas=None, prefix=''):
    """
    Common and independent shot-to-shot change noise of two sensors, per mode.

    ``table`` is the analysed scan table (``scan.data`` after ``analyze_scan``
    with a ``SHWFSPairAnalyzer``), in shot order; ``prefix`` is whatever the
    framework put before the per-camera labels (e.g. ``'shwfs-pair '``).
    ``betas`` maps a mode column (e.g. ``'geometric_curvature (per m)'``) to
    the expected change of B per unit change of A for a common source (see
    ``pw_py_shwfs.metrics.paired_changes``); without it only the correlation
    and the bracket on beta are given. Returns a DataFrame, one row per mode,
    in the units of the columns.
    """
    betas = betas or {}
    rows = []
    for col in MODE_COLUMNS:
        ca, cb = f'{prefix}{label_a} {col}', f'{prefix}{label_b} {col}'
        if ca not in table or cb not in table:
            continue
        p = paired_changes(table[ca].to_numpy(float), table[cb].to_numpy(float), betas.get(col))
        rows.append(dict(mode=col, **vars(p)))
    return pd.DataFrame(rows).set_index('mode')
