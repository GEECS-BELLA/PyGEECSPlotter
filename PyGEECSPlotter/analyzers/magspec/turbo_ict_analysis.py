# BELLA PW TurboICT / ICT Far charge from the DAQ-AA-2 scope file.
# Port of Kei Nakamura's fBellaICT.m (called by the quickE live script
# bellaLiveMagspc2/3.m); numerics in the private pw_py_magspec.ict.

import os
import warnings

import numpy as np
import pandas as pd

from PyGEECSPlotter.analyzers.diagnostic_analyzer import DiagnosticAnalyzer
try:
    import pw_py_magspec  # noqa: F401  (private BellaCenter package)
except ImportError as err:
    raise ImportError(
        "turbo_ict_analysis needs the private 'pw-py-magspec' package (BellaCenter/PW-py-magspec), "
        "version 0.3.0 or later. Install it with: "
        "pip install git+https://github.com/BellaCenter/PW-py-magspec.git"
    ) from err

try:
    from pw_py_magspec.ict import ICTCalibration, analyze_ict, draw_ict, read_ni_waveform
except ImportError as err:
    raise ImportError(
        "turbo_ict_analysis needs pw-py-magspec 0.3.0 or later (pw_py_magspec.ict). Upgrade with: "
        "pip install --upgrade git+https://github.com/BellaCenter/PW-py-magspec.git"
    ) from err
from PyGEECSPlotter.utils.navigation_utils import get_analysed_shot_save_path

TIME_COLUMN = 'Time [ns]'
TURBO_COLUMN = 'TurboICT [V]'
FAR_COLUMN = 'ICTFar [V]'

# results key -> pw_py_magspec.ict.analyze_ict key
_RESULT_KEYS = {
    'TurboICT charge_pC': 'turbo_pC',
    'TurboICT signal_V': 'turbo_signal_V',
    'ICTFar charge_pC': 'far_pC',
    'ICTFar bg_V': 'far_bg_V',
}


class TurboICTAnalyzer(DiagnosticAnalyzer):
    """
    TurboICT and ICT Far charge per shot from the ``DAQ-AA-2`` scope file
    (``ScanNNN_DAQ-AA-2_SSS.dat``, NI-Waveform HDF5), as MATLAB's
    ``fBellaICT``.

    - TurboICT (log amplifier): ``a * 10**(mean V in window / b)`` [pC].
    - ICT Far: ``-sum(V - bg) * dt * factor`` over the signal window [pC].

    Windows and constants come from the dated ``*ICTCalib.txt`` in
    ``calib_dir`` (rows 1 and 2), the newest on or before ``day``.

    Parameters
    ----------
    calib_dir : str
        The ``Calibrations/ESMCalib`` directory.
    day : str
        Experiment day ``'yy_mmdd'``; picks the calibration file.
    diagnostic : str
        Scope device (default ``'DAQ-AA-2'``).
    output_diagnostic : str
        Column prefix and output folder (default ``'py-ict'``), so the
        columns don't clash with MATLAB's ``TurboICT charge [pc]``.
    analyzer_dict : dict, optional
        ``matlab_bg_bug`` (default False): reproduce MATLAB's ICT Far
        background, which averages the first N samples of the trace
        instead of the background window. True matches MATLAB's saved
        values; False uses the window as intended. TurboICT is unaffected.
        ``matlab_axis`` (default True): build the time axis with MATLAB's
        colon algorithm (decides window-edge samples in the last bit).
    display_dict : dict, optional
        ``figsize``, ``fontsize``.

    ``analyze_data`` returns ``(trace DataFrame, results, aux)``:

    - ``data``: columns ``Time [ns]``, ``TurboICT [V]``, ``ICTFar [V]``.
    - ``results``: ``TurboICT charge_pC``, ``TurboICT signal_V``,
      ``ICTFar charge_pC``, ``ICTFar bg_V``.
    - ``aux``: lineout-family pairs ``'t'`` / ``'t_lo'`` (TurboICT [V]) and
      ``'tfar'`` / ``'tfar_lo'`` (ICT Far [mV]) on the time axis [ns], so the
      lineout displayers (``TurboICTWaterfall``) and the live GUI work.

    A shot is 2 x 300 samples and takes milliseconds, so there is no
    save-once reader; displayers re-run the analyzer.
    """

    def __init__(self, calib_dir, day, diagnostic='DAQ-AA-2', output_diagnostic='py-ict',
                 analyzer_dict=None, display_dict=None):
        super().__init__(diagnostic=diagnostic, file_ext='.dat', analyzer_dict=analyzer_dict,
                         display_dict=display_dict, output_diagnostic=output_diagnostic,
                         output_file_ext='.txt')
        self.calib_dir = calib_dir
        self.day = day
        self.calibration = ICTCalibration.for_day(calib_dir, day)

    def load_data(self, filename):
        if not isinstance(filename, str) or not os.path.exists(filename):
            return None
        cal = self.calibration
        try:
            tr = read_ni_waveform(filename, (cal.turbo_channel, cal.far_channel),
                                  self.analyzer_dict.get('matlab_axis', True))
        except (OSError, KeyError, ValueError) as err:
            # corrupt or half-written scope file: skip the shot, don't stop the scan
            warnings.warn(f'TurboICTAnalyzer: cannot read {filename}: {err}')
            return None
        df = pd.DataFrame({TIME_COLUMN: tr.t_ns, TURBO_COLUMN: tr.volts[cal.turbo_channel],
                           FAR_COLUMN: tr.volts[cal.far_channel]})
        df.attrs['increment_s'] = tr.increment_s
        return df

    def analyze_data(self, data, bg=None, context=None, analyzer_dict=None):
        if data is None:
            return None, {}, {}
        ad = {**self.analyzer_dict, **(analyzer_dict or {})}
        t = data[TIME_COLUMN].to_numpy()
        r = analyze_ict(t, data[TURBO_COLUMN].to_numpy(), data[FAR_COLUMN].to_numpy(),
                        self.calibration, data.attrs.get('increment_s'),
                        ad.get('matlab_bg_bug', False))
        results = {k: r[v] for k, v in _RESULT_KEYS.items()}
        aux = {'t': t, 't_lo': data[TURBO_COLUMN].to_numpy(),
               'tfar': t, 'tfar_lo': 1000 * data[FAR_COLUMN].to_numpy()}
        return data, results, aux

    def display_data(self, data, return_dict=None, title=None, fig=None, ax=None):
        """The MATLAB ictInfo figure: TurboICT [V] and ICT Far [mV] with the
        windows and levels used. ``ax`` may be a pair of axes."""
        if data is None:
            return None, None
        import matplotlib.pyplot as plt
        # the active colour cycle (configure_plotting's palette when the
        # calling script has set it up)
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        dd = self.display_dict
        if return_dict is None:
            _, return_dict, _ = self.analyze_data(data)
        res = {v: return_dict.get(k, np.nan) for k, v in _RESULT_KEYS.items()}
        axes = ax if ax is not None and np.size(ax) == 2 else None
        fig, axes = draw_ict(data[TIME_COLUMN].to_numpy(), data[TURBO_COLUMN].to_numpy(),
                             data[FAR_COLUMN].to_numpy(), self.calibration, res,
                             fig=fig, axes=axes, title=title,
                             fontsize=dd.get('fontsize', 10),
                             figsize=dd.get('figsize', (10, 4)),
                             colors=[colors[0], colors[1], 'k'])
        if axes is not None:
            fig.set_layout_engine('constrained')
        return fig, axes

    def write_analyzed_data(self, data, analysis_dir, scan, shot_num, context=None):
        """Tab-separated trace ``<output_diagnostic>/ScanNNN_<diag>_SSS.txt``
        (time [ns], TurboICT [V], ICT Far [V])."""
        if data is None:
            return
        path = get_analysed_shot_save_path(analysis_dir, self.output_diagnostic, scan, shot_num, '.txt')
        data.to_csv(path, sep='\t', index=False, float_format='%.8e')

    def write_displayed_data(self, fig, analysis_dir, scan, shot_num):
        if fig is None:
            return
        path = get_analysed_shot_save_path(analysis_dir, self.output_diagnostic, scan, shot_num,
                                           '.png', '_disp')
        fig.savefig(path, dpi=150)

