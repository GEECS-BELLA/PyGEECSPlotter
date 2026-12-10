import os
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PyGEECSPlotter.displayers.scan_displayer import ScanDisplayer

# MATLAB quickE column names (sfile and ScanNNN_quickESummary.txt)
MATLAB_COLUMNS = {'TurboICT': 'TurboICT charge [pc]', 'ICTFar': 'ICTFar charge [pc]'}
CHANNELS = ('TurboICT', 'ICTFar')
MATLAB_EXIST_COLUMN = 'ICT file exist'


def read_quick_e_summary(analysis_dir, scan):
    """MATLAB's ICT columns from ``ScanNNN_quickESummary.txt`` (``%.5e``,
    more digits than the sfile) in ``analysis_dir``, indexed by shot
    number; None if the file doesn't exist."""
    path = os.path.join(analysis_dir, f'Scan{int(scan):03d}_quickESummary.txt')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep='\t').rename(columns={'shotNumber': 'Shotnumber'})
    cols = list(MATLAB_COLUMNS.values())
    if MATLAB_EXIST_COLUMN in df.columns:
        cols.append(MATLAB_EXIST_COLUMN)
    return df.set_index('Shotnumber')[cols]


class ICTMatlabCompare(ScanDisplayer):
    """
    Python (``TurboICTAnalyzer``) vs MATLAB (``fBellaICT`` via quickE) ICT
    charges for one scan, shot by shot.

    One row per channel (TurboICT, ICT Far): Python vs MATLAB scatter with
    y = x, the difference [pC] against shot number, and a stats panel
    (shots compared, median / max |difference| in pC and relative, shots
    over ``rel_tol``). With ``shot=`` and ``analyzer=``, a third row shows
    that shot's ictInfo traces, and the shot is ringed on the other panels.

    Run ``scan.analyze_scan(TurboICTAnalyzer(...), write_columns_to_sfile=False)``
    first: it puts the Python columns in ``scan.data``.

    Parameters
    ----------
    prefix : str
        Column prefix of the Python results (the analyzer's
        ``output_diagnostic``, default ``'py-ict'``).
    analysis_label : str
        The ``analysis_label`` given to ``analyze_scan``, if any.
    reference : {'auto', 'summary', 'sfile'} or DataFrame
        MATLAB values. ``'summary'`` reads ``ScanNNN_quickESummary.txt``
        (``%.5e``); ``'sfile'`` the sfile's ``TurboICT charge [pc]`` /
        ``ICTFar charge [pc]``; ``'auto'`` the summary if it exists, else the
        sfile. A DataFrame must be indexed by shot number and have those two
        columns.
    shot : int, optional
        Shot number to show the traces of (needs ``analyzer``).
    analyzer : TurboICTAnalyzer, optional
    rel_tol : float
        Relative tolerance for the "over tolerance" count (default 1e-5,
        the precision of the summary file's ``%.5e``).
    display_dict, output_subdir, timestamp_files :
        As for ``ScanDisplayer`` (``display_dict``: ``figsize``).

    Shots where either value is missing are left out. Shots MATLAB had no
    scope file for are counted as ``missing``: from its ``ICT file exist``
    column when present (their placeholder 0 is dropped), else as MATLAB 0
    with no Python value.
    """

    def __init__(
        self,
        prefix: str = 'py-ict',
        analysis_label: str = '',
        reference='auto',
        shot: Optional[int] = None,
        analyzer=None,
        rel_tol: float = 1e-5,
        display_dict: Optional[Dict[str, Any]] = None,
        output_subdir: Optional[str] = None,
        timestamp_files: bool = True,
    ):
        name = f'{prefix}_vs_matlab' + (f'_shot{int(shot):03d}' if shot is not None else '')
        super().__init__(name=name, display_dict=display_dict, output_subdir=output_subdir,
                         timestamp_files=timestamp_files)
        if shot is not None and analyzer is None:
            raise ValueError('shot= needs analyzer= to draw the traces')
        self.prefix = prefix
        self.analysis_label = analysis_label
        self.reference = reference
        self.shot = shot
        self.analyzer = analyzer
        self.rel_tol = rel_tol

    def python_column(self, channel):
        col = f'{self.prefix} {channel} charge_pC'
        return f'{col} {self.analysis_label}' if self.analysis_label else col

    def _reference(self, scan):
        ref = self.reference
        if isinstance(ref, pd.DataFrame):
            return ref, 'given'
        if ref in ('auto', 'summary'):
            summ = read_quick_e_summary(scan.analysis_dir, scan.scan)
            if summ is not None:
                return summ, 'quickESummary'
            if ref == 'summary':
                raise FileNotFoundError(f'no Scan{scan.scan:03d}_quickESummary.txt in {scan.analysis_dir}')
        missing = [c for c in MATLAB_COLUMNS.values() if c not in scan.data.columns]
        if missing:
            raise KeyError(f'MATLAB columns {missing} not in the sfile')
        cols = list(MATLAB_COLUMNS.values())
        if MATLAB_EXIST_COLUMN in scan.data.columns:
            cols.append(MATLAB_EXIST_COLUMN)
        return scan.data.set_index('Shotnumber')[cols], 'sfile'

    def compare_table(self, scan):
        """DataFrame per active shot: ``Shotnumber``, ``<ch> py``,
        ``<ch> matlab`` for each channel; and the reference source."""
        ref, source = self._reference(scan)
        d = scan.active_data
        out = pd.DataFrame({'Shotnumber': d['Shotnumber'].astype(int).to_numpy()})
        ref = ref[~ref.index.duplicated()]
        for ch in CHANNELS:
            col = self.python_column(ch)
            if col not in d.columns:
                raise KeyError(f'{col!r} not in scan.data; run analyze_scan with the analyzer first')
            out[f'{ch} py'] = pd.to_numeric(d[col], errors='coerce').to_numpy()
            out[f'{ch} matlab'] = ref[MATLAB_COLUMNS[ch]].reindex(out['Shotnumber']).to_numpy(float)
        if MATLAB_EXIST_COLUMN in ref.columns:
            # MATLAB had no scope file: its 0 is a placeholder, not a charge
            exist = ref[MATLAB_EXIST_COLUMN].reindex(out['Shotnumber']).to_numpy(float)
            out['matlab file exist'] = exist
            for ch in CHANNELS:
                out.loc[exist == 0, f'{ch} matlab'] = np.nan
        return out, source

    @staticmethod
    def stats(py, ml, rel_tol, matlab_exist=None):
        ok = np.isfinite(py) & np.isfinite(ml)
        if matlab_exist is not None:
            missing = int((matlab_exist == 0).sum())
        else:   # no 'ICT file exist' column: MATLAB writes 0 for a missing file
            missing = int((~np.isfinite(py) & (ml == 0)).sum())
        d = py[ok] - ml[ok]
        rel = np.abs(d) / np.maximum(np.abs(ml[ok]), 1e-12)
        if not ok.any():
            return dict(n=0, missing=missing)
        return dict(n=int(ok.sum()), missing=missing,
                    median_abs_pC=float(np.median(np.abs(d))), max_abs_pC=float(np.abs(d).max()),
                    median_rel=float(np.median(rel)), max_rel=float(rel.max()),
                    n_over_tol=int((rel > rel_tol).sum()))

    def display(self, scan, fig=None, ax=None):
        table, source = self.compare_table(scan)
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        nrows = 3 if self.shot is not None else 2
        figsize = self.display_dict.get('figsize', (11, 3.2 * nrows))
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        gs = fig.add_gridspec(nrows, 6)
        axes = {}
        export = {'Shotnumber': table['Shotnumber'].to_numpy()}
        stats_all = {}
        for i, ch in enumerate(CHANNELS):
            py = table[f'{ch} py'].to_numpy(float)
            ml = table[f'{ch} matlab'].to_numpy(float)
            shots = table['Shotnumber'].to_numpy()
            ok = np.isfinite(py) & np.isfinite(ml)
            exist = table['matlab file exist'].to_numpy(float) if 'matlab file exist' in table else None
            st = self.stats(py, ml, self.rel_tol, exist)
            stats_all[ch] = st
            export[f'{ch} py'], export[f'{ch} matlab'] = py, ml

            a = fig.add_subplot(gs[i, 0:2])
            a.plot(ml[ok], py[ok], '.', color=colors[0], ms=4)
            if ok.any():
                lo, hi = np.nanmin([ml[ok].min(), py[ok].min()]), np.nanmax([ml[ok].max(), py[ok].max()])
                a.plot([lo, hi], [lo, hi], '-', color='k', lw=0.8, label='y = x')
            a.set_xlabel(f'MATLAB {ch} [pC]')
            a.set_ylabel(f'Python {ch} [pC]')
            a.legend(loc='upper left', fontsize=8)

            b = fig.add_subplot(gs[i, 2:4])
            b.plot(shots[ok], py[ok] - ml[ok], '.', color=colors[1], ms=4)
            b.axhline(0, color='k', lw=0.8)
            b.set_xlabel('Shot number')
            b.set_ylabel(f'{ch} Python - MATLAB [pC]')

            c = fig.add_subplot(gs[i, 4:6])
            c.set_axis_off()
            lines = [f'{ch}  (reference: {source})', f"shots compared: {st['n']}",
                     f"MATLAB without scope file: {st['missing']}"]
            if st['n']:
                lines += [f"median |diff|: {st['median_abs_pC']:.3g} pC  ({st['median_rel']:.2e} rel)",
                          f"max |diff|: {st['max_abs_pC']:.3g} pC  ({st['max_rel']:.2e} rel)",
                          f"shots over rel. tol. {self.rel_tol:g}: {st['n_over_tol']}"]
            for k, s in enumerate(lines):
                c.text(0, 1 - k / (len(lines) - 1) * 0.9, s, transform=c.transAxes, va='top',
                       fontsize=9)
            if self.shot is not None:
                sel = shots == int(self.shot)
                for axx, x, y in ((a, ml, py), (b, shots, py - ml)):
                    axx.plot(x[sel], y[sel], 'o', mfc='none', mec=colors[2], ms=9)
            axes[ch] = (a, b, c)

        if self.shot is not None:
            t1 = fig.add_subplot(gs[2, 0:3])
            t2 = fig.add_subplot(gs[2, 3:6])
            context = scan.shot(self.shot)
            path = context[f'{self.analyzer.diagnostic} file_list'] \
                if f'{self.analyzer.diagnostic} file_list' in context else None
            data = self.analyzer.load_data(path)
            if data is not None:
                _, res, _ = self.analyzer.analyze_data(data, context=context)
                self.analyzer.display_data(data, return_dict=res, fig=fig, ax=(t1, t2))
                row = table[table['Shotnumber'] == int(self.shot)]
                if len(row):
                    t1.set_title(f"TurboICT: py {row['TurboICT py'].iloc[0]:.4g} / "
                                 f"MATLAB {row['TurboICT matlab'].iloc[0]:.4g} pC", fontsize=9)
                    t2.set_title(f"ICT Far: py {row['ICTFar py'].iloc[0]:.4g} / "
                                 f"MATLAB {row['ICTFar matlab'].iloc[0]:.4g} pC", fontsize=9)
            axes['traces'] = (t1, t2)

        title = 'ICT: Python vs MATLAB' + (f', shot {self.shot}' if self.shot is not None else '')
        fig.suptitle(scan.scan_data_title(title))
        self.last_export = export
        self.last_stats = stats_all
        return fig, axes
