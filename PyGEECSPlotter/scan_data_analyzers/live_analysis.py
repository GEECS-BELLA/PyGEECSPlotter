# Online analysis: run analyzers (and displayers) on each scan as it finishes.
#
# ScanWatcher polls a day's analysis folder for new sfiles. When a scan's
# sfile appears and stops changing, every LiveJob runs on it: analyze_scan
# (in threads unless the analyzer is not thread-safe), the results merged
# into the sfile (and optionally scans/ScanNNN/ScanDataScanNNN.txt) under a
# file lock, then the job's displayers, saved to
# <top_dir>/analysis/ScanNNN/online/<diagnostic>/.
#
# LiveShotWatcher (live_shot_analysis.py) analyses shots while a scan is still
# running instead.

import os
import re
import time
import traceback

import matplotlib.pyplot as plt

from PyGEECSPlotter.scan_data_analyzers.scan_data_analysis import ScanDataAnalyzer
import PyGEECSPlotter.utils.navigation_utils as nav_utils

ONLINE_DIR = 'online'        # analysis/ScanNNN/online/<name>/
_SFILE_RE = re.compile(r's(\d+)\.txt$')


def online_output_dir(top_dir, scan, name=None, make_dir=True):
    """``<top_dir>/analysis/ScanNNN/online[/name]``, created if ``make_dir``."""
    out = os.path.join(os.fspath(top_dir), 'analysis', f'Scan{int(scan):03d}', ONLINE_DIR)
    if name:
        out = os.path.join(out, name)
    if make_dir:
        os.makedirs(out, exist_ok=True)
    return out


def _flag(value, analyzer, key, default):
    """``value`` if set, else ``analyzer.analyzer_dict[key]``, else ``default``."""
    if value is not None:
        return value
    return getattr(analyzer, 'analyzer_dict', {}).get(key, default)


class LiveJob:
    """
    One analyzer to run on each scan, plus what to do with its results.

    Every option left as None falls back to the analyzer's ``analyzer_dict``
    flag of the old watcher (in brackets), so existing analyzers behave as
    before:

    analyzer : DiagnosticAnalyzer, ColumnMathAnalyzer or MultiDiagnosticAnalyzer
    displayers : list of ScanDisplayer
        Run after the analysis, on the scan with the new columns; each figure
        is saved to ``analysis/ScanNNN/online/<name>/`` and closed.
    write_sfile : bool [``add_columns_to_masterlog``, default True]
        Merge the results into ``analysis/sN.txt``.
    update_scan_data_file : bool [``update_scan_data_file``, default False]
        Also merge them into ``scans/ScanNNN/ScanDataScanNNN.txt``.
    use_bg : bool [``use_bg``, default False]
        Use the day's ``*<diagnostic>_averaged<ext>`` background (for a
        multi-diagnostic analyzer, one per input).
    write_analyzed, write_lineouts : bool [same keys, default False]
        Per-shot files, written to ``analysis/ScanNNN`` as by ``analyze_scan``.
    write_displayed : bool [same key, default False]
        Draw every shot's ``display_data`` figure and save it under
        ``analysis/ScanNNN/<output_diagnostic>`` (slow: one figure per shot).
    analysis_label : str [``analysis_label``]
        Appended to the result column names.
    summary_label : str
        Label in the summary file name only, ``Scan003_<diag>_online_Summary.txt``
        (default ``'online'``); None or ``''`` leaves it out.
    column_prefix : str
        Prefix of the result column names. Default: the analyzer's
        ``diagnostic`` (none for column maths), as the old watcher wrote; for
        a multi-diagnostic analyzer, its ``output_diagnostic``.
    parallel : bool
        Default: the analyzer's ``thread_safe``.
    name : str
        Output folder name. Default: ``output_diagnostic``, ``diagnostic``,
        ``friendly_name`` or the class name, whichever is set first.
    """

    def __init__(self, analyzer, displayers=(), write_sfile=None, update_scan_data_file=None,
                 use_bg=None, write_analyzed=None, write_lineouts=None, analysis_label=None,
                 column_prefix=None, parallel=None, name=None, summary_label='online',
                 write_displayed=None):
        a = analyzer
        self.analyzer = a
        self.displayers = list(displayers)
        self.write_sfile = _flag(write_sfile, a, 'add_columns_to_masterlog', True)
        self.update_scan_data_file = _flag(update_scan_data_file, a, 'update_scan_data_file', False)
        self.use_bg = _flag(use_bg, a, 'use_bg', False)
        self.write_analyzed = _flag(write_analyzed, a, 'write_analyzed', False)
        self.write_lineouts = _flag(write_lineouts, a, 'write_lineouts', False)
        self.write_displayed = _flag(write_displayed, a, 'write_displayed', False)
        self.analysis_label = _flag(analysis_label, a, 'analysis_label', None)
        self.summary_label = summary_label
        self.column_prefix = column_prefix if column_prefix is not None else (
            getattr(a, 'diagnostic', None) or getattr(a, 'output_diagnostic', None)
            if getattr(a, 'inputs', None) else getattr(a, 'diagnostic', None))
        self.parallel = getattr(a, 'thread_safe', True) if parallel is None else parallel
        self.name = name or next(
            (n for n in (getattr(a, 'output_diagnostic', None), getattr(a, 'diagnostic', None),
                         getattr(a, 'friendly_name', None)) if n),
            type(a).__name__)

    def __repr__(self):
        return (f"LiveJob({self.name}: {type(self.analyzer).__name__}, "
                f"{len(self.displayers)} displayers)")

    def bg(self, scan):
        """Background path for this scan, or None; for a multi-diagnostic
        analyzer, ``{input: path}`` (inputs with a background file)."""
        a = self.analyzer
        if not self.use_bg:
            return None
        if getattr(a, 'diagnostic', None) is None and getattr(a, 'inputs', None):
            paths = {name: scan.get_bg_file_path(name, ext) for name, ext in a.inputs}
            return {name: p for name, p in paths.items() if p} or None
        if getattr(a, 'diagnostic', None) is None:
            return None
        return scan.get_bg_file_path(a.diagnostic, a.file_ext or '.png')

    def run(self, scan, output_dir=None, write=True):
        """
        Analyse ``scan`` (a loaded ScanDataAnalyzer), write the results
        and per-shot files (if ``write`` and the job asks for them) and run
        the displayers. ``write=False`` writes nothing into the data folders
        (figures still go to ``output_dir``). Returns the results frame (or None).
        """
        a = self.analyzer
        a.register_with_scan(scan)
        results = scan.analyze_scan(
            a, bg=self.bg(scan), write_columns_to_sfile=False,
            analysis_label=self.analysis_label or '', write_analyzed=write and self.write_analyzed,
            write_lineouts=write and self.write_lineouts, parallel=self.parallel,
            display_data=write and self.write_displayed,
            write_displayed=write and self.write_displayed,
            column_prefix=self.column_prefix,
            extra_info_str=self.analysis_label or '')
        if write and results is not None:
            self.write(scan, results)
        self.display(scan, output_dir)
        return results

    def write(self, scan, results):
        """Merge ``results`` into the sfile and / or ScanData file, as configured."""
        if self.write_sfile:
            scan.merge_data_frame_to_sfile(results, self.column_prefix, overwrite_columns=True,
                                           analysis_label=self.analysis_label,
                                           summary_label=self.summary_label,
                                           provenance=self.provenance(scan),
                                           summary_name=getattr(self.analyzer, 'summary_name', None))
        if self.update_scan_data_file:
            target = os.path.join(scan.top_dir, 'scans', f'Scan{int(scan.scan):03d}',
                                  f'ScanDataScan{int(scan.scan):03d}.txt')
            if os.path.exists(target):
                scan.merge_data_frame_to_sfile(results, self.column_prefix, overwrite_columns=True,
                                               analysis_label=self.analysis_label,
                                               summary_label=self.summary_label,
                                               target_filename=target)

    def provenance(self, scan):
        """Provenance of this job's results on ``scan``, plus what the watcher
        recorded on the scan (``scan.provenance_extra``: tags, config file)."""
        from PyGEECSPlotter.utils.provenance import analysis_provenance
        extra = dict(getattr(scan, 'provenance_extra', None) or {}, job=self.name,
                     source='online (ScanWatcher)')
        return analysis_provenance(self.analyzer, scan, extra=extra)

    def display(self, scan, output_dir=None):
        """Run each displayer on ``scan``, saving to ``output_dir`` (see ``run_displayers``)."""
        run_displayers(scan, self.displayers, output_dir, registered=self.analyzer)


def run_displayers(scan, displayers, output_dir=None, registered=None):
    """
    Run each displayer on ``scan``, saving to ``output_dir`` and closing its
    figures; a failing displayer is reported, not raised. A displayer with
    its own analyzer (e.g. a reader of files a job wrote) has it registered
    with the scan first, unless it is ``registered`` already.
    """
    for displayer in displayers:
        try:
            other = getattr(displayer, 'analyzer', None)
            if other is not None and other is not registered and hasattr(other, 'register_with_scan'):
                other.register_with_scan(scan)
            fig, _ = scan.display_scan(displayer, save=True, output_dir=output_dir)
            plt.close(fig)
        except Exception:
            print(f"Displayer {type(displayer).__name__} failed on {scan.scan_label}:")
            print(traceback.format_exc())
        finally:
            for extra in getattr(displayer, 'figures', []) or []:
                plt.close(extra[-1] if isinstance(extra, tuple) else extra)


def _is_job(obj):
    """A job (``name`` + ``run``) rather than an analyzer."""
    return isinstance(obj, LiveJob) or (callable(getattr(obj, 'run', None)) and hasattr(obj, 'name')
                                        and not hasattr(obj, 'analyze_data'))


def as_jobs(jobs):
    """A list of jobs: bare analyzers are wrapped in a default LiveJob; other
    jobs (DisplayJob, AveragedBackground, ...) are kept as they are."""
    if _is_job(jobs) or hasattr(jobs, 'analyze_data'):
        jobs = [jobs]
    return [j if _is_job(j) else LiveJob(j) for j in jobs]


class ScanWatcher:
    """
    Watch a day's ``analysis`` folder and run ``jobs`` on every scan as it
    finishes (its ``sN.txt`` and ``sNinfo.txt`` written; see ``settle_s``).

    Parameters
    ----------
    experiment_dir : str or Path, optional
        Folder holding the ``Y2026`` year folders. The day watched is today's,
        re-checked every poll, so a run past midnight moves to the new day.
    jobs : list of LiveJob (or analyzers)
        Run in order on each scan; put cheap ones first.
    classifier : ScanClassifier, optional
        Instead of ``jobs``: default jobs, the extra jobs each scan tag
        (``#focus`` etc. in the scan info) brings, and day trackers updated
        after every scan (written to ``analysis/today/``).
    top_dir : str or Path, optional
        Watch this day folder instead (fixed).
    poll_s : float
        Seconds between polls of the analysis folder.
    start_scan : int, optional
        First scan to analyse. Default: only scans finishing after ``start()``.
    search_replace_filename, column_math_filename : optional
        Passed to ``load_scan_data``: a path, ``(path, parse_from)``, an
        inline list of dicts, or a list of these (format auto-detected).
    write : bool
        False: analyse and plot but write nothing into the day's folders: no
        sfile / ScanData merge, no per-shot files (for testing on real data;
        pair with ``output_dir`` to keep the figures out too).
    output_dir : str or Path, optional
        Root for the figures instead of ``analysis/ScanNNN/online/``; they go
        to ``<output_dir>/ScanNNN/<name>/``.
    settle_s : float
        A scan counts as finished when its ``sNinfo.txt`` exists (GEECS writes
        it after the sfile) and the sfile has stopped changing; if there is no
        info file, when the sfile has not changed for ``settle_s`` seconds.

    Uses polling rather than file-system events, which are unreliable on
    network shares. ``reanalyze(scans)`` runs the jobs on scans already taken.
    """

    def __init__(self, experiment_dir=None, jobs=(), top_dir=None, poll_s=2.0, start_scan=None,
                 search_replace_filename=None, column_math_filename=None, write=True,
                 output_dir=None, settle_s=30.0, classifier=None):
        from PyGEECSPlotter.scan_data_analyzers.scan_classifier import ScanClassifier
        if experiment_dir is None and top_dir is None:
            raise ValueError("Give experiment_dir (watch today's folder) or top_dir.")
        if classifier is not None and jobs:
            raise ValueError("Give jobs or a classifier, not both (put the jobs in the classifier).")
        self.experiment_dir = os.fspath(experiment_dir) if experiment_dir is not None else None
        self.fixed_top_dir = os.fspath(top_dir) if top_dir is not None else None
        self.classifier = classifier if classifier is not None else ScanClassifier(jobs)
        self.poll_s = poll_s
        self.settle_s = settle_s
        self.start_scan = start_scan
        self.search_replace_filename = search_replace_filename
        self.column_math_filename = column_math_filename
        self.write = write
        self.output_dir = os.fspath(output_dir) if output_dir is not None else None
        self.status = ''
        self._seen_days = set()         # top dirs whose earlier scans were skipped
        self.done = set()               # (top_dir, scan) analysed or skipped
        self._sizes = {}                # sfile -> (size, time first seen at that size)
        self._running = False

    # ------------------------------------------------------------------
    @property
    def top_dir(self):
        return self.fixed_top_dir or nav_utils.get_todays_top_dir(self.experiment_dir)

    @property
    def analysis_dir(self):
        return os.path.join(self.top_dir, 'analysis')

    def _log(self, message):
        self.status = message
        print(time.strftime('[%H:%M:%S] ') + message)

    @staticmethod
    def _sfiles(top_dir):
        """``{scan: path}`` for the sfiles in ``top_dir/analysis``."""
        out = {}
        try:
            with os.scandir(os.path.join(top_dir, 'analysis')) as it:
                for entry in it:
                    m = _SFILE_RE.fullmatch(entry.name)
                    if m and entry.is_file():
                        out[int(m.group(1))] = entry.path
        except FileNotFoundError:
            pass
        return out

    def poll(self):
        """
        One look at the analysis folder: run the jobs on each new sfile that
        has stopped changing since the last poll. Returns the scans analysed.
        """
        top_dir = self.top_dir
        sfiles = self._sfiles(top_dir)
        if top_dir not in self._seen_days:
            # Scans already finished when watching starts (or before
            # start_scan) are skipped.
            self._seen_days.add(top_dir)
            self.done.update((top_dir, n) for n in sfiles
                             if self.start_scan is None or n < self.start_scan)
        ran = []
        now = time.monotonic()
        for scan, path in sorted(sfiles.items()):
            if (top_dir, scan) in self.done:
                continue
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if self._sizes.get(path, (None,))[0] != size:     # new, or still being written
                self._sizes[path] = (size, now)
                continue
            # GEECS writes sNinfo.txt once sN.txt is complete; without it, wait
            # until the sfile has not changed for settle_s.
            info = os.path.join(top_dir, 'analysis', f's{scan}info.txt')
            if not os.path.exists(info) and now - self._sizes[path][1] < self.settle_s:
                continue
            self.done.add((top_dir, scan))
            self.run_scan(scan, top_dir=top_dir)
            ran.append(scan)
        return ran

    def start(self):
        """Poll until ``stop()`` or Ctrl+C."""
        self._running = True
        self._log(f"Watching {self.analysis_dir} for new scans ({self.classifier}). "
                  f"Ctrl+C to stop.")
        try:
            while self._running:
                self.poll()
                time.sleep(self.poll_s)
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            self._log("Stopped watching.")

    def stop(self):
        self._running = False

    # ------------------------------------------------------------------
    @property
    def jobs(self):
        """The default jobs (the classifier's)."""
        return self.classifier.jobs

    def today_dir(self, top_dir):
        """Folder of the day trackers: ``analysis/today`` (``<output_dir>/today`` if set)."""
        if self.output_dir is None:
            return os.path.join(top_dir, 'analysis', 'today')
        return os.path.join(self.output_dir, 'today')

    def figure_dir(self, top_dir, scan, job):
        """Where ``job``'s figures for ``scan`` go (made only when a figure is saved)."""
        if self.output_dir is None:
            return online_output_dir(top_dir, scan, job.name, make_dir=False)
        return os.path.join(self.output_dir, f'Scan{int(scan):03d}', job.name)

    def load_scan(self, scan, top_dir=None):
        """A loaded ScanDataAnalyzer for ``scan`` of ``top_dir`` (default: the watched day)."""
        top_dir = top_dir or self.top_dir
        s = ScanDataAnalyzer(sfilename=nav_utils.get_sfilename_from_top_dir(top_dir, scan))
        s.load_scan_data(search_replace_filename=self.search_replace_filename,
                         column_math_filename=self.column_math_filename)
        return s

    def run_scan(self, scan, top_dir=None):
        """Run every job on one scan. A failing job is reported and the next one runs."""
        top_dir = top_dir or self.top_dir
        label = f"Scan{int(scan):03d}"
        try:
            s = self.load_scan(scan, top_dir)
        except Exception:
            self._log(f"{label}: could not load the sfile")
            print(traceback.format_exc())
            return None
        # #aborted / #repeat / #cont: full start info from the previous scan (.ini rewritten)
        info, info_from = self.classifier.resolve_info(s, write=self.write)
        if s.aborted:
            self._log(f"{label}: no shots, skipped")
            for tracker in self.classifier.day:          # e.g. a scan sheet row
                if getattr(tracker, 'include_aborted', False):
                    try:
                        tracker.update(s, self.today_dir(top_dir), tags=[])
                    except Exception:
                        self._log(f"{label}: day tracker {tracker.name} failed")
                        print(traceback.format_exc())
            return s
        from PyGEECSPlotter.scan_data_analyzers.scan_classifier import scan_tags
        jobs, tags = self.classifier.jobs_for(s, tags=None if info is None else scan_tags(info))
        s.provenance_extra = {'tags': tags, **self.classifier.provenance()}
        if info_from is not None:
            s.provenance_extra.update(start_info=info, start_info_from=info_from)
        self._log(f"{label}: analysing ({len(jobs)} jobs"
                  + (f"; tags {' '.join('#' + t for t in tags)}" if tags else '') + ")")
        for job in jobs:
            t0 = time.monotonic()
            try:
                with s.filtered():          # each job's missing-file rules apply to it alone
                    results = job.run(s, output_dir=self.figure_dir(top_dir, scan, job),
                                      write=self.write)
                done = f"{len(results)} shots" if hasattr(results, 'columns') else 'done'
                self._log(f"{label}: {job.name}: {done} ({time.monotonic() - t0:.1f} s)")
            except Exception:
                self._log(f"{label}: {job.name} failed")
                print(traceback.format_exc())
        for tracker in self.classifier.day:
            try:
                with s.filtered():
                    tracker.update(s, self.today_dir(top_dir), tags=tags)
            except Exception:
                self._log(f"{label}: day tracker {tracker.name} failed")
                print(traceback.format_exc())
        plt.close('all')
        return s

    def reanalyze(self, scans=None, top_dir=None):
        """Run the jobs on ``scans`` (default: every sfile of the day), in order."""
        top_dir = top_dir or self.top_dir
        available = self._sfiles(top_dir)
        scans = sorted(available) if scans is None else [int(n) for n in scans]
        for scan in scans:
            if scan not in available:
                print(f"No sfile for Scan{scan:03d}; skipped.")
                continue
            self.run_scan(scan, top_dir=top_dir)


# ----------------------------------------------------------------------
# Old names (the pre-0.1 watcher), kept so existing scripts still run.
# ----------------------------------------------------------------------
class DirectoryWatcherSFile(ScanWatcher):
    """Old name: ``DirectoryWatcherSFile(experiment_dir, analyzers)``; use ``ScanWatcher``."""

    def __init__(self, experiment_dir, analyzers, search_replace_filename=None,
                 column_math_filename=None):
        super().__init__(experiment_dir=experiment_dir, jobs=analyzers,
                         search_replace_filename=search_replace_filename,
                         column_math_filename=column_math_filename)


class DirectoryWatcherSFileTester(ScanWatcher):
    """Old name: watch a fixed ``top_dir``; use ``ScanWatcher(top_dir=...)``."""

    def __init__(self, top_dir, analyzers, search_replace_filename=None,
                 column_math_filename=None):
        super().__init__(top_dir=top_dir, jobs=analyzers,
                         search_replace_filename=search_replace_filename,
                         column_math_filename=column_math_filename)


class SFileReanalyzer(ScanWatcher):
    """Old name: re-analyse a day's scans; use ``ScanWatcher(top_dir=...).reanalyze()``."""

    def __init__(self, top_dir, analyzers, search_replace_filename=None,
                 column_math_filename=None):
        super().__init__(top_dir=top_dir, jobs=analyzers,
                         search_replace_filename=search_replace_filename,
                         column_math_filename=column_math_filename)

    def analyze_all_scans(self, start_scan=0, end_scan=1000):
        scans = [n for n in self._sfiles(self.top_dir) if start_scan <= n <= end_scan]
        self.reanalyze(scans)
