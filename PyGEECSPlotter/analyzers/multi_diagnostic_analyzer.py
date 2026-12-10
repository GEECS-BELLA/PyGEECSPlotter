# Per-shot analyzer that consumes multiple diagnostics simultaneously.
# Designed for cases where the analysis of one diagnostic depends on data
# from another (e.g. combining VIS + NIR spectra, or normalising an image
# by a separate energy meter reading).

import warnings
from typing import Optional, Dict, Any, List, Tuple, Union

from PyGEECSPlotter.analyzers.diagnostic_analyzer import DiagnosticAnalyzer


def _is_input_list(obj):
    """True for a non-empty list / tuple of (name, ext) string pairs (the old first argument)."""
    return (isinstance(obj, (list, tuple)) and len(obj) > 0
            and all(isinstance(x, (list, tuple)) and len(x) == 2
                    and all(isinstance(v, str) for v in x) for x in obj))


def _is_analyzer_collection(obj):
    """True for a list / tuple / dict of DiagnosticAnalyzer (the old second argument)."""
    items = obj.values() if isinstance(obj, dict) else obj
    return (isinstance(obj, (list, tuple, dict)) and len(obj) > 0
            and all(isinstance(x, DiagnosticAnalyzer) for x in items))


class MultiDiagnosticAnalyzer(DiagnosticAnalyzer):
    """
    Per-shot analyzer consuming several diagnostics at once.

    Composes one ``DiagnosticAnalyzer`` per input diagnostic via
    ``sub_analyzers``; each sub-analyzer's ``diagnostic`` / ``file_ext``
    declare that input, so ``inputs`` (a list of ``(diagnostic_name,
    file_ext)`` tuples) is derived from them unless given. The base
    ``ScanDataAnalyzer._iter_shots`` detects the multi case, looks up the
    per-shot file path for each declared input from the scan's
    ``<diagnostic> file_list`` columns, and passes a dict
    ``{name: data}`` to ``analyze_data``.

    Contract for subclasses:

    - ``analyze_data(data, bg=None, context=None)`` — ``data`` is
      ``{name: per-diagnostic-data}``. ``bg`` is either ``None`` or a
      parallel dict ``{name: per-diagnostic-bg}``. Returns the standard
      3-tuple ``(combined_data, results, aux)``.

    - The subclass owns output column naming. Per-sub-analyzer scalars
      should be merged into ``results`` with explicit prefixes
      (e.g. ``'vis peak wl (nm)'``, ``'nir peak wl (nm)'``) alongside
      whatever cross-diagnostic scalars the combination produces. The
      top-level ``output_diagnostic`` then gets prefixed to every column
      by ``ScanDataAnalyzer.merge_data_frame_to_sfile`` at sfile-write time.

    - ``load_data`` is provided by default and delegates to each
      ``sub_analyzers[name].load_data(path)``. Override only if the
      multi analyzer needs cross-input information at load time.

    The argument order changed to ``(sub_analyzers, inputs=None, ...)``. The
    old order, ``(inputs, sub_analyzers, ...)`` with ``inputs`` as a list of
    ``(name, ext)`` pairs, is still accepted with a ``DeprecationWarning``.
    """

    def __init__(
        self,
        sub_analyzers: Union[List[DiagnosticAnalyzer], Dict[str, DiagnosticAnalyzer]],
        inputs: Optional[List[Tuple[str, str]]] = None,
        output_diagnostic: Optional[str] = None,
        output_file_ext: Optional[str] = None,
        analyzer_dict: Optional[Dict[str, Any]] = None,
        display_dict: Optional[Dict[str, Any]] = None,
    ):
        if _is_input_list(sub_analyzers) and _is_analyzer_collection(inputs):
            warnings.warn("MultiDiagnosticAnalyzer(inputs, sub_analyzers) is the old argument "
                          "order; use MultiDiagnosticAnalyzer(sub_analyzers, inputs=...).",
                          DeprecationWarning, stacklevel=2)
            sub_analyzers, inputs = inputs, sub_analyzers
        super().__init__(
            diagnostic=None,
            file_ext=None,
            analyzer_dict=analyzer_dict,
            display_dict=display_dict,
            output_diagnostic=output_diagnostic,
            output_file_ext=output_file_ext,
        )
        if isinstance(sub_analyzers, dict):
            self.sub_analyzers = dict(sub_analyzers)
        else:
            self.sub_analyzers = {sub.diagnostic: sub for sub in sub_analyzers}
        if inputs is None:
            missing = [type(sub).__name__ for sub in self.sub_analyzers.values()
                       if sub.diagnostic is None or sub.file_ext is None]
            if missing:
                raise ValueError(f"sub-analyzers {missing} need `diagnostic` and `file_ext` "
                                 "set, or pass `inputs` explicitly.")
            inputs = [(sub.diagnostic, sub.file_ext) for sub in self.sub_analyzers.values()]
        self.inputs = list(inputs)

    # ------------------------------------------------------------------
    # Scan-level integration
    # ------------------------------------------------------------------
    def register_with_scan(self, scan, remove_missing_files=True):
        """Add file_list / file_exists columns for every declared input."""
        for name, ext in self.inputs:
            scan.add_file_list_to_scan_data(name, ext, remove_missing_files)

    # ------------------------------------------------------------------
    # Pipeline contract
    # ------------------------------------------------------------------
    def load_data(self, paths):
        """
        Load all diagnostics for one shot.

        Parameters
        ----------
        paths : dict
            ``{diagnostic_name: file_path}`` — one entry per declared input.

        Returns
        -------
        dict
            ``{diagnostic_name: data}``. Entries with no registered
            sub-analyzer become ``None``.
        """
        out = {}
        for name, path in paths.items():
            sub = self.sub_analyzers.get(name)
            if sub is None:
                out[name] = None
            else:
                out[name] = sub.load_data(path)
        return out

    def analyze_data(self, data, bg=None, context=None):
        """
        Combine multi-diagnostic data for one shot.

        Parameters
        ----------
        data : dict
            ``{diagnostic_name: per-diagnostic-data}`` as produced by
            ``load_data``.
        bg : dict or None
            ``{diagnostic_name: per-diagnostic-bg}`` or ``None``.
        context : dict or None
            The shot's row as a dict (scan, Shotnumber, scalars, ...).

        Subclasses must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement analyze_data(data, bg, context). "
            f"`data` and `bg` are dicts keyed by diagnostic name."
        )

    # ------------------------------------------------------------------
    # Helper: pull the per-diagnostic background out of a bg dict
    # ------------------------------------------------------------------
    @staticmethod
    def _bg_for(bg, name):
        """Return ``bg[name]`` if ``bg`` is a dict and contains ``name``, else None."""
        if bg is None:
            return None
        if isinstance(bg, dict):
            return bg.get(name)
        return None

    # ------------------------------------------------------------------
    # Online analysis
    # ------------------------------------------------------------------
    def check_ready(self):
        """This analyzer's ``check_backgrounds()`` (if any), then each
        sub-analyzer's ``check_ready()``."""
        super().check_ready()
        for sub in self.sub_analyzers.values():
            if hasattr(sub, 'check_ready'):
                sub.check_ready()

    def live_payload(self, scan, shot, data, results, aux):
        """As ``DiagnosticAnalyzer.live_payload``, with one image panel per
        input whose data (in a ``{input: data}`` dict) is a 2-D image."""
        from PyGEECSPlotter.utils.live_payload import image_panel, lineout, scalars
        panels = []
        if isinstance(data, dict):
            for name, _ in self.inputs:
                panel = image_panel(name, data.get(name))
                if panel:
                    panels.append(panel)
        else:
            panel = image_panel(self.output_diagnostic or '', data, results)
            if panel:
                panels.append(panel)
        line = lineout(aux, data if not isinstance(data, dict) else None)
        return {'kind': 'shot', 'scan': scan, 'shot': shot, 'results': scalars(results),
                'images': panels, 'line': line, 'wf': line}
