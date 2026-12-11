from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from PyGEECSPlotter.displayers.scan_displayer import ScanDisplayer
from PyGEECSPlotter.navigation_utils import scan_parameter_with_alias


# White -> blue -> red -> yellow: faint shots stay readable on a white page,
# and the white floor makes the circular crop look clean.
SPIRAL_CMAP = LinearSegmentedColormap.from_list(
    'spiral_white_hot',
    ['#ffffff', '#c8c8f0', '#3a3ad0', '#1a1a8c', '#c0106a', '#ff2a00', '#ffb000', '#ffff60'],
)


class SpiralScanGallery(ScanDisplayer):
    """
    Every shot of a 2-D (e.g. spiral) scan, drawn at the scan position it was
    taken at.

    Each scan step (one value of ``step_column``, by default the bin number)
    becomes one framed cell. The cells are laid out on a grid whose columns
    are the distinct ``x_parameter`` positions and whose rows are the
    distinct ``y_parameter`` positions, so the figure reads like a map of
    the scan. Inside each cell the step's shots are tiled ``shots_ncols``
    wide. Arrows join the cells in step order, so the spiral path is
    visible, and a circle marks the first step. All shots share one colour
    scale and one colour bar.

    Filtering is done on the scan beforehand (``scan.filter_scan_data``):
    only ``scan.active_data`` is drawn.

    Parameters
    ----------
    analyzer : DiagnosticAnalyzer
        Per-shot analyzer whose analyzed ``data`` is a 2-D image.
    x_parameter, y_parameter : str
        Scalar columns giving each shot's position (an alias name is
        accepted, as for the scan parameter). Each step's position is the
        median over its shots, so readback columns work as well as setpoints.
    bg : optional
        Background spec forwarded to the per-shot pipeline.
    step_column : str, optional
        Column that numbers the scan steps, in scan order. Default
        ``'temp Bin number'``.
    shots_ncols : int, optional
        Shots per row inside each cell. Default 4.
    max_shots_per_step : int, optional
        Show at most this many shots per step (the first ones). Default all.
    position_tol : float or (float, float), optional
        Step positions closer than this are treated as the same grid column
        (x) / row (y). One value for both axes, or ``(x_tol, y_tol)``.
        Default: a quarter of the largest gap between neighbouring step
        positions on that axis, which suits a regular grid; pass it
        explicitly for an irregular one.
    crop_circle : (x0, y0, r), optional
        Circle in image pixels (column, row, radius). Each image is cropped
        to the circle's bounding square and the circle drawn dashed.
    mask_outside_circle : bool, optional
        With ``crop_circle``, blank the pixels outside the circle. Default
        False.
    invert_x, invert_y : bool, optional
        Put the largest x on the left / the largest y at the bottom.
        Default: x increases rightwards, y upwards.
    show_path : bool, optional
        Draw the arrows and start marker. Default True.
    display_dict : dict, optional
        ``figsize``, ``cmap`` (default a white-floored ``SPIRAL_CMAP``),
        ``vmin`` (default 0), ``vmax`` (default 99.9th percentile over all
        shots), ``origin`` (default ``'lower'``), ``xlabel``, ``ylabel``,
        ``cbar_label``, ``x_short`` / ``y_short`` (axis names in the cell
        titles, default the column names), ``shot_inch`` (size of one shot thumbnail, default
        1.0), ``value_fmt`` (format for position values, default ``'{:.3g}'``).
    name, output_subdir, timestamp_files :
        As for ``ScanDisplayer``.

    Notes
    -----
    Creates its own figure; ``fig`` / ``ax`` arguments are ignored. Every
    active shot is loaded and analyzed once. If two steps land on the same
    grid cell (the path revisits a position) their shots are shown together
    in that cell and a warning is printed.
    """

    def __init__(
        self,
        analyzer,
        x_parameter: str,
        y_parameter: str,
        bg=None,
        step_column: str = 'temp Bin number',
        shots_ncols: int = 4,
        max_shots_per_step: Optional[int] = None,
        position_tol=None,
        crop_circle: Optional[Tuple[float, float, float]] = None,
        mask_outside_circle: bool = False,
        invert_x: bool = False,
        invert_y: bool = False,
        show_path: bool = True,
        display_dict: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        output_subdir: Optional[str] = None,
        timestamp_files: bool = True,
    ):
        if name is None:
            name = f"{analyzer.output_diagnostic or analyzer.diagnostic}_spiral_gallery"
        super().__init__(name=name, display_dict=display_dict,
                         output_subdir=output_subdir, timestamp_files=timestamp_files)
        self.analyzer = analyzer
        self.x_parameter = x_parameter
        self.y_parameter = y_parameter
        self.bg = bg
        self.step_column = step_column
        self.shots_ncols = int(shots_ncols)
        self.max_shots_per_step = max_shots_per_step
        self.position_tol = position_tol
        self.crop_circle = crop_circle
        self.mask_outside_circle = mask_outside_circle
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.show_path = show_path

    # ------------------------------------------------------------------
    # Steps and grid positions
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_column(name, data):
        if name in data.columns:
            return name
        alias = name.split(' Alias:')[-1]   # load_scan_data keeps only the alias
        if alias in data.columns:
            return alias
        col = scan_parameter_with_alias(name, data)
        if col not in data.columns:
            raise KeyError(f"Column {name!r} not in active_data.")
        return col

    @staticmethod
    def _cluster(values, tol):
        """Grid index of each value: sorted values closer than ``tol`` share an index."""
        values = np.asarray(values, float)
        order = np.argsort(values)
        sorted_vals = values[order]
        if tol is None:
            gaps = np.diff(sorted_vals)
            tol = 0.25 * gaps.max() if gaps.size and gaps.max() > 0 else 0.0
        idx = np.zeros(len(values), int)
        centres = [[sorted_vals[0]]] if len(values) else []
        k = 0
        for j in range(1, len(sorted_vals)):
            if sorted_vals[j] - sorted_vals[j - 1] > tol:
                k += 1
                centres.append([])
            centres[k].append(sorted_vals[j])
            idx[order[j]] = k
        return idx, np.array([np.mean(c) for c in centres])

    def _collect_steps(self, scan):
        """
        One dict per occupied grid cell, in path order:
        ``{'steps', 'x', 'y', 'row', 'col', 'positions'}`` where ``positions``
        are row positions into ``active_data``.
        """
        active = scan.active_data
        if len(active) == 0:
            raise RuntimeError("No active shots to display.")
        if self.step_column not in active.columns:
            raise KeyError(
                f"{self.step_column!r} not in active_data; call scan.rebin(...) "
                "or pass step_column."
            )
        xcol = self._resolve_column(self.x_parameter, active)
        ycol = self._resolve_column(self.y_parameter, active)
        self._xcol, self._ycol = xcol, ycol

        step_vals = active[self.step_column].to_numpy()
        steps = np.unique(step_vals)
        xs, ys, positions = [], [], []
        for s in steps:
            pos = np.where(step_vals == s)[0]
            if self.max_shots_per_step is not None:
                pos = pos[:int(self.max_shots_per_step)]
            positions.append(pos)
            xs.append(np.nanmedian(active[xcol].to_numpy(float)[pos]))
            ys.append(np.nanmedian(active[ycol].to_numpy(float)[pos]))

        tol = self.position_tol
        x_tol, y_tol = (tol, tol) if not isinstance(tol, (tuple, list)) else tol
        xi, x_centres = self._cluster(xs, x_tol)
        yi, y_centres = self._cluster(ys, y_tol)
        n_cols, n_rows = len(x_centres), len(y_centres)

        cols = (n_cols - 1 - xi) if self.invert_x else xi
        rows = yi if self.invert_y else (n_rows - 1 - yi)  # row 0 is the top

        cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
        order: List[Tuple[int, int]] = []
        for k, s in enumerate(steps):
            key = (int(rows[k]), int(cols[k]))
            if key in cells:
                print(f"SpiralScanGallery: step {s} revisits the cell of step(s) "
                      f"{cells[key]['steps']}; showing them together.")
                cells[key]['steps'].append(s)
                cells[key]['positions'] = np.concatenate([cells[key]['positions'], positions[k]])
            else:
                cells[key] = {'steps': [s], 'x': x_centres[xi[k]], 'y': y_centres[yi[k]],
                              'row': key[0], 'col': key[1], 'positions': positions[k]}
            order.append(key)

        col_values = x_centres[::-1] if self.invert_x else x_centres
        row_values = y_centres if self.invert_y else y_centres[::-1]
        return cells, order, col_values, row_values

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------
    def _crop(self, img):
        if self.crop_circle is None:
            return img, None
        x0, y0, r = self.crop_circle
        c0, c1 = int(np.floor(x0 - r)), int(np.ceil(x0 + r)) + 1
        r0, r1 = int(np.floor(y0 - r)), int(np.ceil(y0 + r)) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, img.shape[1]), min(r1, img.shape[0])
        out = np.array(img[r0:r1, c0:c1], dtype=float)
        circle = (x0 - c0, y0 - r0, r)
        if self.mask_outside_circle:
            yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]]
            out[(xx - circle[0]) ** 2 + (yy - circle[1]) ** 2 > r ** 2] = np.nan
        return out, circle

    def _load_images(self, scan, cells):
        """Analyze every shown shot once; returns ``{position: (shot, image)}``."""
        active = scan.active_data
        all_pos = np.unique(np.concatenate([c['positions'] for c in cells.values()]))
        rows = active.iloc[all_pos]
        images = {}
        for pos, (context, data, _, _) in zip(
            all_pos,
            scan._iter_shots(self.analyzer, bg=self.bg, show_progress=True, rows=rows),
        ):
            shot = context.get('Shotnumber', pos)
            img = None
            if data is not None:
                img = np.asarray(data, dtype=float)
                if img.ndim != 2:
                    raise ValueError(
                        f"SpiralScanGallery needs 2-D images; shot {shot} gave shape {img.shape}."
                    )
            images[int(pos)] = (int(shot), img)
        return images

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    def display(self, scan, fig=None, ax=None):
        dd = self.display_dict
        cells, order, col_values, row_values = self._collect_steps(scan)
        images = self._load_images(scan, cells)

        cropped = {}
        for pos, (shot, img) in images.items():
            cropped[pos] = (shot, *self._crop(img)) if img is not None else (shot, None, None)

        finite = [im[np.isfinite(im)] for _, im, _ in cropped.values() if im is not None]
        finite = [f for f in finite if f.size]
        vmin = dd.get('vmin', 0)
        vmax = dd.get('vmax')
        if vmax is None:
            vmax = float(np.percentile(np.concatenate(finite), 99.9)) if finite else 1.0

        # --- layout, in inches so margins don't depend on the grid size ---
        n_rows, n_cols = len(row_values), len(col_values)
        ncs = self.shots_ncols
        max_shots = max(len(c['positions']) for c in cells.values())
        nrs = int(np.ceil(max_shots / ncs))
        shot_in = dd.get('shot_inch', 1.0)
        cell_w, cell_h = ncs * shot_in, nrs * shot_in
        gap_w, gap_h = 0.5, 0.55
        left, right, bottom, top = 1.4, 1.5, 1.1, 0.9
        fig_w = left + right + n_cols * cell_w + (n_cols - 1) * gap_w
        fig_h = bottom + top + n_rows * cell_h + (n_rows - 1) * gap_h
        figsize = dd.get('figsize', (fig_w, fig_h))
        sx, sy = figsize[0] / fig_w, figsize[1] / fig_h  # honour an explicit figsize
        fig = plt.figure(figsize=figsize)

        def cell_box(row, col):
            """(x0, y0, w, h) of a cell in figure fraction."""
            x0 = (left + col * (cell_w + gap_w)) * sx / figsize[0]
            y0 = 1 - (top + row * (cell_h + gap_h) + cell_h) * sy / figsize[1]
            return x0, y0, cell_w * sx / figsize[0], cell_h * sy / figsize[1]

        cmap = dd.get('cmap', SPIRAL_CMAP)
        cmap = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap.copy()
        cmap.set_bad('white')
        origin = dd.get('origin', 'lower')
        mappable = None
        export_shots, export_steps, export_images = [], [], []

        for (row, col), cell in cells.items():
            x0, y0, w, h = cell_box(row, col)
            pw, ph = w / ncs, h / nrs
            for k, pos in enumerate(cell['positions']):
                shot, img, circle = cropped[int(pos)]
                export_shots.append(shot)
                export_steps.append(cell['steps'][0])
                export_images.append(img)
                r, c = divmod(k, ncs)
                a = fig.add_axes([x0 + c * pw, y0 + h - (r + 1) * ph, pw, ph])
                a.set_axis_off()
                if img is None:
                    a.text(0.5, 0.5, 'no data', ha='center', va='center',
                           fontsize=6, color='0.5', transform=a.transAxes)
                    continue
                mappable = a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax,
                                    origin=origin, interpolation='nearest')
                if circle is not None:
                    a.add_patch(Circle(circle[:2], circle[2], fill=False, ls='--',
                                       lw=0.6, color='0.3'))
                a.text(0.03, 0.97, str(shot), ha='left', va='top', fontsize=5,
                       color='0.35', transform=a.transAxes)

        # --- overlay for frames, titles, path, tick values and labels ---
        ov = fig.add_axes([0, 0, 1, 1], zorder=10)
        ov.set_axis_off()
        ov.set_xlim(0, 1)
        ov.set_ylim(0, 1)
        fmt = dd.get('value_fmt', '{:.3g}')
        xshort = dd.get('x_short', self._short(self._xcol))
        yshort = dd.get('y_short', self._short(self._ycol))

        for (row, col), cell in cells.items():
            x0, y0, w, h = cell_box(row, col)
            ov.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=0.8, ec='0.6'))
            shots = [cropped[int(p)][0] for p in cell['positions']]
            steps = ', '.join(str(int(s)) for s in cell['steps'])
            span = f'{min(shots)}–{max(shots)}' if shots else '–'
            ov.text(x0 + w / 2, y0 + h + 0.004, f'step {steps} · {xshort} {fmt.format(cell["x"])}, '
                    f'{yshort} {fmt.format(cell["y"])} · shots {span}',
                    ha='center', va='bottom', fontsize=7)

        for col, v in enumerate(col_values):
            x0, _, w, _ = cell_box(0, col)
            ov.text(x0 + w / 2, (bottom * 0.65) * sy / figsize[1], fmt.format(v),
                    ha='center', va='center', fontsize=9)
        for row, v in enumerate(row_values):
            _, y0, _, h = cell_box(row, 0)
            ov.text((left * 0.55) * sx / figsize[0], y0 + h / 2, fmt.format(v),
                    ha='center', va='center', fontsize=9)

        x_lo, _, _, _ = cell_box(0, 0)
        x_hi = sum(cell_box(0, n_cols - 1)[::2])
        _, y_lo, _, _ = cell_box(n_rows - 1, 0)
        y_hi = sum(cell_box(0, 0)[1::2])
        xlabel = dd.get('xlabel', self._xcol + ('  (increasing to the left)' if self.invert_x else ''))
        ylabel = dd.get('ylabel', self._ycol + ('  (increasing downwards)' if self.invert_y else ''))
        ov.text((x_lo + x_hi) / 2, (bottom * 0.2) * sy / figsize[1], xlabel,
                ha='center', va='center', fontsize=10)
        ov.text((left * 0.15) * sx / figsize[0], (y_lo + y_hi) / 2, ylabel,
                ha='center', va='center', rotation=90, fontsize=10)

        if self.show_path:
            centres = []
            for row, col in order:
                x0, y0, w, h = cell_box(row, col)
                centres.append((x0 + w / 2, y0 + h / 2))
            for p, q in zip(centres[:-1], centres[1:]):
                if p == q:
                    continue
                ov.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12,
                                             lw=1.6, color='0.3', alpha=0.85,
                                             shrinkA=8, shrinkB=8))
            if centres:
                cx, cy = centres[0]
                ov.plot(cx, cy, 'o', ms=12, mfc='white', mec='k', mew=1.5)
                ov.text(cx, cy - 0.025, 'start', ha='center', va='top', fontsize=8)

        if mappable is not None:
            cax = fig.add_axes([1 - (right * 0.6) * sx / figsize[0], y_lo + 0.15 * (y_hi - y_lo),
                                0.15 * sx / figsize[0], 0.7 * (y_hi - y_lo)])
            fig.colorbar(mappable, cax=cax, label=dd.get('cbar_label', 'counts (shared scale)'))

        diag = self.analyzer.output_diagnostic or self.analyzer.diagnostic
        fig.suptitle(scan.scan_data_title(f'{diag} · every shot at its scan position'),
                     y=1 - (top * 0.35) * sy / figsize[1], fontsize=11)

        self.last_export = self._build_export(cells, order, col_values, row_values,
                                              export_shots, export_steps, export_images,
                                              vmin, vmax)
        return fig, ov

    def _short(self, column):
        """Column name without an ``' Alias:...'`` tail, for cell titles."""
        return column.split(' Alias:')[-1] if ' Alias:' in column else column

    @staticmethod
    def _build_export(cells, order, col_values, row_values, shots, steps, images, vmin, vmax):
        shapes = {im.shape for im in images if im is not None}
        if len(shapes) == 1 and all(im is not None for im in images):
            stack = np.stack(images, axis=0)
        else:
            stack = np.empty(len(images), dtype=object)
            for k, im in enumerate(images):
                stack[k] = im
        path_cells = np.asarray(order, dtype=int).reshape(-1, 2)
        return {
            'shotnumbers': np.asarray(shots, dtype=int),
            'shot_steps': np.asarray(steps, dtype=float),
            'images': stack,
            'path_cells': path_cells,              # (row, col) per step, in step order
            'col_values': np.asarray(col_values),  # x position of each grid column
            'row_values': np.asarray(row_values),  # y position of each grid row (top first)
            'vmin': vmin,
            'vmax': vmax,
        }
