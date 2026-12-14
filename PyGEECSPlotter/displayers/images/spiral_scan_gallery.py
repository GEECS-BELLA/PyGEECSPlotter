from typing import Optional, Dict, Any, List, Tuple, Iterable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

from PyGEECSPlotter.displayers.scan_displayer import ScanDisplayer
from PyGEECSPlotter.utils.navigation_utils import scan_parameter_with_alias


# White -> blue -> red -> yellow: faint shots stay readable on a white page.
SPIRAL_CMAP = LinearSegmentedColormap.from_list(
    'spiral_white_hot',
    ['#ffffff', '#c8c8f0', '#3a3ad0', '#1a1a8c', '#c0106a', '#ff2a00', '#ffb000', '#ffff60'],
)


class SpiralScanGallery(ScanDisplayer):
    """
    Every shot of a 2-D (e.g. spiral) scan, drawn at the scan position it was
    taken at.

    Each scan step (bin, ``temp Bin number``) becomes one framed cell. The
    cells are laid out on a grid whose columns are the distinct
    ``x_parameter`` positions and whose rows are the distinct
    ``y_parameter`` positions, so the figure reads like a map of the scan.
    Inside each cell the bin's shots are tiled in a grid chosen from the
    images' pixel shape so that the cell is as square as possible (see
    ``ncols``). Arrows join the cells in bin order, so the spiral path is
    visible, and a circle marks the first bin. All shots share one colour
    scale and one colour bar.

    Only the selected shots (``scan.active_data``) are drawn: filter the
    scan beforehand (``scan.filter(...)`` etc.). To show part of each image,
    give the analyzer an ROI, e.g. ``ImageAnalyzer(diag, '.png',
    analyzer_dict={'pipeline': [('roi', {'roi': [r0, r1, c0, c1]})]})``.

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
    bins : iterable of int, optional
        Bins to draw, in path order. Default: every bin among the selected
        shots (``scan.bins()``), in order.
    max_shots_per_bin : int, optional
        Show at most this many shots per bin (the first ones). Default all.
    position_tol : float or (float, float), optional
        Step positions closer than this are treated as the same grid column
        (x) / row (y). One value for both axes, or ``(x_tol, y_tol)``.
        Default: a quarter of the largest gap between neighbouring step
        positions on that axis, which suits a regular grid; pass it
        explicitly for an irregular one.
    label_fmt : str, optional
        Format of the position values in the cell titles and on the axes.
        Default ``'{:.4g}'``.
    ncols : int, optional
        Shots per row inside each cell. Default None: chosen automatically,
        from the most shots in any bin and the images' median height / width,
        so that each cell is as close to square as possible. All cells use
        the same grid.
    invert_x, invert_y : bool, optional
        Put the largest x on the left / the largest y at the bottom.
        Default: x increases rightwards, y upwards.
    show_path : bool, optional
        Draw the arrows and start marker, in the gaps between the cells
        (which are widened for them). Default True.
    display_dict : dict, optional
        ``figsize``, ``cmap`` (default a white-floored ``SPIRAL_CMAP``),
        ``vmin`` (default 0), ``vmax`` (default 99.9th percentile over all
        shots), ``origin`` (default ``'lower'``), ``xlabel``, ``ylabel``,
        ``cbar_label``, ``x_short`` / ``y_short`` (axis names in the cell
        titles, default the column names), ``shot_inch`` (longer side of one shot thumbnail,
        default 1.0; the other side follows the images' shape).
    output_subdir, timestamp_files :
        As for ``ScanDisplayer``. The name (and so the file name) is
        ``'<diagnostic>_spiral_gallery'``.

    Notes
    -----
    Creates its own figure; ``fig`` / ``ax`` arguments are ignored. Every
    active shot is loaded and analyzed once. If two bins land on the same
    grid cell (the path revisits a position) their shots are shown together
    in that cell and a warning is printed.
    """

    def __init__(
        self,
        analyzer,
        x_parameter: str,
        y_parameter: str,
        bg=None,
        bins: Optional[Iterable[int]] = None,
        max_shots_per_bin: Optional[int] = None,
        position_tol=None,
        label_fmt: str = '{:.4g}',
        ncols: Optional[int] = None,
        invert_x: bool = False,
        invert_y: bool = False,
        show_path: bool = True,
        display_dict: Optional[Dict[str, Any]] = None,
        output_subdir: Optional[str] = None,
        timestamp_files: bool = True,
    ):
        name = f"{analyzer.output_diagnostic or analyzer.diagnostic}_spiral_gallery"
        super().__init__(name=name, display_dict=display_dict,
                         output_subdir=output_subdir, timestamp_files=timestamp_files)
        self.analyzer = analyzer
        self.x_parameter = x_parameter
        self.y_parameter = y_parameter
        self.bg = bg
        self.bins = None if bins is None else [int(b) for b in bins]
        self.max_shots_per_bin = max_shots_per_bin
        self.position_tol = position_tol
        self.label_fmt = label_fmt
        self.ncols = None if ncols is None else int(ncols)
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
        xcol = self._resolve_column(self.x_parameter, active)
        ycol = self._resolve_column(self.y_parameter, active)
        self._xcol, self._ycol = xcol, ycol

        steps, xs, ys, positions = [], [], [], []
        for b, rows in scan.iter_bins(self.bins):
            if len(rows) == 0:
                continue
            pos = active.index.get_indexer(rows.index)      # positions into active_data
            if self.max_shots_per_bin is not None:
                pos = pos[:int(self.max_shots_per_bin)]
            steps.append(b)
            positions.append(pos)
            xs.append(np.nanmedian(active[xcol].to_numpy(float)[pos]))
            ys.append(np.nanmedian(active[ycol].to_numpy(float)[pos]))

        if not steps:
            raise RuntimeError("None of the requested bins has selected shots.")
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
                print(f"SpiralScanGallery: bin {s} revisits the cell of bin(s) "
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

        finite = [im[np.isfinite(im)] for _, im in images.values() if im is not None]
        finite = [f for f in finite if f.size]
        vmin = dd.get('vmin', 0)
        vmax = dd.get('vmax')
        if vmax is None:
            vmax = float(np.percentile(np.concatenate(finite), 99.9)) if finite else 1.0

        # --- layout, in inches so margins don't depend on the grid size ---
        n_rows, n_cols = len(row_values), len(col_values)
        max_shots = max(len(c['positions']) for c in cells.values())
        aspect = self._image_aspect(im for _, im in images.values())
        ncs, nrs = self._shot_grid(max_shots, aspect, self.ncols)
        # shot_inch is a thumbnail's longer side; the other follows the images' shape
        shot_in = dd.get('shot_inch', 1.0)
        thumb_w, thumb_h = (shot_in, shot_in * aspect) if aspect <= 1 else (shot_in / aspect, shot_in)
        cell_w, cell_h = ncs * thumb_w, nrs * thumb_h
        # the path arrows run in the gaps, so leave them room
        gap_w, gap_h = (0.8, 0.9) if self.show_path else (0.5, 0.55)
        title_h = 0.2       # band above each box holding its title (inches)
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
                shot, img = images[int(pos)]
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
                a.text(0.03, 0.97, str(shot), ha='left', va='top', fontsize=5,
                       color='0.35', transform=a.transAxes)

        # --- overlay for frames, titles, path, tick values and labels ---
        ov = fig.add_axes([0, 0, 1, 1], zorder=10)
        ov.set_axis_off()
        ov.set_xlim(0, 1)
        ov.set_ylim(0, 1)
        fmt = self.label_fmt
        xshort = dd.get('x_short', self._short(self._xcol))
        yshort = dd.get('y_short', self._short(self._ycol))

        for (row, col), cell in cells.items():
            x0, y0, w, h = cell_box(row, col)
            ov.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=0.8, ec='0.6'))
            shots = [images[int(p)][0] for p in cell['positions']]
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
            # Work in inches so the geometry isn't skewed by the figure's
            # aspect. Each arrow runs from the edge of one box to the edge of
            # the next (the title band above a box counts as part of it), so
            # it stays in the gaps and covers no shots.
            fw, fh = figsize

            def box_in(row, col):
                x0, y0, w, h = cell_box(row, col)
                return (x0 * fw, y0 * fh, (x0 + w) * fw, (y0 + h) * fh + title_h * sy)

            def centre_in(row, col):
                x0, y0, w, h = cell_box(row, col)
                return np.array([(x0 + w / 2) * fw, (y0 + h / 2) * fh])

            def exit_point(c, d, box):
                """Where the ray from c along d leaves box (x0, y0, x1, y1)."""
                ts = []
                for k, (lo, hi) in enumerate(((box[0], box[2]), (box[1], box[3]))):
                    if d[k] > 0:
                        ts.append((hi - c[k]) / d[k])
                    elif d[k] < 0:
                        ts.append((lo - c[k]) / d[k])
                return c + min(ts) * d

            segments = []
            for a, b in zip(order[:-1], order[1:]):
                if a == b:
                    continue
                p, q = centre_in(*a), centre_in(*b)
                d = q - p
                tail = exit_point(p, d, box_in(*a))
                head = exit_point(q, -d, box_in(*b))
                segments.append((tail, head))
            start = None
            if segments:
                # start marker just outside the first box, the first arrow beyond it
                tail, head = segments[0]
                u = (head - tail) / np.linalg.norm(head - tail)
                start = tail + 0.14 * u
                segments[0] = (start + 0.1 * u, head)
            for tail, head in segments:
                ov.add_patch(FancyArrowPatch((tail[0] / fw, tail[1] / fh),
                                             (head[0] / fw, head[1] / fh),
                                             arrowstyle='-|>', mutation_scale=24, lw=3.2,
                                             color='0.25', shrinkA=4, shrinkB=4))
            if start is not None:
                cx, cy = start[0] / fw, start[1] / fh
                ov.plot(cx, cy, 'o', ms=13, mfc='white', mec='k', mew=1.8, zorder=12)
                ov.text(cx, cy - 0.15 * sy / fh, 'start', ha='center', va='top', fontsize=8)

        if mappable is not None:
            # as tall as the grid of boxes
            cax = fig.add_axes([1 - (right * 0.6) * sx / figsize[0], y_lo,
                                0.15 * sx / figsize[0], y_hi - y_lo])
            fig.colorbar(mappable, cax=cax, label=dd.get('cbar_label', 'counts (shared scale)'))

        diag = self.analyzer.output_diagnostic or self.analyzer.diagnostic
        fig.suptitle(scan.scan_data_title(diag),
                     y=1 - (top * 0.35) * sy / figsize[1], fontsize=11)

        self.last_export = self._build_export(cells, order, col_values, row_values,
                                              export_shots, export_steps, export_images,
                                              vmin, vmax)
        return fig, ov

    @staticmethod
    def _image_aspect(images):
        """Median height / width (pixels) of the images; 1 if there are none."""
        ratios = [im.shape[0] / im.shape[1] for im in images
                  if im is not None and im.ndim == 2 and im.shape[1] > 0 and im.shape[0] > 0]
        return float(np.median(ratios)) if ratios else 1.0

    @staticmethod
    def _shot_grid(n_shots, aspect, ncols=None):
        """
        ``(ncols, nrows)`` of the thumbnails in a cell holding ``n_shots``
        images of height / width ``aspect``. With ``ncols`` given, that many
        columns. Otherwise the number of columns that makes the cell closest
        to square; ties go to fewer empty slots, then to more columns.
        """
        n_shots = max(int(n_shots), 1)
        if ncols is not None:
            ncols = max(1, int(ncols))
            return ncols, int(np.ceil(n_shots / ncols))

        def score(nc):
            nr = int(np.ceil(n_shots / nc))
            squareness = abs(np.log(nc / (nr * aspect)))   # cell width / height, log
            return (round(squareness, 9), nc * nr - n_shots, -nc)

        best = min(range(1, n_shots + 1), key=score)
        return best, int(np.ceil(n_shots / best))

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
