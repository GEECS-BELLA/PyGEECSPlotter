"""Read NI Vision (Vision Assistant / IMAQ) spatial calibrations.

Vision Assistant saves a calibration as a PNG of the calibration target with
the calibration in extra PNG chunks. Both kinds used at BELLA reduce to
matching pixel / real-world point pairs plus a unit, which is what a
perspective correction needs (see ``analysis_2d_utils.perspective_correct``):

- "user points": N (usually 4) hand-picked reference points;
- "grid": a printed dot grid; every detected dot's centroid and grid position.

NI does not document this format. The layout below was reverse-engineered
from the calibration files at BELLA (59 PNGs, 2026-12). How it was checked,
what is not decoded, and how to find the data again if a file doesn't fit
are in the pygeecsplotter-dev skill's references/perspective-correction.md.

Layout of the ``@NI Vision Calibration Parameters@`` tEXt value (big-endian):

- uint16 at 0: calibration type (1 = user points, 2 = grid).
- uint32 at 20: number of points N.
- float64 (x, y) at 38 + 30*k: image point k, in pixels (pixel centres are
  integers, (0, 0) the top-left pixel).
- uint32 at 24 + 30*N: number of real-world points (= N).
- float32 (x, y) at 28 + 30*N + 8*k: real-world point k.

The unit is byte 8 of the ``unIt`` chunk (NI's IMAQ unit enum); files saved
without one have no unit.

For a grid calibration (type 2) the tEXt value holds the dot spacing as
float32 (dx, dy) at 30 and the unit as uint32 at 38. The ``niEi`` chunk
(uint32 length, b'NIIMAQ', then zlib data) decompresses to a block whose
little-endian part at byte 754 (a fixed offset seen in every file, not a
parsed field) is: uint32 N, N float64 (x, y) dot centroids
in pixels, uint32 N, N float64 (x, y) dot positions in grid units (multiples
of the spacing). NI's own fitted distortion model is not read; fit one to the
dots instead.
"""

import os
import struct
import zlib
from functools import lru_cache

import numpy as np

# NI IMAQ calibration unit enum -> unit name
NI_UNITS = {0: None, 1: 'angstrom', 2: 'um', 3: 'mm', 4: 'cm', 5: 'm', 6: 'km',
            7: 'microinch', 8: 'inch', 9: 'foot', 10: 'nautical mile',
            11: 'ground mile', 12: 'step'}

# length units -> mm
_LENGTH_IN_MM = {'angstrom': 1e-7, 'nm': 1e-6, 'um': 1e-3, 'micron': 1e-3, 'microns': 1e-3,
                 'mm': 1.0, 'cm': 10.0, 'm': 1e3, 'km': 1e6, 'microinch': 2.54e-5,
                 'inch': 25.4, 'in': 25.4, 'inches': 25.4, 'foot': 304.8, 'ft': 304.8}

_CAL_TYPES = {1: 'user_points', 2: 'grid'}
_PARAMS_KEY = b'@NI Vision Calibration Parameters@'
# where the dot list starts in a grid calibration's decompressed niEi chunk
_GRID_POINTS_OFFSET = 754


def length_scale(from_units, to_units):
    """Factor that converts a length in `from_units` to `to_units` (e.g. 'inch' -> 'mm' = 25.4)."""
    try:
        return _LENGTH_IN_MM[from_units] / _LENGTH_IN_MM[to_units]
    except KeyError as err:
        raise ValueError(f"unknown length unit {err.args[0]!r}; known: "
                         f"{sorted(_LENGTH_IN_MM)}") from None


def _png_chunks(path):
    """{chunk type: [chunk data, ...]} of a PNG, without the image data."""
    with open(path, 'rb') as f:
        if f.read(8) != b'\x89PNG\r\n\x1a\n':
            raise ValueError(f"{path} is not a PNG file")
        chunks = {}
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            n, kind = struct.unpack('>I4s', head)
            kind = kind.decode('latin1')
            if kind == 'IDAT':
                f.seek(n + 4, os.SEEK_CUR)
                continue
            chunks.setdefault(kind, []).append(f.read(n))
            f.read(4)                                   # CRC
            if kind == 'IEND':
                break
    return chunks


def read_ni_calibration(path):
    """
    Read an NI Vision calibration (user points or dot grid) from a PNG.

    Returns a dict: ``image_points`` (N, 2) pixel (x, y), ``world_points``
    (N, 2) real-world (x, y), ``units`` (e.g. 'mm', 'inch', or None if the
    file has none), ``image_shape`` (rows, cols) of the calibration image,
    ``type`` ('user_points' or 'grid'), ``file``, and for grids
    ``grid_spacing`` (dx, dy). Raises ValueError for a PNG without a
    calibration.
    """
    path = os.path.abspath(os.fspath(path))
    cal = _read_cached(path, os.path.getmtime(path))
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}


@lru_cache(maxsize=32)
def _read_cached(path, mtime):
    chunks = _png_chunks(path)
    params = None
    for text in chunks.get('tEXt', []):
        key, _, value = text.partition(b'\0')
        if key == _PARAMS_KEY:
            params = value
    if params is None:
        raise ValueError(f"{path} has no NI Vision calibration")

    width, height = struct.unpack('>II', chunks['IHDR'][0][:8])
    cal_type = struct.unpack('>H', params[:2])[0]
    if cal_type == 2:
        return _read_grid(path, chunks, params, (height, width))
    if cal_type != 1:
        raise NotImplementedError(
            f"{os.path.basename(path)} is an NI calibration of unknown type {cal_type}; "
            f"only 'user_points' and 'grid' calibrations are supported.")

    n = struct.unpack('>I', params[20:24])[0]
    if not 4 <= n <= 64 or len(params) < 28 + 38 * n:
        raise ValueError(f"{path}: unexpected calibration layout ({n} points)")
    image_points = np.array([struct.unpack('>dd', params[38 + 30*k:54 + 30*k]) for k in range(n)])
    o = 24 + 30 * n
    m = struct.unpack('>I', params[o:o + 4])[0]
    if m != n:
        raise ValueError(f"{path}: {n} image points but {m} real-world points")
    world_points = np.array([struct.unpack('>ff', params[o + 4 + 8*k:o + 12 + 8*k])
                             for k in range(n)], dtype=float)
    if not (np.all(np.isfinite(image_points)) and np.all(np.isfinite(world_points))):
        raise ValueError(f"{path}: non-finite calibration points")

    unit = chunks.get('unIt', [b''])[0]
    units = NI_UNITS.get(unit[8]) if len(unit) > 8 else None
    return {'type': 'user_points', 'file': path, 'units': units,
            'image_shape': (height, width),
            'image_points': image_points, 'world_points': world_points}


def _read_grid(path, chunks, params, image_shape):
    """Dot-grid calibration: every detected dot's pixel centroid and grid position."""
    dx, dy = struct.unpack('>ff', params[30:38])
    units = NI_UNITS.get(struct.unpack('>I', params[38:42])[0])
    if 'niEi' not in chunks:
        raise ValueError(f"{path}: grid calibration without its niEi chunk")
    info = zlib.decompress(chunks['niEi'][0][10:])
    o = _GRID_POINTS_OFFSET
    n = struct.unpack('<I', info[o:o + 4])[0]
    e = o + 4 + 16 * n
    if not 4 <= n <= 100000 or len(info) < e + 4 + 16 * n \
            or struct.unpack('<I', info[e:e + 4])[0] != n:
        raise ValueError(f"{path}: unexpected grid calibration layout")
    image_points = np.frombuffer(info[o + 4:e], '<f8').reshape(-1, 2).copy()
    world_points = np.frombuffer(info[e + 4:e + 4 + 16 * n], '<f8').reshape(-1, 2).copy()
    if not (np.all(np.isfinite(image_points)) and np.all(np.isfinite(world_points))):
        raise ValueError(f"{path}: non-finite grid calibration points")
    return {'type': 'grid', 'file': path, 'units': units, 'image_shape': image_shape,
            'grid_spacing': (dx, dy),
            'image_points': image_points, 'world_points': world_points}
