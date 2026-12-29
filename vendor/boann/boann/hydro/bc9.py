"""Boann 9 boundary loader: open edges, point sources, time series, rainfall, gauges and the breach
in the terrain, read from a deck's .bci / .bdy / .rain / .gauge / .breach.json files and mapped onto
the solver grid.

Written fresh from the Boann 9.0 clean-engine spec (sections "Grid, state and constants",
"Boundaries", "Time series, sources and step order", "Outputs and maxima" and "Breach in the terrain
and gauges"). Nothing here was taken from the 8.x engine's boundary code. The file layouts are the
deck interface the Runner writes (its deck writer and core/terrain_breach.py).

numpy only. No solver state lives here: a solver asks this module which cells and faces a deck
opens, and what each series is worth at a step's midpoint.

Grid convention (spec, "Grid, state and constants"): ny rows by nx columns of square cells of side
dx; row 0 is the north row, j grows south, i grows east. ytop = yll + ny*dx. Cell (j, i) covers
x in [xll + i*dx, xll + (i+1)*dx) and y in (ytop - (j+1)*dx, ytop - j*dx]; a point maps to
i = floor((x - xll)/dx), j = floor((ytop - y)/dx). Faces: qx has shape (ny, nx+1), qx[j, i] on
the face west of cell (j, i), positive east; qy has shape (ny+1, nx), qy[j, i] on the face north
of cell (j, i), positive south.
"""
import json
import math
import os

import numpy as np

SIDES = ("N", "S", "E", "W")

# edge kind codes in the dense per-side arrays
CLOSED, FREE, HFIX, HVAR = 0, 1, 2, 3
KIND_CODE = {"CLOSED": CLOSED, "FREE": FREE, "HFIX": HFIX, "HVAR": HVAR}
KIND_NAME = {CLOSED: "closed", FREE: "FREE", HFIX: "HFIX", HVAR: "HVAR"}

_UNITS = {"seconds": 1.0, "second": 1.0, "secs": 1.0, "sec": 1.0, "s": 1.0,
          "minutes": 60.0, "minute": 60.0, "mins": 60.0, "min": 60.0,
          "hours": 3600.0, "hour": 3600.0, "hrs": 3600.0, "hr": 3600.0, "h": 3600.0,
          "days": 86400.0, "day": 86400.0}

MM_PER_HR = 1.0 / 3.6e6          # rain files give mm/hr; the solvers want m/s


class DeckError(ValueError):
    """A deck input that cannot be run. The message names the file and line."""


# ---------------------------------------------------------------------------------------------
# grid

class Grid:
    """The solver grid as this module needs it. valid[j, i] is False on no-data cells."""

    def __init__(self, nx, ny, dx, xll=0.0, yll=0.0, valid=None):
        self.nx, self.ny = int(nx), int(ny)
        self.dx = float(dx)
        self.xll, self.yll = float(xll), float(yll)
        if self.nx < 1 or self.ny < 1 or not self.dx > 0.0:
            raise ValueError("a grid needs nx, ny >= 1 and dx > 0")
        if valid is None:
            valid = np.ones((self.ny, self.nx), bool)
        self.valid = np.asarray(valid, bool)
        if self.valid.shape != (self.ny, self.nx):
            raise ValueError("valid is {} and the grid is {}".format(
                self.valid.shape, (self.ny, self.nx)))

    @property
    def ytop(self):
        return self.yll + self.ny * self.dx

    def cell_of(self, x, y):
        """(j, i) of the cell holding deck point (x, y); may lie outside the grid."""
        return (int(math.floor((self.ytop - float(y)) / self.dx)),
                int(math.floor((float(x) - self.xll) / self.dx)))

    def inside(self, j, i):
        return 0 <= j < self.ny and 0 <= i < self.nx

    def x_centre(self, i):
        return self.xll + (np.asarray(i, float) + 0.5) * self.dx

    def y_centre(self, j):
        return self.ytop - (np.asarray(j, float) + 0.5) * self.dx

    def side_length(self, side):
        """Edge cells on a side: nx for N/S, ny for E/W."""
        return self.nx if side in ("N", "S") else self.ny

    def edge_cell(self, side, k):
        """(j, i) of edge cell k on a side (k counts east along N/S, south along E/W)."""
        if side == "N":
            return 0, k
        if side == "S":
            return self.ny - 1, k
        if side == "E":
            return k, self.nx - 1
        return k, 0

    def edge_valid(self, side):
        if side == "N":
            return self.valid[0, :].copy()
        if side == "S":
            return self.valid[-1, :].copy()
        if side == "E":
            return self.valid[:, -1].copy()
        return self.valid[:, 0].copy()

    def edge_coord(self, side):
        """Centre coordinate along a side: x for N/S, y for E/W."""
        if side in ("N", "S"):
            return self.x_centre(np.arange(self.nx))
        return self.y_centre(np.arange(self.ny))


def read_asc(path):
    """(header dict, float64 array) of an ESRI ASCII grid. No-data stays as its value."""
    head = {}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    k = 0
    while k < len(lines):
        p = lines[k].split()
        if len(p) == 2 and p[0][:1].isalpha():
            head[p[0].lower()] = p[1]
            k += 1
        else:
            break
    for key in ("ncols", "nrows"):
        if key not in head:
            raise DeckError("{}: no {} in the header".format(path, key))
    nx, ny = int(head["ncols"]), int(head["nrows"])
    vals = np.array(" ".join(lines[k:]).split(), float)
    if vals.size != nx * ny:
        raise DeckError("{}: {} values for a {} x {} grid".format(path, vals.size, ny, nx))
    return head, vals.reshape(ny, nx)


def write_asc(path, data, grid, fmt="%.3f", nodata=-9999.0):
    """Write data on the grid as an ESRI ASCII grid; invalid cells and NaN get nodata."""
    a = np.array(data, float)
    a[~grid.valid | ~np.isfinite(a)] = nodata
    with open(path, "w", encoding="utf-8") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {}\nyllcorner {}\ncellsize {}\n"
                "NODATA_value {}\n".format(grid.nx, grid.ny, repr(grid.xll), repr(grid.yll),
                                           repr(grid.dx), int(nodata) if nodata == int(nodata)
                                           else nodata))
        np.savetxt(f, a, fmt=fmt)


# ---------------------------------------------------------------------------------------------
# time series

def side_values(t, ts, vs, right, tol=0.0):
    """The series (times ts, values vs) at time(s) t: np.interp, but where two or more knots lie
    within tol of t (a sudden step) the value after the step (right) or before it. np.interp
    itself gives the value after, so a line drawn to a step's time would ramp into the step."""
    t = np.asarray(t, np.float64)
    lo = np.searchsorted(ts, t - tol, "left")
    hi = np.searchsorted(ts, t + tol, "right")
    out = np.interp(t, ts, vs)
    step = hi - lo > 1
    if np.any(step):
        k = np.where(step, hi - 1 if right else lo, 0)
        out = np.where(step, np.asarray(vs, np.float64)[k], out)
    return out


def side_tol(t):
    """How far a run may be from a knot and still count as on it (s), as the engines' event loops."""
    return 1e-9 * max(1.0, abs(t))


class Series:
    """A piecewise-linear time series, held at its end values outside its knots (spec, "Time
    series, sources and step order"). Two knots at one time are a sudden step there."""

    def __init__(self, name, t, v):
        self.name = name
        self.t = np.asarray(t, np.float64)
        self.v = np.asarray(v, np.float64)
        if self.t.ndim != 1 or self.t.shape != self.v.shape or self.t.size == 0:
            raise DeckError("series '{}' needs one or more (value, time) pairs".format(name))
        if np.any(np.diff(self.t) < 0.0):
            raise DeckError("series '{}': its times go backwards".format(name))
        if not (np.all(np.isfinite(self.t)) and np.all(np.isfinite(self.v))):
            raise DeckError("series '{}' holds a value that is not a number".format(name))

    def sample(self, t):
        return float(np.interp(float(t), self.t, self.v))

    def ends(self, t0, t1):
        """The values at the ends of [t0, t1] as seen from inside it: after a sudden step (two
        knots at one time) at t0, before one at t1."""
        return (float(side_values(t0, self.t, self.v, True, side_tol(t0))),
                float(side_values(t1, self.t, self.v, False, side_tol(t1))))

    def sample_mid(self, t, dt):
        """The value at the step midpoint t + dt/2. With every step ending on a knot, this times
        dt is the exact integral of the series over the step."""
        return float(np.interp(float(t) + 0.5 * float(dt), self.t, self.v))

    def knot_times(self):
        return self.t.copy()

    def __repr__(self):
        return "Series({!r}, {} knots)".format(self.name, self.t.size)


def _data_lines(path):
    """[(line number, stripped text)] of the non-blank lines of a file."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().splitlines()
    except OSError as e:
        raise DeckError("{}: cannot read ({})".format(path, e))
    return [(n + 1, s.strip()) for n, s in enumerate(raw) if s.strip()]


def _count_unit(path, n, text):
    """(count, seconds per unit) from a '<count> [unit]' line."""
    p = text.split()
    try:
        count = int(p[0])
    except (ValueError, IndexError):
        raise DeckError("{} line {}: expected '<count> <unit>', got '{}'".format(path, n, text))
    if count < 1:
        raise DeckError("{} line {}: a series needs at least one pair".format(path, n))
    unit = p[1].lower() if len(p) > 1 else "seconds"
    if unit not in _UNITS:
        raise DeckError("{} line {}: unknown time unit '{}' (seconds, minutes, hours or days)"
                        .format(path, n, p[1]))
    return count, _UNITS[unit]


def _pairs(path, lines, k, count, scale):
    """count (value, time) lines from lines[k:], times scaled to seconds. Returns (t, v, next k)."""
    if k + count > len(lines):
        raise DeckError("{}: the series at line {} promises {} pairs and the file ends first"
                        .format(path, lines[k - 1][0], count))
    t, v = [], []
    for n, text in lines[k:k + count]:
        p = text.split()
        try:
            v.append(float(p[0]))
            t.append(float(p[1]) * scale)
        except (ValueError, IndexError):
            raise DeckError("{} line {}: expected '<value> <time>', got '{}'".format(path, n, text))
    return np.array(t), np.array(v), k + count


def read_bdy(path):
    """{name: Series} of a .bdy file: a comment line, then for each series its name, a
    '<count> <unit>' line and count '<value> <time>' lines. QVAR values are unit discharge (m2/s,
    the solver multiplies by dx); HVAR values are water levels (m)."""
    lines = _data_lines(path)
    out = {}
    k = 1                                        # line 1 is a comment
    while k < len(lines):
        n, name = lines[k]
        if len(name.split()) != 1:
            raise DeckError("{} line {}: expected a series name, got '{}'".format(path, n, name))
        if name in out:
            raise DeckError("{} line {}: series '{}' is defined twice".format(path, n, name))
        if k + 1 >= len(lines):
            raise DeckError("{} line {}: series '{}' has no '<count> <unit>' line"
                            .format(path, n, name))
        count, scale = _count_unit(path, *lines[k + 1])
        t, v, k = _pairs(path, lines, k + 2, count, scale)
        out[name] = Series(name, t, v)
    return out


def read_rain(path):
    """The grid's rainfall Series in m/s, from a .rain file: a comment line, a '<count> <unit>'
    line, then count '<rate mm/hr> <time>' lines. A negative rate is refused (spec, Sources)."""
    lines = _data_lines(path)
    if len(lines) < 2:
        raise DeckError("{}: a rain file needs a comment line and a '<count> <unit>' line"
                        .format(path))
    count, scale = _count_unit(path, *lines[1])
    t, v, k = _pairs(path, lines, 2, count, scale)
    if k != len(lines):
        raise DeckError("{} line {}: text after the {} rain pairs".format(path, lines[k][0], count))
    if np.any(v < 0.0):
        raise DeckError("{}: a negative rain rate is refused".format(path))
    return Series("rain", t, v * MM_PER_HR)


# ---------------------------------------------------------------------------------------------
# .bci: edges and points

class EdgeFace:
    """One open edge face: the outer face of edge cell (j, i) on a side."""
    __slots__ = ("side", "j", "i", "kind", "value", "series", "line")

    def __init__(self, side, j, i, kind, value, series, line):
        self.side, self.j, self.i = side, j, i
        self.kind, self.value, self.series, self.line = kind, value, series, line

    def __repr__(self):
        return "EdgeFace({} ({},{}) {} {})".format(self.side, self.j, self.i, self.kind,
                                                   self.value if self.series is None
                                                   else self.series)


class PointSource:
    """A P line: QVAR inflow, or HFIX/HVAR point level, at cell (j, i). order = deck order."""
    __slots__ = ("order", "j", "i", "kind", "value", "series", "series_index", "line")

    def __init__(self, order, j, i, kind, value, series, series_index, line):
        self.order, self.j, self.i, self.kind = order, j, i, kind
        self.value, self.series, self.series_index, self.line = value, series, series_index, line

    def __repr__(self):
        return "PointSource(#{} ({},{}) {} {})".format(self.order, self.j, self.i, self.kind,
                                                       self.value if self.series is None
                                                       else self.series)


class Boundaries:
    """What a .bci (+ .bdy) opens on a grid.

    edge_kind[side]   int8 per edge cell (length nx for N/S, ny for E/W): CLOSED/FREE/HFIX/HVAR
    edge_level[side]  float64, the HFIX level, NaN elsewhere
    edge_series[side] int32 index into series_list for HVAR cells, -1 elsewhere
    edges             [EdgeFace] of every open edge face, sides in N, S, E, W order, cells in
                      order along the side
    points            [PointSource] in deck order
    series_list       [Series] referenced by the deck (by HVAR edges and P lines), first-use order
    """

    def __init__(self, grid):
        self.grid = grid
        self.edge_kind = {s: np.zeros(grid.side_length(s), np.int8) for s in SIDES}
        self.edge_level = {s: np.full(grid.side_length(s), np.nan) for s in SIDES}
        self.edge_series = {s: np.full(grid.side_length(s), -1, np.int32) for s in SIDES}
        self._edge_line = {s: np.zeros(grid.side_length(s), np.int32) for s in SIDES}
        self.points = []
        self.series_list = []
        self.series_index = {}

    # -- building
    def _use_series(self, name):
        if name not in self.series_index:
            self.series_index[name] = len(self.series_index)
        return self.series_index[name]

    @property
    def edges(self):
        out = []
        for s in SIDES:
            for k in np.nonzero(self.edge_kind[s])[0]:
                j, i = self.grid.edge_cell(s, int(k))
                code = int(self.edge_kind[s][k])
                si = int(self.edge_series[s][k])
                out.append(EdgeFace(s, j, i, KIND_NAME[code],
                                    None if code != HFIX else float(self.edge_level[s][k]),
                                    None if si < 0 else self.series_list[si].name,
                                    int(self._edge_line[s][k])))
        return out

    # -- queries the solver makes
    def any_open(self):
        return any(bool(np.any(self.edge_kind[s])) for s in SIDES)

    def edge_levels_mid(self, t, dt):
        """{side: float64 array} of the level each HFIX/HVAR edge face holds over the step
        [t, t+dt] (HVAR sampled at the midpoint), NaN on closed and FREE faces."""
        mids = self.series_mid(t, dt)
        out = {}
        for s in SIDES:
            lv = self.edge_level[s].copy()
            idx = self.edge_series[s]
            m = idx >= 0
            if np.any(m):
                lv[m] = mids[idx[m]]
            out[s] = lv
        return out

    def series_mid(self, t, dt):
        """float64 array, every referenced series sampled at t + dt/2 (series_list order)."""
        return np.array([s.sample_mid(t, dt) for s in self.series_list], np.float64)

    def point_values_mid(self, t, dt):
        """float64 array, one per point in deck order: QVAR unit discharge (m2/s) or the level
        (m) of a point HFIX/HVAR, over the step [t, t+dt]."""
        out = np.empty(len(self.points), np.float64)
        for k, p in enumerate(self.points):
            out[k] = p.value if p.series is None else \
                self.series_list[p.series_index].sample_mid(t, dt)
        return out

    def event_times(self):
        """Sorted unique knot times (s) of every series the deck uses; a step is cut to land on
        the next one."""
        if not self.series_list:
            return np.zeros(0, np.float64)
        return np.unique(np.concatenate([s.t for s in self.series_list]))


def _bci_lines(path):
    """[(line number, tokens)] of a .bci, skipping blank and '#' comment lines."""
    out = []
    for n, text in _data_lines(path):
        if text.startswith("#"):
            continue
        out.append((n, text.split()))
    return out


def load_boundaries(bci_path, bdy_path, grid):
    """Read a .bci (and its .bdy, may be None) onto grid. Raises DeckError on any line that
    cannot run, naming the file and line.

    Edge lines '<N|S|E|W> a b <FREE | CLOSED | HFIX v | HVAR name>' cover the valid edge cells on that
    side whose centre coordinate (x for N/S, y for E/W) lies in [min(a,b), max(a,b)]. Lines apply in
    deck order; a later line replaces an earlier one on the cells they share. A line that covers
    no cell is an error. Point lines 'P x y <QVAR name | HFIX v | HVAR name>' sit in the cell
    holding (x, y), which must be on the grid and valid."""
    series = read_bdy(bdy_path) if bdy_path else {}
    b = Boundaries(grid)
    if not bci_path:
        return b
    for n, p in _bci_lines(bci_path):
        where = "{} line {}".format(bci_path, n)
        head = p[0].upper()
        if head in SIDES:
            _edge_line(b, grid, series, where, n, head, p)
        elif head == "P":
            _point_line(b, grid, series, where, n, p)
        else:
            raise DeckError("{}: '{}' is not an edge (N, S, E, W) or point (P) line"
                            .format(where, " ".join(p)))
    b.series_list = [None] * len(b.series_index)
    for name, k in b.series_index.items():
        b.series_list[k] = series[name]
    return b


def _kind_and_value(series, where, p, k):
    """(kind, value, series name) from tokens p[k:]."""
    if len(p) <= k:
        raise DeckError("{}: no boundary kind".format(where))
    kind = p[k].upper()
    rest = p[k + 1:]
    if kind in ("FREE", "CLOSED"):
        if rest:
            raise DeckError("{}: {} takes no value".format(where, kind))
        return kind, None, None
    if kind == "HFIX":
        if len(rest) != 1:
            raise DeckError("{}: HFIX needs one level".format(where))
        try:
            v = float(rest[0])
        except ValueError:
            raise DeckError("{}: HFIX level '{}' is not a number".format(where, rest[0]))
        if not math.isfinite(v):
            raise DeckError("{}: HFIX level is not finite".format(where))
        return kind, v, None
    if kind in ("HVAR", "QVAR"):
        if len(rest) != 1:
            raise DeckError("{}: {} needs one series name".format(where, kind))
        if rest[0] not in series:
            raise DeckError("{}: series '{}' is not in the .bdy file".format(where, rest[0]))
        return kind, None, rest[0]
    if kind == "QFIX":
        raise DeckError("{}: QFIX is not supported in Boann 9.0".format(where))
    raise DeckError("{}: unknown boundary kind '{}'".format(where, p[k]))


def _edge_line(b, grid, series, where, n, side, p):
    if len(p) < 4:
        raise DeckError("{}: an edge line is '<side> <from> <to> <kind> [value]'".format(where))
    try:
        a, c = float(p[1]), float(p[2])
    except ValueError:
        raise DeckError("{}: edge range '{} {}' is not two numbers".format(where, p[1], p[2]))
    kind, value, sname = _kind_and_value(series, where, p, 3)
    if kind == "QVAR":
        raise DeckError("{}: a QVAR edge is not supported in Boann 9.0; use P point lines"
                        .format(where))
    lo, hi = min(a, c), max(a, c)
    coord = grid.edge_coord(side)
    cover = (coord >= lo) & (coord <= hi) & grid.edge_valid(side)
    if not np.any(cover):
        raise DeckError("{}: the {} edge line covers no valid edge cell (centres between {} and "
                        "{})".format(where, side, lo, hi))
    b.edge_kind[side][cover] = KIND_CODE[kind]
    b.edge_level[side][cover] = value if kind == "HFIX" else np.nan
    b.edge_series[side][cover] = b._use_series(sname) if kind == "HVAR" else -1
    b._edge_line[side][cover] = n


def _point_line(b, grid, series, where, n, p):
    if len(p) < 4:
        raise DeckError("{}: a point line is 'P <x> <y> <kind> <value>'".format(where))
    try:
        x, y = float(p[1]), float(p[2])
    except ValueError:
        raise DeckError("{}: point '{} {}' is not two numbers".format(where, p[1], p[2]))
    kind, value, sname = _kind_and_value(series, where, p, 3)
    if kind in ("FREE", "CLOSED"):
        raise DeckError("{}: {} is an edge kind, not a point kind".format(where, kind))
    j, i = grid.cell_of(x, y)
    if not grid.inside(j, i):
        raise DeckError("{}: point ({}, {}) is off the grid".format(where, x, y))
    if not grid.valid[j, i]:
        raise DeckError("{}: point ({}, {}) is on a no-data cell".format(where, x, y))
    si = b._use_series(sname) if sname is not None else -1
    b.points.append(PointSource(len(b.points), j, i, kind, value, sname, si, n))


# ---------------------------------------------------------------------------------------------
# gauges

class Gauge:
    """One discharge section. rows/cols are the section's cells; the measured face of cell
    (rows[k], cols[k]) is qx[fj[k], fi[k]] for E/W or qy[fj[k], fi[k]] for N/S, times sign."""

    def __init__(self, index, x, y, direction, length, rows, cols, fj, fi, sign, line):
        self.index, self.x, self.y = index, x, y
        self.direction, self.length = direction, length
        self.rows, self.cols = rows, cols
        self.fj, self.fi = fj, fi
        self.sign = sign
        self.line = line

    @property
    def axis(self):
        return "x" if self.direction in ("E", "W") else "y"

    def discharge(self, qx, qy, dx):
        """Section discharge (m3/s), positive toward the gauge's direction: sign * sum(q) * dx.
        Summed in cell order, so the result does not depend on thread count."""
        q = qx if self.axis == "x" else qy
        total = 0.0
        for a, c in zip(self.fj, self.fi):
            total += float(q[a, c])
        return self.sign * total * float(dx)

    def __repr__(self):
        return "Gauge({} {} cells from ({},{}))".format(self.direction, len(self.rows),
                                                        self.rows[0], self.cols[0])


def load_gauges(path, grid):
    """[Gauge] of a .gauge file: the gauge count, then one 'x y DIR length' line per gauge, x and
    y in the grid's map coordinates (Boann 9.0.0; the same as metres from the lower-left corner on
    a Runner deck, whose corner is at 0, 0). E/W sections run south from (x, y), N/S
    sections run east; a section covers ceil(length/dx) cells (at least 1) from the cell holding
    (x, y), clipped at the grid's far edge. Every section cell is measured on its west face (E/W)
    or north face (N/S), with the sign of the direction: E = +qx[j, c], W = -qx[j, c],
    S = +qy[j, i], N = -qy[j, i]. The spec first named the east/south face for E/S; a black-box
    run of Boann 8.4 measures the west/north face for both, and the spec says the .discharge
    interface follows 8.x where they differ."""
    lines = _data_lines(path)
    if not lines:
        raise DeckError("{}: empty gauge file".format(path))
    try:
        count = int(lines[0][1].split()[0])
    except (ValueError, IndexError):
        raise DeckError("{} line {}: expected the gauge count".format(path, lines[0][0]))
    if len(lines) - 1 != count:
        raise DeckError("{}: says {} gauges and holds {} gauge lines".format(
            path, count, len(lines) - 1))
    out = []
    for k, (n, text) in enumerate(lines[1:]):
        where = "{} line {}".format(path, n)
        p = text.split()
        if len(p) < 4:
            raise DeckError("{}: a gauge line is 'x y DIR length'".format(where))
        try:
            x, y, length = float(p[0]), float(p[1]), float(p[3])
        except ValueError:
            raise DeckError("{}: '{}' is not 'x y DIR length'".format(where, text))
        d = p[2].upper()
        if d not in SIDES:
            raise DeckError("{}: gauge direction '{}' is not N, S, E or W".format(where, p[2]))
        if not length >= 0.0:
            raise DeckError("{}: negative gauge length".format(where))
        # x, y in the grid's map coordinates, as every other deck coordinate (.bci points, the
        # breach). Boann 9.0.0: the spec said "from the grid's lower-left corner"; the Runner
        # writes its decks with the corner at (0, 0), where the two are the same, and the
        # shock-capturing solvers always read map coordinates, so this keeps one rule.
        j0 = int(math.floor((grid.ytop - y) / grid.dx))
        i0 = int(math.floor((x - grid.xll) / grid.dx))
        if not grid.inside(j0, i0):
            raise DeckError("{}: gauge ({}, {}) is off the grid".format(where, x, y))
        # spec gap, chose at least one cell: a zero-length section still measures its own
        # cell's face; the 1e-9 keeps an exact multiple of dx from rounding up a cell
        ncell = max(1, int(math.ceil(length / grid.dx - 1e-9)))
        if d in ("E", "W"):
            rows = np.arange(j0, min(j0 + ncell, grid.ny))
            cols = np.full(rows.size, i0)
            fj = rows.copy()
            fi = cols.copy()                # west face for E and W alike (8.4 black-box match)
        else:
            cols = np.arange(i0, min(i0 + ncell, grid.nx))
            rows = np.full(cols.size, j0)
            fi = cols.copy()
            fj = rows.copy()                # north face for N and S alike (8.4 black-box match)
        sign = 1.0 if d in ("E", "S") else -1.0
        out.append(Gauge(k, x, y, d, length, rows, cols, fj, fi, sign, n))
    return out


# ---------------------------------------------------------------------------------------------
# breach in the terrain

BREACH_KEYS = ("version", "start_s", "formation_s", "invert_start_m", "invert_final_m",
               "bottom_width_final_m", "side_slope_h", "update_s", "cells", "pool_mask")

# solvers whose bed may change during a run (spec: NIT builds its tables from the start bed)
BREACH_SOLVERS = ("acc", "fv", "fv1", "fv2", "fv2h", "dg2", "fvq", "accq")   # quadtree: Boann 13.6.0


class Breach:
    """A breach notch cut into the bed during the run (spec, "Breach file").

    rows, cols, offset: the listed cells and their signed distance along the crest from the notch
    centre (m). pool_mask: bool (ny, nx), True inside the reservoir."""

    def __init__(self, spec, grid, rows, cols, offset, pool_mask, path, rain=math.inf):
        self.path = path
        self.grid = grid
        self.start_s = float(spec["start_s"])
        self.formation_s = float(spec["formation_s"])
        self.invert_start_m = float(spec["invert_start_m"])
        self.invert_final_m = float(spec["invert_final_m"])
        self.bottom_width_final_m = float(spec["bottom_width_final_m"])
        self.side_slope_h = float(spec["side_slope_h"])
        self.update_s = float(spec["update_s"])
        self.rows, self.cols, self.offset = rows, cols, offset
        self.pool_mask = pool_mask
        self.valid = grid.valid
        # 14.13.0: optional level-and-duration start (breach_trigger.py)
        from . import breach_trigger as btr
        try:
            self.trigger = btr.LevelTrigger.from_spec(spec)
        except btr.TriggerError as e:
            raise DeckError("{}: {}".format(path, e))
        if self.trigger is not None:
            self.watch = btr.Watch(rows, cols, grid.valid, grid.dx, rain)
            self.watch_rows, self.watch_cols = self.watch.rows, self.watch.cols

    def waiting(self):
        """True while a level trigger has not started the breach (the bed is not touched)."""
        return self.trigger is not None and self.trigger.fired_at is None

    def check(self, t, h, z):
        """At a bed-update time t, before apply: feed the level trigger the water
        level at the breach (h, z: depths and beds at watch_rows, watch_cols). Once it
        fires the breach starts at t and forms as a fixed start_s breach from there."""
        if not self.waiting():
            return
        if self.trigger.observe(t, self.watch.surface(h, z, t)):
            self.start_s = float(t)

    def stats(self):
        return self.trigger.stats() if self.trigger is not None else {}

    def frac(self, t):
        """Share of the formation reached at time t, 0..1."""
        if self.formation_s <= 0.0:
            return 1.0 if t >= self.start_s else 0.0
        return min(max((float(t) - self.start_s) / self.formation_s, 0.0), 1.0)

    def notch(self, t):
        """float64 per listed cell, the notch level at time t (m), NaN where the notch does not
        reach the cell. Never below invert_final_m."""
        f = self.frac(t)
        invert = self.invert_start_m + f * (self.invert_final_m - self.invert_start_m)
        half = f * self.bottom_width_final_m / 2.0
        a = np.abs(self.offset)
        cand = np.full(a.shape, np.nan)
        inside = a <= half
        cand[inside] = invert
        if self.side_slope_h > 0.0:
            cand[~inside] = invert + (a[~inside] - half) / self.side_slope_h
        return np.where(np.isnan(cand), cand, np.maximum(cand, self.invert_final_m))

    def final_notch(self):
        """notch() at the end of the formation."""
        return self.notch(self.start_s + max(self.formation_s, 0.0))

    def update_times(self, t_end):
        """float64 array of the bed-update times start_s + k*update_s within [0, t_end]."""
        if self.start_s > t_end:
            return np.zeros(0, np.float64)
        k = np.arange(0, int(math.floor((t_end - self.start_s) / self.update_s + 1e-9)) + 1)
        t = self.start_s + k * self.update_s
        return t[t >= 0.0]

    def apply(self, z, t):
        """Lower bed z (ny, nx, edited in place) to the notch at time t: z = min(z, notch).
        Water depth (and FV momentum) is the caller's to keep, so volume is conserved.
        Returns the number of cells lowered (0 while a level trigger is still waiting)."""
        if self.waiting():
            return 0
        cand = self.notch(t)
        m = np.isfinite(cand)
        r, c, v = self.rows[m], self.cols[m], cand[m]
        low = v < z[r, c]
        z[r[low], c[low]] = v[low]
        return int(np.count_nonzero(low))

    def write_bed(self, path, z, fmt="%.3f"):
        """The .bed output: bed at the end of the run, in the DEM's ASC layout."""
        write_asc(path, z, self.grid, fmt=fmt)


def refuse_breach(solver):
    """Raise DeckError when the solver cannot take a breach file (NIT and the sub-grid family)."""
    if str(solver).lower() not in BREACH_SOLVERS:
        raise DeckError("solver '{}' refuses a breach file: its tables are built from the bed at "
                        "the start (use acc, fv1, fv2 or dg2)".format(solver))


def load_breach(path, grid, solver=None, rain=math.inf):
    """Breach from a <name>.breach.json; the pool_mask ASC is read from the JSON's folder.
    rain: when rain or snowmelt starts to fall (s; what a level trigger then reads:
    breach_trigger.falls_from)."""
    if solver is not None:
        refuse_breach(solver)
    try:
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
    except (OSError, ValueError) as e:
        raise DeckError("{}: cannot read the breach file ({})".format(path, e))
    if not isinstance(spec, dict):
        raise DeckError("{}: the breach file is not a JSON object".format(path))
    missing = [k for k in BREACH_KEYS if k not in spec]
    if missing:
        raise DeckError("{}: missing key(s) {}".format(path, ", ".join(missing)))
    if spec["version"] != 1:
        raise DeckError("{}: breach file version {} (this engine reads version 1)"
                        .format(path, spec["version"]))
    for k in BREACH_KEYS[1:8]:
        try:
            v = float(spec[k])
        except (TypeError, ValueError):
            raise DeckError("{}: {} is not a number".format(path, k))
        if not math.isfinite(v):
            raise DeckError("{}: {} is not finite".format(path, k))
    if float(spec["formation_s"]) < 0.0:
        raise DeckError("{}: formation_s is negative".format(path))
    if not float(spec["update_s"]) > 0.0:
        raise DeckError("{}: update_s must be positive".format(path))
    # an instant breach (formation_s 0) goes straight to invert_final_m and never uses invert_start_m
    if (float(spec["formation_s"]) > 0.0
            and float(spec["invert_final_m"]) > float(spec["invert_start_m"])):
        raise DeckError("{}: the breach file's invert_final_m is above invert_start_m ({:g} m above "
                        "{:g} m), so the notch would not fall: swap them if they are the wrong way "
                        "round".format(path, float(spec["invert_final_m"]),
                                       float(spec["invert_start_m"])))
    if float(spec["side_slope_h"]) < 0.0 or float(spec["bottom_width_final_m"]) < 0.0:
        raise DeckError("{}: side_slope_h and bottom_width_final_m cannot be negative"
                        .format(path))
    cells = spec["cells"]
    if not isinstance(cells, list) or not cells:
        raise DeckError("{}: cells is empty".format(path))
    try:
        arr = np.array(cells, float)
    except (TypeError, ValueError):
        raise DeckError("{}: cells must be [row, col, offset_m] triples".format(path))
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
        raise DeckError("{}: cells must be [row, col, offset_m] triples".format(path))
    rows, cols = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64)
    if np.any(rows != arr[:, 0]) or np.any(cols != arr[:, 1]):
        raise DeckError("{}: cell rows and columns must be whole numbers".format(path))
    off = (rows < 0) | (rows >= grid.ny) | (cols < 0) | (cols >= grid.nx)
    if np.any(off):
        k = int(np.argmax(off))
        raise DeckError("{}: cell [{}, {}] is off the {} x {} grid".format(
            path, rows[k], cols[k], grid.ny, grid.nx))
    bad = ~grid.valid[rows, cols]
    if np.any(bad):
        k = int(np.argmax(bad))
        raise DeckError("{}: cell [{}, {}] is a no-data cell".format(path, rows[k], cols[k]))
    _flat, first, back = np.unique(rows * grid.nx + cols, return_index=True, return_inverse=True)
    if first.size < rows.size:
        other = first[back.ravel()]                      # each entry's first one for the same cell
        differ = np.flatnonzero(arr[:, 2] != arr[other, 2])
        if differ.size:
            k = int(differ[0])
            raise DeckError("{}: breach cell ({}, {}) is listed twice, with offset_m {:g} and {:g}: "
                            "keep the entry with its right offset_m".format(
                                path, rows[k], cols[k], arr[other[k], 2], arr[k, 2]))
        first = np.sort(first)                           # the same entry again changes nothing
        rows, cols, arr = rows[first], cols[first], arr[first]
    mask_path = os.path.join(os.path.dirname(os.path.abspath(path)), str(spec["pool_mask"]))
    head, m = read_asc(mask_path)
    if m.shape != (grid.ny, grid.nx):
        raise DeckError("{}: the pool mask is {} and the grid is {}".format(
            mask_path, m.shape, (grid.ny, grid.nx)))
    nod = float(head.get("nodata_value", -9999))
    pool = (m == 1.0) & (m != nod) & grid.valid
    return Breach(spec, grid, rows, cols, arr[:, 2].copy(), pool, path, rain)


class PoolLog:
    """The .pool output: a header line, then 't_s,volume_m3,outflow_m3s' at every bed update.

    volume = water held in pool_mask cells (sum h * dx^2, or the solver's own cell volumes);
    outflow = net discharge leaving the masked region across its boundary faces (m3/s), from the
    face unit discharges qx (ny, nx+1) and qy (ny+1, nx)."""

    HEADER = "t_s,volume_m3,outflow_m3s"

    def __init__(self, pool_mask, dx):
        self.mask = np.asarray(pool_mask, bool)
        self.dx = float(dx)
        m = self.mask.astype(np.int8)
        ny, nx = m.shape
        # pad with outside (0) so grid-edge faces of masked cells count as region boundary
        mx = np.zeros((ny, nx + 2), np.int8)
        mx[:, 1:-1] = m
        my = np.zeros((ny + 2, nx), np.int8)
        my[1:-1, :] = m
        # +1 where the face's west (north) cell is in the pool and the east (south) is not:
        # positive q leaves the pool there; -1 the other way round
        self.sx = (mx[:, :-1] - mx[:, 1:]).astype(np.float64)     # (ny, nx+1)
        self.sy = (my[:-1, :] - my[1:, :]).astype(np.float64)     # (ny+1, nx)
        self.rows = []

    def volume(self, h):
        return float(np.sum(np.where(self.mask, h, 0.0))) * self.dx * self.dx

    def outflow(self, qx, qy):
        return (float(np.sum(self.sx * qx)) + float(np.sum(self.sy * qy))) * self.dx

    def record(self, t, h, qx, qy, volume=None):
        v = self.volume(h) if volume is None else float(volume)
        self.rows.append((float(t), v, self.outflow(qx, qy)))
        return self.rows[-1]

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.HEADER + "\n")
            for t, v, q in self.rows:
                f.write("{:.3f},{:.6f},{:.6f}\n".format(t, v, q))


# ---------------------------------------------------------------------------------------------
# all event times

def event_times(boundaries=None, rain=None, breach=None, t_end=None):
    """Sorted unique times (s) a step must land on: every used series knot, the rain knots and
    the breach bed updates, within [0, t_end] when t_end is given. Snapshot times and sim_time
    are the solver's to add."""
    parts = [np.zeros(0)]
    if boundaries is not None:
        parts.append(boundaries.event_times())
    if rain is not None:
        parts.append(rain.knot_times())
    if breach is not None and t_end is not None:
        parts.append(breach.update_times(t_end))
    t = np.unique(np.concatenate(parts).astype(np.float64))
    t = t[t >= 0.0]
    if t_end is not None:
        t = t[t <= float(t_end)]
    return t
