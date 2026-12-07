"""Breaklines for Boann: crest elevations on grid faces (Boann quadtree design, phase Q1, 2026-12-07).

A model cell holds one ground elevation, the mean of the ground under it. A road or rail
embankment, a levee or a dam crest that is narrower than a cell is averaged away, and on a flat
plain the flood sheets across a fill that the real ground holds it behind. A breakline puts the
crest back on the cell EDGES instead of the cells: each face the line runs along gets a crest
elevation, and water crosses that face only above the crest. The cells keep their own ground, so
storage is unchanged; only the connection between the two cells is raised.

The line is snapped to the grid's cell edges as a staircase from corner to corner (the same walk
the flow lines of tracker.py use), so a line is watertight: no water passes it below the crest,
whatever its angle to the grid.

The crest of each snapped face comes from, in this order:

  1. Z values on the line's vertices (GeoJSON coordinates [x, y, z]), interpolated along it;
  2. a `crest_z` property on the feature (one level for the whole line);
  3. the deck's `breaklinedem` (an ESRI ASCII grid, finer than the model; 1 m lidar), read at
     points every quarter of its cell along the line; each point takes the highest ground across
     a short transect at right angles to the line (`breakline_width`, default 6 m), so a line
     drawn a little off the crest still finds its top.

A face takes the LOWEST crest of the points that fall on it: water starts over a face at its
lowest point, and a gap in the fill (a bridge opening, a low spot) narrower than the face but
wider than the point spacing stays open. A face where two lines meet takes the higher crest. A
face whose crest is not above both its cells' ground changes nothing and is dropped.

Engines: ACC (`a9_face`, the face's flow depth is measured from the crest) and FV1 (hydrostatic
reconstruction on the crest, Audusse et al. 2004). FV2, DG2, sub-grid FV and NIT stop with a
message on a deck with a breakline file. A deck without one runs bit for bit as before.

Deck words: `breaklinefile <path>` (GeoJSON LineString / MultiLineString features, or text lines
`name x1 y1 x2 y2 ...`), `breaklinedem <path>` (optional crest source), `breakline_width <m>`.

Written from the design doc and Audusse et al. (2004). No other model's code was read.
"""
import json
import math
import os

import numpy as np

KEY_BASE = 4096.0          # face keys are stored as hi, lo = divmod(2 f + axis, KEY_BASE), as bridges
BLOCK = 4                  # reals per crest face in the kernel block: key hi, key lo, crest, pad
OK_CX, OK_CY = 32, 64      # cell bits: the x face east of / the y face south of the cell has a crest
WIDTH_DEFAULT = 6.0        # m: transect across the line on the breakline DEM


class BreaklineError(ValueError):
    pass


class Line:
    """One breakline: vertices (x, y) and optional per-vertex z (None where absent)."""

    def __init__(self, name, xy, z=None, crest_z=None):
        self.name = name
        self.xy = np.asarray(xy, float)
        self.z = None if z is None else np.asarray(z, float)
        self.crest_z = None if crest_z is None else float(crest_z)


def read_lines(path):
    """[Line] from GeoJSON (LineString / MultiLineString; z from a third coordinate when every
    vertex has one; `name`, `crest_z` properties) or text lines `name x1 y1 x2 y2 ...`."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    out = []
    if text.lstrip().startswith("{"):
        try:
            gj = json.loads(text)
        except ValueError as e:
            raise BreaklineError("{}: not valid GeoJSON ({})".format(path, e))
        feats = gj.get("features", [gj]) if gj.get("type") == "FeatureCollection" else [gj]
        for i, ft in enumerate(feats):
            g = ft.get("geometry", ft) or {}
            props = ft.get("properties") or {}
            name = str(props.get("name") or "line{}".format(i + 1))
            cz = props.get("crest_z")
            gt = g.get("type")
            parts = [g["coordinates"]] if gt == "LineString" else (
                g["coordinates"] if gt == "MultiLineString" else None)
            if parts is None:
                raise BreaklineError("{}: feature {} is a {}, not a line".format(path, i + 1, gt))
            for j, part in enumerate(parts):
                if len(part) < 2:
                    continue
                xy = [(float(c[0]), float(c[1])) for c in part]
                z = [float(c[2]) for c in part] if all(len(c) >= 3 for c in part) else None
                out.append(Line(name if len(parts) == 1 else "{}_{}".format(name, j + 1), xy, z,
                                cz))
        return out
    for k, line in enumerate(text.splitlines()):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        p = line.split()
        nums = p[1:]
        if len(nums) < 4 or len(nums) % 2:
            raise BreaklineError("{} line {}: expected name x1 y1 x2 y2 ...".format(path, k + 1))
        try:
            xy = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums), 2)]
        except ValueError:
            raise BreaklineError("{} line {}: coordinates must be numbers".format(path, k + 1))
        out.append(Line(p[0], xy))
    return out


def densify(xy, spacing):
    """(points, arc length of each) every `spacing` along a polyline, ends included."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / spacing)) + 1)
    ss = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]), ss, s


def snap(xy, nx, ny, dx, xll, ytop):
    """The polyline snapped to cell edges: a staircase of unit edges from corner to corner.
    Returns [(axis, r, c, x_mid, y_mid)]: axis 0 = the x face west of cell (r, c) (a vertical
    edge), axis 1 = the y face north of cell (r, c) (a horizontal edge); edges on the grid's
    border are left out (they are domain edges, not faces between cells)."""
    corners = []
    for x, y in xy:
        corners.append((int(round((x - xll) / dx)), int(round((ytop - y) / dx))))
    path = [corners[0]]
    for (i0, j0), (i1, j1) in zip(corners[:-1], corners[1:]):
        i, j = i0, j0
        di, dj = i1 - i0, j1 - j0
        while (i, j) != (i1, j1):
            cand = []
            if i != i1:
                cand.append((i + (1 if di > 0 else -1), j))
            if j != j1:
                cand.append((i, j + (1 if dj > 0 else -1)))
            i, j = min(cand, key=lambda q: abs((q[0] - i0) * dj - (q[1] - j0) * di))
            if len(path) > 1 and path[-2] == (i, j):
                path.pop()
            else:
                path.append((i, j))
    edges = []
    for (i0, j0), (i1, j1) in zip(path[:-1], path[1:]):
        if i0 == i1:                                      # vertical edge: x face on column line i0
            r, c = min(j0, j1), i0
            if 0 <= r < ny and 0 < c < nx:
                edges.append((0, r, c, xll + c * dx, ytop - (r + 0.5) * dx))
        else:                                             # horizontal edge: y face on row line j0
            r, c = j0, min(i0, i1)
            if 0 < r < ny and 0 <= c < nx:
                edges.append((1, r, c, xll + (c + 0.5) * dx, ytop - r * dx))
    return edges


class FineDEM:
    """An ESRI ASCII grid read for crest heights (NoData -> NaN)."""

    def __init__(self, path, reader):
        a, self.xll, self.yll, self.dx, nod = reader(path)
        a = np.asarray(a, float)
        self.z = np.where(np.isfinite(a) & (a != nod), a, np.nan)
        self.ny, self.nx = self.z.shape
        self.ytop = self.yll + self.ny * self.dx

    def at(self, x, y):
        """Ground at points (nearest cell), NaN outside the grid or on NoData."""
        i = np.floor((np.asarray(x) - self.xll) / self.dx).astype(np.int64)
        j = np.floor((self.ytop - np.asarray(y)) / self.dx).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.full(np.shape(i), np.nan)
        out[ok] = self.z[j[ok], i[ok]]
        return out


def _crest_points(line, spacing, fine, width):
    """(points, crest at each) along the line."""
    pts, ss, s = densify(line.xy, spacing)
    if line.z is not None:
        return pts, np.interp(ss, s, line.z)
    if line.crest_z is not None:
        return pts, np.full(len(pts), line.crest_z)
    if fine is None:
        raise BreaklineError(
            "breakline {} has no crest elevation: give z on its vertices, a crest_z property, "
            "or a breaklinedem in the .par".format(line.name))
    # unit normal at each point from the local tangent
    t = np.gradient(pts, axis=0)
    ln = np.hypot(t[:, 0], t[:, 1])
    ln[ln == 0.0] = 1.0
    nrm = np.column_stack([-t[:, 1] / ln, t[:, 0] / ln])
    half = 0.5 * max(width, 0.0)
    k = max(1, int(math.ceil(half / (0.5 * fine.dx))))
    offs = np.linspace(-half, half, 2 * k + 1) if half > 0.0 else np.zeros(1)
    zz = np.full(len(pts), np.nan)
    for o in offs:
        v = fine.at(pts[:, 0] + o * nrm[:, 0], pts[:, 1] + o * nrm[:, 1])
        zz = np.fmax(zz, v)
    return pts, zz


def place(lines, grid, z, fine=None, width=WIDTH_DEFAULT):
    """{(axis, f): crest} for every face the lines run along whose crest stands above both of its
    cells' ground (z: the model DEM, row 0 north). f is the face index the kernels use: x face
    r (nx + 1) + c, y face r nx + c. grid: bc9.Grid."""
    nx, ny, dx = grid.nx, grid.ny, grid.dx
    ytop = grid.ytop
    valid = grid.valid
    spacing = min(dx, fine.dx if fine is not None else dx) / 4.0
    crest = {}
    for ln in lines:
        if len(ln.xy) < 2:
            continue
        edges = snap(ln.xy, nx, ny, dx, grid.xll, ytop)
        if not edges:
            continue
        pts, zc = _crest_points(ln, spacing, fine, width)
        em = np.asarray([(e[3], e[4]) for e in edges])
        # each point goes to its nearest snapped edge (edges are few; chunk the points)
        lo = np.full(len(edges), np.inf)
        for a in range(0, len(pts), 4096):
            p = pts[a:a + 4096]
            d2 = (p[:, None, 0] - em[None, :, 0]) ** 2 + (p[:, None, 1] - em[None, :, 1]) ** 2
            near = np.argmin(d2, axis=1)
            v = zc[a:a + 4096]
            okv = np.isfinite(v)
            np.minimum.at(lo, near[okv], v[okv])
        for k, (ax, r, c, _x, _y) in enumerate(edges):
            if not np.isfinite(lo[k]):
                # no crest point fell on this edge: take the lower of its neighbours' along the line
                nb = [lo[m] for m in (k - 1, k + 1) if 0 <= m < len(edges) and np.isfinite(lo[m])]
                if not nb:
                    continue
                lo[k] = min(nb)
            if ax == 0:
                L, R = r * nx + c - 1, r * nx + c
                f = r * (nx + 1) + c
            else:
                L, R = (r - 1) * nx + c, r * nx + c
                f = r * nx + c
            if not (valid.flat[L] and valid.flat[R]):
                continue
            if lo[k] <= max(z.flat[L], z.flat[R]):
                continue
            key = (ax, f)
            crest[key] = max(crest.get(key, -np.inf), float(lo[k]))
    return crest


def face_cells(key, nx):
    """(L, R) cells of face (axis, f): L west / north, R east / south."""
    ax, f = key
    if ax == 0:
        r, c = divmod(f, nx + 1)
        return r * nx + c - 1, r * nx + c
    r, c = divmod(f, nx)
    return (r - 1) * nx + c, r * nx + c


def load(path, grid, z, par, wd):
    """{(axis, f): crest} for the deck's breaklinefile (crest source as the module doc says)."""
    from . import deckio as dio
    lines = read_lines(path)
    fine = None
    dem = par.get("breaklinedem")
    if dem not in (None, True):
        fine = FineDEM(os.path.join(wd, str(dem)), dio._read_asc)
    width = WIDTH_DEFAULT
    w = par.get("breakline_width")
    if w not in (None, True):
        try:
            width = float(w)
        except ValueError:
            raise BreaklineError("breakline_width ({!r}) is not a number".format(w))
    return place(lines, grid, z, fine, width)


def kernel_pack(crest, nx, zshift=0.0):
    """(block, ok_bits): BLOCK reals per crest face sorted by key = 2 f + axis (key hi, key lo,
    crest - zshift, 0), and [(cell, bit)] marking each face on the cell west / north of it."""
    rows, bits = [], []
    for (ax, f), zc in crest.items():
        hi, lo = divmod(2 * f + ax, int(KEY_BASE))
        rows.append([hi, lo, zc - zshift, 0.0])
        L, _R = face_cells((ax, f), nx)
        bits.append((L, OK_CX if ax == 0 else OK_CY))
    rows.sort(key=lambda r: r[0] * KEY_BASE + r[1])
    return np.asarray(rows, float).ravel(), bits


def summary(crest, z, nx, dx):
    """A short dict for the run's stats: faces, length and the crest's rise above the higher of
    each face's two cells."""
    if not crest:
        return {"faces": 0, "length_m": 0.0, "rise_m_mean": 0.0, "rise_m_max": 0.0}
    rise = []
    for key, zc in crest.items():
        L, R = face_cells(key, nx)
        rise.append(zc - max(z.flat[L], z.flat[R]))
    rise = np.asarray(rise)
    return {"faces": len(crest), "length_m": round(len(crest) * dx, 1),
            "rise_m_mean": round(float(rise.mean()), 3), "rise_m_max": round(float(rise.max()), 3)}


def refuse(par, engine):
    """The engines that do not run breaklines yet stop rather than run the deck without them."""
    if par.get("breaklinefile") not in (None, True):
        return ("the .par file has a breaklinefile, which Boann's {} engine does not run yet. "
                "Use the ACC or FV1 engine for breaklines.".format(engine))
    return None
