"""Hydraulic structures for Boann: weirs, road overtopping, gates and pumps (Boann solver-additions
research 2026-12-07, item 2).

A structure file (`structurefile`, GeoJSON) holds one feature per structure. Its `type` property
says what it is:

  weir   a LineString along a weir, levee or embankment crest. The line is snapped to cell edges
         (the same watertight staircase as breaklines) and on every face it runs along the face
         discharge follows the weir law (how each engine applies it: below):
             free       q = C H^1.5                         (H = upstream energy level - crest)
             drowned    q = C H^1.5 (1 - (Hd / H)^n)^0.385   (Villemonte 1947; Hd = downstream
                                                             level - crest, n = 1.5 rectangular)
         The Villemonte factor has an infinite slope as Hd / H -> 1, which sets a level-driven
         link chattering; above Hd / H = 0.95 it is taken as a straight line to 0 at 1, so the
         law stays continuous and its slope finite. C defaults to 1.705 m^0.5/s, critical flow
         over a broad crest, sqrt(g) (2/3)^1.5, the same as the breakline cap.
  road   a weir with road-overtopping defaults: C = 1.656 m^0.5/s (the FHWA HDS-5 roadway
         overtopping coefficient Cr = 3.0 in US units times the SI unit factor 0.552). HDS-5
         reads its submergence factor kt off a chart; Boann uses the Villemonte form above
         instead (stated in the run report). A road line that names a culvert (`culvert`
         property) is reported with it as one crossing: culvert flow + overtopping flow.
  gate   a LineString across a channel at a gated opening: a sill (`sill`, or the face bed) and
         an opening height above it (`opening`: metres, or [[hours, metres], ...] for a gate
         that is moved). Per metre of gate width:
             lip clear of the water (H <= a)     the sill is a weir, q = C H^1.5 (drowned as above)
             free sluice (tailwater below lip)   q = Cc a sqrt(2 g H) / sqrt(1 + Cc a / H)
                                                 (Bernoulli from the pool to the vena contracta,
                                                 depth Cc a; Henderson 1966 sec. 6.5)
             submerged (tailwater above lip)     q = Cs a sqrt(2 g (H - Hd))
         the smaller of the gate law and the sill weir (whichever controls), the submerged law
         blended in over the first 5 % of the opening above the lip so the switch is continuous.
         Cc = 0.61, Cs = 0.61 unless the feature says otherwise; `width` (m) is the gate width
         (default: the line's length).
  pump   a LineString from the intake (first vertex) to the outlet (last vertex). It moves Q from
         the intake cells to the outlet cells through the culvert link (culvert.py: the same
         patches, relaxation and draw cap, mass exact), Q from the pump curve at the static lift
         (outlet level - intake level), `curve` [[lift m, Q m3/s], ...] with lift ascending (or a
         fixed `q`); it starts when the intake level reaches `on` and stops when it falls to `off`
         (default `on`). Past the last lift of the curve the pump gives the last Q, so end the
         curve at its shut-off head (Q 0). `radius` (m) widens the intake and outlet to every
         cell within it (default: the one cell).

H is on the upstream ENERGY level, as for bridges: level + min(v^2 / 2g, h / 2), v the approach
velocity in the upstream cell. On a 2 m grid the level-only head read the free weir about 4 % high.
No flow runs against the levels (the law runs from the higher level to the lower).

How the engines apply the law:
  ACC, NIT  a cap: the solver's own face discharge stands unless it is larger than the law, then
            it is the law (with the sign of the solver's). The solver keeps its inertia below the
            law, so a pool behind a weir does not ring (replacing the discharge outright set the
            pool cells chattering on ACC).
  FV1       a replacement: the HLLC flux of a step passes too little to ever reach the cap, so
            the face mass flux IS the law, from the levels one cell further out (the cells next to
            a weir are drawn down by the jet), at most sqrt(g h^3) of the giving cell's depth h
            above the crest (no more than that cell can give at critical flow, so a gate opening
            onto a dry bed does not clip). The momentum flux is the law's jet on each side, each
            side keeping its own hydrostatic pressure, so the pool sees the weir as a wall and the
            jet lands with its own momentum.
The solver's own positivity limit then applies as for every face.

Face structures replace the breakline crest on their faces (a weir line drawn over a breakline
wins there). The share of each face that is structure is w = (structure length) / (snapped
staircase length): a weir drawn at 45 degrees runs along sqrt(2) times its length of cell edges,
and its law is scaled back to its own length; a 3 m gate on a 10 m cell face passes 3 m of flow.

The crest of a weir or road face comes from the line's z, its crest_z, or the deck's breaklinedem, as
for a breakline; with none of them it is the model DEM's own ground. Where the breaklinedem has no
height between two places where it has, the crest runs straight from the one to the other, but stands no
higher above the model ground along the line than it does there: a road that comes down from a levee to
the plain stays at grade, if the breaklinedem reaches the levee's foot, and a level levee stays level,
if the model DEM shows it as well in the gap as beside it. A gap of one or two faces, or a line
that ends one face past the last crest read, has the crest next to it. Where the line runs on further it is
at the model ground. Both warn when a face is more than one face from a crest read (structure_warnings in the
run's stats); with none read at all the run stops.

Engines: ACC, FV1, FV2, DG2, NIT and sub-grid FV (NIT and sub-grid FV on their coarse faces, the law
summed over each face's sub-edges, crest = the higher of the structure's and the sub-edge's sill).
Only the quadtree solvers stop with a message on a deck with a structure file.

Written from the textbook weir and sluice-gate equations (Henderson 1966, Open Channel Flow, ch. 6;
Chow 1959), Villemonte (1947, Engineering News-Record 139) and FHWA HDS-5 (roadway overtopping);
no other model's code was read.
"""
import json
import math
import os

import numpy as np

from . import bc9
from . import breakline as bl

G = 9.80665
C_WEIR = 1.705              # m^0.5/s: critical flow over a broad crest, sqrt(g) (2/3)^1.5
C_ROAD = 1.656              # m^0.5/s: HDS-5 roadway Cr 3.0 (US) x 0.552 (SI unit factor)
N_VILLEMONTE = 1.5          # rectangular weir exponent in Villemonte's formula
CC_GATE = 0.61              # gate contraction coefficient (free sluice)
CS_GATE = 0.61              # submerged gate discharge coefficient
LIN_S = 0.95                # Villemonte factor linear from here to 0 at Hd / H = 1
SWITCH_BAND = 0.05          # gate free -> submerged blend: tailwater 0..this x opening above lip
SBLK = 8                    # reals per structure row in the kernels' law block
KIND = {"weir": 1, "road": 1, "gate": 2}
NO_SILL = -3.0e38           # a face whose sill is its own bed (max of its two cells)


class StructureError(ValueError):
    pass


class _Opening:
    """A gate opening over time: knots (s, m); sample(t) holds the end values."""

    def __init__(self, ts, vs):
        self.ts = np.asarray(ts, float)
        self.vs = np.asarray(vs, float)

    def sample(self, t):
        return float(np.interp(t, self.ts, self.vs))

    def ends(self, t0, t1):
        """bc9.Series.ends"""
        return bc9.Series("gate", self.ts, self.vs).ends(t0, t1)


def opening_times(placed):
    """The knot times (s) of every gate opening that is a time series."""
    return np.concatenate([np.zeros(0)] + [s.opening.ts for s in (placed.rows if placed else ())
                                           if hasattr(getattr(s, "opening", None), "ts")])


SUDDEN_S = 10.0         # a gate that moves this fast is sudden (sudden_times)
SUDDEN_SHARE = 0.1


def sudden_times(placed):
    """The knots (s) of the gate openings at which a gate moves suddenly: by over a tenth of its largest
    opening within 10 s either side. ACC and NIT end their full step there (15.0.0); a gate that
    moves slower acts from the next one, a step late at most."""
    out = [np.zeros(0)]
    for s in (placed.rows if placed else ()):
        op = getattr(s, "opening", None)
        if not hasattr(op, "ts"):
            continue
        ts, vs = np.asarray(op.ts, float), np.asarray(op.vs, float)
        big = SUDDEN_SHARE * float(np.max(vs, initial=0.0))
        hit = []
        for t in np.unique(ts):
            near = np.concatenate([np.interp([t - SUDDEN_S, t + SUDDEN_S], ts, vs),
                                   vs[(ts >= t - SUDDEN_S) & (ts <= t + SUDDEN_S)]])
            if np.ptp(near) > big:
                hit.append(t)
        out.append(np.asarray(hit, float))
    return np.concatenate(out)


class Structure:
    """One structure from the file."""

    def __init__(self, name, kind, xy, z=None, props=None):
        self.name = name
        self.kind = kind
        self.xy = np.asarray(xy, float)
        self.z = None if z is None else np.asarray(z, float)
        p = dict(props or {})
        self.props = p

        def num(key, default=None, lo=None):
            v = p.get(key, default)
            if v is None:
                return None
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise StructureError("{} {}: {} ({!r}) is not a number".format(kind, name, key, v))
            if lo is not None and not v >= lo:
                raise StructureError("{} {}: {} must be {} or more".format(kind, name, key, lo))
            return v

        seg = np.hypot(*np.diff(self.xy, axis=0).T) if len(self.xy) > 1 else np.zeros(0)
        self.length = float(seg.sum())
        if kind in ("weir", "road", "gate") and self.length <= 0.0:
            raise StructureError("{} {}: the line has no length".format(kind, name))
        self.c = num("c", C_ROAD if kind == "road" else C_WEIR, 0.0)
        self.n = num("n", N_VILLEMONTE, 0.1)
        self.crest = num("crest_z")
        if kind == "gate":
            self.crest = num("sill", self.crest)
        if self.crest is not None and not math.isfinite(self.crest) and (
                kind == "pump" or (kind != "gate" and self.z is not None)
                or (kind == "gate" and p.get("sill") is None and math.isnan(self.crest))):
            # not used (a pump's, or one beside the line's own z), or a blank in a gate's attribute
            # table, whose sill is then the face bed: as if it were not given
            self.crest = None
        if self.crest is not None and not math.isfinite(self.crest):
            # NaN or Infinity: no face could take it, and the line was an opening at ground level
            raise StructureError("{} {}: its {} ({}) is not a finite number; a wall meant never to "
                                 "overtop can take 9999".format(
                                     kind, name, "sill" if p.get("sill") is not None else "crest_z",
                                     self.crest))
        if kind == "gate":
            self.cc = num("cc", CC_GATE, 0.0)
            self.cs = num("cs", CS_GATE, 0.0)
            self.width = num("width", self.length, 0.0)
            op = p.get("opening")
            if op is None:
                raise StructureError("gate {}: needs an opening (m, or [[hours, m], ...])".format(
                    name))
            if isinstance(op, (list, tuple)):
                try:
                    # by time alone: two knots at one time are a sudden step, in the order written
                    knots = sorted(((float(a) * 3600.0, float(b)) for a, b in op),
                                   key=lambda k: k[0])
                except (TypeError, ValueError):
                    raise StructureError("gate {}: opening must be [[hours, metres], ...]".format(
                        name))
                if not knots or min(b for _a, b in knots) < 0.0:
                    raise StructureError("gate {}: openings must be 0 or more".format(name))
                self.opening = _Opening([a for a, _b in knots], [b for _a, b in knots])
            else:
                self.opening = num("opening", None, 0.0)
        self.culvert = p.get("culvert")
        if kind == "pump":
            if len(self.xy) < 2:
                raise StructureError("pump {}: needs an intake and an outlet point".format(name))
            self.on = num("on")
            if self.on is None:
                raise StructureError("pump {}: needs an `on` level (m)".format(name))
            self.off = num("off", self.on)
            if self.off > self.on:
                raise StructureError("pump {}: `off` ({}) is above `on` ({})".format(
                    name, self.off, self.on))
            self.radius = num("radius", 0.0, 0.0)
            curve = p.get("curve")
            if curve is None:
                q = num("q", None, 0.0)
                if q is None:
                    raise StructureError("pump {}: needs a `curve` [[lift, Q], ...] or a `q`"
                                         .format(name))
                curve = [[0.0, q]]
            try:
                pts = [(float(a), float(b)) for a, b in curve]
            except (TypeError, ValueError):
                raise StructureError("pump {}: curve must be [[lift m, Q m3/s], ...]".format(name))
            if any(b < 0.0 for _a, b in pts):
                raise StructureError("pump {}: pump flows must be 0 or more".format(name))
            if any(b2[0] <= b1[0] for b1, b2 in zip(pts[:-1], pts[1:])):
                raise StructureError("pump {}: the curve's lifts must rise".format(name))
            if len(pts) == 1:
                pts = [pts[0], (pts[0][0] + 1.0e6, pts[0][1])]
            self.curve = np.asarray(pts, float)


def read_structures(path):
    """[Structure] from a GeoJSON FeatureCollection of LineStrings with a `type` property."""
    with open(path, encoding="utf-8") as f:
        try:
            gj = json.load(f)
        except ValueError as e:
            raise StructureError("{}: not valid GeoJSON ({})".format(path, e))
    feats = gj.get("features", [gj]) if gj.get("type") == "FeatureCollection" else [gj]
    out, names = [], set()
    for i, ft in enumerate(feats):
        g = ft.get("geometry", ft) or {}
        props = ft.get("properties") or {}
        kind = str(props.get("type", "")).strip().lower()
        if kind not in ("weir", "road", "gate", "pump"):
            raise StructureError("{}: feature {} has type {!r}; use weir, road, gate or pump"
                                 .format(path, i + 1, props.get("type")))
        name = str(props.get("name") or "{}{}".format(kind, i + 1))
        if name in names:
            raise StructureError("{}: two structures are named {}".format(path, name))
        names.add(name)
        if g.get("type") != "LineString":
            raise StructureError("{}: {} {} is a {}, not a LineString".format(
                path, kind, name, g.get("type")))
        cs = g.get("coordinates") or []
        xy = [(float(c[0]), float(c[1])) for c in cs]
        z = [float(c[2]) for c in cs] if cs and all(len(c) >= 3 for c in cs) else None
        # reject NaN / Infinity before they reach bl.snap's int(round(...)) (Boann audit L5:
        # an Infinity coordinate raised a raw OverflowError, a NaN a raw ValueError)
        if not all(math.isfinite(v) for pt in xy for v in pt) or (
                z is not None and not all(math.isfinite(v) for v in z)):
            raise StructureError("{}: {} {} has a coordinate or height that is not a finite "
                                 "number (NaN or Infinity)".format(path, kind, name))
        out.append(Structure(name, kind, xy, z, props))
    return out


class _GridDEM:
    """The model DEM read like breakline.FineDEM (the crest source when the deck gives none)."""

    def __init__(self, grid, z):
        self.z = np.where(grid.valid, np.asarray(z, float), np.nan)
        self.ny, self.nx = self.z.shape
        self.dx, self.xll, self.ytop = grid.dx, grid.xll, grid.ytop

    at = bl.FineDEM.at


class _Under(_GridDEM):
    """The model ground along the line, read at the points the crest's DEM src is read at; with `read`
    only at those where src has a height, so that a crest and the ground under it come from the same
    points. Linear between the cell centres: at the
    ground of the nearest one, a road down the side of a levee stood up to half a cell of that slope
    above or below grade."""

    def __init__(self, grid, z, src, read=False):
        _GridDEM.__init__(self, grid, z)
        self.cell, self.src, self.dx = grid.dx, src, src.dx      # dx: across the line as src
        self.read = read

    def at(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        i = np.clip((x - self.xll) / self.cell - 0.5, 0.0, self.nx - 1.0)
        j = np.clip((self.ytop - y) / self.cell - 0.5, 0.0, self.ny - 1.0)
        i0, j0 = np.floor(i).astype(np.int64), np.floor(j).astype(np.int64)
        i1, j1 = np.minimum(i0 + 1, self.nx - 1), np.minimum(j0 + 1, self.ny - 1)
        a, b, z = i - i0, j - j0, self.z
        v = ((1.0 - b) * ((1.0 - a) * z[j0, i0] + a * z[j0, i1]) +
             b * ((1.0 - a) * z[j1, i0] + a * z[j1, i1]))
        v = np.where(np.isfinite(v), v, z[np.rint(j).astype(np.int64), np.rint(i).astype(np.int64)])
        return np.where(np.isfinite(self.src.at(x, y)), v, np.nan) if self.read else v


class Placed:
    """Face structures on a grid: faces {(axis, f): (crest or NO_SILL, row)} and the rows."""

    def __init__(self):
        self.faces = {}
        self.rows = []            # Structure per row
        self.share = []           # w per row
        self.nfaces = []
        self.pumps = []           # Structure (pumps go on the culvert link)
        self.warnings = []        # for the run's stats (structure_warnings) and run.json


def _face(edge, grid):
    """(axis, f) of a snapped edge between two valid cells of the grid, else None."""
    nx = grid.nx
    if not bl._on_grid(edge, nx, grid.ny):
        return None
    ax, r, c = edge[:3]
    if ax == 0:
        L, R, f = r * nx + c - 1, r * nx + c, r * (nx + 1) + c
    else:
        L, R, f = (r - 1) * nx + c, r * nx + c, r * nx + c
    return (ax, f) if grid.valid.flat[L] and grid.valid.flat[R] else None


def _sills(edges, dx, grid, z):
    """The lowest sill of the model ground along each edge of bl.snap on cells dx wide, a sill being the
    higher of the two cells either side of it: what the water meets there with no crest. grid, z: the
    deck's own DEM, its cells dx wide or a whole part of it (the coarse grid of NIT and sub-grid FV). An
    edge with no two valid cells there (past the border, on NoData) has the ground of those before and
    after it along the line; with no such edge at all nothing is known of the ground: -inf."""
    n = max(int(round(dx / grid.dx)), 1)
    g = np.where(grid.valid, np.asarray(z, float), np.nan)
    out = np.full(len(edges), np.nan)
    for k, (ax, r, c) in enumerate(e[:3] for e in edges):
        a, i, j = (g, r * n, c * n) if ax == 0 else (g.T, c * n, r * n)      # j: across the edge
        if 0 < j < a.shape[1] and i >= 0:
            sill = np.maximum(a[i:i + n, j - 1], a[i:i + n, j])
            if np.isfinite(sill).any():
                out[k] = np.nanmin(sill)
    has = np.flatnonzero(np.isfinite(out))
    return np.interp(np.arange(len(edges)), has, out[has]) if len(has) else np.full(len(edges), -np.inf)


# a gap of a face or two has the crest beside it, and a warning where that is this much above the one a
# longer gap would have (m)
NEAR_OVER = 0.3


def _carry(lo, miss, s, edges, ground, line, under, out, dem_name):
    """{face: crest} for the faces `miss` [(index along the line, face, whether the face before or after
    it has a crest read)] with no crest of their own.

    Between two crests read along the line it is linear along the line from one to the other, but no higher
    above the model ground along the line (line: per edge, read as the crest is) than the crest is at the
    two, that height linear along the line too (under: that ground at the points the crest was read at),
    and never below the ground the water meets (ground: _sills). Left out, the gap would be an opening at ground level; the crest's elevation alone would make
    a wall of a road that comes down from a levee to the plain and climbs the next one; and its height
    alone, which is known only as well as the model DEM shows the levee, would put a level crest up to a
    metre too high or too low. The ground is that along the line and not the highest on a coarse face, which
    is the bank of a ditch the road goes down into. A gap whose faces are all next to a crest read has
    theirs, the lower of two: the DEM of a levee on coarse cells is too rough a guide for so short a way.
    Past the last crest read at either end nothing
    says how the line goes on (a road leaving the levee the breaklinedem was clipped to comes down to
    grade; that levee's height carried along it would be a wall), so it is NO_SILL, the model ground,
    but for the face next to that read, which stands as high above its ground as the read does. Both
    warn, and so does a short gap whose crest is over NEAR_OVER above what the ground there gives; with no
    crest at all the run stops. A line with its own
    heights has no such faces."""
    x, y = edges[miss[0][0]][3:5]
    fix = ("give z on the line's vertices or a crest_z property, or a breaklinedem that covers the "
           "line")
    read = np.flatnonzero(np.isfinite(lo))
    if not len(read):
        raise StructureError(
            "{} {}: no crest can be read for it: the breaklinedem {} has no height within reach of "
            "the line on the model grid (NoData, or outside it; the first face at x {:.0f}, "
            "y {:.0f}), so water would cross it at ground level: {}".format(
                s.kind, s.name, dem_name, x, y, fix))
    # a crest below the ground is no lower than the ground to the water
    high = np.maximum(lo[read] - np.where(np.isfinite(under), under, ground)[read], 0.0)
    line = np.where(np.isfinite(line), np.maximum(line, ground), ground)
    gaps = np.searchsorted(read, [m for m, _k, _near in miss])
    long = {g for g, (_m, _k, near) in zip(gaps, miss) if not near}
    got, over = {}, {}                   # face: (crest, index, near); of two copies the higher
    for g, (m, k, near) in zip(gaps, miss):
        v = NO_SILL
        if near or read[0] < m < read[-1]:
            v = float(np.interp(m, read, lo[read]))
            if np.isfinite(line[m]):
                v = max(float(ground[m]), min(v, float(line[m]) + float(np.interp(m, read, high))))
        if g not in long:
            by = min(float(lo[j]) for j in (m - 1, m + 1) if 0 <= j < len(lo) and np.isfinite(lo[j]))
            if by > v + NEAR_OVER:
                over[k] = (by - v, m)
            v = by
        if k not in got or v > got[k][0]:
            got[k] = (v, m, near)
    crest = {k: v[0] for k, v in got.items()}
    if over:
        out.warnings.append(
            "{} {}: the breaklinedem {} has no height at {} of its faces (the first at x {:.0f}, y {:.0f}), "
            "next to a crest read, and they have that crest, up to {:.2f} m higher than the model ground "
            "there suggests: right for a levee or a bridge deck, a dam where a road goes down through a "
            "stream. Check it, or {}".format(
                s.kind, s.name, dem_name, len(over), *edges[min(m for _d, m in over.values())][3:5],
                max(d for d, _m in over.values()), fix))
    far = [v for v in got.values() if not v[2]]
    if not far:
        return crest
    gap = [v for v in far if v[0] > NO_SILL]
    past = [v for v in far if v[0] == NO_SILL]
    said = []
    if gap:
        said.append("{} in a gap between crests read along the line (the first at x {:.0f}, y {:.0f}) "
                    "have the crest straight from one to the other, but no higher above the model ground "
                    "than it is there: {:.2f} to {:.2f} m, which is up to {:.2f} m above the ground along "
                    "the line. That is right for a road at grade whose breaklinedem reaches the foot of "
                    "the levees it leaves, or a level levee that the model DEM shows, not for a level crest "
                    "over a low spot".format(
                        len(gap), *edges[gap[0][1]][3:5], min(v[0] for v in gap),
                        max(v[0] for v in gap),
                        max([v[0] - line[v[1]] for v in gap if np.isfinite(line[v[1]])] + [0.0])))
    if past:
        said.append("{} past the last crest read (the first at x {:.0f}, y {:.0f}) are at the model "
                    "ground, so water crosses them at ground level".format(
                        len(past), *edges[past[0][1]][3:5]))
    out.warnings.append(
        "{} {}: the breaklinedem {} has no height at {} of its faces (NoData, or outside it): {}. "
        "Check it, or {}".format(s.kind, s.name, dem_name, len(far), "; ".join(said), fix))
    return crest


def place(structs, grid, z, fine=None, width=bl.WIDTH_DEFAULT, faces_of=None, dem_name="",
          own=None):
    """Snap weir / road / gate lines to the grid's faces. z: the model DEM (row 0 north); fine:
    a breakline.FineDEM for crests (the model DEM when None), dem_name its name for the messages.
    faces_of(axis, f) -> (L, R) cells. own: (grid, z) of the deck's own DEM when grid is a coarser one
    (breakline._edge_lows, _sills)."""
    out = Placed()
    nx, ny, dx = grid.nx, grid.ny, grid.dx
    src = fine if fine is not None else _GridDEM(grid, z)
    ext = bl._extent(own[0]) if own is not None else None
    for s in structs:
        if s.kind == "pump":
            out.pumps.append(s)
            continue
        edges = bl.snap(s.xy, nx, ny, dx, grid.xll, grid.ytop)
        keys = []
        for e in edges:
            k = _face(e, grid)
            if k is not None:
                keys.append(k)
        if not keys:
            raise StructureError("{} {}: the line crosses no face between two valid cells".format(
                s.kind, s.name))
        # crest per face: the gate's sill, or z / crest_z / the crest DEM as breaklines do
        crest = {}
        if s.kind == "gate":
            for k in keys:
                crest[k] = NO_SILL if s.crest is None else s.crest
        else:
            line = bl.Line(s.name, s.xy, s.z, s.crest)
            spacing = min(dx, src.dx) / 4.0
            # every edge of the line takes its own points, off the grid and on NoData too, so the
            # crest there stays off the last face between two valid cells
            edges, lo = bl._edge_lows(line, grid, spacing, src, width, ext)
            miss = []
            for m, e in enumerate(edges):
                k = _face(e, grid)
                if k is None:
                    continue
                v = lo[m]
                if not np.isfinite(v):
                    nb = [lo[j] for j in (m - 1, m + 1) if 0 <= j < len(edges) and
                          np.isfinite(lo[j])]
                    if not nb or np.isnan(v) and not isinstance(src, _GridDEM):
                        miss.append((m, k, bool(nb)))
                        continue
                    v = min(nb)
                crest[k] = float(v)
            miss = [q for q in miss if q[1] not in crest]
            if isinstance(src, _GridDEM):
                crest.update((k, NO_SILL) for _m, k, _near in miss)      # the model's own ground
            elif miss:
                dem = own or (grid, z)
                along, under = (bl._edge_lows(line, grid, spacing, _Under(*dem, src, read), width, ext)[1]
                                for read in (False, True))
                crest.update(_carry(lo, miss, s, edges, _sills(edges, dx, *dem), along, under, out, dem_name))
        row = len(out.rows)
        n = len(crest)
        span = s.width if s.kind == "gate" else _length_inside(s.xy, grid)
        out.rows.append(s)
        out.nfaces.append(n)
        out.share.append(min(span / (n * dx), 1.0) if n else 0.0)
        for k, v in crest.items():
            out.faces[k] = (v, row)
    return out


def _length_inside(xy, grid):
    """Length of the polyline inside the grid's extent (a line drawn past the edge counts only
    what lies over the cells)."""
    pts, _ss, _s = bl.densify(np.asarray(xy, float), grid.dx / 8.0)
    mid = 0.5 * (pts[1:] + pts[:-1])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    x0, x1 = grid.xll, grid.xll + grid.nx * grid.dx
    y0, y1 = grid.ytop - grid.ny * grid.dx, grid.ytop
    inside = (mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1)
    return float(seg[inside].sum())


def load(path, grid, z, par, wd, fine_grid=None):
    """Placed structures for the deck's structurefile (crest source: z on the vertices, a
    crest_z / sill property, the deck's breaklinedem, else the model DEM itself, or fine_grid =
    (grid, z), the deck's own DEM, for an engine on a coarser grid). A breaklinedem a weir or road
    takes its crest from is checked as for a breakline (breakline.check_fine_dem: one that misses
    the grid, or reads as feet, stops). Its warnings are in the result's `warnings`."""
    from . import deckio as dio
    structs = read_structures(path)
    fine = None
    said = []
    dem = par.get("breaklinedem")
    if dem not in (None, True):
        fine = bl.FineDEM(os.path.join(wd, str(dem)), dio._read_asc)
        if any(s.kind in ("weir", "road") and s.z is None and s.crest is None for s in structs):
            g, gz = fine_grid if fine_grid is not None else (grid, z)
            said = bl.check_fine_dem(fine, g, gz, str(dem), bl.heights_checked(par))
    elif fine_grid is not None:
        fine = _GridDEM(*fine_grid)
    width = bl.WIDTH_DEFAULT
    w = par.get("breakline_width")
    if w not in (None, True):
        try:
            width = float(w)
        except ValueError:
            raise StructureError("breakline_width ({!r}) is not a number".format(w))
    out = place(structs, grid, z, fine, width, dem_name=str(dem), own=fine_grid)
    out.warnings = said + out.warnings
    return out


def crest_pack(crest, placed, nx, series_index, zshift=0.0):
    """(block, ok_bits): the crest-face block of breakline.kernel_pack with the structure faces
    in it (word 3 = 1 + the structure's row; for a plain breakline face 0, or minus its own weir
    coefficient), then SBLK reals per structure row: kind (1 weir, 2 gate), C, Cc, Cs, n, opening
    series index (gate), w (the structure's share of each face), pad.
    series_index(value_or_series) -> the kernel series index of a gate's opening."""
    rows = []
    bits = []
    crest = bl.CrestFaces(crest)
    merged = {k: (v, -1) for k, v in crest.items()}
    if placed is not None:
        for k, v in placed.faces.items():
            merged[k] = v
    for (ax, f), (zc, row) in merged.items():
        hi, lo = divmod(2 * f + ax, int(bl.KEY_BASE))
        rows.append([hi, lo, (zc - zshift) if zc > NO_SILL else NO_SILL,
                     float(row + 1) if row >= 0 else crest.word((ax, f))])
        L, _R = bl.face_cells((ax, f), nx)
        bits.append((L, bl.OK_CX if ax == 0 else bl.OK_CY))
    rows.sort(key=lambda r: r[0] * bl.KEY_BASE + r[1])
    law = []
    if placed is not None:
        for s, w in zip(placed.rows, placed.share):
            if s.kind == "gate":
                si = series_index(s.opening)
                law.append([2.0, s.c, s.cc, s.cs, s.n, float(si), w, 0.0])
            else:
                law.append([1.0, s.c, 0.0, 0.0, s.n, 0.0, w, 0.0])
    block = np.asarray(rows, float).ravel()
    if law:
        block = np.concatenate([block, np.asarray(law, float).ravel()])
    return block, bits


# -- the laws in float64 (tests, and the reference for the kernels) -------------------------------

def villemonte(s, n=N_VILLEMONTE):
    """Q / Q_free at downstream / upstream head ratio s, linear from LIN_S to 0 at s = 1."""
    if s <= 0.0:
        return 1.0
    if s >= 1.0:
        return 0.0
    if s < LIN_S:
        return (1.0 - s ** n) ** 0.385
    f0 = (1.0 - LIN_S ** n) ** 0.385
    return f0 * (1.0 - s) / (1.0 - LIN_S)


def weir_q(H, Hd, c=C_WEIR, n=N_VILLEMONTE):
    """Discharge per metre over a weir: upstream head H, downstream head Hd (both over the
    crest; Hd <= 0 free)."""
    if H <= 0.0:
        return 0.0
    return c * H ** 1.5 * villemonte(max(Hd, 0.0) / H, n)


def gate_q(H, Hd, a, c=C_WEIR, cc=CC_GATE, cs=CS_GATE, n=N_VILLEMONTE, g=G):
    """Discharge per metre through a gate of opening a over a sill: H, Hd the upstream and
    downstream heads over the sill."""
    if H <= 0.0 or a <= 0.0:
        return 0.0
    qw = weir_q(H, Hd, c, n)
    if H <= a:
        return qw
    qf = cc * a * math.sqrt(2.0 * g * H) / math.sqrt(1.0 + cc * a / H)
    qg = qf
    if Hd > a:
        qs = cs * a * math.sqrt(2.0 * g * max(H - Hd, 0.0))
        wb = min(max((Hd - a) / (SWITCH_BAND * a), 0.0), 1.0)
        qg = qf + wb * (min(qs, qf) - qf)
    return min(qw, qg)


def pump_q(curve, lift):
    """The pump curve at a lift (m): linear between points, the first Q below the first lift,
    the last Q past the last."""
    curve = np.asarray(curve, float)
    return float(np.interp(lift, curve[:, 0], curve[:, 1]))


# -- pumps on the culvert link ---------------------------------------------------------------------

class _PumpEnds:
    """What culvert.kernel_pack and culvert.summary read off a link's .c."""

    def __init__(self, s, zin, zout):
        self.name = s.name
        self.inv_up, self.inv_dn = float(zin), float(zout)


class PumpLink:
    """A pump placed on a grid as a culvert link (culvert.kernel_pack packs it: eqcap -1 marks
    it, hwmax / dhmax forward hold the on / off levels, its table the curve's lifts then flows)."""

    pump = True
    br = 0.0

    def __init__(self, s, grid, z):
        self.s = s

        def cells(x, y):
            j0, i0 = grid.cell_of(x, y)
            if not (grid.inside(j0, i0) and grid.valid[j0, i0]):
                raise StructureError("pump {}: its end ({:.1f}, {:.1f}) is not on a valid cell"
                                     .format(s.name, x, y))
            out = [(j0, i0)]
            if s.radius > 0.0:
                k = int(math.ceil(s.radius / grid.dx))
                for j in range(j0 - k, j0 + k + 1):
                    for i in range(i0 - k, i0 + k + 1):
                        if (j, i) == (j0, i0) or not grid.inside(j, i) or not grid.valid[j, i]:
                            continue
                        if math.hypot(float(grid.x_centre(i)) - x,
                                      float(grid.y_centre(j)) - y) <= s.radius:
                            out.append((j, i))
            return out

        (x0, y0), (x1, y1) = s.xy[0], s.xy[-1]
        self.pin = cells(x0, y0)
        self.pout = cells(x1, y1)
        if set(self.pin) & set(self.pout):
            raise StructureError("pump {}: its intake and outlet cells overlap".format(s.name))
        self.sin, self.sout = self.pin, self.pout
        self.c = _PumpEnds(s, min(z[j, i] for j, i in self.pin), min(z[j, i] for j, i in self.pout))
        self.on, self.off = s.on, s.off
        tab = np.vstack([s.curve[:, 0], s.curve[:, 1]])
        self.tab_f = self.tab_r = tab
        self.tab_fb = self.tab_rb = None
        self.hwmax, self.dhmax_f, self.dhmax_r = s.on, s.off, 0.0


def pump_links(placed, grid, z):
    return [PumpLink(s, grid, z) for s in (placed.pumps if placed is not None else [])]


def pump_links_coarse(placed, grid, z):
    """Pumps on a coarser grid (NIT): a pump whose two ends share a coarse cell is left out."""
    links, notes = [], []
    for s in (placed.pumps if placed is not None else []):
        if grid.cell_of(*s.xy[0]) == grid.cell_of(*s.xy[-1]):
            notes.append("pump {}: intake and outlet are in one {:g} m cell, so it is left out"
                         .format(s.name, grid.dx))
            continue
        links.append(PumpLink(s, grid, z))
    return links, notes


# -- reporting --------------------------------------------------------------------------------------

def face_flows(placed, qx, qy, dx):
    """Discharge (m3/s) through each face structure, signed along its line's normal is not
    meaningful for a staircase, so it is the sum over its faces of |q| dx with the sign of the
    larger part (positive = the way most of it runs). qx / qy: the engine's face discharges
    per metre, shaped (ny, nx + 1) / (ny + 1, nx)."""
    nx = qy.shape[1]
    out = []
    for row in range(len(placed.rows)):
        pos = neg = 0.0
        for (ax, f), (_z, r) in placed.faces.items():
            if r != row:
                continue
            if ax == 0:
                v = float(qx.flat[f])
            else:
                rr, cc = divmod(f, nx)
                v = float(qy[rr, cc])
            if v > 0.0:
                pos += v
            else:
                neg -= v
        out.append((pos - neg) * dx if pos >= neg else -(neg - pos) * dx)
    return out


def write_series(root, placed, rows, culvert_names=()):
    """<root>.structure: time, then Q (m3/s) per weir / road / gate, then per crossing (a road
    that names a culvert) the crossing's total, culvert + road."""
    names = [s.name for s in placed.rows]
    cross = crossings(placed, culvert_names)
    with open(root + ".structure", "w", encoding="utf-8") as f:
        f.write("Time " + " ".join("{}_Q".format(n) for n in names) +
                "".join(" {}_crossing_Q".format(placed.rows[r].name) for r, _k in cross) + "\n")
        for r in rows:
            f.write("{:.3f} ".format(r[0]) + " ".join("{:.4f}".format(v) for v in r[1]) +
                    "".join(" {:.4f}".format(r[1][ri] + r[2][ck]) for ri, ck in cross) + "\n")


def crossings(placed, culvert_names):
    """[(row, culvert index)] for each road / weir that names a culvert in the deck."""
    idx = {n: k for k, n in enumerate(culvert_names)}
    out = []
    for r, s in enumerate(placed.rows):
        if s.culvert is not None:
            if str(s.culvert) not in idx:
                raise StructureError("{} {}: culvert {!r} is not in the culvert file".format(
                    s.kind, s.name, s.culvert))
            out.append((r, idx[str(s.culvert)]))
    return out


def summary(placed, peaks, say=None):
    """The run stats' structures list: per face structure its faces, share and peak |Q|."""
    out = []
    for s, n, w, pk in zip(placed.rows, placed.nfaces, placed.share, peaks):
        d = {"name": s.name, "type": s.kind, "faces": n, "share": round(w, 4),
             "peak_q_m3s": round(pk, 4)}
        if s.culvert is not None:
            d["culvert"] = str(s.culvert)
        out.append(d)
        if say:
            say("{} {}: {} faces, peak flow {:.3f} m3/s{}".format(
                s.kind, s.name, n, pk, " (Villemonte drowning in place of the HDS-5 kt chart)"
                if s.kind == "road" else ""))
    return out


def refuse(par, engine):
    """The engines that do not run structures stop rather than run the deck without them."""
    if par.get("structurefile") not in (None, True):
        return ("the .par file has a structurefile, which Boann's {} engine does not run yet. "
                "Use the ACC, NIT or FV1 engine for weirs, gates and pumps.".format(engine))
    return None
