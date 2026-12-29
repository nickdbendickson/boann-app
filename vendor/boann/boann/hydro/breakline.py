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

An in-terrain breach (`breachfile`) cuts the breaklines too (NotchFaces): a crest face on an edge of
a breach cell never stands above the notch reached so far at that cell, the lower of the two where
both its cells are breach cells. Before the breach starts, and where the notch stays above the
crest, nothing changes. The other faces keep their crest, and so do the faces of a weir, road or
gate in the structurefile; the run warns when those stand in the notch, or a second line close in
front of it, or a line just off the breach cells.

Engines: ACC (`a9_face`, the face's flow depth is measured from the crest), FV1, FV2 and
DG2 (hydrostatic reconstruction on the crest, Audusse et al. 2004) and sub-grid FV (Boann 14.11.0: the
lines placed on the coarse grid, each sub-edge sill of a crest face raised to the crest). NIT
stops with a message on a deck with a breakline file. A deck without one runs bit for bit as
before.

Deck words: `breaklinefile <path>` (GeoJSON LineString / MultiLineString features, or text lines
`name x1 y1 x2 y2 ...`), `breaklinedem <path>` (optional crest source), `breakline_width <m>`,
`breakline_heights metres` (Units, below), `breakline_weir_c <C>`.

Weir coefficient (Boann 14.17.0). A crest face passes at most q = C H^1.5 (drowned past 0.67 H),
C = 1.7046 m^0.5/s: critical flow over a broad crest without loss. A rough or grassed levee passes
less. A `weir_c` property on a feature, or `breakline_weir_c` for every line without one, sets C
(0.5 to 2.3; a US customary value such as 2.6 stops, times 0.552 it is metric). Where two lines
share a face the higher crest keeps its own C. ACC, FV1, FV2, DG2 and sub-grid FV take it; the
quadtree engines stop. Without it every result is bit for bit as before. It is a cap: where the
solver's own flux is already smaller (a drowned crest), it changes nothing. On FV1, FV2, DG2 and
sub-grid FV a line with its own C also keeps the full water pressure on its upstream side where the
cap binds (mf_crest_push), so the pool stands at the level that C gives. Any value but exactly
1.7046 switches that on, so between no weir_c and 1.705 the pool steps up about 2 cm (1 m2/s over a
1 m crest, 2 m cells): compare runs that all give a weir_c, or all give none. A C above 1.7046 is
more than critical flow without loss and warns, since a US customary 2.0 looks the same.

H is the water level over the crest, not the energy level, so a river running along a levee does
not raise the flow over it. That is the difference from a weir in the structurefile, whose head
includes the speed along the line: use a weir across the flow, a breakline with weir_c beside it.

Set it only where the cells are wider than the embankment. There a steady flow over a rough levee
(6 m top, n 0.035) gives back the C that was set to about 3 % on FV1, FV2 and DG2 (10 and 20 m
cells). On 5 m cells the terrain already holds part of the bank, whose friction then counts too:
the default gives 1.34 to 1.53 there, and a line with C 1.4 passes only 1.1 to 1.3.

Units (Boann 14.1.0, the DEM unit contract): the deck's z_units / xy_units cover the breaklines
too. Crest heights (vertex z, crest_z, the breaklinedem) are metres on the DEM's datum and the
coordinates are in the DEM's CRS. load() stops:

  - when no line of the file meets the model grid and some line lies far off it: more than
    NEAR_OFF (50 km), or twice the grid's size if that is more, but never more than REACH_MAX
    (100 km), from it. That is a file in another CRS (State Plane feet beside a UTM grid, the
    next UTM zone, longitude and latitude, the DEM's own CRS in feet), or one for another part
    of the state. It stops too when the breaklinedem's extent misses the grid;
  - when a crest face reads as feet: as metres it stands more than 100 m above the ground under
    it, and the same heights in feet would put it between 50 m below and 300 m above that ground.
    Each line's own faces are tested, whatever their source, so a breaklinedem only partly in
    feet stops too;
  - when a vertex height reads as feet the same way. Each vertex that shapes the crest on the
    grid is tested: one on a valid cell against the ground there; one off the grid or on NoData
    (at the end of a segment that meets the grid, however far off) against the median ground
    under the line, against a neighbouring vertex whose height fits the ground (at 2.5 to 4.5
    times its height and more than 100 m above it, it reads as feet), and by the walls it raises
    (more than 100 m above a neighbouring vertex, whether or not that one fits the ground, as an
    upland vertex off a sloping grid may not, with the crest of its segment climbing more than
    CLIMB_WALL, 50 m, above the ground on the grid toward it, where with the vertex in feet it
    would not). Between a vertex in feet and one in metres the crest climbs hundreds of metres,
    and the faces there can miss the face test;
  - when the breaklinedem reads as feet over its overlap with the grid, or is more than 350 m from
    the model DEM over nine tenths of it (another unit), when MIN_PAIRS (100) of its cells or more
    meet the grid;
  - when a crest face from the breaklinedem stands more than 350 m above the ground under it (no
    embankment is that tall): a part of it in another unit under the line, however small
    (decimetres, centimetres or millimetres where they do not read as feet: Not caught, below), or
    a no-data value its header does not declare;
  - when a coordinate, a vertex height or a crest_z is not a finite number, or a feature's
    geometry is missing or is not a LineString or MultiLineString of [x, y], [x, y, z] or
    [x, y, z, m] numbers (m is ignored), or the file is not UTF-8 text (a byte-order mark is
    read);
  - when the deck's breakline_heights is anything but metres (Boann does not convert).

A wall meant never to overtop takes crest_z or vertex z 9999 (WALL), which never reads as feet and
does not warn, whatever the ground (crest_z 1000 on 265 m ground reads as feet; a crest above
(ground + 300) / 0.3048 runs too, and warns when it stands over 350 m above the ground).
`breakline_heights metres` keeps heights that are metres but read as feet: it skips the feet tests
and the 350 m face tests. A metre crest reads as feet when it stands more than 100 m above the
ground and more than 2.28 times the ground less 164 m above it: any crest over 100 m tall on ground
below about 116 m, over about 180 m on 150 m ground, over about 290 m on 200 m ground. A tall dam
there needs it. Every feet stop also says to divide the heights by 10, 100 or 1000 instead if
they are in decimetres, centimetres or millimetres, which can read as feet as well: a line wholly
in one of them on low ground (Not caught, below), and a vertex in one among vertices in metres on
any ground. The stop does not guess which unit it is.

It warns when lines miss the grid: lines far off beside lines on it (it names them), or no line on
the grid and all of them near it (within the reach above: the file changes nothing in this model; a
roads file may cover several models; past 50 km the warning asks to check the CRS). It warns when
the breaklinedem is more than 15 m from the model DEM over nine tenths of their overlap: another
vertical datum, or ellipsoidal heights. A breaklinedem clipped to a fill's whole footprint, toes
included, does not warn, as its toes meet the ground; one that leaves out the lower part of a fill
the model DEM leaves out (a strip along the crest of a fill over about 15 m tall) warns once nine
tenths of its cells stand more than 15 m above the model DEM. It warns when a crest from crest_z or
vertex z stands more than 350 m above the ground under it, unless it is 9999: such a crest never
overtops, and decimetres or centimetres read as metres look the same. Its datum warning and stop
say when the model DEM reads as feet against the breaklinedem (more than 100 m above it, so on
ground above about 44 m, with its heights times 0.3048 within 50 m below to 40 m above the
breaklinedem's in the median): no unit check reads a grid's values, and this is where a DEM in feet
declared metres can show. And it warns when a line's crest lies more than 15 m below the ground
under it in the median, whatever the crest's source (its own heights or the breaklinedem) and
whether or not the line gives faces; the warning names the source, and vertex z that are all 0
(placeholders, which come before crest_z). And it warns when a line gives no crest at all, as the
breaklinedem has no height (NoData, or outside it) anywhere along it on the grid, and when it has none
along part of it: the crest read before such a gap, in the direction the line is drawn, carries on
along the line, and the faces before the first crest read are open at ground level; the warning counts
both. A breaklinedem clipped to a strip that holds the whole line runs quietly. Every engine that runs the deck puts the warnings in the
run's stats (breaklines.warnings): ACC, FV1, DG2 and sub-grid FV, ACC and FV1 on the quadtree,
and the quadtree's ACC and FV1. outputs.post_run puts them in
run.json's warnings, and `boann mesh` prints them.

Not caught: a line in decimetres on ground below about 11 m (less under a high fill): a crest in
decimetres stands 9 times the ground plus 10 times its own height above it, short of the 100 m the
feet test needs, and runs ten times too high (centimetres below about 1 m, millimetres below about
0.1 m). Higher, it does not run unremarked: up to about 146 m of ground a line in decimetres reads
as feet and stops (centimetres up to about 10 m, millimetres up to about 1 m), the message naming
the smaller units; above that its vertex z and crest_z warn (more than 350 m above the ground) and
run, and a breaklinedem stops. Heights that lie below the ground (another datum, within the 50 m
the feet test allows) move these ranges up: 50 m below it, decimetres read as feet on ground from
about 67 to 221 m, centimetres about 52 to 62 m, millimetres about 50 to 51 m. A line that mixes
one of these units with metres can stop as feet on any ground. Also not caught: on ground below
about 44 m, a crest in feet near grade, which stands less than 100 m above it; a file in UTM zone
13N that happens to land on a zone 14N grid (the zones' coordinates repeat); a file in North
Dakota's other State Plane zone (shifted 148 km in y) whose lines all lie more than about 48 km
(148 less the 100 km reach) from the grid edge it is shifted toward, the north edge for a
South-zone file on a North-zone grid: that needs a grid over about 50 km tall, and it only warns
(any line nearer that edge stops the file). On a grid over 148 km tall, lines within (its
height - 148) km of the other edge land on it, and the file runs with at most a warning; a patch of
breaklinedem on another datum under part of a long line (the line's median hides it); a vertex in
feet off the grid in a valley deeper below the line than 50 m or a quarter of the line's height,
whichever is more, when it stands less than 100 m above its neighbour or the crest on the grid
stays within 50 m of the ground.

Written from the design doc and Audusse et al. (2004). No other model's code was read.
"""
import json
import math
import os
import warnings

import numpy as np

KEY_BASE = 4096.0          # face keys are stored as hi, lo = divmod(2 f + axis, KEY_BASE), as bridges
BLOCK = 4                  # reals per crest face in the kernel block: key hi, key lo, crest, and
                           # 0 or minus the line's own weir coefficient
OK_CX, OK_CY = 32, 64      # cell bits: the x face east of / the y face south of the cell has a crest
WEIR_C = 1.7046            # m^0.5/s: the cap on a crest face, critical flow over a broad crest
WEIR_C_RANGE = (0.5, 2.3)  # a line's own coefficient; above it is a US customary one (2.6 to 3.3)
WIDTH_DEFAULT = 6.0        # m: transect across the line on the breakline DEM
# the unit checks (load). A crest in feet read as metres stands 2.28 times the ground plus 3.28
# times its own height above the ground; converted back (x 0.3048) it sits on the ground. A face
# reads as feet when both hold: as metres it is more than FEET_MIN_RISE above the ground under it
# (no embankment), and converted it is within FEET_FILL of that ground (any fill, or heights about
# 30 m off as ellipsoidal heights are in North Dakota). A wall meant never to overtop is written
# far higher (crest_z 9999) and runs; `breakline_heights metres` skips the test.
FOOT = 0.3048
FEET_MIN_RISE = 100.0      # m: as metres, a crest this far above the ground under it
FEET_FILL = (-50.0, 300.0)  # m: converted from feet, the crest's height above that ground
DATUM_WARN = 15.0          # m: breaklinedem vs model DEM over nine tenths of their overlap: warns
DATUM_STOP = 350.0         # m: the same, more than any vertical datum or embankment: stops;
                           # and a crest face that stands this far above the ground under it:
                           # from the breaklinedem it stops, from crest_z or vertex z it warns
WALL = (9999.0, 10000.0)   # crest_z or vertex z 9999 (to 10000): a wall meant never to overtop;
                           # it never reads as feet and does not warn
SMALL_UNITS = ((10.0, "decimetres"), (100.0, "centimetres"), (1000.0, "millimetres"))
                           # heights in one of these read as metres can read as feet too (a line
                           # wholly in one on low ground, a vertex in one among metres on any
                           # ground): every feet stop names them
DEM_FT_GAP = (-50.0, 40.0)  # m: a model DEM in feet, times 0.3048, less the breaklinedem's median:
                           # the fills that median may hold, and an ellipsoidal or other datum
SAMPLE_CAP = 1000000       # breaklinedem cells compared with the model DEM at most
MIN_PAIRS = 100            # fewer breaklinedem cells on the model grid: no datum comparison
NEAR_OFF = 50000.0         # m: a line that misses the grid by more (or by twice the grid's
                           # size, up to REACH_MAX) is in another CRS; a nearer one is another area
REACH_MAX = 100000.0       # m: never farther, so the next UTM zone (about 450 km) is far off
VERTEX_RATIO = (2.5, 4.5)  # a vertex's z over its neighbour's that reads as feet (1 / 0.3048)
CLIMB_WALL = 50.0          # m: a crest on the grid this far above the ground, climbing toward a
                           # vertex off it more than FEET_MIN_RISE above its neighbour: that vertex
                           # reads as feet if, in feet, it would bring the crest under this
PAST = 4                   # cells: a line that leaves the grid, or runs along its border, is followed
                           # this far past it (_edge_lows), so its crest there stays off the faces
                           # between two cells


class BreaklineError(ValueError):
    pass


class Line:
    """One breakline: vertices (x, y), optional per-vertex z and weir coefficient (None: absent)."""

    def __init__(self, name, xy, z=None, crest_z=None, weir_c=None):
        self.name = name
        self.xy = np.asarray(xy, float)
        self.z = None if z is None else np.asarray(z, float)
        self.crest_z = None if crest_z is None else float(crest_z)
        self.weir_c = weir_c


class CrestFaces(dict):
    """{(axis, f): crest}, with weir_c {(axis, f): C} for the faces whose line (or the deck's
    breakline_weir_c) sets its own weir coefficient; every other face has WEIR_C. unread: the
    faces of the lines place() read no crest for anywhere (the breaklinedem has no height there).
    open, carried: of the lines it read in part, the faces left with no crest, and those that took
    one from more than one face away."""

    def __init__(self, other=()):
        dict.__init__(self, other)
        self.weir_c = dict(getattr(other, "weir_c", {}))
        self.unread, self.open, self.carried = [], [], []

    def put(self, key, zc, c=None):
        """The higher crest wins the face, with its coefficient; of two equal crests the one that
        passes more water, so the order of the lines never matters."""
        c = None if c == WEIR_C else c                    # the default in words is the default
        old = self.get(key, -np.inf)
        if zc < old or (zc == old and (c or WEIR_C) <= self.weir_c.get(key, WEIR_C)):
            return
        self[key] = zc
        self.weir_c.pop(key, None)
        if c is not None:
            self.weir_c[key] = c

    def word(self, key):
        """The kernel block's word 3 for a plain crest face: 0, or minus its own coefficient."""
        c = self.weir_c.get(key)
        return 0.0 if c is None else -c


def weir_number(v, what):
    """A weir coefficient in m^0.5/s, None when absent; stops on one out of range."""
    if v is None:
        return None
    try:
        c = _number(v, True)
    except ValueError:
        raise BreaklineError("{} ({!r}) is not a number".format(what, v))
    lo, hi = WEIR_C_RANGE
    if not lo <= c <= hi:                                 # NaN fails too
        raise BreaklineError(
            "{} {:g} is outside {:g} to {:g} m^0.5/s, the range of an overtopped road or levee "
            "(q = C H^1.5 in metres; 1.7046 is the default){}".format(
                what, c, lo, hi, ". It reads as a US customary coefficient (feet): times 0.552 it "
                "is {:.3f}".format(0.5521 * c) if hi < c < 4.5 else ""))
    return c


def read_lines(path):
    """[Line] from GeoJSON (LineString / MultiLineString; z from a third coordinate when every
    vertex has one; `name`, `crest_z`, `weir_c` properties) or text lines `name x1 y1 x2 y2 ...`."""
    try:
        with open(path, encoding="utf-8-sig") as f:  # -sig: a byte-order mark, as some writers add
            text = f.read()
    except UnicodeDecodeError:
        raise BreaklineError("{}: not UTF-8 text (UTF-16, as PowerShell 5 writes, or another "
                             "encoding); save it as UTF-8".format(path))
    out = []
    if text.lstrip().startswith("{"):
        try:
            gj = json.loads(text)
        except ValueError as e:
            raise BreaklineError("{}: not valid GeoJSON ({})".format(path, e))
        if not isinstance(gj, dict):
            raise BreaklineError("{}: not a GeoJSON object".format(path))
        feats = gj.get("features", [gj]) if gj.get("type") == "FeatureCollection" else [gj]
        if not isinstance(feats, list):
            raise BreaklineError("{}: its features are not a list".format(path))
        for i, ft in enumerate(feats):
            name = "line{}".format(i + 1)
            try:
                g = ft.get("geometry", ft) or {}
                props = ft.get("properties") or {}
                name = str(props.get("name") or name)
                gt = g.get("type")
                if gt is None:
                    raise BreaklineError("{}: feature {} ({}) has no geometry: draw its line or "
                                         "delete it".format(path, i + 1, name))
                if gt not in ("LineString", "MultiLineString"):
                    raise BreaklineError("{}: feature {} ({}) is a {}, not a line".format(
                        path, i + 1, name, gt))
                parts = [g["coordinates"]] if gt == "LineString" else list(g["coordinates"])
                cz = props.get("crest_z")
                cz = None if cz is None else _number(cz, True)
                wc = weir_number(props.get("weir_c"),
                                 "{}: feature {} ({}) weir_c".format(path, i + 1, name))
                for j, part in enumerate(parts):
                    pts = [_position(c) for c in part]
                    if len(pts) < 2:
                        continue
                    xy = [(c[0], c[1]) for c in pts]
                    z = [c[2] for c in pts] if all(len(c) >= 3 for c in pts) else None
                    out.append(Line(name if len(parts) == 1 else "{}_{}".format(name, j + 1), xy,
                                    z, cz, wc))
            except (TypeError, ValueError, IndexError, KeyError, AttributeError,
                    OverflowError) as e:
                if isinstance(e, BreaklineError):
                    raise
                raise BreaklineError(
                    "{}: feature {} ({}) has a geometry or crest_z that cannot be read: each "
                    "position must be [x, y], [x, y, z] or [x, y, z, m] in numbers, a "
                    "LineString's coordinates a list of positions and a MultiLineString's a list "
                    "of those, and crest_z a number".format(path, i + 1, name))
        _finite(out, path)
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
    _finite(out, path)
    return out


def _number(v, text=False):
    """v as a float when it is a JSON number (or, with text, a numeric string); else ValueError."""
    if isinstance(v, bool) or not isinstance(v, (int, float) + ((str,) if text else ())):
        raise ValueError(v)
    return float(v)


def _position(c):
    """A GeoJSON position [x, y], [x, y, z] or [x, y, z, m] as floats (m, measure, is ignored)."""
    if not isinstance(c, (list, tuple)) or not 2 <= len(c) <= 4:
        raise ValueError(c)
    return [_number(v) for v in c[:3]]


def _finite(lines, path):
    """Stop on a line whose coordinates or heights are not finite numbers (NaN, Infinity)."""
    for ln in lines:
        if (not np.all(np.isfinite(ln.xy)) or (ln.z is not None and not np.all(np.isfinite(ln.z)))
                or (ln.crest_z is not None and not math.isfinite(ln.crest_z))):
            raise BreaklineError("{}: line {} has a coordinate or height that is not a finite "
                                 "number (NaN or Infinity)".format(path, ln.name))


def densify(xy, spacing):
    """(points, arc length of each) every `spacing` along a polyline, ends included."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / spacing)) + 1)
    ss = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]), ss, s


def snap(xy, nx, ny, dx, xll, ytop, past=0):
    """The polyline snapped to cell edges: a staircase of unit edges from corner to corner.
    Returns [(axis, r, c, x_mid, y_mid)]: axis 0 = the x face west of cell (r, c) (a vertical
    edge), axis 1 = the y face north of cell (r, c) (a horizontal edge); edges on the grid's
    border are left out (they are domain edges, not faces between cells). With past > 0 the edges
    on the border and up to `past` cells off the grid are kept too (_edge_lows)."""
    corners = []
    for x, y in xy:
        corners.append((int(round((x - xll) / dx)), int(round((ytop - y) / dx))))
    # Bound the staircase before walking it (Boann audit M6): the walk takes |di| + |dj| steps per
    # segment, so a vertex with an absurd coordinate (a mis-digitised point, wrong units or CRS)
    # would otherwise iterate ~1e11+ times and exhaust memory. A legitimate line reaches at most
    # REACH_MAX beyond the grid on each end, so cap at the grid span plus that reach and refuse
    # anything larger with a clean error (snap's callers all surface ValueError/BreaklineError).
    max_steps = (nx + ny) + 4 * int(math.ceil(REACH_MAX / dx)) + 16
    steps = sum(abs(i1 - i0) + abs(j1 - j0)
                for (i0, j0), (i1, j1) in zip(corners[:-1], corners[1:]))
    if steps > max_steps:
        raise BreaklineError(
            "a line vertex lies far off the grid ({:,} cells of staircase, more than the {:,} a "
            "line reaching {:.0f} km past the grid would need): check the file's coordinate system "
            "and units".format(steps, max_steps, REACH_MAX / 1000.0))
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
            if -past <= r < ny + past and -past < c < nx + past:
                edges.append((0, r, c, xll + c * dx, ytop - (r + 0.5) * dx))
        else:                                             # horizontal edge: y face on row line j0
            r, c = j0, min(i0, i1)
            if -past < r < ny + past and -past <= c < nx + past:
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


def _on_grid(edge, nx, ny):
    """True for an edge of snap() that is a face between two cells of the grid."""
    ax, r, c = edge[:3]
    return (0 <= r < ny and 0 < c < nx) if ax == 0 else (0 < r < ny and 0 <= c < nx)


def _edge_lows(line, grid, spacing, fine, width, ext=None):
    """(edges, lo): the line's snapped edges in order along it (snap) and the lowest crest of the
    points nearest to each, inf where none is and NaN where none of them has a height (NoData in the
    crest's DEM, or outside it). ([], None) when no edge is a face of the grid.

    A line keeps its edges on the grid's border and for PAST cells beyond it (_on_grid tells them
    apart), so each point out there goes to the edge it lies on. Left to the faces of the grid,
    all of them went to the nearest one, which took the lowest crest of everything beyond: where
    the levee falls away past the grid, or along its border, that face sank to the ground and left
    a gap one cell wide. The crest on the grid is now the one a larger grid gives there. A line that
    stays off the border has no such points.

    ext: the extent of the deck's own DEM, for a coarser grid padded past its south and east sides
    to whole cells (NIT, sub-grid FV). The padding is no ground: a crest point on it stays off a
    face that has points on the DEM, or has them on a face next to it along the line."""
    nx, ny, dx = grid.nx, grid.ny, grid.dx
    x0, y0, x1, y1 = _extent(grid)
    edges = snap(line.xy, nx, ny, dx, grid.xll, grid.ytop, PAST)
    if not any(_on_grid(e, nx, ny) for e in edges):
        return [], None
    pts, zc = _crest_points(line, spacing, fine, width)
    far = (PAST - 2) * dx                # farther points have no edge of their own here
    near = ((pts[:, 0] >= x0 - far) & (pts[:, 0] <= x1 + far) &
            (pts[:, 1] >= y0 - far) & (pts[:, 1] <= y1 + far))
    pts, zc = pts[near], zc[near]
    lo, hit = _lows(pts, zc, edges)
    if ext is None:
        return edges, _retraced(edges, lo, hit, pts, zc, nx, ny)
    eps = 1e-6 * dx
    pad = np.zeros(len(pts), bool)
    if ext[2] < x1 - eps:
        pad |= pts[:, 0] > ext[2] + eps
    if ext[1] > y0 + eps:
        pad |= pts[:, 1] < ext[1] - eps
    if pad.any():
        dem, _hit = _lows(pts[~pad], zc[~pad], edges)
        for k in np.flatnonzero(_lows(pts[pad], zc[pad], edges)[1]):
            v = dem[k]
            if not np.isfinite(v):
                v = min((dem[m] for m in (k - 1, k + 1) if 0 <= m < len(edges)), default=np.inf)
            if np.isfinite(v):
                lo[k] = v
        if not pad.all():
            pts, zc = pts[~pad], zc[~pad]
    return edges, _retraced(edges, lo, hit, pts, zc, nx, ny)


def _retraced(edges, lo, hit, pts, zc, nx, ny):
    """lo where the line runs back along or beside itself (out along a stem, round a ring and back; a
    ring whose end laps its start). _lows gives each point to one edge, the first of equal ones, so the
    edges of the other pass have none, and they would take a crest from elsewhere along the line, as
    across a gap in the heights. Every copy of an edge has the first one's crest, and an edge with no
    point on it or on the edges next to it has that of the point nearest to it."""
    first = {}
    for k, e in enumerate(edges):
        j = first.setdefault(e[:3], k)
        lo[k], hit[k] = lo[j], hit[j]
    for k, e in enumerate(edges):
        if not hit[max(k - 1, 0):k + 2].any() and _on_grid(e, nx, ny):
            lo[k] = zc[np.argmin((pts[:, 0] - e[3]) ** 2 + (pts[:, 1] - e[4]) ** 2)]
    return np.where(hit & ~np.isfinite(lo), np.nan, lo)


def _lows(pts, zc, edges):
    """(lo, hit) per edge of snap(): the lowest crest of the points nearest to it (inf where none
    is), and whether any point is."""
    em = np.asarray([(e[3], e[4]) for e in edges])
    # each point goes to its nearest snapped edge (edges are few; chunk the points)
    lo, hit = np.full(len(edges), np.inf), np.zeros(len(edges), bool)
    for a in range(0, len(pts), 4096):
        p = pts[a:a + 4096]
        d2 = (p[:, None, 0] - em[None, :, 0]) ** 2 + (p[:, None, 1] - em[None, :, 1]) ** 2
        near = np.argmin(d2, axis=1)
        hit[near] = True
        v = zc[a:a + 4096]
        okv = np.isfinite(v)
        np.minimum.at(lo, near[okv], v[okv])
    return lo, hit


def place(lines, grid, z, fine=None, width=WIDTH_DEFAULT, weir_c=None, ext=None):
    """{(axis, f): crest} for every face the lines run along whose crest stands above both of its
    cells' ground (z: the model DEM, row 0 north). f is the face index the kernels use: x face
    r (nx + 1) + c, y face r nx + c. grid: bc9.Grid. weir_c: the coefficient of the lines that give
    none (None: WEIR_C). ext: the deck's own DEM's extent when grid is a coarser one (_edge_lows).
    Returns a CrestFaces."""
    nx, ny, dx = grid.nx, grid.ny, grid.dx
    valid = grid.valid
    spacing = min(dx, fine.dx if fine is not None else dx) / 4.0
    crest = CrestFaces()
    for ln in lines:
        if len(ln.xy) < 2:
            continue
        edges, lo = _edge_lows(ln, grid, spacing, fine, width, ext)
        had = np.isfinite(lo) if len(edges) else np.zeros(0, bool)
        own, gone, carried = set(), [], []       # faces with a crest; without; from farther off
        for k, (ax, r, c, _x, _y) in enumerate(edges):
            if not np.isfinite(lo[k]):
                # no crest point fell on this edge: take the lower of its neighbours' along the line
                nb = [lo[m] for m in (k - 1, k + 1) if 0 <= m < len(edges) and np.isfinite(lo[m])]
                lo[k] = min(nb) if nb else np.inf
            if not _on_grid(edges[k], nx, ny):
                continue
            if ax == 0:
                L, R = r * nx + c - 1, r * nx + c
                f = r * (nx + 1) + c
            else:
                L, R = (r - 1) * nx + c, r * nx + c
                f = r * nx + c
            if not (valid.flat[L] and valid.flat[R]) or (ax, f) in own:
                continue                 # own: another copy of this edge has given the face its crest
            if not np.isfinite(lo[k]):
                gone.append((ax, f))
                continue
            own.add((ax, f))
            if not had[max(k - 1, 0):k + 2].any():
                carried.append((ax, f))
            if lo[k] <= max(z.flat[L], z.flat[R]):
                continue
            key = (ax, f)
            crest.put(key, float(lo[k]), weir_c if ln.weir_c is None else ln.weir_c)
        gone = list(dict.fromkeys(gone))
        if own:
            crest.open += [k for k in gone if k not in own]
            crest.carried += carried
        else:
            crest.unread += gone
    return crest


def face_cells(key, nx):
    """(L, R) cells of face (axis, f): L west / north, R east / south."""
    ax, f = key
    if ax == 0:
        r, c = divmod(f, nx + 1)
        return r * nx + c - 1, r * nx + c
    r, c = divmod(f, nx)
    return (r - 1) * nx + c, r * nx + c


def _extent(grid):
    """(x0, y0, x1, y1) of the model grid."""
    return grid.xll, grid.ytop - grid.ny * grid.dx, grid.xll + grid.nx * grid.dx, grid.ytop


def _span(x0, y0, x1, y1):
    return "x {:.0f} to {:.0f}, y {:.0f} to {:.0f}".format(x0, x1, y0, y1)


def _ground_at(grid, z, x, y):
    """The model ground (nearest cell) at points, NaN off the grid or on a NoData cell."""
    c = np.floor((np.asarray(x) - grid.xll) / grid.dx).astype(np.int64)
    r = np.floor((grid.ytop - np.asarray(y)) / grid.dx).astype(np.int64)
    ok = (c >= 0) & (c < grid.nx) & (r >= 0) & (r < grid.ny)
    out = np.full(np.shape(c), np.nan)
    rr, cc = r[ok], c[ok]
    out[ok] = np.where(grid.valid[rr, cc], z[rr, cc], np.nan)
    return out


def _reads_as_feet(crest, ground):
    """Elementwise: heights read as metres that look like feet (FEET_MIN_RISE, FEET_FILL)."""
    crest = np.asarray(crest, float)
    ground = np.asarray(ground, float)
    with np.errstate(invalid="ignore"):
        fill = crest * FOOT - ground
        return (crest - ground > FEET_MIN_RISE) & (fill > FEET_FILL[0]) & (fill < FEET_FILL[1])


def _wall(crest):
    """Elementwise: crest_z or vertex z at the wall value WALL (9999), which never reads as feet
    or warns: a crest that high is meant never to overtop, wherever the ground is."""
    crest = np.asarray(crest, float)
    return (crest >= WALL[0]) & (crest < WALL[1])


def _smaller_units(what):
    """The sentence every feet stop gives: heights in a smaller unit (SMALL_UNITS) read as
    metres can read as feet too, a line wholly in decimetres on ground from about 11 m to about
    146 m (more where its heights lie below the ground), and a vertex in one of them among
    vertices in metres on any ground, so the stop names them all and guesses none."""
    names = [u for k, u in SMALL_UNITS]
    divisors = ["{:.0f}".format(k) for k, u in SMALL_UNITS]
    return " If {} in {} or {}, divide them by {} or {} instead.".format(
        what, ", ".join(names[:-1]), names[-1], ", ".join(divisors[:-1]), divisors[-1])


def _touches(xy, ext):
    """True when a segment of the polyline xy meets the rectangle ext = (x0, y0, x1, y1)."""
    p, d = xy[:-1], xy[1:] - xy[:-1]
    t0, t1 = np.zeros(len(p)), np.ones(len(p))
    for k, lo, hi in ((0, ext[0], ext[2]), (1, ext[1], ext[3])):
        pk, dk = p[:, k], d[:, k]
        inside = (pk >= lo) & (pk <= hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (lo - pk) / dk, (hi - pk) / dk
        flat = dk == 0.0
        t0 = np.maximum(t0, np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb)))
        t1 = np.minimum(t1, np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb)))
    return bool(np.any(t0 <= t1))


def _clip(xy, ext):
    """The parts of the polyline xy inside the rectangle ext, as [(2, 2) array] segments."""
    out = []
    for p, q in zip(xy[:-1], xy[1:]):
        d = q - p
        t0, t1 = 0.0, 1.0
        for k, lo, hi in ((0, ext[0], ext[2]), (1, ext[1], ext[3])):
            if d[k] == 0.0:
                if not lo <= p[k] <= hi:
                    t0, t1 = 1.0, 0.0
                continue
            ta, tb = (lo - p[k]) / d[k], (hi - p[k]) / d[k]
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 <= t1:
            out.append(np.array([p + t0 * d, p + t1 * d]))
    return out


def _gap(box, ext):
    """The distance between two rectangles (x0, y0, x1, y1); 0 when they meet."""
    gx = max(0.0, box[0] - ext[2], ext[0] - box[2])
    gy = max(0.0, box[1] - ext[3], ext[1] - box[3])
    return math.hypot(gx, gy)


def _box(xy):
    return xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()


def _dist(xy, ext):
    """The distance from the polyline xy to the rectangle ext, for a line that does not meet it:
    the nearer of its vertices to the rectangle and the rectangle's corners to its segments."""
    gx = np.maximum(0.0, np.maximum(xy[:, 0] - ext[2], ext[0] - xy[:, 0]))
    gy = np.maximum(0.0, np.maximum(xy[:, 1] - ext[3], ext[1] - xy[:, 1]))
    best = float(np.hypot(gx, gy).min())
    p, d = xy[:-1], xy[1:] - xy[:-1]
    dd = (d * d).sum(axis=1)
    for cx, cy in ((ext[0], ext[1]), (ext[0], ext[3]), (ext[2], ext[1]), (ext[2], ext[3])):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(((cx - p[:, 0]) * d[:, 0] + (cy - p[:, 1]) * d[:, 1]) / dd, 0.0, 1.0)
        t = np.where(dd > 0.0, t, 0.0)
        best = min(best, float(np.hypot(p[:, 0] + t * d[:, 0] - cx,
                                        p[:, 1] + t * d[:, 1] - cy).min()))
    return best


def _names(lines, k=5):
    return ", ".join(ln.name for ln in lines[:k]) + (", ..." if len(lines) > k else "")


def _km(d):
    """A distance in metres for the messages: '450 m' below 10 km, else '45 km'."""
    return "{:.0f} m".format(d) if d < 10000.0 else "{:.0f} km".format(d / 1000.0)


def _crs_hint(lines, ext):
    """What far-off lines look like, for the messages: ' (they fit the grid when read as feet)',
    ' (they look like longitude and latitude)' or ''. A grid at the origin (a local frame) gets
    no feet hint: any line within 3.28 times its size would fit it as feet."""
    xy = np.vstack([ln.xy for ln in lines])
    size = max(ext[2] - ext[0], ext[3] - ext[1])
    local = abs(ext[0]) <= size and abs(ext[1]) <= size
    if not local and any(_touches(ln.xy * FOOT, ext) for ln in lines):
        return " (they fit the grid when their coordinates are read as feet)"
    if np.all(np.abs(xy[:, 0]) <= 180.0) and np.all(np.abs(xy[:, 1]) <= 90.0):
        return " (they look like longitude and latitude)"
    return ""


def check_on_grid(lines, grid, path):
    """The warnings (a list) for lines that miss the model grid's extent, after the stop. A line
    that misses the grid is near when it lies within NEAR_OFF (50 km) of it, or twice the grid's
    size if that is more, up to REACH_MAX (100 km): another model's area in the DEM's CRS, as a
    roads file may cover several models. A line farther off is far: in another CRS (State Plane
    feet beside a UTM grid, the next UTM zone, longitude and latitude, the DEM's CRS in feet),
    or a file for another part of the state. Stops when no line meets the grid and some line is
    far; warns, naming them, when lines are far off beside lines on the grid, and when no line
    meets the grid but all are near (the file then changes nothing in this model). A line inside
    the grid that gives no face (its ends snap to the same cell corner, or it runs along the
    grid's border) runs, as before."""
    lines = [ln for ln in lines if len(ln.xy) >= 2]
    if not lines:
        return []
    ext = _extent(grid)
    reach = min(max(NEAR_OFF, 2.0 * max(ext[2] - ext[0], ext[3] - ext[1])), REACH_MAX)
    on, near, far = [], [], []
    for ln in lines:
        if _touches(ln.xy, ext):
            on.append(ln)
            continue
        gap = _dist(ln.xy, ext)
        (far if gap > reach else near).append((gap, ln))
    far.sort(key=lambda t: t[0])
    near.sort(key=lambda t: t[0])
    farl = [ln for _g, ln in far]
    if far and not on:
        allxy = np.vstack([ln.xy for ln in lines])
        raise BreaklineError(
            "no line in the breakline file {} reaches the model grid, and {} of its {} lines lie "
            "far off it{}: the lines lie at {}, the nearest {} from the grid, and the grid at "
            "{}. Boann reads the breaklines in the DEM's coordinate system, in metres; a file in "
            "another one (State Plane feet beside a UTM grid, the next UTM zone, longitude and "
            "latitude, or the DEM's own CRS in feet) falls off the grid. Reproject the breakline "
            "file to the DEM's coordinate system; if it is in that system and covers other areas, "
            "keep only the lines that cross this model.".format(
                path, len(far), len(lines), _crs_hint(farl, ext), _span(*_box(allxy)),
                _km((near or far)[0][0]), _span(*ext)))
    said = []
    if far:
        said.append(
            "{} line(s) of the breakline file {} lie at {}, far off the model grid at {}{}: {}. "
            "Boann reads the breaklines in the DEM's coordinate system, in metres; these may be in "
            "another one (State Plane feet, longitude and latitude, the DEM's CRS in feet). They "
            "give no crest face; reproject them if they belong to this model.".format(
                len(far), path, _span(*_box(np.vstack([ln.xy for ln in farl]))), _span(*ext),
                _crs_hint(farl, ext), _names(farl)))
    if not on:
        gap = near[0][0]
        said.append(
            "no line of the breakline file {} reaches the model grid ({}); the nearest, {}, lies "
            "{:.0f} m from it. The breaklines change nothing in this model: check the file if its "
            "lines should cross it{}.".format(
                path, _span(*ext), near[0][1].name, gap,
                "" if gap <= NEAR_OFF else (
                    ", and that it is in the DEM's coordinate system, as it lies more than 50 km "
                    "off")))
    return said


def heights_checked(par):
    """False when the deck's `breakline_heights metres` says the breakline heights are metres
    whatever they look like (the feet test is skipped); True when the word is absent."""
    from . import deckio as dio
    v = par.get("breakline_heights")
    if v is None:
        return True
    if v is not True and dio._norm_unit(v) in dio._METRE_UNITS:
        return False
    raise BreaklineError(
        "breakline_heights ({!r}) takes only metres: Boann reads breakline heights as metres "
        "and does not convert them. Convert heights in feet to metres (x 0.3048) and leave the "
        "word out; write breakline_heights metres only to keep heights that are metres but read "
        "as feet.".format(v))


def _face_rows(crest, z, grid):
    """(keys, crests, ground) of a line's crest faces: the ground is the higher of the face's two
    model cells."""
    keys = list(crest)
    zc = np.asarray([crest[k] for k in keys], float)
    g = np.asarray([max(z.flat[L], z.flat[R]) for L, R in (face_cells(k, grid.nx)
                                                            for k in keys)], float)
    return keys, zc, g


def _face_xy(key, grid):
    """The middle of crest face (axis, f)."""
    ax, f = key
    nx, dx = grid.nx, grid.dx
    if ax == 0:
        r, c = divmod(f, nx + 1)
        return grid.xll + c * dx, grid.ytop - (r + 0.5) * dx
    r, c = divmod(f, nx)
    return grid.xll + (c + 0.5) * dx, grid.ytop - r * dx


def _feet_stop(ln, crest, z, grid, source, fine_name=None):
    """Stop when crest faces of line ln (its {(axis, f): crest} from place) read as feet."""
    if not crest:
        return
    keys, zc, g = _face_rows(crest, z, grid)
    bad = _reads_as_feet(zc, g)
    if fine_name is None:
        bad &= ~_wall(zc)
    if not bad.any():
        return
    x, y = _face_xy(keys[int(np.flatnonzero(bad)[0])], grid)
    mc, mg = float(np.median(zc[bad])), float(np.median(g[bad]))
    if fine_name is not None:
        what = "the breaklinedem {}".format(fine_name)
        fix = ("multiply the breaklinedem's heights by 0.3048 (US survey feet: 0.3048006), "
               "keeping floating point (for example gdal_calc.py --type=Float32); a grid that "
               "is only partly in feet needs those tiles converted")
    else:
        what = source
        fix = "multiply them by 0.3048 (US survey feet: 0.3048006)"
    raise BreaklineError(
        "breakline {}: {} of its {} crest faces (from {}; the first at x {:.0f}, y {:.0f}) stand "
        "{:.0f} m above the model ground in the median ({:.1f} on ground {:.1f} m), and the same "
        "heights in feet would be {:.1f} m {} it: they read as feet. Boann reads breakline "
        "heights as metres on the DEM's datum (the deck's z_units covers them): {}.{} A wall "
        "meant never to overtop can take crest_z 9999; if these heights really are metres, add "
        "breakline_heights metres to the deck ([solver] breakline_heights = \"metres\" in a "
        "TOML case).".format(
            ln.name, int(bad.sum()), len(keys), what, x, y, mc - mg, mc, mg,
            abs(mc * FOOT - mg), "above" if mc * FOOT >= mg else "below", fix,
            _smaller_units("they are")))


def _tall(crest, z, grid):
    """(keys, crests, rises, tall) of a line's crest faces: tall where a face stands more than
    DATUM_STOP above the ground under it."""
    keys, zc, g = _face_rows(crest, z, grid)
    rise = zc - g
    return keys, zc, rise, rise > DATUM_STOP


def _tall_stop(ln, crest, z, grid, fine_name):
    """Stop when crest faces line ln takes from the breaklinedem stand more than DATUM_STOP above
    the ground under them: no embankment is that tall, and the breaklinedem has no wall to mean.
    It is a part of it in another unit (decimetres, centimetres) where the line crosses it, or a
    no-data value its header does not declare. check_fine_dem compares the whole overlap (nine
    tenths of it, from MIN_PAIRS cells), so a band under the line, or a strip clipped to fewer
    cells, gets through there and stops here."""
    if not crest:
        return
    keys, zc, rise, tall = _tall(crest, z, grid)
    if not tall.any():
        return
    x, y = _face_xy(keys[int(np.flatnonzero(tall)[0])], grid)
    raise BreaklineError(
        "breakline {}: {} of its {} crest faces, from the breaklinedem {} (the first at x {:.0f}, "
        "y {:.0f}), stand more than {:.0f} m above the model ground under them, up to {:.0f} m: "
        "no embankment is that tall. Where this line crosses it the breaklinedem may be in "
        "another unit (decimetres or centimetres; only that part of it, if the rest meets the "
        "model DEM) or hold a no-data value its header does not declare. Boann reads it as "
        "metres on the DEM's datum: convert or mask those cells. If these heights really are "
        "metres, add breakline_heights metres to the deck ([solver] breakline_heights = "
        "\"metres\" in a TOML case).".format(
            ln.name, int(tall.sum()), len(keys), fine_name, x, y, DATUM_STOP,
            float(rise.max())))


def _tall_note(ln, crest, z, grid, source):
    """A line's crest from crest_z or vertex z standing more than DATUM_STOP above the ground on
    some faces, not at the wall value WALL: (line, faces, highest rise), else None. Such a crest
    never overtops; crest_z 9999 says that is meant, and decimetres or centimetres read as metres
    look the same, so it warns and runs."""
    if not crest:
        return None
    keys, zc, rise, tall = _tall(crest, z, grid)
    tall &= ~_wall(zc)
    if not tall.any():
        return None
    return "{} ({} of {} faces, up to {:.0f} m; {})".format(
        ln.name, int(tall.sum()), len(keys), float(rise[tall].max()), source)


def _vertex_feet_stop(ln, grid, z):
    """Stop when vertex heights of line ln (vertex z) read as feet. Between a vertex in feet and
    one in metres the crest climbs hundreds of metres, and the faces there can fall between the
    two bands of the face test, or the feet vertex can lie off the grid or on NoData. So each
    vertex that shapes the crest on the grid (on it, or at the end of a segment that meets it) is
    tested: on a valid cell against the ground there; off the grid or on NoData, wherever it
    lies, against the median ground under the line on the grid, against a neighbouring vertex
    whose height fits the ground (VERTEX_RATIO: as feet, the vertex's height is that
    neighbour's, give or take a third), and by the walls it raises: when it stands more than
    FEET_MIN_RISE above a neighbour (fitting the ground or not), and the crest of its segment
    climbs more than CLIMB_WALL (50 m) above the ground on the grid toward it but with the vertex
    in feet would not, it reads as feet (a valley deeper than the other tests allow, or low or
    sloping ground). A level line, such as a dam crest standing high above a breached valley,
    never climbs that way. A vertex in feet far off in a deep valley whose crest on the grid
    stays within 50 m of the ground still runs.
    On North Dakota ground (230 m or more) a vertex in metres reads as feet by the median or the
    ratio only above 590 m against a median of 230 m, or at 2.5 times a neighbour that fits the
    ground (575 m and up): no single segment of a line climbs that far there. By the walls it
    reads as feet only when its segment already stands more than 50 m above the ground on the
    grid, and the message then says such a line needs vertices that follow the ground."""
    if ln.z is None or len(ln.xy) < 2:
        return
    ext = _extent(grid)
    seg = np.asarray([_touches(ln.xy[k:k + 2], ext) for k in range(len(ln.xy) - 1)])
    if not seg.any():
        return
    meets = np.zeros(len(ln.xy), bool)
    meets[:-1] |= seg
    meets[1:] |= seg
    pts = np.vstack([densify(part, grid.dx / 2.0)[0] for part in _clip(ln.xy, ext)])
    gl = _ground_at(grid, z, pts[:, 0], pts[:, 1])
    gl = gl[np.isfinite(gl)]
    if not len(gl):
        return
    gmed = float(np.median(gl))
    g = _ground_at(grid, z, ln.xy[:, 0], ln.xy[:, 1])
    off = ~np.isfinite(g)
    g = np.where(off & meets, gmed, g)
    bad = _reads_as_feet(ln.z, g)
    # an off-grid or NoData vertex against a neighbour along a segment that meets the grid
    fits = np.isfinite(g) & (np.abs(ln.z - g) <= FEET_MIN_RISE) & (ln.z > 0.0)
    by = {}
    for k in np.flatnonzero(seg):
        for v, n in ((k, k + 1), (k + 1, k)):
            if off[v] and fits[n] and not fits[v] and not bad[v]:
                r = ln.z[v] / ln.z[n]
                if ln.z[v] - ln.z[n] > FEET_MIN_RISE and VERTEX_RATIO[0] < r < VERTEX_RATIO[1]:
                    bad[v] = True
                    by[v] = (n, r)
    # the same vertex, 100 m or more above its neighbour (wherever that lies: with the vertex in
    # feet the crest must then fit the ground on the grid, which a neighbour in feet would not),
    # where the crest of its segment climbs more than CLIMB_WALL above the ground on the grid
    # toward it and would not with that vertex in feet: a valley deeper than the tests above
    # allow, or low or sloping ground
    climb = {}
    for k in np.flatnonzero(seg):
        for v, n in ((k, k + 1), (k + 1, k)):
            if not off[v] or bad[v] or not ln.z[n] > 0.0 or ln.z[v] - ln.z[n] <= FEET_MIN_RISE:
                continue
            p, q = ln.xy[n], ln.xy[v]
            length = float(np.hypot(*(q - p)))
            parts = _clip(np.array([p, q]), ext)
            if not parts or length == 0.0:
                continue
            pts = densify(parts[0], grid.dx / 2.0)[0]
            t = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) / length
            gp = _ground_at(grid, z, pts[:, 0], pts[:, 1])
            ok = np.isfinite(gp)
            if not ok.any():
                continue
            up = float((ln.z[n] + (ln.z[v] - ln.z[n]) * t - gp)[ok].max())
            down = float((ln.z[n] + (ln.z[v] * FOOT - ln.z[n]) * t - gp)[ok].max())
            if up > CLIMB_WALL and down <= CLIMB_WALL:
                bad[v] = True
                climb[v] = (up, down)
    bad &= ~_wall(ln.z)
    if not bad.any():
        return
    i = int(np.flatnonzero(bad)[0])
    fill = ln.z[i] * FOOT - g[i]
    nb = "" if i not in by else (
        "; it is {:.2f} times the height of its neighbour at x {:.0f}, y {:.0f} ({:.1f}), close "
        "to 1 / 0.3048 = 3.28".format(by[i][1], ln.xy[by[i][0], 0], ln.xy[by[i][0], 1],
                                      ln.z[by[i][0]]))
    if i in climb:
        up, down = climb[i]
        nb += ("; toward it the crest on the grid climbs to {:.0f} m above the model ground, and "
               "with it in feet would {} (if it is in metres, the line needs vertices that "
               "follow the ground there)".format(up, "stand at most {:.0f} m above it".format(
                   down) if down >= 0.0 else "stay at least {:.0f} m below it".format(-down)))
    raise BreaklineError(
        "breakline {}: {} of its {} vertices (vertex z) read as feet: the first, at x {:.0f}, "
        "y {:.0f}, has z {:.1f}, {:.0f} m {} the model ground ({:.1f} m{}), and the same "
        "height in feet would be {:.1f} m {} it{}. Boann reads breakline heights as metres on the "
        "DEM's datum (the deck's z_units covers them): multiply them by 0.3048 (US survey feet: "
        "0.3048006).{} Between a vertex in feet and one in metres the crest climbs hundreds of "
        "metres. A wall meant never to overtop can take vertex z or crest_z 9999; if these "
        "heights really are metres, add breakline_heights metres to the deck ([solver] "
        "breakline_heights = \"metres\" in a TOML case).".format(
            ln.name, int(bad.sum()), len(ln.xy), ln.xy[i, 0], ln.xy[i, 1], ln.z[i],
            abs(ln.z[i] - g[i]), "above" if ln.z[i] >= g[i] else "below", g[i],
            "" if np.isfinite(_ground_at(grid, z, ln.xy[i:i + 1, 0], ln.xy[i:i + 1, 1])[0])
            else ", the median under the line, as the vertex is off the grid or on NoData",
            abs(fill), "above" if fill >= 0 else "below", nb,
            _smaller_units("its vertex z are")))


def _below_ground(ln, grid, z, fine=None, width=WIDTH_DEFAULT):
    """A line's median crest less the median model ground under it, over the points along it
    where both are known: the crest from its own heights (vertex z, crest_z), or else from the
    breaklinedem as place() reads it. None when there are no such points."""
    if ln.z is None and ln.crest_z is None:
        if fine is None:
            return None
        pts, crest = _crest_points(ln, min(grid.dx / 2.0, fine.dx), fine, width)
    else:
        pts, ss, s = densify(ln.xy, grid.dx / 2.0)
        crest = np.interp(ss, s, ln.z) if ln.z is not None else np.full(len(pts), ln.crest_z)
    g = _ground_at(grid, z, pts[:, 0], pts[:, 1])
    ok = np.isfinite(g) & np.isfinite(crest)
    if not ok.any():
        return None
    return float(np.median(crest[ok]) - np.median(g[ok]))


def _fine_pairs(fine, grid, z):
    """(breaklinedem heights, model ground under them) at the breaklinedem's own valid cells on
    the model grid, at most about SAMPLE_CAP of them: a lattice over its window first, then every
    valid cell when the lattice finds too few (a grid clipped to a strip along the lines)."""
    x0, y0, x1, y1 = _extent(grid)
    i0 = max(0, int(math.floor((x0 - fine.xll) / fine.dx)))
    i1 = min(fine.nx, int(math.ceil((x1 - fine.xll) / fine.dx)))
    j0 = max(0, int(math.floor((fine.ytop - y1) / fine.dx)))
    j1 = min(fine.ny, int(math.ceil((fine.ytop - y0) / fine.dx)))
    if i1 <= i0 or j1 <= j0:
        return np.zeros(0), np.zeros(0)

    def pairs(jj, ii):
        xs = fine.xll + (ii + 0.5) * fine.dx
        ys = fine.ytop - (jj + 0.5) * fine.dx
        f = fine.z[jj, ii]
        g = _ground_at(grid, z, xs, ys)
        ok = np.isfinite(f) & np.isfinite(g)
        return f[ok], g[ok]

    step = max(1, int(math.ceil(math.sqrt((i1 - i0) * (j1 - j0) / float(SAMPLE_CAP)))))
    jj, ii = np.mgrid[j0:j1:step, i0:i1:step]
    f, g = pairs(jj.ravel(), ii.ravel())
    if len(f) >= MIN_PAIRS or step == 1:
        return f, g
    fs, gs, keep = [], [], 1
    rows = max(1, 4000000 // (i1 - i0))
    for r in range(j0, j1, rows):
        jj, ii = np.nonzero(np.isfinite(fine.z[r:min(r + rows, j1), i0:i1]))
        a, b = pairs((jj + r)[::keep], (ii + i0)[::keep])
        fs.append(a)
        gs.append(b)
        if sum(len(v) for v in fs) > 2 * SAMPLE_CAP:   # too many after all: thin what is kept
            fs, gs, keep = [v[::2] for v in fs], [v[::2] for v in gs], keep * 2
    return np.concatenate(fs), np.concatenate(gs)


def check_fine_dem(fine, grid, z, name, feet=True):
    """Stop when the breaklinedem's extent misses the model grid (another CRS), when its heights
    read as feet over its overlap with the grid (feet: the test is on), or when nine tenths of
    that overlap differ from the model DEM by more than DATUM_STOP; past DATUM_WARN, return the
    warning (a list of at most one message). A breaklinedem clipped to strips along the lines
    runs: only its extent decides the CRS stop, and with fewer than MIN_PAIRS valid cells on the
    grid the heights are not compared here (load() still tests the crest faces from it)."""
    x0, y0, x1, y1 = ext = _extent(grid)
    fx0, fy0, fx1, fy1 = fine.xll, fine.ytop - fine.ny * fine.dx, fine.xll + fine.nx * fine.dx, \
        fine.ytop
    if fx1 <= x0 or fx0 >= x1 or fy1 <= y0 or fy0 >= y1:
        raise BreaklineError(
            "the breaklinedem {} covers none of the model grid: it lies at {} and the grid at "
            "{}. Boann reads it in the DEM's coordinate system, in metres; a grid in another one "
            "(State Plane feet beside a UTM grid, for example) misses the model. Reproject it to "
            "the DEM's coordinate system.".format(name, _span(fx0, fy0, fx1, fy1), _span(*ext)))
    f, g = _fine_pairs(fine, grid, z)
    if len(f) < MIN_PAIRS:
        return []
    mf, mg = float(np.median(f)), float(np.median(g))
    if feet and _reads_as_feet(mf, mg):
        raise BreaklineError(
            "the breaklinedem {}'s heights ({:.1f} in the median where it meets the model grid) "
            "stand {:.0f} m above the model DEM's ({:.1f} m), and the same heights in feet would "
            "be {:.1f} m {} it: they read as feet. Boann reads them as metres on the DEM's datum "
            "(the deck's z_units covers them): multiply them by 0.3048 (US survey feet: "
            "0.3048006), keeping floating point (for example gdal_calc.py --type=Float32).{}"
            .format(name, mf, mf - mg, mg, abs(mf * FOOT - mg),
                    "above" if mf * FOOT >= mg else "below",
                    _smaller_units("they are")))
    lo, off, hi = (float(v) for v in np.percentile(f - g, [10.0, 50.0, 90.0]))
    side = "above" if off > 0 else "below"
    dem_ft = ""
    gap = mg * FOOT - mf
    if mg - mf > FEET_MIN_RISE and DEM_FT_GAP[0] < gap < DEM_FT_GAP[1]:
        # the model DEM, read as metres, meets the breaklinedem once converted from feet: no unit
        # check reads a grid's values, so this is where a DEM in feet declared metres can show. A
        # breaklinedem far below the DEM for another reason (a no-data value of 0, another
        # datum) meets it in feet only by chance, so the band is narrow
        dem_ft = (" The model DEM reads as feet against it: its heights times 0.3048 would be "
                  "{:.1f} m {} the breaklinedem's in the median. If the DEM is in feet, convert "
                  "it to metres (z_units in the README), not the breaklinedem.".format(
                      abs(gap), "above" if gap >= 0 else "below"))
    if lo > DATUM_STOP or hi < -DATUM_STOP:
        raise BreaklineError(
            "the breaklinedem {} is {:.0f} m {} the model DEM in the median where they meet, and "
            "more than {:.0f} m over nine tenths of it: no vertical datum or embankment differs "
            "that much. Check its height unit (feet, centimetres) and its datum; Boann reads it "
            "as metres on the DEM's datum.{}".format(name, abs(off), side, DATUM_STOP, dem_ft))
    if lo > DATUM_WARN or hi < -DATUM_WARN:
        return [
            "the breaklinedem {} is {:.1f} m {} the model DEM in the median where they meet, and "
            "more than {:.0f} m over nine tenths of it: it may be on another vertical datum, or in "
            "ellipsoidal heights. Breakline crests come from it as they are, so check that both "
            "grids give heights on the same datum. (Two grids on one datum can differ this much "
            "too: lidar clipped to a strip along a tall fill the model DEM leaves out, or a water "
            "surface over the model DEM's bathymetry.){}".format(
                name, abs(off), side, DATUM_WARN, dem_ft)]
    return []


def load(path, grid, z, par, wd, notes=None):
    """{(axis, f): crest} for the deck's breaklinefile (crest source as the module doc says),
    after the unit checks in the module doc. Each line is placed on its own and the faces merged
    as place() merges them (a face where two lines meet takes the higher crest), so the crest
    faces each line gives, and its vertex heights, are tested for feet before they are kept. The
    warnings (lines off the grid, the breaklinedem's datum, lines below the ground) go to the
    list notes (the engines put them in the run's stats, and post_run in run.json), or, with
    no list, out through Python's warnings."""
    from . import deckio as dio
    said = []
    lines = read_lines(path)
    said += check_on_grid(lines, grid, path)
    feet = heights_checked(par)
    fine = None
    dem = par.get("breaklinedem")
    if dem not in (None, True):
        fine = FineDEM(os.path.join(wd, str(dem)), dio._read_asc)
        said += check_fine_dem(fine, grid, z, str(dem), feet)
    width = WIDTH_DEFAULT
    w = par.get("breakline_width")
    if w not in (None, True):
        try:
            width = float(w)
        except ValueError:
            raise BreaklineError("breakline_width ({!r}) is not a number".format(w))
    wc = weir_number(par.get("breakline_weir_c"), "breakline_weir_c")
    ext = _extent(grid)
    crest, low, zero, fromdem, high, unread, part = CrestFaces(), [], False, False, [], [], []
    for ln in lines:
        if len(ln.xy) < 2 or not _touches(ln.xy, ext):
            continue                     # no face; check_on_grid has spoken for it
        src = "vertex z" if ln.z is not None else "crest_z" if ln.crest_z is not None else None
        one = place([ln], grid, z, fine, width, wc)
        if feet:
            _feet_stop(ln, one, z, grid, src, None if src else str(dem))
            _vertex_feet_stop(ln, grid, z)
            if src is None:
                _tall_stop(ln, one, z, grid, str(dem))
            else:
                h = _tall_note(ln, one, z, grid, src)
                if h:
                    high.append(h)
        dz = _below_ground(ln, grid, z, fine, width)
        if dz is not None and dz < -DATUM_WARN:
            nil = ln.z is not None and not np.any(ln.z)
            zero = zero or nil
            fromdem = fromdem or src is None
            low.append("{} ({:.1f} m below; crest from {}{}; {} crest faces)".format(
                ln.name, -dz, src or "the breaklinedem",
                ", every vertex z 0" if nil else "", len(one)))
        if src is None and one.unread:
            unread.append("{} ({} faces, the first at x {:.0f}, y {:.0f})".format(
                ln.name, len(one.unread), *_face_xy(one.unread[0], grid)))
        if src is None and (one.open or one.carried):
            part.append("{} ({})".format(ln.name, "; ".join(
                "{} faces {}, the first at x {:.0f}, y {:.0f}".format(
                    len(keys), what, *_face_xy(keys[0], grid))
                for keys, what in ((one.open, "open at ground level"),
                                   (one.carried, "on the crest read before them")) if keys)))
        for key, v in one.items():
            crest.put(key, v, one.weir_c.get(key))
    if unread:
        said.append(
            "{} breakline(s) give no crest, as the breaklinedem {} has no height along them on the "
            "grid (NoData, or outside it): {}{}. They hold no water back. Give z on their vertices "
            "or a crest_z property, or a breaklinedem that covers them.".format(
                len(unread), dem, ", ".join(unread[:5]), ", ..." if len(unread) > 5 else ""))
    if part:
        said.append(
            "the breaklinedem {} has no height (NoData, or outside it) along part of {} breakline(s): "
            "{}{}. In the direction a line is drawn, the crest read before such a gap carries on "
            "along the line, and the faces before the first crest read are open, so water crosses "
            "them at ground level. Give z on the line's vertices or a crest_z property, or a "
            "breaklinedem that covers the line.".format(
                dem, len(part), ", ".join(part[:5]), ", ..." if len(part) > 5 else ""))
    if low:
        said.append(
            "{} breakline(s) lie more than {:.0f} m below the model ground under them in the "
            "median: {}{}. A line gives a crest face only where its crest stands above the ground, "
            "so these give few or none. Their heights may be on another vertical datum, or in "
            "ellipsoidal heights{}.{}".format(
                len(low), DATUM_WARN, ", ".join(low[:5]), ", ..." if len(low) > 5 else "",
                ", or the breaklinedem may be where they cross it" if fromdem else "",
                " Vertex z all 0 are placeholders from a 3-D export: vertex z comes before "
                "crest_z and the breaklinedem, so drop the third coordinate." if zero else ""))
    if high:
        said.append(
            "{} breakline(s) stand more than {:.0f} m above the model ground under them: {}{}. "
            "Such a crest never overtops: a wall meant to can take crest_z 9999, which does not "
            "warn. Otherwise these heights may be in decimetres or centimetres, which Boann "
            "reads as metres: divide them by 10 or 100.".format(
                len(high), DATUM_STOP, ", ".join(high[:5]), ", ..." if len(high) > 5 else ""))
    top = max(crest.weir_c.values(), default=0.0)
    if top > WEIR_C:
        said.append(
            "a weir coefficient of {:g} passes more than critical flow without loss ({:g}); if it is "
            "a US customary value, times 0.552 it is {:.3g}".format(top, WEIR_C, 0.552 * top))
    if notes is not None:
        notes.extend(said)
    else:
        for m in said:
            warnings.warn(m, stacklevel=2)
    return crest


def kernel_pack(crest, nx, zshift=0.0):
    """(block, ok_bits): BLOCK reals per crest face sorted by key = 2 f + axis (key hi, key lo,
    crest - zshift, 0 or minus the face's own weir coefficient), and [(cell, bit)] marking each
    face on the cell west / north of it."""
    crest = CrestFaces(crest)
    rows, bits = [], []
    for (ax, f), zc in crest.items():
        hi, lo = divmod(2 * f + ax, int(KEY_BASE))
        rows.append([hi, lo, zc - zshift, crest.word((ax, f))])
        L, _R = face_cells((ax, f), nx)
        bits.append((L, OK_CX if ax == 0 else OK_CY))
    rows.sort(key=lambda r: r[0] * KEY_BASE + r[1])
    return np.asarray(rows, float).ravel(), bits


NEAR_NOTCH = 3          # cells: a crest this near a breach, and not cut by it, is named in a warning


class NotchFaces:
    """The breakline faces an in-terrain breach cuts: those on an edge of a breach cell, whichever
    way the face runs. key: 2 f + axis, ascending; z: the crest each stands at now (m)."""

    def __init__(self, crest, rows, cols, nx, skip=()):
        at = {int(r) * nx + int(c): k for k, (r, c) in enumerate(zip(rows, cols))}
        found = []
        for key, zc in crest.items():
            ks = [at[c] for c in face_cells(key, nx) if c in at]
            if ks and key not in skip:
                found.append((2 * int(key[1]) + int(key[0]), ks[0], ks[-1], float(zc)))
        found.sort()
        self.key = np.asarray([f[0] for f in found], np.int64)
        self._a = np.asarray([f[1] for f in found], np.int64)
        self._b = np.asarray([f[2] for f in found], np.int64)
        self.z = np.asarray([f[3] for f in found], np.float64)
        self.z0 = self.z.copy()

    def __len__(self):
        return self.key.size

    def lower(self, notch):
        """Bring the crests down to the notch (m per breach cell, in the breach's order; NaN or
        inf where it does not reach). Returns the indices of the faces that moved."""
        v = np.fmin(notch[self._a], notch[self._b])
        low = np.flatnonzero(v < self.z)
        self.z[low] = v[low]
        return low

    def stats(self):
        cut = self.z < self.z0
        return {"faces": int(cut.sum()),
                "lowest_crest_m": round(float(self.z[cut].min()), 3) if cut.any() else None}

    def line(self):
        """stats() for the run's log."""
        s = self.stats()
        return "Breach: {} breakline face(s) cut{}.".format(
            s["faces"], ", the lowest to {} m".format(s["lowest_crest_m"]) if s["faces"] else "")


def notch_faces(crest, breach, nx, placed=None, notes=None):
    """The NotchFaces of a deck's breaklines and breach (bc9.Breach or fvdeck.TerrainBreach), None
    when they share none. placed: the deck's structures (structure.Placed), whose faces keep their
    own crest. notes takes the warnings for what still stands in the notch once it is full."""
    if breach is None:
        return None
    notes = [] if notes is None else notes
    end = breach.final_notch()
    taken = placed.faces if placed is not None else {}
    at = {int(r) * nx + int(c): float(v) for r, c, v in zip(breach.rows, breach.cols, end)
          if np.isfinite(v)}
    held, on = {}, {}                    # on: the open faces on the notch's cells, with its level
    for key in list(taken) + [k for k in crest if k not in taken]:
        low = min((at[c] for c in face_cells(key, nx) if c in at), default=np.inf)
        if low == np.inf:
            continue
        zs, row = taken.get(key, (-np.inf, None))
        if row is not None and (placed.rows[row].kind == "gate" or zs > low):
            held[row] = held.get(row, 0) + 1
        else:
            on[key] = low
    for row, n in sorted(held.items()):
        s = placed.rows[row]
        notes.append("the breach reaches {} face(s) of the {} {} (structurefile), which keep their "
                     "own crest and law: the notch is not cut through them. To let the breach open "
                     "there, end the structure's line outside the breach cells.".format(
                         n, s.kind, s.name))
    out = NotchFaces(crest, breach.rows, breach.cols, nx, taken)
    if on:
        shut = _second_line(crest, taken, at, on, nx, breach.valid)
        if shut:
            (L, R), n = face_cells(min(shut, key=lambda k: (k[1], k[0])), nx), len(shut)
            notes.append("{} breakline face(s) within {} cells of the breach, in front of the faces "
                         "it opens (the first between cells [{}, {}] and [{}, {}]), stand above the "
                         "finished notch and may hold the water back: a second line, such as the "
                         "other shoulder of a road. If the breach goes through it too, list the "
                         "cells beside it in the breach file.".format(
                             n, NEAR_NOTCH, *(divmod(L, nx) + divmod(R, nx))))
    elif crest and at and not held and not len(out):
        near = {}
        for cell, v in at.items():
            r, c = divmod(cell, nx)
            for j in range(r - NEAR_NOTCH, r + NEAR_NOTCH + 1):
                for i in range(max(c - NEAR_NOTCH, 0), min(c + NEAR_NOTCH + 1, nx)):
                    k = j * nx + i
                    near[k] = min(v, near.get(k, np.inf))
        n = sum(zc > min(near.get(c, np.inf) for c in face_cells(key, nx))
                for key, zc in crest.items() if key not in taken)
        if n:
            notes.append("no breakline runs along an edge of a breach cell, so the breach cuts none, "
                         "but {} breakline face(s) within {} cells of it stand above the finished "
                         "notch and may hold the water back. If that line is the crest being "
                         "breached, list the cells beside it in the breach file.".format(
                             n, NEAR_NOTCH))
    return out if len(out) else None


def _second_line(crest, taken, at, on, nx, valid):
    """The breakline faces that stand across the way out of a notch: from each face it opens (on:
    {face: the notch's level there}), straight on to either side, the first uncut crest above that
    level up to NEAR_NOTCH cells past the breach cells (at). The cut line itself, carrying on past the
    ends of the notch, lies beside that way; where it bends back across it, or closes a ring, the
    ground behind it is joined to where the way began, and it is left out. So are the faces beside the
    opening of a second line that the breach cuts too (lines drawn at an angle to the grid step past each
    other there): the notch then leads to the ground behind them by more than half as many separate ways
    as it opens faces where the way began."""
    ny = len(valid)

    def step(cell, ax, side):
        """(face, cell) next to a cell along axis ax, side 1 east / south or -1; None off the grid."""
        r, c = divmod(cell, nx)
        if ax == 0:
            to, key = (r, c + side), (0, r * (nx + 1) + max(c, c + side))
        else:
            to, key = (r + side, c), (1, max(r, r + side) * nx + c)
        if not (0 <= to[0] < ny and 0 <= to[1] < nx and valid[to]):
            return None
        return key, to[0] * nx + to[1]

    hits = []                            # (the cell the way began from, the face, the cell behind)
    for (ax, f), level in on.items():
        ends = face_cells((ax, f), nx)
        for a, b, side in ((ends[0], ends[1], 1), (ends[1], ends[0], -1)):
            cell, n = b, 0
            while True:
                n = 0 if cell in at else n + 1
                if n > NEAR_NOTCH:
                    break
                go = step(cell, ax, side)
                if go is None:
                    break
                key, cell = go
                if key not in on and key not in taken and crest.get(key, -np.inf) > level:
                    hits.append((a, key, cell))
                    break
    if not hits:
        return set()
    # which cells join round the lines, near the notch: every crest above it shut, cut or not
    floor, pad = min(on.values()), 2 * NEAR_NOTCH
    cells = [divmod(c, nx) for a, _k, b in hits for c in (a, b)]
    r0, r1 = min(r for r, _c in cells) - pad, max(r for r, _c in cells) + pad
    c0, c1 = min(c for _r, c in cells) - pad, max(c for _r, c in cells) + pad
    part = {}

    def label(start):
        if start not in part:
            part[start], todo = start, [start]
            while todo:
                cell = todo.pop()
                for ax, side in ((0, 1), (0, -1), (1, 1), (1, -1)):
                    go = step(cell, ax, side)
                    if go is None or go[1] in part:
                        continue
                    r, c = divmod(go[1], nx)
                    top = taken[go[0]][0] if go[0] in taken else crest.get(go[0], -np.inf)
                    if r0 <= r <= r1 and c0 <= c <= c1 and not top > floor:
                        part[go[1]] = start
                        todo.append(go[1])
        return part[start]

    shut = [(label(a), key, label(b)) for a, key, b in hits if label(a) != label(b)]
    # the faces the notch opens, as links between those parts of the ground: those it brings at least
    # half-way down to its floor (from a wall of 9999, half-way up its own sides)
    high = min(crest[key] for _a, key, _b in hits)
    half = 0.5 * (floor + (high if high < WALL[0] else max(on.values())))
    links = [tuple(label(c) for c in face_cells(key, nx)) for key, low in on.items()
             if min(low, taken[key][0] if key in taken else crest[key]) <= half and
             all(r0 <= c // nx <= r1 and c0 <= c % nx <= c1 for c in face_cells(key, nx))]
    links = [q for q in links if q[0] != q[1]]
    clear = {(a, b): 2 * _ways(links, a, b) > sum(a in q for q in links)
             for a, _key, b in shut}
    return {key for a, key, b in shut if not clear[a, b]}


def _ways(links, a, b):
    """How many ways lead from a to b over links (pairs) with no link in two of them."""
    used, n = {}, 0                      # link: the end its way leaves it from
    while True:
        came, todo = {a: None}, [a]
        for p in todo:
            for k, q in enumerate(links):
                if p in q and used.get(k) != p:
                    to = q[1] if q[0] == p else q[0]
                    if to not in came:
                        came[to] = k, p
                        todo.append(to)
        if b not in came:
            return n
        n, p = n + 1, b
        while came[p]:
            k, frm = came[p]
            if used.get(k) == p:
                del used[k]              # the two ways swap ends there
            else:
                used[k] = frm
            p = frm


def crest_words(block, faces, nz):
    """Where the crest of each of faces (NotchFaces) is in a kernel_pack or structure.crest_pack
    block of nz crest entries."""
    rows = np.asarray(block[:nz * BLOCK], np.float64).reshape(-1, BLOCK)
    return np.searchsorted(rows[:, 0] * KEY_BASE + rows[:, 1], faces.key) * BLOCK + 2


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
    out = {"faces": len(crest), "length_m": round(len(crest) * dx, 1),
           "rise_m_mean": round(float(rise.mean()), 3), "rise_m_max": round(float(rise.max()), 3)}
    wc = getattr(crest, "weir_c", None)
    if wc:                               # only with a coefficient given: other run records keep
        out["weir_c"] = {"faces": len(wc), "min": min(wc.values()), "max": max(wc.values())}
    return out


def refuse(par, engine):
    """The engines that do not run breaklines yet stop rather than run the deck without them."""
    if par.get("breaklinefile") not in (None, True):
        return ("the .par file has a breaklinefile, which Boann's {} engine does not run yet. "
                "Use the ACC or FV1 engine for breaklines.".format(engine))
    return None
