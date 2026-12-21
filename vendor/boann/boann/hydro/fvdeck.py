"""The deck reader of the shock-capturing solvers (FV1, FV2, DG2) and sub-grid FV.

A .par deck and the files it names, read onto the grid. Boundaries (.bci edge and point lines with
their .bdy series) come from bc9, the boundary loader written from the Boann 9 spec; the rest of
the deck (DEM, Manning n, start depth, rain, gauges) comes from deckio. TerrainBreach lowers the
Runner's breach notch into the bed between batches.

Edge cells: a .bci edge line covers the valid edge cells whose centre lies in its range (bc9). A
side with any FREE cell is a FREE side for these solvers, whose kernels take FREE per side.
Water-level (HFIX / HVAR) edge faces go to the kernels as edge positions (W: row, E: ny + row,
N: 2 ny + column, S: 2 ny + nx + column) with one level series each, relative to the bed
reference; every other position holds WL_NONE."""
import json
import math
import os

import numpy as np

from . import bc9
from . import breach_trigger as btr
from . import breakline as brk
from . import bridge as br
from . import culvert as cv
from . import structure as stc
from . import deckio as bl
from . import losses
from . import roughness as rough

EngineError = bl.EngineError
Cancelled = bl.Cancelled
NODATA = bl.NODATA
# the FV family's Courant number when the deck names none (their kernels cap it lower still)
CFL_DEFAULT = 0.6
WL_NONE = -1.0e30          # kernels' MF_WL_NONE: an edge position with no water level
_FREE_BITS = {"N": 1, "S": 2, "E": 4, "W": 8}


def _f(st, k):
    return float(st[k:k + 1].view(np.float32)[0])


def _setf(st, k, v):
    st[k:k + 1].view(np.float32)[0] = v


class Deck:
    """The inputs of one .par file."""

    def __init__(self, par_path):
        wd = os.path.dirname(os.path.abspath(par_path))
        par = bl.read_par(par_path)
        self.par = par

        def path(key):
            return os.path.join(wd, str(par[key]))

        def has(key):
            return key in par and par[key] is not True

        for key in ("demfile", "sim_time"):
            if key not in par:
                raise EngineError("the .par file has no '{}'".format(key))
        z, xll, yll, dx, nod = bl._load("DEM file", bl._read_asc, path("demfile"))
        z = np.where(z == nod, np.nan, z)
        self.ny, self.nx = z.shape
        self.xll, self.yll, self.dx = xll, yll, dx

        def num(key, default):
            v = par.get(key, default)
            try:
                return float(v)
            except (TypeError, ValueError):
                raise EngineError("the .par file's '{}' is not a number ({!r})".format(key, v))
        self.sim = num("sim_time", None)
        self.massint = num("massint", 300.0)
        self.saveint = num("saveint", self.sim + 10.0)
        self.arr_depth = num("inittm_depth", 0.0)
        self.dt0 = float(par.get("initial_tstep", 10.0))
        n_def = num("fpfric", 0.05)
        n = np.full(z.shape, n_def)
        if "manningfile" in par:
            ng, _, _, _, nn = bl._load("Manning's n file", bl._read_asc, path("manningfile"),
                                       z.shape)
            n = np.where((ng == nn) | ~np.isfinite(ng) | (ng <= 0), n_def, ng)
        h0 = np.zeros(z.shape)
        if "startfile" in par:
            s, _, _, _, sn = bl._load("start-depth file", bl._read_asc, path("startfile"),
                                      z.shape)
            h0 = np.where((s == sn) | ~np.isfinite(s), 0.0, s)
        self.valid = np.isfinite(z) & (z != NODATA)
        self.z = np.where(self.valid, z, 0.0)
        self.n = np.where(self.valid, n, 0.0)
        # ice cover (ice.py) and depth-varying n (roughness.py), Boann 14.6.0: None unless asked
        self.z, self.n, self.ice, self.depth_n = rough.deck_extras(
            par, wd, self.z, self.n, self.valid, dx, xll, yll)
        self.h0 = np.where(self.valid, np.maximum(h0, 0.0), 0.0)
        grid = bc9.Grid(self.nx, self.ny, dx, xll, yll, self.valid)
        try:
            b = bc9.load_boundaries(path("bcifile") if has("bcifile") else None,
                                    path("bdyfile") if has("bdyfile") else None, grid)
        except bc9.DeckError as e:
            raise EngineError(str(e))
        except OSError as e:
            raise EngineError("cannot read a boundary file: {}".format(e))
        self.bounds = b
        self._points(b, dx)
        self.free = {s for s in bc9.SIDES if np.any(b.edge_kind[s] == bc9.FREE)}
        self.gauges = bl._load("gauge file", bl.read_gauges, path("gaugefile")) \
            if "gaugefile" in par else []
        # the gauge's line must start on the grid (Boann audit #41): it is clipped at the far
        # edge, never placed off the grid. Along its own axis the gauge reads faces, and the
        # grid has nx + 1 x faces (ny + 1 y faces): an E/W gauge with x on the east boundary
        # (c == nx) reads the east boundary face, an N/S gauge with y on the south boundary
        # (r == ny) the south one -- the FREE outflow faces, which engine_fv.gauge_sections and
        # qtmesh.gauge_faces reach with clip(c, 0, nx). Both ran before the audit and still do.
        # (bc9.load_gauges, the ACC family's reader, measures cells and refuses c == nx.)
        for k, (gx, gy, dd, _w) in enumerate(self.gauges):
            r = int(np.floor((yll + self.ny * dx - gy) / dx))
            c = int(np.floor((gx - xll) / dx))
            if dd in ("E", "W"):
                ok = 0 <= r < self.ny and 0 <= c <= self.nx
            else:
                ok = 0 <= r <= self.ny and 0 <= c < self.nx
            if not ok:
                raise EngineError("gauge {} at ({:g}, {:g}) is off the grid (gauge file {})".format(
                    k + 1, gx, gy, os.path.basename(path("gaugefile"))))
        self.rain = bl._load("rainfall (.rain) file", bl.read_rain, path("rainfall")) \
            if "rainfall" in par else None
        # losses (losses.py, Boann 11.2.0 / 13.3.0; FV1, and FV2 14.10.0, as rain is)
        lo = self.losses = losses.from_par(par, wd, z.shape, self.valid)
        if lo is not None:
            if lo.melt is not None:
                # the kernels add rain + potential melt; each cell's factor says what it gets
                self.rain = lo.grid_series(self.rain)
            elif self.rain is not None:
                lo.grid_series(self.rain)
            elif not lo.runon:
                self.losses = lo = None
            if lo is not None and lo.runon:
                lo.set_runon_cells(self.h0)
            if lo is not None and lo.returns and self.rain is None:
                raise EngineError("return flow (return_frac) needs a rainfall file or snowmelt: "
                                  "the grid then runs every cell, so the water that comes back "
                                  "moves on")
        self.cfl = num("cfl", CFL_DEFAULT)
        self.theta = num("theta", 1.0)
        if not (0.0 < self.cfl <= 1.0 and 0.0 < self.theta <= 1.0):
            raise EngineError("cfl and theta must be in (0, 1] (cfl {}, theta {})".format(
                self.cfl, self.theta))
        self.fric2d = "1dfriction" not in par
        self.dg2_limiter = "nolimitslopes" not in par
        # DG2 p-adaptivity (off by default): the bare word 'padaptive' runs full DG2 (p1) only at
        # wave fronts and active inflows / structures and first order (p0) on the calm interior,
        # riding on the dry-tile skip. 'padapt_deta' (m) and 'padapt_fr' are the front thresholds:
        # a free-surface jump over padapt_deta across a wet neighbour, or a Froude number over
        # padapt_fr, makes a cell p1. Off, or with the skip off, every on cell is p1 (uniform DG2).
        # 'padaptive_all' forces every wet cell p1 (uniform DG2 under the p-adaptive machinery):
        # a reference that must match ordinary DG2 bit for bit, and a way to keep the dry-tile skip
        # semantics while running full order everywhere.
        self.dg2_padapt_all = "padaptive_all" in par
        self.dg2_padapt = self.dg2_padapt_all or "padaptive" in par
        self.padapt_deta = num("padapt_deta", 0.005)
        self.padapt_fr = num("padapt_fr", 0.25)
        if self.padapt_deta <= 0.0 or self.padapt_fr <= 0.0:
            raise EngineError("padapt_deta and padapt_fr must be positive (deta {}, fr {})".format(
                self.padapt_deta, self.padapt_fr))
        # Boann 14.6.0: DG2's Wu eddy viscosity (C3D, C2D) or None (roughness.visc_from_par)
        self.visc = rough.visc_from_par(par)
        res = os.path.join(wd, str(par.get("dirroot", "results")))
        os.makedirs(res, exist_ok=True)
        self.root = os.path.join(res, str(par.get("resroot", "run")))
        self.breach = TerrainBreach.read(self, path("breachfile")) if "breachfile" in par else None
        self.grid = grid
        # bridges (bridge.py): FV1, FV2 and DG2 run them; sub-grid FV refuses them
        self.bridges, self.bridge_settings = [], None
        if has("bridgefile"):
            try:
                self.bridge_settings, self.bridges = br.load(path("bridgefile"), grid, self.z,
                                                             par)
            except br.BridgeError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the bridge file: {}".format(e))
        # breaklines (breakline.py): FV1, FV2 and DG2 run them
        self.crest = {}
        self.breakline_warnings = []        # breakline.load's warnings, for the run's stats
        if has("breaklinefile"):
            try:
                self.crest = brk.load(path("breaklinefile"), grid, self.z, par, wd,
                                      notes=self.breakline_warnings)
            except brk.BreaklineError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the breakline file: {}".format(e))
        # culverts (culvert.py): FV1, FV2 and DG2 run them; sub-grid FV refuses them
        self.culverts, self.culvert_settings = [], None
        if has("culvertfile"):
            try:
                self.culvert_settings, self.culverts = cv.load(path("culvertfile"), grid,
                                                               self.z, par)
            except cv.CulvertError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the culvert file: {}".format(e))
        # weirs, roads, gates and pumps (structure.py): FV1, FV2 and DG2 run them; pumps ride on the
        # culvert link after the culverts; the other FV-family engines refuse them
        self.structures = None
        if has("structurefile"):
            try:
                self.structures = stc.load(path("structurefile"), grid, self.z, par, wd)
                pumps = stc.pump_links(self.structures, grid, self.z)
                if pumps and self.culvert_settings is None:
                    self.culvert_settings = cv.Settings.from_par(par)
                self.culverts = self.culverts + pumps
                stc.crossings(self.structures, [lk.c.name for lk in self.culverts])
            except (stc.StructureError, brk.BreaklineError, cv.CulvertError) as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the structure file: {}".format(e))

    def _points(self, b, dx):
        """Point inflows: one series per .bdy name (m3/s per cell = q * dx), in the order the
        names first appear, and the cells grouped by name in deck order."""
        by_name = {}
        for pt in b.points:
            if pt.kind != "QVAR":
                raise EngineError("a point water level ({} at cell {}, {}) is not supported by "
                                  "the shock-capturing solvers; use an edge line".format(
                                      pt.kind, pt.j, pt.i))
            by_name.setdefault(b.series_list[pt.series_index].name, []).append(
                (pt.j, pt.i, b.series_list[pt.series_index]))
        self.series = []                  # [(name, t_s, q m3/s per cell)]
        self.src_cells = []               # [(row, col, series index)]
        for name, cells in by_name.items():
            ser = cells[0][2]
            k = len(self.series)
            self.series.append((name, np.asarray(ser.t, float), np.asarray(ser.v, float) * dx))
            for r, c, _ in cells:
                self.src_cells.append((r, c, k))


def wl_faces(d):
    """[(side, row, col, kind, level or None, series index or -1)] of every water-level edge
    face, sides in N, S, E, W order."""
    b = getattr(d, "bounds", None)
    if b is None:
        return []
    out = []
    for s in bc9.SIDES:
        kind = b.edge_kind[s]
        for k in np.nonzero((kind == bc9.HFIX) | (kind == bc9.HVAR))[0]:
            j, i = b.grid.edge_cell(s, int(k))
            out.append((s, j, i, int(kind[k]), float(b.edge_level[s][k]),
                        int(b.edge_series[s][k])))
    return out


def wl_pos(side, r, c, ny, nx):
    """Edge position of the face of edge cell (r, c) on side N / S / E / W."""
    return {"W": r, "E": ny + r, "N": 2 * ny + c, "S": 2 * ny + nx + c}[side]


def _wl_keys(d):
    """One kernel series per HFIX level value and per HVAR series, in face order."""
    keys = []
    for _, _, _, kind, lev, si in wl_faces(d):
        key = ("HFIX", lev) if kind == bc9.HFIX else ("HVAR", si)
        if key not in keys:
            keys.append(key)
    return keys


def wl_series(d, zref):
    """Kernel series entries (name, t, level - zref) for the water-level faces."""
    out = []
    for kind, v in _wl_keys(d):
        if kind == "HFIX":
            out.append(("HFIX", np.zeros(1), np.full(1, v - zref)))
        else:
            ser = d.bounds.series_list[v]
            out.append((ser.name, np.asarray(ser.t, float), np.asarray(ser.v, float) - zref))
    return out


def wl_setup(eng, d, a, base):
    """Write the water-level faces into the source arrays past the point sources (s_cell = edge
    position, s_series = level series, base = index of the first level series) and set every
    edge position's level slot to WL_NONE. Returns the faces' (rows, cols)."""
    faces = wl_faces(d)
    if not faces:
        return np.zeros(0, int), np.zeros(0, int)
    keys = _wl_keys(d)
    n_src, cells = len(d.src_cells), d.ny * d.nx
    a["src"][cells:cells + 2 * (d.nx + d.ny)] = WL_NONE
    for j, (s, r, c, kind, lev, si) in enumerate(faces):
        key = ("HFIX", lev) if kind == bc9.HFIX else ("HVAR", si)
        a["s_cell"][n_src + j] = wl_pos(s, r, c, d.ny, d.nx)
        a["s_series"][n_src + j] = base + keys.index(key)
    return (np.array([f[1] for f in faces], int), np.array([f[2] for f in faces], int))


def refuse_levels(deck, engine):
    """The sub-grid engines have no water-level boundary yet: stop rather than run the edge as a
    wall and silently drop the boundary."""
    if wl_faces(deck):
        raise EngineError(
            "the .bci file holds a water-level boundary (HFIX or HVAR), which Boann's {} engine "
            "does not support yet. Use Boann ACC, FV1, FV2 or DG2.".format(engine))


def refuse_rain(deck, engine):
    """Sub-grid FV and the quadtree solvers do not add rainfall yet (ACC, NIT, FV1, FV2 and DG2 do):
    stop rather than silently drop it."""
    if getattr(deck, "rain", None) is not None:
        raise EngineError("the .par file asks for rainfall ('rainfall'), which Boann's {} engine "
                          "does not add yet; run it with Boann ACC, NIT, FV1, FV2 or DG2".format(engine))


def refuse_culverts(deck, engine):
    """Only ACC, NIT, FV1, FV2, DG2 and sub-grid FV run culvert links: stop rather than run the
    fill as a wall."""
    if getattr(deck, "culverts", None):
        raise EngineError(
            "the .par file has a culvertfile, which Boann's {} engine does not run yet. Use the "
            "ACC, NIT, FV1, FV2, DG2 or sub-grid FV engine for culverts.".format(engine))


def refuse_breaklines(deck, engine):
    """ACC, FV1, FV2, DG2 and sub-grid FV run breaklines: stop rather than run the deck without
    its crests."""
    if getattr(deck, "crest", None):
        raise EngineError(
            "the .par file has a breaklinefile, which Boann's {} engine does not run yet. Use the "
            "ACC, FV1, FV2, DG2 or sub-grid FV engine for breaklines.".format(engine))


def refuse_structures(deck, engine):
    """Only ACC, NIT, FV1, FV2, DG2 and sub-grid FV run weirs, gates and pumps: stop rather
    than run without them."""
    if getattr(deck, "structures", None) is not None:
        raise EngineError(
            "the .par file has a structurefile, which Boann's {} engine does not run yet. Use the "
            "ACC, NIT, FV1, FV2, DG2 or sub-grid FV engine for weirs, gates and pumps.".format(engine))


def refuse_bridges(deck, engine):
    """Only ACC, NIT, FV1, FV2, DG2 and sub-grid FV run bridges: stop rather than run the deck
    as open sky."""
    if getattr(deck, "bridges", None):
        raise EngineError(
            "the .par file has a bridgefile, which Boann's {} engine does not run yet. Use the "
            "ACC, NIT, FV1, FV2, DG2 or sub-grid FV engine for bridges.".format(engine))


def _asks_padaptive(deck):
    """True if the deck asked for DG2 p-adaptivity, whichever Deck built it. The FV family shares
    this Deck and sets dg2_padapt; ACC, quadtree ACC and NIT read the .par into a raw
    {keyword: value} dict (engine_acc9.Deck.par / engine_nit.Deck.par, or the dict passed straight
    in) that silently keeps unknown words, so check that too -- both spellings of the word."""
    if getattr(deck, "dg2_padapt", False):
        return True
    par = deck if isinstance(deck, dict) else getattr(deck, "par", None)
    if isinstance(par, dict):
        return ("padaptive" in par) or ("padaptive_all" in par)
    return False


def refuse_padaptive(deck, engine):
    """p-adaptivity (the 'padaptive' / 'padaptive_all' deck word) is a DG2-only feature -- it
    drops the DG2 slope modes on calm tiles. Every other engine would parse the word and run
    without it, so stop rather than let a user believe the cheaper scheme engaged. The FV family
    shares this Deck (dg2_padapt); ACC, quadtree ACC and NIT keep the word verbatim in their raw
    par dict -- _asks_padaptive covers both."""
    if _asks_padaptive(deck):
        raise EngineError(
            "the .par file has 'padaptive' (p-adaptivity), which only Boann's DG2 engine runs "
            "(it drops the DG2 slope modes on calm tiles). The {} engine does not; run it with "
            "DG2 (--solver dg2), or remove the word.".format(engine))


def refuse_breach(deck, engine):
    """The sub-grid solvers build their tables from the bed at the start, so a bed that keeps
    falling would not be the bed they solved. Stop rather than ignore the file."""
    if getattr(deck, "breach", None) is not None:
        raise EngineError(
            "the .par file has a breachfile, which Boann's {} engine does not lower into the bed. "
            "Use the ACC engine or a shock-capturing engine (FV1, FV2 or DG2).".format(engine))


def _need(spec, key, kind):
    if key not in spec:
        raise EngineError("the breach file has no '{}'".format(key))
    v = spec[key]
    if kind is float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise EngineError("the breach file's '{}' is not a number ({!r})".format(key, v))
        if not math.isfinite(f):
            raise EngineError("the breach file's '{}' is not a finite number ({!r})".format(key, v))
        return f
    return v


class TerrainBreach:
    """A trapezoid notch lowered into the bed between batches. The host writes the bed; the
    kernels read it every step and keep no copy. With no breach file this class is never built,
    and the run is unchanged.

    The notch follows the same linear weir opening the Runner routes: the invert falls from
    invert_start_m to invert_final_m and the bottom width grows from 0, both linear in time.
    frac = clamp((t - start_s) / formation_s, 0, 1), and frac = 1 once t >= start_s when
    formation_s is 0. At along-crest distance a, zt = invert + max(0, |a| - half) / side_slope_h
    with half = 0.5 * bottom_width_final_m * frac. A non-positive side slope is a vertical cut:
    zt = invert where |a| <= half, and the cell is not cut otherwise. The new bed is
    min(current, max(invert_final_m, zt)): it only falls, and never below the final invert.
    """

    def __init__(self, deck, spec, cells, pool):
        self.start_s = _need(spec, "start_s", float)
        self.formation_s = _need(spec, "formation_s", float)
        self.invert_start = _need(spec, "invert_start_m", float)
        self.invert_final = _need(spec, "invert_final_m", float)
        self.bottom_w = _need(spec, "bottom_width_final_m", float)
        self.slope = _need(spec, "side_slope_h", float)
        self.update_s = _need(spec, "update_s", float)
        if self.formation_s < 0:
            raise EngineError("the breach file's formation_s is negative")
        if self.update_s <= 0:
            raise EngineError("the breach file's update_s must be positive")
        if self.invert_final > self.invert_start:
            raise EngineError("the breach file's invert_final_m is above invert_start_m")
        if self.bottom_w < 0:
            raise EngineError("the breach file's bottom_width_final_m is negative")
        ny, nx = deck.ny, deck.nx
        rows, cols, along = [], [], []
        seen = set()
        for i, item in enumerate(cells):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise EngineError("breach cell {} is not [row, col, along_m]".format(i))
            try:
                r, c, a = int(item[0]), int(item[1]), float(item[2])
            except (TypeError, ValueError, OverflowError):
                raise EngineError("breach cell {} is not [row, col, along_m]".format(i))
            if not math.isfinite(a):
                raise EngineError("breach cell {} has an along_m that is not finite".format(i))
            if not (0 <= r < ny and 0 <= c < nx) or not deck.valid[r, c]:
                raise EngineError("breach cell {} ({}, {}) is outside the grid or NoData".format(
                    i, r, c))
            if (r, c) in seen:
                raise EngineError("breach cell ({}, {}) is listed twice".format(r, c))
            seen.add((r, c))
            rows.append(r)
            cols.append(c)
            along.append(abs(a))
        if not rows:
            raise EngineError("the breach file lists no cells")
        self.rows = np.asarray(rows, np.int64)
        self.cols = np.asarray(cols, np.int64)
        self.idx = self.rows * nx + self.cols
        self.along = np.asarray(along, np.float64)
        self.z0 = np.asarray(deck.z, np.float64).ravel()[self.idx].copy()
        self.zcur = self.z0.copy()
        self.grid_z = np.asarray(deck.z, np.float64)
        self.dx = float(deck.dx)
        self.pool_idx = pool
        self.times = self._times()
        self._k = 0
        self.next_u = self.times[0]
        self.updates = 0
        self.last_t = None
        # Peak water level (datum) on the breach cells over the bed periods already closed.
        # The bed is constant between updates and only falls; hmax only rises. For a period k
        # with bed z_k whose peak depth so far is H_k at its end, the highest water level in
        # it is H_k + z_k when hmax rose in that period, and at most that otherwise, which is
        # then no higher than an earlier period's value (same H, higher bed). So the max over
        # wet periods of (H_k + z_k) is the exact peak water level; one array, O(cells).
        self.wse_peak = np.full(self.idx.size, -np.inf)
        self._pool_f = None
        self._pool_t = None
        self._pool_v = None
        self._dvin = 0.0
        # 14.13.0: optional level-and-duration start (breach_trigger.py). While it waits, the
        # bed is not touched and next_u walks the check grid start_s + k * update_s.
        try:
            self.trigger = btr.LevelTrigger.from_spec(spec)
        except btr.TriggerError as e:
            raise EngineError(str(e))
        if self.trigger is not None:
            self.next_u = self.start_s
            wr, wc = btr.watch_cells(self.rows, self.cols, deck.valid)
            self.watch = wr * nx + wc

    @classmethod
    def read(cls, deck, path):
        try:
            with open(path, encoding="utf-8") as f:
                spec = json.load(f)
        except (OSError, ValueError) as e:
            raise EngineError("cannot read the breach file {}: {}".format(path, e))
        if not isinstance(spec, dict):
            raise EngineError("the breach file must be a JSON object")
        if int(spec.get("version", 0)) != 1:
            raise EngineError("the breach file's version must be 1")
        cells = spec.get("cells")
        if not isinstance(cells, list):
            raise EngineError("the breach file's cells must be a list")
        pool = None
        name = spec.get("pool_mask")
        if name:
            mask_path = name if os.path.isabs(name) else os.path.join(os.path.dirname(path), name)
            data, _, _, _, nod = bl._load("pool mask", bl._read_asc, mask_path,
                                          (deck.ny, deck.nx))
            # only the DEM's valid cells: a NoData hole under the mask (a masked water surface in
            # a lidar DEM) holds no water on any engine and must not reach the pool sum (#42)
            pool = np.flatnonzero((data != nod) & (data != 0) & np.isfinite(data)
                                  & np.asarray(deck.valid, bool))
            if pool.size == 0:
                raise EngineError("the pool mask has no pool cells")
            if getattr(deck, "rain", None) is not None:
                # the pool file's outflow is the pool's volume change plus what flowed in; rain
                # on the pool is not counted in that, so it would show as less outflow
                raise EngineError("the breach file's pool mask cannot be used with rainfall: the "
                                  "pool outflow would not count the rain on the pool")
        return cls(deck, spec, cells, pool)

    def _times(self):
        start, form, upd = self.start_s, self.formation_s, self.update_s
        end = start + max(form, 0.0)
        if form <= 0.0:
            return [start]
        times = []
        k = 0
        while True:
            u = start + k * upd
            if u >= end - 1e-9:
                times.append(end)
                break
            times.append(u)
            k += 1
            if k > 10000000:
                raise EngineError("the breach update grid is too long")
        return times

    def _frac(self, t):
        if t < self.start_s:
            return 0.0
        if self.formation_s <= 0.0:
            return 1.0
        return min(1.0, (t - self.start_s) / self.formation_s)

    def candidate(self, t):
        """Notch bed (m, datum) at time t, float64. +inf where a vertical cut does not reach."""
        frac = self._frac(t)
        invert = self.invert_start - frac * (self.invert_start - self.invert_final)
        half = 0.5 * self.bottom_w * frac
        if self.slope <= 0.0:
            zt = np.where(self.along <= half, invert, np.inf)
        else:
            zt = invert + np.maximum(0.0, self.along - half) / self.slope
        return np.maximum(self.invert_final, zt)

    def lowest_final(self):
        """Lowest bed on the footprint at the end of formation, for the reference level."""
        end = self.start_s + max(self.formation_s, 0.0)
        return float(np.minimum(self.z0, self.candidate(end)).min())

    def apply(self, eng):
        """Lower the bed to the notch at next_u. Depth is left alone, so volume is unchanged."""
        # close the period on the current bed: its peak water level is hmax-so-far + its bed
        h = np.asarray(eng.a["hmax"][self.idx], dtype=np.float64)
        self.wse_peak = np.where(h > 0, np.maximum(self.wse_peak, h + self.zcur), self.wse_peak)
        self.zcur = np.minimum(self.zcur, self.candidate(self.next_u))
        eng.a["z"][self.idx] = (self.zcur - eng.zref).astype(np.float32)
        self.updates += 1
        self.last_t = self.next_u
        self._k += 1
        self.next_u = self.times[self._k] if self._k < len(self.times) else None

    def _waiting(self):
        return self.trigger is not None and self.trigger.fired_at is None

    def finish(self, eng, t):
        """At the end of the run: a level trigger still waiting gets its check at t (sim_time),
        as the ACC engines' last bed update does, so one first met there is recorded (and cut,
        with no time left to flow). Nothing for a breach without a trigger or one already
        started, so those runs keep their bits."""
        if self._waiting():
            self.catch_up(eng, t)

    def _level(self, eng):
        """Highest water surface (datum) on the wet watch cells now (the bed is still z0)."""
        get = getattr(eng, "breach_depth", None)
        h = get(self.watch) if get is not None else eng.h2().ravel()[self.watch]
        z = np.asarray(eng.a["z"][self.watch], np.float64) + eng.zref
        return btr.surface(h, z)

    def _check(self, eng, t):
        """Walk the check grid up to t; on the first check that meets the rule the breach
        starts there and forms as a fixed start_s breach from that time."""
        while self._waiting() and t >= self.next_u - 1e-6:
            tc = self.next_u
            if self.trigger.observe(tc, self._level(eng)):
                self.start_s = tc
                self.times = self._times()
                self._k = 0
                self.next_u = self.times[0]
                return
            self.next_u = tc + self.update_s

    def catch_up(self, eng, t):
        applied = False
        if self._waiting():
            self._check(eng, t)
        while not self._waiting() and self.next_u is not None and t >= self.next_u - 1e-6:
            self.apply(eng)
            applied = True
        # A row at the model time of each bed update, and then at least every update_s while
        # the pool drains (the time-to-empty is read from these rows; the mass-interval rows
        # alone, 300 s by default, would put it up to a whole interval late). The run loop
        # adds the mass-interval rows and the last one.
        if applied or (self._pool_t is not None and t >= self._pool_t + self.update_s - 1e-6):
            self.pool_row(eng, t)

    def note_in(self, vin):
        self._dvin += float(vin)

    def pool_row(self, eng, t):
        if self.pool_idx is None or self._pool_f is None:
            return
        # A time that is not later than the last row is dropped. Writing it would put the
        # time column backwards, or repeat t = 0 after the file is opened. The cursor stays.
        if self._pool_t is not None and t <= self._pool_t + 1e-6:
            return
        vol = float(eng.h2().flat[self.pool_idx].sum(dtype=np.float64)) * self.dx * self.dx
        if self._pool_t is None:
            q = 0.0
        else:
            q = (self._pool_v - vol + self._dvin) / (t - self._pool_t)
        self._pool_f.write("{:.6f},{:.6f},{:.6f}\n".format(t, vol, q))
        self._pool_f.flush()
        self._pool_t = t
        self._pool_v = vol
        self._dvin = 0.0

    def open_pool(self, root, eng):
        if self.pool_idx is None:
            return
        self._pool_f = open(root + ".pool", "w", encoding="utf-8")
        self._pool_f.write("time_s,pool_volume_m3,outflow_m3s\n")
        self.pool_row(eng, 0.0)

    def close_pool(self):
        if self._pool_f is not None:
            self._pool_f.close()
            self._pool_f = None

    def final_bed(self):
        bed = self.grid_z.copy()
        flat = bed.ravel()
        flat[self.idx] = self.zcur
        return bed

    def mxe(self, hmax_buf):
        """Peak water level (datum) for the .mxe grid. Off the notch: bed + peak depth, as with
        no breach file. On a breach cell: the highest of (peak depth so far + bed) over the bed
        periods, the last one closed with the final peak depth, i.e. max over time of h + z(t).
        The peak depth alone with any single bed can be too low: the water may stand highest
        over the intact crest before the cut and be deepest over the lowered bed after it."""
        hmax = np.asarray(hmax_buf, dtype=np.float64)
        out = self.grid_z + hmax.reshape(self.grid_z.shape)
        hf = hmax[self.idx]
        wse = np.where(hf > 0, np.maximum(self.wse_peak, hf + self.zcur), self.wse_peak)
        out.ravel()[self.idx] = wse
        return out

    def stats(self):
        frac = self._frac(self.last_t) if self.last_t is not None else 0.0
        invert = self.invert_start - frac * (self.invert_start - self.invert_final)
        out = {"updates": self.updates,
               "final_invert_m": float(invert),
               "final_bottom_width_m": float(self.bottom_w * frac)}
        if self.trigger is not None:
            out.update(self.trigger.stats())
        return out
