"""Boann 9 local-inertial engine (ACC), written clean-room from the Boann 9.0 clean-engine spec
(signed off 2026-12-04) and the papers it cites: Bates, Horritt & Fewtrell 2010 [B10]; de Almeida,
Bates, Freer & Souvignet 2012 [A12]. The step itself is kernels_acc9.metal; this file is the host:
the deck, the event clock, the batches, the outputs.

    stats = run_par("run.par", backend="auto")     # cpu (float64), metal, opencl, cpu32, auto

Deck files are an interface: the .par keywords the Runner writes, the .bci/.bdy/.rain/.gauge/
.breach.json read by bc9 (the Boann 9 boundary loader), and the result files of the 8.x engines
(.max .maxVc .maxDV .inittm .maxtm .mxe .mass .discharge -NNNN.wd .bed .pool), so the Runner reads
them unchanged.

What changes from the 8.x ACC engine, by spec decision (each is listed in the release notes):
- a cell's available water in the positivity limiter counts this step's point inflow and rain, so a
  breach inflow cell settles where outflow balances inflow, the same at any cfl;
- every series (inflow, level, rain) is sampled at the step midpoint and every step lands on the
  next knot, snapshot, bed update and sim_time;
- the time step counts the flow speed (sqrt(g h) + |u|) [B10]; default cfl 0.7, capped at 0.7;
  since 15.0.0 the full step is held through events, which only stop it on the way (a cut
  step set deep pools ringing; kernels_acc9.metal a9_step);
- no advection option (an 'advection' deck runs plain ACC and logs it); 'sourcecfl' is not needed
  (the limiter rule above replaces it) and is ignored with a note.
"""
import math
import os
import time

import numpy as np

from . import acc9_backend as ab
from . import autocrest as atc
from . import bc9
from . import bridge as br
from . import breach_trigger
from . import breakline as bl
from . import culvert as cv
from . import structure as stc
from . import losses
from . import restart
from . import roughness
from . import tracker
from . import fvdeck
from . import deckio as dio
from . import precision as pr
from . import deckwords
from .deckio import EngineError, Cancelled  # noqa: F401  (re-exported for callers)

NAME = "Boann ACC (local inertial)"
VERSION = "14.8.2"    # 14.8.2 (Boann 17.0.7): the speeds shown (.maxVc, .maxDV, point gauges, NetCDF) no longer spike where water thins quickly (kernels_acc9.metal a9_shown); depths and steps unchanged; 14.8.1 (Boann 17.0.2): the step counts the water outside a level edge (HFIX, HVAR) that stands well over its cell, as at first on dry ground; 14.8.0 (Boann 17.0.0): links that share a cell are held to the water it has (culvert.share_table); a breach cuts the breaklines on its notch; 14.7.0 (Boann 14.17.0): a breakline can carry its own weir coefficient (`weir_c`, or `breakline_weir_c` for the deck; breakline.py), off by default: without it every result is bit for bit as before.
# was: VERSION = "14.6.0"   # 14.6.0: ice cover (ice.py) and depth-varying n (roughness.py, k_ndep), off by default; 14.3.0: face structures (weirs, roads, gates; pumps on the culvert link; structure.py); 13.3.0: run-on infiltration, frozen ground, snowmelt, soil recovery, return flow (losses.py; off by default); 13.0.0: friction on the new discharge (thin-sheet pulses); 11.2.0: rainfall losses (losses.py; off by default); 11.1.0: breaklines (crest faces); 11.0.0: bridge cap on the upstream energy level; 10.8.0: bridges

G = 9.81                 # spec constant g
H_DRY = 1.0e-3
H_VEL = 0.01
H_MAX = 10.0
CFL_MAX = 0.7
CFL_DEFAULT = 0.7        # spec decision 6
# Spec gap, raised with the spec owner: the spec's constant table gave THETA 0.7, but the Runner
# writes a 'theta' line only when it wants theta < 1 (its deck writer: no line means 1), so a deck
# without the keyword is read as theta = 1 here, which keeps every Runner result where 8.x has it.
# The spec owner confirmed this reading on 2026-12-04 and corrected the spec.
THETA_DEFAULT = 1.0
NODATA = -9999.0
BATCH_STEPS = 64
MASS_HEADER = ("Time         Tstep      MinTstep   NumTsteps    Area         Vol         Qin   "
               "      Hds        Qout          Qerror         Verror       Rain-Inf+Evap")


class _Series:
    """A kernel series: either a bc9.Series or a constant."""

    def __init__(self, series=None, const=0.0):
        self.series = series
        self.const = float(const)

    def line(self, t0, t1):
        """(value at t0, slope) over [t0, t1], which holds no knot inside it. A sudden step at
        either end stays outside the line."""
        if self.series is None:
            return self.const, 0.0
        a, b = self.series.ends(t0, t1)
        return a, (b - a) / (t1 - t0) if t1 > t0 else 0.0


def event_clock(kinds, sim):
    """(events, {name: times}): the times in (0, sim] a step lands on, and each kind's own among them.
    kinds: {name: times}. Two times closer than the run loop can tell apart (1e-9 of the time) are one
    event, the earlier: 3 x 33.3 s is a rounding below 99.9 s, and a kind compared with the other's time
    passed its own event by."""
    kinds = {k: np.asarray(v, np.float64).ravel() for k, v in kinds.items()}
    every = np.unique(np.concatenate([[0.0, float(sim)]] + list(kinds.values())))
    at = every.copy()
    # a first sieve, twice as wide as the loop's own test: on its edge the two round apart
    for i in np.nonzero(np.diff(every) <= 2.0 * bc9.side_tol(1.0) * np.maximum(1.0, every[:-1]))[0] + 1:
        if every[i] <= at[i - 1] + bc9.side_tol(at[i - 1]):
            at[i] = at[i - 1]
    own = {k: at[np.searchsorted(every, v)] for k, v in kinds.items()}
    ev = np.unique(at)
    return ev[(ev > 0.0) & (ev <= sim)], {k: v[v <= sim].tolist() for k, v in own.items()}


class LevelRows:
    """The knots of the level series (level edges, point levels) about a batch (15.0.0; kernels_acc9.metal
    a9_hat): a full step that an event splits lies in two or more batches, and sees the level's mean
    under a hat twice as long as it. A block of ser_ab: per series its row's number (0: none), then the
    rows, (seconds past the batch's end, level) pairs as far either side as the hat can reach."""

    REACH = 1.5 * 1.06            # a full step is at most 1.05 dt_max (a9_step)
    FAR = 3.0e37

    def __init__(self, series, edges, points, dt_max):
        self.edges = np.unique(np.asarray(edges, np.int64))         # the level edges' own series
        used = np.concatenate([self.edges, points])
        self.n = len(series)
        self.reach = self.REACH * float(dt_max)
        self.rows = [(k, series[k].series) for k in sorted({int(k) for k in used})
                     if series[k].series is not None and series[k].series.t.size > 1]
        most = max([int((np.searchsorted(s.t, s.t + self.reach + 1e-3, "right")
                         - np.searchsorted(s.t, s.t)).max()) for _k, s in self.rows] or [0])
        # the knots before and after the batch, which holds none inside; one past each end
        self.lrow = 2 * (2 * most + 4) if self.rows else 0
        self.size = self.n + len(self.rows) * self.lrow if self.rows else 0

    def pack(self, block):
        block[:self.n] = 0.0
        for i, (k, _s) in enumerate(self.rows):
            block[k] = i + 1.0

    def fill(self, block, t0, t_end):
        for i, (_k, s) in enumerate(self.rows):
            a = int(np.searchsorted(s.t, t0 - self.reach, "right")) - 1
            b = min(int(np.searchsorted(s.t, t_end + self.reach)) + 1, s.t.size)
            lead = 1 if a < 0 else 0                         # held before the first knot
            a = max(a, 0)
            x = np.full(self.lrow // 2, self.FAR)            # and after the last
            v = np.full(self.lrow // 2, s.v[b - 1])
            x[lead:lead + b - a], v[lead:lead + b - a] = s.t[a:b] - t_end, s.v[a:b]
            if lead:
                x[0], v[0] = -self.FAR, s.v[0]
            j = self.n + i * self.lrow
            block[j:j + self.lrow:2], block[j + 1:j + self.lrow:2] = x, v


class Deck:
    """The .par and the files it names, read onto the grid."""

    def __init__(self, par_path):
        self.par_path = os.path.abspath(par_path)
        self.wd = os.path.dirname(self.par_path)
        try:
            par = dio.read_par(self.par_path)
        except OSError as e:
            raise EngineError("cannot read {}: {}".format(par_path, e))
        deckwords.check(par)                    # a misspelt or valueless word stops first (14.16.0)
        self.par = par
        notes = []

        def path(key):
            v = par.get(key)
            if v is None or v is True:
                return None
            return os.path.join(self.wd, str(v))

        def num(key, default):
            v = par.get(key)
            if v is None or v is True:
                return default
            try:
                return float(v)
            except ValueError:
                raise EngineError("the .par value of {} ({!r}) is not a number".format(key, v))

        dem = path("demfile")
        if not dem:
            raise EngineError("the .par names no DEMfile")
        if "sim_time" not in par:
            raise EngineError("the .par gives no sim_time")
        z, self.xll, self.yll, self.dx, nod = dio._load("DEM", dio._read_asc, dem)
        z = np.asarray(z, np.float64)
        self.valid = np.isfinite(z) & (z != nod)
        self.z = np.where(self.valid, z, 0.0)
        self.ny, self.nx = self.z.shape
        self.sim_time = num("sim_time", 0.0)
        if not self.sim_time > 0.0:
            raise EngineError("sim_time must be positive")
        self.dt_max = num("initial_tstep", 10.0)
        self.massint = num("massint", 300.0)
        if not 0.0 < self.massint < math.inf:
            self.massint = self.sim_time                        # 0: one row, at the end
        self.saveint = num("saveint", self.sim_time + 10.0)
        cfl = num("cfl", CFL_DEFAULT)
        self.alpha = min(cfl, CFL_MAX)
        if not self.alpha > 0.0:
            raise EngineError("cfl must be positive")
        self.theta = num("theta", THETA_DEFAULT)
        if not 0.0 <= self.theta <= 1.0:
            raise EngineError("theta must be in [0, 1] (the .par gives {})".format(self.theta))
        self.arr_depth = num("inittm_depth", H_DRY)
        self.fric2d = not dio.word_on(par, "1dfriction")
        self.depthoff = dio.word_on(par, "depthoff")
        if "advection" in par:
            notes.append("'advection' is not part of the 9.0 ACC engine (spec decision 4): this "
                         "deck runs plain ACC.")
        if "sourcecfl" in par:
            notes.append("'sourcecfl' is not needed: the 9.0 limiter counts the step's inflow as "
                         "the cell's water, so the breach cell no longer depends on the time step.")
        self.notes = notes
        self.resroot = str(par.get("resroot", "run"))
        self.dirroot = os.path.join(self.wd, str(par.get("dirroot", "results")))
        # Manning n per cell
        n_def = num("fpfric", 0.05)
        n = np.full(self.z.shape, n_def)
        mf = path("manningfile")
        if mf:
            a, *_rest = dio._load("Manning file", dio._read_asc, mf, self.z.shape)
            nodn = _rest[-1]
            a = np.asarray(a, np.float64)
            n = np.where(np.isfinite(a) & (a != nodn) & (a >= 0.0), a, n_def)
        self.n = np.where(self.valid, n, 0.0)
        # ice cover (ice.py) and depth-varying n (roughness.py), Boann 14.6.0: None unless asked
        self.z, self.n, self.ice, self.depth_n = roughness.deck_extras(
            par, self.wd, self.z, self.n, self.valid, self.dx, self.xll, self.yll)
        roughness.refuse_visc(par, "Boann ACC")
        # start depth
        self.h0 = np.zeros(self.z.shape)
        sf = path("startfile")
        if sf:
            a, *_rest = dio._load("start file", dio._read_asc, sf, self.z.shape)
            nods = _rest[-1]
            a = np.asarray(a, np.float64)
            a = np.where(np.isfinite(a) & (a != nods), a, 0.0)
            self.h0 = np.where(self.valid & (a > 0.0), a, 0.0)
        # losses (losses.py, Boann 11.2.0 / 13.3.0): None unless the deck asks for them
        self.losses = losses.from_par(par, self.wd, self.z.shape, self.valid)
        # boundaries, rain, gauges, breach (bc9)
        self.grid = bc9.Grid(self.nx, self.ny, self.dx, self.xll, self.yll, self.valid)
        try:
            self.bounds = bc9.load_boundaries(path("bcifile"), path("bdyfile"), self.grid)
            self.rain = bc9.read_rain(path("rainfall")) if path("rainfall") else None
            self.gauges = bc9.load_gauges(path("gaugefile"), self.grid) if path("gaugefile") \
                else []
        except bc9.DeckError as e:
            raise EngineError(str(e))
        except OSError as e:
            raise EngineError("cannot read a deck file: {}".format(e))
        lo = self.losses
        if lo is not None:
            if lo.melt is not None:
                # the kernels add rain + potential melt; each cell's factor says what it gets
                g = lo.grid_series(None if self.rain is None else (self.rain.t, self.rain.v))
                self.rain = bc9.Series("rain", g[0], g[1])
            elif self.rain is not None:
                lo.grid_series((self.rain.t, self.rain.v))
            elif not lo.runon:
                notes.append("'losses' does nothing without a rainfall file or snowmelt: the "
                             "losses take only the rain (losses.py); this deck runs without them.")
                self.losses = lo = None
            if lo is not None and lo.runon:
                lo.set_runon_cells(self.h0)
            if lo is not None and lo.returns and self.rain is None:
                raise EngineError("return flow (return_frac) needs a rainfall file or snowmelt: "
                                  "the grid then runs every cell, so the water that comes back "
                                  "moves on")
        try:                # after the losses: self.rain is now what the kernels add, melt included
            wet = breach_trigger.falls_from(None if self.rain is None else
                                            (self.rain.t, self.rain.v))
            self.breach = bc9.load_breach(path("breachfile"), self.grid, "acc", wet) \
                if path("breachfile") else None
        except bc9.DeckError as e:
            raise EngineError(str(e))
        except OSError as e:
            raise EngineError("cannot read a deck file: {}".format(e))
        # culverts (culvert.py): links between an inlet and an outlet patch of cells
        self.culverts = []
        self.culvert_settings = None
        cf = path("culvertfile")
        if cf:
            try:
                self.culvert_settings, self.culverts = cv.load(cf, self.grid, self.z, par)
            except cv.CulvertError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the culvert file: {}".format(e))
        # bridges (bridge.py): rules on the faces under a bridge deck
        self.bridges = []
        self.bridge_settings = None
        bf = path("bridgefile")
        if bf:
            try:
                self.bridge_settings, self.bridges = br.load(bf, self.grid, self.z, par)
            except br.BridgeError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the bridge file: {}".format(e))
        # breaklines (breakline.py): crest elevations on the faces a line runs along
        self.crest = {}
        self.breakline_warnings = []        # breakline.load's warnings, for the run's stats
        lf = path("breaklinefile")
        if lf:
            try:
                self.crest = bl.load(lf, self.grid, self.z, par, self.wd,
                                     notes=self.breakline_warnings)
            except bl.BreaklineError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the breakline file: {}".format(e))
        if atc.asked(par):                  # automatic crests (autocrest.py), off unless asked for
            try:
                self.crest = atc.load(par, self.wd, self.grid, self.z, self.crest,
                                      notes=self.breakline_warnings)
            except bl.BreaklineError as e:
                raise EngineError(str(e))
            except (OSError, ValueError) as e:
                raise EngineError("cannot read the autocrest DEM: {}".format(e))

        # weirs, roads, gates and pumps (structure.py): face laws on crest faces; pumps ride on
        # the culvert link after the culverts
        self.structures = None
        sf = path("structurefile")
        if sf:
            try:
                self.structures = stc.load(sf, self.grid, self.z, par, self.wd)
                pumps = stc.pump_links(self.structures, self.grid, self.z)
            except (stc.StructureError, bl.BreaklineError) as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the structure file: {}".format(e))
            if pumps:
                if self.culvert_settings is None:
                    try:
                        self.culvert_settings = cv.Settings.from_par(par)
                    except cv.CulvertError as e:
                        raise EngineError(str(e))
                self.culverts = self.culverts + pumps
            try:
                stc.crossings(self.structures, [lk.c.name for lk in self.culverts])
            except stc.StructureError as e:
                raise EngineError(str(e))

    def snapshot_times(self):
        if not (0.0 < self.saveint <= self.sim_time):
            return np.zeros(0)
        k = np.arange(1, int(math.floor(self.sim_time / self.saveint + 1e-9)) + 1)
        return k * self.saveint


def _kernel_tables(d):
    """Kernel series list, point sources and edge arrays from the deck's boundaries."""
    b = d.bounds
    series = [_Series(s) for s in b.series_list]
    consts = {}

    def const(v):
        v = float(v)
        if v not in consts:
            consts[v] = len(series)
            series.append(_Series(None, v))
        return consts[v]

    s_cell, s_kind, s_ser = [], [], []
    for pt in b.points:
        s_cell.append(pt.j * d.nx + pt.i)
        s_kind.append(ab.QVAR if pt.kind == "QVAR" else ab.PLEVEL)
        s_ser.append(pt.series_index if pt.series is not None else const(pt.value))
    cblock = np.zeros(0)
    if d.culverts:
        kind_code = {"in": ab.CULV, "out": ab.CULV, "sense": ab.CSTATE, "state": ab.CSTATE}
        cells, kinds, cidx, cblock = cv.kernel_pack(d.culverts, d.grid, d.culvert_settings,
                                                    len(s_cell), points=list(s_cell), twice=True)
        s_cell += cells
        s_kind += [kind_code[k] for k in kinds]
        s_ser += cidx
    nx, ny = d.nx, d.ny
    ekind = np.zeros(2 * (nx + ny), np.uint32)
    eser = np.zeros(2 * (nx + ny), np.uint32)
    offs = {"N": 0, "S": nx, "W": 2 * nx, "E": 2 * nx + ny}
    for side, off in offs.items():
        k = b.edge_kind[side]
        for idx in np.nonzero(k)[0]:
            code = int(k[idx])
            if code == bc9.FREE:
                ekind[off + idx] = ab.FREE
            else:
                ekind[off + idx] = ab.LEVEL
                si = int(b.edge_series[side][idx])
                eser[off + idx] = si if si >= 0 else const(b.edge_level[side][idx])
    rain = 0
    if d.rain is not None:
        series.append(_Series(d.rain))
        rain = len(series)
    return series, (np.asarray(s_cell, np.uint32), np.asarray(s_kind, np.uint32),
                    np.asarray(s_ser, np.uint32)), ekind, eser, rain, cblock


def outflow_rounding(d, kind, t, real=np.float32):
    """The most, in m3, that a run of t seconds can book wrong at the grid's edge (outputs.manifest_warnings):
    on a GPU each step's flow through an open edge cell is rounded to 1e-4 m3/s (the kernels' A9_FIXQ). The
    CPU build sums it as it is, and a GPU in double precision books what is left over too (a9_book)."""
    if kind not in ("metal", "opencl") or real == np.float64:
        return 0.0
    v, k = d.valid, d.bounds.edge_kind
    return 0.5e-4 * t * sum(int(((np.asarray(k[s]) != 0) & e).sum())
                            for s, e in (("N", v[0]), ("S", v[-1]), ("W", v[:, 0]), ("E", v[:, -1])))


def _always_cells(d, s_cell, ekind):
    """(rows, cols) that must stay inside the window: point sources and level-edge cells."""
    nx, ny = d.nx, d.ny
    r = [int(c) // nx for c in s_cell]
    c = [int(c) % nx for c in s_cell]
    lev = ekind == ab.LEVEL
    for k in np.nonzero(lev)[0]:
        k = int(k)
        if k < nx:
            r.append(0), c.append(k)
        elif k < 2 * nx:
            r.append(ny - 1), c.append(k - nx)
        elif k < 2 * nx + ny:
            r.append(k - 2 * nx), c.append(0)
        else:
            r.append(k - 2 * nx - ny), c.append(nx - 1)
    return np.asarray(r, np.int64), np.asarray(c, np.int64)


class Engine:
    def __init__(self, deck, backend, log=None):
        self.d = d = deck
        self.bk = backend
        self.real = backend.real
        series, (s_cell, s_kind, s_ser), ekind, eser, rain, cblock = _kernel_tables(d)
        self.series = series
        self.n_src = len(s_cell)
        self.rain = rain
        bblock, bbits = (br.kernel_pack(d.bridges, d.bridge_settings) if d.bridges
                         else (np.zeros(0), []))
        if d.structures is not None and d.structures.faces:
            # weir / road / gate faces join the crest block (structure.py); a gate's opening is
            # one more kernel series
            def series_index(v):
                series.append(_Series(v) if hasattr(v, "sample") else _Series(None, v))
                return len(series) - 1
            zblock, zbits = stc.crest_pack(d.crest, d.structures, d.nx, series_index)
            self.n_slaw = len(d.structures.rows)
        else:
            zblock, zbits = (bl.kernel_pack(d.crest, d.nx) if d.crest else (np.zeros(0), []))
            self.n_slaw = 0
        self.loss = d.losses is not None and rain != 0
        self.level_rows = LevelRows(series, eser[ekind == ab.LEVEL],
                                    s_ser[s_kind == ab.PLEVEL], d.dt_max)
        lay = ab.layout(d.ny, d.nx, len(s_cell), len(series), self.real,
                        n_cblock=cblock.size + bblock.size + zblock.size + self.level_rows.size,
                        loss=self.loss,
                        ndep=d.depth_n is not None,
                        n_share=cv.share_words(cblock, len(d.culverts)))
        a = backend.allocate(lay)
        self.a = a
        cells = d.ny * d.nx
        a["z"][:cells] = d.z.ravel()
        a["nm"][:cells] = d.n.ravel()
        if self.loss:
            a["nm"][cells:2 * cells] = 1.0
        self.ndep = 0
        if d.depth_n is not None:                  # Boann 14.6.0: the curves after those (k_ndep)
            self.ndep = cells * (2 if self.loss else 1)
            a["nm"][self.ndep:self.ndep + 5 * cells] = roughness.kernel_grids(d.depth_n, cells)
        ok = d.valid.ravel().astype(np.uint8) * np.uint8(ab.OK_VALID)
        for c, k in zip(s_cell, s_kind):          # cells k_update runs point sources in
            if k == ab.CSTATE:
                continue
            ok[int(c)] |= ab.OK_QVAR if k in (ab.QVAR, ab.CULV) else ab.OK_LEVEL
        for c, bit in bbits:                       # bridge faces, on the cell west / north
            ok[int(c)] |= np.uint8(bit)
        for c, bit in zbits:                       # breakline faces, on the cell west / north
            ok[int(c)] |= np.uint8(bit)
        a["ok"][:cells] = ok
        a["h"][:cells] = d.h0.ravel()
        a["fac"][:] = 1.0
        a["tmax"][:] = -1.0
        a["arr"][:] = -1.0
        a["emax"][:] = -1.0e30 if self.real == np.float64 else -3.0e38
        if len(s_cell):
            a["s_cell"][:len(s_cell)] = s_cell
            a["s_kind"][:len(s_cell)] = s_kind
            a["s_ser"][:len(s_cell)] = s_ser
        a["ekind"][:] = ekind
        a["eser"][:] = eser
        self.n_culv = len(d.culverts)
        self.c_state, self.c_block = [], cblock
        if self.n_culv:
            base = 2 * len(series)
            a["ser_ab"][base:base + cblock.size] = cblock
            st0 = [int(round(cblock[k * cv.BLOCK + 13])) for k in range(self.n_culv)]
            sdh = a["sdh"]
            for s0 in st0:
                sdh[s0:s0 + cv.N_STATE] = 0.0
                sdh[s0 + 4] = sdh[s0 + 5] = -1.0e30 if self.real == np.float64 else -3.0e38
            self.c_state = st0
        self.n_bface = bblock.size // br.BLOCK
        self.bbase = 2 * len(series) + cblock.size
        if self.n_bface:
            a["ser_ab"][self.bbase:self.bbase + bblock.size] = bblock
        self.n_zface = (zblock.size - self.n_slaw * stc.SBLK) // bl.BLOCK
        self.zbase = self.bbase + bblock.size
        if self.n_zface:
            a["ser_ab"][self.zbase:self.zbase + zblock.size] = zblock
        # the breaklines the breach cuts, and where their crests are in ser_ab
        self.notch_faces = bl.notch_faces(d.crest, d.breach, d.nx, d.structures,
                                          d.breakline_warnings)
        if self.notch_faces is not None:
            self.notch_at = self.zbase + bl.crest_words(zblock, self.notch_faces, self.n_zface)
        self.lbase = self.zbase + zblock.size
        if self.level_rows.size:
            self.level_rows.pack(a["ser_ab"][self.lbase:self.lbase + self.level_rows.size])
        self.always = _always_cells(d, s_cell, ekind)
        # dry-tile skip (kernels_acc9.metal): the step counter starts at 2 so a never-wet tile's
        # stamp 0 is always old; tiles with a point source or a level edge run every step, and
        # DAMSAFETY_ACC9_SKIP=0 runs every tile (same result, slower)
        a["ust"][ab.U_NSTEP] = 2
        ntc = (d.nx >> ab.TSH) + 1
        if os.environ.get("DAMSAFETY_ACC9_SKIP", "1").strip() == "0":
            a["tile"][:ab.n_tiles(d.ny, d.nx)] = ab.TILE_ALWAYS
        else:
            ar, ac = self.always
            a["tile"][(ar >> ab.TSH) * ntc + (ac >> ab.TSH)] = ab.TILE_ALWAYS
        self.p = backend.params()
        p = self.p
        p.nx, p.ny = d.nx, d.ny
        p.n_src, p.n_series = len(s_cell), len(series)
        p.n_culv = self.n_culv
        p.shared_cells = cv.shared_cells(cblock, self.n_culv)      # backends.draw_plan
        p.n_bface, p.bbase = self.n_bface, self.bbase
        p.n_zface, p.zbase = self.n_zface, self.zbase
        p.fric2d = 1 if d.fric2d else 0
        p.rain = rain
        p.loss = 1 if self.loss else 0
        p.ndep = self.ndep
        p.lbase, p.lrow = self.lbase, self.level_rows.lrow
        p.dx, p.dt_max, p.alpha, p.g = d.dx, d.dt_max, d.alpha, G
        p.h_dry, p.h_vel, p.h_max, p.theta = H_DRY, H_VEL, H_MAX, d.theta
        p.arr_depth = d.arr_depth
        self.win = None              # (r0, r1, c0, c1), grows only

    def grid(self, name):
        n = self.d.ny * self.d.nx
        return self.bk.arrays[name][:n].reshape(self.d.ny, self.d.nx)

    def cut_crests(self, notch):
        """Lower the breaklines on the edges of the breach cells to the notch (m, per breach
        cell)."""
        low = self.notch_faces.lower(notch)
        if low.size:
            self.bk.arrays["ser_ab"][self.notch_at[low]] = self.notch_faces.z[low]

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert, as k_head left
        them (the last step's)."""
        sdh = self.bk.arrays["sdh"]
        return [tuple(float(v) for v in sdh[s0:s0 + cv.N_STATE]) for s0 in self.c_state]

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.bk.arrays["sdh"], self.c_state, self.c_block, self.n_culv)

    def set_rain_factor(self, f):
        """Each cell's share of the rain from now on (losses.py), the second grid of nm."""
        n = self.d.ny * self.d.nx
        self.bk.arrays["nm"][n:2 * n] = np.asarray(f, np.float64).ravel()

    def take_water(self, depth):
        """Take depth (m per cell, at most the cell's water) off the grid; returns what it took
        (the float32 grid's own difference, so the mass check stays exact)."""
        n = self.d.ny * self.d.nx
        h = self.bk.arrays["h"]
        old = np.array(h[:n], np.float64)
        new = np.maximum(old - np.asarray(depth, np.float64).ravel(), 0.0).astype(h.dtype)
        self.bk.arrays["h"][:n] = new
        return (old - new.astype(np.float64)).reshape(self.d.ny, self.d.nx)

    def add_water(self, depth):
        """Put depth (m per cell) on the grid (return flow); returns what it added (the float32
        grid's own difference, so the mass check stays exact)."""
        n = self.d.ny * self.d.nx
        h = self.bk.arrays["h"]
        old = np.array(h[:n], np.float64)
        add = np.where(self.d.valid.ravel(), np.maximum(np.asarray(depth, np.float64).ravel(),
                                                        0.0), 0.0)
        new = (old + add).astype(h.dtype)
        self.bk.arrays["h"][:n] = new
        return (new.astype(np.float64) - old).reshape(self.d.ny, self.d.nx)

    def faces(self):
        d = self.d
        ax = self.bk.arrays
        qx = ax["qx"][:d.ny * (d.nx + 1)].reshape(d.ny, d.nx + 1)
        qy = ax["qy"][:(d.ny + 1) * d.nx].reshape(d.ny + 1, d.nx)
        return qx, qy

    def set_window(self, margin):
        d = self.d
        if self.rain:
            self.win = (0, d.ny, 0, d.nx)
        else:
            h = self.grid("h")
            # cells outside the window are dry, so only the window is searched
            if self.win is None:
                wet = np.nonzero(h > H_DRY)
                off = (0, 0)
            else:
                r0, r1, c0, c1 = self.win
                wet = np.nonzero(h[r0:r1, c0:c1] > H_DRY)
                off = (r0, c0)
            rr = np.concatenate([wet[0] + off[0], self.always[0]])
            cc = np.concatenate([wet[1] + off[1], self.always[1]])
            if rr.size == 0:
                if self.win is None:
                    return False
                rr = np.asarray([self.win[0]])
                cc = np.asarray([self.win[2]])
            r0 = max(int(rr.min()) - margin, 0)
            r1 = min(int(rr.max()) + 1 + margin, d.ny)
            c0 = max(int(cc.min()) - margin, 0)
            c1 = min(int(cc.max()) + 1 + margin, d.nx)
            if self.win is not None:
                o = self.win
                r0, r1, c0, c1 = min(r0, o[0]), max(r1, o[1]), min(c0, o[2]), max(c1, o[3])
            self.win = (r0, r1, c0, c1)
        r0, r1, c0, c1 = self.win
        self.p.r0, self.p.c0, self.p.wr, self.p.wc = r0, c0, r1 - r0, c1 - c0
        return True

    def observe0(self):
        """The t = 0 sample over the whole grid: maxima, arrival, the first step's wave speed."""
        p = self.p
        p.r0, p.c0, p.wr, p.wc = 0, 0, self.d.ny, self.d.nx
        p.mode = 1
        p.t_base = 0.0
        self.bk.run_batch(p, 1)
        p.mode = 0

    def set_series(self, t0, t1):
        ab_ = self.bk.arrays["ser_ab"]
        for k, s in enumerate(self.series):
            ab_[2 * k], ab_[2 * k + 1] = s.line(t0, t1)
        if self.level_rows.size:
            self.level_rows.fill(ab_[self.lbase:self.lbase + self.level_rows.size], t0, t1)

    def look_outside(self, span):
        """Before a batch of span seconds: where a level edge's level stands higher at its start, or
        rises more in a longest step, than the last step's end could see, the next step counts the
        wave speed of the water outside (17.0.2; kernels_acc9.metal a9_outside, Params.mode 3). So
        does the run's first."""
        k = self.level_rows.edges
        if not k.size:
            return
        ab_ = np.asarray(self.bk.arrays["ser_ab"][:2 * len(self.series)], np.float64)
        a, b = ab_[2 * k], ab_[2 * k + 1]
        top = np.maximum(a, a + b * min(self.d.dt_max, span))
        seen, self.level_seen = getattr(self, "level_seen", None), a + b * span
        if seen is None or np.any(top > seen + 1e-6 * np.maximum(1.0, np.abs(seen))):
            self.p.mode = 3
            try:
                self.bk.run_batch(self.p, 1)
            finally:
                self.p.mode = 0

    def run_steps(self, t0, nsteps, due=None, sample=None):
        """nsteps steps of the batch from t0. due(): the time of the next product sample (tracker.py),
        and sample(t) takes it. The steps then run in as many launches as it takes to stop at the
        first step end at or after each: the kernels' soft stop, and their state goes on as it is, so
        every step, and every total of the batch, is the one without samples. A launch is as long as
        the held step says, so a GPU gets about one a sample."""
        p = self.p
        if due is None:
            self.bk.run_batch(p, nsteps)
            return
        soft, t, done = p.t_soft, 0.0, 0
        try:
            while True:
                st = self.bk.arrays["st"]
                k = nsteps - done
                halt = self.real(due() - t0)
                if float(halt) < due() - t0:            # float32: at the sample's time or past it
                    halt = np.nextafter(halt, self.real(np.inf))
                p.t_soft = min(soft, float(halt))
                step = self.held_step()
                if step > 0.0:
                    rest = float(st[ab.S_PART])         # of a full step an event has split
                    n = math.ceil((p.t_soft - t - rest) / step - 1.0e-3) + (rest > 0.0)
                    k = min(k, max(n, 1))
                self.bk.run_batch(p, k)
                st = self.bk.arrays["st"]
                was, t, done = done, float(st[ab.S_T]), int(round(float(st[ab.S_STEPS])))
                if done >= nsteps or float(st[ab.S_LAST]) != 0.0 or t >= min(soft, p.t_end) or (
                        done == was and t < p.t_soft):
                    return
                if t >= p.t_soft:
                    sample(t0 + t)
                    self.bk.arrays["st"][ab.S_DONE] = 0.0
        finally:
            p.t_soft = soft

    def held_step(self):
        """The full step the run holds, or would choose now; 0 with no water moving."""
        d, st = self.d, self.bk.arrays["st"]
        smax = float(st[ab.S_SMAX])
        return float(st[ab.S_HOLD]) or (min(d.dt_max, d.alpha * d.dx / smax) if smax > 0.0 else 0.0)

    def batch(self, t0, t_end, t_soft, nsteps, due=None, sample=None):
        """Steps from t0 until t_end (landing on it) or until a step would start at or after
        t_soft, at most nsteps. Returns (time reached, landed on t_end, batch totals). due, sample:
        run_steps."""
        p = self.p
        st = self.bk.arrays["st"]
        keep = {i: st[i] for i in ab.S_KEEP}
        st[:] = 0.0
        for i, v in keep.items():
            st[i] = v
        p.t_base = t0
        p.t_end = t_end - t0
        p.t_soft = (t_soft - t0) if t_soft < t_end else (t_end - t0) * 2.0 + 1.0
        self.set_series(t0, t_end)
        self.look_outside(t_end - t0)
        self.run_steps(t0, nsteps, due, sample)
        st = self.bk.arrays["st"]
        tr = float(st[ab.S_T])
        steps = int(round(float(st[ab.S_STEPS])))
        landed = steps > 0 and float(st[ab.S_LAST]) != 0.0
        # the kernels count the time to the event down on their own; in float32 a sliver of it can be
        # left when the clock is there, and the loop would then pass the event by (a snapshot or a bed
        # update lost). The same tolerance as the loop's
        landed = landed or t_end <= t0 + tr + 1e-9 * max(1.0, t0 + tr)
        tot = {k: float(st[i]) for k, i in (("vin", ab.S_VIN), ("vout", ab.S_VOUT),
                                            ("clip", ab.S_CLIP), ("rain", ab.S_RAIN),
                                            ("mindt", ab.S_MINDT), ("lastdt", ab.S_LASTDT),
                                            ("qin", ab.S_QIN), ("qout", ab.S_QOUT))}
        tot["steps"] = steps
        return (t_end if landed else t0 + tr), landed, tot


def _wd_name(root, k):
    return "{}-{:04d}.wd".format(root, k)


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", precision=None):
    """Run a deck with the Boann 9 ACC engine; returns the stats dict."""
    def say(msg):
        if log:
            log(msg)
    d = Deck(par_path)
    dio.enforce_si(d.par, d.wd)                          # SI gate: not CLI-only (L1)
    fvdeck.refuse_padaptive(d, "ACC")                    # DG2-only; ACC keeps the word verbatim
    for n in d.notes:
        say(n)
    for n in roughness.note_lines(d):
        say(n)
    try:
        prec = pr.wanted(precision, d.par)
    except ValueError as e:
        raise EngineError(str(e))
    bk = ab.make(backend, log=say, prec=prec)
    try:
        return _run(d, bk, progress, cancel, say)
    except ab.be.AutoGPUError as e:
        say("Intel Arc not used ({}); the CPU build runs instead.".format(e))
    finally:
        bk.close()
    return run_par(par_path, progress, cancel, log, "cpu", precision)


def _run(d, bk, progress, cancel, say):
    t_wall = time.time()
    eng = Engine(d, bk, log=say)
    os.makedirs(d.dirroot, exist_ok=True)
    root = os.path.join(d.dirroot, d.resroot)
    say("{} {} on {}: {} x {} cells of {:g} m, sim {:g} s, cfl {:g}, theta {:g}, {} friction".format(
        NAME, VERSION, bk.device, d.ny, d.nx, d.dx, d.sim_time, d.alpha, d.theta,
        "2-D" if d.fric2d else "1-D"))
    dx2 = d.dx * d.dx
    nvalid = int(d.valid.sum())

    def h_now():
        return np.asarray(eng.grid("h"), np.float64)

    def volume():
        return float(np.sum(h_now(), dtype=np.float64)) * dx2

    dn = d.depth_n

    # events a step lands on
    snaps = d.snapshot_times()
    ev = dict(series=bc9.event_times(d.bounds, d.rain), snaps=snaps,
              openings=stc.opening_times(d.structures), gates=stc.sudden_times(d.structures),
              bed=d.breach.update_times(d.sim_time) if d.breach is not None else ())
    lo = d.losses
    if lo is not None:
        ev["losses"] = lo.times(d.sim_time)       # the factors change only at these times
        say("losses: {} (factors every {:g} s{}{}{})".format(
            lo.method, lo.lossint, "; run-on" if lo.runon else "",
            "; frozen " + lo.frozen if lo.frozen else "", "; snowmelt" if lo.melt is not None
            else "") + ("; return flow" if lo.returns else ""))
    events, on = event_clock(ev, d.sim_time)
    bed_times, gate_times = set(on["bed"]), set(on["gates"])
    snap_k = {t: k + 1 for k, t in enumerate(on["snaps"])}
    pool = bc9.PoolLog(d.breach.pool_mask, d.dx) if (d.breach is not None and
                                                    d.breach.pool_mask.any()) else None

    # the bed now, for the product samples: the host's own copy, as looking the grid up on a GPU
    # with its own memory would send it back up before the next batch
    bed = np.array(d.z, np.float64) if d.breach is not None else None

    def apply_bed(t):
        z = eng.grid("z")
        zz = np.array(z, np.float64)
        if d.breach.waiting():                   # 14.13.0 level trigger
            wr, wc = d.breach.watch_rows, d.breach.watch_cols
            d.breach.check(t, h_now()[wr, wc], zz[wr, wc])
        if eng.notch_faces is not None and not d.breach.waiting():
            eng.cut_crests(d.breach.notch(t))
        n = d.breach.apply(zz, t)
        if n:
            z[...] = zz
            r, c = d.breach.rows, d.breach.cols
            bed[r, c] = z[r, c]                  # as the engine holds it (float32 on a GPU)
        if pool is not None:
            qx, qy = eng.faces()
            pool.record(t, h_now(), np.asarray(qx, np.float64), np.asarray(qy, np.float64))

    if d.breach is not None and 0.0 in bed_times:
        apply_bed(0.0)
    eng.observe0()
    # the restart file is read, or refused, before a result is opened
    ck = restart.for_run(d.par_path, root, "acc9", (d.ny, d.nx), eng.real,
                         breach=d.breach is not None)
    resumed = ck.load() if ck is not None else None
    trk = tracker.for_run(d.par_path, d.ny, d.nx, d.xll, d.yll, d.dx, d.z, d.valid, d.sim_time,
                          d.saveint, restart.frame_sums(resumed[4]) if resumed else ())

    def track(t):
        vel, _faces = trk.needs(t)
        qx, qy = eng.faces()
        u = v = None
        if vel:
            hh = h_now()
            eta = np.where(d.valid, hh + (d.z if bed is None else bed), np.nan)
            # the host's n, as looking the grid up on a GPU would send it back up; one that changes
            # with depth is the kernels' own
            nn = d.n if d.depth_n is None else np.asarray(eng.grid("nm"), np.float64)
            u, v = tracker.cell_velocity(qx, qy, hh, surface=(eta, nn, d.dx, hh))
        trk.sample(t, eng.grid("h"), u, v, faces=(qx, qy), z=bed)

    # the batch halts for each product sample due on its way (run_steps)
    halts = dict(due=lambda: trk.next_t, sample=track) if trk is not None else {}
    if snaps.size and not d.depthoff:
        dio._write_asc(_wd_name(root, 0), np.where(d.valid, h_now(), NODATA), d.xll, d.yll, d.dx)
    v_start = volume()
    tot = dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0, steps=0, rain_gross=0.0, loss=0.0,
               melt=0.0, runon=0.0, ret=0.0)
    loss_plan = dict(t_next=0.0, sumf=float(nvalid))
    mass_rows = []
    gauge_rows = []
    culvert_rows = []
    struct_rows = []
    struct_on = d.structures is not None and bool(d.structures.rows)
    last_row = dict(t=0.0, v=v_start, vin=0.0, vout=0.0, rain=0.0, mindt=None)
    mindt_int = [math.inf]

    def write_row(t, qin, qout, lastdt):
        v = volume()
        dvin = tot["vin"] - last_row["vin"]
        dvout = tot["vout"] - last_row["vout"]
        drain = tot["rain"] - last_row["rain"]
        drunon = (tot["runon"] - tot.get("ret", 0.0)) - last_row.get("runon", 0.0)
        verr = (v - last_row["v"]) - (dvin + drain) + dvout + drunon
        wet = float(np.count_nonzero(h_now() > H_DRY)) * dx2
        mass_rows.append((t, lastdt, mindt_int[0] if math.isfinite(mindt_int[0]) else lastdt,
                          tot["steps"], wet, v, qin, 0.0, qout, 0.0, verr, tot["rain"]))
        if d.gauges:
            qx, qy = eng.faces()
            qx = np.asarray(qx, np.float64)
            qy = np.asarray(qy, np.float64)
            gauge_rows.append([t] + [g.discharge(qx, qy, d.dx) for g in d.gauges])
        if d.culverts:
            culvert_rows.append([t] + [v for c in eng.culvert_state() for v in c[:3]])
        if struct_on:
            qx, qy = eng.faces()
            struct_rows.append([t, stc.face_flows(d.structures, np.asarray(qx, np.float64),
                                                  np.asarray(qy, np.float64), d.dx),
                                [c[0] for c in eng.culvert_state()] if d.culverts else []])
        last_row.update(t=t, v=v, vin=tot["vin"], vout=tot["vout"], rain=tot["rain"],
                        runon=tot["runon"] - tot.get("ret", 0.0))
        mindt_int[0] = math.inf

    t = 0.0
    next_mass = d.massint if d.massint > 0 else math.inf
    ei = 0
    qin = qout = lastdt = 0.0

    def loss_end():
        """The loss interval just ended: run-on soaks in, the dry soil recovers."""
        if not lo.t1 > lo.t0:
            return
        if lo.runon:
            cap = lo.runon_capacity(h_now())
            if cap is not None:
                took = lo.book_runon(eng.take_water(cap)) * dx2
                tot["runon"] += took
                tot["loss"] += took
        back = lo.release()
        if back is not None:
            tot["ret"] = tot.get("ret", 0.0) + lo.book_return(eng.add_water(back)) * dx2
        lo.end_interval(h_now() if lo.wants_depth() else None)

    # what the outflow's booking can be off by: up to the restart file's time on the backend that
    # wrote it, which may be another one, and from there on this one
    edge = [0.0, 0.0]                           # m3 booked so far, and the time it goes on from

    def edge_rounding(t):
        return edge[0] + outflow_rounding(d, bk.kind, t - edge[1], bk.real)

    def checkpoint(t):
        n_wd = 0 if d.depthoff or not snaps.size else 1 + sum(k <= t for k in snap_k)
        ck.save(t, bk.arrays, {
            "snap_k": n_wd,
            "win": eng.win, "next_mass": next_mass, "qin": qin, "qout": qout, "lastdt": lastdt,
            "v_start": v_start, "tot": tot, "edge_rounding": edge_rounding(t), "mass_rows": mass_rows, "gauge_rows": gauge_rows,
            "culvert_rows": culvert_rows, "struct_rows": struct_rows,
            "last_row": last_row, "mindt_int": mindt_int[0],
            "losses": {"state": lo.state(), "plan": loss_plan} if lo is not None else None},
            tracker=trk)

    try:        # M3: abort the tracker's NetCDF if the first sample, the resume or the loop fails
        if resumed:
            t, saved, rs, _logs, tstate = resumed
            restart.restore_arrays(bk.arrays, saved)
            eng.win = tuple(rs["win"]) if rs["win"] is not None else None
            next_mass, qin, qout, lastdt = rs["next_mass"], rs["qin"], rs["qout"], rs["lastdt"]
            v_start = rs["v_start"]
            tot.update(rs["tot"])
            edge[:] = rs["edge_rounding"], t
            if lo is not None and rs.get("losses"):
                # the interval's factors as they were, so the resumed run is the uninterrupted one
                lo.restore(rs["losses"]["state"])
                loss_plan.update(rs["losses"]["plan"])
                if eng.loss:
                    eng.set_rain_factor(lo.factor)
            mass_rows[:] = [tuple(r) for r in rs["mass_rows"]]
            gauge_rows[:] = [list(r) for r in rs["gauge_rows"]]
            culvert_rows[:] = rs["culvert_rows"]
            struct_rows[:] = rs["struct_rows"]
            last_row.update(rs["last_row"])
            mindt_int[0] = rs["mindt_int"]
            if trk is not None and not trk.restore(tstate, t):
                track(t)
            say("resumed from {} at t = {:.1f} s".format(ck.resume_path, t))
        elif trk is not None:
            track(0.0)
        while t < d.sim_time - 1e-9 * d.sim_time:
            if cancel is not None and cancel():
                raise Cancelled("cancelled")
            while ei < len(events) and events[ei] <= t + 1e-9 * max(1.0, t):
                ei += 1
            t_end = float(events[ei]) if ei < len(events) else d.sim_time
            if lo is not None and t >= loss_plan["t_next"] - 1e-9 * max(1.0, t):
                loss_end()
                # a new loss interval (or a resumed run): each cell's share of its rain
                t_next = min(lo.next_time(t), d.sim_time)
                f = lo.plan(t, t_next)
                if eng.loss:
                    eng.set_rain_factor(f)
                loss_plan.update(t_next=t_next, sumf=float(np.sum(f[d.valid], dtype=np.float64)))
            # a front moves at most one cell a step, so a window grown by the batch's step count
            # (+2) holds every cell the batch can wet; the batch's steps are capped to that count
            # steps to the batch's end or the next mass row, whichever is first (a step past either
            # is a wasted launch on a GPU); a short guess only costs another batch
            stop = min(t_end, next_mass) if next_mass > t else t_end
            step = eng.held_step()
            est = (stop - t) / step if step > 0.0 else 1.0
            nst = int(min(BATCH_STEPS, math.ceil(est) + 2))
            if not eng.set_window(nst + 2):
                # nothing wet and nothing that can wet: jump to the next event
                t_new, landed, bt = t_end, True, dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0,
                                                      steps=0, mindt=0.0, lastdt=0.0, qin=0.0,
                                                      qout=0.0)
            else:
                t_new, landed, bt = eng.batch(t, t_end, next_mass, nst, **halts)
            for k in ("vin", "vout", "clip"):
                tot[k] += bt[k]
            if lo is not None and eng.loss:
                # the kernels added bt["rain"] (m) x each cell's factor: net = depth x sum of factors
                _g, _n, mel = lo.commit(bt["rain"])
                tot["rain"] += bt["rain"] * dx2 * loss_plan["sumf"]
                tot["rain_gross"] += bt["rain"] * dx2 * lo.sumw
                tot["loss"] += bt["rain"] * dx2 * (lo.sumw - loss_plan["sumf"])
                tot["melt"] += mel * dx2
            else:
                tot["rain"] += bt["rain"] * dx2 * nvalid
            tot["steps"] += bt["steps"]
            if bt["steps"]:
                mindt_int[0] = min(mindt_int[0], bt["mindt"])
                lastdt, qin, qout = bt["lastdt"], bt["qin"], bt["qout"]
            t = t_new
            if landed:
                if t in gate_times and float(bk.arrays["st"][ab.S_PART]) > 0.0:
                    # a gate opens or shuts at once: the full step ends here, and the faces are
                    # updated anew, or water would pass a shut gate for the rest of it
                    bk.arrays["st"][ab.S_PART] = 0.0
                    bk.arrays["ust"][ab.U_NSTEP] += 1
                if d.breach is not None and t in bed_times:
                    apply_bed(t)
                if t in snap_k and not d.depthoff:
                    dio._write_asc(_wd_name(root, snap_k[t]), np.where(d.valid, h_now(), NODATA),
                                   d.xll, d.yll, d.dx)
            while t >= next_mass - 1e-9 * max(1.0, next_mass):
                write_row(t, qin, qout, lastdt)
                next_mass += d.massint
            if trk is not None and trk.due(t):
                track(t)
            if ck is not None and ck.interval > 0 and ck.due(t) and t < d.sim_time - 1e-9 * d.sim_time:
                checkpoint(t)
            if progress:
                progress(t, d.sim_time)
    except BaseException:
        # any failure or a cancel: the NetCDF frame file is not a finished product, so drop
        # its handle and remove it (kept only once a restart file counts its frames).
        if trk is not None:
            trk.abort()
        raise
    if lo is not None:
        loss_end()
    # results
    hmax = np.asarray(eng.grid("hmax"), np.float64)
    vmax = np.asarray(eng.grid("vmax"), np.float64)
    dvmax = np.asarray(eng.grid("dvmax"), np.float64)
    tmax = np.asarray(eng.grid("tmax"), np.float64)
    arr = np.asarray(eng.grid("arr"), np.float64)
    emax = np.asarray(eng.grid("emax"), np.float64)
    ok = d.valid
    wet_ever = ok & (tmax >= 0.0) & (hmax > H_DRY)     # spec: NODATA if never wet (h > H_DRY)
    out = {
        ".max": (np.where(ok, hmax, NODATA), "%.3f"),
        ".maxVc": (np.where(ok, vmax, NODATA), "%.3f"),
        ".maxDV": (np.where(ok, dvmax, NODATA), "%.3f"),
        ".inittm": (np.where(ok & (arr >= 0.0), arr / 3600.0, NODATA), "%.4f"),
        ".maxtm": (np.where(wet_ever, tmax / 3600.0, NODATA), "%.4f"),
        ".mxe": (np.where(ok & (emax > -1.0e29), emax, NODATA), "%.3f"),
    }
    for ext, (a, fmt) in out.items():
        dio._write_asc(root + ext, a, d.xll, d.yll, d.dx, fmt=fmt)
    with open(root + ".mass", "w", encoding="utf-8") as f:
        f.write(MASS_HEADER + "\n")
        for r in mass_rows:
            f.write("{:<12.3f} {:<10.4f} {:<10.4f} {:<12d} {:<12.1f} {:<11.3f} {:<11.4f} "
                    "{:<10.4f} {:<13.4f} {:<14.6f} {:<12.4f} {:<12.4f}\n".format(*r))
    if d.gauges:
        with open(root + ".discharge", "w", encoding="utf-8") as f:
            f.write("Time  " + "  ".join("gauge{}".format(k + 1)
                                         for k in range(len(d.gauges))) + "\n")
            for r in gauge_rows:
                f.write("{:.3f} ".format(r[0]) + " ".join("{:.4f}".format(v) for v in r[1:])
                        + "\n")
    culverts_out = []
    if d.culverts:
        names = [lk.c.name for lk in d.culverts]
        with open(root + ".culvert", "w", encoding="utf-8") as f:
            f.write("Time " + " ".join("{0}_Q {0}_eta_in {0}_eta_out".format(n) for n in names)
                    + "\n")
            for r in culvert_rows:
                f.write("{:.3f} ".format(r[0]) + " ".join("{:.4f}".format(v) for v in r[1:])
                        + "\n")
        culverts_out = cv.summary(d.culverts, eng.culvert_state(), say, eng.culvert_cuts())
    if d.breach is not None:
        d.breach.write_bed(root + ".bed", np.asarray(eng.grid("z"), np.float64))
        if pool is not None:
            pool.write(root + ".pool")
    v_end = volume()
    stats = {
        "engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
        "precision": pr.name(bk.real),
        "cells": d.ny * d.nx, "steps": tot["steps"], "sim_time_s": d.sim_time,
        "wall_s": round(time.time() - t_wall, 3), "cfl": d.alpha, "theta": d.theta,
        "initial_volume_m3": v_start, "final_volume_m3": v_end, "injected_m3": tot["vin"] + tot["rain"],   # point inflow + rain, as the FV family reports it
        "inflow_m3": tot["vin"],
        "outflow_m3": tot["vout"], "rain_m3": tot["rain"], "clipped_m3": tot["clip"],
        "mass_error_m3": v_end - v_start - (tot["vin"] + tot["rain"]) + tot["vout"]
        + tot["runon"] - tot.get("ret", 0.0),
        "outflow_rounding_m3": edge_rounding(d.sim_time),
        "window": list(eng.win) if eng.win else None,
    }
    if lo is not None:
        dio._write_asc(root + ".infil", np.where(d.valid, lo.lost, NODATA), d.xll, d.yll, d.dx,
                       fmt="%.4f")
        stats["rain_gross_m3"] = tot["rain_gross"]
        stats["loss_m3"] = tot["loss"]
        if lo.runon:
            stats["runon_m3"] = tot["runon"]
        if lo.returns:
            stats["return_m3"] = tot.get("ret", 0.0)
            stats["soil_store_m3"] = float(lo.stored()[d.valid].sum()) * dx2
        if lo.melt is not None:
            stats["melt_m3"] = tot["melt"]
            if lo.has_swe():
                dio._write_asc(root + ".swe", np.where(d.valid, lo.swe, NODATA), d.xll, d.yll,
                               d.dx, fmt="%.4f")
        stats["losses"] = lo.summary()
    if d.ice is not None:
        stats["ice"] = d.ice.summary(d.dx, d.valid)
    if dn is not None:
        stats["depth_n"] = dn.summary(d.dx)
    if culverts_out:
        stats["culverts"] = culverts_out
        stats.update(cv.cut_warnings(culverts_out))       # run.json
    if d.bridges:
        stats["bridges"] = br.summary(d.bridges, d.bridge_settings, say)
    if struct_on:
        stc.write_series(root, d.structures, struct_rows, [lk.c.name for lk in d.culverts])
        peaks = [max([abs(r[1][k]) for r in struct_rows] or [0.0])
                 for k in range(len(d.structures.rows))]
        stats["structures"] = stc.summary(d.structures, peaks, say)
        if d.structures.warnings:
            stats["structure_warnings"] = list(d.structures.warnings)     # run.json
    bw = list(getattr(d, "breakline_warnings", None) or [])
    if d.crest or bw:
        stats["breaklines"] = bl.summary(d.crest, d.z, d.nx, d.dx)
        say("Breaklines: {faces} faces ({length_m} m), crest {rise_m_mean} m above the cells on "
            "average, {rise_m_max} m at most.".format(**stats["breaklines"]))
        if eng.notch_faces is not None:
            stats["breaklines"]["breach"] = eng.notch_faces.stats()
            say(eng.notch_faces.line())
        if bw:
            stats["breaklines"]["warnings"] = bw          # outputs.manifest_warnings: run.json
    if d.breach is not None and d.breach.trigger is not None:     # 14.13.0
        stats["breach_trigger"] = d.breach.stats()
        tt = stats["breach_trigger"]["triggered_at_s"]
        say("breach trigger: " + ("started the breach at {:g} s".format(tt) if tt is not None
            else "never met; the breach was not cut"))
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    if ck is not None:
        stats.update(ck.stats())
    if trk is not None:
        stats.update(trk.finish(root))
    say("finished: {} steps in {:.1f} s; volume error {:.3g} m3 (clamped {:.3g} m3)".format(
        tot["steps"], stats["wall_s"], stats["mass_error_m3"], tot["clip"]))
    return stats
