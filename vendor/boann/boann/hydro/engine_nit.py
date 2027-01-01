"""Boann NIT: sub-grid local inertial (Boann 9.0.0; replaces the sub-grid local-inertial solver of
Boann 3.79-8.x, whose Runner engine word "gpu-subli" now runs this).

The local-inertial scheme run on a COARSE grid whose cells each keep their r x r fine (LiDAR) pixels
as a volume table and whose faces keep their r sub-edge sills: Nithila Devi & Kuiry (2024) [N24] as
frozen in Segais (clean-room), with the compound face conveyance of van Ormondt et al. (2025) [vO25]
and the hidden-barrier scan and channel sinuosity of SegaisGrid. Written from the Boann 9.0 clean-
engine spec (signed 2026-12-04); see nit_ref.py (the float64 reference step), kernels_nit.metal (the
kernels: float64 on the CPU, float32 on the Apple GPU) and nit_terrain.py.

It reads an ordinary Runner deck unchanged: the deck DEM is the FINE grid and "subgrid <r>" in the
.par sets the coarsening factor (default 4). Every result raster is written at the deck's own (fine)
cell size, so the Runner, Hazard and Screening read them as from any other engine:
  .max     max(eta_max - z_fine, 0) per fine pixel (eta_max: the coarse cell's highest wet level)
  .mxe     eta_max where that pixel was wet
  .inittm  per fine pixel: first time eta - z_pixel > inittm_depth (hours)
  .maxVc   the coarse cell's peak speed; .maxtm its time of peak depth (hours)
  .maxDV   min(coarse peak h x speed, fine peak depth x the cell's peak speed)
  -NNNN.wd max(eta - z_fine, 0) at each saveint
The coarse grids (spec "Outputs": eta - zbed) are in the run's stats (coarse_* keys) and, with
"nitcoarse" in the .par, written as <resroot>.coarse.max / .coarse.inittm.

Deck words read: DEMfile, fpfric, manningfile, startfile, bcifile, bdyfile, rainfall, gaugefile,
sim_time, initial_tstep, cfl, massint, saveint, inittm_depth, dirroot, resroot, subgrid,
facerule slope|subedge, nitcrests 0|1, nitcrestheight <m>, nitsinuosity 0|1 (default 0, see
SINUOSITY_DEFAULT), nitcoarse, nittheta <T> (10.5.0, default 0 = off), nitslopegate <lo> <hi>
(10.5.0, default off), nitconvtable <L> (13.1.0, default 0 = off: L-level conveyance ladder per
face instead of summing the r sub-edges, worth it at r >= 8), nitconvpad <m> (13.1.0, default 10:
how far above a face's highest sill its ladder reaches before it extrapolates),
nitfloor 0|1 (13.2.0, default 0: the slope rule's depth floor for thin rain sheets),
nitsubn 0|1 (14.2.0, default 0: each sub-edge conveys at its own fine Manning n, the face's
representative roughness; turns the ladders on), nitdownscale bilinear|costgrow|nearest|off
(14.2.0, default off; bare = bilinear: also write the peak surface laid over the fine terrain as
<resroot>.ds.max / .ds.mxe, downscale.py) and nitdsgrow <cells> (14.2.0, default 1: how far
costgrow reaches past the wet cells).
Refused: breachfile (the tables are built from the bed at the start; spec "Breach file").
Ignored with a note: upwind (spec decision 5: no flux weighting in NIT), sourcecfl (NIT always
counts the step's inflow as available water), theta, advection.

Spec gaps decided here (reported to the spec owner; see also nit_ref.py):
  * Point inflow volume is q x the DECK cell size x dt: the Runner writes each inflow cell's share
    as q per deck (fine) cell width, so the hydrograph's volume enters unchanged.
  * A coarse cell's Manning n is the mean of its valid fine pixels' n (then x sinuosity^1.5).
  * A start-depth grid (fine) is placed as volume: V0 = a_f x the sum of its fine depths per cell.
  * The fine grid is padded to a whole number of coarse cells with walls (no storage); the south
    and east edges take their sills from the deck's last real row / column, and are walls past its ends.
  * Rain falls on a coarse cell's valid pixels only: padding and no-data take none.
"""
import math
import os
import time

import numpy as np

from . import deckio as dio
from . import precision as pr
from . import deckwords
from . import nit_tables as ntab
from . import nit_ref as nref
from . import nit_terrain as nterr
from . import nit_backend as nb
from . import downscale as dsc
from . import backends as be
from . import autocrest as atc
from . import bc9
from . import culvert as cv
from . import losses
from . import bridge as br
from . import structure as stc
from . import breakline as bl_mod
from . import restart
from . import roughness
from . import fvdeck
from . import tracker

NAME = "Boann NIT, sub-grid local inertial (coarse local inertial with LiDAR sub-cells)"
VERSION = "3.7.2"   # 3.7.2 (Boann 17.0.7): the speeds shown no longer spike where water thins quickly, as ACC 14.8.2; 3.7.1 (Boann 17.0.2): the step counts the water outside a level edge (HFIX, HVAR) that stands well over its cell, as at first on dry ground; 3.7.0 (Boann 17.0.0): rain and mean bed over the pixels that hold ground, open edges end where the DEM ends, links that share a cell are held to the water it has; 3.6.0 (Boann 14.6.0): ice cover on the fine grids (ice.py), off by default; 3.5.0 (Boann 14.3.0): face structures (weirs, roads, gates on coarse faces; pumps; structure.py); 3.4.0 (Boann 14.2.0): opt-in per-sub-edge roughness (nitsubn) and fine-terrain downscaled peak outputs (nitdownscale); 3.3.0 (Boann 13.3.0): run-on infiltration, frozen ground, snowmelt, soil recovery, return flow (losses.py; off by default); 3.2.0 (Boann 13.2.0): nitfloor; 3.1.0 (Boann 13.1.0): opt-in conveyance ladders (nitconvtable); 3.0.0 (Boann 13.0.0): friction on the new discharge, clamp after the rain; 2.1.0 (Boann 11.2.0): rainfall losses (losses.py; off by default) and the .mass rain column as a running total; 2.0.0 (Boann 11.0.0): bridge cap on the upstream energy level; 1.2.0 (Boann 10.11.0): bridges (bridgefile); 1.1.0 (Boann 10.7.0): culverts
DEFAULT_R = 4
MAX_R = 16
DEFAULT_CONV_LEVELS = 32   # "nitconvtable" with no number
MAX_CONV_LEVELS = 256
BATCH_STEPS = 256
# Channel sinuosity friction (n x sinuosity^1.5) is OFF unless the deck says "nitsinuosity 1".
# Spec gap, chose off because on Lake Delhi 2010 (30 m deck, r = 4, n 0.06, the SGC-retirement
# gate) it raised the 8 high-water marks by 0.45 ft (mean error +1.84 ft with it, +1.39 ft
# without; old SGC +1.20 ft): the fine pixels of a 4 x 4 cell already carry the meander, so the
# n boost counts it twice on a broad valley. Segais tuned it on narrow ravines at 30-90 m.
SINUOSITY_DEFAULT = False
NODATA = dio.NODATA
EngineError = dio.EngineError
Cancelled = dio.Cancelled
H_DRY = nref.H_DRY

KIND = {"CLOSED": nref.CLOSED, "FREE": nref.FREE, "HFIX": nref.HFIX, "HVAR": nref.HVAR}
# how a .bci comment starts: '#' in the other solvers too, the others were passed over here up to 16.1.0
COMMENT = ("#", ";", "//", "!", "*")


def _flag(par, key, default):
    v = par.get(key)
    if v is None:
        return default
    if v is True:
        return True
    return not dio.word_off(v)              # 0.0 is off too, as a TOML case's 0 was written


def check_bci(path, series):
    """Refuse, naming file and line, every line of a .bci file that NIT would not run, as the other
    solvers do (bc9.load_boundaries): the readers leave such a line out, and a QFIX, a misspelt kind
    or an HFIX without its level ran as if no boundary stood there. Words past a line's value are
    not read; the notes returned say so, unless they are a comment."""
    notes = []
    for n, p in dio.bci_lines(path):
        if p[0].startswith(COMMENT):
            continue
        where = "{} line {}".format(path, n)
        side = p[0].upper()
        if side not in ("N", "S", "E", "W", "P"):
            raise EngineError("{}: '{}' is not an edge (N, S, E, W) or point (P) line; start a "
                              "comment with '#'".format(where, " ".join(p)))
        point = side == "P"
        if len(p) < 4:
            raise EngineError("{}: {}".format(where, "a point line is 'P <x> <y> <kind> <value>'"
                                              if point else
                                              "an edge line is '<side> <from> <to> <kind> [value]'"))
        try:
            a, b = float(p[1]), float(p[2])
        except ValueError:
            a = b = math.nan
        if math.isnan(a) or math.isnan(b):
            raise EngineError("{}: '{} {}' is not two numbers".format(where, p[1], p[2]))
        used = 4 if p[3].upper() in ("FREE", "CLOSED") else 5
        try:
            kind, _value, _name = bc9._kind_and_value(series, where, p[:used], 3)
        except bc9.DeckError as e:
            raise EngineError(str(e))
        if point and kind in ("FREE", "CLOSED"):
            raise EngineError("{}: {} is an edge kind, not a point kind".format(where, kind))
        if not point and kind == "QVAR":
            raise EngineError("{}: a QVAR edge is not supported; use P point lines".format(where))
        if len(p) > used and not p[used].startswith(COMMENT):
            notes.append("{}: '{}' is not read: NIT takes nothing after '{}'.".format(
                where, " ".join(p[used:]), " ".join(p[:used])))
    return notes


class Deck:
    """Everything a NIT run needs, read from a .par deck (paths relative to its folder)."""

    def __init__(self, par_path, log=None):
        self.par_path = os.path.abspath(par_path)
        wd = os.path.dirname(self.par_path)
        par = self.par = dio.read_par(par_path)
        deckwords.check(par)                    # a misspelt or valueless word stops first (14.16.0)
        notes = self.notes = []

        def path(key):
            v = par.get(key)
            return os.path.join(wd, str(v)) if v and v is not True else None
        why = atc.refuse(par, "NIT")
        if why:
            raise EngineError(why)
        if path("breaklinefile"):
            raise EngineError("Boann NIT does not run breaklines (breaklinefile) yet: its coarse "
                              "faces carry sub-grid conveyance tables, not a single crest. Use ACC "
                              "or FV1 for breaklines.")
        if path("breachfile"):
            raise EngineError("Boann NIT cannot run an in-terrain breach (breachfile): its volume "
                              "tables are built from the bed at the start. Use ACC or FV1 for an "
                              "in-terrain breach.")
        dem = path("demfile")
        if not dem or not os.path.isfile(dem):
            raise EngineError("no DEM file in the deck ({})".format(par.get("demfile")))
        z, self.xll, self.yll, self.dxf, nod = dio._load("DEM", dio._read_asc, dem)
        z = np.asarray(z, np.float64)
        self.valid = np.isfinite(z) & ~np.isclose(z, nod, atol=1e-4)
        if not self.valid.any():
            raise EngineError("the DEM has no valid cells")
        self.z = np.where(self.valid, z, np.nan)
        self.nyf, self.nxf = z.shape
        n0 = float(par.get("fpfric", 0.05))
        n = np.full(z.shape, n0)
        mf = path("manningfile")
        if mf:
            a, *_r, nn = dio._load("Manning grid", dio._read_asc, mf, z.shape)
            good = np.isfinite(a) & ~np.isclose(a, nn, atol=1e-4) & (a > 0)
            n = np.where(good, a, n0)
        self.n = n
        # ice cover (ice.py), Boann 14.6.0: the lift and the composite n on the fine grids; NIT
        # keeps n on sub-grid faces, so depth-varying n (roughness.py) is refused
        self.z, self.n, self.ice, self.depth_n = roughness.deck_extras(
            par, wd, self.z, self.n, self.valid, self.dxf, self.xll, self.yll)
        roughness.refuse(self, "Boann NIT")
        roughness.refuse_visc(par, "Boann NIT")
        fvdeck.refuse_padaptive(par, "NIT")
        self.h0 = None
        sf = path("startfile")
        if sf:
            a, *_r, nn = dio._load("start depth grid", dio._read_asc, sf, z.shape)
            good = np.isfinite(a) & ~np.isclose(a, nn, atol=1e-4)
            self.h0 = np.where(good & self.valid, np.maximum(a, 0.0), 0.0)
        r = int(float(par.get("subgrid", DEFAULT_R)))
        if r < 1 or r > MAX_R:
            raise EngineError("subgrid r must be between 1 and {} (got {})".format(MAX_R, r))
        self.r = r
        rule = str(par.get("facerule", "slope")).strip().lower()
        if rule not in nref.FACE_RULES:
            raise EngineError("facerule must be one of {} (got {})".format(nref.FACE_RULES, rule))
        self.rule = rule
        self.crests = _flag(par, "nitcrests", True)
        self.crest_height = float(par.get("nitcrestheight", 0.15))
        self.sinuosity = _flag(par, "nitsinuosity", SINUOSITY_DEFAULT)
        self.coarse_out = _flag(par, "nitcoarse", False)
        # 10.5.0 face options from Segais's clean-room NIT (segais #24 / #25), off by default here:
        # nittheta T (0 < T <= 1) blends the upstream face's old discharge in (theta >= T);
        # nitslopegate LO HI weights the slope rule's drop by the cells' mean-bed slope.
        self.theta_min = float(par.get("nittheta", 0.0) or 0.0)
        if not 0.0 <= self.theta_min <= 1.0:
            raise EngineError("nittheta must be between 0 (off) and 1 (got {})".format(self.theta_min))
        self.slope_gate = None
        sg = par.get("nitslopegate")
        if sg not in (None, True) and str(sg).strip().lower() not in ("0", "off", "no", "false"):
            try:
                lo, hi = (float(v) for v in str(sg).split())
            except ValueError:
                raise EngineError("nitslopegate needs two bed slopes, LO HI (got {!r})".format(sg))
            if lo < 0 or hi < 0:
                raise EngineError("nitslopegate slopes must not be negative (got {!r})".format(sg))
            self.slope_gate = (lo, hi)
        elif sg is True:
            raise EngineError("nitslopegate needs two bed slopes, LO HI (or 0 for off)")
        # 13.2.0: nitfloor 1 holds the slope rule's drop so a face is at least as deep as the
        # upstream cell's mean depth (thin rain sheets move); off by default
        self.depth_floor = _flag(par, "nitfloor", False)
        if self.depth_floor and self.rule != "slope":
            notes.append("'nitfloor' is ignored: it holds the slope rule's drop and the face rule "
                         "is {}.".format(self.rule))
            self.depth_floor = False
        if self.slope_gate is not None and self.rule != "slope":
            notes.append("'nitslopegate' is ignored: it weights the slope rule's drop and the "
                         "face rule is {}.".format(self.rule))
            self.slope_gate = None
        # 13.1.0 conveyance ladders (after Segais's conveyance tables): 0 = off, the sub-edge sums
        self.conv_levels = int(float(par.get("nitconvtable", 0) or 0)) \
            if par.get("nitconvtable") is not True else DEFAULT_CONV_LEVELS
        if self.conv_levels != 0 and not 2 <= self.conv_levels <= MAX_CONV_LEVELS:
            raise EngineError("nitconvtable must be 0 (off) or 2 to {} levels (got {})"
                              .format(MAX_CONV_LEVELS, self.conv_levels))
        self.conv_pad = float(par.get("nitconvpad", 10.0))
        if not self.conv_pad > 0:
            raise EngineError("nitconvpad must be positive (got {})".format(self.conv_pad))
        # 14.2.0 representative roughness: each sub-edge conveys at its own fine n (nit_tables
        # roughness_weights, after van Ormondt et al. 2025); it lives in the ladders
        self.sub_n = _flag(par, "nitsubn", False)
        if self.sub_n and not self.conv_levels:
            self.conv_levels = DEFAULT_CONV_LEVELS
            notes.append("'nitsubn' turns the conveyance ladders on ({} levels): the per-sub-edge "
                         "roughness is carried in them.".format(DEFAULT_CONV_LEVELS))
        # 14.2.0 fine-terrain downscaling of the peak surface (downscale.py, Bryant et al. 2024):
        # extra outputs <resroot>.ds.max / .ds.mxe; the .max is unchanged
        ds = par.get("nitdownscale")
        if ds is True:
            ds = "bilinear"
        ds = None if ds is None else str(ds).strip().lower()
        if ds in ("0", "off", "no", "false", "none"):
            ds = None
        if ds is not None and ds not in dsc.METHODS:
            raise EngineError("nitdownscale must be one of {} or off (got {!r})".format(
                ", ".join(dsc.METHODS), ds))
        self.downscale = ds
        self.ds_grow = float(par.get("nitdsgrow", dsc.DEFAULT_GROW))
        if not self.ds_grow >= 0:
            raise EngineError("nitdsgrow must be 0 or more coarse cells (got {})".format(
                self.ds_grow))
        for k, why in (("upwind", "NIT has no flux weighting (spec decision 5)"),
                       ("sourcecfl", "NIT always counts the step's inflow as available water"),
                       ("advection", "NIT has no advection term"),
                       ("theta", "NIT has no theta weighting")):
            if k in par:
                notes.append("'{}' in the deck is ignored: {}.".format(k, why))
        self.sim = float(par.get("sim_time", 0.0))
        if not self.sim > 0:
            raise EngineError("sim_time must be positive")
        self.dt_max = float(par.get("initial_tstep", 10.0))
        if not self.dt_max > 0:
            raise EngineError("initial_tstep must be positive")
        self.cfl = float(par.get("cfl", 0.7))
        self.massint = float(par.get("massint", self.sim))
        if not self.massint > 0:
            self.massint = self.sim
        self.saveint = float(par.get("saveint", self.sim + 10.0))
        # 16.2.1: 1 mm by default, as the product says ("deeper than 1 mm") and as ACC; it was 0,
        # so rain made every cell arrive at the first wet step
        self.arr_depth = float(par.get("inittm_depth", H_DRY))
        dirroot = os.path.join(wd, str(par.get("dirroot", "results")))
        os.makedirs(dirroot, exist_ok=True)
        self.root = os.path.join(dirroot, str(par.get("resroot", "run")))
        # boundaries
        self.series, self.ser_names = [], {}
        bdy = path("bdyfile")
        named = dio._load("boundary series file", dio.read_bdy, bdy) if bdy else {}

        def ser(name):
            if name not in named:
                raise EngineError("no series '{}' in the .bdy file".format(name))
            if name not in self.ser_names:
                self.ser_names[name] = len(self.series)
                self.series.append(named[name])
            return self.ser_names[name]
        self.qvar, self.levels_p, self.edge_lines = [], [], []
        bci = path("bcifile")
        if bci:
            notes.extend(dio._load("boundary file", check_bci, bci, named))
            pts, _free = dio._load("boundary file", dio.read_bci, bci)
            for x, y, name in pts:
                self.qvar.append((x, y, ser(name), name))
            for side, a, b, kind, payload in dio._load("boundary file", dio.read_bci_levels, bci):
                if side == "P":
                    if kind == "FREE":
                        raise EngineError("a point boundary cannot be FREE")
                    self.levels_p.append((a, b, kind, ser(payload) if kind == "HVAR" else None,
                                          float(payload) if kind == "HFIX" else 0.0))
                else:
                    self.edge_lines.append((side, a, b, kind, ser(payload) if kind == "HVAR"
                                            else None, float(payload) if kind == "HFIX" else 0.0))
        self.rain_index = None
        rf = path("rainfall")
        if rf:
            ts, rate = dio._load("rainfall file", dio.read_rain, rf)
            self.rain_index = len(self.series)
            self.series.append((np.asarray(ts, np.float64), np.asarray(rate, np.float64)))
        self.gauges = []
        gf = path("gaugefile")
        if gf:
            self.gauges = dio._load("gauge file", dio.read_gauges, gf)
        # rainfall losses (losses.py, Boann 11.2.0) on the fine grid; the coarse cell takes the
        # mean of its fine cells' factors
        lo = self.losses = losses.from_par(par, wd, z.shape, self.valid)
        if lo is not None:
            rain = None if self.rain_index is None else self.series[self.rain_index]
            if lo.melt is not None:
                # the kernels add rain + potential melt; each cell's factor says what it gets
                g = lo.grid_series(rain)
                if self.rain_index is None:
                    self.rain_index = len(self.series)
                    self.series.append(g)
                else:
                    self.series[self.rain_index] = g
            elif rain is not None:
                lo.grid_series(rain)
            elif not lo.runon:
                notes.append("'losses' does nothing without a rainfall file or snowmelt: the "
                             "losses take only the rain (losses.py); this deck runs without them.")
                self.losses = lo = None
            if lo is not None and lo.runon:
                lo.set_runon_cells(self.h0 if self.h0 is not None else np.zeros(z.shape))
            if lo is not None and lo.returns and self.rain_index is None:
                raise EngineError("return flow (return_frac) needs a rainfall file or snowmelt: "
                                  "the grid then runs every cell, so the water that comes back "
                                  "moves on")
        # culverts (culvert.py): placed on the coarse grid by Model
        self.culvert_path = path("culvertfile")
        # bridges (bridge.py): rules on the coarse faces under a bridge deck, placed by Model
        self.bridge_path = path("bridgefile")
        # weirs, roads, gates and pumps (structure.py): placed on the coarse grid by Model
        self.structure_path = path("structurefile")


class Model:
    """The coarse grid, its tables and the kernel buffers of one deck."""

    def __init__(self, d, bk, log=None):
        self.d, self.b = d, bk
        r = self.r = d.r
        nyf, nxf = d.nyf, d.nxf
        nyp, nxp = -(-nyf // r) * r, -(-nxf // r) * r
        hi = float(np.nanmax(d.z)) + 1000.0
        dem = np.full((nyp, nxp), hi)
        dem[:nyf, :nxf] = np.where(d.valid, d.z, hi)
        self.dem = dem
        vpad = np.zeros((nyp, nxp), bool)
        vpad[:nyf, :nxf] = d.valid
        nyc, nxc = nyp // r, nxp // r
        self.nyc, self.nxc = nyc, nxc
        ok = vpad.reshape(nyc, r, nxc, r).any(axis=(1, 3))
        self.ok = ok
        self.records = {}
        cx = cy = None
        if r > 1 and d.crests:
            t0 = time.perf_counter()
            cx, cy, rec = nterr.barrier_crests(dem, r, d.crest_height)
            rec["scan_s"] = round(time.perf_counter() - t0, 3)
            self.records["auto_crests"] = rec
        t = self.t = ntab.Tables(dem, r, d.dxf, fine_shape=(nyf, nxf), crest_x=cx, crest_y=cy,
                                 conv_levels=d.conv_levels, conv_pad=d.conv_pad, valid=vpad)
        npad = np.zeros((nyp, nxp))
        npad[:nyf, :nxf] = np.where(d.valid, d.n, 0.0)
        cnt = vpad.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
        nsum = npad.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
        ncell = np.where(cnt > 0, nsum / np.maximum(cnt, 1), 0.05)
        # the share of each coarse cell that is valid ground (1 for a whole one): rain falls on
        # that share, not on its no-data cells or on the padding (16.1.6)
        self.ashare = np.where(ok, t.share, 0.0)
        if d.sub_n and r > 1:
            nsx, nsy = ntab.subedge_n(npad, r, vpad)
            wx, wy = ntab.roughness_weights(nsx, nsy, ncell)
            t.weight_ladders(wx, wy)
            self.records["sub_n"] = {"faces_weighted": int((np.abs(wx - 1).max(-1) > 1e-12).sum()
                                                          + (np.abs(wy - 1).max(-1) > 1e-12).sum()),
                                     "weight_min": float(min(wx.min(), wy.min())),
                                     "weight_max": float(max(wx.max(), wy.max()))}
        if r > 1 and d.sinuosity:
            t0 = time.perf_counter()
            sres = nterr.cell_sinuosity(dem, d.dxf, r)
            ncell = ncell * sres["sinuosity"] ** 1.5
            rec = {k: sres[k] for k in ("channel_cells", "mean_in_channel_cells", "max",
                                        "channel_area_m2", "chord_cells")}
            rec["exponent"] = 1.5
            rec["scan_s"] = round(time.perf_counter() - t0, 3)
            self.records["sinuosity"] = rec
        self.ncell = ncell
        # start: fine depths placed as volume
        V0 = np.zeros((nyc, nxc))
        if d.h0 is not None:
            hp = np.zeros((nyp, nxp))
            hp[:nyf, :nxf] = d.h0
            V0 = t.asub * hp.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
        V0 = np.where(ok, V0, 0.0)
        eta0 = np.where(ok, t.invert(V0), t.zbed)
        # boundaries on the coarse grid
        dxc = t.dx
        ytop = d.yll + nyf * d.dxf

        def cell_of(x, y, what):
            i = int(math.floor((x - d.xll) / dxc))
            j = int(math.floor((ytop - y) / dxc))
            if not (0 <= i < nxc and 0 <= j < nyc) or not ok[j, i]:
                raise EngineError("{} at ({:.2f}, {:.2f}) is off the grid or on a no-data cell"
                                  .format(what, x, y))
            return j, i
        points = []
        for x, y, si, name in d.qvar:
            j, i = cell_of(x, y, "inflow '{}'".format(name))
            points.append((j, i, "QVAR", si, 0.0))
        lvl = np.zeros(nyc * nxc, np.uint32)
        for x, y, kind, si, v in d.levels_p:
            j, i = cell_of(x, y, "point level")
            points.append((j, i, kind, si, v))
            lvl[j * nxc + i] = len(points)               # the last level line on a cell wins
        self.points = points
        ne = 2 * (nxc + nyc)
        ekind = np.zeros(ne, np.int64)
        elev = np.zeros(ne)
        eser = np.zeros(ne, np.int64)
        xc = d.xll + (np.arange(nxc) + 0.5) * dxc
        yc = ytop - (np.arange(nyc) + 0.5) * dxc
        for side, a, b, kind, si, v in d.edge_lines:
            lo, hi_ = min(a, b), max(a, b)
            if side in ("N", "S"):
                ks = np.flatnonzero((xc >= lo) & (xc <= hi_) & ok[0 if side == "N" else nyc - 1, :])
            else:
                ks = np.flatnonzero((yc >= lo) & (yc <= hi_) & ok[:, 0 if side == "W" else nxc - 1])
            if not ks.size:
                if kind == "CLOSED":                     # all wall there as it is
                    d.notes.append("the boundary line '{} {:g} {:g} CLOSED' covers no edge cell."
                                   .format(side, a, b))
                    continue
                raise EngineError("the boundary line '{} {:g} {:g} {}' covers no edge cell"
                                  .format(side, a, b, kind))
            e = nref.edge_index(side, 0, nxc, nyc) + ks
            ekind[e] = KIND[kind]
            elev[e] = v
            eser[e] = si if si is not None else 0
        self.ekind, self.elev, self.eser = ekind, elev, eser
        # the float64 reference, for the start state's speeds (the kernels track every later one)
        self.ref = nref.Model(t, ok, ncell, series=d.series,
                              points=[(j, i, k, s, v) for j, i, k, s, v in points],
                              ekind=ekind, elev=elev,
                              eser=np.where(ekind == nref.HVAR, eser, -1),
                              rain=None if d.rain_index is None else d.series[d.rain_index],
                              face_rule=d.rule, cfl=d.cfl, dt_max=d.dt_max, eta0=eta0,
                              theta_min=d.theta_min, slope_gate=d.slope_gate,
                              depth_floor=d.depth_floor)
        self.ref.V = V0.copy()
        self.ref.eta = eta0.copy()
        self.ref.V0 = self.ref.volume()
        # culverts: links between coarse cells, their points after the deck's (culvert.py)
        self.culverts, self.c_state, cpts, cblock = [], [], ([], [], []), np.zeros(0)
        if d.culvert_path:
            cgrid = bc9.Grid(nxc, nyc, dxc, d.xll, ytop - nyc * dxc, ok)
            fgrid = bc9.Grid(d.nxf, d.nyf, d.dxf, d.xll, d.yll, d.valid)
            try:
                _cs, self.culverts, cnotes = cv.load_coarse(d.culvert_path, fgrid, d.z, cgrid,
                                                            t.zbed, d.par)
                d.notes.extend(cnotes)
                if self.culverts:
                    cells, kinds, _ci, cblock = cv.kernel_pack(
                        self.culverts, cgrid, _cs, len(points),
                        points=[j * nxc + i for j, i, *_pt in points])
                    cpts = (cells, kinds, _ci)
            except cv.CulvertError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the culvert file: {}".format(e))
        # weirs, roads, gates (coarse faces, crests read on the deck's own DEM) and pumps (on
        # the culvert link, after the culverts)
        self.structures = None
        if d.structure_path:
            cgrid = bc9.Grid(nxc, nyc, dxc, d.xll, ytop - nyc * dxc, ok)
            fgrid = bc9.Grid(d.nxf, d.nyf, d.dxf, d.xll, d.yll, d.valid)
            try:
                self.structures = stc.load(d.structure_path, cgrid, t.zbed, d.par,
                                           os.path.dirname(d.par_path),
                                           fine_grid=(fgrid, d.z))
                pumps, pnotes = stc.pump_links_coarse(self.structures, cgrid, t.zbed)
                d.notes.extend(pnotes)
                if pumps:
                    _ps = cv.Settings.from_par(d.par)
                    cells, kinds, _ci, pblock = cv.kernel_pack(
                        self.culverts + pumps, cgrid, _ps, len(points),
                        points=[j * nxc + i for j, i, *_pt in points])
                    self.culverts = self.culverts + pumps
                    cpts, cblock = (cells, kinds, _ci), pblock
                stc.crossings(self.structures, [lk.c.name for lk in self.culverts])
            except (stc.StructureError, bl_mod.BreaklineError, cv.CulvertError) as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the structure file: {}".format(e))
        self.c_block = cblock
        n_cp = len(cpts[0])
        # bridges: rules on the coarse faces the deck line crosses (road crest and opening read
        # on the deck's own DEM); their block goes after the culverts' in ser_v
        self.bridges, self.bridge_settings = [], None
        bblock, bbits = np.zeros(0), []
        if d.bridge_path:
            cgrid = bc9.Grid(nxc, nyc, dxc, d.xll, ytop - nyc * dxc, ok)
            fgrid = bc9.Grid(d.nxf, d.nyf, d.dxf, d.xll, d.yll, d.valid)
            try:
                self.bridge_settings, self.bridges = br.load(d.bridge_path, cgrid, t.zbed, d.par,
                                                             fine=(fgrid, d.z))
            except br.BridgeError as e:
                raise EngineError(str(e))
            except OSError as e:
                raise EngineError("cannot read the bridge file: {}".format(e))
            if self.bridges:
                bblock, bbits = br.kernel_pack(self.bridges, self.bridge_settings)
        # weir / road / gate faces: their block after the bridges' in ser_v; a gate's opening is
        # one more series (a height, never scaled as the point inflows are)
        sblock, sbits = np.zeros(0), []
        if self.structures is not None and self.structures.faces:
            d.series = list(d.series)

            def series_index(op):
                ts, vs = ((list(op.ts), list(op.vs)) if hasattr(op, "ts")
                          else ([0.0], [float(op)]))
                d.series.append((ts, vs))
                return len(d.series) - 1
            sblock, sbits = stc.crest_pack({}, self.structures, nxc, series_index)
            sbits = [(c, 32 if bit == bl_mod.OK_CX else 64) for c, bit in sbits]
        # kernel buffers
        n_values = sum(len(s[0]) for s in d.series)
        real = self.real = nb.real_dtype(bk)
        self.loss = d.losses is not None and d.rain_index is not None
        # the kernels' rain share per coarse cell (their "loss" path): the losses' factor, and
        # without losses the valid share of a grid that has a partly valid coarse cell. A grid of
        # whole cells without losses keeps the plain rain, computed as it always was
        self.share = d.rain_index is not None and (
            self.loss or bool((self.ashare[ok] < 1.0).any()))
        a = self.a = bk.allocate(nb.layout(nyc, nxc, r, len(points) + n_cp, len(d.series),
                                           n_values + cblock.size + bblock.size + sblock.size,
                                           real=real,
                                           loss=self.share, nlev=d.conv_levels,
                                           rain=d.rain_index is not None,
                                           n_share=cv.share_words(cblock, len(self.culverts))))
        a["s"][:] = t.s.reshape(-1)
        if d.conv_levels:          # each face: its r sills, then its ladder (kernels_nit.metal)
            a["sx"][:] = np.concatenate([t.sx, t.cx], axis=-1).reshape(-1)
            a["sy"][:] = np.concatenate([t.sy, t.cy], axis=-1).reshape(-1)
        else:
            a["sx"][:] = t.sx.reshape(-1)
            a["sy"][:] = t.sy.reshape(-1)
        a["zb"][:] = np.stack([t.zbed, t.zmean], axis=-1).reshape(-1)
        a["nf"][:nyc * nxc] = np.where(ok, ncell, 0.0).reshape(-1)
        if self.share:
            a["nf"][nyc * nxc:] = self.ashare.reshape(-1)
        a["V"][:] = V0.reshape(-1)
        a["eta"][:] = eta0.reshape(-1)
        a["ok"][:] = ok.reshape(-1).astype(np.uint8)
        a["ekind"][:] = ekind
        a["elev"][:] = elev
        a["eser"][:] = eser
        for k, (j, i, kind, si, v) in enumerate(points):
            a["pcell"][k] = j * nxc + i
            a["pkind"][k] = {"QVAR": 0, "HFIX": 1, "HVAR": 2}[kind]
            a["pser"][k] = si if si is not None else 0
            a["pval"][k] = v
        off = 0
        for k, (ts, vs) in enumerate(d.series):
            a["ser_off"][k] = off
            a["ser_t"][off:off + len(ts)] = ts
            # point inflows: q per DECK cell width (see the module notes); the kernels multiply
            # by the coarse dx, so the series carries dx_fine / dx_coarse
            is_q = any(p[2] == "QVAR" and p[3] == k for p in points)
            a["ser_v"][off:off + len(ts)] = np.asarray(vs) * (d.dxf / dxc if is_q else 1.0)
            off += len(ts)
        a["ser_off"][len(d.series)] = off
        a["lvl"][:] = lvl
        p = self.p = nb.NitParams()
        if n_cp:
            n0 = len(points)
            big = -1.0e30 if real == np.float64 else -3.0e38
            for k, (c, kind) in enumerate(zip(cpts[0], cpts[1])):
                a["pcell"][n0 + k] = c
                a["pkind"][n0 + k] = 3 if kind in ("in", "out") else 4   # P_CULV / P_CSTATE
            a["ser_v"][n_values:n_values + cblock.size] = cblock
            okb = a["ok"]
            for c, kind in zip(cpts[0], cpts[1]):
                if kind in ("in", "out"):
                    okb[c] |= np.uint8(2)            # k_cont_nit adds the culvert plan here
            for k in range(len(self.culverts)):
                s0 = int(round(cblock[k * cv.BLOCK + 13]))
                a["pval"][s0 + 4] = a["pval"][s0 + 5] = big
                self.c_state.append(s0)
            p.n_culv, p.cblk = len(self.culverts), n_values
            p.shared_cells = cv.shared_cells(cblock, p.n_culv)       # backends.draw_plan
        if bblock.size:
            b0 = n_values + cblock.size
            a["ser_v"][b0:b0 + bblock.size] = bblock
            okb = a["ok"]
            for c, bit in bbits:                       # on the cell west / north of the face
                okb[c] |= np.uint8(bit)
            p.n_bface, p.bbase = bblock.size // br.BLOCK, b0
        if sblock.size:
            s0 = n_values + cblock.size + bblock.size
            a["ser_v"][s0:s0 + sblock.size] = sblock
            okb = a["ok"]
            for c, bit in sbits:                       # on the cell west / north of the face
                okb[c] |= np.uint8(bit)
            p.n_sface = len(self.structures.faces)
            p.sbase = s0
        p.nx, p.ny, p.r, p.m = nxc, nyc, r, r * r
        p.nlev, p.sw = d.conv_levels, nb.face_words(r, d.conv_levels)
        p.n_p, p.n_series = len(points) + n_cp, len(d.series)
        p.rain1 = 0 if d.rain_index is None else d.rain_index + 1
        p.loss = 1 if self.share else 0
        p.rule = nref.RULE_CODE[d.rule]
        p.gate = 1 if d.slope_gate is not None else 0
        p.theta = 1 if d.theta_min > 0.0 else 0
        cst = a["cst"]
        C = nb.C
        cst[C["DTMAX"]] = d.dt_max
        cst[C["ALPHA"]] = min(d.cfl, nref.CFL_MAX)
        cst[C["DX"]] = dxc
        cst[C["DXF"]] = t.dxf
        cst[C["ASUB"]] = t.asub
        cst[C["ARR"]] = d.arr_depth
        cst[C["EPS"]] = 1e-9 if real == np.float64 else 0.05
        cst[C["THMIN"]] = d.theta_min
        if d.slope_gate is not None:
            cst[C["GLO"]], cst[C["GHI"]] = d.slope_gate
        cst[C["FLOOR"]] = 1.0 if d.depth_floor else 0.0
        cst[C["WALL"]] = min(t.wall, 1e30)
        # float32 rain: a power of two of some 2^-34 m on the cell, the spacing at a millimetre
        cst[C["GRAIN"]] = 2.0 ** (math.floor(math.log2(dxc * dxc)) - 34)
        cst[C["MINDT"]] = 1e30
        # the start state: speeds for the first step, maxima and arrival at t = 0
        self._start_track()

    def _start_track(self):
        a, t, ok = self.a, self.t, self.ok
        ref = self.ref
        h = ref.depth()
        wet = h > H_DRY
        ux, uy = ref.cell_speed()
        C = nb.C
        a["cst"][C["WSIG"]] = float(np.where(wet, np.sqrt(nref.G * h) + np.maximum(ux, uy), 0.0)
                                    .max()) if wet.any() else 0.0
        # storage rate of the start state, by the reference's own rule
        a["cst"][C["RATE"]] = self._start_rate() if wet.any() else 0.0
        for k, v in zip(("WSIG", "RATE"), ref.outside()):       # the water outside a level edge
            a["cst"][C[k]] = max(float(a["cst"][C[k]]), v)
        mx = a["mx"].reshape(self.nyc, self.nxc, nb.NM)
        mx[..., nb.M_ETA] = np.where(wet & ok, ref.eta, -1e30)
        mx[..., nb.M_H] = np.where(ok, h, 0.0)
        mx[..., nb.M_TMAX] = np.where(ok & (h > 0.0), 0.0, -1.0)
        spd = np.hypot(ux, uy)
        mx[..., nb.M_VMAX] = np.where(ok, spd, 0.0)
        mx[..., nb.M_DV] = np.where(ok, h * spd, 0.0)
        arr = a["arr"].reshape(self.nyc, self.nxc, t.m)
        arr[...] = np.where(ok[..., None] & (ref.eta[..., None] - t.s > self.d.arr_depth), 0.0,
                            -1.0)

    def _start_rate(self):
        ref, t = self.ref, self.t
        rate = 0.0
        for inner, sl, sr, okp in ((ref._inner_x, t.s[:, :-1], t.s[:, 1:],
                                    ref.ok[:, :-1] & ref.ok[:, 1:]),
                                   (ref._inner_y, t.s[:-1, :], t.s[1:, :],
                                    ref.ok[:-1, :] & ref.ok[1:, :])):
            if okp.size == 0:
                continue
            (_A, hf, _K), top = inner(ref.eta)
            aL = np.sum(sl < top[..., None], axis=-1) * t.asub
            aR = np.sum(sr < top[..., None], axis=-1) * t.asub
            ar = np.maximum(np.minimum(aL, aR), t.asub)
            rr = np.where(okp & (hf > H_DRY), np.sqrt(nref.G * hf / ar), 0.0)
            if rr.size:
                rate = max(rate, float(rr.max()))
        return rate

    # -- state on the host ---------------------------------------------------------------------

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert, as the last step
        left them."""
        pv = self.a["pval"]
        return [tuple(float(v) for v in pv[s0:s0 + cv.N_STATE]) for s0 in self.c_state]

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.a["pval"], self.c_state, self.c_block, len(self.culverts))

    def eta(self):
        return self.a["eta"].reshape(self.nyc, self.nxc).astype(np.float64)

    def volume(self):
        return float(np.sum(np.where(self.ok, self.a["V"].reshape(self.nyc, self.nxc)
                                     .astype(np.float64), 0.0)))

    def fine_depth(self, eta_c):
        """max(eta - z_fine, 0) on the deck's own grid (no-data where the deck has none)."""
        r = self.r
        up = np.repeat(np.repeat(eta_c, r, axis=0), r, axis=1)[:self.d.nyf, :self.d.nxf]
        z = self.dem[:self.d.nyf, :self.d.nxf]
        return np.where(self.d.valid, np.maximum(up - z, 0.0), 0.0)

    def set_rain_factor(self, f_fine):
        """The coarse cells' shares of the rain (losses.py) from the fine cells' factors: the mean
        over each block's valid fine cells, times the block's valid share of its area. Returns
        the coarse factors (the means)."""
        fc = losses.block_mean(f_fine, self.d.valid, self.r, (self.nyc, self.nxc))
        n = self.nyc * self.nxc
        self.a["nf"][n:2 * n] = (fc * self.ashare).reshape(-1)
        return fc

    def take_water(self, depth_f):
        """Take depth_f (m per fine cell, at most its water) off the grid: each coarse cell's
        volume drops by its fine cells' sum and its level follows from the table. Returns what
        each fine cell gave (the coarse cell's float32 volume change, shared in proportion)."""
        r, nyc, nxc = self.r, self.nyc, self.nxc
        af = self.d.dxf * self.d.dxf
        want_c = losses.block_sum(np.asarray(depth_f, np.float64) * af, r, (nyc, nxc))
        V = self.a["V"]
        old = np.array(V, np.float64).reshape(nyc, nxc)
        new = np.where(self.ok, np.maximum(old - want_c, 0.0), old).astype(V.dtype)
        self.a["V"][:] = new.reshape(-1)
        self.a["eta"][:] = self.t.invert(new.astype(np.float64)).reshape(-1).astype(
            self.a["eta"].dtype)
        took_c = old - new.astype(np.float64)
        ratio = np.where(want_c > 0.0, took_c / np.where(want_c > 0.0, want_c, 1.0), 0.0)
        up = np.repeat(np.repeat(ratio, r, axis=0), r, axis=1)[:self.d.nyf, :self.d.nxf]
        return np.asarray(depth_f, np.float64) * up

    def add_water(self, depth_f):
        """Put depth_f (m per fine cell) on the grid (return flow): each coarse cell's volume
        grows by its fine cells' sum and its level follows from the table. Returns what each
        fine cell gave (the coarse cell's float32 volume change, shared in proportion)."""
        r, nyc, nxc = self.r, self.nyc, self.nxc
        af = self.d.dxf * self.d.dxf
        dep = np.where(self.d.valid, np.maximum(np.asarray(depth_f, np.float64), 0.0), 0.0)
        want_c = losses.block_sum(dep * af, r, (nyc, nxc))
        V = self.a["V"]
        old = np.array(V, np.float64).reshape(nyc, nxc)
        new = np.where(self.ok, old + want_c, old).astype(V.dtype)
        self.a["V"][:] = new.reshape(-1)
        self.a["eta"][:] = self.t.invert(new.astype(np.float64)).reshape(-1).astype(
            self.a["eta"].dtype)
        got_c = new.astype(np.float64) - old
        ratio = np.where(want_c > 0.0, got_c / np.where(want_c > 0.0, want_c, 1.0), 0.0)
        up = np.repeat(np.repeat(ratio, r, axis=0), r, axis=1)[:self.d.nyf, :self.d.nxf]
        return dep * up

    def batch(self, t, t_end, nsteps, more=False, soft=math.inf):
        """nsteps steps from t, none past t_end and none that starts at or after soft (a .mass row is
        due). more: go on with the batch before, its totals too."""
        a = self.a
        cst = a["cst"]
        C = nb.C
        cst[C["T"]] = t
        cst[C["TEND"]] = t_end
        s = self.real(min(soft, 1e30))
        s = s if float(s) >= min(soft, 1e30) else np.nextafter(s, self.real(np.inf))
        cst[C["SOFT"]], self.soft = s, float(s)
        if not more:
            for k in ("VIN", "VOUT", "VRAIN", "VCLIP", "STEPS", "RAIND"):
                cst[C[k]] = 0.0
            cst[C["MINDT"]] = 1e30
        self.b.run_batch(self.p, nsteps)
        # look the state words up again: with OpenCL copies on demand the lookup is what reads
        # them back from the GPU (the array held from before the batch is the host's old copy,
        # so the batch looked like it made no step)
        cst = a["cst"]
        g = lambda k: float(cst[C[k]])        # noqa: E731
        return {"t": g("T"), "steps": int(round(g("STEPS"))), "vin": g("VIN"), "vout": g("VOUT"),
                "vrain": g("VRAIN"), "raind": g("RAIND"), "clip": g("VCLIP"),
                "min_dt": g("MINDT"),
                "last_dt": g("LASTDT"), "qin": g("QIN"), "hmax": g("HMAX"), "vmax": g("VMAX")}


def _gauge_cells(m, gauges):
    """Per gauge: (face array name, [flat face indices], sign) on the coarse grid (spec "Gauge
    file"): ceil(length / dx) cells from the cell holding (x, y), x and y from the lower-left."""
    out = []
    dxc = m.t.dx
    nyc, nxc = m.nyc, m.nxc
    ytop = m.d.nyf * m.d.dxf
    for x, y, dirn, length in gauges:
        i = int(math.floor(x / dxc))
        j = int(math.floor((ytop - y) / dxc))
        n = max(1, int(math.ceil(length / dxc - 1e-9)))
        faces = []
        for k in range(n):
            jj, ii = (j + k, i) if dirn in ("E", "W") else (j, i + k)
            if not (0 <= jj < nyc and 0 <= ii < nxc):
                continue
            if dirn == "E":
                faces.append(("qx", jj * (nxc + 1) + ii + 1, 1.0))
            elif dirn == "W":
                faces.append(("qx", jj * (nxc + 1) + ii, -1.0))
            elif dirn == "S":
                faces.append(("qy", (jj + 1) * nxc + ii, 1.0))
            else:
                faces.append(("qy", jj * nxc + ii, -1.0))
        out.append(faces)
    return out


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", precision=None):
    """Run a .par deck with Boann NIT. backend 'auto' (Metal on a Mac with a GPU, else the float64
    CPU build), 'cpu', 'metal' or 'opencl'. precision: 'single' ('f32') or 'double' on any
    of them (precision.py); None is double on the CPU build and single on a GPU."""
    def say(msg):
        if log:
            log(msg)
    d = Deck(par_path)
    d.boann_par_path = os.path.abspath(par_path)        # for tracker.py's case keys
    dio.enforce_si(d.par, os.path.dirname(d.boann_par_path))   # SI gate: not CLI-only (L1)
    for n_ in d.notes:
        say(n_)
    try:
        bk = nb.make_backend(backend, log=say, precision=pr.wanted(precision, d.par))
    except (be.BackendError, ValueError) as e:
        raise EngineError(str(e))
    try:
        return _run(d, bk, progress, cancel, say)
    finally:
        bk.close()


def _run(d, bk, progress, cancel, say):
    t_start = time.time()
    m = Model(d, bk)
    a = m.a
    nyc, nxc, r = m.nyc, m.nxc, m.r
    dxc = m.t.dx
    xll, yll, dxf = d.xll, d.yll, d.dxf
    root = d.root
    sim, massint, saveint = d.sim, d.massint, d.saveint
    gauge_faces = _gauge_cells(m, d.gauges)

    def gauge_row(tt):
        qx, qy = a["qx"], a["qy"]
        vals = []
        for faces in gauge_faces:
            q = 0.0
            for arr_name, k, sgn in faces:
                q += sgn * float((qx if arr_name == "qx" else qy)[k]) * dxc
            vals.append(q)
        return "{:<12.3f} ".format(tt) + " ".join("{:.4f}".format(v) for v in vals) + "\n"

    mass_f = dis_f = trk = None     # cleanup paths below must never see an unbound name
    try:
        # the restart file and the NetCDF it counts are read, or refused, before a log is emptied
        ck = resumed = None
        if getattr(d, "boann_par_path", None):
            ck = restart.for_run(d.boann_par_path, root, "nit", (nyc, nxc), m.real)
            resumed = ck.load() if ck is not None else None
            trk = tracker.for_run(d.boann_par_path, d.nyf, d.nxf, xll, yll, dxf,
                                  m.dem[:d.nyf, :d.nxf], d.valid, sim, saveint,
                                  restart.frame_sums(resumed[4]) if resumed else ())
        if trk is not None:
            try:                                # may stop on a flow line: before the logs open
                trk.set_face_grid(nyc, nxc, dxc)
            except BaseException:
                trk.abort()
                raise
        mass_f = open(root + ".mass", "w")
        mass_f.write("Time         Tstep      MinTstep   NumTsteps    Area         Vol         "
                     "Qin         Hds        Qout          Qerror         Verror       "
                     "Rain-Inf+Evap\n")
        dis_f = None
        if gauge_faces:
            dis_f = open(root + ".discharge", "w")
            dis_f.write("Time " + " ".join("gauge{}".format(k + 1) for k in range(len(gauge_faces)))
                        + "\n")
            dis_f.write(gauge_row(0.0))
        vol0 = m.volume()
        tot = {"vin": 0.0, "vout": 0.0, "vrain": 0.0, "clip": 0.0}
        lo = d.losses
        loss_plan = {"t_next": 0.0, "fc": None, "ncoarse": float(m.ashare[m.ok].sum()), "wc": None}
        if lo is not None:
            tot.update(rain_gross=0.0, loss=0.0, melt=0.0, runon=0.0, ret=0.0)
            say("losses: {} (factors every {:g} s{}{}{})".format(
                lo.method, lo.lossint, "; run-on" if lo.runon else "",
                "; frozen " + lo.frozen if lo.frozen else "", "; snowmelt" if lo.melt is not None
                else "") + ("; return flow" if lo.returns else ""))

        def loss_end():
            """The loss interval just ended: run-on soaks in, the dry soil recovers."""
            if not lo.t1 > lo.t0:
                return
            if lo.runon:
                cap = lo.runon_capacity(m.fine_depth(m.eta()))
                if cap is not None:
                    took = lo.book_runon(m.take_water(cap)) * dxf * dxf
                    tot["runon"] += took
                    tot["loss"] += took
            back = lo.release()
            if back is not None:
                tot["ret"] += lo.book_return(m.add_water(back)) * dxf * dxf
            lo.end_interval(m.fine_depth(m.eta()) if lo.wants_depth() else None)
        st = {"steps": 0, "min_dt": None, "last_dt": d.dt_max, "batches": 0, "hmax": 0.0,
              "vmax": 0.0}
        last = {"t": 0.0, "vin": 0.0, "vout": 0.0, "vrain": 0.0, "err": 0.0}
        culvert_rows = []
        struct_rows = []
        struct_on = m.structures is not None and bool(m.structures.rows)

        def write_mass(tt):
            if m.culverts:
                culvert_rows.append([tt] + [v for c in m.culvert_state() for v in c[:3]])
            if struct_on:
                aa = m.a
                struct_rows.append([tt, stc.face_flows(
                    m.structures, np.asarray(aa["qx"], np.float64).reshape(nyc, nxc + 1),
                    np.asarray(aa["qy"], np.float64).reshape(nyc + 1, nxc), dxc),
                    [c[0] for c in m.culvert_state()] if m.culverts else []])
            vol = m.volume()
            err = vol - (vol0 + tot["vin"] - tot["vout"] - tot.get("runon", 0.0) + tot.get("ret", 0.0))
            span = max(tt - last["t"], 1e-9)
            qin = ((tot["vin"] - tot["vrain"]) - (last["vin"] - last["vrain"])) / span
            qout = (tot["vout"] - last["vout"]) / span
            h = np.maximum(m.eta() - m.t.zbed, 0.0)
            area = float(m.t.share[(h > H_DRY) & m.ok].sum()) * dxc * dxc    # inside the grid
            mass_f.write("{:<12.3f} {:<10.4f} {:<10.4f} {:<12d} {:<12.1f} {:<12.3f} {:<12.4f} "
                         "{:<10.4f} {:<13.4f} {:<14.6f} {:<12.4f} {:<12.4f}\n".format(
                             tt, st["last_dt"], st["min_dt"] if st["min_dt"] else st["last_dt"],
                             st["steps"], area, vol, qin, 0.0, qout, 0.0, err - last["err"],
                             tot["vrain"]))      # rain so far, a running total as ACC and FV write it
            mass_f.flush()
            last.update(t=tt, vin=tot["vin"], vout=tot["vout"], vrain=tot["vrain"], err=err)

        def track(tt):
            # depth on the fine grid; velocity = the coarse cell's face discharges over its mean
            # depth (volume / cell area), spread over its fine cells
            qx = a["qx"].reshape(nyc, nxc + 1)
            qy = a["qy"].reshape(nyc + 1, nxc)
            u = v = None
            if trk.needs(tt)[0]:
                hc = a["V"].reshape(nyc, nxc).astype(np.float64) / (dxc * dxc)
                upf = lambda x: np.repeat(np.repeat(x, r, axis=0), r, axis=1)[:d.nyf, :d.nxf]  # noqa
                eta = np.where(m.ok, m.eta(), np.nan)
                # the bound goes by the water over the cell's lowest ground: a channel narrower than
                # the cell runs faster than the mean depth would let it
                deep = np.where(m.ok, m.eta() - m.t.zbed, 0.0)
                u, v = (upf(x) for x in
                        tracker.cell_velocity(qx, qy, hc, surface=(eta, m.ncell, dxc, deep)))
            trk.sample(tt, m.fine_depth(m.eta()), u, v, faces=(qx, qy))

        if trk is not None:
            if not resumed:
                track(0.0)
        snap_k = 0
        next_snap = 0.0 if 0.0 < saveint <= sim else None
        next_mass = massint
        t = 0.0
        mean_dt = d.dt_max
        last_prog = time.time()
        if resumed:
            t, saved, rs, logs, tstate = resumed
            restart.restore_arrays(a, saved)
            snap_k, next_snap, next_mass, mean_dt, vol0 = (rs[k] for k in (
                "snap_k", "next_snap", "next_mass", "mean_dt", "vol0"))
            tot.update(rs["tot"])
            st.update(rs["st"])
            if lo is not None and rs.get("losses"):
                # the interval's factors as they were, so the resumed run is the uninterrupted one
                lo.restore(rs["losses"]["state"])
                loss_plan["t_next"] = rs["losses"]["t_next"]
                loss_plan["fc"] = m.set_rain_factor(lo.factor) if m.loss else None
            last.update(rs["last"])
            mass_f.seek(0)
            mass_f.truncate()
            mass_f.write(logs.get("mass", ""))
            if dis_f:
                dis_f.seek(0)
                dis_f.truncate()
                dis_f.write(logs.get("discharge", ""))
            culvert_rows[:] = rs["culvert_rows"]
            struct_rows[:] = rs["struct_rows"]
            if trk is not None and not trk.restore(tstate, t):
                track(t)
            say("resumed from {} at t = {:.1f} s".format(ck.resume_path, t))

        def checkpoint(tt):
            mass_f.flush()
            logs = {"mass": open(root + ".mass", encoding="utf-8").read()}
            if dis_f:
                dis_f.flush()
                logs["discharge"] = open(root + ".discharge", encoding="utf-8").read()
            ck.save(tt, a, {"snap_k": snap_k, "next_snap": next_snap, "next_mass": next_mass,
                            "mean_dt": mean_dt, "vol0": vol0, "tot": tot, "st": st, "last": last,
                            "culvert_rows": culvert_rows, "struct_rows": struct_rows,
                            "losses": {"state": lo.state(), "t_next": loss_plan["t_next"]}
                            if lo is not None else None},
                    logs=logs, tracker=trk)

        # the times a step ends on inside a batch, once each (the kernels' own tolerance)
        eps = float(a["cst"][nb.C["EPS"]])
        knots = np.unique(np.concatenate([np.zeros(0)] + [np.asarray(ts, float)
                                                          for ts, _v in d.series]))
        knots = knots[np.diff(knots, prepend=-math.inf) > eps]

        end = 1e-9 * max(1.0, sim)
        gates = np.unique(stc.sudden_times(m.structures))

        def aim(t0, t1, dt):
            """Steps from t0 that stop short of t1 or end on it: 80 % of the way at steps of dt,
            and as many as the knots on the way, for every one of them ends a step."""
            return max(int(0.8 * (t1 - t0) / max(dt, 1e-6)),
                       int(np.diff(np.searchsorted(knots, [t0 + eps, t1], "right"))[0]))

        while t < sim - 1e-9:
            if cancel and cancel():
                raise Cancelled("cancelled")
            if next_snap is not None and t >= next_snap - 1e-6:
                dio._write_asc("{}-{:04d}.wd".format(root, snap_k), np.where(
                    d.valid, m.fine_depth(m.eta()), NODATA), xll, yll, dxf)
                snap_k += 1
                next_snap = snap_k * saveint if snap_k * saveint <= sim + end else None
            # the step is cut only at a snapshot and at sim_time (and, inside the kernel, at
            # series knots): spec "Time step". The .mass / .discharge rows are written at the
            # first step end at or after each massint, so they do not shorten a step.
            t_event = min(sim, next_snap if next_snap is not None else sim)
            if lo is not None:
                if t >= loss_plan["t_next"] - 1e-9 * max(1.0, t):
                    loss_end()
                    # a new loss interval: each cell's share of its rain
                    t_next = min(lo.next_time(t), sim)
                    f = lo.plan(t, t_next)
                    fc = m.set_rain_factor(f) if m.loss else None
                    loss_plan.update(t_next=t_next, fc=fc)
                t_event = min(t_event, loss_plan["t_next"])
            kg = int(np.searchsorted(gates, t + 1e-9 * max(1.0, t), "right"))
            gate = float(gates[kg]) if kg < gates.size else math.inf
            t_event = min(t_event, gate)
            t_there = min(t_event, float(m.real(t_event)))      # the kernels' clock when it is there
            # aim short, at the largest of the last, the mean and the held full step (an event
            # splits a full step, so the first two can be a sliver of the next one), and top up, so
            # the row lands on the first step end past massint
            dt = max(mean_dt, st["last_dt"], float(a["cst"][nb.C["FULL"]]))
            n = max(1, min(BATCH_STEPS, aim(t, min(t_event, next_mass), dt)))
            # a batch may be far longer than sampleint: it halts for each product sample due on its
            # way and goes on, its totals running, so the engine's own files stay as without one
            out, done = {"t": t, "steps": 0}, 0
            while out["steps"] == done < n and math.isfinite(out["t"]):
                if done and trk.due(out["t"]):
                    track(out["t"])
                k = n - done
                if trk is not None:
                    k = max(1, min(k, aim(out["t"], trk.next_t, dt)))
                out = m.batch(out["t"], t_event, k, more=done > 0, soft=next_mass - 1e-6)
                done += k
                st["batches"] += 1
            if out["steps"]:
                for k in ("vin", "vout", "vrain", "clip"):
                    tot[k] += out[k]
                if lo is not None and m.loss:
                    # the kernels added raind (m) x each coarse cell's factor x its valid area;
                    # the water on the ground is the same with each coarse cell's mean of w
                    _g, _n, mel = lo.commit(out["raind"])
                    if lo.melt is None:
                        gross = out["raind"] * dxc * dxc * loss_plan["ncoarse"]
                    else:
                        wc = losses.block_mean(lo.w, d.valid, r, (nyc, nxc))
                        gross = out["raind"] * dxc * dxc * float((wc * m.ashare)[m.ok].sum())
                    tot["rain_gross"] += gross
                    tot["loss"] += gross - out["vrain"]
                    tot["melt"] += mel * dxf * dxf
                st["steps"] += out["steps"]
                # a step cut to land on a knot or an event says nothing of the next one: keep the
                # estimate, or the next batch runs past the rows due after it
                mean_dt = max((out["t"] - t) / out["steps"],
                              max(mean_dt, st["last_dt"]) if out["t"] >= t_there - 1e-9 or
                              np.diff(np.searchsorted(knots, [out["t"] - 1e-6, out["t"] + 1e-6]))
                              [0] > 0 else 0.0)
                st["min_dt"] = out["min_dt"] if st["min_dt"] is None else min(st["min_dt"],
                                                                              out["min_dt"])
                st["last_dt"] = out["last_dt"]
                st["hmax"] = max(st["hmax"], out["hmax"])
                st["vmax"] = max(st["vmax"], out["vmax"])
            elif out["t"] < min(t_there - 1e-9, m.soft):
                raise EngineError("Boann NIT made no progress at t = {:.1f} s".format(t))
            if not np.isfinite(out["t"]):
                raise EngineError("Boann NIT went unstable at t = {:.1f} s".format(t))
            t = out["t"]
            if t >= t_there - 1e-9:
                t = t_event
                if gate <= t + 1e-9 * max(1.0, t):      # the tolerance that passes it by above
                    # a gate opens or shuts at once: the full step ends here, and the faces are
                    # updated anew, or water would pass a shut gate for the rest of it. They read its
                    # opening at the clock's time, which an event a rounding before it (a snapshot at
                    # 3 x 33.3 s, the gate at 99.9 s) left on the wrong side; so too for a second gate
                    # a rounding after the first, which the next pass would take as done
                    while kg < gates.size and gates[kg] <= t + 1e-9 * max(1.0, t):
                        t = max(t, float(gates[kg]))
                        kg += 1
                    a["cst"][nb.C["PART"]] = 0.0
            if t >= next_mass - 1e-6 or out["t"] >= m.soft:     # the clock, or the kernels' own
                write_mass(t)
                if dis_f:
                    dis_f.write(gauge_row(t))
                next_mass += massint
                while next_mass <= t + 1e-6:
                    next_mass += massint
            if trk is not None and trk.due(t):
                track(t)
            if ck is not None and ck.interval > 0 and ck.due(t) and t < sim - 1e-9:
                checkpoint(t)
            now = time.time()
            if progress and now - last_prog > 2.0:
                progress(t, sim)
                last_prog = now
        if lo is not None:
            loss_end()
        if last["t"] < t - 1e-6:
            write_mass(t)
            if dis_f:
                dis_f.write(gauge_row(t))
        if next_snap is not None and t >= next_snap - 1e-6:
            dio._write_asc("{}-{:04d}.wd".format(root, snap_k), np.where(
                d.valid, m.fine_depth(m.eta()), NODATA), xll, yll, dxf)
    except BaseException:
        # any failure or a cancel: the NetCDF frame file is not a finished product, so drop
        # its handle and remove it (kept only once a restart file counts its frames).
        if trk is not None:
            trk.abort()
        raise
    finally:
        if mass_f is not None:
            mass_f.close()
        if dis_f:
            dis_f.close()
    if not np.isfinite(m.volume()):
        raise EngineError("Boann NIT went unstable (the water volume is not finite)")

    # results on the deck's own grid
    t_ = m.t
    mx = a["mx"].reshape(nyc, nxc, nb.NM).astype(np.float64)
    ok = m.ok
    eta_max = mx[..., nb.M_ETA]
    wet_c = ok & (eta_max > -1e29)
    eta_max = np.where(wet_c, eta_max, t_.zbed)
    nyf, nxf = d.nyf, d.nxf
    up = lambda x: np.repeat(np.repeat(x, r, axis=0), r, axis=1)[:nyf, :nxf]   # noqa: E731
    zf = m.dem[:nyf, :nxf]
    fd_max = np.where(d.valid & up(wet_c), np.maximum(up(eta_max) - zf, 0.0), 0.0)
    wetf = fd_max > H_DRY
    vmax_f = up(mx[..., nb.M_VMAX])
    dv_f = np.where(wetf, np.minimum(up(mx[..., nb.M_DV]), fd_max * vmax_f), 0.0)
    tmax_c = mx[..., nb.M_TMAX]
    arr_c = a["arr"].reshape(nyc, nxc, t_.m).astype(np.float64)
    rank = t_.rank[:nyf, :nxf]
    jj = np.repeat(np.arange(nyc), r)[:nyf][:, None]
    ii = np.repeat(np.arange(nxc), r)[:nxf][None, :]
    arr_f = arr_c[np.broadcast_to(jj, (nyf, nxf)), np.broadcast_to(ii, (nyf, nxf)), rank]
    arr_ok = d.valid & (arr_f >= 0.0)
    dio._write_asc(root + ".max", np.where(d.valid, fd_max, NODATA), xll, yll, dxf)
    dio._write_asc(root + ".maxVc", np.where(d.valid, vmax_f, NODATA), xll, yll, dxf)
    dio._write_asc(root + ".maxDV", np.where(d.valid, dv_f, NODATA), xll, yll, dxf)
    dio._write_asc(root + ".inittm", np.where(arr_ok, arr_f / 3600.0, NODATA), xll, yll, dxf,
                   fmt="%.4f")
    tm_f = up(tmax_c)
    dio._write_asc(root + ".maxtm", np.where(d.valid & wetf & (tm_f >= 0.0), tm_f / 3600.0, NODATA),
                   xll, yll, dxf, fmt="%.4f")
    dio._write_asc(root + ".mxe", np.where(d.valid & wetf, up(eta_max), NODATA), xll, yll, dxf)
    ds_info = None
    if d.downscale:
        # 14.2.0: the peak surface laid over the fine terrain (downscale.py); the coarse model's
        # own wet pixels (wetf) seed the connectivity filter
        ytop = yll + nyf * dxf
        dsd, dsw, ds_info = dsc.downscale(
            np.where(wet_c, eta_max, np.nan), np.where(d.valid, zf, np.nan), xll_c=xll,
            ytop_c=ytop, dxc=t_.dx, xll_f=xll, ytop_f=ytop, dxf=dxf, method=d.downscale,
            grow_cells=d.ds_grow, native_wet=d.valid & wetf, h_dry=H_DRY, valid=d.valid)
        dio._write_asc(root + ".ds.max", np.where(d.valid, dsd, NODATA), xll, yll, dxf)
        dio._write_asc(root + ".ds.mxe", np.where(d.valid & np.isfinite(dsw), dsw, NODATA),
                       xll, yll, dxf)
        say("NIT downscale ({}): {:.1f} wet ha on the fine terrain against {:.1f} ha in .max "
            "({:.1f} s).".format(d.downscale, ds_info["wet_area_m2"] / 1e4,
                                 ds_info["native_wet_area_m2"] / 1e4, ds_info["seconds"]))
    hmax_c = mx[..., nb.M_H]
    if d.coarse_out:
        dio._write_asc(root + ".coarse.max", np.where(ok, hmax_c, NODATA), xll,
                       yll + nyf * dxf - nyc * dxc, dxc)
        dio._write_asc(root + ".coarse.inittm", np.where(ok & (arr_c[..., 0] >= 0),
                       arr_c[..., 0] / 3600.0, NODATA), xll, yll + nyf * dxf - nyc * dxc, dxc,
                       fmt="%.4f")
    vol = m.volume()
    wall = time.time() - t_start
    stats = {"engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
             "precision": pr.name(m.real),
             "scheme": "nit", "subgrid_r": r, "face_rule": d.rule, "theta_min": d.theta_min,
             "slope_gate": list(d.slope_gate) if d.slope_gate else None,
             "conv_levels": d.conv_levels, "depth_floor": bool(d.depth_floor), "coarse_cells": nyc * nxc,
             "fine_cells": nyf * nxf, "steps": st["steps"], "batches": st["batches"],
             "sim_time_s": t, "wall_s": round(wall, 2), "injected_m3": tot["vin"],
             "outflow_m3": tot["vout"], "rain_m3": tot["vrain"], "clipped_m3": tot["clip"],
             "final_volume_m3": vol, "start_volume_m3": vol0,
             "mass_error_m3": vol - (vol0 + tot["vin"] - tot["vout"] - tot.get("runon", 0.0) + tot.get("ret", 0.0)),
             "min_dt_s": st["min_dt"], "last_dt_s": st["last_dt"],
             "max_depth_coarse_m": float(hmax_c.max()) if hmax_c.size else 0.0,
             "max_velocity_mps": float(mx[..., nb.M_VMAX].max()) if hmax_c.size else 0.0,
             "auto_crests": m.records.get("auto_crests", "off"),
             "sinuosity": m.records.get("sinuosity", "off"),
             "sub_n": m.records.get("sub_n", "off"), "downscale": ds_info or "off",
             "notes": d.notes}
    if lo is not None:
        dio._write_asc(root + ".infil", np.where(d.valid, lo.lost, NODATA), xll, yll, dxf,
                       fmt="%.4f")
        stats["rain_gross_m3"] = tot["rain_gross"]
        stats["loss_m3"] = tot["loss"]
        if lo.runon:
            stats["runon_m3"] = tot["runon"]
        if lo.returns:
            stats["return_m3"] = tot["ret"]
            stats["soil_store_m3"] = float(lo.stored()[d.valid].sum()) * dxf * dxf
        if lo.melt is not None:
            stats["melt_m3"] = tot["melt"]
            if lo.has_swe():
                dio._write_asc(root + ".swe", np.where(d.valid, lo.swe, NODATA), xll, yll, dxf,
                               fmt="%.4f")
        stats["losses"] = lo.summary()
    if m.culverts:
        cv.write_series(root, m.culverts, culvert_rows)
        stats["culverts"] = cv.summary(m.culverts, m.culvert_state(), say,
                                       m.culvert_cuts())
        stats.update(cv.cut_warnings(stats["culverts"]))       # run.json
    if m.bridges:
        stats["bridges"] = br.summary(m.bridges, m.bridge_settings, say)
    if struct_on:
        stc.write_series(root, m.structures, struct_rows, [lk.c.name for lk in m.culverts])
        peaks = [max([abs(r[1][k]) for r in struct_rows] or [0.0])
                 for k in range(len(m.structures.rows))]
        stats["structures"] = stc.summary(m.structures, peaks, say)
        if m.structures.warnings:
            stats["structure_warnings"] = list(m.structures.warnings)     # run.json
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    if ck is not None:
        stats.update(ck.stats())
    if trk is not None:
        stats.update(trk.finish(root))
    say("Boann NIT ({}, {}): r = {}, {} coarse cells ({}x fewer), {} steps, {:.2f} h in {:.1f} min; "
        "volume error {:.3g} m3 of {:.4g} m3 in.".format(
            bk.kind, bk.device, r, nyc * nxc, r * r, st["steps"], t / 3600.0, wall / 60.0,
            stats["mass_error_m3"], tot["vin"]))
    return stats


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="boann.engine_nit")
    ap.add_argument("par")
    ap.add_argument("-backend", default="auto", choices=["auto", "metal", "cpu", "opencl"])
    ap.add_argument("-v", action="store_true")
    ns = ap.parse_args(argv)
    stats = run_par(ns.par, backend=ns.backend, log=(print if ns.v else None))
    for k, v in stats.items():
        print("  {:16s} {}".format(k, v))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
