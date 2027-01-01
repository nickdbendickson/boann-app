"""Boann, sub-grid finite volume: the HLLC shock-capturing scheme (engine_fv.py) run on a COARSE
grid whose cells each keep their r x r fine (LiDAR) sub-cells as stage tables (subgrid.py). A coarse
cell conveys and stores the channel a flat coarse cell would lose, so the run is r*r cheaper than a
fully-resolved run yet still produces a fine-resolution inundation map.

Integration model (so it consumes an ordinary Runner deck unchanged):
  - the deck DEM is treated as the FINE (LiDAR) grid;
  - a 'subgrid <r>' keyword in the .par sets the coarsening factor; the solver runs on a grid of
    dx * r cells built from the fine DEM as sub-grid tables (kernels_subfv.metal / subfv_hllc_ref.py);
  - every output raster is downscaled back to the deck's native (fine) resolution with
    subgrid.fine_depth, so Hazard / Screening read them exactly as from any other engine.

The per-cell state is water VOLUME V and the two momenta; the shared deck reader, the .mass writer,
the batching and the max-raster outputs are the engine_fv.py machinery. float32 on
the GPU; volumes summed in float64 on the host.

Run it alone:  python -m metalflood.engine_subfv run.par [-backend metal|cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import deckio as bl
from . import precision as pr
from . import backends as be
from . import autocrest as atc
from . import bc9
from . import breakline as brk
from . import bridge as brg
from . import culvert as cv
from . import structure as stc
from . import subfv_backend as sb
from . import subgrid as sg
from . import fvdeck as mfe
from . import engine_fv as mff

NAME = "Boann, sub-grid finite volume (coarse HLLC with LiDAR sub-cells, on the GPU via Metal)"
VERSION = "0.6.2"   # 0.6.2 (Boann 17.1.1): about a third of the memory on a large fine grid (grids filled in place and let go once read, tables and level look-up some rows at a time, result grids written one at a time); every result file is the same.
# was: VERSION = "0.6.1"   # 0.6.1 (Boann 17.0.5): the outflow floor of a FREE edge stops at the wave speed; a flood that still sped up there left a false spike behind the edge.
# was: VERSION = "0.6.0"   # 0.6.0 (Boann 17.0.0): FREE is taken per edge cell, links that share a cell are held to the water it has; 0.5.1 (Boann 16.0.2): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt_sub), so the first step of an inflow on dry ground no longer stands the water of a whole initial_tstep up in the source cell.
# was: VERSION = "0.5.0"    # 0.5.0 (Boann 14.17.0): a breakline can carry its own weir coefficient (`weir_c`, or `breakline_weir_c` for the deck; breakline.py). Where that cap binds, the upstream cell keeps the full water pressure on the crest. Off by default: without it every result is bit for bit as before.
# was: VERSION = "0.4.1"   # 0.4.1 (Boann 14.14.1): reports initial_volume_m3 (see engine_fv 0.15.1); no computed result moves. 0.4.0 (Boann 14.11.0): weirs / roads / gates / pumps, culverts, bridges and breaklines on the coarse grid (no existing result moves). 0.3.0 (Boann 14.0.0): FREE edge face against a ghost on the falling ground, floor capped by the bed fall (results move at FREE edges)
G = bl.G
NODATA = bl.NODATA
DRY_M = bl.DRY_M
BATCH_STEPS = mff.BATCH_STEPS
DEFAULT_R = 4
MAX_R = 8                                   # kernel per-cell scratch cap (MF_MSUB = r*r <= 64)

EngineError = bl.EngineError
Cancelled = bl.Cancelled

S_T, S_DT, S_WMAX = mff.S_T, mff.S_DT, mff.S_WMAX
S_MINDT, S_STEPS = mff.S_MINDT, mff.S_STEPS
S_VIN, S_VOUT, S_CLIP, S_QIN, S_QOUT, S_LASTDT = (
    mff.S_VIN, mff.S_VOUT, mff.S_CLIP, mff.S_QIN, mff.S_QOUT, mff.S_LASTDT)
MF_FIX = mff.MF_FIX
_f, _setf = mfe._f, mfe._setf


class Deck(mfe.Deck):
    """An ordinary Runner deck, plus the sub-grid coarsening factor r (deck keyword 'subgrid')."""

    AUTOCREST = False        # the engine puts them on the coarse faces, not on the deck's own grid

    def __init__(self, par_path):
        super().__init__(par_path)
        r = int(self.par.get("subgrid", DEFAULT_R))
        if r < 1 or r > MAX_R:
            raise EngineError("subgrid r must be between 1 and {} (got {})".format(MAX_R, r))
        self.subgrid_r = r
        self.wd = os.path.dirname(os.path.abspath(par_path))


class Engine:
    def __init__(self, deck, backend, lean=False):
        """lean: the deck's own ground, roughness and start-depth grids are let go (set to None)
        as soon as the engine has taken them over, so a large 2 m grid is not held twice. The
        ground stays in dem_fine. No result depends on it (Boann 17.1.1)."""
        self.d = d = deck
        self.b = backend
        r = self.r = d.subgrid_r
        nyf, nxf = d.ny, d.nx
        self.nyf, self.nxf = nyf, nxf
        # pad the fine grid up to a whole multiple of r (pad = dry, invalid, high ground)
        nyp = ((nyf + r - 1) // r) * r
        nxp = ((nxf + r - 1) // r) * r
        self.nyp, self.nxp = nyp, nxp
        # Boann 17.1.1: the grids are filled in place and let go once read, and the tables are
        # built some rows at a time (subgrid.row_chunks). A 2 m grid of a long valley has over a
        # hundred million cells, and every spare copy of it is a gigabyte.
        hi = (float(np.max(d.z, where=d.valid, initial=-np.inf)) + 1000.0 if d.valid.any()
              else 1000.0)
        dem = np.full((nyp, nxp), hi)
        np.copyto(dem[:nyf, :nxf], d.z, where=d.valid)
        if (nyp, nxp) == (nyf, nxf) and d.n.dtype == np.float64:
            nn = d.n                                       # no padding: read as it is
        else:
            nn = np.full((nyp, nxp), 0.03)
            nn[:nyf, :nxf] = d.n
        vpad = np.zeros((nyp, nxp), bool)
        vpad[:nyf, :nxf] = d.valid
        nyc, nxc = nyp // r, nxp // r
        dxf = d.dx
        # initial volume: the fine start water placed in each coarse cell (asub = dxf^2)
        v0 = np.zeros((nyc, nxc))
        if d.h0.any():
            h0p = np.zeros((nyp, nxp))
            np.copyto(h0p[:nyf, :nxf], d.h0, where=d.valid)
            v0 = (dxf * dxf) * h0p.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
            del h0p
        if lean:
            d.n = d.h0 = None
        self.dem_fine = dem
        dxc = dxf * r
        self.dxc = dxc
        # fine_shape: the open-edge profiles come from the deck's true last row / column, not the pad
        t = self.t = sg.build_from_fine(dem, nn, dxc, r, fine_shape=(nyf, nxf), csum=False)
        del nn
        self.nyc, self.nxc = nyc, nxc
        # a coarse cell is active if any of its fine sub-cells is valid
        okc = vpad.reshape(nyc, r, nxc, r).any(axis=(1, 3))
        self.okc = okc
        self.share = vpad.reshape(nyc, r, nxc, r).mean(axis=(1, 3))    # of the cell, inside the grid
        zfx, nf2x, zfy, nf2y = sg.all_faces(t)
        t.zfx = t.nf2x = t.zfy = t.nf2y = None      # the all-faces copies are the ones used from here
        # a side that is FREE on some cells only: the others' sub-edges stand as high as a NoData
        # cell's do (hi), so the coarse edge face passes water over its FREE sub-edges alone
        for side, shut in mfe.shut_cells(d).items():
            prof = {"W": zfx[:, 0], "E": zfx[:, nxc], "N": zfy[0], "S": zfy[nyc]}[side]
            for k in np.flatnonzero(shut):
                prof[k // r, k % r] = hi
        # culverts, pumps, bridges, breaklines and weirs / roads / gates on the coarse grid
        self.notes = []
        self._place(d, t, okc)
        if atc.asked(d.par):
            # automatic crests (autocrest.py): where the lowest pass between two coarse cells stands
            # over the lowest sub-edge between them
            try:
                self.crest = atc.load(d.par, d.wd, self.cgrid, t.zbed, self.crest,
                                      base=(zfx.min(axis=2), zfy.min(axis=2)),
                                      notes=d.breakline_warnings)
            except brk.BreaklineError as e:
                raise EngineError(str(e))
            except (OSError, ValueError) as e:
                raise EngineError("cannot read the autocrest DEM: {}".format(e))
        if lean:
            d.z = None                                # dem_fine holds the ground from here
        if self.crest:
            # a breakline face is reconstructed on its crest: each sub-edge's sill is raised to it
            # (FV1's Audusse crest reconstruction per sub-edge; the cells' bed source sees it too)
            for (ax, f), zc in self.crest.items():
                if (ax, f) in self.sface:
                    continue                  # a weir / road / gate there wins (structure.py)
                if ax == 0:
                    rr, cc = divmod(f, nxc + 1)
                    zfx[rr, cc, :] = np.maximum(zfx[rr, cc, :], zc)
                else:
                    rr, cc = divmod(f, nxc)
                    zfy[rr, cc, :] = np.maximum(zfy[rr, cc, :], zc)
        # gate openings (structure.py): one series each after the inflow series (heights)
        self.series = list(d.series)
        gate_series = {}
        if self.structures is not None:
            for s in self.structures.rows:
                if s.kind == "gate":
                    op = s.opening
                    ts, vs = ((list(op.ts), list(op.vs)) if hasattr(op, "ts")
                              else ([0.0], [float(op)]))
                    gate_series[id(op)] = len(self.series)
                    self.series.append(("gate " + s.name, ts, vs))
        # the inflow is read at a solver step's end, a gate's opening at its start
        n_in = len(d.series)
        inflow, t_in = mfe.step_knots(self.series[:n_in], late=True, gap=d.dt0,
                                       real=backend.spec.real)
        gates, t_gate = mfe.step_knots(self.series[n_in:], gap=d.dt0, real=backend.spec.real)
        self.series, self.steps = inflow + gates, np.union1d(t_in, t_gate)
        n_values = sum(len(s[1]) for s in self.series)
        n_src = len(d.src_cells)
        # each fine source cell's coarse cell (several in one cell just accumulate)
        src_at = [(rr // r) * nxc + cc // r for rr, cc, _k in d.src_cells]
        cpack = None
        if self.culverts:
            cpack = cv.kernel_pack(self.culverts, self.cgrid, self.culvert_settings, n_src + 1,
                                   points=src_at)
        bblock, bbits = np.zeros(0), []
        if self.bridges:
            bblock, bbits = brg.kernel_pack(self.bridges, self.bridge_settings)
        zblock, zbits, n_slaw = np.zeros(0), [], 0
        if self.structures is not None and self.structures.faces:
            zblock, zbits = stc.crest_pack(self.crest, self.structures, nxc,
                                           lambda op: gate_series[id(op)])
            n_slaw = len(self.structures.rows)
        elif self.crest:
            zblock, zbits = brk.kernel_pack(self.crest, nxc)
        cblock = cpack[3] if cpack is not None else np.zeros(0)
        side = bool(bbits or zbits)
        layout = sb.subfv_buffer_layout(nyc, nxc, n_src, len(self.series), n_values, r,
                                        n_culv_src=len(cpack[0]) if cpack is not None else 0,
                                        n_cblock=cblock.size + bblock.size + zblock.size,
                                        side=side,
                                        n_share=cv.share_words(cblock, len(self.culverts)))
        a = self.a = backend.allocate(layout)
        a["s"][:] = t.s.reshape(-1)
        a["nc2"][:] = (t.ncell ** 2).reshape(-1)
        a["ok"][:] = okc.reshape(-1).astype(np.uint8)
        a["zfx"][:] = zfx.reshape(-1)
        a["nf2x"][:] = nf2x.reshape(-1)
        a["zfy"][:] = zfy.reshape(-1)
        a["nf2y"][:] = nf2y.reshape(-1)
        a["eta"][:] = t.zbed.reshape(-1)
        a["hmax"][:] = 0.0
        a["tmax"][:] = NODATA
        a["arr"][:] = NODATA
        del zfx, nf2x, zfy, nf2y
        a["V"][:] = np.where(okc, v0, 0.0).reshape(-1)
        off = 0
        for k, (_, ts, qs) in enumerate(self.series):
            a["ser_off"][k] = off
            a["ser_t"][off:off + len(ts)] = ts
            a["ser_q"][off:off + len(ts)] = qs
            off += len(ts)
        a["ser_off"][len(self.series)] = off
        self.c_state, self.c_block = [], cblock
        if cpack is not None:
            cells, _kinds, _ci, block = cpack
            cb = n_src + 1
            a["s_cell"][cb - 1] = n_values                 # the culvert block's offset in ser_q
            a["s_cell"][cb:cb + len(cells)] = cells
            a["ser_q"][n_values:n_values + block.size] = block
            ncell = nyc * nxc
            for k in range(len(self.culverts)):
                w = ncell + int(round(block[k * cv.BLOCK + 13])) - cb    # its first state word
                a["src"][w + 4] = a["src"][w + 5] = -3.0e38
                self.c_state.append(w)
        b0 = n_values + cblock.size
        if bblock.size:
            a["ser_q"][b0:b0 + bblock.size] = bblock
        z0 = b0 + bblock.size
        if zblock.size:
            a["ser_q"][z0:z0 + zblock.size] = zblock
        okb = a["ok"]
        for c, bit in bbits + zbits:                   # on the cell west / north of the face
            okb[c] |= np.uint8(bit)
        for i, (_r, _c, k) in enumerate(d.src_cells):
            a["s_cell"][i] = src_at[i]
            a["s_series"][i] = k
        self.src_rc = (np.array([s[0] // r for s in d.src_cells], int),
                       np.array([s[1] // r for s in d.src_cells], int))
        p = self.p = backend.spec.params_cls()
        p.nx, p.ny = nxc, nyc
        p.free_mask = sum(mfe._FREE_BITS[e] for e in d.free)
        p.n_src, p.n_series = len(d.src_cells), len(self.series)
        p.r, p.m = r, r * r
        p.dx, p.dt0, p.alpha, p.g = dxc, d.dt0, d.cfl, G
        p.dry, p.arr_depth = DRY_M, d.arr_depth
        p.wsub = dxf
        p.n_culv = len(self.culverts)
        p.shared_cells = cv.shared_cells(cblock, p.n_culv)      # backends.draw_plan
        if bbits:
            p.n_bface, p.bbase = len(bbits), b0
        if zblock.size:
            p.n_zface = (zblock.size - n_slaw * stc.SBLK) // brk.BLOCK
            p.zbase = z0
        p.side = int(side)
        # first step's dt: still-water wave speed of the deepest cell
        h0c = self.depth2()
        h0max = float(h0c.max()) if h0c.size else 0.0
        w0 = math.sqrt(G * h0max) if h0max > DRY_M else math.sqrt(G * DRY_M)
        a["st"][S_WMAX] = np.float32(w0).view(np.uint32)

    def _place(self, d, t, okc):
        """Culverts, pumps, bridges, breaklines and face structures on the coarse grid (as NIT
        places them): faces and patches are the coarse grid's, on its bed t.zbed (each cell's
        lowest sub-cell); crests, road crests and culvert fill heights are read on the deck's own
        (fine) DEM. A culvert or pump whose two ends share a coarse cell is left out with a note."""
        nyc, nxc = t.ny, t.nx
        ytop = d.yll + d.ny * d.dx
        cg = self.cgrid = bc9.Grid(nxc, nyc, self.dxc, d.xll, ytop - nyc * self.dxc, okc)
        fine = (d.grid, d.z)
        zb = t.zbed
        par, wd = d.par, d.wd

        def path(key):
            return os.path.join(wd, str(par[key]))

        def has(key):
            return key in par and par[key] is not True

        self.culverts, self.culvert_settings = [], None
        self.bridges, self.bridge_settings = [], None
        self.structures, self.crest, self.sface = None, {}, set()
        try:
            if has("culvertfile"):
                self.culvert_settings, links, notes = cv.load_coarse(
                    path("culvertfile"), d.grid, d.z, cg, zb, par)
                self.culverts += links
                self.notes += notes
            if getattr(d, "structures", None) is not None:
                self.structures = stc.load(path("structurefile"), cg, zb, par, wd,
                                           fine_grid=fine)
                self.sface = set(self.structures.faces)
                pumps, notes = stc.pump_links_coarse(self.structures, cg, zb)
                self.notes += notes
                if pumps and self.culvert_settings is None:
                    self.culvert_settings = cv.Settings.from_par(par)
                self.culverts += pumps
                stc.crossings(self.structures, [lk.c.name for lk in self.culverts])
            if getattr(d, "bridges", None):
                self.bridge_settings, self.bridges = brg.load(path("bridgefile"), cg, zb, par,
                                                              fine=fine)
            if getattr(d, "crest", None):
                # the deck's own load has checked the lines and their heights on the fine grid
                # (fvdeck.Deck); here they are only snapped to the coarse faces
                src = None
                dem = par.get("breaklinedem")
                if dem not in (None, True):
                    src = brk.FineDEM(os.path.join(wd, str(dem)), bl._read_asc)
                width = float(par.get("breakline_width", brk.WIDTH_DEFAULT))
                self.crest = brk.place(brk.read_lines(path("breaklinefile")), cg, zb, src, width,
                                       brk.weir_number(par.get("breakline_weir_c"),
                                                       "breakline_weir_c"),
                                       ext=brk._extent(d.grid))
        except (cv.CulvertError, stc.StructureError, brg.BridgeError, brk.BreaklineError) as e:
            raise EngineError(str(e))
        except OSError as e:
            raise EngineError("cannot read a structure input: {}".format(e))

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert / pump, as the last
        step left them."""
        src = self.a["src"]
        return [tuple(float(x) for x in src[w:w + cv.N_STATE]) for w in self.c_state]

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.a["src"], self.c_state, self.c_block, len(self.culverts))

    def face_q(self):
        """The coarse faces' discharges per metre, (ny, nx + 1) and (ny + 1, nx)."""
        a, nyc, nxc = self.a, self.nyc, self.nxc
        return (np.asarray(a["fxA"], np.float64).reshape(nyc, nxc + 1) / self.dxc,
                np.asarray(a["fyA"], np.float64).reshape(nyc + 1, nxc) / self.dxc)

    def eta2(self):
        V = self.a["V"].reshape(self.nyc, self.nxc)
        e = sg.invert_eta(V, self.t.s, None, self.t.asub)
        return np.where(self.okc, e, self.t.zbed)

    def depth2(self):
        return np.maximum(self.eta2() - self.t.zbed, 0.0)

    def volume(self):
        return float(self.a["V"].sum(dtype=np.float64))

    def batch(self, t, t_event, nsteps, clip):
        """Advance the full coarse grid one batch (no wet-window shrinking; coarse grids are small)."""
        st = self.a["st"]
        p = self.p
        p.r0, p.c0, p.wr, p.wc = 0, 0, self.nyc, self.nxc
        p.t0, p.t_end = t, t_event - t
        p.clip_end = int(bool(clip))
        wm = st[S_WMAX]
        st[:] = 0
        st[S_WMAX] = wm
        _setf(st, S_MINDT, 1e30)
        self.b.run_batch(p, nsteps)
        return {"t_local": _f(st, S_T), "dt": _f(st, S_LASTDT), "steps": int(st[S_STEPS]),
                "min_dt": _f(st, S_MINDT), "vin": _f(st, S_VIN), "vout": _f(st, S_VOUT),
                "clip": int(st[S_CLIP]) * MF_FIX, "qin": _f(st, S_QIN),
                "qout": mfe.booked_out(st, False)}


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", precision=None):
    """Run a .par deck with the sub-grid finite-volume scheme. backend: 'auto', 'metal', 'cpu' or
    'opencl'. precision: 'single' (the default) or 'double' (precision.py)."""
    def say(msg):
        if log:
            log(msg)

    deck = Deck(par_path)
    bl.enforce_si(deck.par, os.path.dirname(os.path.abspath(par_path)))   # SI gate: not CLI-only (L1)
    mfe.refuse_rain(deck, "sub-grid FV")
    mfe.refuse_breach(deck, "sub-grid FV")
    mfe.refuse_levels(deck, "sub-grid FV")
    mfe.refuse_padaptive(deck, "sub-grid FV")
    mfe.refuse_restart(deck, "sub-grid FV", "subfv", say)
    mfe.rough.refuse(deck, "Boann sub-grid FV")
    mfe.rough.refuse_visc(deck.par, "Boann sub-grid FV")
    try:
        bk = be.make_backend(backend, spec=sb.SUBFV_SPEC, log=say,
                             prec=pr.wanted(precision, deck.par))
    except (be.BackendError, ValueError) as e:
        raise EngineError(str(e))
    try:
        return _run(deck, bk, progress, cancel, say)
    except be.AutoGPUError as e:
        say("Intel Arc not used ({}); the CPU build runs instead.".format(e))
    finally:
        bk.close()
    return run_par(par_path, progress, cancel, log, "cpu", precision)


def _run(d, bk, progress, cancel, say):
    eng = Engine(d, bk, lean=True)
    a = eng.a
    r = eng.r
    nyf, nxf = eng.nyf, eng.nxf
    dx = d.dx
    xll, yll = d.xll, d.yll
    root = d.root
    sim, massint, saveint = d.sim, d.massint, d.saveint

    def fine_depth_now():
        """Current water depth downscaled to the fine grid, cropped to the deck extent."""
        fd = sg.fine_depth(eng.eta2(), eng.dem_fine, r)
        return fd[:nyf, :nxf]

    mass_f = open(root + ".mass", "w")
    mass_f.write("Time         Tstep      MinTstep   NumTsteps    Area         Vol         "
                 "Qin         Hds        Qout          Qerror         Verror       "
                 "Rain-Inf+Evap\n")

    t = 0.0
    steps, min_dt, last_dt = 0, 1e9, d.dt0
    mean_dt = d.dt0
    next_mass = massint
    snap_k = 0
    tally = mfe.Tally()
    next_snap = 0.0 if 0.0 < saveint <= sim else None
    vol0 = eng.volume()
    vin = vout = clip = 0.0
    qin = qout = 0.0
    batches = 0
    t_start = time.time()
    last_prog = t_start

    def write_mass(tt):
        vol = eng.volume()
        verr = vol - (vol0 + vin - vout)
        # the mean since the last row: the kernels clear the step's own rate before it can be read
        span = tt - write_mass.last_t
        qout = (vout - write_mass.last_out) / span if span > 0 else 0.0
        area = float(eng.share[eng.depth2() > DRY_M].sum()) * eng.dxc * eng.dxc
        mass_f.write("{:<12.3f} {:<10.4f} {:<10.4f} {:<12d} {:<12.1f} {:<12.3f} {:<12.4f} "
                     "{:<10.4f} {:<13.4f} {:<14.6f} {:<12.4f} {:<12.4f}\n".format(
                         tt, last_dt, min_dt if steps else last_dt, steps, area, vol, qin,
                         0.0, qout, 0.0, verr - write_mass.last_err, 0.0))
        write_mass.last_err = verr
        write_mass.last_out = vout
        write_mass.last_t = tt
        mass_f.flush()
    write_mass.last_err = write_mass.last_out = 0.0
    write_mass.last_t = 0.0

    for note in eng.notes:
        say(note)
    culvert_rows = []
    struct_rows = []
    struct_on = eng.structures is not None and bool(eng.structures.rows)

    def write_rows(tt):
        if eng.culverts:
            culvert_rows.append([tt] + [v for c in eng.culvert_state() for v in c[:3]])
        if struct_on:
            qx, qy = eng.face_q()
            struct_rows.append([tt, stc.face_flows(eng.structures, qx, qy, eng.dxc),
                                [c[0] for c in eng.culvert_state()] if eng.culverts else []])

    try:
        while t < sim - 1e-6:
            if cancel and cancel():
                raise Cancelled("cancelled")
            if next_snap is not None and t >= next_snap - 1e-6:
                bl._write_asc("{}-{:04d}.wd".format(root, snap_k), fine_depth_now(), xll, yll, dx)
                snap_k += 1
                next_snap = snap_k * saveint if snap_k * saveint <= sim + 1e-9 else None
            t_event = min(sim, next_mass, next_snap if next_snap is not None else sim,
                          mfe.next_step(eng.steps, t))         # its solver steps end on t_event
            want = int(math.ceil((t_event - t) / max(mean_dt, 1e-3))) + 1
            n = max(1, min(BATCH_STEPS, want))
            out = eng.batch(t, t_event, n, False)
            batches += 1
            if out["steps"]:
                vin += out["vin"]; vout += out["vout"]; clip += out["clip"]
                tally.took(out)
                steps += out["steps"]
                min_dt = min(min_dt, out["min_dt"])
                last_dt = out["dt"]
                qin, qout = out["qin"], out["qout"]
                mean_dt = out["t_local"] / out["steps"]
            if not out["steps"] and out["t_local"] < (t_event - t) - 2e-3:
                raise EngineError("Boann (sub-grid FV) made no progress at t = {:.1f} s".format(t))
            rest = (t_event - t) - out["t_local"]
            if 0.0 < rest <= mfe.UNRUN:
                tally.passed(rest, t_event, massint=next_mass, saveint=next_snap)
            t += out["t_local"]
            if (t_event - t) <= 2e-3:
                t = max(t, t_event)
            if t >= next_mass - 1e-6:
                write_mass(t)
                write_rows(t)
                next_mass += massint
            now = time.time()
            if progress and now - last_prog > 2.0:
                progress(t, sim)
                last_prog = now
        if write_mass.last_t < t - 1e-6:
            write_mass(t)
            write_rows(t)
        if next_snap is not None and t >= next_snap - 1e-9:
            bl._write_asc("{}-{:04d}.wd".format(root, snap_k), fine_depth_now(), xll, yll, dx)
    finally:
        mass_f.close()

    # downscale the time-maxima to the deck's native (fine) resolution. One grid at a time, masked
    # in place and let go once written (Boann 17.1.1): six fine grids held together were the
    # largest memory of the whole run.
    valid = d.valid
    nyc, nxc = eng.nyc, eng.nxc
    cells = nyc * nxc

    def coarse(x):
        return x.reshape(nyc, nxc).astype(np.float64)

    def up(x):
        return np.repeat(np.repeat(x, r, axis=0), r, axis=1)[:nyf, :nxf]

    def put(ext, g, mask, fmt="%.3f"):
        np.copyto(g, NODATA, where=~mask)                # g is this call's own grid
        bl._write_asc(root + ext, g, xll, yll, dx, fmt=fmt)

    eta_max_c = coarse(a["hmax"]) + eng.t.zbed            # max water-surface elevation per coarse cell
    fd_max = sg.fine_depth(eta_max_c, eng.dem_fine, r)[:nyf, :nxf]
    wetf = fd_max > DRY_M
    wet = valid & wetf
    bl._write_asc(root + ".max", np.where(valid, fd_max, NODATA), xll, yll, dx)
    vmax_c = coarse(a["vmax"][:cells])
    put(".maxVc", up(vmax_c), valid)
    dv_f = up(coarse(a["vmax"][cells:]))
    for i0, i1 in sg.row_chunks(nyc, nxc * r * r):       # dv = min(peak d x v, peak d x peak v)
        f0, f1 = i0 * r, min(i1 * r, nyf)
        if f0 >= f1:
            break
        v = np.repeat(np.repeat(vmax_c[i0:i1], r, axis=0), r, axis=1)[:f1 - f0, :nxf]
        np.minimum(dv_f[f0:f1], fd_max[f0:f1] * v, out=dv_f[f0:f1])
    np.copyto(dv_f, 0.0, where=~wetf)
    put(".maxDV", dv_f, valid)
    del dv_f, vmax_c
    put(".inittm", sg.fine_arrival(a["arr"], eng.dem_fine, nyc, nxc, r)[:nyf, :nxf], wet,
        "%.4f")                                          # per fine pixel (7.0.0)
    put(".maxtm", up(coarse(a["tmax"])), wet, "%.4f")
    put(".mxe", eng.dem_fine[:nyf, :nxf] + fd_max, wet)   # dem_fine is the deck's ground where valid
    del fd_max, wetf, wet

    vol = eng.volume()
    wall = time.time() - t_start
    stats = {"engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
             "precision": pr.name(bk.spec.real),
             "scheme": "subfv", "subgrid_r": r, "coarse_cells": eng.nyc * eng.nxc,
             "fine_cells": nyf * nxf, "steps": steps, "batches": batches, "sim_time_s": t,
             "wall_s": round(wall, 2), "injected_m3": vin, "outflow_m3": vout,
             "initial_volume_m3": vol0,   # Boann 14.14.1: see engine_fv.py
             "final_volume_m3": vol, "mass_error_m3": vol - (vol0 + vin - vout), "clipped_m3": clip}
    stats.update(tally.stats(d, t))
    stats["outflow_rounding_m3"] = mfe.outflow_rounding(d, t, bk.spec.real)
    if eng.notes:
        stats["notes"] = list(eng.notes)
    if eng.culverts:
        cv.write_series(root, eng.culverts, culvert_rows)
        stats["culverts"] = cv.summary(eng.culverts, eng.culvert_state(), say,
                                       eng.culvert_cuts())
        stats.update(cv.cut_warnings(stats["culverts"]))       # run.json
    if eng.bridges:
        stats["bridges"] = brg.summary(eng.bridges, eng.bridge_settings, say)
    if struct_on:
        stc.write_series(root, eng.structures, struct_rows, [lk.c.name for lk in eng.culverts])
        peaks = [max([abs(rw[1][k]) for rw in struct_rows] or [0.0])
                 for k in range(len(eng.structures.rows))]
        stats["structures"] = stc.summary(eng.structures, peaks, say)
        if eng.structures.warnings:
            stats["structure_warnings"] = list(eng.structures.warnings)     # run.json
    # breaklines: the crest faces on the coarse grid (their rise over the coarse cells' lowest
    # sub-cells); breakline.load's warnings from the deck go into the run record, as on the other
    # engines
    bw = list(getattr(d, "breakline_warnings", None) or [])
    if eng.crest or bw:
        stats["breaklines"] = brk.summary(eng.crest, eng.t.zbed, eng.nxc, eng.dxc)
        if bw:
            stats["breaklines"]["warnings"] = bw          # outputs.manifest_warnings: run.json
    # where the time went (backends.Profile); timing only, no result depends on it
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    say("Boann, sub-grid FV ({}, {}): r={}, {} coarse cells ({}x fewer), {} steps, {:.2f} h in "
        "{:.1f} min; volume error {:.3g} m3 of {:.4g} m3 injected.".format(
            bk.kind, bk.device, r, eng.nyc * eng.nxc, r * r, steps, t / 3600.0, wall / 60.0,
            stats["mass_error_m3"], vin))
    return stats


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="metalflood.engine_subfv")
    ap.add_argument("par")
    ap.add_argument("-backend", default="auto", choices=["auto", "metal", "cpu", "opencl"])
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    stats = run_par(a.par, backend=a.backend, log=(print if a.v else None))
    for k, v in stats.items():
        print("  {:16s} {}".format(k, v))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
