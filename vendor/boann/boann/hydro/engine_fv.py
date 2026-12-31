"""Boann, shock-capturing: the HLLC finite-volume solver. The same .par deck and result files as the
local-inertial engine (engine.py), but run with the well-balanced HLLC finite-volume scheme of
kernels_fv.metal. It resolves hydraulic jumps and dam-break fronts the diffusive ACC scheme
smooths, at the cost of a shorter time step (CFL on |u|+c, not sqrt(g h)).

Selected by a 'fv' keyword in the .par file, or by calling run_par here directly. Everything
outside the per-cell state - the deck reader, the .mass/.max/.discharge writers, the batching and
windowing - is shared with engine.py. Arithmetic is float32 (Apple GPUs have no float64); the bed
is stored relative to the lowest cell and volumes are summed in float64 on the host.

Run it alone:  python -m metalflood.engine_fv run.par [-backend metal|cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import deckio as bl
from . import precision as pr
from . import backends as be
from . import breakline as brk
from . import bridge as brg
from . import culvert as cv
from . import structure as stc
from . import restart
from . import roughness as rough
from . import tracker
from . import fvdeck as mfe
from .fvdeck import Deck, _f, _setf

NAME = "Boann, shock-capturing (HLLC finite volume, on the GPU via Metal)"
VERSION = "0.18.2"    # 0.18.2 (Boann 17.0.5): the outflow floor of a FREE edge stops at the wave speed; a flood that still sped up there left a false spike behind the edge.
# was: VERSION = "0.18.1"    # 0.18.1 (Boann 17.0.1): a water level that stands above the conjugate depth of water running out supercritically comes in against it (mf_ghost_level); it was ignored.
# was: VERSION = "0.18.0"   # 0.18.0 (Boann 17.0.0): FREE is taken per edge cell, links that share a cell are held to the water it has, a breach cuts the breaklines on its notch; 0.17.1 (Boann 16.0.2): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt), so the first step of an inflow on dry ground no longer stands the water of a whole initial_tstep up in the source cell; on a FREE edge whose ground falls outward, the outflow speed there too.
# was: VERSION = "0.17.2"   # 0.17.2 (Boann 16.1.7): water comes in through a water-level edge no faster than the level's own wave speed (mf_ghost_level); it came in faster at every step where the water inside ran off fast.
# was: VERSION = "0.17.1"   # 0.17.1 (Boann 16.0.2): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt), so the first step of an inflow on dry ground no longer stands the water of a whole initial_tstep up in the source cell; on a FREE edge whose ground falls outward, the outflow speed there too.
# was: VERSION = "0.17.0"    # 0.17.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.16.0"    # 0.16.0 (Boann 14.17.0): a breakline can carry its own weir coefficient (`weir_c`, or `breakline_weir_c` for the deck; breakline.py). Where that cap binds, the upstream cell keeps the full water pressure on the crest. Off by default: without it every result is bit for bit as before.
# was: VERSION = "0.15.2"    # 0.15.2 (Boann 14.16.4): wet-window fix: on a GPU a SIMD group reported its wet cells only when its first cell was wet, so in a flood a few cells wide the run window could stop growing and the water past it was lost. CPU-build results do not move.
# was: VERSION = "0.15.1"    # 0.15.1 (Boann 14.14.1): reports initial_volume_m3, so post_run never has to infer the starting volume from the first .mass row (an inference with no run-on term, which read a run-on run's soaked water as a negative starting volume and reported a -100% cumulative error); no computed result moves. 0.15.0 (Boann 14.7.0): the FV1 culverts run as two kernels, k_culv_rate (one thread per culvert, parallel) and k_culv_apply (one thread, deck order), instead of one serial loop inside k_begin_fv; bit for bit the old loop (CPU float64 / float32, every result grid byte-identical; Metal / OpenCL by the kit), no result moves. 0.14.0 (Boann 14.6.0): FV1 / DG2 ice cover and depth-varying n (k_ndep_fv / k_ndep_dg2), off by default. 0.13.0 (Boann 14.3.0): FV1 face structures (weirs, roads, gates; pumps; structure.py). 0.12.0 (Boann 14.0.0): the FREE edge holds a river at normal depth (ghost one cell out on the falling ground, floor capped by the bed fall; results move at FREE edges). 0.11.0 (Boann 13.3.0): FV1 run-on infiltration, frozen ground, snowmelt, soil recovery, return flow (losses.py; off by default). 0.10.0 (Boann 11.2.0): FV1 rainfall losses (losses scs / greenampt; off by default, no result moves). 0.9.0 (Boann 11.1.0): FV1 breaklines (breaklinefile; new input, no existing result moves). 0.8.0 (Boann 11.0.0): FV1 bridge cap on the upstream energy level (bridge results move). 0.7.0 (Boann 10.11.0): FV1 bridges (bridgefile; new input, no existing result moves). 0.6.0 (Boann 10.7.0): FV1 culverts (culvertfile; new input, no existing result moves). 0.5.0 (Boann 8.5.0): edge ghost cells restated from the Boann 9 spec; only water-level edges move. 0.4.0 (Boann 6.8.0): water-level (HFIX / HVAR) edge faces (new input, no existing
                      # result moves). 0.3.1: FV1's GPU dry-tile skip (no result moves). 0.3.0 (Runner 3.98.0): FV1 adds
                      # rain on the grid (new input; FV2/DG2 refuse it still). 0.2.0 (Runner 3.93.0):
                      # a face against NoData is a reflecting wall
G = bl.G
DRY_M = bl.DRY_M
NODATA = bl.NODATA
BATCH_STEPS = 64
WINDOW_MARGIN = BATCH_STEPS + 4
# Tiles of 8 cells (backends.TILE), so an off cell is 9 away from every seed. FV1: R = 1, 1-tile
# ring, chunk 8 (9 > 8). FV2 and DG2: two stages and a slope stencil, R = 2, stencil 2; a chunk of
# 3 with the 1-tile ring covers 8 cells. fv2h: R = 1, stencil 1; a chunk of 7 covers 8 cells.
# A 2-tile ring with a chunk of 8 runs more cells on a thin flood, so the shorter chunk is used.
SKIP_CHUNK_FV = 8
SKIP_CHUNK_FV2 = 3
SKIP_CHUNK_FV2H = 7          # one stage: water moves one cell a step, as FV1
SKIP_CHUNK_DG2 = 3

EngineError = bl.EngineError
Cancelled = bl.Cancelled

# state words (kernels_fv.metal): S_WMAX carries the max wave speed, not the max depth
S_T, S_DT, S_WMAX, S_WNEXT, S_VIN, S_VOUT, S_CLIP, S_STEPS, S_MINDT = range(9)
S_RMIN, S_RMAX, S_CMIN, S_CMAX, S_QIN, S_QOUT, S_LASTDT = range(9, 16)
S_RAIN, S_RAIND = 16, 17        # FV1 rainfall: rate this step, depth this batch (mirrors ACC)
MF_FIX = 1.0e-4


class Engine:
    def __init__(self, deck, backend, limiter=None):
        self.d = d = deck
        self.b = backend
        ny, nx = d.ny, d.nx
        # rainfall rides as one more series after the inflow series (index n_series), as in engine.py
        self.zref = float(d.z[d.valid].min()) if d.valid.any() else 0.0
        if getattr(d, "breach", None) is not None:
            self.zref = min(self.zref, d.breach.lowest_final())
        self.series = list(d.series) + ([("rain",) + tuple(d.rain)] if d.rain is not None else [])
        # water-level series (relative to zref) after the inflow and rain series (engine.py)
        wl_base = len(self.series)
        self.series += mfe.wl_series(d, self.zref)
        # gate openings (structure.py): one series each after those (heights, not on the datum)
        self.structures = getattr(d, "structures", None)
        gate_series = {}
        if self.structures is not None:
            for s in self.structures.rows:
                if s.kind == "gate":
                    op = s.opening
                    ts, vs = ((list(op.ts), list(op.vs)) if hasattr(op, "ts")
                              else ([0.0], [float(op)]))
                    gate_series[id(op)] = len(self.series)
                    self.series.append(("gate " + s.name, ts, vs))
        self.series, self.steps = mfe.step_knots(self.series, gap=d.dt0, real=backend.spec.real)
        n_values = sum(len(s[1]) for s in self.series)
        spec = backend.spec.base               # its double twin is the same scheme
        # each 2nd-order scheme needs its own layout: FV2 adds the previous-step state; DG2 stores
        # the three modal coefficients of each conserved variable packed (and their RK2 copy).
        self.is_dg2 = spec is be.DG2_SPEC
        is_fv2 = spec is be.FV2_SPEC
        self.is_one = spec is be.FV2H_SPEC     # FV2 in one stage (solver fv2h)
        self.scheme = ("dg2" if self.is_dg2 else "fv2" if is_fv2 else "fv2h" if self.is_one else "fv")
        lay = (be.dg2_buffer_layout if self.is_dg2 else
               be.fv2_buffer_layout if is_fv2 else
               be.fv2h_buffer_layout if self.is_one else be.fv_buffer_layout)
        n_wl = len(mfe.wl_faces(d))
        # culverts (FV1, FV2, DG2): entries after the sources, the water-level faces, one header word
        self.culverts = list(getattr(d, "culverts", []) or [])
        self.c_state = []
        cpack = None
        if self.culverts:
            cpack = cv.kernel_pack(self.culverts, d.grid, d.culvert_settings,
                                   len(d.src_cells) + n_wl + 1, zshift=self.zref,
                                   points=[r * nx + c for r, c, _k in d.src_cells],
                                   every=d.culvert_settings.drawcap > cv.DRAWCAP)
        # bridges (FV1, FV2, DG2): their block after the culverts' in ser_q, levels on the zref datum
        self.bridges = list(getattr(d, "bridges", []) or [])
        bblock, bbits = np.zeros(0), []
        if self.bridges:
            bblock, bbits = brg.kernel_pack(self.bridges, d.bridge_settings, zshift=self.zref)
        # breaklines (FV1, FV2, DG2): their crest block after the bridges' in ser_q, on the zref datum
        self.crest = brk.CrestFaces(getattr(d, "crest", None) or {})
        zblock, zbits = np.zeros(0), []
        n_slaw = 0
        if self.structures is not None and self.structures.faces:
            # weir / road / gate faces join the crest block, their law rows after it
            zblock, zbits = stc.crest_pack(self.crest, self.structures, nx,
                                           lambda op: gate_series[id(op)], zshift=self.zref)
            n_slaw = len(self.structures.rows)
        elif self.crest:
            zblock, zbits = brk.kernel_pack(self.crest, nx, zshift=self.zref)
        bblock = np.concatenate([bblock, zblock]) if zblock.size else bblock
        n_cb = cpack[3].size if cpack is not None else 0
        # rainfall losses (losses.py): FV1, FV2 and DG2, as rain; n2 carries each cell's share
        self.loss = (self.scheme in ("fv", "fv2", "fv2h", "dg2") and d.rain is not None
                     and getattr(d, "losses", None) is not None)
        kw = {"loss": True} if self.loss else {}
        if mfe.rains(d):
            kw["rain"] = True      # vmax: what rounding leaves over of each depth (mf_add)
        shut = mfe.shut_bytes(d)
        if shut.any():
            kw["part"] = True      # ok: which cells of a side FREE in part are not
        if is_fv2 and bblock.size:
            kw["split"] = True     # FV2: the bridge / structure faces' + side surplus (hs)
        # depth-varying n (roughness.py, Boann 14.6.0): five curve grids after n2's (k_ndep_*)
        self.dn = getattr(d, "depth_n", None)
        if self.dn is not None:
            if self.scheme in ("fv2", "fv2h"):
                rough.refuse(d, "Boann FV2")
            kw["ndep"] = True
        if cpack is not None:
            layout = lay(ny, nx, len(d.src_cells), len(self.series), n_values, n_wl=n_wl,
                         n_culv_src=len(cpack[0]), n_cblock=n_cb + bblock.size,
                         n_share=cv.share_words(cpack[3], len(self.culverts)), **kw)
        elif bblock.size:
            layout = lay(ny, nx, len(d.src_cells), len(self.series), n_values, n_wl=n_wl,
                         n_cblock=bblock.size, **kw)
        else:
            layout = lay(ny, nx, len(d.src_cells), len(self.series), n_values, n_wl=n_wl, **kw)
        a = self.a = backend.allocate(layout)
        a["z"][:] = np.where(d.valid, d.z - self.zref, 0.0).ravel()
        a["n2"][:ny * nx] = (d.n ** 2).ravel()
        if self.loss:
            a["n2"][ny * nx:2 * ny * nx] = 1.0
        ndep = 0
        if self.dn is not None:
            ndep = ny * nx * (2 if self.loss else 1)
            a["n2"][ndep:ndep + 5 * ny * nx] = rough.kernel_grids(self.dn, ny * nx)
        if self.is_dg2:
            # DG2: the cell-average depth is modal coefficient 0; the slopes start at 0 (flat within
            # each cell), which is exact and well balanced for a lake at rest over a piecewise-
            # constant bed. The discharge modes (Uhu, Uhv) start at 0.
            a["Uh"][0::3] = d.h0.ravel()
        else:
            a["h"][:] = d.h0.ravel()
        a["ok"][:ny * nx] = d.valid.ravel()
        a["ok"][ny * nx:] = shut[:a["ok"].size - ny * nx]
        a["hmax"][:] = 0.0
        a["tmax"][:] = NODATA
        a["arr"][:] = NODATA
        off = 0
        for k, (_, ts, qs) in enumerate(self.series):
            a["ser_off"][k] = off
            a["ser_t"][off:off + len(ts)] = ts
            a["ser_q"][off:off + len(ts)] = qs
            off += len(ts)
        a["ser_off"][len(self.series)] = off
        for i, (r, c, k) in enumerate(d.src_cells):
            a["s_cell"][i] = r * nx + c
            a["s_series"][i] = k
        self.wl_rc = mfe.wl_setup(self, d, a, wl_base)
        self.c_rc = (np.zeros(0, int), np.zeros(0, int))
        if cpack is not None:
            cells, _kinds, _ci, block = cpack
            cb = len(d.src_cells) + n_wl + 1
            a["s_cell"][cb - 1] = n_values                 # the culvert block's offset in ser_q
            a["s_cell"][cb:cb + len(cells)] = cells
            a["ser_q"][n_values:n_values + block.size] = block
            tail = ny * nx + (2 * (nx + ny) if n_wl else 0)
            for k in range(len(self.culverts)):
                s0 = int(round(block[k * cv.BLOCK + 13]))      # absolute entry index
                w = tail + s0 - cb
                a["src"][w + 4] = a["src"][w + 5] = -3.0e38
                self.c_state.append(w)
            cells = np.asarray(cells, int)
            self.c_rc = (cells // nx, cells % nx)
        b0 = n_values + n_cb
        if bblock.size:
            a["ser_q"][b0:b0 + bblock.size] = bblock
            okb = a["ok"]
            for c, bit in bbits + zbits:               # on the cell west / north of the face
                okb[c] |= np.uint8(bit)
        if self.is_one:
            # MF_OK_NEAR: a cell that takes in water, and its neighbours, take no half step
            okg = a["ok"][:ny * nx].reshape(ny, nx)
            fed = np.zeros((ny, nx), bool)
            for r, c in [(s[0], s[1]) for s in d.src_cells] + list(zip(*self.c_rc)):
                fed[r, c] = True
            near = fed.copy()
            near[1:] |= fed[:-1]
            near[:-1] |= fed[1:]
            near[:, 1:] |= fed[:, :-1]
            near[:, :-1] |= fed[:, 1:]
            okg[near & (okg != 0)] |= np.uint8(2)
        # first step's dt: the still-water wave speed of the deepest cell (velocities start at 0)
        hgrid = self.h2()
        h0max = float(hgrid.max()) if hgrid.size else 0.0
        w0 = math.sqrt(G * h0max) if h0max > DRY_M else 0.0
        a["st"][S_WMAX] = np.float32(w0).view(np.uint32)
        self.src_rc = (np.array([s[0] for s in d.src_cells], int),
                       np.array([s[1] for s in d.src_cells], int))
        self.breach_rc = ((d.breach.rows, d.breach.cols) if getattr(d, "breach", None) is not None
                          else None)
        p = self.p = backend.spec.params_cls()
        p.nx, p.ny = nx, ny
        p.free_mask = mfe.free_mask(d)
        p.n_src, p.n_series = len(d.src_cells), len(d.series)
        p.n_wl = len(mfe.wl_faces(d))
        p.n_culv = len(self.culverts)
        self.c_block = cpack[3] if cpack is not None else np.zeros(0)
        p.shared_cells = cv.shared_cells(self.c_block, p.n_culv)      # backends.draw_plan
        p.ndep = ndep
        n_bf = len(bbits)
        if n_bf:
            p.n_bface, p.bbase = n_bf, b0
        if zblock.size:
            p.n_zface = (zblock.size - n_slaw * stc.SBLK) // brk.BLOCK
            p.zbase = b0 + n_bf * brg.BLOCK
        # the breaklines the breach cuts, and where their crests are in ser_q
        self.notch_faces = brk.notch_faces(self.crest, getattr(d, "breach", None), nx,
                                           self.structures, getattr(d, "breakline_warnings", None))
        if self.notch_faces is not None:
            self.notch_at = int(p.zbase) + brk.crest_words(zblock, self.notch_faces, p.n_zface)
        p.dx, p.dt0, p.alpha, p.g = d.dx, d.dt0, d.cfl, G
        p.dry, p.arr_depth = DRY_M, d.arr_depth
        p.rain = int(mfe.rains(d))                # FV1 / FV2 / DG2 rainfall (ACC-matched)
        self.rain_area = float(d.valid.sum()) * d.dx * d.dx
        self.gross_area = self.rain_area
        if self.loss and p.rain:
            p.rain = 2                            # rain x each cell's share (kernels_fv / _dg2)
        if self.is_dg2:
            # the DG2 slope limiter: on by default (float32 rest stability), the deck's
            # 'nolimitslopes' or an explicit limiter=False turns it off.
            lim = getattr(deck, "dg2_limiter", True) if limiter is None else bool(limiter)
            p.fric2d = 1 if lim else 0
            self.limiter = bool(lim)
            # DG2 p-adaptivity (Boann p-adaptive DG2): p.maxhflow > 0 turns it on and holds the
            # free-surface-jump threshold (m); p.velmin holds the Froude threshold. Both are unused
            # by the DG scheme otherwise, so this adds no field. Off => maxhflow 0 => uniform DG2.
            self.padapt = bool(getattr(deck, "dg2_padapt", False))
            if self.padapt:
                p.maxhflow = float(getattr(deck, "padapt_deta", 0.005))
                p.velmin = float(getattr(deck, "padapt_fr", 0.25))
                if getattr(deck, "dg2_padapt_all", False):
                    p.velmin = 0.0                   # sentinel: force every wet cell p1 (mf_dg2_front)
                if self.breach_rc is not None and len(self.breach_rc[0]):
                    # mark the terrain-breach cells so k_tseed_dg2 forces their tile on + p1 every
                    # redraw (MF_OK_BREACH = bit 7 of ok, unused by every kernel); a breach cell dry
                    # or sub-threshold at a redraw would otherwise sit first order through the chunk.
                    br, bc = np.asarray(self.breach_rc[0], int), np.asarray(self.breach_rc[1], int)
                    a["ok"][:ny * nx].reshape(ny, nx)[br, bc] |= np.uint8(128)
            if getattr(d, "visc", None) is not None:
                p.visc3d, p.visc2d = d.visc          # Boann 14.6.0 Wu eddy viscosity
        self.win = self._window_from(hgrid > 0)

    def cut_crests(self, notch):
        """Lower the breaklines on the edges of the breach cells to the notch (m, per breach
        cell)."""
        low = self.notch_faces.lower(notch)
        if low.size:
            at = self.notch_at[low]
            self.a["ser_q"][at] = self.notch_faces.z[low] - self.zref
            if self.is_one:
                self._unmark(self.notch_faces.key[low], self.a["ser_q"][at])

    def _unmark(self, key, crest):
        """fv2h: the cells beside a crest face take no half step (mf_plain), so a face whose crest
        (from zref) a breach has cut to the bed loses its mark. It stays cut: the bed beside it
        falls no further than the notch does."""
        f, axis = key >> 1, key & 1
        nx = self.d.nx
        right = np.where(axis == 0, f - f // (nx + 1), f)         # breakline.face_cells
        left = np.where(axis == 0, right - 1, right - nx)
        z = self.a["z"]
        gone = ~(crest > np.maximum(z[left], z[right]))
        if gone.any():
            bit = np.where(axis == 0, brk.OK_CX, brk.OK_CY)[gone].astype(np.uint8)
            np.bitwise_and.at(self.a["ok"], left[gone], ~bit)

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert (levels on the
        deck's datum), as the last step left them."""
        src = self.a["src"]
        out = []
        for w in self.c_state:
            v = [float(x) for x in src[w:w + cv.N_STATE]]
            for k in (1, 2, 4, 5):
                v[k] += self.zref
            out.append(tuple(v))
        return out

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.a["src"], self.c_state, self.c_block, len(self.culverts))

    def set_rain_factor(self, f):
        """Each cell's share of the rain from now on (losses.py), the second grid of n2. The rain
        the kernels add is then their depth x the sum of the valid cells' shares x dx^2."""
        n = self.d.ny * self.d.nx
        self.a["n2"][n:2 * n] = np.asarray(f, np.float64).ravel()
        f32 = self.a["n2"][n:2 * n].reshape(self.d.ny, self.d.nx).astype(np.float64)
        self.rain_area = float(f32[self.d.valid].sum()) * self.d.dx * self.d.dx

    def take_water(self, depth):
        """Take depth (m per cell, at most its water) off the grid, the discharges in proportion
        (the velocity stays); returns what it took (the float32 grid's own difference). DG2: off
        the element average, the depth slopes and every discharge mode keeping the share the
        average keeps (the culvert inlet rule, Boann 14.4.0)."""
        a = self.a
        if self.is_dg2:
            old = np.array(a["Uh"][0::3], np.float64)
            new = np.maximum(old - np.asarray(depth, np.float64).ravel(), 0.0).astype(a["Uh"].dtype)
            keep = np.where(old > 0.0, new.astype(np.float64) / np.where(old > 0.0, old, 1.0), 0.0)
            for name in ("Uh", "Uhu", "Uhv"):
                for m in range(3):
                    if name == "Uh" and m == 0:
                        continue
                    v = np.array(a[name][m::3], np.float64)
                    a[name][m::3] = v * keep
            a["Uh"][0::3] = new
            return (old - new.astype(np.float64)).reshape(self.d.ny, self.d.nx)
        h = a["h"]
        old = np.array(h, np.float64)
        new = np.maximum(old - np.asarray(depth, np.float64).ravel(), 0.0).astype(h.dtype)
        keep = np.where(old > 0.0, new.astype(np.float64) / np.where(old > 0.0, old, 1.0), 0.0)
        hu = np.array(a["hu"], np.float64)
        hv = np.array(a["hv"], np.float64)
        a["h"][:] = new
        a["hu"][:] = (hu * keep).astype(a["hu"].dtype)
        a["hv"][:] = (hv * keep).astype(a["hv"].dtype)
        return (old - new.astype(np.float64)).reshape(self.d.ny, self.d.nx)

    def add_water(self, depth):
        """Put depth (m per cell) on the grid (return flow), the discharges as they are; returns
        what it added (the float32 grid's own difference). DG2: into the element average only,
        the slopes as they are (the culvert outlet rule)."""
        a = self.a
        h = a["Uh"][0::3] if self.is_dg2 else a["h"]
        old = np.array(h, np.float64)
        add = np.where(self.d.valid.ravel(), np.maximum(np.asarray(depth, np.float64).ravel(),
                                                        0.0), 0.0)
        new = (old + add).astype(h.dtype)
        if self.is_dg2:
            a["Uh"][0::3] = new
        else:
            a["h"][:] = new
        return (new.astype(np.float64) - old).reshape(self.d.ny, self.d.nx)

    def h2(self):
        if self.is_dg2:
            return self.a["Uh"][0::3].reshape(self.d.ny, self.d.nx)
        return self.a["h"].reshape(self.d.ny, self.d.nx)

    def _bbox(self, rmin, rmax, cmin, cmax):
        d = self.d
        if d.rain is not None:
            return (0, d.ny, 0, d.nx)        # rain falls on every cell: the window is the grid
        if len(self.src_rc[0]):
            rmin, rmax = min(rmin, self.src_rc[0].min()), max(rmax, self.src_rc[0].max())
            cmin, cmax = min(cmin, self.src_rc[1].min()), max(cmax, self.src_rc[1].max())
        crc = getattr(self, "c_rc", None)
        if crc is not None and len(crc[0]):
            rmin, rmax = min(rmin, int(crc[0].min())), max(rmax, int(crc[0].max()))
            cmin, cmax = min(cmin, int(crc[1].min())), max(cmax, int(crc[1].max()))
        brc = getattr(self, "breach_rc", None)
        if brc is not None and len(brc[0]):
            rmin, rmax = min(rmin, int(brc[0].min())), max(rmax, int(brc[0].max()))
            cmin, cmax = min(cmin, int(brc[1].min())), max(cmax, int(brc[1].max()))
        wrc = getattr(self, "wl_rc", None)
        if wrc is not None and len(wrc[0]):
            rmin, rmax = min(rmin, int(wrc[0].min())), max(rmax, int(wrc[0].max()))
            cmin, cmax = min(cmin, int(wrc[1].min())), max(cmax, int(wrc[1].max()))
        if rmin > rmax:
            return (0, 1, 0, 1)
        m = WINDOW_MARGIN
        return (max(0, rmin - m), min(d.ny, rmax + m + 1),
                max(0, cmin - m), min(d.nx, cmax + m + 1))

    def _window_from(self, wet):
        rows = np.flatnonzero(wet.any(axis=1))
        cols = np.flatnonzero(wet.any(axis=0))
        if not len(rows):
            return self._bbox(1, 0, 1, 0)
        return self._bbox(rows[0], rows[-1], cols[0], cols[-1])

    def batch(self, t, t_event, nsteps, clip, land=False):
        st = self.a["st"]
        r0, r1, c0, c1 = self.win
        p = self.p
        p.r0, p.c0, p.wr, p.wc = r0, c0, r1 - r0, c1 - c0
        nsteps = mfe.set_batch(p, self.d.dt0, t, t_event, nsteps, clip, land)
        wm = st[S_WMAX]
        st[:] = 0
        st[S_WMAX] = wm
        _setf(st, S_MINDT, 1e30)
        st[S_RMIN] = st[S_CMIN] = 0xFFFFFFFF
        chunk = (SKIP_CHUNK_FV if self.scheme == "fv" else
                 SKIP_CHUNK_FV2 if self.scheme == "fv2" else
                 SKIP_CHUNK_FV2H if self.is_one else
                 SKIP_CHUNK_DG2 if self.scheme == "dg2" else 0)
        self.b.run_batch(p, nsteps, chunk)
        out = {"t_local": _f(st, S_T), "dt": _f(st, S_LASTDT), "steps": int(st[S_STEPS]),
               "min_dt": _f(st, S_MINDT), "vin": _f(st, S_VIN), "vout": _f(st, S_VOUT),
               "clip": int(st[S_CLIP]) * MF_FIX, "qin": _f(st, S_QIN),
               # FV2 / DG2 add the free-edge outflow in both SSP-RK2 stages (k_end takes half the
               # sum into VOUT); the .mass Qout is the step's rate, so it takes half too (Boann
               # 8.11.0: it was the two-stage sum, twice the true rate)
               "qout": mfe.booked_out(st, p.rain) * (0.5 if self.scheme in ("fv2", "dg2") else 1.0),
               "vrain": _f(st, S_RAIND) * getattr(self, "rain_area", 0.0),
               "raind": _f(st, S_RAIND)}
        rmin, rmax, cmin, cmax = (int(st[k]) for k in (S_RMIN, S_RMAX, S_CMIN, S_CMAX))
        if out["steps"]:
            self.win = self._bbox(rmin, rmax, cmin, cmax) if rmin <= rmax \
                else self._bbox(1, 0, 1, 0)
        return out


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", order=1,
            limiter=None, precision=None, one_stage=False):
    """Run a .par file with the shock-capturing scheme. backend: 'auto', 'metal', 'opencl' or
    'cpu'. order 1 = first-order HLLC (FV1); order 2 = 2nd-order MUSCL + SSP-RK2 (FV2); order 3 = 2nd-order
    RKDG2 (discontinuous Galerkin). limiter (DG2 only): the local slope limiter; None reads the deck
    (on unless the .par has 'nolimitslopes'), True/False overrides it. precision: 'single' (the default
    for these solvers) or 'double' (precision.py); None reads the deck. one_stage (order 2 only): FV2 with
    one sweep a step (MUSCL-Hancock, solver fv2h) in place of SSP-RK2's two."""
    def say(msg):
        if log:
            log(msg)

    deck = Deck(par_path)
    deck.boann_par_path = os.path.abspath(par_path)     # for tracker.py's case keys
    bl.enforce_si(deck.par, os.path.dirname(deck.boann_par_path))   # SI gate: not CLI-only (L1)
    if int(order) < 3:
        rough.refuse_visc(deck.par, "FV1" if int(order) < 2 else "FV2")
        mfe.refuse_padaptive(deck, "FV1" if int(order) < 2 else "FV2")
    spec = (be.DG2_SPEC if int(order) >= 3 else
            (be.FV2H_SPEC if one_stage else be.FV2_SPEC) if int(order) >= 2 else be.FV_SPEC)
    lim = getattr(deck, "dg2_limiter", True) if limiter is None else bool(limiter)
    try:
        bk = be.make_backend(backend, spec=spec, log=say, prec=pr.wanted(precision, deck.par))
    except (be.BackendError, ValueError) as e:
        raise EngineError(str(e))
    try:
        return _run(deck, bk, progress, cancel, say, limiter=lim)
    except be.AutoGPUError as e:
        say("Intel Arc not used ({}); the CPU build runs instead.".format(e))
    finally:
        bk.close()
    return run_par(par_path, progress, cancel, log, "cpu", order, limiter, precision, one_stage)


def gauge_sections(gauges, ny, nx, dx, xll, yll):
    """[(axis, rows, cols, sign)] of the deck's gauge lines (deckio gauges: (x, y, direction,
    width)) on the grid's faces. An E or W section runs south from the cell holding (x, y) over
    round(width / dx) cells (at least 1) and reads the x faces at that cell's column; an N or S
    section runs east and reads the y faces at that cell's row. A section cell beyond the grid's
    far edge has no face to read and is dropped, so a line that reaches past the edge measures
    each face it crosses once (Boann audit #41: np.clip used to repeat the last in-grid face once
    per such cell, and the fancy-indexed sum then reported up to k times the flux through that
    face). fvdeck refuses a gauge whose line starts off the grid; one anchored on the east
    (c == nx) or south (r == ny) boundary reads that boundary face, which is what the clip on
    c / r below is for."""
    ytop = yll + ny * dx
    out = []
    for gx, gy, dd, w in gauges:
        k = max(1, int(round(w / dx)))
        c = int(np.floor((gx - xll) / dx))
        r = int(np.floor((ytop - gy) / dx))
        if dd in ("E", "W"):
            rows = np.arange(r, r + k)
            rows = rows[(rows >= 0) & (rows < ny)]
            out.append(("x", rows, int(np.clip(c, 0, nx)), 1.0 if dd == "E" else -1.0))
        else:
            cols = np.arange(c, c + k)
            cols = cols[(cols >= 0) & (cols < nx)]
            out.append(("y", int(np.clip(r, 0, ny)), cols, -1.0 if dd == "N" else 1.0))
    return out


def _run(d, bk, progress, cancel, say, limiter=False):
    eng = Engine(d, bk, limiter=limiter)
    a = eng.a
    ny, nx, dx = d.ny, d.nx, d.dx
    xll, yll = d.xll, d.yll
    root = d.root
    sim, massint, saveint = d.sim, d.massint, d.saveint

    gauge_cells = gauge_sections(d.gauges, ny, nx, dx, xll, yll)

    def gauge_q():
        fx = a["fxh"].reshape(ny, nx + 1)
        fy = a["fyh"].reshape(ny + 1, nx)
        out = []
        for kind, ga, gb, sign in gauge_cells:
            q = fx[ga, gb] if kind == "x" else fy[ga, gb]
            out.append(sign * float(np.asarray(q, np.float64).sum()) * dx)
        return out

    def volume():
        return float(eng.h2().sum(dtype=np.float64)) * dx * dx

    def h_out():
        return eng.h2().astype(np.float64)

    mass_f = dis_f = br = trk = None     # cleanup paths below must never see an unbound name
    try:
        # the restart file and the NetCDF it counts are read, or refused, before a log is emptied
        ck = resumed = None
        if getattr(d, "boann_par_path", None):
            ck = restart.for_run(d.boann_par_path, root, eng.scheme, (ny, nx), bk.spec.real,
                                 breach=getattr(d, "breach", None) is not None,
                                 options={"slope limiter": "on" if limiter else
                                          "off (--no-limiter)"} if eng.is_dg2 else None)
            resumed = ck.load() if ck is not None else None
            trk = tracker.for_run(d.boann_par_path, ny, nx, xll, yll, dx, d.z, d.valid, sim, saveint,
                                  restart.frame_sums(resumed[4]) if resumed else ())
        mass_f = open(root + ".mass", "w")
        mass_f.write("Time         Tstep      MinTstep   NumTsteps    Area         Vol         "
                     "Qin         Hds        Qout          Qerror         Verror       "
                     "Rain-Inf+Evap\n")
        dis_f = open(root + ".discharge", "w") if d.gauges else None
        if dis_f:
            dis_f.write("Time" + "".join("  gauge{}".format(i + 1) for i in range(len(d.gauges)))
                        + "\n")

        t = 0.0
        steps, min_dt, last_dt = 0, 1e9, d.dt0
        mean_dt = d.dt0
        next_mass = massint
        snap_k = 0
        tally = mfe.Tally()
        next_snap = 0.0 if 0.0 < saveint <= sim else None
        vol0 = volume()
        vin = vout = clip = vrain = 0.0
        qin = qout = 0.0
        lo = getattr(d, "losses", None)
        if lo is not None and eng.scheme not in ("fv", "fv2", "fv2h", "dg2"):
            raise EngineError("losses run on FV1, FV2 and DG2 (and ACC, NIT), not on {}".format(
                eng.scheme.upper()))
        loss_tot = {"rain_gross": 0.0, "loss": 0.0, "t_next": 0.0, "melt": 0.0, "runon": 0.0,
                    "ret": 0.0}
        if lo is not None:
            say("losses: {} (factors every {:g} s{}{}{})".format(
                lo.method, lo.lossint, "; run-on" if lo.runon else "",
                "; frozen " + lo.frozen if lo.frozen else "", "; snowmelt" if lo.melt is not None
                else "") + ("; return flow" if lo.returns else ""))

        def loss_end():
            """The loss interval just ended: run-on soaks in, the dry soil recovers."""
            if not lo.t1 > lo.t0:
                return
            lo.ran_to(t)
            if lo.runon:
                cap = lo.runon_capacity(h_out())
                if cap is not None:
                    took = lo.book_runon(eng.take_water(cap)) * dx * dx
                    loss_tot["runon"] += took
                    loss_tot["loss"] += took
            back = lo.release()
            if back is not None:
                loss_tot["ret"] += lo.book_return(eng.add_water(back)) * dx * dx
            lo.end_interval(h_out() if lo.wants_depth() else None)
        for line in rough.note_lines(d):
            say(line)
        dn = getattr(d, "depth_n", None)
        batches = 0
        t_start = time.time()
        last_prog = t_start
        br = getattr(d, "breach", None)
        if br is not None:
            br.open_pool(root, eng)

        def track(tt):
            vel, faces = trk.needs(tt)
            u = v = None
            if vel:
                h = h_out()
                if eng.is_dg2:
                    hu, hv = a["Uhu"][0::3], a["Uhv"][0::3]
                else:
                    hu, hv = a["hu"], a["hv"]
                hu = np.asarray(hu, np.float64).reshape(ny, nx)
                hv = np.asarray(hv, np.float64).reshape(ny, nx)
                wet = h > tracker.VEL_DEPTH
                hs = np.where(wet, h, 1.0)
                # hv is positive toward increasing row (south); v is north
                u, v = np.where(wet, hu / hs, 0.0), np.where(wet, -hv / hs, 0.0)
            trk.sample(tt, eng.h2(), u, v,
                       faces=(a["fxh"].reshape(ny, nx + 1), a["fyh"].reshape(ny + 1, nx))
                       if faces else None,
                       z=br.final_bed() if vel and br is not None else None)    # the notch as cut so far

        if trk is not None and not resumed:
            track(0.0)

        culvert_rows = []
        struct_rows = []
        struct_on = eng.structures is not None and bool(eng.structures.rows)

        def write_mass(tt):
            if eng.culverts:
                culvert_rows.append([tt] + [v for c in eng.culvert_state() for v in c[:3]])
            if struct_on:
                struct_rows.append([tt, stc.face_flows(
                    eng.structures, np.asarray(a["fxh"], np.float64).reshape(ny, nx + 1),
                    np.asarray(a["fyh"], np.float64).reshape(ny + 1, nx), dx),
                    [c[0] for c in eng.culvert_state()] if eng.culverts else []])
            vol = volume()
            verr = vol - (vol0 + vin - vout - loss_tot["runon"] + loss_tot["ret"])   # vin includes rain (folded in below)
            area = float((eng.h2() > DRY_M).sum()) * dx * dx
            mass_f.write("{:<12.3f} {:<10.4f} {:<10.4f} {:<12d} {:<12.1f} {:<12.3f} {:<12.4f} "
                         "{:<10.4f} {:<13.4f} {:<14.6f} {:<12.4f} {:<12.4f}\n".format(
                             tt, last_dt, min_dt if steps else last_dt, steps, area, vol, qin,
                             0.0, qout, 0.0, verr - write_mass.last_err, vrain))
            write_mass.last_err = verr
            write_mass.last_t = tt
            mass_f.flush()
            if dis_f:
                dis_f.write("{:.3f}".format(tt) + "".join(" {:.4f}".format(v) for v in gauge_q())
                            + "\n")
                dis_f.flush()
        write_mass.last_err = 0.0
        write_mass.last_t = 0.0
        if resumed:
            t, saved, rs, logs, tstate = resumed
            restart.restore_arrays(a, saved)
            eng.win = tuple(rs["win"])
            (steps, min_dt, last_dt, mean_dt, next_mass, snap_k, next_snap, vol0, vin, vout, clip,
             vrain, qin, qout, batches) = (rs[k] for k in (
                 "steps", "min_dt", "last_dt", "mean_dt", "next_mass", "snap_k", "next_snap", "vol0",
                 "vin", "vout", "clip", "vrain", "qin", "qout", "batches"))
            write_mass.last_err, write_mass.last_t = rs["last_err"], rs["last_t"]
            if lo is not None and rs.get("losses"):
                # the interval's factors as they were, so the resumed run is the uninterrupted one
                lo.restore(rs["losses"]["state"])
                loss_tot.update(rs["losses"]["tot"])
                if eng.loss:
                    eng.set_rain_factor(lo.factor)
            mass_f.seek(0)
            mass_f.truncate()
            mass_f.write(logs.get("mass", ""))
            if dis_f:
                dis_f.seek(0)
                dis_f.truncate()
                dis_f.write(logs.get("discharge", ""))
            culvert_rows[:] = rs["culvert_rows"]
            tally.restore(rs["tally"])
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
            ck.save(tt, a, {"win": eng.win, "steps": steps, "min_dt": min_dt, "last_dt": last_dt,
                            "mean_dt": mean_dt, "next_mass": next_mass, "snap_k": snap_k,
                            "next_snap": next_snap, "vol0": vol0, "vin": vin, "vout": vout,
                            "clip": clip, "vrain": vrain, "qin": qin, "qout": qout,
                            "batches": batches, "last_err": write_mass.last_err,
                            "last_t": write_mass.last_t, "culvert_rows": culvert_rows,
                            "struct_rows": struct_rows, "tally": tally.state(),
                            "losses": {"state": lo.state(), "tot": loss_tot} if lo is not None
                            else None}, logs=logs, tracker=trk)

        while t < sim - 1e-6:
            if cancel and cancel():
                raise Cancelled("cancelled")
            if next_snap is not None and t >= next_snap - 1e-6:
                bl._write_asc("{}-{:04d}.wd".format(root, snap_k), h_out(), xll, yll, dx)
                snap_k += 1
                next_snap = snap_k * saveint if snap_k * saveint <= sim + 1e-9 else None
            if br is not None:
                br.catch_up(eng, t)
            t_event = min(sim, next_mass, next_snap if next_snap is not None else sim)
            if br is not None and br.next_u is not None:
                t_event = min(t_event, br.next_u)
            if lo is not None:
                if t >= loss_tot["t_next"] - 1e-6:
                    loss_end()
                    # a new loss interval: each cell's share of its rain
                    t_next = min(lo.next_time(t), sim)
                    f = lo.plan(t, t_next)
                    if eng.loss:
                        eng.set_rain_factor(f)
                    loss_tot["t_next"] = t_next
                t_event = min(t_event, loss_tot["t_next"])
            t_step = mfe.next_step(eng.steps, t)
            t_event = min(t_event, t_step)
            # the clip_end flag (NOT the clipped-volume total `clip`): a solver step ends on every
            # sudden step of a series, so no solver step reads one side's value past it; and on an
            # event so close before it that the solver step past the event could cross it. Steps
            # may come close together, so nothing is left unrun before those (land)
            cut = land = t_step - t_event <= d.dt0
            if lo is not None and eng.is_dg2 and t_event == loss_tot["t_next"]:
                # DG2 losses: the interval's last step ends on its end time, so run-on and return
                # flow get the time they were planned for. FV1 keeps the first step past it (its
                # losses results do not move); below its 1/3 CFL step DG2 overshot most intervals.
                cut = True
            want = int(math.ceil((t_event - t) / max(mean_dt, 1e-3))) + 1
            n = max(1, min(BATCH_STEPS, want))
            tail = land and t_event - t <= mfe.UNRUN        # what the last batch left before it
            out = eng.batch(t, t_event, n, cut, land)
            batches += 1
            if out["steps"]:
                vin += out["vin"] + out["vrain"]   # fold rain into injected (as the ACC engine does)
                vout += out["vout"]
                vrain += out["vrain"]
                if lo is not None and eng.loss:
                    _g, _n, mel = lo.commit(out["raind"])
                    ground = out["raind"] * eng.gross_area if lo.melt is None else \
                        out["raind"] * lo.sumw * dx * dx
                    loss_tot["rain_gross"] += ground
                    loss_tot["loss"] += ground - out["vrain"]
                    loss_tot["melt"] += mel * dx * dx
                clip += out["clip"]
                steps += out["steps"]
                tally.took(out)
                min_dt = min(min_dt, out["min_dt"])
                last_dt = out["dt"]
                qin, qout = out["qin"], out["qout"]
                if not tail:
                    mean_dt = out["t_local"] / out["steps"]
                if br is not None:
                    br.note_in(out["vin"])
            rest = (t_event - t) - out["t_local"]
            if 0.0 < rest <= mfe.UNRUN and not land:
                tally.passed(rest, t_event, massint=next_mass, saveint=next_snap,
                             lossint=None if lo is None else loss_tot["t_next"],
                             update_s=None if br is None else br.next_u)
            if cut and rest <= (mfe.EVEN * (t_event - t) if land else mfe.UNRUN):
                t = t_event
            else:
                if not out["steps"] and rest > (0.0 if land else mfe.UNRUN):
                    raise EngineError("Boann (shock-capturing) made no progress at t = {:.1f} s".format(t))
                t += out["t_local"]
                if (t_event - t) <= 2e-3 and not land:
                    t = max(t, t_event)
            if t >= next_mass - 1e-6:
                write_mass(t)
                if br is not None:
                    br.pool_row(eng, t)
                next_mass += massint
            if trk is not None and trk.due(t):
                track(t)
            if ck is not None and ck.interval > 0 and ck.due(t) and t < sim - 1e-6:
                checkpoint(t)
            now = time.time()
            if progress and now - last_prog > 2.0:
                progress(t, sim)
                last_prog = now
        if br is not None:              # 14.13.0: a level trigger's check at sim_time, on the
            br.finish(eng, t)          # water before the last loss step (as the ACC engines)
        if lo is not None:
            loss_end()
        if write_mass.last_t < t - 1e-6:
            write_mass(t)
            if br is not None:
                br.pool_row(eng, t)
        if next_snap is not None and t >= next_snap - 1e-9:
            bl._write_asc("{}-{:04d}.wd".format(root, snap_k), h_out(), xll, yll, dx)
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
        if br is not None:
            br.close_pool()

    valid = d.valid
    shape = (ny, nx)
    cells = ny * nx
    hmax = a["hmax"].reshape(shape).astype(np.float64)
    vmax = a["vmax"][:cells].reshape(shape).astype(np.float64)
    dv = a["vmax"][cells:2 * cells].reshape(shape).astype(np.float64)
    arrival = a["arr"].reshape(shape).astype(np.float64)
    tmax = a["tmax"].reshape(shape).astype(np.float64)
    bl._write_asc(root + ".max", np.where(valid, hmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxVc", np.where(valid, vmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxDV", np.where(valid, dv, NODATA), xll, yll, dx)
    bl._write_asc(root + ".inittm", np.where(valid, arrival, NODATA), xll, yll, dx, fmt="%.4f")
    bl._write_asc(root + ".maxtm", np.where(valid & (hmax > 0), tmax, NODATA), xll, yll, dx,
                  fmt="%.4f")
    mxe = br.mxe(a["hmax"]) if br is not None else d.z + hmax
    bl._write_asc(root + ".mxe", np.where(valid & (hmax > 0), mxe, NODATA), xll, yll, dx)
    if br is not None:
        bl._write_asc(root + ".bed", np.where(valid, br.final_bed(), NODATA), xll, yll, dx,
                      fmt="%.4f")
    vol = volume()
    wall = time.time() - t_start
    stats = {"engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
             "scheme": bk.spec.base.name, "precision": pr.name(bk.spec.real),
             "steps": steps, "batches": batches, "sim_time_s": t,
             "wall_s": round(wall, 2), "cells": nx * ny, "injected_m3": vin, "outflow_m3": vout,
             # Boann 14.14.1: report the starting volume, so post_run never has to infer it from
             # the first .mass row -- an equation with no run-on term, which read a run-on run's
             # soaked water as a negative starting volume and cried wolf at -100%.
             "initial_volume_m3": vol0, "final_volume_m3": vol,
             "mass_error_m3": vol - (vol0 + vin - vout - loss_tot["runon"] + loss_tot["ret"]),
             "clipped_m3": clip, "rain_m3": vrain,
             "cell_steps": getattr(bk, "cells_run", None)}
    stats.update(tally.stats(d, t, eng.gross_area))
    stats["outflow_rounding_m3"] = mfe.outflow_rounding(d, t, bk.spec.real)
    if eng.is_dg2 and getattr(eng, "padapt", False):
        # p-adaptivity snapshot from the last redraw's tile map (bit 0 = on, bit 1 = p1): how many
        # on-tiles were full DG2 vs first order. Diagnostic only; no result depends on it. Count only
        # the current window's tiles -- ton is sized for the whole grid but k_tgrow_dg2 writes just
        # the window's, densely from 0, so entries past it are stale from an earlier (larger) window.
        ntx = (int(eng.p.wc) + be.TILE - 1) // be.TILE
        nty = (int(eng.p.wr) + be.TILE - 1) // be.TILE
        ton = np.asarray(eng.a["ton"], np.uint32)[:ntx * nty]
        stats["on_tiles"] = int(np.count_nonzero(ton & 1))
        stats["p1_tiles"] = int(np.count_nonzero(ton & 2))
    # where the time went (backends.Profile); timing only, no result depends on it
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    if ck is not None:
        stats.update(ck.stats())
    if br is not None:
        stats["breach"] = br.stats()
    if lo is not None:
        bl._write_asc(root + ".infil", np.where(valid, lo.lost, NODATA), xll, yll, dx, fmt="%.4f")
        stats["rain_gross_m3"] = loss_tot["rain_gross"]
        stats["loss_m3"] = loss_tot["loss"]
        if lo.runon:
            stats["runon_m3"] = loss_tot["runon"]
        if lo.returns:
            stats["return_m3"] = loss_tot["ret"]
            stats["soil_store_m3"] = float(lo.stored()[valid].sum()) * dx * dx
        if lo.melt is not None:
            stats["melt_m3"] = loss_tot["melt"]
            if lo.has_swe():
                bl._write_asc(root + ".swe", np.where(valid, lo.swe, NODATA), xll, yll, dx,
                              fmt="%.4f")
        stats["losses"] = lo.summary()
    if getattr(d, "ice", None) is not None:
        stats["ice"] = d.ice.summary(dx, valid)
    if dn is not None:
        stats["depth_n"] = dn.summary(dx)
    if eng.culverts:
        cv.write_series(root, eng.culverts, culvert_rows)
        stats["culverts"] = cv.summary(eng.culverts, eng.culvert_state(), say,
                                       eng.culvert_cuts())
        stats.update(cv.cut_warnings(stats["culverts"]))       # run.json
    if eng.bridges:
        stats["bridges"] = brg.summary(eng.bridges, eng.d.bridge_settings, say)
    if struct_on:
        stc.write_series(root, eng.structures, struct_rows, [lk.c.name for lk in eng.culverts])
        peaks = [max([abs(r[1][k]) for r in struct_rows] or [0.0])
                 for k in range(len(eng.structures.rows))]
        stats["structures"] = stc.summary(eng.structures, peaks, say)
        if eng.structures.warnings:
            stats["structure_warnings"] = list(eng.structures.warnings)     # run.json
    bw = list(getattr(eng.d, "breakline_warnings", None) or [])
    if getattr(eng, "crest", None) or bw:
        stats["breaklines"] = brk.summary(getattr(eng, "crest", None) or {}, eng.d.z, eng.d.nx,
                                          eng.d.dx)
        say("Breaklines: {faces} faces ({length_m} m), crest {rise_m_mean} m above the cells on "
            "average, {rise_m_max} m at most.".format(**stats["breaklines"]))
        if eng.notch_faces is not None:
            stats["breaklines"]["breach"] = eng.notch_faces.stats()
            say(eng.notch_faces.line())
        if bw:
            stats["breaklines"]["warnings"] = bw          # outputs.manifest_warnings: run.json
    if trk is not None:
        stats.update(trk.finish(root))
    say("Boann, shock-capturing ({}, {}): {} steps, {:.2f} h simulated in {:.1f} min; volume error {:.3g} m3 "
        "of {:.4g} m3 injected.".format(bk.kind, bk.device, steps, t / 3600.0, wall / 60.0,
                                        stats["mass_error_m3"], vin))
    return stats


def main(argv):
    prec, argv = pr.from_argv(argv)
    args = [x for x in argv[1:] if not x.startswith("-")]
    backend = "auto"
    for i, x in enumerate(argv):
        if x in ("-backend", "--backend") and i + 1 < len(argv):
            backend = argv[i + 1]
            args = [y for y in args if y != backend]
    if "-version" in argv or not args:
        print(NAME + " " + VERSION)
        return 0
    try:
        stats = run_par(args[-1], log=print, backend=backend, precision=prec,
                        progress=(lambda t, s: print("t = {:.2f} h".format(t / 3600.0)))
                        if "-v" in argv else None)
    except (EngineError, OSError, ValueError) as e:
        print("ERROR: {}".format(e))
        return 1
    print("wall {:.1f} s".format(stats["wall_s"]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
