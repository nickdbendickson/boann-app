"""Boann local inertial (ACC) on a quadtree (quadtree design, phase Q5, 2026-12-07): the uniform
ACC (engine_acc9.py, kernels_acc9.metal) on the leaf cells of a static block quadtree (qtmesh.py,
kernels_accq.metal). Fine cells where the ground or the deck needs them, cells of 2, 4 or 8 fine
cells a side elsewhere, one global time step. The same .par deck (engine_acc9.Deck: .bci / .bdy /
.rain / .gauge, breaklines) and the same result files, written on the deck's fine grid.

The mesh comes from the .par's qt_* words (qtbuild.py), as for the quadtree FV1. NoData, the
grid's edge past the last tile, breakline faces, gauge sections, tiles part wet at the start and
places where an edge boundary changes kind stay fine; then the 2:1 rule. Each run writes its
block map (<resroot>_blocks.asc / .tif / .geojson).

A mesh of fine cells only runs the uniform ACC's deck to the same bits (gate G0, float64 CPU).

Results on the fine grid as the quadtree FV1 writes them: a fine leaf's own values; a wet coarse
leaf holds one water level over its fine beds that keeps its volume, and its speed, arrival and time of peak spread over
the fine cells it wets.

Culverts (0.2.0, Boann 12.4.0): the uniform ACC's culvert links, word for word. Every inlet and
outlet patch cell and level cell is kept fine (also on a block map read back), so k_head reads and plans them as on the uniform
grid.

Bridges (0.2.0, Boann 12.4.0): the uniform ACC's bridge face update, word for word, on bridge
faces whose two cells are kept fine (the face's slope over dx, as on the uniform grid).

In-terrain breach (1.1.0, Boann 13.6.0): the uniform ACC's notch (bc9.Breach), word for word, on
the same bed-update times. Every breach cell is kept fine, so the notch lowers that cell's own bed
as on the uniform grid. The .pool file reads the pool from the leaves whose fine cells are mostly
under the pool mask: the water they hold, and the net discharge across the faces round them.

Rainfall losses (1.3.0, Boann 13.8.0): losses.py on the fine grid; a leaf's share of the rain is
the mean of its fine cells', return flow lands on the leaf over its fine cells. Run-on (1.4.0,
Boann 14.14.0): each fine cell soaks the water standing on it at its own pour depth (h_fine spreads
the leaf's one level over its fine beds), and the volume comes back off the one leaf level; exact
on a fine mesh, a one-level-per-leaf sub-grid closure on coarse leaves. Which way that closure
errs depends on the ground under the leaf, so stats["runon_subgrid"] counts the leaves whose
ground is not uniform and post_run warns that those depths may be low (Boann 14.14.1).

No dry-tile skip, no restart files, no particle tracker (the deck's tracker words are ignored with
a note). Runs on the CPU (float64, the reference; cpu32 the float32 build), Metal and OpenCL.

Run it alone:  python -m boann.engine_accq run.par [-backend cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import acc9_backend as ab
from . import autocrest as atc
from . import bc9
from . import breakline as bl
from . import bridge as br
from . import culvert as cv
from . import deckio as dio
from . import precision as pr
from . import engine_acc9 as e9
from . import fvdeck
from . import qtbuild
from . import qtmesh
from .deckio import EngineError, Cancelled  # noqa: F401  (re-exported for callers)

NAME = "Boann ACC on a quadtree (local inertial, block quadtree)"
VERSION = "1.5.2"     # 1.5.2 (Boann 17.0.7): the peak speeds shown no longer spike where water thins quickly, as ACC 14.8.2; 1.5.1 (Boann 17.0.2): the step counts the water outside a level edge (HFIX, HVAR) that stands well over its cell, as at first on dry ground; 1.5.0 (Boann 17.0.0): links that share a cell are held to the water it has (culvert.share_table); a breach cuts the breaklines on its notch; 1.4.1 (Boann 14.14.1): reports runon_subgrid: how many coarse leaves run run-on over ground that is not uniform, where the one-level-per-leaf pour can soak MORE than the uniform grid and leave the result shallow (post_run warns); no computed result moves. 1.4.0 (Boann 14.14.0): run-on infiltration (ponded water soaks in) per fine cell. 1.3.0 (Boann 13.8.0): rainfall losses. 1.2.0 (Boann 13.7.0): dry-tile skip. 1.1.0 (Boann 13.6.0): in-terrain breach. 1.0.0 (Boann 13.0.0): friction on the new discharge (as ACC). 0.2.0 (Boann 12.4.0): culvert links and bridges. 0.1.0 (Boann 12.3.0): first quadtree ACC (CPU, Metal, OpenCL)

G, H_DRY, H_VEL, H_MAX = e9.G, e9.H_DRY, e9.H_VEL, e9.H_MAX
NODATA = e9.NODATA
BATCH_STEPS = e9.BATCH_STEPS


def refuse(d):
    """Stop on what the quadtree does not run yet, rather than run the deck without it."""
    if getattr(d, "structures", None) is not None:
        raise EngineError("the .par file has a structurefile, which Boann's quadtree ACC does "
                          "not run yet. Use the uniform engine for weirs, gates and pumps.")
    fvdeck.refuse_padaptive(d, "quadtree ACC")


def _edge_codes(d, series_of):
    """per side N / S / W / E: (kind, series) per edge position, as kernel codes"""
    b = d.bounds
    out = {}
    for side, n in (("N", d.nx), ("S", d.nx), ("W", d.ny), ("E", d.ny)):
        kinds = np.zeros(n, np.int64)
        sers = np.zeros(n, np.int64)
        k = b.edge_kind[side]
        for idx in np.nonzero(k)[0]:
            idx = int(idx)
            if int(k[idx]) == bc9.FREE:
                kinds[idx] = ab.FREE
            else:
                kinds[idx] = ab.LEVEL
                si = int(b.edge_series[side][idx])
                sers[idx] = si if si >= 0 else series_of(b.edge_level[side][idx])
        out[side] = (kinds, sers)
    return out


def _edge_change_cells(codes, ny, nx):
    """[(row, col)] of the edge cells on both sides of a change of edge kind or level (kept fine,
    so each coarse edge face has one boundary)"""
    cells = []
    for side, (kinds, sers) in codes.items():
        key = kinds * (1 << 32) + sers
        ch = np.nonzero(key[1:] != key[:-1])[0]
        for i in ch:
            for j in (int(i), int(i) + 1):
                cells.append({"N": (0, j), "S": (ny - 1, j), "W": (j, 0),
                              "E": (j, nx - 1)}[side])
    return cells


def _gauge_cells(gauges, ny, nx):
    """[(row, col)] of every gauge section cell and the cell across its measured face"""
    cells = []
    for g in gauges:
        for r, c in zip(g.rows, g.cols):
            r, c = int(r), int(c)
            cells.append((r, c))
            cells.append((r, c - 1) if g.axis == "x" else (r - 1, c))
    return [(r, c) for r, c in cells if 0 <= r < ny and 0 <= c < nx]


def _culvert_cells(d):
    """(row, col) of every culvert patch and level cell and of the two cells of every bridge
    face: kept fine"""
    out = []
    for lk in getattr(d, "culverts", None) or []:
        for patch in (lk.pin, lk.pout, lk.sin, lk.sout):
            out += [(int(j), int(i)) for j, i in patch]
    for pb in getattr(d, "bridges", None) or []:
        for _ax, _f, L, R in pb.faces:
            out += [divmod(int(L), d.nx), divmod(int(R), d.nx)]
    b = getattr(d, "breach", None)
    if b is not None:                     # 1.1.0: the notch lowers each breach cell's own bed
        out += [(int(r), int(c)) for r, c in zip(b.rows, b.cols)]
    return out


class QtPoolLog:
    """bc9.PoolLog on the quadtree: the pool is the leaves whose fine cells are mostly under the
    pool mask (a fine leaf: its own cell). volume = their water; outflow = the net discharge
    leaving them across their faces (m3/s), from the face unit discharges qf times the face
    length. Same .pool file."""

    HEADER = bc9.PoolLog.HEADER

    def __init__(self, pool_mask, mesh, dx):
        m = mesh
        own = m.own
        ok = own >= 0
        cnt = np.zeros(m.nc)
        np.add.at(cnt, own[ok & np.asarray(pool_mask, bool)], 1.0)
        self.inpool = cnt * 2.0 >= (m.size.astype(np.float64) ** 2)      # half or more
        self.area = (m.size.astype(np.float64) * dx) ** 2
        ins = np.concatenate([self.inpool.astype(np.int8), [0]])         # NONE: outside
        L = np.where(m.fcell[:, 0] == qtmesh.NONE, m.nc, m.fcell[:, 0])
        R = np.where(m.fcell[:, 1] == qtmesh.NONE, m.nc, m.fcell[:, 1])
        # +1 where the face's west / north cell is in the pool and the other is not
        self.sign = (ins[L] - ins[R]).astype(np.float64)
        self.width = m.flen.astype(np.float64) * dx
        self.rows = []

    def record(self, t, h_leaf, qf):
        v = float(np.sum(np.where(self.inpool, h_leaf, 0.0) * self.area))
        q = float(np.sum(self.sign * np.asarray(qf, np.float64) * self.width))
        self.rows.append((float(t), v, q))
        return self.rows[-1]

    write = bc9.PoolLog.write


def _bridge_block(d, m, zshift=0.0):
    """(block, [(leaf, bit)]) of bridge.kernel_pack with each face's key on the quadtree face
    between its two (fine) cells (also the quadtree FV1's, Boann 13.9.0, levels less zshift)"""
    if not getattr(d, "bridges", None):
        return np.zeros(0), []
    block, _bits = br.kernel_pack(d.bridges, d.bridge_settings, zshift=zshift)
    rows = block.reshape(-1, br.BLOCK).copy()
    own = m.own.ravel()
    faces = {}
    for f in np.flatnonzero(m.kind == qtmesh.K_IN):
        faces[(int(m.axis[f]), int(m.fcell[f, 0]), int(m.fcell[f, 1]))] = int(f)
    where = {}
    for pb in d.bridges:
        for ax, f, L, R in pb.faces:
            lf, rf = int(own[int(L)]), int(own[int(R)])
            fq = faces.get((int(ax), lf, rf))
            if fq is None or m.size[lf] != 1 or m.size[rf] != 1:
                raise EngineError("a bridge face (cells {} / {}) is not between two fine quadtree "
                                  "cells (mesh bug)".format(int(L), int(R)))
            where[2 * int(f) + int(ax)] = (fq, int(ax), lf)
    bits = []
    for r in rows:
        fq, ax, lf = where[int(round(r[0] * br.KEY_BASE + r[1]))]
        r[0], r[1] = divmod(2 * fq + ax, int(br.KEY_BASE))
        bits.append((lf, br.OK_BX if ax == 0 else br.OK_BY))
    order = np.argsort(rows[:, 0] * br.KEY_BASE + rows[:, 1], kind="stable")
    return rows[order].ravel(), bits


class _Proxy:
    """the deck words qtbuild reads, from an ACC deck"""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def mesh_levels(d):
    """(tile, levels, notes) for an ACC deck: qtbuild's rules, then the cells this engine keeps
    fine (gauge sections, edge boundary changes) and the 2:1 rule"""
    root = os.path.join(d.dirroot, d.resroot)
    proxy = _Proxy(
        par=d.par, z=d.z, valid=d.valid, ny=d.ny, nx=d.nx, dx=d.dx, xll=d.xll, yll=d.yll,
        crest=d.crest, h0=d.h0, gauges=[], root=root, boann_par_path=d.par_path,
        src_cells=[(pt.j, pt.i, 0) for pt in d.bounds.points])
    tile, lv, notes = qtbuild.levels_for_deck(proxy)
    seen = {}
    codes = _edge_codes(d, lambda v: seen.setdefault(float(v), (1 << 30) + len(seen)))
    cells = _gauge_cells(d.gauges, d.ny, d.nx) + _edge_change_cells(codes, d.ny, d.nx)
    cells += _culvert_cells(d)
    if cells:
        lv = np.array(lv)
        lv[qtmesh.forced_fine(d.valid, tile, cells)] = 0
        lv = qtmesh.balance(lv)
    return tile, lv, notes, proxy


class Engine:
    def __init__(self, deck, backend, levels=None, tile=None):
        self.d = d = deck
        self.bk = backend
        self.real = real = backend.real
        refuse(d)
        self.mesh_notes = {}
        tile0, lv0, notes, self.proxy = mesh_levels(d)
        if levels is None:
            tile, levels, self.mesh_notes = tile0, lv0, notes
        else:
            tile = tile or qtmesh.TILE
            cells = _culvert_cells(d)
            if cells:
                levels = np.array(levels)
                levels[qtmesh.forced_fine(d.valid, tile, cells)] = 0
                levels = qtmesh.balance(levels)
        self.levels, self.tile = np.asarray(levels), tile
        try:
            m = self.mesh = qtmesh.Mesh(d.z, d.valid, d.n, d.h0, d.dx, levels, tile,
                                        crest=d.crest or None)
        except qtmesh.MeshError as e:
            raise EngineError("quadtree mesh: {}".format(e))
        self.zfine = np.array(d.z, np.float64)      # the fine bed the breach notch lowers
        self.breach_leaf = None
        if d.breach is not None:
            lv = m.own[np.asarray(d.breach.rows, int), np.asarray(d.breach.cols, int)]
            if (lv < 0).any() or (m.size[np.maximum(lv, 0)] != 1).any():
                raise EngineError("a breach cell is not a fine quadtree cell (mesh bug)")
            self.breach_leaf = lv.astype(np.int64)
        # the breaklines the breach cuts, and their faces (fine, as Mesh holds every crest)
        self.notch_faces = bl.notch_faces(d.crest, d.breach, d.nx, None, d.breakline_warnings)
        if self.notch_faces is not None:
            self.notch_at = m.fine_faces(self.notch_faces.key)
        series, (s_cell, s_kind, s_ser), _ek, _es, rain, cblock = e9._kernel_tables(d)
        consts = {}

        def series_of(v):
            v = float(v)
            if v not in consts:
                consts[v] = len(series)
                series.append(e9._Series(None, v))
            return consts[v]
        # _kernel_tables already added the level-edge constants; look them up the same way
        for k, s in enumerate(series):
            if s.series is None and s.const not in consts:
                consts[s.const] = k
        codes = _edge_codes(d, series_of)
        self.series = series
        self.rain = rain
        nc, nf = m.nc, m.nf
        self.n_src = len(s_cell)
        bblock, bbits = _bridge_block(d, m)
        nty, ntx = qtmesh.tiles_of(d.ny, d.nx, tile)
        self.nt = nty * ntx
        self.loss = d.losses is not None and rain != 0
        self.level_rows = e9.LevelRows(series, np.concatenate([
            np.asarray(sers)[np.asarray(kinds) == ab.LEVEL] for kinds, sers in codes.values()]),
            s_ser[s_kind == ab.PLEVEL], d.dt_max)
        lay = ab.accq_layout(nc, nf, m.cface.size, len(s_cell), len(series), real,
                             n_cblock=cblock.size + bblock.size + self.level_rows.size, nt=self.nt,
                             loss=self.loss, n_share=cv.share_words(cblock, len(d.culverts)))
        a = self.a = backend.allocate(lay)
        a["z"][:] = m.z
        a["nm"][:nc] = m.n
        if self.loss:
            a["nm"][nc:2 * nc] = 1.0
        own = m.own
        self._own_ok = own >= 0
        self._own = own[self._own_ok]
        self._cnt = np.bincount(self._own, minlength=nc).astype(np.float64)
        ok = np.full(nc, ab.OK_VALID, np.uint8)
        leaf_src = np.zeros(len(s_cell), np.uint32)
        for k, (c, kind) in enumerate(zip(s_cell, s_kind)):
            r, cc = divmod(int(c), d.nx)
            leaf = int(m.own[r, cc])
            if leaf < 0:
                raise EngineError("a point source (row {}, col {}) is on a NoData cell".format(
                    r, cc))
            if kind in (ab.CULV, ab.CSTATE) and m.size[leaf] != 1:
                raise EngineError("a culvert cell (row {}, col {}) is on a coarse quadtree "
                                  "cell (mesh bug)".format(r, cc))
            leaf_src[k] = leaf
            if kind in (ab.QVAR, ab.CULV):
                ok[leaf] |= ab.OK_QVAR
            elif kind == ab.PLEVEL:
                ok[leaf] |= ab.OK_LEVEL
        for leaf, bit in bbits:                    # bridge faces, on the cell west / north
            ok[leaf] |= np.uint8(bit)
        a["ok"][:] = ok
        a["h"][:] = m.h0
        a["fac"][:] = 1.0
        a["tmax"][:] = -1.0
        a["arr"][:] = -1.0
        a["emax"][:] = -1.0e30 if real == np.float64 else -3.0e38
        if len(s_cell):
            a["s_cell"][:] = leaf_src
            a["s_kind"][:] = s_kind
            a["s_ser"][:] = s_ser
        a["sz"][:] = m.size
        fcn = np.full((nf, 4), qtmesh.NONE, np.int64)
        fcn[:, 0:2] = m.fcell
        fcn[:, 2:4] = m.fnb
        a["fcn"][:] = fcn.ravel()
        # edge faces: the edge's kind and level series at the face's first fine position
        ek = np.zeros(nf, np.int64)
        es = np.zeros(nf, np.int64)
        for kd, lo in ((qtmesh.K_EDGE_R, True), (qtmesh.K_EDGE_L, False)):
            for f in np.flatnonzero(m.kind == kd):
                if m.axis[f] == 0:
                    side, pos = ("W" if lo else "E"), int(m.fr[f])
                else:
                    side, pos = ("N" if lo else "S"), int(m.fc[f])
                kinds, sers = codes[side]
                ek[f], es[f] = kinds[pos], sers[pos]
        a["finfo"][:] = (m.axis | (m.kind << 1) | (ek << 4) | (es << 6)).astype(np.uint32)
        a["flen"][:] = m.flen
        a["fzc"][:] = np.where(m.crest > m.NOCREST, m.crest,
                               -1.0e30 if real == np.float64 else -3.0e38)
        a["coff"][:] = m.coff
        a["cface"][:] = m.cface
        self.has_level_edge = bool((ek == ab.LEVEL).any())
        self.n_culv = len(d.culverts)
        self.c_state, self.c_block = [], cblock
        if self.n_culv:
            base = 2 * len(series)
            a["ser_ab"][base:base + cblock.size] = cblock
            sdh = a["sdh"]
            for k in range(self.n_culv):
                s0 = int(round(cblock[k * cv.BLOCK + 13]))
                sdh[s0:s0 + cv.N_STATE] = 0.0
                sdh[s0 + 4] = sdh[s0 + 5] = -1.0e30 if real == np.float64 else -3.0e38
                self.c_state.append(s0)
        self.n_bface = bblock.size // br.BLOCK
        self.bbase = 2 * len(series) + cblock.size
        if self.n_bface:
            a["ser_ab"][self.bbase:self.bbase + bblock.size] = bblock
        self.lbase = self.bbase + bblock.size
        if self.level_rows.size:
            self.level_rows.pack(a["ser_ab"][self.lbase:self.lbase + self.level_rows.size])
        a["ust"][ab.U_NSTEP] = 2
        p = self.p = backend.params()
        p.nx, p.ny = d.nx, d.ny
        p.nc, p.nf, p.gw = nc, nf, ab.ACCQ_GW
        p.wr = ab.accq_rows(nc, nf)
        p.n_src, p.n_series = len(s_cell), len(series)
        p.n_culv = self.n_culv
        p.shared_cells = cv.shared_cells(cblock, self.n_culv)      # backends.draw_plan
        p.n_bface, p.bbase = self.n_bface, self.bbase
        p.fric2d = 1 if d.fric2d else 0
        p.rain = rain
        p.loss = 1 if self.loss else 0
        p.lbase, p.lrow = self.lbase, self.level_rows.lrow
        p.dx, p.dt_max, p.alpha, p.g = d.dx, d.dt_max, d.alpha, G
        p.h_dry, p.h_vel, p.h_max, p.theta = H_DRY, H_VEL, H_MAX, d.theta
        p.arr_depth = d.arr_depth
        self._skip_setup(d, m, tile, nty, ntx, leaf_src, ek)
        # gauge sections: each section cell's measured fine face
        self.gauge_faces = []
        if d.gauges:
            fine = np.flatnonzero(m.flen == 1)
            key = {(int(m.axis[f]), int(m.fr[f]), int(m.fc[f])): int(f) for f in fine}
            for g in d.gauges:
                ax = 0 if g.axis == "x" else 1
                fs = []
                for fj, fi in zip(g.fj, g.fi):
                    f = key.get((ax, int(fj), int(fi)))
                    if f is None:
                        raise EngineError("gauge {} crosses a coarse quadtree face (mesh "
                                          "bug)".format(g.index))
                    fs.append(f)
                self.gauge_faces.append((g.sign, fs))

    def cut_crests(self, notch):
        """Lower the breaklines on the edges of the breach cells to the notch (m, per breach
        cell)."""
        low = self.notch_faces.lower(notch)
        if low.size:
            self.bk.arrays["fzc"][self.notch_at[low]] = self.notch_faces.z[low]

    # -- dry-tile skip (Boann 13.7.0) ---------------------------------------------------------
    # As engine_fvq.Engine: a step wets at most one more cell across a face (two dry cells carry
    # no flow), so water from a wet tile reaches a tile SKIP_D tiles away only after SKIP_D x 16 /
    # s steps, s the largest cell's side in fine cells. The host marks the tiles that held water
    # in the last chunk (the kernels' flags) plus the tiles that always run (point sources,
    # culvert cells, breach cells, water-level edges), widens that by SKIP_D tiles and runs that
    # many steps on it before it looks again. Off with rain on the grid, `qt_dryskip 0`, or
    # DAMSAFETY_MF_TILES=0. A batch ends at each redraw, so results match a run chunked the same
    # way with the skip off bit for bit, and a run with the skip off to float rounding.

    SKIP_D = 2

    def _skip_setup(self, d, m, tile, nty, ntx, leaf_src, ek):
        from . import backends as be
        a, p = self.a, self.p
        self.nty, self.ntx = nty, ntx
        ltile = (np.asarray(m.r0) // tile) * ntx + (np.asarray(m.c0) // tile)
        a["tsk"][:] = 0
        a["tsk"][2 * self.nt:] = ltile.astype(np.uint32)   # each cell's tile
        self.ltile = ltile
        word = str(d.par.get("qt_dryskip", "1")).strip().lower()
        on = not self.rain and be.tiles_wanted() and not dio.word_off(word)
        p.skip, p.nt = int(on), self.nt
        self.chunked = on                 # batches end at each redraw (p.skip off: tests only)
        self.skip_k = max(1, self.SKIP_D * (tile // int(m.size.max())))
        seeds = np.zeros(self.nt, bool)
        seeds[ltile[np.asarray(leaf_src, np.int64)]] = True
        lev = np.flatnonzero(np.asarray(ek) == ab.LEVEL)
        if lev.size:
            cells = np.asarray(m.fcell)[lev]
            cells = cells[cells != qtmesh.NONE]
            seeds[ltile[cells.astype(np.int64)]] = True
        if self.breach_leaf is not None:
            seeds[ltile[self.breach_leaf]] = True
        self.seeds = seeds
        self.k_left = 0
        self.redraws = 0
        self.active_tiles = 0

    def redraw(self):
        """the tiles the next chunk runs: those that held water (the kernels' marks; at the start,
        the start depths) or always run, widened by SKIP_D tiles"""
        a, nt = self.a, self.nt
        tfl = a["tsk"]                    # [run flags nt | held water nt | tiles]
        if self.redraws == 0:
            wet = np.bincount(self.ltile, weights=(self.h_leaf() > 0.0), minlength=nt) > 0
        else:
            wet = tfl[nt:2 * nt] != 0
        g = (wet | self.seeds).reshape(self.nty, self.ntx)
        for _ in range(self.SKIP_D):
            w = g.copy()
            w[1:, :] |= g[:-1, :]
            w[:-1, :] |= g[1:, :]
            g = w
            w = g.copy()
            w[:, 1:] |= g[:, :-1]
            w[:, :-1] |= g[:, 1:]
            g = w
        tfl[:nt] = g.ravel().astype(np.uint32)
        tfl[nt:2 * nt] = 0
        self.k_left = self.skip_k
        self.redraws += 1
        self.active_tiles += int(g.sum())

    def skip_stats(self):
        return {"on": bool(self.p.skip), "chunk_steps": self.skip_k, "redraws": self.redraws,
                "mean_active_share": round(self.active_tiles / max(1, self.redraws)
                                           / max(1, self.nt), 4)}

    # -- state ------------------------------------------------------------------------------
    def h_leaf(self):
        return np.asarray(self.bk.arrays["h"][:self.mesh.nc], np.float64)

    def h_fine(self, h=None):
        h = self.h_leaf() if h is None else np.asarray(h, np.float64)
        return self.mesh.depth_fine(h, self.mesh.z, self.d.z, H_DRY)

    def volume(self):
        """sum of the leaf depths spread over their fine cells, times a fine cell's area (on a
        mesh of fine cells only: the uniform engine's sum, in its order)"""
        return float(np.sum(self.mesh.to_fine(self.h_leaf()), dtype=np.float64)) * \
            (self.d.dx * self.d.dx)

    def wet_area(self):
        return float(np.count_nonzero(self.mesh.to_fine(self.h_leaf()) > H_DRY)) * \
            self.d.dx * self.d.dx

    def gauge_q(self):
        q = self.bk.arrays["qf"]
        out = []
        for sign, fs in self.gauge_faces:
            total = 0.0
            for f in fs:
                total += float(q[f])
            out.append(sign * total * float(self.d.dx))
        return out

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert (the last
        step's), as engine_acc9.Engine.culvert_state"""
        sdh = self.bk.arrays["sdh"]
        return [tuple(float(v) for v in sdh[s0:s0 + cv.N_STATE]) for s0 in self.c_state]

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.bk.arrays["sdh"], self.c_state, self.c_block, self.n_culv)

    # -- rainfall losses (Boann 13.7.0): losses.py works on the fine grid; a leaf takes the mean
    # of its fine cells' factors, and water given back lands on the leaf over its fine cells
    def set_rain_factor(self, f):
        """Each leaf's share of the rain from now on: the mean of its fine cells' (losses.py).
        Returns the sum over the fine grid of the shares the leaves hold (the net rain per metre
        of gross rain, divided by a fine cell's area), for the mass check."""
        nc = self.mesh.nc
        f = np.asarray(f, np.float64)[self._own_ok]
        leaf = np.bincount(self._own, weights=f, minlength=nc) / np.maximum(self._cnt, 1.0)
        nm = self.bk.arrays["nm"]
        nm[nc:2 * nc] = leaf
        held = np.asarray(nm[nc:2 * nc], np.float64)
        return float(np.sum(held * self._cnt, dtype=np.float64))

    def add_water(self, depth):
        """Put depth (m per fine cell) on the grid (return flow): each leaf gets its fine cells'
        volume spread over its area. Returns what each fine cell gave, scaled so the leaves'
        own float difference adds up (the mass check stays exact)."""
        nc = self.mesh.nc
        dep = np.maximum(np.asarray(depth, np.float64), 0.0)
        dep = np.where(self._own_ok, dep, 0.0)
        want = np.bincount(self._own, weights=dep[self._own_ok], minlength=nc)
        h = self.bk.arrays["h"]
        old = np.array(h[:nc], np.float64)
        new = (old + want / np.maximum(self._cnt, 1.0)).astype(h.dtype)
        h[:nc] = new
        got = (new.astype(np.float64) - old) * self._cnt
        scale = np.divide(got, want, out=np.zeros(nc), where=want > 0.0)
        return dep * self.mesh.to_fine(scale)

    def take_water(self, depth):
        """Take depth (m per fine cell, at most that cell's share of its leaf's water) off the
        grid (run-on soaks in): each leaf loses its fine cells' volume spread back over its area,
        the discharge on its faces left as it is (as the uniform ACC's take_water leaves qf).
        Returns what each fine cell gave up, scaled so the leaves' own float difference adds up
        (the mass check stays exact). runon_capacity caps each fine take at its own depth, so the
        per-leaf sum never exceeds the leaf's water and h stays >= 0."""
        nc = self.mesh.nc
        dep = np.where(self._own_ok, np.maximum(np.asarray(depth, np.float64), 0.0), 0.0)
        want = np.bincount(self._own, weights=dep[self._own_ok], minlength=nc)
        h = self.bk.arrays["h"]
        old = np.array(h[:nc], np.float64)
        new = np.maximum(old - want / np.maximum(self._cnt, 1.0), 0.0).astype(h.dtype)
        h[:nc] = new
        got = (old - new.astype(np.float64)) * self._cnt
        scale = np.divide(got, want, out=np.zeros(nc), where=want > 0.0)
        return dep * self.mesh.to_fine(scale)

    def busy(self):
        """whether a step can change anything: water, rain, a point source or a level edge"""
        return bool(self.rain or self.n_src or self.has_level_edge or
                    (self.h_leaf() > H_DRY).any())

    def observe0(self):
        p = self.p
        p.mode = 1
        p.t_base = 0.0
        self.bk.run_batch(p, 1)
        p.mode = 0

    set_series, look_outside, held_step, run_steps = (
        e9.Engine.set_series, e9.Engine.look_outside, e9.Engine.held_step, e9.Engine.run_steps)

    def batch(self, t0, t_end, t_soft, nsteps):
        if not self.chunked:
            return e9.Engine.batch(self, t0, t_end, t_soft, nsteps)
        if self.k_left <= 0 and float(self.bk.arrays["st"][ab.S_PART]) <= 0.0:
            self.redraw()
        # past the chunk's end: the rest of the full step in hand first (15.0.0), step by step; its
        # faces keep their discharges, so water goes no further than the chunk allowed for
        out = e9.Engine.batch(self, t0, t_end, t_soft, max(1, min(nsteps, self.k_left)))
        self.k_left -= out[2]["steps"]
        return out


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", levels=None,
            tile=None, precision=None):
    """Run a deck with the quadtree ACC; returns the stats dict. backend: auto, cpu (float64),
    cpu32, metal, opencl. levels / tile: a tile level map in place of the deck's (tests)."""
    def say(msg):
        if log:
            log(msg)
    d = e9.Deck(par_path)
    why = atc.refuse(d.par, "quadtree ACC")
    if why:
        raise EngineError(why)
    dio.enforce_si(d.par, d.wd)                          # SI gate: not CLI-only (L1)
    refuse(d)
    fvdeck.refuse_restart(d, "quadtree ACC", "accq", say)
    e9.roughness.refuse(d, "Boann quadtree ACC (accq)")
    for n in d.notes:
        say(n)
    for w in ("tracker", "trackfile", "checkpoint", "restart"):
        if w in d.par:
            say("'{}' is not run on the quadtree ACC yet (ignored).".format(w))
    try:
        bk = ab.make(backend, log=say, quadtree=True, prec=pr.wanted(precision, d.par))
    except Exception as e:  # noqa: BLE001 - backend errors carry their own message
        raise EngineError(str(e))
    try:
        return _run(d, bk, progress, cancel, say, levels, tile)
    finally:
        bk.close()


def _run(d, bk, progress, cancel, say, levels=None, tile=None):
    t_wall = time.time()
    eng = Engine(d, bk, levels=levels, tile=tile)
    m = eng.mesh
    os.makedirs(d.dirroot, exist_ok=True)
    root = os.path.join(d.dirroot, d.resroot)
    blocks = qtbuild.write_block_map(qtbuild.blockmap_stem(eng.proxy, say), eng.levels, eng.proxy,
                                     eng.tile, qtbuild.case_crs(eng.proxy))
    say("{} {} on {}: {:,} cells for {:,} fine cells of {:g} m ({}x fewer), sim {:g} s, cfl {:g}, "
        "theta {:g}".format(NAME, VERSION, bk.device, m.nc, int(d.valid.sum()), d.dx,
                            m.stats()["reduction"], d.sim_time, d.alpha, d.theta))
    dx2 = d.dx * d.dx
    nvalid = int(d.valid.sum())
    snaps = d.snapshot_times()
    ev = dict(series=bc9.event_times(d.bounds, d.rain), snaps=snaps,
              bed=d.breach.update_times(d.sim_time) if d.breach is not None else ())
    lo = d.losses
    if lo is not None:
        ev["losses"] = lo.times(d.sim_time)       # the factors change only at these times
        say("losses: {} (factors every {:g} s, each coarse cell the mean of its fine cells'{}{})"
            .format(lo.method, lo.lossint, "; frozen " + lo.frozen if lo.frozen else "",
                    "; snowmelt" if lo.melt is not None else "")
            + ("; return flow" if lo.returns else ""))
    events, on = e9.event_clock(ev, d.sim_time)
    bed_times = set(on["bed"])
    snap_k = {t: k + 1 for k, t in enumerate(on["snaps"])}
    pool = QtPoolLog(d.breach.pool_mask, m, d.dx) if (d.breach is not None and
                                                      d.breach.pool_mask.any()) else None

    def apply_bed(t):
        """the uniform ACC's apply_bed (engine_acc9) on the breach cells' fine leaves"""
        if d.breach.waiting():                   # 14.13.0 level trigger
            own = eng.mesh.own[d.breach.watch_rows, d.breach.watch_cols]  # leaves under them
            d.breach.check(t, eng.h_leaf()[own], eng.mesh.z[own])
        if d.breach.apply(eng.zfine, t):
            r, c = np.asarray(d.breach.rows, int), np.asarray(d.breach.cols, int)
            eng.a["z"][eng.breach_leaf] = eng.zfine[r, c]
        if eng.notch_faces is not None and not d.breach.waiting():
            eng.cut_crests(d.breach.notch(t))
        if pool is not None:
            pool.record(t, eng.h_leaf(), np.asarray(bk.arrays["qf"][:m.nf], np.float64))

    if d.breach is not None and 0.0 in bed_times:
        apply_bed(0.0)
    eng.observe0()
    if snaps.size and not d.depthoff:
        dio._write_asc(e9._wd_name(root, 0), np.where(d.valid, eng.h_fine(), NODATA), d.xll,
                       d.yll, d.dx)
    v_start = eng.volume()
    tot = dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0, steps=0, rain_gross=0.0, loss=0.0,
               melt=0.0, ret=0.0, runon=0.0)
    loss_plan = dict(t_next=0.0, sumf=float(nvalid))
    mass_rows = []
    gauge_rows = []
    culvert_rows = []
    last_row = dict(t=0.0, v=v_start, vin=0.0, vout=0.0, rain=0.0, ret=0.0, runon=0.0)
    mindt_int = [math.inf]

    def write_row(t, qin, qout, lastdt):
        v = eng.volume()
        dvin = tot["vin"] - last_row["vin"]
        dvout = tot["vout"] - last_row["vout"]
        drain = tot["rain"] - last_row["rain"]
        verr = (v - last_row["v"]) - (dvin + drain) + dvout - (tot["ret"] - last_row["ret"]) \
            + (tot["runon"] - last_row["runon"])
        mass_rows.append((t, lastdt, mindt_int[0] if math.isfinite(mindt_int[0]) else lastdt,
                          tot["steps"], eng.wet_area(), v, qin, 0.0, qout, 0.0, verr,
                          tot["rain"]))
        if d.gauges:
            gauge_rows.append([t] + eng.gauge_q())
        if d.culverts:
            culvert_rows.append([t] + [v for c in eng.culvert_state() for v in c[:3]])
        last_row.update(t=t, v=v, vin=tot["vin"], vout=tot["vout"], rain=tot["rain"],
                        ret=tot["ret"], runon=tot["runon"])
        mindt_int[0] = math.inf

    def loss_end():
        """The loss interval just ended: run-on soaks in, return flow comes back, the dry soil
        recovers. Run-on works each fine cell at its own standing depth and soil (eng.h_fine
        pours the leaf's level over its fine beds), then takes the volume back off the one leaf
        level, as the uniform ACC does per cell (engine_acc9.loss_end)."""
        if not lo.t1 > lo.t0:
            return
        if lo.runon:
            cap = lo.runon_capacity(eng.h_fine())
            if cap is not None:
                took = lo.book_runon(eng.take_water(cap)) * dx2
                tot["runon"] += took
                tot["loss"] += took
        back = lo.release()
        if back is not None:
            tot["ret"] += lo.book_return(eng.add_water(back)) * dx2
        lo.end_interval(eng.h_fine() if lo.wants_depth() else None)

    t = 0.0
    next_mass = d.massint if d.massint > 0 else math.inf
    ei = 0
    qin = qout = lastdt = 0.0
    while t < d.sim_time - 1e-9 * d.sim_time:
        if cancel is not None and cancel():
            raise Cancelled("cancelled")
        while ei < len(events) and events[ei] <= t + 1e-9 * max(1.0, t):
            ei += 1
        t_end = float(events[ei]) if ei < len(events) else d.sim_time
        if lo is not None and t >= loss_plan["t_next"] - 1e-9 * max(1.0, t):
            loss_end()
            # a new loss interval: each fine cell's share of its rain, a leaf the mean
            t_next = min(lo.next_time(t), d.sim_time)
            f = lo.plan(t, t_next)
            sumf = eng.set_rain_factor(f) if eng.loss else float(np.sum(f[d.valid]))
            loss_plan.update(t_next=t_next, sumf=sumf)
        stop = min(t_end, next_mass) if next_mass > t else t_end
        step = eng.held_step()
        est = (stop - t) / step if step > 0.0 else 1.0
        nst = int(min(BATCH_STEPS, math.ceil(est) + 2))
        if not eng.busy():
            t_new, landed, bt = t_end, True, dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0,
                                                  steps=0, mindt=0.0, lastdt=0.0, qin=0.0,
                                                  qout=0.0)
        else:
            t_new, landed, bt = eng.batch(t, t_end, next_mass, nst)
        for k in ("vin", "vout", "clip"):
            tot[k] += bt[k]
        if lo is not None and eng.loss:
            # the kernels added bt["rain"] (m) x each leaf's factor over its area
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
            if d.breach is not None and t in bed_times:
                apply_bed(t)
            if t in snap_k and not d.depthoff:
                dio._write_asc(e9._wd_name(root, snap_k[t]),
                               np.where(d.valid, eng.h_fine(), NODATA), d.xll, d.yll, d.dx)
        while t >= next_mass - 1e-9 * max(1.0, next_mass):
            write_row(t, qin, qout, lastdt)
            next_mass += d.massint
        if progress:
            progress(t, d.sim_time)
    if lo is not None:
        loss_end()
    # results on the fine grid
    arr_ = bk.arrays
    nc = m.nc

    def leaf(name):
        return np.asarray(arr_[name][:nc], np.float64)
    hmax_l, tmax_l, arr_l = leaf("hmax"), leaf("tmax"), leaf("arr")
    hmax = eng.h_fine(hmax_l)
    own = np.where(m.own >= 0, m.own, 0)
    coarse = (m.own >= 0) & (m.size[own] > 1)
    fine_wet = hmax > H_DRY

    def spread(v, fill):
        f = m.to_fine(v, fill)
        return np.where(coarse & ~fine_wet, fill, f)
    vmax = spread(leaf("vmax"), 0.0)
    dvmax = spread(leaf("dvmax"), 0.0)
    tmax = spread(tmax_l, -1.0)
    arr = spread(arr_l, -1.0)
    arr = np.where(coarse & (hmax <= d.arr_depth), -1.0, arr)
    emax = m.to_fine(leaf("emax"), -1.0e30)
    emax = np.where(coarse, np.where(fine_wet, d.z + hmax, -1.0e30), emax)
    ok = d.valid
    wet_ever = ok & (tmax >= 0.0) & (hmax > H_DRY)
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
        f.write(e9.MASS_HEADER + "\n")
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
        d.breach.write_bed(root + ".bed", eng.zfine)
        if pool is not None:
            pool.write(root + ".pool")
    v_end = eng.volume()
    stats = {
        "engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
        "precision": pr.name(bk.real),
        "scheme": "accq", "cells": d.ny * d.nx, "leaf_cells": nc, "steps": tot["steps"],
        "sim_time_s": d.sim_time, "wall_s": round(time.time() - t_wall, 3), "cfl": d.alpha,
        "theta": d.theta, "initial_volume_m3": v_start, "final_volume_m3": v_end,
        "injected_m3": tot["vin"] + tot["rain"], "inflow_m3": tot["vin"],
        "outflow_m3": tot["vout"], "rain_m3": tot["rain"], "clipped_m3": tot["clip"],
        "mass_error_m3": v_end - v_start - (tot["vin"] + tot["rain"]) + tot["vout"]
        - tot["ret"] + tot["runon"],
        "quadtree": dict(m.stats(), block_map=blocks, **eng.mesh_notes),
        "dry_skip": eng.skip_stats(),
        "outflow_rounding_m3": e9.outflow_rounding(d, bk.kind, d.sim_time, bk.real),
    }
    if lo is not None:
        dio._write_asc(root + ".infil", np.where(d.valid, lo.lost, NODATA), d.xll, d.yll, d.dx,
                       fmt="%.4f")
        stats["rain_gross_m3"] = tot["rain_gross"]
        stats["loss_m3"] = tot["loss"]
        if lo.runon:
            stats["runon_m3"] = tot["runon"]
            # Boann 14.14.1: whether the one-level-per-leaf run-on closure is the conservative
            # one on this mesh and this ground (losses.runon_subgrid); post_run warns when not.
            stats["runon_subgrid"] = lo.runon_subgrid(m.own, m.nc)
        if lo.returns:
            stats["return_m3"] = tot["ret"]
            stats["soil_store_m3"] = float(lo.stored()[d.valid].sum()) * dx2
        if lo.melt is not None:
            stats["melt_m3"] = tot["melt"]
            if lo.has_swe():
                dio._write_asc(root + ".swe", np.where(d.valid, lo.swe, NODATA), d.xll, d.yll,
                               d.dx, fmt="%.4f")
        stats["losses"] = lo.summary()
    if culverts_out:
        stats["culverts"] = culverts_out
        stats.update(cv.cut_warnings(culverts_out))       # run.json
    if d.bridges:
        stats["bridges"] = br.summary(d.bridges, d.bridge_settings, say)
    bw = list(getattr(d, "breakline_warnings", None) or [])
    if d.crest or bw:
        stats["breaklines"] = bl.summary(d.crest, d.z, d.nx, d.dx)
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
    say("finished: {} steps in {:.1f} s on {:,} cells; volume error {:.3g} m3 (clamped "
        "{:.3g} m3)".format(tot["steps"], stats["wall_s"], nc, stats["mass_error_m3"],
                            tot["clip"]))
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
