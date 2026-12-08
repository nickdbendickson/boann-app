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

Not on the quadtree yet (refused, never dropped): an in-terrain breach.
No dry-tile skip, no restart files, no particle tracker (the deck's tracker words are ignored with
a note). Runs on the CPU (float64, the reference; cpu32 the float32 build), Metal and OpenCL.

Run it alone:  python -m boann.engine_accq run.par [-backend cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import acc9_backend as ab
from . import bc9
from . import breakline as bl
from . import bridge as br
from . import culvert as cv
from . import deckio as dio
from . import engine_acc9 as e9
from . import qtbuild
from . import qtmesh
from .deckio import EngineError, Cancelled  # noqa: F401  (re-exported for callers)

NAME = "Boann ACC on a quadtree (local inertial, block quadtree)"
VERSION = "1.0.0"     # 1.0.0 (Boann 13.0.0): friction on the new discharge (as ACC). 0.2.0 (Boann 12.4.0): culvert links and bridges. 0.1.0 (Boann 12.3.0): first quadtree ACC (CPU, Metal, OpenCL)

G, H_DRY, H_VEL, H_MAX = e9.G, e9.H_DRY, e9.H_VEL, e9.H_MAX
NODATA = e9.NODATA
BATCH_STEPS = e9.BATCH_STEPS


def refuse(d):
    """Stop on what the quadtree does not run yet, rather than run the deck without it."""
    if getattr(d, "losses", None) is not None:
        raise EngineError("the .par file asks for rainfall losses, which Boann's quadtree ACC "
                          "does not run yet. Use the ACC engine (--solver acc) for losses.")
    if getattr(d, "breach", None) is not None:
        raise EngineError("the .par file has a breachfile, which Boann's quadtree ACC does not "
                          "lower into the bed yet. Use the ACC engine (--solver acc).")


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
    return out


def _bridge_block(d, m):
    """(block, [(leaf, bit)]) of bridge.kernel_pack with each face's key on the quadtree face
    between its two (fine) cells"""
    if not getattr(d, "bridges", None):
        return np.zeros(0), []
    block, _bits = br.kernel_pack(d.bridges, d.bridge_settings)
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
        lay = ab.accq_layout(nc, nf, m.cface.size, len(s_cell), len(series), real,
                             n_cblock=cblock.size + bblock.size)
        a = self.a = backend.allocate(lay)
        a["z"][:] = m.z
        a["nm"][:] = m.n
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
        self.c_state = []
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
        a["ust"][ab.U_NSTEP] = 2
        p = self.p = backend.params()
        p.nx, p.ny = d.nx, d.ny
        p.nc, p.nf, p.gw = nc, nf, ab.ACCQ_GW
        p.wr = ab.accq_rows(nc, nf)
        p.n_src, p.n_series = len(s_cell), len(series)
        p.n_culv = self.n_culv
        p.n_bface, p.bbase = self.n_bface, self.bbase
        p.fric2d = 1 if d.fric2d else 0
        p.rain = rain
        p.dx, p.dt_max, p.alpha, p.g = d.dx, d.dt_max, d.alpha, G
        p.h_dry, p.h_vel, p.h_max, p.theta = H_DRY, H_VEL, H_MAX, d.theta
        p.arr_depth = d.arr_depth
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
            self.d.dx * self.d.dx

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

    def set_series(self, t0, t1):
        ab_ = self.bk.arrays["ser_ab"]
        span = t1 - t0
        for k, s in enumerate(self.series):
            a = s.at(t0)
            b = (s.at(t1) - a) / span if (s.series is not None and span > 0.0) else 0.0
            ab_[2 * k] = a
            ab_[2 * k + 1] = b

    def batch(self, t0, t_end, t_soft, nsteps):
        return e9.Engine.batch(self, t0, t_end, t_soft, nsteps)


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", levels=None,
            tile=None):
    """Run a deck with the quadtree ACC; returns the stats dict. backend: auto, cpu (float64),
    cpu32, metal, opencl. levels / tile: a tile level map in place of the deck's (tests)."""
    def say(msg):
        if log:
            log(msg)
    d = e9.Deck(par_path)
    refuse(d)
    for n in d.notes:
        say(n)
    for w in ("tracker", "trackfile", "checkpoint", "restart"):
        if w in d.par:
            say("'{}' is not run on the quadtree ACC yet (ignored).".format(w))
    try:
        bk = ab.make(backend, log=say, quadtree=True)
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
    blocks = qtbuild.write_block_map(qtbuild.blockmap_stem(eng.proxy), eng.levels, eng.proxy,
                                     eng.tile, qtbuild.case_crs(eng.proxy))
    say("{} {} on {}: {:,} cells for {:,} fine cells of {:g} m ({}x fewer), sim {:g} s, cfl {:g}, "
        "theta {:g}".format(NAME, VERSION, bk.device, m.nc, int(d.valid.sum()), d.dx,
                            m.stats()["reduction"], d.sim_time, d.alpha, d.theta))
    dx2 = d.dx * d.dx
    nvalid = int(d.valid.sum())
    snaps = d.snapshot_times()
    ev = [bc9.event_times(d.bounds, d.rain, None, d.sim_time), snaps, [d.sim_time]]
    events = np.unique(np.concatenate([np.asarray(e, np.float64) for e in ev]))
    events = events[(events > 0.0) & (events <= d.sim_time)]
    snap_k = {round(float(t), 9): int(round(t / d.saveint)) for t in snaps}
    eng.observe0()
    if snaps.size and not d.depthoff:
        dio._write_asc(e9._wd_name(root, 0), np.where(d.valid, eng.h_fine(), NODATA), d.xll,
                       d.yll, d.dx)
    v_start = eng.volume()
    tot = dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0, steps=0)
    mass_rows = []
    gauge_rows = []
    culvert_rows = []
    last_row = dict(t=0.0, v=v_start, vin=0.0, vout=0.0, rain=0.0)
    mindt_int = [math.inf]

    def write_row(t, qin, qout, lastdt):
        v = eng.volume()
        dvin = tot["vin"] - last_row["vin"]
        dvout = tot["vout"] - last_row["vout"]
        drain = tot["rain"] - last_row["rain"]
        verr = (v - last_row["v"]) - (dvin + drain) + dvout
        mass_rows.append((t, lastdt, mindt_int[0] if math.isfinite(mindt_int[0]) else lastdt,
                          tot["steps"], eng.wet_area(), v, qin, 0.0, qout, 0.0, verr,
                          tot["rain"]))
        if d.gauges:
            gauge_rows.append([t] + eng.gauge_q())
        if d.culverts:
            culvert_rows.append([t] + [v for c in eng.culvert_state() for v in c[:3]])
        last_row.update(t=t, v=v, vin=tot["vin"], vout=tot["vout"], rain=tot["rain"])
        mindt_int[0] = math.inf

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
        smax = float(bk.arrays["st"][ab.S_SMAX])
        stop = min(t_end, next_mass) if next_mass > t else t_end
        est = (stop - t) / min(d.dt_max, d.alpha * d.dx / smax) if smax > 0.0 else 1.0
        nst = int(min(BATCH_STEPS, math.ceil(est) + 2))
        if not eng.busy():
            t_new, landed, bt = t_end, True, dict(vin=0.0, vout=0.0, clip=0.0, rain=0.0,
                                                  steps=0, mindt=0.0, lastdt=0.0, qin=0.0,
                                                  qout=0.0)
        else:
            t_new, landed, bt = eng.batch(t, t_end, next_mass, nst)
        for k in ("vin", "vout", "clip"):
            tot[k] += bt[k]
        tot["rain"] += bt["rain"] * dx2 * nvalid
        tot["steps"] += bt["steps"]
        if bt["steps"]:
            mindt_int[0] = min(mindt_int[0], bt["mindt"])
            lastdt, qin, qout = bt["lastdt"], bt["qin"], bt["qout"]
        t = t_new
        if landed:
            key = round(t, 9)
            if key in snap_k and not d.depthoff:
                dio._write_asc(e9._wd_name(root, snap_k[key]),
                               np.where(d.valid, eng.h_fine(), NODATA), d.xll, d.yll, d.dx)
        while t >= next_mass - 1e-9 * max(1.0, next_mass):
            write_row(t, qin, qout, lastdt)
            next_mass += d.massint
        if progress:
            progress(t, d.sim_time)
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
        culverts_out = cv.summary(d.culverts, eng.culvert_state(), say)
    v_end = eng.volume()
    stats = {
        "engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
        "scheme": "accq", "cells": d.ny * d.nx, "leaf_cells": nc, "steps": tot["steps"],
        "sim_time_s": d.sim_time, "wall_s": round(time.time() - t_wall, 3), "cfl": d.alpha,
        "theta": d.theta, "initial_volume_m3": v_start, "final_volume_m3": v_end,
        "injected_m3": tot["vin"] + tot["rain"], "inflow_m3": tot["vin"],
        "outflow_m3": tot["vout"], "rain_m3": tot["rain"], "clipped_m3": tot["clip"],
        "mass_error_m3": v_end - v_start - (tot["vin"] + tot["rain"]) + tot["vout"],
        "quadtree": dict(m.stats(), block_map=blocks, **eng.mesh_notes),
    }
    if culverts_out:
        stats["culverts"] = culverts_out
    if d.bridges:
        stats["bridges"] = br.summary(d.bridges, d.bridge_settings, say)
    if d.crest:
        stats["breaklines"] = bl.summary(d.crest, d.z, d.nx, d.dx)
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    say("finished: {} steps in {:.1f} s on {:,} cells; volume error {:.3g} m3 (clamped "
        "{:.3g} m3)".format(tot["steps"], stats["wall_s"], nc, stats["mass_error_m3"],
                            tot["clip"]))
    return stats


def main(argv):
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
        stats = run_par(args[-1], log=print, backend=backend,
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
