"""Boann, shock-capturing on a quadtree (quadtree design, phase Q2, 2026-12-07): the FV1 HLLC
finite-volume scheme (kernels_fv.metal) on the leaf cells of a static block quadtree
(qtmesh.py, kernels_fvq.metal). Fine cells where the ground or the deck needs them, cells of
2, 4 or 8 fine cells a side elsewhere, one global time step. The same .par deck and the same
result files as engine_fv.py, written on the deck's fine grid.

The mesh comes from the .par's qt_* words (qtbuild.py: relief, channels, breaklines, inflow
points, area polygons, or an edited block map; a TOML case's [mesh] table writes them). NoData,
the grid's edge, breakline faces, gauge lines and tiles part wet at the start stay fine; then the
2:1 rule. Each run writes its block map (<resroot>_blocks.asc / .tif / .geojson); `boann mesh`
writes it without running.

Results on the fine grid: a fine leaf's own values; a wet coarse leaf holds one water level over
its fine beds (depth max(0, level - fine bed)) that keeps the leaf's volume (qtmesh.depth_fine: the
leaf's level where it clears every fine bed, else lower, the water poured into the low fine cells),
and its speed, arrival and time of peak spread over the fine cells it wets.

Culverts (0.2.0, Boann 12.4.0): the uniform FV1's culvert links, word for word. Every inlet and
outlet patch cell and level cell is kept fine (also on a block map read back), so the link reads
and feeds them as on the uniform grid.

Not on the quadtree yet (refused, never dropped): bridges, water-level edges (HFIX / HVAR), an
in-terrain breach, restart files. Runs on Metal, OpenCL or the CPU build (phase Q3:
float32 everywhere, the GPUs within the uniform FV1's GPU tolerances of the CPU build).

Run it alone:  python -m boann.engine_fvq run.par [-backend cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import deckio as bl
from . import backends as be
from . import breakline as brk
from . import culvert as cv
from . import fvdeck as mfe
from . import qtbuild
from . import qtmesh
from .fvdeck import Deck, _f, _setf

NAME = "Boann, shock-capturing on a quadtree (HLLC finite volume, block quadtree)"
VERSION = "0.2.0"     # 0.2.0 (Boann 12.4.0): culvert links. 0.1.0 (Boann 12.1.0): first quadtree FV1 (CPU, Metal, OpenCL)
G = bl.G
DRY_M = bl.DRY_M
NODATA = bl.NODATA
BATCH_STEPS = 64

EngineError = bl.EngineError
Cancelled = bl.Cancelled

_FREE_BITS = {"N": 1, "S": 2, "E": 4, "W": 8}
S_T, S_DT, S_WMAX, S_WNEXT, S_VIN, S_VOUT, S_CLIP, S_STEPS, S_MINDT = range(9)
S_QIN, S_QOUT, S_LASTDT, S_RAIN, S_RAIND = 13, 14, 15, 16, 17
MF_FIX = 1.0e-4


def refuse(d):
    """Stop on what the quadtree does not run yet, rather than run the deck without it."""
    if getattr(d, "losses", None) is not None:
        raise EngineError("the .par file asks for rainfall losses, which Boann's quadtree FV1 "
                          "does not run yet. Use the FV1 engine (--solver fv) for losses.")
    if getattr(d, "bridges", None):
        raise EngineError("the .par file has a bridgefile, which Boann's quadtree FV1 does not "
                          "run yet. Use the FV1 engine (--solver fv) for bridges.")
    if getattr(d, "breach", None) is not None:
        raise EngineError("the .par file has a breachfile, which Boann's quadtree FV1 does not "
                          "lower into the bed yet. Use the FV1 engine (--solver fv).")
    if mfe.wl_faces(d):
        raise EngineError("the .bci file holds a water-level boundary (HFIX or HVAR), which "
                          "Boann's quadtree FV1 does not support yet. Use the FV1 engine.")


def culvert_cells(d):
    """(row, col) of every culvert patch and level cell: kept fine on the quadtree"""
    out = []
    for lk in getattr(d, "culverts", None) or []:
        for patch in (lk.pin, lk.pout, lk.sin, lk.sout):
            out += [(int(j), int(i)) for j, i in patch]
    return out


def keep_fine(levels, valid, tile, cells):
    """levels with the tiles holding cells at level 0, then the 2:1 rule"""
    if not cells:
        return np.asarray(levels)
    lv = np.array(levels)
    lv[qtmesh.forced_fine(valid, tile, cells)] = 0
    return qtmesh.balance(lv)


class Engine:
    def __init__(self, deck, backend, levels=None, tile=None):
        self.d = d = deck
        self.b = backend
        refuse(d)
        self.mesh_notes = {}
        if levels is None:
            tile, levels, self.mesh_notes = qtbuild.levels_for_deck(d)
        else:
            tile = tile or qtmesh.TILE
        levels = keep_fine(levels, d.valid, tile, culvert_cells(d))
        self.levels, self.tile = np.asarray(levels), tile
        self.zref = float(d.z[d.valid].min()) if d.valid.any() else 0.0
        try:
            m = self.mesh = qtmesh.Mesh(d.z, d.valid, d.n, d.h0, d.dx, levels, tile,
                                        crest=getattr(d, "crest", None))
        except qtmesh.MeshError as e:
            raise EngineError("quadtree mesh: {}".format(e))
        self.series = list(d.series) + ([("rain",) + tuple(d.rain)] if d.rain is not None else [])
        n_values = sum(len(s[1]) for s in self.series)
        nc, nf = m.nc, m.nf
        self.culverts = list(getattr(d, "culverts", None) or [])
        self.c_state = []
        cpack = None
        if self.culverts:
            # entries after the point sources and one header word, on the zref datum
            cpack = cv.kernel_pack(self.culverts, d.grid, d.culvert_settings,
                                   len(d.src_cells) + 1, zshift=self.zref)
        a = self.a = backend.allocate(be.fvq_buffer_layout(
            nc, nf, m.cface.size, len(d.src_cells), len(self.series), n_values,
            n_culv_src=len(cpack[0]) if cpack else 0,
            n_cblock=cpack[3].size if cpack else 0))
        a["z"][:] = m.z - self.zref
        a["n2"][:] = m.n ** 2
        a["h"][:] = m.h0
        a["cs"][:] = (m.size.astype(np.float32) * np.float32(d.dx)).astype(np.float32)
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
            leaf = int(m.own[r, c])
            if leaf < 0:
                raise EngineError("an inflow point (row {}, col {}) is on a NoData cell".format(
                    r, c))
            a["s_cell"][i] = leaf
            a["s_series"][i] = k
        if cpack is not None:
            cells, _kinds, _ci, block = cpack
            cb = len(d.src_cells) + 1
            a["s_cell"][cb - 1] = n_values                 # the culvert block's offset in ser_q
            leaves = []
            for c in cells:
                r, cc = divmod(int(c), d.nx)
                leaf = int(m.own[r, cc])
                if leaf < 0 or m.size[leaf] != 1:
                    raise EngineError("a culvert cell (row {}, col {}) is not a fine quadtree "
                                      "cell (mesh bug)".format(r, cc))
                leaves.append(leaf)
            a["s_cell"][cb:cb + len(cells)] = leaves
            a["ser_q"][n_values:n_values + block.size] = block
            for k in range(len(self.culverts)):
                s0 = int(round(block[k * cv.BLOCK + 13]))      # absolute entry index
                w = nc + s0 - cb
                a["src"][w + 4] = a["src"][w + 5] = -3.0e38
                self.c_state.append(w)
        a["fcell"][:] = m.fcell.ravel()
        a["fnb"][:] = m.fnb.ravel()
        a["finfo"][:] = (m.axis | (m.kind << 1)).astype(np.uint32)
        a["flen"][:] = (m.flen.astype(np.float32) * np.float32(d.dx)).astype(np.float32)
        a["fzc"][:] = np.where(m.crest > m.NOCREST, m.crest - self.zref, m.NOCREST)
        a["coff"][:] = m.coff
        a["cface"][:] = m.cface
        # first step's dt: the still-water wave speed per fine cell of side, deepest over cells
        h = a["h"].astype(np.float64)
        w = np.where(h > DRY_M, np.sqrt(G * np.maximum(h, 0.0)), 0.0) / m.size
        w0 = float(w.max()) if w.size else 0.0
        a["st"][S_WMAX] = np.float32(w0).view(np.uint32)
        p = self.p = be.FvqParams()
        p.nc, p.nf, p.gw = nc, nf, be.FVQ_GW
        p.free_mask = sum(_FREE_BITS[e] for e in d.free)
        p.n_src, p.n_series = len(d.src_cells), len(d.series)
        p.dx, p.dt0, p.alpha, p.g = d.dx, d.dt0, d.cfl, G
        p.dry, p.arr_depth = DRY_M, d.arr_depth
        p.rain = int(d.rain is not None)
        p.n_culv = len(self.culverts)
        self.area = (m.size.astype(np.float64) * d.dx) ** 2
        self.rain_area = float(self.area.sum())
        self.scheme = "fvq"

    def h_leaf(self):
        return self.a["h"].astype(np.float64)

    def volume(self):
        return float((self.h_leaf() * self.area).sum())

    def h_fine(self, h=None):
        h = self.h_leaf() if h is None else np.asarray(h, np.float64)
        return self.mesh.depth_fine(h, self.mesh.z, self.d.z, DRY_M)

    def culvert_state(self):
        """[(Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max)] per culvert (levels on the
        deck's datum), as the last step left them (engine_fv.Engine.culvert_state)"""
        src = self.a["src"]
        out = []
        for w in self.c_state:
            v = [float(x) for x in src[w:w + cv.N_STATE]]
            for k in (1, 2, 4, 5):
                v[k] += self.zref
            out.append(tuple(v))
        return out

    def batch(self, t, t_event, nsteps, clip):
        st = self.a["st"]
        p = self.p
        p.t0, p.t_end = t, t_event - t
        p.clip_end = int(bool(clip))
        wm = st[S_WMAX]
        st[:] = 0
        st[S_WMAX] = wm
        _setf(st, S_MINDT, 1e30)
        self.b.run_batch(p, nsteps, 0)
        return {"t_local": _f(st, S_T), "dt": _f(st, S_LASTDT), "steps": int(st[S_STEPS]),
                "min_dt": _f(st, S_MINDT), "vin": _f(st, S_VIN), "vout": _f(st, S_VOUT),
                "clip": int(st[S_CLIP]) * MF_FIX, "qin": _f(st, S_QIN),
                "qout": int(st[S_QOUT]) * MF_FIX,
                "vrain": _f(st, S_RAIND) * self.rain_area}


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", levels=None,
            tile=None):
    """Run a .par file with the quadtree FV1. backend: 'auto' (Metal on a Mac, else the CPU
    build), 'metal', 'opencl' or 'cpu'. levels / tile: a tile level map in place of the deck's
    (tests)."""
    def say(msg):
        if log:
            log(msg)

    deck = Deck(par_path)
    deck.boann_par_path = os.path.abspath(par_path)
    if "qt_levels" in deck.par and deck.par["qt_levels"] is not True:
        deck.qt_levels_path = os.path.join(os.path.dirname(os.path.abspath(par_path)),
                                           str(deck.par["qt_levels"]))
    refuse(deck)
    try:
        bk = be.make_backend(backend, spec=be.FVQ_SPEC, log=say)
    except be.BackendError as e:
        raise EngineError(str(e))
    try:
        return _run(deck, bk, progress, cancel, say, levels, tile)
    finally:
        bk.close()


def _run(d, bk, progress, cancel, say, levels=None, tile=None):
    eng = Engine(d, bk, levels=levels, tile=tile)
    m = eng.mesh
    a = eng.a
    ny, nx, dx = d.ny, d.nx, d.dx
    xll, yll = d.xll, d.yll
    root = d.root
    sim, massint, saveint = d.sim, d.massint, d.saveint
    gauges = qtmesh.gauge_faces(m, d.gauges, xll, yll)
    blocks = qtbuild.write_block_map(qtbuild.blockmap_stem(d), eng.levels, d, eng.tile,
                                     qtbuild.case_crs(d))
    say("Quadtree: {leaf_cells:,} cells for {fine_cells:,} fine cells ({reduction}x fewer), "
        "{faces:,} faces; cells by side (fine cells): {cells_by_size}".format(**m.stats()))

    def gauge_q():
        fh = a["fh"]
        return [sign * float(sum(float(fh[f]) * n for f, n in hits)) * dx
                for sign, hits in gauges]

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
    next_snap = 0.0 if saveint <= sim else None
    vol0 = eng.volume()
    vin = vout = clip = vrain = 0.0
    qin = qout = 0.0
    batches = 0
    t_start = time.time()
    last_prog = t_start

    def write_mass(tt):
        vol = eng.volume()
        verr = vol - (vol0 + vin - vout)
        area = float(eng.area[eng.h_leaf() > DRY_M].sum())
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
        if eng.culverts:
            culvert_rows.append([tt] + [v for c in eng.culvert_state() for v in c[:3]])
    write_mass.last_err = 0.0
    write_mass.last_t = 0.0
    culvert_rows = []

    try:
        while t < sim - 1e-6:
            if cancel and cancel():
                raise Cancelled("cancelled")
            if next_snap is not None and t >= next_snap - 1e-6:
                bl._write_asc("{}-{:04d}.wd".format(root, snap_k), eng.h_fine(), xll, yll, dx)
                snap_k += 1
                next_snap = snap_k * saveint if snap_k * saveint <= sim + 1e-9 else None
            t_event = min(sim, next_mass, next_snap if next_snap is not None else sim)
            want = int(math.ceil((t_event - t) / max(mean_dt, 1e-3))) + 1
            n = max(1, min(BATCH_STEPS, want))
            out = eng.batch(t, t_event, n, False)
            batches += 1
            if out["steps"]:
                vin += out["vin"] + out["vrain"]
                vout += out["vout"]
                vrain += out["vrain"]
                clip += out["clip"]
                steps += out["steps"]
                min_dt = min(min_dt, out["min_dt"])
                last_dt = out["dt"]
                qin, qout = out["qin"], out["qout"]
                mean_dt = out["t_local"] / out["steps"]
            if not out["steps"] and out["t_local"] < (t_event - t) - 2e-3:
                raise EngineError("Boann (quadtree FV1) made no progress at t = {:.1f} s".format(t))
            t += out["t_local"]
            if (t_event - t) <= 2e-3:
                t = max(t, t_event)
            if t >= next_mass - 1e-6:
                write_mass(t)
                next_mass += massint
            now = time.time()
            if progress and now - last_prog > 2.0:
                progress(t, sim)
                last_prog = now
        if write_mass.last_t < t - 1e-6:
            write_mass(t)
        if next_snap is not None and t >= next_snap - 1e-9:
            bl._write_asc("{}-{:04d}.wd".format(root, snap_k), eng.h_fine(), xll, yll, dx)
    finally:
        mass_f.close()
        if dis_f:
            dis_f.close()

    valid = d.valid
    nc = m.nc
    hmax = eng.h_fine(a["hmax"])
    own = np.where(m.own >= 0, m.own, 0)
    coarse = (m.own >= 0) & (m.size[own] > 1)
    wet = hmax > 0

    def spread(v, fill):
        f = m.to_fine(np.asarray(v, np.float64), fill)
        return np.where(coarse & ~wet, fill, f)
    vmax = spread(a["vmax"][:nc], 0.0)
    dv = spread(a["vmax"][nc:], 0.0)
    arrival = spread(a["arr"], NODATA)
    arrival = np.where(coarse & (hmax <= d.arr_depth), NODATA, arrival)
    tmax = spread(a["tmax"], NODATA)
    bl._write_asc(root + ".max", np.where(valid, hmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxVc", np.where(valid, vmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxDV", np.where(valid, dv, NODATA), xll, yll, dx)
    bl._write_asc(root + ".inittm", np.where(valid, arrival, NODATA), xll, yll, dx, fmt="%.4f")
    bl._write_asc(root + ".maxtm", np.where(valid & wet, tmax, NODATA), xll, yll, dx,
                  fmt="%.4f")
    bl._write_asc(root + ".mxe", np.where(valid & wet, d.z + hmax, NODATA), xll, yll, dx)
    vol = eng.volume()
    wall = time.time() - t_start
    stats = {"engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
             "scheme": "fvq", "steps": steps, "batches": batches, "sim_time_s": t,
             "wall_s": round(wall, 2), "cells": nx * ny, "leaf_cells": nc,
             "injected_m3": vin, "outflow_m3": vout, "final_volume_m3": vol,
             "mass_error_m3": vol - (vol0 + vin - vout), "clipped_m3": clip, "rain_m3": vrain,
             "quadtree": dict(m.stats(), block_map=blocks, **eng.mesh_notes)}
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    if eng.culverts:
        cv.write_series(root, eng.culverts, culvert_rows)
        stats["culverts"] = cv.summary(eng.culverts, eng.culvert_state(), say)
    if getattr(d, "crest", None):
        stats["breaklines"] = brk.summary(d.crest, d.z, d.nx, d.dx)
    say("Boann, quadtree FV1 ({}, {}): {} steps, {:.2f} h simulated in {:.1f} min on {:,} cells "
        "({:,} fine); volume error {:.3g} m3 of {:.4g} m3 injected.".format(
            bk.kind, bk.device, steps, t / 3600.0, wall / 60.0, nc, int(valid.sum()),
            stats["mass_error_m3"], vin))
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
