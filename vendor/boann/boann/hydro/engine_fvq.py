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

In-terrain breach (0.3.0, Boann 13.6.0): the uniform FV1's notch (fvdeck.TerrainBreach), word for
word. Every breach cell is kept fine, so the notch lowers that cell's own bed between batches as on
the uniform grid; the pool volume is read from the leaves under the pool mask, the peak water level
(.mxe) and the final bed (.bed) as the uniform FV1 writes them.

Rainfall losses (0.5.0, Boann 13.8.0): losses.py on the fine grid; a leaf's share of the rain is
the mean of its fine cells', return flow lands on the leaf over its fine cells.

Bridges (0.6.0, Boann 13.9.0): both cells of every bridge face kept fine, so the uniform FV1's
bridge cap and pier drag run word for word, the face found by its quadtree face index.

Run-on (0.8.0, Boann 14.14.0): each fine cell soaks the water standing on it at its own pour depth
(h_fine spreads the leaf's one level over its fine beds), the volume taken back off the one leaf
level with the discharge in proportion; exact on a fine mesh, a one-level-per-leaf sub-grid closure
on coarse leaves. Which way that closure errs depends on the ground under the leaf, so
stats["runon_subgrid"] counts the leaves whose ground is not uniform and post_run warns that those
depths may be low (Boann 14.14.1).

Not on the quadtree yet (refused, never dropped): water-level edges (HFIX / HVAR), restart files.
Runs on Metal, OpenCL or the CPU build (phase Q3:
float32 everywhere, the GPUs within the uniform FV1's GPU tolerances of the CPU build).

Run it alone:  python -m boann.engine_fvq run.par [-backend cpu] [-v]"""
import math
import os
import time

import numpy as np

from . import deckio as bl
from . import precision as pr
from . import roughness as rough
from . import autocrest as atc
from . import backends as be
from . import breakline as brk
from . import bridge as brg
from . import culvert as cv
from . import fvdeck as mfe
from . import qtbuild
from . import qtmesh
from .fvdeck import Deck, _f, _setf

NAME = "Boann, shock-capturing on a quadtree (HLLC finite volume, block quadtree)"
VERSION = "0.10.2"   # 0.10.2 (Boann 17.0.5): the outflow floor of a FREE edge stops at the wave speed; a flood that still sped up there left a false spike behind the edge.
# was: VERSION = "0.10.1"   # 0.10.1 (Boann 17.0.1): the culverts are planned in a kernel of their own (k_culv_plan_fvq): in k_begin_fvq they made PoCL 7.2 book rain and inflows double on processors with AVX-512; no other result moves.
# was: VERSION = "0.10.0"   # 0.10.0 (Boann 17.0.0): FREE is taken per edge cell, links that share a cell are held to the water it has, a breach cuts the breaklines on its notch and opens on GPUs with memory of their own; 0.9.1 (Boann 16.0.2): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt), so the first step of an inflow on dry ground no longer stands the water of a whole initial_tstep up in the source cell; on a FREE edge whose ground falls outward, the outflow speed there too.
# was: VERSION = "0.9.0"    # 0.9.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.8.1"     # 0.8.1 (Boann 14.14.1): reports runon_subgrid (see engine_accq 1.4.1) and initial_volume_m3, so post_run never has to infer the starting volume from the first .mass row; no computed result moves. 0.8.0 (Boann 14.14.0): run-on infiltration (ponded water soaks in) per fine cell. 0.7.0 (Boann 14.0.0): the uniform FV1's FREE edge (results move at FREE edges). 0.6.0 (Boann 13.9.0): bridges. 0.5.0 (Boann 13.8.0): rainfall losses. 0.4.0 (Boann 13.7.0): dry-tile skip. 0.3.0 (Boann 13.6.0): in-terrain breach. 0.2.0 (Boann 12.4.0): culvert links. 0.1.0 (Boann 12.1.0): first quadtree FV1 (CPU, Metal, OpenCL)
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
    if getattr(d, "structures", None) is not None:
        raise EngineError("the .par file has a structurefile, which Boann's quadtree FV1 does "
                          "not run yet. Use the uniform engine for weirs, gates and pumps.")
    if mfe.wl_faces(d):
        raise EngineError("the .bci file holds a water-level boundary (HFIX or HVAR), which "
                          "Boann's quadtree FV1 does not support yet. Use the FV1 engine.")
    mfe.refuse_padaptive(d, "quadtree FV1")


def culvert_cells(d):
    """(row, col) of every culvert patch and level cell and (Boann 13.9.0) of the two cells of
    every bridge face: kept fine on the quadtree"""
    out = []
    for lk in getattr(d, "culverts", None) or []:
        for patch in (lk.pin, lk.pout, lk.sin, lk.sout):
            out += [(int(j), int(i)) for j, i in patch]
    for pb in getattr(d, "bridges", None) or []:
        for _ax, _f, L, R in pb.faces:
            out += [divmod(int(L), d.nx), divmod(int(R), d.nx)]
    return out


def breach_cells(d):
    """(row, col) of every breach cell: kept fine on the quadtree, so the notch lowers a cell's
    own bed as on the uniform grid"""
    br = getattr(d, "breach", None)
    if br is None:
        return []
    return [(int(r), int(c)) for r, c in zip(br.rows, br.cols)]


class _Named:
    """one of the engine's grids, looked up by its name at every read and write. On a GPU with
    its own memory the lookup is what reads the grid back and marks it to go up before the next
    batch (opencl_backend.HostArrays); an array kept from before the run would be neither."""

    def __init__(self, arrays, name):
        self.arrays, self.name = arrays, name

    def __getitem__(self, idx):
        return self.arrays[self.name][idx]

    def __setitem__(self, idx, v):
        self.arrays[self.name][idx] = v


def shut_change_cells(d):
    """(row, col) on both sides of every change between open and wall along a side that is FREE in
    part (fvdeck.shut_cells): kept fine, so each coarse edge face is one or the other"""
    out = []
    for side, shut in mfe.shut_cells(d).items():
        for k in np.flatnonzero(shut[1:] != shut[:-1]):
            out += [d.grid.edge_cell(side, int(k)), d.grid.edge_cell(side, int(k) + 1)]
    return out


class _FineIndex:
    """a leaf array read and written through fine-cell flat indices (each leaf's owner); used
    for the breach cells, which are fine leaves"""

    def __init__(self, arr, own):
        self.arr, self.own = arr, own

    def __getitem__(self, idx):
        return self.arr[self.own[idx]]

    def __setitem__(self, idx, v):
        self.arr[self.own[idx]] = v


class _PoolDepth:
    """the .flat of _BreachView.h2(): at the pool mask's fine cells, each leaf's depth weighted
    so that the sum over the mask is the water of the leaves mostly under it (a leaf with half
    or more of its fine cells in the mask: all its water, spread over its masked cells; any other
    leaf: none). A leaf that straddles the pool's edge then counts whole or not at all, so water
    moving inside the pool never shows as outflow. On fine leaves every weight is 1. A NoData
    cell under the mask has no leaf (own = OWN_NODATA) and weighs 0: it is neither counted
    toward any leaf nor read (Boann audit #42: it used to be sent to leaf 0, inflating leaf 0's
    count and adding that unrelated corner leaf's water to the pool volume)."""

    def __init__(self, h, mesh, pool_idx):
        raw = mesh.own.ravel()[pool_idx]
        has = raw >= 0                                   # a fine cell with a leaf (not NoData)
        own = np.where(has, raw, 0)
        cnt = np.bincount(own[has], minlength=mesh.nc).astype(np.float64)
        cells = mesh.size.astype(np.float64) ** 2
        inpool = cnt * 2.0 >= cells
        self.idx, self.own = pool_idx, own
        self.w = np.where(has & inpool[own], cells[own] / np.maximum(cnt[own], 1.0), 0.0)
        self.h = h

    def __getitem__(self, idx):
        if idx is not self.idx:
            raise EngineError("the quadtree breach view reads depths at the pool mask only")
        return np.asarray(self.h[self.own], np.float64) * self.w


class _Flat:
    def __init__(self, flat):
        self.flat = flat


class _BreachView:
    """what fvdeck.TerrainBreach reads and writes on the uniform FV1 engine (a["z"], a["hmax"],
    zref, h2()), on the quadtree's leaves. The breach cells are fine leaves, so their bed and
    peak depth are the cell's own; the pool's water is that of the leaves mostly under the pool
    mask (_PoolDepth). It lives as long as the run, so it holds the grids' names, not the grids
    (_Named)."""

    def __init__(self, eng, breach):
        self.notch_faces, self.cut_crests = eng.notch_faces, eng.cut_crests
        own = np.where(eng.mesh.own >= 0, eng.mesh.own, 0).ravel()
        self.zref = eng.zref
        self.a = {k: _FineIndex(_Named(eng.a, k), own) for k in ("z", "hmax")}
        h = _Named(eng.a, "h")
        self._pool = (_PoolDepth(h, eng.mesh, breach.pool_idx)
                      if breach.pool_idx is not None else None)
        self._h = _FineIndex(h, own)

    def breach_depth(self, idx):
        """depth on the breach cells (fine leaves: each its own leaf's), for a level trigger"""
        return self._h[idx]

    def h2(self):
        return _Flat(self._pool)


QT_PAST = 0xFFFFFFFE     # kernels_fvq.metal: fnb past the grid's edge


def _shut_leaves(m, shut):
    """{side: bool per leaf} of the leaves on a side that is FREE in part whose edge is a wall. The
    leaves on both sides of a change are fine, so a leaf's first edge cell speaks for all of it."""
    out = {}
    for side, mask in shut.items():
        at = {"N": m.r0 == 0, "S": m.r0 + m.size == m.ny,
              "W": m.c0 == 0, "E": m.c0 + m.size == m.nx}[side]
        first = m.c0 if side in ("N", "S") else m.r0
        out[side] = at & mask[np.where(at, first, 0)]
    return out


def _wall_kinds(m, walls):
    """The mesh's face kinds with the wall cells of a side that is FREE in part (walls:
    _shut_leaves) as faces against NoData: the same reflective wall."""
    kind = m.kind.copy()
    for side, leaf in walls.items():
        edge, wall, k = ((qtmesh.K_EDGE_L, qtmesh.K_WALL_L, 0) if side in ("E", "S") else
                         (qtmesh.K_EDGE_R, qtmesh.K_WALL_R, 1))
        f = np.flatnonzero((m.kind == edge) & (m.axis == (0 if side in ("E", "W") else 1)))
        kind[f[leaf[m.fcell[f, k]]]] = wall
    return kind


def _fnb_past(m, walls):
    """The mesh's fnb with QT_PAST where an interior face's cell behind L / ahead of R would lie
    past the grid's edge (both sides one size), so the kernel gives the edge cell its inward bed
    slope next to a FREE edge, as the uniform FV1 does (Boann 14.0.0). Not past a wall cell of a
    side that is FREE in part (walls: _shut_leaves)."""
    fnb = m.fnb.copy()
    inn = np.flatnonzero(m.kind == qtmesh.K_IN)
    L, R, ax = m.fcell[inn, 0], m.fcell[inn, 1], m.axis[inn]
    one = m.size[L] == m.size[R]
    back = one & (fnb[inn, 0] == qtmesh.NONE) & np.where(ax == 0, m.c0[L] == 0, m.r0[L] == 0)
    ahead = one & (fnb[inn, 1] == qtmesh.NONE) & np.where(
        ax == 0, m.c0[R] + m.size[R] == m.nx, m.r0[R] + m.size[R] == m.ny)
    for side, leaf in walls.items():
        on = ax == (0 if side in ("E", "W") else 1)
        if side in ("W", "N"):
            back &= ~(on & leaf[L])
        else:
            ahead &= ~(on & leaf[R])
    fnb[inn[back], 0] = QT_PAST
    fnb[inn[ahead], 1] = QT_PAST
    return fnb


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
        levels = keep_fine(levels, d.valid, tile,
                           culvert_cells(d) + breach_cells(d) + shut_change_cells(d))
        self.levels, self.tile = np.asarray(levels), tile
        self.zref = float(d.z[d.valid].min()) if d.valid.any() else 0.0
        if getattr(d, "breach", None) is not None:
            self.zref = min(self.zref, d.breach.lowest_final())
        try:
            m = self.mesh = qtmesh.Mesh(d.z, d.valid, d.n, d.h0, d.dx, levels, tile,
                                        crest=getattr(d, "crest", None))
        except qtmesh.MeshError as e:
            raise EngineError("quadtree mesh: {}".format(e))
        # the breaklines the breach cuts, and their faces (fine, as Mesh holds every crest)
        self.notch_faces = brk.notch_faces(getattr(d, "crest", None) or {},
                                           getattr(d, "breach", None), d.nx, None,
                                           getattr(d, "breakline_warnings", None))
        if self.notch_faces is not None:
            self.notch_at = m.fine_faces(self.notch_faces.key)
        self.series = list(d.series) + ([("rain",) + tuple(d.rain)] if d.rain is not None else [])
        self.series, self.steps = mfe.step_knots(self.series, gap=d.dt0, real=backend.spec.real)
        n_values = sum(len(s[1]) for s in self.series)
        nc, nf = m.nc, m.nf
        self.culverts = list(getattr(d, "culverts", None) or [])
        self.c_state = []
        cpack = None
        if self.culverts:
            # entries after the point sources and one header word, on the zref datum
            cpack = cv.kernel_pack(self.culverts, d.grid, d.culvert_settings,
                                   len(d.src_cells) + 1, zshift=self.zref,
                                   points=[r * d.nx + c for r, c, _k in d.src_cells],
                                   every=d.culvert_settings.drawcap > cv.DRAWCAP)
        # bridges (Boann 13.9.0): the uniform FV1's block, keyed on the quadtree face between
        # each bridge face's two fine cells, after the culverts' in ser_q, on the zref datum
        self.bridges = list(getattr(d, "bridges", None) or [])
        bblock = np.zeros(0)
        if self.bridges:
            from .engine_accq import _bridge_block
            bblock, _bits = _bridge_block(d, m, zshift=self.zref)
        csize = cpack[3].size if cpack else 0
        nty, ntx = qtmesh.tiles_of(d.ny, d.nx, tile)
        self.nt = nty * ntx
        self.loss = d.rain is not None and getattr(d, "losses", None) is not None
        a = self.a = backend.allocate(be.fvq_buffer_layout(
            nc, nf, m.cface.size, len(d.src_cells), len(self.series), n_values,
            n_culv_src=len(cpack[0]) if cpack else 0,
            n_cblock=csize + bblock.size, nt=self.nt, loss=self.loss,
            rain=mfe.rains(d),
            n_share=cv.share_words(cpack[3], len(self.culverts)) if cpack else 0))
        if bblock.size:
            a["ser_q"][n_values + csize:n_values + csize + bblock.size] = bblock
        a["z"][:] = m.z - self.zref
        a["n2"][:nc] = m.n ** 2
        if self.loss:
            a["n2"][nc:2 * nc] = 1.0
        self._own_ok = m.own >= 0
        self._own = m.own[self._own_ok]
        self._cnt = np.bincount(self._own, minlength=nc).astype(np.float64)
        a["h"][:] = m.h0
        a["cs"][:] = m.size.astype(a["cs"].dtype) * a["cs"].dtype.type(d.dx)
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
        for r, c in breach_cells(d):
            leaf = int(m.own[r, c])
            if leaf < 0 or m.size[leaf] != 1:
                raise EngineError("a breach cell (row {}, col {}) is not a fine quadtree cell "
                                  "(mesh bug)".format(r, c))
        a["fcell"][:] = m.fcell.ravel()
        walls = _shut_leaves(m, mfe.shut_cells(d))
        a["fnb"][:] = _fnb_past(m, walls).ravel()
        a["finfo"][:] = (m.axis | (_wall_kinds(m, walls) << 1)).astype(np.uint32)
        a["flen"][:] = m.flen.astype(a["cs"].dtype) * a["cs"].dtype.type(d.dx)
        a["fzc"][:] = np.where(m.crest > m.NOCREST, m.crest - self.zref, m.NOCREST)
        a["coff"][:] = m.coff
        a["cface"][:] = m.cface
        # first step's dt: the still-water wave speed per fine cell of side, deepest over cells
        h = a["h"].astype(np.float64)
        w = np.where(h > DRY_M, np.sqrt(G * np.maximum(h, 0.0)), 0.0) / m.size
        w0 = float(w.max()) if w.size else 0.0
        a["st"][S_WMAX] = np.float32(w0).view(np.uint32)
        p = self.p = backend.spec.params_cls()
        p.nc, p.nf, p.gw = nc, nf, be.FVQ_GW
        p.free_mask = sum(_FREE_BITS[e] for e in d.free)
        p.n_src, p.n_series = len(d.src_cells), len(d.series)
        p.dx, p.dt0, p.alpha, p.g = d.dx, d.dt0, d.cfl, G
        p.dry, p.arr_depth = DRY_M, d.arr_depth
        p.rain = int(mfe.rains(d))
        p.n_culv = len(self.culverts)
        self.c_block = cpack[3] if cpack is not None else np.zeros(0)
        p.shared_cells = cv.shared_cells(self.c_block, p.n_culv)      # backends.draw_plan
        if bblock.size:
            p.n_bface, p.bbase = bblock.size // brg.BLOCK, n_values + csize
        self._skip_setup(d, m, tile, nty, ntx)
        self.area = (m.size.astype(np.float64) * d.dx) ** 2
        self.rain_area = float(self.area.sum())
        self.gross_area = self.rain_area
        if self.loss and p.rain:
            p.rain = 2                    # rain x each leaf's share (kernels_fvq.metal)
        self.scheme = "fvq"

    def cut_crests(self, notch):
        """Lower the breaklines on the edges of the breach cells to the notch (m, per breach
        cell)."""
        low = self.notch_faces.lower(notch)
        if low.size:
            self.a["fzc"][self.notch_at[low]] = self.notch_faces.z[low] - self.zref

    # -- dry-tile skip (Boann 13.7.0) -------------------------------------------------------------
    # A step wets at most one more cell across a face, so in k steps water moves at most k cells
    # out from where it is. A tile of 16 fine cells holds at least 16 / s cells a side when its
    # largest cell is s fine cells, so water from a wet tile reaches a tile D tiles away
    # (Chebyshev) only after D - 1 whole tiles, at least (D - 1) 16 / s + 1 steps. The host marks
    # the tiles that held water in the last chunk (the kernels' flags) plus the tiles that always
    # run (point sources, culvert cells, breach cells), widens that by SKIP_D tiles and runs
    # SKIP_D x 16 / s steps on it before it looks again. A tile off holds no water and gets none,
    # so skipping its cells and the faces between two of them changes no bit (gate: skip on ==
    # skip off, on the same batches). Off with rain on the grid, `qt_dryskip 0`, or
    # DAMSAFETY_MF_TILES=0. A batch ends at each redraw, so the float32 batch clocks add up in
    # other pieces than with the skip off: times, and so depths, can differ in the last bits.

    SKIP_D = 2

    def _skip_setup(self, d, m, tile, nty, ntx):
        a, p = self.a, self.p
        self.nty, self.ntx = nty, ntx
        ltile = (m.r0 // tile) * ntx + (m.c0 // tile)
        a["tsk"][:] = 0
        a["tsk"][2 * self.nt:] = ltile.astype(np.uint32)   # each cell's tile
        self.ltile = ltile
        word = str(d.par.get("qt_dryskip", "1")).strip().lower()
        on = d.rain is None and be.tiles_wanted() and not bl.word_off(word)
        p.skip, p.nt = int(on), self.nt
        self.chunked = on                 # batches end at each redraw (p.skip off: tests only)
        self.skip_k = max(1, self.SKIP_D * (tile // int(m.size.max())))
        seeds = np.zeros(self.nt, bool)
        rcs = [(r, c) for r, c, _k in d.src_cells] + culvert_cells(d) + breach_cells(d)
        for r, c in rcs:
            seeds[(r // tile) * ntx + (c // tile)] = True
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
            wet = np.bincount(self.ltile, weights=(a["h"] > 0.0), minlength=nt) > 0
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

    def h_leaf(self):
        return self.a["h"].astype(np.float64)

    def volume(self):
        return float((self.h_leaf() * self.area).sum())

    # -- rainfall losses (Boann 13.7.0): losses.py works on the fine grid; a leaf takes the mean
    # of its fine cells' factors, and water given back lands on the leaf over its fine cells
    def set_rain_factor(self, f):
        """Each leaf's share of the rain from now on: the mean of its fine cells' (losses.py).
        The rain the kernels add is then their depth x the sum of the leaves' shares x area."""
        nc = self.mesh.nc
        f = np.asarray(f, np.float64)[self._own_ok]
        leaf = np.bincount(self._own, weights=f, minlength=nc) / np.maximum(self._cnt, 1.0)
        self.a["n2"][nc:2 * nc] = leaf
        held = np.asarray(self.a["n2"][nc:2 * nc], np.float64)
        self.rain_area = float(np.sum(held * self.area, dtype=np.float64))

    def add_water(self, depth):
        """Put depth (m per fine cell) on the grid (return flow), the discharges as they are:
        each leaf gets its fine cells' volume over its area. Returns what each fine cell gave,
        scaled so the leaves' own float difference adds up (the mass check stays exact)."""
        nc = self.mesh.nc
        dep = np.where(self._own_ok, np.maximum(np.asarray(depth, np.float64), 0.0), 0.0)
        want = np.bincount(self._own, weights=dep[self._own_ok], minlength=nc)
        h = self.a["h"]
        old = np.array(h[:nc], np.float64)
        new = (old + want / np.maximum(self._cnt, 1.0)).astype(h.dtype)
        h[:nc] = new
        got = (new.astype(np.float64) - old) * self._cnt
        scale = np.divide(got, want, out=np.zeros(nc), where=want > 0.0)
        return dep * self.mesh.to_fine(scale)

    def take_water(self, depth):
        """Take depth (m per fine cell, at most that cell's share of its leaf's water) off the
        grid (run-on soaks in): each leaf loses its fine cells' volume spread back over its area,
        its discharges in proportion so the velocity stays (as the uniform FV1's take_water
        scales hu, hv by the depth it keeps). Returns what each fine cell gave up, scaled so the
        leaves' own float difference adds up (the mass check stays exact). runon_capacity caps
        each fine take at its own depth, so a leaf's take never exceeds its water and h stays
        >= 0."""
        nc = self.mesh.nc
        dep = np.where(self._own_ok, np.maximum(np.asarray(depth, np.float64), 0.0), 0.0)
        want = np.bincount(self._own, weights=dep[self._own_ok], minlength=nc)
        h = self.a["h"]
        old = np.array(h[:nc], np.float64)
        new = np.maximum(old - want / np.maximum(self._cnt, 1.0), 0.0).astype(h.dtype)
        h[:nc] = new
        keep = np.where(old > 0.0, new.astype(np.float64) / np.where(old > 0.0, old, 1.0), 0.0)
        for name in ("hu", "hv"):
            q = np.array(self.a[name][:nc], np.float64)
            self.a[name][:nc] = (q * keep).astype(self.a[name].dtype)
        got = (old - new.astype(np.float64)) * self._cnt
        scale = np.divide(got, want, out=np.zeros(nc), where=want > 0.0)
        return dep * self.mesh.to_fine(scale)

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

    def culvert_cuts(self):
        """culvert.cuts: [(m3 asked for, m3 cut)] per culvert, on cells links share"""
        return cv.cuts(self.a["src"], self.c_state, self.c_block, len(self.culverts))

    def batch(self, t, t_event, nsteps, clip, land=False):
        st = self.a["st"]
        p = self.p
        nsteps = mfe.set_batch(p, self.d.dt0, t, t_event, nsteps, clip, land)
        wm = st[S_WMAX]
        st[:] = 0
        st[S_WMAX] = wm
        _setf(st, S_MINDT, 1e30)
        if self.chunked:
            if self.k_left <= 0:
                self.redraw()
            nsteps = min(nsteps, self.k_left)
        self.b.run_batch(p, nsteps, 0)
        if self.chunked:
            self.k_left -= int(st[S_STEPS])
        return {"t_local": _f(st, S_T), "dt": _f(st, S_LASTDT), "steps": int(st[S_STEPS]),
                "min_dt": _f(st, S_MINDT), "vin": _f(st, S_VIN), "vout": _f(st, S_VOUT),
                "clip": int(st[S_CLIP]) * MF_FIX, "qin": _f(st, S_QIN),
                "qout": mfe.booked_out(st, p.rain),
                "vrain": _f(st, S_RAIND) * self.rain_area, "raind": _f(st, S_RAIND)}


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", levels=None,
            tile=None, precision=None):
    """Run a .par file with the quadtree FV1. backend: 'auto' (Metal on a Mac, else the CPU
    build), 'metal', 'opencl' or 'cpu'. levels / tile: a tile level map in place of the deck's
    (tests). precision: 'single' (the default) or 'double' (precision.py)."""
    def say(msg):
        if log:
            log(msg)

    deck = Deck(par_path)
    why = atc.refuse(deck.par, "quadtree FV1")
    if why:
        raise mfe.EngineError(why)
    deck.boann_par_path = os.path.abspath(par_path)
    bl.enforce_si(deck.par, os.path.dirname(deck.boann_par_path))   # SI gate: not CLI-only (L1)
    rough.refuse(deck, "Boann quadtree FV1 (fvq)")
    rough.refuse_visc(deck.par, "Boann quadtree FV1 (fvq)")
    if "qt_levels" in deck.par and deck.par["qt_levels"] is not True:
        deck.qt_levels_path = os.path.join(os.path.dirname(os.path.abspath(par_path)),
                                           str(deck.par["qt_levels"]))
    refuse(deck)
    mfe.refuse_restart(deck, "quadtree FV1", "fvq", say)
    try:
        bk = be.make_backend(backend, spec=be.FVQ_SPEC, log=say,
                             prec=pr.wanted(precision, deck.par))
    except (be.BackendError, ValueError) as e:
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
    blocks = qtbuild.write_block_map(qtbuild.blockmap_stem(d, say), eng.levels, d, eng.tile,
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
    tally = mfe.Tally()
    next_snap = 0.0 if 0.0 < saveint <= sim else None
    vol0 = eng.volume()
    vin = vout = clip = vrain = 0.0
    qin = qout = 0.0
    batches = 0
    t_start = time.time()
    last_prog = t_start
    br = getattr(d, "breach", None)
    bview = _BreachView(eng, br) if br is not None else None
    if br is not None:
        br.open_pool(root, bview)
    lo = getattr(d, "losses", None)
    loss_tot = {"rain_gross": 0.0, "loss": 0.0, "t_next": 0.0, "melt": 0.0, "ret": 0.0,
                "runon": 0.0}
    if lo is not None:
        say("losses: {} (factors every {:g} s, each coarse cell the mean of its fine cells'{}{})"
            .format(lo.method, lo.lossint, "; frozen " + lo.frozen if lo.frozen else "",
                    "; snowmelt" if lo.melt is not None else "")
            + ("; return flow" if lo.returns else ""))

    def loss_end():
        """The loss interval just ended: run-on soaks in, return flow comes back, the dry soil
        recovers. Run-on works each fine cell at its own standing depth and soil (eng.h_fine
        pours the leaf's level over its fine beds), then takes the volume back off the one leaf
        level, as the uniform FV1 does per cell (engine_fv.loss_end)."""
        if not lo.t1 > lo.t0:
            return
        lo.ran_to(t)
        if lo.runon:
            cap = lo.runon_capacity(eng.h_fine())
            if cap is not None:
                took = lo.book_runon(eng.take_water(cap)) * dx * dx
                loss_tot["runon"] += took
                loss_tot["loss"] += took
        back = lo.release()
        if back is not None:
            loss_tot["ret"] += lo.book_return(eng.add_water(back)) * dx * dx
        lo.end_interval(eng.h_fine() if lo.wants_depth() else None)

    def write_mass(tt):
        vol = eng.volume()
        verr = vol - (vol0 + vin - vout + loss_tot["ret"]) + loss_tot["runon"]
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
            if br is not None:
                br.catch_up(bview, t)
            t_event = min(sim, next_mass, next_snap if next_snap is not None else sim)
            if br is not None and br.next_u is not None:
                t_event = min(t_event, br.next_u)
            if lo is not None:
                if t >= loss_tot["t_next"] - 1e-6:
                    loss_end()
                    # a new loss interval: each fine cell's share of its rain, a leaf the mean
                    t_next = min(lo.next_time(t), sim)
                    f = lo.plan(t, t_next)
                    if eng.loss:
                        eng.set_rain_factor(f)
                    loss_tot["t_next"] = t_next
                t_event = min(t_event, loss_tot["t_next"])
            t_step = mfe.next_step(eng.steps, t)
            t_event = min(t_event, t_step)
            cut = land = t_step - t_event <= d.dt0      # end on a series' sudden step (engine_fv._run)
            want = int(math.ceil((t_event - t) / max(mean_dt, 1e-3))) + 1
            n = max(1, min(BATCH_STEPS, want))
            tail = land and t_event - t <= mfe.UNRUN        # what the last batch left before it
            out = eng.batch(t, t_event, n, cut, land)
            batches += 1
            if out["steps"]:
                vin += out["vin"] + out["vrain"]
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
                    raise EngineError("Boann (quadtree FV1) made no progress at t = {:.1f} s".format(t))
                t += out["t_local"]
                if (t_event - t) <= 2e-3 and not land:
                    t = max(t, t_event)
            if t >= next_mass - 1e-6:
                write_mass(t)
                if br is not None:
                    br.pool_row(bview, t)
                next_mass += massint
            now = time.time()
            if progress and now - last_prog > 2.0:
                progress(t, sim)
                last_prog = now
        if br is not None:              # 14.13.0: a level trigger's check at sim_time, on the
            br.finish(bview, t)          # water before the last loss step (as the ACC engines)
        if lo is not None:
            loss_end()
        if write_mass.last_t < t - 1e-6:
            write_mass(t)
            if br is not None:
                br.pool_row(bview, t)
        if next_snap is not None and t >= next_snap - 1e-9:
            bl._write_asc("{}-{:04d}.wd".format(root, snap_k), eng.h_fine(), xll, yll, dx)
    finally:
        mass_f.close()
        if dis_f:
            dis_f.close()
        if br is not None:
            br.close_pool()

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
    dv = spread(a["vmax"][nc:2 * nc], 0.0)
    arrival = spread(a["arr"], NODATA)
    arrival = np.where(coarse & (hmax <= d.arr_depth), NODATA, arrival)
    tmax = spread(a["tmax"], NODATA)
    bl._write_asc(root + ".max", np.where(valid, hmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxVc", np.where(valid, vmax, NODATA), xll, yll, dx)
    bl._write_asc(root + ".maxDV", np.where(valid, dv, NODATA), xll, yll, dx)
    bl._write_asc(root + ".inittm", np.where(valid, arrival, NODATA), xll, yll, dx, fmt="%.4f")
    bl._write_asc(root + ".maxtm", np.where(valid & wet, tmax, NODATA), xll, yll, dx,
                  fmt="%.4f")
    # with a breach: the highest water level over the notch's bed periods (fvdeck.TerrainBreach)
    mxe = br.mxe(hmax.ravel()) if br is not None else d.z + hmax
    bl._write_asc(root + ".mxe", np.where(valid & wet, mxe, NODATA), xll, yll, dx)
    if br is not None:
        bl._write_asc(root + ".bed", np.where(valid, br.final_bed(), NODATA), xll, yll, dx,
                      fmt="%.4f")
    vol = eng.volume()
    wall = time.time() - t_start
    stats = {"engine": NAME, "version": VERSION, "backend": bk.kind, "device": bk.device,
             "precision": pr.name(bk.spec.real),
             "scheme": "fvq", "steps": steps, "batches": batches, "sim_time_s": t,
             "wall_s": round(wall, 2), "cells": nx * ny, "leaf_cells": nc,
             # Boann 14.14.1: see engine_fv.py -- post_run must not have to infer this.
             "injected_m3": vin, "outflow_m3": vout, "initial_volume_m3": vol0,
             "final_volume_m3": vol,
             "mass_error_m3": vol - (vol0 + vin - vout + loss_tot["ret"]) + loss_tot["runon"],
             "clipped_m3": clip,
             "rain_m3": vrain,
             "quadtree": dict(m.stats(), block_map=blocks, **eng.mesh_notes),
             "dry_skip": {"on": bool(eng.p.skip), "chunk_steps": eng.skip_k,
                          "redraws": eng.redraws,
                          "mean_active_share": round(eng.active_tiles / max(1, eng.redraws)
                                                     / max(1, eng.nt), 4)}}
    stats.update(tally.stats(d, t, eng.gross_area))
    stats["outflow_rounding_m3"] = mfe.outflow_rounding(d, t, bk.spec.real)
    stats["profile"] = bk.profile() if hasattr(bk, "profile") else None
    if lo is not None:
        bl._write_asc(root + ".infil", np.where(valid, lo.lost, NODATA), xll, yll, dx,
                      fmt="%.4f")
        stats["rain_gross_m3"] = loss_tot["rain_gross"]
        stats["loss_m3"] = loss_tot["loss"]
        if lo.runon:
            stats["runon_m3"] = loss_tot["runon"]
            # Boann 14.14.1: see engine_accq.py.
            stats["runon_subgrid"] = lo.runon_subgrid(m.own, m.nc)
        if lo.returns:
            stats["return_m3"] = loss_tot["ret"]
            stats["soil_store_m3"] = float(lo.stored()[valid].sum()) * dx * dx
        if lo.melt is not None:
            stats["melt_m3"] = loss_tot["melt"]
            if lo.has_swe():
                bl._write_asc(root + ".swe", np.where(valid, lo.swe, NODATA), xll, yll, dx,
                              fmt="%.4f")
        stats["losses"] = lo.summary()
    if br is not None:
        stats["breach"] = br.stats()
    if eng.culverts:
        cv.write_series(root, eng.culverts, culvert_rows)
        stats["culverts"] = cv.summary(eng.culverts, eng.culvert_state(), say,
                                       eng.culvert_cuts())
        stats.update(cv.cut_warnings(stats["culverts"]))       # run.json
    if eng.bridges:
        stats["bridges"] = brg.summary(eng.bridges, d.bridge_settings, say)
    bw = list(getattr(d, "breakline_warnings", None) or [])
    if getattr(d, "crest", None) or bw:
        stats["breaklines"] = brk.summary(getattr(d, "crest", None) or {}, d.z, d.nx, d.dx)
        if eng.notch_faces is not None:
            stats["breaklines"]["breach"] = eng.notch_faces.stats()
            say(eng.notch_faces.line())
        if bw:
            stats["breaklines"]["warnings"] = bw          # outputs.manifest_warnings: run.json
    say("Boann, quadtree FV1 ({}, {}): {} steps, {:.2f} h simulated in {:.1f} min on {:,} cells "
        "({:,} fine); volume error {:.3g} m3 of {:.4g} m3 injected.".format(
            bk.kind, bk.device, steps, t / 3600.0, wall / 60.0, nc, int(valid.sum()),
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
