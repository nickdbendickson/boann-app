"""Boann quadtree mesh (quadtree design, phase Q2, 2026-12-07): a static block quadtree over the
deck's fine grid, for the quadtree FV1 engine (engine_fvq.py, kernels_fvq.metal).

The fine grid (the DEM's cells) is cut into tiles of TILE x TILE cells. Each tile has one level
k = 0..MAX_LEVEL: its leaf cells are 2^k x 2^k fine cells (k = 0: the fine cells themselves).
Neighbouring tiles (the eight around) differ by at most one level (the 2:1 rule), so a leaf cell
meets at most two cells along each side. A tile is kept at level 0 when it holds a NoData cell,
reaches past the grid's edge, holds a cell of a breakline face or a gauge line; so every coarse
leaf is whole, inside the grid, and every crest and gauge face is a fine face.

A leaf cell's bed is the mean of its fine beds (its storage below a level above every fine bed
is then the fine cells' storage), its Manning n the mean n, its starting depth the mean fine
depth (the volume is the fine volume).

Faces: each leaf side meets one cell of its own size or larger (one face, the side's length) or
two cells of half its size (two faces of half the side). A face against NoData is a wall face, one
against the grid's edge an edge face. Faces are listed once: an interior face by its west / north
cell (L), its east / south cell is R. A face carries the leaf behind L and the leaf ahead of R when
all four cells have one size (the surface reconstruction's bed slopes, as on the uniform grid);
at a level jump the face is Audusse's hydrostatic reconstruction alone. An edge face carries the
leaf one step inward (the FREE edge's surface slope).

Clean-room: Berger & Oliger (1984) and Berger & Colella (1989) for the block structure and
refluxing (here a face list: every face flux is used by both its cells, so mass is conserved to
rounding); Liang, Borthwick & Stelling (2004) and Popinet (2011) for quadtree shallow-water
cells; Audusse et al. (2004) at level jumps. No other model's source was read.

Pure numpy, no GDAL."""
import numpy as np

TILE = 16
MAX_LEVEL = 3                 # leaves of 1, 2, 4 or 8 fine cells a side
NONE = 0xFFFFFFFF
# face kinds (kernels_fvq.metal QT_*)
K_IN, K_WALL_L, K_WALL_R, K_EDGE_L, K_EDGE_R = 0, 1, 2, 3, 4
OWN_NODATA = -1
OWN_OUT = -2
# cell sides in the cell-side lists (kernels_fvq.metal): east, west, south, north
SIDE_E, SIDE_W, SIDE_S, SIDE_N = 0, 1, 2, 3


class MeshError(ValueError):
    pass


def tiles_of(ny, nx, tile=TILE):
    return -(-ny // tile), -(-nx // tile)


def balance(level):
    """level with the 2:1 rule over the eight neighbours: a tile is at most one level coarser
    than any neighbour (tiles only get finer)."""
    lv = np.array(level, np.int64)
    while True:
        p = np.pad(lv, 1, mode="constant", constant_values=1 << 20)
        nb = p[1:-1, 1:-1].copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    nb = np.minimum(nb, p[1 + dr:p.shape[0] - 1 + dr, 1 + dc:p.shape[1] - 1 + dc])
        new = np.minimum(lv, nb + 1)
        if np.array_equal(new, lv):
            return lv
        lv = new


def _pad(a, ny, nx, tile, fill):
    nty, ntx = tiles_of(ny, nx, tile)
    out = np.full((nty * tile, ntx * tile), fill, dtype=a.dtype)
    out[:ny, :nx] = a
    return out


def forced_fine(valid, tile=TILE, cells=()):
    """Tiles that must stay at level 0: a NoData cell, a cell past the grid's edge, or one of
    cells [(row, col)] (breakline faces, gauge lines)."""
    ny, nx = valid.shape
    nty, ntx = tiles_of(ny, nx, tile)
    bad = ~_pad(np.asarray(valid, bool), ny, nx, tile, False)
    f = bad.reshape(nty, tile, ntx, tile).any(axis=(1, 3))
    for r, c in cells:
        if 0 <= r < ny and 0 <= c < nx:
            f[r // tile, c // tile] = True
    return f


def levels_by_relief(z, valid, tol, max_level=MAX_LEVEL, tile=TILE, plane=False):
    """The coarsest level of each tile whose leaf-cell mean beds stand within tol (m) of every
    fine bed under them (the bed the coarse cell keeps); NoData tiles 0.
    plane (Boann 13.7.0, `qt_relief plane`): within tol of the leaf's least-squares plane
    through its fine beds instead of its mean, so an even slope coarsens and a ditch, road or
    bank on it does not (a finite-volume cell keeps its mean bed, the plane's value at its
    centre; the slope between cells of one size is still there, cell to cell)."""
    ny, nx = z.shape
    nty, ntx = tiles_of(ny, nx, tile)
    zp = _pad(np.where(valid, z, 0.0).astype(np.float64), ny, nx, tile, 0.0)
    lv = np.zeros((nty, ntx), np.int64)
    for k in range(1, max_level + 1):
        s = 1 << k
        if s > tile:
            break
        m = tile // s
        b = zp.reshape(nty, m, s, ntx, m, s)
        mean = b.mean(axis=(2, 5), keepdims=True)
        r = b - mean
        if plane:
            u = (np.arange(s) - 0.5 * (s - 1)).astype(np.float64)
            uy = u.reshape(1, 1, s, 1, 1, 1)
            ux = u.reshape(1, 1, 1, 1, 1, s)
            su2 = float((u * u).sum()) * s
            gy = (b * uy).sum(axis=(2, 5), keepdims=True) / su2
            gx = (b * ux).sum(axis=(2, 5), keepdims=True) / su2
            r = r - gy * uy - gx * ux
        dev = np.abs(r).max(axis=(1, 2, 4, 5))
        lv = np.where(dev <= tol, k, lv)
    return lv


class Mesh:
    """The leaf cells, faces and cell-side lists of one quadtree over a ny x nx fine grid.

    Cells (nc): r0, c0 (fine origin), size (fine cells a side), z, n, h0 (float64).
    Faces (nf): fcell (nf, 2) L / R (NONE where not a cell), fnb (nf, 2) the leaf behind L / ahead
      of R (interior, one size) or the inward leaf (edge faces), axis, kind, flen (fine cells),
      fr, fc (fine origin: x face = row of its first fine edge and face column; y face = face
      row and column of its first fine edge), crest (NOCREST where none).
    coff (4 nc + 1), cface: cell i's side s lists cface[coff[4 i + s]:coff[4 i + s + 1]]."""

    NOCREST = -3.0e38

    def __init__(self, z, valid, n, h0, dx, level, tile=TILE, crest=None):
        z = np.asarray(z, np.float64)
        valid = np.asarray(valid, bool)
        self.ny, self.nx = ny, nx = z.shape
        self.dx = float(dx)
        self.tile = tile
        nty, ntx = tiles_of(ny, nx, tile)
        lv = np.asarray(level, np.int64)
        if lv.shape != (nty, ntx):
            raise MeshError("the level map is {} tiles, the grid needs {} x {}".format(
                lv.shape, nty, ntx))
        if lv.min() < 0 or (1 << int(lv.max())) > tile:
            raise MeshError("tile levels run 0..{} for {}-cell tiles".format(
                tile.bit_length() - 1, tile))
        if not np.array_equal(balance(lv), lv):
            raise MeshError("the level map breaks the 2:1 rule (qtmesh.balance it first)")
        if np.any(lv[forced_fine(valid, tile)] != 0):
            raise MeshError("a tile with NoData or past the grid's edge is not at level 0")
        self.level = lv
        # leaves, tile by tile (row-major tiles, row-major leaves inside a tile)
        r0s, c0s, ss, keys = [], [], [], []
        for k in np.unique(lv):
            s = 1 << int(k)
            m = tile // s
            ty, tx = np.nonzero(lv == k)
            lr, lc = np.meshgrid(np.arange(m) * s, np.arange(m) * s, indexing="ij")
            rr = (ty[:, None] * tile + lr.ravel()[None, :]).ravel()
            cc = (tx[:, None] * tile + lc.ravel()[None, :]).ravel()
            key = ((ty * ntx + tx)[:, None] * (tile * tile)
                   + np.arange(m * m)[None, :]).ravel()
            if s == 1:
                keep = (rr < ny) & (cc < nx)
                keep[keep] = valid[rr[keep], cc[keep]]
                rr, cc, key = rr[keep], cc[keep], key[keep]
            r0s.append(rr)
            c0s.append(cc)
            keys.append(key)
            ss.append(np.full(rr.size, s, np.int64))
        order = np.argsort(np.concatenate(keys), kind="stable")
        self.r0 = np.concatenate(r0s).astype(np.int64)[order]
        self.c0 = np.concatenate(c0s).astype(np.int64)[order]
        self.size = np.concatenate(ss)[order]
        nc = self.nc = self.r0.size
        # owner map: the leaf of every fine cell (NoData -1); past the edge is OWN_OUT
        own = np.full((ny, nx), OWN_NODATA, np.int32)
        zs = np.zeros(nc)
        ns = np.zeros(nc)
        hs = np.zeros(nc)
        n = np.asarray(n, np.float64)
        h0 = np.asarray(h0, np.float64)
        idx = np.arange(nc)
        for s in np.unique(self.size):
            sel = self.size == s
            r0, c0, ii = self.r0[sel], self.c0[sel], idx[sel]
            for dr in range(int(s)):
                for dc in range(int(s)):
                    own[r0 + dr, c0 + dc] = ii
                    zs[ii] += z[r0 + dr, c0 + dc]
                    ns[ii] += n[r0 + dr, c0 + dc]
                    hs[ii] += h0[r0 + dr, c0 + dc]
        a = (self.size * self.size).astype(np.float64)
        self.z = zs / a
        self.n = ns / a
        self.h0 = hs / a
        self.own = own
        self._faces(crest or {})
        self._sides()

    # -- faces -----------------------------------------------------------------------------
    def _owner(self, r, c):
        """owners of fine cells (r, c) (arrays), OWN_OUT past the grid's edge."""
        out = np.full(r.shape, OWN_OUT, np.int64)
        inside = (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        out[inside] = self.own[r[inside], c[inside]].astype(np.int64)
        return out

    def _faces(self, crest):
        nc = self.nc
        idx = np.arange(nc)
        s = self.size
        r0, c0 = self.r0, self.c0
        recs = []       # (L, R, axis, kind, len, fr, fc)
        for axis in (0, 1):
            for fwd in (True, False):
                for j in (0, 1):
                    off = np.where(s > 1, j * (s // 2), 0)
                    if j == 1:
                        m = s > 1
                    else:
                        m = np.ones(nc, bool)
                    # sample the neighbour across this side at offset off along it
                    if axis == 0:
                        rr = r0 + off
                        cc = c0 + s if fwd else c0 - 1
                    else:
                        rr = r0 + s if fwd else r0 - 1
                        cc = c0 + off
                    o = self._owner(rr, cc)
                    # the side's two samples (offsets 0 and s / 2) name one neighbour: one face
                    half = np.where(s > 1, s // 2, 0)
                    if axis == 0:
                        oa, ob = self._owner(r0, cc), self._owner(r0 + half, cc)
                    else:
                        oa, ob = self._owner(rr, c0), self._owner(rr, c0 + half)
                    same = (s == 1) | (oa == ob)
                    if j == 1:
                        m &= ~same
                    leaf = o >= 0
                    if not fwd:
                        m &= ~leaf          # interior faces come from the west / north cell
                    ln = np.where(same, s, s // 2)
                    i, oo, ln_, off_ = idx[m], o[m], ln[m], off[m]
                    if fwd:
                        kind = np.where(oo >= 0, K_IN, np.where(oo == OWN_NODATA, K_WALL_L,
                                                                 K_EDGE_L))
                        L, R = i, np.where(oo >= 0, oo, -1)
                    else:
                        kind = np.where(oo == OWN_NODATA, K_WALL_R, K_EDGE_R)
                        L, R = np.full(i.size, -1), i
                    if axis == 0:
                        fr = r0[m] + off_
                        fc = c0[m] + s[m] if fwd else c0[m]
                    else:
                        fr = r0[m] + s[m] if fwd else r0[m]
                        fc = c0[m] + off_
                    recs.append(np.stack([L, R, np.full(i.size, axis), kind, ln_, fr, fc], 1))
        f = np.concatenate(recs, 0) if recs else np.zeros((0, 7), np.int64)
        # a stable order: axis, then face row / column
        order = np.lexsort((f[:, 6], f[:, 5], f[:, 2]))
        f = f[order]
        self.nf = f.shape[0]
        L, R = f[:, 0], f[:, 1]
        self.axis = f[:, 2]
        self.kind = f[:, 3]
        self.flen = f[:, 4]
        self.fr, self.fc = f[:, 5], f[:, 6]
        fcell = np.full((self.nf, 2), NONE, np.int64)
        fcell[L >= 0, 0] = L[L >= 0]
        fcell[R >= 0, 1] = R[R >= 0]
        self.fcell = fcell
        # neighbours behind L / ahead of R (interior faces of one size), the inward leaf (edges)
        fnb = np.full((self.nf, 2), NONE, np.int64)
        inn = self.kind == K_IN
        Li, Ri = L[inn], R[inn]
        ax = self.axis[inn]
        one = s[Li] == s[Ri]
        back = np.where(ax == 0, self._owner(r0[Li], c0[Li] - s[Li]),
                        self._owner(r0[Li] - s[Li], c0[Li]))
        ahead = np.where(ax == 0, self._owner(r0[Ri], c0[Ri] + s[Ri]),
                         self._owner(r0[Ri] + s[Ri], c0[Ri]))
        okb = one & (back >= 0)
        okb[okb] = s[back[okb]] == s[Li[okb]]
        oka = one & (ahead >= 0)
        oka[oka] = s[ahead[oka]] == s[Ri[oka]]
        rows = np.flatnonzero(inn)
        fnb[rows[okb], 0] = back[okb]
        fnb[rows[oka], 1] = ahead[oka]
        # edge faces: the leaf one step inward from the edge cell
        for kd, col, sgn in ((K_EDGE_L, 0, -1), (K_EDGE_R, 1, +1)):
            rows = np.flatnonzero(self.kind == kd)
            if not rows.size:
                continue
            ci = fcell[rows, col]
            ax = self.axis[rows]
            if sgn < 0:     # cell on the west / north of an east / south edge: look west / north
                o = np.where(ax == 0, self._owner(r0[ci], c0[ci] - 1),
                             self._owner(r0[ci] - 1, c0[ci]))
            else:
                o = np.where(ax == 0, self._owner(r0[ci], c0[ci] + s[ci]),
                             self._owner(r0[ci] + s[ci], c0[ci]))
            good = o >= 0
            fnb[rows[good], col] = o[good]
        self.fnb = fnb
        # breakline crests: fine faces only (their tiles are level 0)
        cr = np.full(self.nf, self.NOCREST)
        if crest:
            if getattr(crest, "weir_c", None):
                raise MeshError("a breakline has its own weir coefficient (weir_c, or the deck's "
                                "breakline_weir_c), which the quadtree does not carry yet: take it "
                                "out, or use the ACC, FV1, FV2, DG2 or sub-grid FV engine")
            fk, fine = self._fine_keys()
            for kk, zc in crest.items():
                want = int(kk[1]) * 2 + int(kk[0])
                j = int(np.searchsorted(fk, want))
                if j >= fk.size or fk[j] != want:
                    raise MeshError("breakline face {} is not a fine interior face of the "
                                    "quadtree (its tiles must be level 0)".format(kk))
                cr[fine[j]] = float(zc)
        self.crest = cr

    def _fine_keys(self):
        """(keys, faces): 2 f + axis of every fine interior face on the uniform grid, ascending,
        and its number here."""
        fine = np.flatnonzero((self.kind == K_IN) & (self.flen == 1))
        fk = np.where(self.axis[fine] == 0, self.fr[fine] * (self.nx + 1) + self.fc[fine],
                      self.fr[fine] * self.nx + self.fc[fine]) * 2 + self.axis[fine]
        order = np.argsort(fk)
        return fk[order], fine[order]

    def fine_faces(self, keys):
        """The faces of keys (2 f + axis), each a crest face, so a fine interior one."""
        fk, fine = self._fine_keys()
        return fine[np.searchsorted(fk, keys)]

    def _sides(self):
        """CSR lists of each cell's faces by side (E, W, S, N)."""
        L, R = self.fcell[:, 0], self.fcell[:, 1]
        k = np.arange(self.nf)
        ent_c, ent_s, ent_f = [], [], []
        hasL = L != NONE
        hasR = R != NONE
        ent_c += [L[hasL], R[hasR]]
        ent_s += [np.where(self.axis[hasL] == 0, SIDE_E, SIDE_S),
                  np.where(self.axis[hasR] == 0, SIDE_W, SIDE_N)]
        ent_f += [k[hasL], k[hasR]]
        c = np.concatenate(ent_c)
        sd = np.concatenate(ent_s)
        fk = np.concatenate(ent_f)
        key = c * 4 + sd
        order = np.lexsort((fk, key))
        self.cface = fk[order]
        counts = np.bincount(key, minlength=4 * self.nc)
        if np.any(counts == 0):
            raise MeshError("a leaf cell has a side without a face (mesh bug)")
        self.coff = np.concatenate([[0], np.cumsum(counts)])

    # -- fine-grid views ----------------------------------------------------------------------
    def to_fine(self, v, fill=0.0):
        """a per-leaf value spread over the fine grid (fill on NoData)."""
        v = np.asarray(v)
        out = np.full((self.ny, self.nx), fill, dtype=np.result_type(v.dtype, np.float64))
        m = self.own >= 0
        out[m] = v[self.own[m]]
        return out

    def depth_fine(self, h, zleaf, zfine, dry):
        """fine depths from leaf depths: a fine-level leaf keeps its own depth; a wet coarse leaf
        (h > dry) holds one level over its fine beds that keeps its volume: z_leaf + h where that
        clears every fine bed under it (z_leaf is their mean, so the fine depths sum to n h), else
        the lower level eta with sum max(0, eta - z_fine) = n h (the leaf's water poured into its
        own fine ground, the lowest cells first). A dry coarse leaf writes 0."""
        h = np.asarray(h, np.float64)
        hf = self.to_fine(h)
        m = self.own >= 0
        own = np.where(m, self.own, 0)
        coarse = m & (self.size[own] > 1)
        if not coarse.any():
            return hf
        zleaf = np.asarray(zleaf, np.float64)
        zfine = np.asarray(zfine, np.float64)
        eta_leaf = zleaf + h
        wetleaf = (self.size > 1) & (h > dry)
        if wetleaf.any():
            # leaves whose level dips under one of their fine beds
            zmax = np.full(self.nc, -np.inf)
            np.maximum.at(zmax, self.own[coarse], zfine[coarse])
            low = np.flatnonzero(wetleaf & (eta_leaf < zmax))
            if low.size:
                eta_leaf = eta_leaf.copy()
                eta_leaf[low] = self._pour(low, h[low], zfine)
        eta = self.to_fine(eta_leaf)
        wet = coarse & wetleaf[own]
        return np.where(coarse, np.where(wet, np.maximum(eta - zfine, 0.0), 0.0), hf)

    def _pour(self, leaves, h, zfine):
        """for each coarse leaf: the level eta over its fine beds z (sorted z_1 <= ... <= z_n)
        with sum max(0, eta - z_i) = n h, i.e. the first j with (n h + z_1 + .. + z_j) / j <= z_j+1"""
        out = np.empty(leaves.size)
        flat = self.own.ravel()
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat[flat >= 0], minlength=self.nc)
        start = np.concatenate([[0], np.cumsum(counts)])[:-1] + int((flat < 0).sum())
        zf = zfine.ravel()[order]
        sizes = self.size[leaves]
        for s in np.unique(sizes):
            k = np.flatnonzero(sizes == s)
            n = int(s) * int(s)
            idx = start[leaves[k]][:, None] + np.arange(n)[None, :]
            z = np.sort(zf[idx], axis=1)
            v = (h[k] * n)[:, None]
            j = np.arange(1, n + 1)[None, :]
            eta = (v + np.cumsum(z, axis=1)) / j
            nxt = np.concatenate([z[:, 1:], np.full((z.shape[0], 1), np.inf)], axis=1)
            first = np.argmax(eta <= nxt, axis=1)
            out[k] = eta[np.arange(k.size), first]
        return out

    def stats(self):
        lv, cnt = np.unique(self.size, return_counts=True)
        fine_cells = int((self.own >= 0).sum())
        return {"tile": self.tile, "leaf_cells": int(self.nc), "faces": int(self.nf),
                "fine_cells": fine_cells,
                "cells_by_size": {int(a): int(b) for a, b in zip(lv, cnt)},
                "reduction": round(fine_cells / max(self.nc, 1), 3)}


def gauge_faces(mesh, gauges, xll, yll):
    """[(sign, [(face, fine cells of overlap)])] of the deck's gauge lines (deckio gauges:
    (x, y, direction, width)) on the mesh's faces, as engine_fv.gauge_sections reads them on the
    grid: a section cell beyond the grid's far edge is dropped, not folded onto the last in-grid
    cell (Boann audit #41: the repeated cell used to raise a face's overlap count n past its
    length, overstating the gauge's discharge)."""
    dx, ny, nx = mesh.dx, mesh.ny, mesh.nx
    ytop = yll + ny * dx
    out = []
    for gx, gy, dd, w in gauges:
        k = max(1, int(round(w / dx)))
        c = int(np.floor((gx - xll) / dx))
        r = int(np.floor((ytop - gy) / dx))
        if dd in ("E", "W"):
            axis, line, lo = 0, int(np.clip(c, 0, nx)), np.arange(r, r + k)
            lo = lo[(lo >= 0) & (lo < ny)]
            sign = 1.0 if dd == "E" else -1.0
            sel = np.flatnonzero((mesh.axis == 0) & (mesh.fc == line))
            pos = mesh.fr
        else:
            axis, line, lo = 1, int(np.clip(r, 0, ny)), np.arange(c, c + k)
            lo = lo[(lo >= 0) & (lo < nx)]
            sign = -1.0 if dd == "N" else 1.0
            sel = np.flatnonzero((mesh.axis == 1) & (mesh.fr == line))
            pos = mesh.fc
        hits = []
        for f in sel:
            a, b = int(pos[f]), int(pos[f] + mesh.flen[f])
            n = int(((lo >= a) & (lo < b)).sum())
            if n:
                hits.append((int(f), n))
        out.append((sign, hits))
    return out


def gauge_cells(gauges, ny, nx, dx, xll, yll):
    """[(row, col)] on both sides of every gauge line (their tiles are kept at level 0)."""
    ytop = yll + ny * dx
    cells = []
    for gx, gy, dd, w in gauges:
        k = max(1, int(round(w / dx)))
        c = int(np.floor((gx - xll) / dx))
        r = int(np.floor((ytop - gy) / dx))
        for j in range(k):
            if dd in ("E", "W"):
                cells += [(r + j, c - 1), (r + j, c)]
            else:
                cells += [(r - 1, c + j), (r, c + j)]
    return cells


def crest_cells(crest, nx):
    """[(row, col)] of both cells of every breakline face."""
    out = []
    for ax, f in crest:
        if ax == 0:
            r, c = divmod(int(f), nx + 1)
            out += [(r, c - 1), (r, c)]
        else:
            r, c = divmod(int(f), nx)
            out += [(r - 1, c), (r, c)]
    return out


def auto_levels(z, valid, tol, max_level=MAX_LEVEL, tile=TILE, cells=()):
    """levels_by_relief, then the forced level-0 tiles, then the 2:1 rule."""
    lv = levels_by_relief(z, valid, tol, max_level, tile)
    lv[forced_fine(valid, tile, cells)] = 0
    return balance(lv)
