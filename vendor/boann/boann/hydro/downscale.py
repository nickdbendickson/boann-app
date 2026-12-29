"""Downscale a coarse flood surface onto a fine DEM (Boann 14.2.0).

Clean-room from the published method descriptions, not from any code:
  [B24] Bryant, S., Schumann, G., Apel, H., Kreibich, H. and Merz, B. (2024). Technical note:
        Resample-based downscaling of coarse flood inundation maps ("CostGrow"). HESS 28, 575-588.
  [S14] Schumann, G. J.-P., Neal, J. C., Voisin, N., Andreadis, K. M., Pappenberger, F.,
        Phanthuwongpakdee, N., Hall, A. C. and Bates, P. D. (2014). A first large-scale flood
        inundation forecasting model. Water Resources Research 49, 6248-6257 (its floodplain
        downscaling: extend the coarse level a short way past the wet cells, keep it where it
        stands above the fine ground).

What it does, in [B24]'s order, on the fine grid:
  1. Resample: the coarse water surface (WSE) is interpolated bilinearly between coarse cell
     centres. Only wet coarse cells take part: each fine pixel uses the wet ones among its four
     nearest centres, their weights renormalised, so a dry neighbour never drags the level down to
     its ground (and the level reaches half a coarse cell into a dry neighbour, up to its centre).
  2. Grow ("costgrow" only): pixels left without a level (inside dry coarse cells) take the level
     of the nearest pixel that has one, growing outward one pixel per pass over the 8 neighbours
     (a uniform cost, as [B24]'s neutral cost surface; where two fronts meet a pixel takes the
     higher level). Unlike [B24] the growth stops `grow` coarse cells (default 1) past the wet
     cells' edge (the bilinear level of step 1 covers the first half cell): that
     reaches the "dry-partial" fringe [B24] is after, the fine ground in a dry coarse cell next to
     the flood that stands below the neighbouring level, without running a flat level down a
     whole dry valley ahead of a dam-break front, which [B24]'s steady river floods never meet.
     Neither step gives a level to a pixel outside the coarse grid: the coarse run says nothing of
     the ground there, so it is no data (it is not dry ground either).
  3. High-and-dry: depth = WSE - fine ground; pixels at or above the level are dry.
  4. Isolated pixels: a pixel the coarse model did not wet itself is kept only when it connects
     (8 neighbours, through wet pixels) to one it did. [B24] keeps the largest wet clump instead;
     a dam-break or rain flood can hold several real clumps, so the coarse model's own wet set
     is the seed here. Pixels the coarse model wet stay as they are.

Method "bilinear" (the default) stops after step 3 (with step 4 for pixels the model left dry). Method
"nearest" is each coarse cell's own level over its fine pixels (what NIT's .max already is).

Checked (2026-12-08, against Boann FV1 at the fine cell, CSI at 0.1 ft): bilinear is the default
because growing the fringe helps only where the coarse run under-wets. NIT: Soukup ravine 16 m
cells 0.577 -> 0.598 (costgrow 0.593), 32 m 0.378 -> 0.385; Absaraka 30 / 60 / 90 m 0.728 / 0.683
/ 0.689 -> 0.732 / 0.691 / 0.701 (costgrow 0.721 / 0.681 / 0.677). Plain ACC on block-mean DEMs,
blocky coarse depth -> bilinear: Absaraka 30 m 0.531 -> 0.537, 90 m 0.441 -> 0.465; Soukup 16 m
0.476 -> 0.501, 32 m 0.390 -> 0.428, and depth RMSE 20-30 % lower in every case. Unlimited growth
([B24] as published) wets 2.3x (Soukup) to 31x (Absaraka) the reference area on a dam break.
The coarse run's cell size matters far more than the downscaling.

It adds no physics: the downscaled map does not hold the run's volume (growth adds water at the
fringe, the bilinear surface moves it between cells), and velocity is not downscaled.
Pure NumPy; no SciPy.

Command line (any coarse result on any fine DEM, the grids need not line up):
  boann downscale COARSE.asc FINE_DEM.asc OUT_DEPTH.asc [--coarse-dem DEM.asc] [--method bilinear]
COARSE.asc is a water-surface grid (no-data = dry), or a depth grid when --coarse-dem gives the
coarse ground it stands on. Pixels of the fine DEM outside the coarse grid are written as no data.
"""
import argparse
import os
import sys
import time

import numpy as np

METHODS = ("costgrow", "bilinear", "nearest")
DEFAULT_GROW = 1.0          # coarse cells
H_DRY = 1e-3                # m: shallower is dry (the engines' wet/dry depth)
MAX_CONNECT_PASSES = 100000


def _shift_max(a, out):
    """out = max over the 8 neighbours of a (NaN-free arrays, -inf for none)."""
    out.fill(-np.inf)
    ny, nx = a.shape
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if dj == 0 and di == 0:
                continue
            ys, yd = (slice(0, ny - dj), slice(dj, ny)) if dj >= 0 else (slice(-dj, ny), slice(0, ny + dj))
            xs, xd = (slice(0, nx - di), slice(di, nx)) if di >= 0 else (slice(-di, nx), slice(0, nx + di))
            np.maximum(out[yd, xd], a[ys, xs], out=out[yd, xd])
    return out


def _dilate(m, out):
    """out = m or any of its 8 neighbours (bool)."""
    out[...] = m
    ny, nx = m.shape
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    out[1:, 1:] |= m[:-1, :-1]
    out[1:, :-1] |= m[:-1, 1:]
    out[:-1, 1:] |= m[1:, :-1]
    out[:-1, :-1] |= m[1:, 1:]
    return out


def cells_under(shape_c, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf):
    """(row, column) of the coarse cell under each fine row and column (by the pixel's centre), and
    whether the coarse grid has that row and column: (j, i, row inside, column inside)."""
    i = np.floor((xll_f + (np.arange(shape_f[1]) + 0.5) * dxf - xll_c) / dxc).astype(np.int64)
    j = np.floor((ytop_c - (ytop_f - (np.arange(shape_f[0]) + 0.5) * dxf)) / dxc).astype(np.int64)
    return j, i, (j >= 0) & (j < shape_c[0]), (i >= 0) & (i < shape_c[1])


def bilinear(wse_c, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf, rows=512):
    """Step 1: the wet coarse levels (NaN = dry) interpolated to the centre of each fine pixel.
    Returns the fine level, NaN where none of the four nearest coarse centres is wet and where
    the pixel lies off the coarse grid (16.1.6: the edge cell's level ran on over all the fine
    ground past the coarse grid's edge)."""
    w = np.asarray(wse_c, np.float64)
    nyc, nxc = w.shape
    nyf, nxf = shape_f
    _j, _i, okj, oki = cells_under(w.shape, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf)
    wet = np.isfinite(w)
    w0 = np.where(wet, w, 0.0)
    fw = wet.astype(np.float64)
    # fine centre in coarse-centre index space
    u = (xll_f + (np.arange(nxf) + 0.5) * dxf - xll_c) / dxc - 0.5
    i0 = np.clip(np.floor(u).astype(np.int64), 0, max(nxc - 2, 0))
    i1 = np.minimum(i0 + 1, nxc - 1)
    a = np.clip(u - i0, 0.0, 1.0) if nxc > 1 else np.zeros(nxf)
    out = np.full((nyf, nxf), np.nan)
    for r0 in range(0, nyf, rows):
        r1 = min(nyf, r0 + rows)
        v = (ytop_c - (ytop_f - (np.arange(r0, r1) + 0.5) * dxf)) / dxc - 0.5
        j0 = np.clip(np.floor(v).astype(np.int64), 0, max(nyc - 2, 0))
        j1 = np.minimum(j0 + 1, nyc - 1)
        b = (np.clip(v - j0, 0.0, 1.0) if nyc > 1 else np.zeros(r1 - r0))[:, None]
        num = np.zeros((r1 - r0, nxf))
        den = np.zeros((r1 - r0, nxf))
        for jj, wy in ((j0, 1.0 - b), (j1, b)):
            for ii, wx in ((i0, 1.0 - a), (i1, a)):
                k = wy * wx[None, :] * fw[jj[:, None], ii[None, :]]
                num += k * w0[jj[:, None], ii[None, :]]
                den += k
        # a pixel in a wet coarse cell always has weight on its own centre (>= 1/4)
        good = (den > 1e-12) & okj[r0:r1, None] & oki[None, :]
        out[r0:r1] = np.where(good, num / np.where(good, den, 1.0), np.nan)
    _j, _i, okj, oki = cells_under(w.shape, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf)
    out[~okj, :] = np.nan
    out[:, ~oki] = np.nan
    return out


def nearest(wse_c, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf):
    """Each fine pixel takes its own coarse cell's level (NaN = dry)."""
    w = np.asarray(wse_c, np.float64)
    nyc, nxc = w.shape
    j, i, okj, oki = cells_under(w.shape, xll_c, ytop_c, dxc, shape_f, xll_f, ytop_f, dxf)
    out = w[np.clip(j, 0, nyc - 1)[:, None], np.clip(i, 0, nxc - 1)[None, :]]
    return np.where(okj[:, None] & oki[None, :], out, np.nan)


def grow(wse_f, passes):
    """Step 2: NaN pixels take the highest level among their 8 neighbours, `passes` times."""
    w = np.where(np.isfinite(wse_f), wse_f, -np.inf)
    nb = np.empty_like(w)
    for _ in range(int(passes)):
        empty = ~np.isfinite(w)
        if not empty.any():
            break
        _shift_max(w, nb)
        took = empty & np.isfinite(nb)
        if not took.any():
            break
        w[took] = nb[took]
    return np.where(np.isfinite(w), w, np.nan)


def connected(cand, seed, max_passes=MAX_CONNECT_PASSES):
    """Step 4: the pixels of cand that reach seed through cand (8 neighbours). Works inside the
    bounding box of cand so a thin fringe costs little."""
    keep = seed & cand
    extra = cand & ~keep
    if not extra.any() or not keep.any():
        return keep
    rows = np.flatnonzero(extra.any(axis=1))
    cols = np.flatnonzero(extra.any(axis=0))
    y0, y1 = max(rows[0] - 1, 0), min(rows[-1] + 2, cand.shape[0])
    x0, x1 = max(cols[0] - 1, 0), min(cols[-1] + 2, cand.shape[1])
    c = cand[y0:y1, x0:x1]
    k = keep[y0:y1, x0:x1].copy()
    d = np.empty_like(k)
    for _ in range(max_passes):
        _dilate(k, d)
        d &= c
        if np.array_equal(d, k):
            break
        k, d = d, k
    keep[y0:y1, x0:x1] = k
    return keep


def downscale(wse_c, dem_f, *, xll_c, ytop_c, dxc, xll_f, ytop_f, dxf, method="bilinear",
              grow_cells=DEFAULT_GROW, native_wet=None, h_dry=H_DRY, valid=None):
    """Fine depth and level from a coarse water surface. Returns (depth, wse, info).

    wse_c       (nyc, nxc) coarse water surface, NaN where dry
    dem_f       (nyf, nxf) fine ground (NaN outside the domain)
    method      bilinear (default), costgrow or nearest
    grow_cells  how far costgrow grows past the wet cells, in coarse cells
    native_wet  (nyf, nxf) bool, the pixels the coarse model wet itself (step 4's seeds); by
                default the nearest-cell map's wet pixels
    Depth is 0 where dry and outside the coarse grid (cells_under tells the two apart); wse NaN
    in both."""
    if method not in METHODS:
        raise ValueError("downscale method must be one of {} (got {!r})".format(METHODS, method))
    t0 = time.perf_counter()
    z = np.asarray(dem_f, np.float64)
    ok = np.isfinite(z) if valid is None else (np.asarray(valid, bool) & np.isfinite(z))
    geo = (xll_c, ytop_c, dxc, z.shape, xll_f, ytop_f, dxf)
    wn = nearest(wse_c, *geo)
    if native_wet is None:
        native_wet = ok & np.isfinite(wn) & (wn - z > h_dry)
    if method == "nearest":
        w = wn
    else:
        w = bilinear(wse_c, *geo)
        if method == "costgrow" and grow_cells > 0:
            # measured from the wet cell's edge; the bilinear level already reaches half a cell
            w = grow(w, int(np.ceil(max(grow_cells - 0.5, 0.0) * dxc / dxf - 1e-9)))
            _j, _i, okj, oki = cells_under(np.shape(wse_c), *geo)
            w = np.where(okj[:, None] & oki[None, :], w, np.nan)    # no growth past the edge
    with np.errstate(invalid="ignore"):
        h = np.where(ok & np.isfinite(w), w - z, 0.0)
    cand = h > h_dry
    if method != "nearest":
        cand = connected(cand, native_wet) | (cand & native_wet)
    depth = np.where(cand, h, 0.0)
    a = dxf * dxf
    info = {"method": method, "grow_cells": float(grow_cells) if method == "costgrow" else 0.0,
            "wet_px": int(cand.sum()), "native_wet_px": int(native_wet.sum()),
            "wet_area_m2": float(cand.sum() * a), "native_wet_area_m2": float(native_wet.sum() * a),
            "volume_m3": float(depth.sum() * a),
            "native_volume_m3": float(np.where(native_wet, np.where(np.isfinite(wn), wn - z, 0), 0)
                                      .clip(0).sum() * a),
            "seconds": round(time.perf_counter() - t0, 3)}
    return depth, np.where(cand, w, np.nan), info


# --- command line ---------------------------------------------------------------------------

def _read(path, what):
    from . import deckio as dio
    a, xll, yll, dx, nod = dio._load(what, dio._read_asc, path)
    a = np.asarray(a, np.float64)
    a = np.where(np.isfinite(a) & ~np.isclose(a, nod, atol=1e-4), a, np.nan)
    return a, xll, yll + a.shape[0] * dx, dx


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="boann downscale",
        description="Lay a coarse flood surface over a fine DEM and write the fine depth "
                    "(Bryant et al. 2024 CostGrow; see hydro/downscale.py). ESRI ASCII grids.")
    ap.add_argument("coarse", help="coarse water surface (no-data = dry), or coarse depth with "
                                   "--coarse-dem")
    ap.add_argument("dem", help="the fine DEM")
    ap.add_argument("out", help="the fine depth grid to write")
    ap.add_argument("--coarse-dem", help="the coarse ground: makes COARSE a depth grid")
    ap.add_argument("--method", default="bilinear", choices=METHODS,
                    help="bilinear (default), costgrow (also wets the low fringe past the wet cells) or nearest")
    ap.add_argument("--grow", type=float, default=DEFAULT_GROW,
                    help="costgrow: how far past the wet cells, in coarse cells (default 1)")
    ap.add_argument("--wse-out", help="also write the fine water surface here")
    ap.add_argument("--h-dry", type=float, default=H_DRY,
                    help="depth below which a pixel is dry, m (default 0.001)")
    ns = ap.parse_args(argv)
    from .deckio import EngineError, _write_asc, NODATA
    try:
        c, xllc, ytopc, dxc = _read(ns.coarse, "coarse grid")
        if ns.coarse_dem:
            zc, *_g = _read(ns.coarse_dem, "coarse DEM")
            if zc.shape != c.shape:
                raise EngineError("the coarse DEM is {} but the coarse grid {}".format(
                    zc.shape, c.shape))
            c = np.where(np.isfinite(c) & (c > ns.h_dry), zc + c, np.nan)
        z, xllf, ytopf, dxf = _read(ns.dem, "fine DEM")
        _j, _i, okj, oki = cells_under(c.shape, xllc, ytopc, dxc, z.shape, xllf, ytopf, dxf)
        under = okj[:, None] & oki[None, :]
        if not under.any():
            raise EngineError(
                "the fine DEM does not lie on the coarse grid: {} spans x {:.10g} to {:.10g}, y "
                "{:.10g} to {:.10g}, and {} x {:.10g} to {:.10g}, y {:.10g} to {:.10g}. Bring both "
                "into one coordinate system".format(
                    ns.dem, xllf, xllf + z.shape[1] * dxf, ytopf - z.shape[0] * dxf, ytopf,
                    ns.coarse, xllc, xllc + c.shape[1] * dxc, ytopc - c.shape[0] * dxc, ytopc))
        depth, wse, info = downscale(c, z, xll_c=xllc, ytop_c=ytopc, dxc=dxc, xll_f=xllf,
                                     ytop_f=ytopf, dxf=dxf, method=ns.method,
                                     grow_cells=ns.grow, h_dry=ns.h_dry)
    except (EngineError, OSError, ValueError) as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 1
    yll = ytopf - z.shape[0] * dxf
    off = np.isfinite(z) & ~under               # ground the coarse run says nothing of
    ok = np.isfinite(z) & under
    _write_asc(ns.out, np.where(ok, depth, NODATA), xllf, yll, dxf)
    if ns.wse_out:
        _write_asc(ns.wse_out, np.where(ok & np.isfinite(wse), wse, NODATA), xllf, yll, dxf)
    print("{}: {} -> {} wet ha ({} from the coarse cells as they stand), {:.4g} m3 on the fine "
          "grid; wrote {}".format(info["method"], os.path.basename(ns.coarse),
                                   round(info["wet_area_m2"] / 1e4, 2),
                                   round(info["native_wet_area_m2"] / 1e4, 2), info["volume_m3"],
                                   ns.out))
    if off.any():
        print("warning: {:,} pixels of the fine DEM ({:.4g} ha) lie outside the coarse grid: no data "
              "in {}".format(int(off.sum()), off.sum() * dxf * dxf / 1e4, ns.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
