"""Crest burn: keep road and rail embankments in a coarse model grid (Boann 10.10.0).

A model cell of 4 m or more holds the AVERAGE ground of the 1 m lidar inside it. A road
embankment is 8-15 m wide at its toe and 1-2 m high, so the averaged cell stands well below the
real crest, and on a flat plain the flood sheets over a road that the real ground holds it
behind. The crest burn raises each model cell that a road or rail line crosses to the HIGHEST
elevation of a fine (2 m or finer) DEM inside that cell. It never lowers a cell, and leaves
alone:

  * cells near a known bridge: a bare-earth DEM has no deck, so the cell's maximum is the
    abutment and would close the opening (`points`, each with its own extra radius);
  * cells near a flow path that a road crosses on a bridge or culvert the DEM cannot show
    (`paths`); burning those would dam the channel;
  * raises larger than MAX_RAISE_M: an overpass approach or a line drawn on the wrong road puts
    a hill top in the cell, not an embankment.

Arrays:

    from DamSafety_Core.boann.grid import crest
    mask = crest.line_cells(z.shape, x0, y0, dx, lines)              # cells the lines cross
    keep = crest.guard_cells(z.shape, x0, y0, dx, paths, points)     # cells left alone
    z2, stats = crest.burn(z, fine_max, mask, keep)                  # the raise itself

Files (GDAL):

    info = crest.burn_file("dem.tif", "dem_crest.tif", lines, "lidar_1m.vrt")

The fine DEM's per-cell maximum comes from GDAL's "max" resampling at full resolution
(`fine_max`), so a whole 1 m domain is never held in memory. `boann prep crest` is the command.
This module only changes ground; it never runs a flood and the engines never call it.
"""
import json
import math

import numpy as np

from . import gdalsafe as GS

MIN_CELL_M = 4.0           # finer model cells are not burned (they already hold the crest)
FINE_MAX_PX_M = 2.0        # a DEM this fine or finer can serve as the crest source
MAX_RAISE_M = 5.0          # a larger raise is a hill or a mis-drawn line, not an embankment
PATH_GUARD_CELLS = 1.5     # flow-path cells kept open: this many model cells either side
BRIDGE_GUARD_CELLS = 1.5   # around a bridge point (plus its own radius)
NODATA = -9999.0


def densify(line, spacing):
    """Points along a polyline every `spacing` (ends included)."""
    line = np.asarray(line, dtype=float)
    if len(line) < 2:
        return line.copy()
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / spacing)) + 1)
    ss = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(ss, s, line[:, 0]), np.interp(ss, s, line[:, 1])])


def line_cells(shape, x0, y0, dx, lines):
    """Boolean mask of the cells of a north-up grid (top-left x0 / y0, cell dx) that any of
    `lines` (polylines of (x, y), same CRS) passes through. Lines are walked at dx / 4."""
    ny, nx = shape
    mask = np.zeros((ny, nx), dtype=bool)
    step = dx / 4.0
    xmax, ymin = x0 + nx * dx, y0 - ny * dx
    for ln in lines or []:
        a = np.asarray(ln, dtype=float)
        if a.ndim != 2 or len(a) < 2:
            continue
        if (a[:, 0].max() < x0 or a[:, 0].min() > xmax or a[:, 1].max() < ymin
                or a[:, 1].min() > y0):
            continue
        p = densify(a, step)
        c = np.floor((p[:, 0] - x0) / dx).astype(int)
        r = np.floor((y0 - p[:, 1]) / dx).astype(int)
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        mask[r[ok], c[ok]] = True
    return mask


def guard_cells(shape, x0, y0, dx, paths=(), points=()):
    """Cells to leave alone: within PATH_GUARD_CELLS of any polyline in `paths`, and within
    BRIDGE_GUARD_CELLS (+ the point's own radius) of each (x, y, radius) in `points`."""
    ny, nx = shape
    keep = np.zeros((ny, nx), dtype=bool)
    xc = x0 + (np.arange(nx) + 0.5) * dx
    yc = y0 - (np.arange(ny) + 0.5) * dx

    def disk(x, y, rad):
        c0 = max(0, int(math.floor((x - rad - x0) / dx)))
        c1 = min(nx, int(math.ceil((x + rad - x0) / dx)) + 1)
        r0 = max(0, int(math.floor((y0 - y - rad) / dx)))
        r1 = min(ny, int(math.ceil((y0 - y + rad) / dx)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        X, Y = np.meshgrid(xc[c0:c1], yc[r0:r1])
        keep[r0:r1, c0:c1] |= np.hypot(X - x, Y - y) <= rad

    rad_p = PATH_GUARD_CELLS * dx
    for pth in paths or ():
        a = np.asarray(pth, dtype=float)
        if a.ndim != 2 or not len(a):
            continue
        pts = densify(a, dx / 2.0) if len(a) > 1 else a
        for x, y in pts:
            disk(float(x), float(y), rad_p)
    for x, y, extra in points or ():
        disk(float(x), float(y), BRIDGE_GUARD_CELLS * dx + float(extra or 0.0))
    return keep


def burn(base, fine_max, lines_mask, keep=None, max_raise_m=MAX_RAISE_M):
    """Pure: base (model-cell elevations, m) raised to fine_max (the fine DEM's per-cell
    maximum, m) where lines_mask and not keep, the fine value is finite and above the base,
    and the raise is at most max_raise_m. Returns (new array, stats dict)."""
    base = np.asarray(base, dtype=float)
    fm = np.asarray(fine_max, dtype=float)
    cand = lines_mask & np.isfinite(base) & np.isfinite(fm)
    if keep is not None:
        cand &= ~keep
    rise = np.where(cand, fm - base, 0.0)
    too_big = cand & (rise > max_raise_m)
    up = cand & (rise > 0.0) & ~too_big
    out = base.copy()
    out[up] = fm[up]
    stats = {"line_cells": int(lines_mask.sum()), "kept_open": int((lines_mask & keep).sum())
             if keep is not None else 0,
             "raised": int(up.sum()), "skipped_over_max": int(too_big.sum()),
             "mean_raise_m": float(rise[up].mean()) if up.any() else 0.0,
             "max_raise_m": float(rise[up].max()) if up.any() else 0.0}
    return out, stats


# ------------------------------------------------------------------------------ files --
def _gdal():
    # never gdal.UseExceptions(): it switches GDAL for the whole process, and in QGIS that is
    # QGIS and every plugin (this package loads there with the Runner, core/metalterrain). Opens,
    # bands and closes go through gdalsafe.py and the other GDAL / OSR calls that can fail through
    # GS.call, which raise RuntimeError naming the file in both modes (Boann 14.1.0)
    from osgeo import gdal, osr
    return gdal, osr


def _srs(osr, wkt, path):
    """osr.SpatialReference of the raster `path`'s `wkt`, or RuntimeError (both modes)."""
    srs = osr.SpatialReference()
    GS.call("reading the coordinate system of {}".format(path), srs.ImportFromWkt, wkt)
    return srs


def _warp_options(gdal, **kw):
    """WarpOptions that read the full-resolution fine cells, never the source's overviews (a
    VRT of cloud tiles exposes their overviews, and GDAL would otherwise read an 8 m level for
    a 10 m target: the "maximum" would then be of pre-averaged ground)."""
    try:
        return gdal.WarpOptions(overviewLevel="NONE", **kw)
    except TypeError:                                   # GDAL before 3.3: no overviewLevel
        return gdal.WarpOptions(options=["-ovr", "NONE"], **kw)


def pixel_size(path):
    """A raster's pixel size in its CRS's linear unit converted to metres (degrees at its centre
    latitude), or None when the raster has no CRS."""
    gdal, osr = _gdal()
    ds = GS.open_raster(path)
    gt = ds.GetGeoTransform()
    px = min(abs(gt[1]), abs(gt[5]))
    wkt = ds.GetProjection()
    if not wkt:
        return None
    srs = _srs(osr, wkt, path)
    if srs.IsGeographic():
        lat = gt[3] + gt[5] * ds.RasterYSize / 2.0
        return float(px * 111320.0 * max(math.cos(math.radians(lat)), 0.1))
    return float(px * (srs.GetLinearUnits() or 1.0))


def fine_max(path, bounds, shape, dst_srs, z_to_m=1.0, nodata=None):
    """Per-cell maximum of the fine DEM `path` on the grid `bounds` (xmin, ymin, xmax, ymax)
    x `shape` (ny, nx) in `dst_srs` (WKT or 'EPSG:n'), in metres (x z_to_m); NaN where the
    fine DEM has no data."""
    gdal, osr = _gdal()
    what = "reading the fine DEM {}".format(path)
    if not dst_srs:
        raise RuntimeError("{} failed: the model DEM has no coordinate system to warp it to"
                           .format(what))
    GS.call("{} (the model DEM's coordinate system)".format(what),
            osr.SpatialReference().SetFromUserInput, dst_srs)
    ny, nx = shape
    gdal.ErrorReset()
    try:
        opts = _warp_options(gdal, format="MEM", dstSRS=dst_srs, outputBounds=bounds,
                             width=nx, height=ny, resampleAlg="max", dstNodata=NODATA,
                             srcNodata=nodata, outputType=gdal.GDT_Float32, multithread=True)
    except RuntimeError as e:
        raise RuntimeError("{} failed: {}".format(what, e)) from None
    # with exceptions off a bad option gives an options object holding nothing, and gdal.Warp
    # then raises TypeError: check it here
    if getattr(opts[0] if isinstance(opts, tuple) else opts, "this", True) is None:
        raise RuntimeError("{} failed: {}".format(what, GS.last_error(gdal) or "warp options"))
    src = GS.open_raster(path)      # given a path it cannot open, gdal.Warp raises TypeError
    out = GS.call(what, gdal.Warp, "", src, options=opts)
    a = GS.call(what, GS.band(out, path).ReadAsArray).astype(np.float64)
    a[a == NODATA] = np.nan
    a[a < -1000] = np.nan
    return a * float(z_to_m or 1.0)


def read_lines(path):
    """Polylines [(x, y), ...] of every line feature of a GeoJSON file (LineString and
    MultiLineString), in the file's coordinates."""
    with open(path) as f:
        gj = json.load(f)
    feats = gj.get("features") if gj.get("type") == "FeatureCollection" else [gj]
    out = []
    for ft in feats or []:
        g = ft.get("geometry") if ft.get("type") == "Feature" else ft
        if not g:
            continue
        if g.get("type") == "LineString":
            out.append([tuple(p[:2]) for p in g["coordinates"]])
        elif g.get("type") == "MultiLineString":
            out.extend([tuple(p[:2]) for p in part] for part in g["coordinates"])
    return out


def read_points(path, radius_key="radius_m"):
    """(x, y, radius) of every point feature of a GeoJSON file; radius from the property
    `radius_key` (0 when absent)."""
    with open(path) as f:
        gj = json.load(f)
    out = []
    for ft in gj.get("features") or []:
        g = ft.get("geometry") or {}
        if g.get("type") != "Point":
            continue
        r = (ft.get("properties") or {}).get(radius_key) or 0.0
        out.append((float(g["coordinates"][0]), float(g["coordinates"][1]), float(r)))
    return out


def burn_file(dem_in, dem_out, lines, fine_path, paths=(), points=(), z_to_m=1.0,
              fine_z_to_m=1.0, max_raise_m=MAX_RAISE_M, min_cell_m=MIN_CELL_M):
    """Crest-burn the GeoTIFF / ASCII DEM `dem_in` into `dem_out` (GeoTIFF). `lines`,
    `paths` and `points` are in the DEM's CRS (`points` = (x, y, radius)); the DEM's elevations
    are x z_to_m to metres and are written back in the DEM's own unit. Returns the stats dict
    (with "skipped" set when the DEM's cells are finer than min_cell_m)."""
    gdal, osr = _gdal()
    ds = GS.open_raster(dem_in)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 0 or abs(gt[4]) > 0 or abs(abs(gt[1]) - abs(gt[5])) > 1e-9 * abs(gt[1]):
        raise ValueError("the DEM must be north-up with square cells")
    wkt = ds.GetProjection()
    band = GS.band(ds, dem_in)
    nd = band.GetNoDataValue()
    z = GS.call("reading {}".format(dem_in), band.ReadAsArray).astype(np.float64)
    bad = ~np.isfinite(z) | ((z == nd) if nd is not None else False)
    dx = abs(gt[1])
    ny, nx = z.shape
    x0, y0 = gt[0], gt[3]
    unit_m = 1.0
    if wkt:
        srs = _srs(osr, wkt, dem_in)
        unit_m = 1.0 if srs.IsGeographic() else (srs.GetLinearUnits() or 1.0)
    cell_m = dx * unit_m
    zm = np.where(bad, np.nan, z * z_to_m)
    stats = {"cell_m": cell_m}
    if cell_m < min_cell_m:
        stats["skipped"] = "cells are {:.2f} m, finer than {:g} m".format(cell_m, min_cell_m)
        out = zm
    else:
        mask = line_cells(z.shape, x0, y0, dx, lines)
        keep = guard_cells(z.shape, x0, y0, dx, paths, points)
        fm = np.full(z.shape, np.nan)
        if (mask & ~keep).any():
            fm = fine_max(fine_path, (x0, y0 - ny * dx, x0 + nx * dx, y0), z.shape, wkt,
                          fine_z_to_m)
        out, st = burn(zm, fm, mask, keep, max_raise_m)
        st["fine_missing"] = int((mask & ~keep & ~np.isfinite(fm)).sum())
        stats.update(st)
    res = np.where(np.isfinite(out), out / z_to_m, NODATA if nd is None else nd).astype(np.float32)
    drv = gdal.GetDriverByName("GTiff")
    o = GS.create(drv, dem_out, nx, ny, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"])
    what = "writing {}".format(dem_out)
    ob = None
    try:
        GS.call(what, o.SetGeoTransform, gt)
        if wkt:
            GS.call(what, o.SetProjection, wkt)
        ob = GS.band(o, dem_out)
        GS.call(what, ob.SetNoDataValue, NODATA if nd is None else nd)
        GS.call(what, ob.WriteArray, res)
    except BaseException:
        ob = None
        GS.abandon(o)               # close it now; the error above is the one to report
        o = None                    # (before GDAL 3.8, dropping it is what closes it)
        raise
    ob = None
    GS.close(o, what)
    o = None
    GS.reads_back(dem_out, res, what)       # a write error GDAL did not report
    return stats
