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
    from .condition import horizontal_unit
    return float(px * horizontal_unit(srs))


def _horizontal(srs):
    """The WKT of the osr.SpatialReference `srs` without its vertical part, or None when it has none."""
    from .condition import _strip_vertical
    if not (srs.IsCompound() or srs.GetAxesCount() > 2):
        return None
    _strip_vertical(srs)
    return srs.ExportToWkt()


def _datum(srs):
    """What the heights of a raster in the osr.SpatialReference `srs` are above, or None when it does not
    say (no vertical part)."""
    if srs is None:
        return None
    v = srs.GetAttrValue("VERT_CS|VERT_DATUM")
    if v or srs.GetAxesCount() <= 2:
        return v
    flat = srs.Clone()
    _horizontal(flat)                   # strips it; two frames' ellipsoids can be a metre apart
    return "the ellipsoid of " + (flat.GetAttrValue("DATUM") or "a datum it does not name")


def _height_unit(srs):
    """Metres per unit of the heights in the osr.SpatialReference `srs`: that of its height axis, whatever
    the other two are in and whether or not its vertical system has a name."""
    try:
        crs = json.loads(srs.ExportToPROJJSON())
        crs = crs.get("source_crs", crs)            # one bound to another by its shift
        crs = (crs.get("components") or [crs])[-1]
        u = crs.get("source_crs", crs)["coordinate_system"]["axis"][-1]["unit"]
        return float(u["conversion_factor"]) if isinstance(u, dict) else 1.0        # "metre"
    except (AttributeError, RuntimeError, LookupError, TypeError, ValueError):      # a GDAL without it
        if srs.GetAttrValue("VERT_CS") is not None:
            return float(srs.GetTargetLinearUnits("VERT_CS") or 1.0)
        return 1.0 if srs.IsGeographic() or srs.IsGeocentric() else float(srs.GetLinearUnits() or 1.0)


def _points(ct, pts):
    """The points `pts` (tuples) through the osr.CoordinateTransformation `ct`, one row each, not finite
    where it has no answer. With GDAL's exceptions on one such point fails them all: then one by one."""
    try:
        return np.array(ct.TransformPoints(pts))
    except RuntimeError:
        out = np.full((len(pts), 3), np.nan)
        for i, p in enumerate(pts):
            try:
                out[i] = ct.TransformPoint(*p)[:3]
            except RuntimeError:
                pass
        return out


def _datum_shift(osr, src, dst, x, y):
    """Metres to add to heights above the vertical datum of the osr.SpatialReference `src` to have them
    above that of `dst`, at the points `x`, `y` of `dst`; NaN where PROJ knows no way better than a guess
    (it lacks the geoid grid, or the point is off it)."""
    from osgeo import gdal
    x, y = np.asarray(x, float), np.asarray(y, float)
    none = np.full(x.shape, np.nan)
    if not x.size:
        return none
    a, b, deg, flat = src.Clone(), dst.Clone(), osr.SpatialReference(), osr.SpatialReference()

    def shift(box):
        opts = osr.CoordinateTransformationOptions()
        opts.SetBallparkAllowed(False)
        if box is not None:
            opts.SetAreaOfInterest(*box)
        # a point at 0 above the datum of dst is so high above that of src; the way back is the inverse
        # of the way there, as in gdal.Warp, for PROJ may choose another one. No date (inf): without one
        # TransformPoints takes the year 0, and two frames drift apart by metres
        back = getattr(osr.CoordinateTransformation(a, b, opts), "GetInverse", None)
        back = back() if back else osr.CoordinateTransformation(b, a, opts)     # not in every GDAL
        h = _points(back, [(float(u), float(v), 0.0, math.inf) for u, v in zip(x.ravel(), y.ravel())])[:, 2]
        h = -h.reshape(x.shape) * _height_unit(a)
        return np.where(np.isfinite(h), h, np.nan)
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        deg.ImportFromEPSG(4326)
        flat.ImportFromWkt(_horizontal(dst.Clone()) or dst.ExportToWkt())
        for s in (a, b, deg, flat):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        # which of PROJ's ways holds here depends on where here is, as for gdal.Warp; and some it only
        # gives when not asked for a place
        box = _points(osr.CoordinateTransformation(flat, deg),
                      [(float(u), float(v)) for u in (x.min(), x.max()) for v in (y.min(), y.max())])[:, :2]
        w, s, e, n = (float(v) for v in (*(box.min(0) - 0.01), *(box.max(0) + 0.01)))
        inside = -180.0 <= w <= e <= 180.0 and -90.0 <= s <= n <= 90.0      # False for inf and NaN
        got = none
        for where in ((w, s, e, n), None) if inside else (None,):
            try:
                by = shift(where)
            except (RuntimeError, TypeError, ValueError, AttributeError, IndexError):
                continue                            # it knows none
            got = np.where(np.isfinite(got), got, by)
            if np.isfinite(got).all():
                break
        return got
    except (RuntimeError, TypeError, ValueError, AttributeError, IndexError):
        return none
    finally:
        gdal.PopErrorHandler()
        gdal.ErrorReset()


def fine_max(path, bounds, shape, dst_srs, z_to_m=1.0, nodata=None):
    """Per-cell maximum of the fine DEM `path` on the grid `bounds` (xmin, ymin, xmax, ymax)
    x `shape` (ny, nx) in `dst_srs` (WKT or 'EPSG:n'), in metres (x z_to_m); NaN where the
    fine DEM has no data. Only z_to_m converts the heights: gdal.Warp would too, between two vertical
    systems in different units (it takes a DEM without one as metres, and a band's unit before that of
    its vertical system), so it is given neither. A shift between two vertical datums is the caller's
    (_datum_shift)."""
    gdal, osr = _gdal()
    what = "reading the fine DEM {}".format(path)
    if not dst_srs:
        raise RuntimeError("{} failed: the model DEM has no coordinate system to warp it to"
                           .format(what))
    dst = osr.SpatialReference()
    GS.call("{} (the model DEM's coordinate system)".format(what), dst.SetFromUserInput, dst_srs)
    src = GS.open_raster(path)      # given a path it cannot open, gdal.Warp raises TypeError
    own = src.GetProjection()
    own = _srs(osr, own, path) if own else None
    ny, nx = shape
    dst_srs = _horizontal(dst) or dst_srs
    own = _horizontal(own) if own else None
    gdal.ErrorReset()
    try:
        opts = _warp_options(gdal, format="MEM", dstSRS=dst_srs, outputBounds=bounds,
                             width=nx, height=ny, resampleAlg="max", dstNodata=NODATA,
                             srcNodata=nodata, outputType=gdal.GDT_Float32, multithread=True,
                             **({"srcSRS": own} if own else {}))
    except RuntimeError as e:
        raise RuntimeError("{} failed: {}".format(what, e)) from None
    # with exceptions off a bad option gives an options object holding nothing, and gdal.Warp
    # then raises TypeError: check it here
    if getattr(opts[0] if isinstance(opts, tuple) else opts, "this", True) is None:
        raise RuntimeError("{} failed: {}".format(what, GS.last_error(gdal) or "warp options"))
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
              fine_z_to_m=1.0, max_raise_m=MAX_RAISE_M, min_cell_m=MIN_CELL_M, unit=None,
              out_wkt=None):
    """Crest-burn the GeoTIFF / ASCII DEM `dem_in` into `dem_out` (GeoTIFF). `lines`,
    `paths` and `points` are in the DEM's CRS (`points` = (x, y, radius)); the DEM's elevations
    are x z_to_m to metres and are written back in the DEM's own unit, which the output's band names:
    `unit` (its text) and `out_wkt` (the coordinate system to write) when given, else what the DEM says.
    Returns the stats dict (with "skipped" set when the DEM's cells are finer than min_cell_m, and
    "warnings" when the output's coordinate system had to differ from the DEM's)."""
    from . import condition as CD
    _g, osr = _gdal()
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
        unit_m = 1.0 if srs.IsGeographic() else CD.horizontal_unit(srs)
    cell_m = dx * unit_m
    zm = np.where(bad, np.nan, z * z_to_m)
    stats, warn = {"cell_m": cell_m}, []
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
            fw = GS.open_raster(fine_path).GetProjection()
            srs = [_srs(osr, w, f) if w else None for w, f in ((wkt, dem_in), (fw, fine_path))]
            vert = [_datum(s) for s in srs]
            r, c = np.nonzero(mask & ~keep & np.isfinite(fm))
            if None not in vert and vert[0] != vert[1] and len(r):
                by = _datum_shift(osr, srs[1], srs[0], x0 + (c + 0.5) * dx, y0 - (r + 0.5) * dx)
                fm[r, c] += np.where(np.isfinite(by), by, 0.0)
                left = int(np.isnan(by).sum())
                if left:
                    vert = ["a datum it does not name" if CD._NO_DATUM_RE.search(v) else v for v in vert]
                    warn.append("the heights of {} are above {}, those of {} above {}, and PROJ has no shift "
                                "between the two here: {} are compared as they are, with no shift between "
                                "the two".format(dem_in, vert[0], fine_path, vert[1], "they" if left == len(r)
                                                 else "{:,} of {:,} line cells".format(left, len(r))))
        out, st = burn(zm, fm, mask, keep, max_raise_m)
        st["fine_missing"] = int((mask & ~keep & ~np.isfinite(fm)).sum())
        stats.update(st)
    z_m = z_to_m
    if unit is None:
        unit = (band.GetUnitType() or "").strip()
        try:
            z_m, unit, stated, _w, _warn = CD._z_unit(dem_in, wkt)
            z_m = z_m if stated else None
        except ValueError:                  # it names another unit, or two: its own words, as they are
            z_m = None
    warn += CD._write_dem(dem_out, out / z_to_m, gt, out_wkt or wkt, z_m, unit,
                          nodata=NODATA if nd is None else nd) or []
    if warn:
        stats["warnings"] = warn
    return stats
