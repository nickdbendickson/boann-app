"""BoannGrid crossing conditioning in one call, with a keep-out mask built from the layers the
Hazard plugin already uses (Runner 3.58.0).

    from DamSafety_Core.boann.grid import condition as C
    out, records, info = C.condition(z, cell_m=30.0, keepout=mask)             # arrays
    info = C.condition_file("dem.tif", "dem_conditioned.tif", dam_folder=".")  # files

The steps, all 4-connected (the way D4 flow, the carve path and the ACC flood engine move
water), from ONE fill:
  1. fill_dem(conn=4)                     the depression-filled surface
  2. audit.depression_census              every filled depression, classed
  3. flow.flow_accum(filled=...)          drainage area; no dead ends on a 4-way fill
  4. burn.reconnect_crossings             crossings only, depth cap, keep-out mask, freeze mask

Before this, a conditioning run was a hand script: it filled 8-way, flow had to fill a second
time 4-way, and the keep-out mask (#483) only worked when the script built and passed it. The
Absaraka #473 rerun had no mask and carved 108 notches through Casselton house lots.

Keep-out layers (any GDAL/OGR vector, in any CRS): building footprint polygons, address points
(E911) and town limits. Each feature is grown by `buffer_m` (25 m by default, about a house lot
around a footprint or an address point) and burned onto the DEM grid with ALL_TOUCHED, so a cell
the lot touches is protected. `find_keepout_layers(folder)` picks them up from a dam folder by
name: the Microsoft footprints Hazard downloads into outputs/_downloads, OpenStreetMap buildings,
E911 / address points, and city / town / municipal limits.

Units: every limit is in metres (the 25 m margin, the 6 m cut, the census' depths and areas), and so
are the records, the delta log and the counts. A DEM in feet is converted for them and written back in
its own unit, which its band then names: distances by its coordinate system's linear unit, elevations by
the DEM's own height unit (its band's or its vertical CRS'), else metres, unless `z_unit` (--z-unit)
says otherwise. In a foot CRS, elevations whose unit nothing states may be in either, so a carve must
pass the limits both ways: its cut is measured as metres, the deeper reading, and a depression must be
of a carved class both as metres and as feet, the shallower one. That is warned of and recorded in the
.json. A DEM in degrees is refused: a cell there has no one size in metres. One with no coordinate
system is taken to be in metres.
"""
import json
import math
import os
import re
import time

import numpy as np

from . import audit as A
from . import burn as B
from . import delta_log as DL
from . import fill as F
from . import flow as FL
from .crossings import FT

DEFAULT_BUFFER_M = 25.0
VECTOR_EXT = (".geojson", ".json", ".gpkg", ".shp", ".kml", ".fgb", ".geojsonl", ".geojsons")
# file names that are keep-out layers (case-insensitive, matched on the file name only)
KEEPOUT_RE = re.compile(
    r"(?<![a-z])(?:buildings?|footprints?|outlines?|bldgs?|structures?|msft|ms_buildings|"
    r"minedbuildings|global[_-]?buildings|e911|e-911|addresse?s?|address[_-]?points?|"
    r"city[_-]?limits?|town[_-]?limits?|municipal\w*|corporate[_-]?limits?|incorporated)"
    r"(?![a-z])", re.I)
# folders find_keepout_layers looks in, under a dam folder (and the folder itself)
SEARCH_DIRS = ("", "outputs/_downloads", "_downloads", "inputs", "data", "hazard")


def find_keepout_layers(folder, max_depth=3):
    """Vector files under `folder` (and its outputs/_downloads, inputs, data, hazard folders, up
    to `max_depth` levels down) whose NAME says building footprints, address points or town
    limits. Returns a sorted list of paths (duplicates removed)."""
    found = set()
    if not folder or not os.path.isdir(folder):
        return []
    for sub in SEARCH_DIRS:
        top = os.path.join(folder, sub)
        if not os.path.isdir(top):
            continue
        base = top.rstrip(os.sep).count(os.sep)
        for root, dirs, files in os.walk(top):
            if root.count(os.sep) - base >= max_depth:
                dirs[:] = []
            for f in files:
                low = f.lower()
                if low.endswith(VECTOR_EXT) and KEEPOUT_RE.search(os.path.splitext(f)[0]):
                    found.add(os.path.abspath(os.path.join(root, f)))
    return sorted(found)


def _gdal():
    # never gdal.UseExceptions(): it is process-wide in QGIS (test_v341); opens and creates go
    # through gdalsafe.py, which raises in both modes
    from osgeo import gdal, ogr, osr
    return gdal, ogr, osr


def _linear(g, ogr):
    """`g` in types GDAL's rasterizer burns: it leaves out curves (CurvePolygon, MultiSurface,
    CircularString, ...; an Esri town limit with true arcs keeps them in a GeoPackage) and
    triangles, TINs and polyhedral surfaces, without an error (Boann 14.1.0)."""
    if g.HasCurveGeometry():
        g = g.GetLinearGeometry()
    t = ogr.GT_Flatten(g.GetGeometryType())
    if t in (ogr.wkbTriangle, ogr.wkbTIN, ogr.wkbPolyhedralSurface):
        return ogr.ForceToMultiPolygon(g)
    if t == ogr.wkbGeometryCollection:
        c = ogr.Geometry(ogr.wkbGeometryCollection)
        for i in range(g.GetGeometryCount()):
            c.AddGeometry(_linear(g.GetGeometryRef(i).Clone(), ogr))
        return c
    return g


def horizontal_unit(s):
    """Metres per unit of the horizontal coordinates of the osr.SpatialReference `s`. Its own
    GetLinearUnits gives, before GDAL 3.8 or so, the unit of the heights where `s` has a vertical part
    too: 10 m cells with heights in feet were then 10 ft (Boann 17.0.4)."""
    return float((s.GetTargetLinearUnits("PROJCS") if s.IsProjected() else s.GetLinearUnits()) or 1.0)


def _crs_unit_m(wkt, what):
    """Metres per unit of the horizontal coordinates of `wkt`; 1.0 with no coordinate system.
    ValueError for one in degrees (or geocentric), naming `what`."""
    if not wkt:
        return 1.0
    from . import gdalsafe as GS
    _g, _o, osr = _gdal()
    s = osr.SpatialReference()
    GS.call("reading the coordinate system of {}".format(what), s.ImportFromWkt, wkt)
    if s.IsGeographic() or s.IsGeocentric():
        raise ValueError(
            "{} is in {}, whose coordinates are {}: the limits here are in metres (the keep-out "
            "margin, the size of a cell) and a degree has no one length. Reproject it to a projected "
            "coordinate system first, for example gdalwarp -t_srs EPSG:26914 -r bilinear".format(
                what, s.GetName() or "a geographic coordinate system",
                "geocentric" if s.IsGeocentric() else "degrees"))
    return horizontal_unit(s)


_METRE = frozenset("m metre metres meter meters masl mamsl".split())
_FOOT = frozenset("ft foot feet ftus usft ftintl".split())
_OTHER_UNIT_RE = re.compile(r"(?:cm|mm|dm|km|(?:centi|milli|deci|kilo|deca|hecto)met(?:re|er)s?|fathoms?|"
                            r"yards?|yds?|inch(?:es)?|miles?|chains?|links?)$")
_SEA_LEVEL_RE = re.compile(r"\b(?:a\.\s?)?m\.\s?s\.\s?l\b")      # a.m.s.l.: that m is no metre


def _unit_in(text):
    """Metres per unit of the length unit a band's unit text names, whatever stands around it ("m",
    "meters above NAVD88", "feet (US survey)"); None when it names none ("NAVD88"). ValueError when
    it names another one, or both metres and feet."""
    words = set(re.sub(r"[^a-z]+", " ", _SEA_LEVEL_RE.sub(" ", text.lower())).split())
    metre, foot = bool(words & _METRE), bool(words & _FOOT)
    if any(_OTHER_UNIT_RE.match(w) for w in words):
        raise ValueError("which is neither metres nor feet")
    if metre and foot:
        raise ValueError("which names both metres and feet")
    return 1.0 if metre else FT if foot else None


def _strip_vertical(s):
    """Leave of the spatial reference `s` only its horizontal part, in place."""
    from . import gdalsafe as GS
    what = "reading the horizontal part of a coordinate system"
    if s.IsCompound():
        if hasattr(s, "StripVertical"):
            GS.call(what, s.StripVertical)
        else:                              # older bindings: the PROJCS of COMPD_CS["name",PROJCS[...],...
            w = s.ExportToWkt()
            GS.call(what, s.ImportFromWkt, w[w.index('",') + 2:w.rindex(",VERT_CS[")])
    if hasattr(s, "DemoteTo2D"):
        GS.call(what, s.DemoteTo2D)


def _near(a, b):
    return abs(a - b) < 1e-5               # the US survey foot is a foot


def _z_unit(path, wkt, flag=None, opt="--z-unit", out="The conditioned DEM"):
    """The unit of the DEM's elevations: (metres per unit, the text the output's band is to carry or
    "", whether anything stated it, the output's coordinate system, warnings). `flag` ("ft" or "m")
    when given, else what the DEM says of them: its band's unit, its vertical CRS'. When neither
    names one they are metres, except in a foot CRS, where nobody knows: the metres per unit is None.
    ValueError when the DEM names a unit that is neither, or two. The messages name the option `opt` and
    the file `out` the coordinate system is for (None: none is written)."""
    if flag not in (None, "ft", "m"):
        raise ValueError("z_unit must be 'ft' or 'm', not {!r}".format(flag))
    from . import gdalsafe as GS
    _g, _o, osr = _gdal()
    arg = opt.lstrip("-").replace("-", "_")
    ask = "; say which its elevations are in with {1} ({0} ft or {0} m)".format(opt, arg)
    said, h, band, vert, warn = [], 1.0, None, None, []
    ds = GS.open_raster(path)
    name = (GS.band(ds, path).GetUnitType() or "").strip()
    if name:
        try:
            band = _unit_in(name)
        except ValueError as e:
            if flag is None:
                raise ValueError("{}: its elevation unit is {!r}, {}{}".format(
                    path, name, e, ask)) from None
        if band is not None:
            said.append((band, "its band says {}".format(name)))
    if wkt:
        s = osr.SpatialReference()
        GS.call("reading the coordinate system of {}".format(path), s.ImportFromWkt, wkt)
        h = horizontal_unit(s)
        if s.GetAttrValue("VERT_CS"):
            vert = float(s.GetTargetLinearUnits("VERT_CS") or 1.0)
            unit = s.GetAttrValue("VERT_CS|UNIT") or "an unnamed unit"
            if flag is None and not _near(vert, 1.0) and not _near(vert, FT):
                raise ValueError("{}: its vertical coordinate system is in {}, which is neither "
                                 "metres nor feet{}".format(path, unit, ask))
            title = s.GetAttrValue("VERT_CS")
            try:
                named = _unit_in(title)
            except ValueError:
                named = None
            if flag is None and named is not None and not _near(named, vert):
                # GDAL writes a foot system without EPSG codes so
                raise ValueError("{}: its vertical coordinate system is named {!r}, but its unit there is "
                                 "the {}{}".format(path, title, unit, ask))
            said.append((vert, "its vertical coordinate system says {}".format(unit)))
    if flag is not None:
        z_m = FT if flag == "ft" else 1.0
        z_m = next((v for v, _t in reversed(said) if _near(v, z_m)), z_m)       # its own kind of foot
    elif len(said) > 1 and not _near(said[0][0], said[1][0]):
        raise ValueError("{}: {} but {}{}".format(path, said[0][1], said[1][1], ask))
    elif said:
        z_m = said[-1][0]
    else:
        if _near(h, FT):
            return None, name, False, wkt, warn
        if name:
            warn.append("{}: its elevation unit is {!r}, which names neither metres nor feet: its "
                        "elevations are taken to be in metres. If they are in feet pass {} ft "
                        "({})".format(path, name, opt, arg))
        return 1.0, name, False, wkt, warn
    if band is None or not _near(band, z_m):
        name = "metre" if _near(z_m, 1.0) else "foot" if z_m == FT else "US survey foot"
    if vert is not None and not _near(vert, z_m):
        # a GeoTIFF keeps no vertical system in a unit other than its own, so the output cannot have it
        gone = s.GetAttrValue("VERT_CS")
        _strip_vertical(s)
        wkt = s.ExportToWkt()
        warn.append("{}: {}, but {} ({}) says {}, which is what is used{}".format(
            path, said[-1][1], opt, arg, flag, "" if out is None else
            ". {} is written without that vertical coordinate system ({}), and its band says {}".format(
                out, gone, name)))
    return z_m, name, True, wkt, warn


# the most a freeze raster may lie off the DEM's grid, in cells: rounded header numbers, not a shift
FREEZE_OFF_CELLS = 0.1
# and the most a transformation between two coordinate systems may move one whose corners match, with a
# warning: two realisations of a datum (NAD83 and NAD83(HARN)), of which GDAL may lack the grid files.
# It must be under a cell too
FREEZE_NEAR_M = 2.0


_NO_DATUM_RE = re.compile(r"unknown|unnamed|undefined|not[ _]specified", re.I)


def _same_place(a, b, points, near, shifts=None):
    """Whether the coordinates `points` of the CRS `a` (WKT) are the same places in `b`, to `near`
    units: "same" for one system under two names, or two a hair apart (NAD83 and WGS 84);
    "elsewhere"; "alike" when one names no datum and they agree but for that; "unknown" when GDAL
    knows no transformation between them better than a guess. Heights have no part in it. A list
    `shifts` is given how far such a transformation moves each point, (x, y)."""
    from . import gdalsafe as GS
    gdal, _o, osr = _gdal()
    sa, sb = osr.SpatialReference(), osr.SpatialReference()
    for s, wkt in ((sa, a), (sb, b)):
        GS.call("reading a coordinate system", s.ImportFromWkt, wkt)
        _strip_vertical(s)
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if sa.IsSame(sb):
        return "same"

    def moved(guess):
        opts = osr.CoordinateTransformationOptions()
        opts.SetBallparkAllowed(guess)
        tr = GS.call("comparing", osr.CreateCoordinateTransformation, sa, sb, opts)
        by = []
        for x, y in points:
            u, v = GS.call("comparing", tr.TransformPoint, float(x), float(y))[:2]
            by.append((u - x, v - y))
        if shifts is not None and not guess:
            shifts.extend(by)
        return not all(abs(u) <= near and abs(v) <= near for u, v in by)    # True for inf and NaN
    gdal.PushErrorHandler("CPLQuietErrorHandler")       # it prints both systems when it knows no way
    try:
        try:
            return "elsewhere" if moved(False) else "same"
        except RuntimeError:
            pass
        if any(_NO_DATUM_RE.search(s.GetAttrValue("DATUM") or "unknown") for s in (sa, sb)):
            try:
                return "elsewhere" if moved(True) else "alike"
            except RuntimeError:
                pass
        return "unknown"
    finally:
        gdal.PopErrorHandler()
        gdal.ErrorReset()


def _check_freeze_grid(path, shape, gt, wkt, dem_path, dem_shape, dem_gt, dem_wkt, say):
    """ValueError unless the freeze raster lies on the DEM's grid, cell on cell: its mask is read by
    row and column, so one that is offset leaves the real crest open to a carve."""
    if shape != dem_shape:
        raise ValueError("freeze raster {} is {} cells, the DEM {}".format(path, shape, dem_shape))
    fix = "Put it on the DEM's grid first (gdalwarp -t_srs, -te and -ts, with -r near or -r max)"
    ny, nx = shape
    corners = lambda g: [(g[0] + c * g[1] + r * g[2], g[3] + c * g[4] + r * g[5])    # noqa: E731
                         for r in (0, ny) for c in (0, nx)]
    own, dem = corners(gt), corners(dem_gt)
    cell = max(min(abs(dem_gt[1]) or abs(dem_gt[2]), abs(dem_gt[5]) or abs(dem_gt[4])), 1e-300)
    off = max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(own, dem)) / cell
    if not off <= FREEZE_OFF_CELLS:
        raise ValueError(
            "freeze raster {} is not on the grid of the DEM {}: its corners lie up to {:.4g} cells "
            "off (top left at {:.10g}, {:.10g} with cells of {:.10g} x {:.10g}; the DEM's at {:.10g}, "
            "{:.10g} with {:.10g} x {:.10g}), so the crest it marks would stay unprotected. {}".format(
                path, dem_path, off, gt[0], gt[3], gt[1], gt[5], dem_gt[0], dem_gt[3], dem_gt[1],
                dem_gt[5], fix))
    if bool(wkt) != bool(dem_wkt):
        say("[boanngrid] {} has no coordinate system: the freeze raster {} is taken to be in the "
            "DEM's, as its corners match".format(dem_path if wkt else path, path))
    elif wkt:
        shifts = []
        how = _same_place(wkt, dem_wkt, own, FREEZE_OFF_CELLS * cell, shifts)
        if how == "same":
            return
        _g, _o, osr = _gdal()
        names = osr.SpatialReference(wkt).GetName(), osr.SpatialReference(dem_wkt).GetName()
        if how == "alike":
            say("[boanngrid] WARNING: the coordinate system of the freeze raster {} ({}) or of the DEM "
                "{} ({}) names no datum: the raster is taken to be in the DEM's, as its corners "
                "match".format(path, names[0], dem_path, names[1]))
            return
        far = ""
        if how == "elsewhere" and shifts:
            u, v = max(shifts, key=lambda s: math.hypot(*s) if all(map(math.isfinite, s)) else math.inf)
            h = _crs_unit_m(dem_wkt, "the DEM {}".format(dem_path))
            if math.hypot(u, v) * h < FREEZE_NEAR_M and math.hypot(u, v) < cell:
                say("[boanngrid] WARNING: the freeze raster {} is in another coordinate system ({}) than "
                    "the DEM {} ({}): GDAL puts it ({:.3f}, {:.3f}) m from where its own numbers do, "
                    "which is {:.2g} of a cell. It is taken to be on the DEM's grid, as its corners "
                    "match. If that is wrong, {}{}".format(
                        path, names[0], dem_path, names[1], u * h, v * h, math.hypot(u, v) / cell,
                        fix[0].lower(), fix[1:]))
                return
            far = " (GDAL puts it {:.4g} m off)".format(math.hypot(u, v) * h)
        raise ValueError(
            "freeze raster {} is in another coordinate system ({}) than the DEM {} ({}), {}. {}, or "
            "give it the DEM's coordinate system if its own is wrong".format(
                path, names[0], dem_path, names[1],
                "so the crest it marks is somewhere else on the DEM" + far if how == "elsewhere" else
                "and GDAL knows no transformation between the two, so the crest it marks cannot be "
                "shown to be in the same place on the DEM", fix))


def keepout_mask(shape, geotransform, wkt, layers, buffer_m=DEFAULT_BUFFER_M):
    """Burn the features of `layers` (vector paths) onto a grid of `shape` / `geotransform` /
    `wkt`, each grown by `buffer_m` metres (in the grid's CRS, by its linear unit; a grid in degrees
    is refused, ValueError, unless `buffer_m` is 0). Returns (mask bool array, n_features, per-layer
    counts dict). A layer with no CRS is
    taken to be in the grid's. Curved and triangulated geometries are burned as polygons and
    lines. A layer that cannot be opened raises IOError. One that cannot be read to its end (a
    cut-short shapefile), whose feature cannot be moved onto the grid's CRS (a point outside that
    CRS's area; a GeoPackage layer that GDAL 3.8 or earlier saved with no CRS, which reads back as
    "Undefined geographic SRS") or used (a ring not closed), one with a CRS on a grid with none, or
    one that cannot be burned raises RuntimeError naming it. Both GDAL modes do the same (Boann
    14.1.0: in the default mode GDAL printed an error and the feature was left out, or, for a
    layer in a CRS GDAL could not move onto the grid's, burned where it was)."""
    gdal, ogr, osr = _gdal()
    ny, nx = shape
    from . import gdalsafe as GS
    if buffer_m > 0:                    # from here on in the grid's own unit
        buffer_m = buffer_m / _crs_unit_m(wkt, "the DEM")
    what = "building the keep-out mask"
    mem = GS.call(what, gdal.GetDriverByName("MEM").Create, "", int(nx), int(ny), 1, gdal.GDT_Byte)
    GS.call(what, mem.SetGeoTransform, tuple(geotransform))
    dst = None
    if wkt:
        GS.call(what, mem.SetProjection, wkt)
        dst = osr.SpatialReference()
        GS.call("reading the DEM's coordinate system", dst.ImportFromWkt, wkt)
        dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    x0, dx, _r1, y0, _r2, dy = geotransform
    xa, xb = sorted((x0, x0 + dx * nx))
    ya, yb = sorted((y0, y0 + dy * ny))
    pad = buffer_m + abs(dx)
    box = ogr.CreateGeometryFromWkt("POLYGON(({a} {c},{b} {c},{b} {d},{a} {d},{a} {c}))".format(
        a=xa - pad, b=xb + pad, c=ya - pad, d=yb + pad))
    total, per = 0, {}
    for path in layers:
        try:
            src = GS.open_vector(path)
        except RuntimeError as e:
            raise IOError("cannot open keep-out layer {} ({})".format(path, e))
        n_here = 0
        for li in range(src.GetLayerCount()):
            lyr = src.GetLayer(li)
            name = "keep-out layer {}{}".format(
                path, " ({})".format(lyr.GetName()) if src.GetLayerCount() > 1 else "")
            srs = lyr.GetSpatialRef()
            tr = None
            if srs is not None:
                own = srs.GetName() or "unnamed"
                onto = "from its coordinate system ({}) onto the DEM's".format(own)
                if own.startswith("Undefined"):     # a GeoPackage's srs_id 0 or -1
                    onto += (" (GDAL 3.8 and earlier save a GeoPackage layer with no coordinate "
                             "system as {}; give the layer the DEM's)".format(own))
                if dst is None:
                    raise RuntimeError("moving {} {} failed: the DEM has none".format(name, onto))
            if srs is not None and not srs.IsSame(dst):
                srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                tr = GS.call("moving {} {}".format(name, onto),
                             osr.CreateCoordinateTransformation, srs, dst)
            tmp = ogr.GetDriverByName("Memory").CreateDataSource("keepout")
            out = tmp.CreateLayer("keepout", dst, ogr.wkbUnknown)
            for feat in GS.features(lyr, "reading " + name):
                g = feat.GetGeometryRef()
                if g is None or g.IsEmpty():
                    continue
                at = "feature {} of {}".format(feat.GetFID(), name)
                g = g.Clone()
                if tr is not None:
                    GS.call("moving {} {}".format(at, onto), g.Transform, tr)
                g = GS.call("using " + at, _linear, g, ogr)
                if not GS.call("placing " + at, g.Intersects, box):
                    continue
                if buffer_m > 0:
                    g = GS.call("growing " + at, g.Buffer, float(buffer_m), 4)
                nf = ogr.Feature(out.GetLayerDefn())
                GS.call("copying " + at, nf.SetGeometry, g)
                GS.call("copying " + at, out.CreateFeature, nf)
                n_here += 1
            if n_here:
                GS.call("burning " + name, gdal.RasterizeLayer, mem, [1], out, burn_values=[1],
                        options=["ALL_TOUCHED=TRUE"])
        per[path] = n_here
        total += n_here
    return GS.call(what, GS.band(mem, "the keep-out mask").ReadAsArray).astype(bool), total, per


def condition(dem, cell_m, keepout=None, freeze_mask=None, min_accum_cells=20,
              classes=B.DEFAULT_CLASSES, max_cut_m=B.DEFAULT_MAX_CUT_M, eps=1e-5,
              backend="auto", log=None, refuse_freeze="record", method="auto", least_z_unit=1.0):
    """Condition `dem` (2-D, metres, NaN / -9999 = NoData) for crossings, 4-connected throughout
    from one fill. `keepout` is the protect mask (True = never lower), `freeze_mask` the dam-safety freeze
    (embankments / dam crests). `method` is fill.fill_dem's method ('auto' = priority-flood).
    `least_z_unit` (metres, at most 1) is the smallest unit the heights may be in when that is not
    known: only a depression whose class is in `classes` in that unit too is then carved, and the
    count of those left for it is info's "left_by_z_unit".
    Returns (conditioned, records, info); records are burn.reconnect_crossings records, info has
    the step counts and which fill ran ("fill_method", and "fill_backend": 'cpu' is the C++ build,
    'python' the slow fallback)."""
    z = np.asarray(dem, dtype=np.float64)
    say = log or (lambda _m: None)
    t0 = time.time()
    filled, fi = F.fill_dem(z, eps=eps, backend=backend, log=log, conn=4, method=method)
    dt = time.time() - t0
    if fi.get("method") == "relax":
        say("[boanngrid] fill (4-way, relax): {} sweeps, converged {}".format(
            fi["sweeps"], fi["converged"]))
    else:
        say("[boanngrid] fill (4-way, {}): {:.1f} s".format(fi.get("method", "priority-flood"), dt))
    labels, items = A.depression_census(z, filled, cell_m=cell_m, least_z_unit=least_z_unit)
    kinds = {}
    for it in items:
        kinds[it["klass"]] = kinds.get(it["klass"], 0) + 1
    say("[boanngrid] census: {:,} depressions {}".format(len(items), kinds))
    _d, accum, finfo = FL.flow_accum(z, filled=filled, backend=backend, conn=4, log=log)
    say("[boanngrid] flow: {:,} dead ends, largest drainage area {:,} cells".format(
        finfo["interior_sinks"], int(np.nanmax(accum)) if np.isfinite(accum).any() else 0))
    left = 0
    if least_z_unit != 1.0 and classes is not None:
        n = len(items)
        items = [it for it in items if it["klass"] not in classes or it["klass_least"] in classes]
        left = n - len(items)
        if left:
            say("[boanngrid] {:,} depressions NOT considered: of a class that is carved ({}) if the "
                "heights are in metres, too shallow for it if they are in feet".format(
                    left, ", ".join(classes)))
    out, records = B.reconnect_crossings(
        z, min_accum_cells=min_accum_cells, cell_m=cell_m, eps=eps, backend=backend,
        filled=filled, labels=labels, items=items, accum=accum, freeze_mask=freeze_mask,
        refuse_freeze=refuse_freeze, log=log, classes=classes, max_cut_m=max_cut_m,
        protect_mask=keepout)
    low = np.isfinite(z) & ((z - out) > 1e-9)
    lim = B.limit_refusals(records)
    info = {
        "fill_sweeps": fi["sweeps"], "fill_converged": bool(fi["converged"]),
        "fill_method": fi.get("method", "priority-flood"), "fill_backend": fi["backend"],
        "depressions": sum(kinds.values()), "classes": kinds,
        "flow_dead_ends": int(finfo["interior_sinks"]),
        "flow_refilled_d4": bool(finfo.get("refilled_d4")),
        "max_accum_cells": int(np.nanmax(accum)) if np.isfinite(accum).any() else 0,
        "carved": sum(1 for r in records if "refused" not in r),
        "refused_max_cut": sum(1 for r in lim if r["refused"] == "max_cut"),
        "refused_keepout": sum(1 for r in lim if r["refused"] == "protected"),
        "refused_freeze": len(B.freeze_refusals(records)),
        "cells_lowered": int(low.sum()),
        "max_cut_m": float((z - out)[low].max()) if low.any() else 0.0,
        "keepout_cells": int(np.asarray(keepout).sum()) if keepout is not None else 0,
        "min_accum_cells": int(min_accum_cells),
        "classes_carved": list(classes) if classes is not None else None,
        "max_cut_cap_m": max_cut_m,
    }
    if least_z_unit != 1.0:
        info["left_by_z_unit"] = left
    say("[boanngrid] reconnect: {carved:,} carved; refused {refused_max_cut:,} past the depth cap, "
        "{refused_keepout:,} through the keep-out mask, {refused_freeze:,} by the freeze mask; "
        "{cells_lowered:,} cells lowered, deepest cut {max_cut_m:.2f} m".format(**info))
    return out, records, info


def _read_raster(path):
    from . import gdalsafe as GS
    ds = GS.open_raster(path)
    b = GS.band(ds, path)                  # a file with no band: RuntimeError naming it
    a = GS.call("reading {}".format(path), b.ReadAsArray).astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None:
        a[a == nd] = np.nan
    a[a <= F.NODATA + 1] = np.nan
    return a, ds.GetGeoTransform(), ds.GetProjection()


def _write_geotiff(path, a, gt, wkt, nodata=-9999.0, unit=""):
    """Write `a` (NaN = NoData) as a Float32 GeoTIFF, with `unit` as its band's unit; RuntimeError
    "creating <path> failed: ..." or "writing <path> failed: ..." in both GDAL modes when it cannot be (a
    full disk included: the file is read back, as GDAL 3.8 can lose the error). Boann 14.1.0. Returns
    `path`, which may be path-like."""
    from . import gdalsafe as GS
    gdal, _ogr, _osr = _gdal()
    res = np.where(np.isfinite(a), a, nodata).astype(np.float32)
    ds = GS.create(gdal.GetDriverByName("GTiff"), path, a.shape[1], a.shape[0], 1,
                   gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"])
    what = "writing {}".format(path)
    b = None
    try:
        GS.call(what, ds.SetGeoTransform, gt)
        GS.call(what, ds.SetProjection, wkt)
        b = GS.band(ds, path)
        GS.call(what, b.SetNoDataValue, nodata)
        if unit:
            GS.call(what, b.SetUnitType, unit)
        GS.call(what, b.WriteArray, res)
    except BaseException:
        b = None
        GS.abandon(ds)                     # close it now; the error above is the one to report
        ds = None                          # (before GDAL 3.8, dropping it is what closes it)
        raise
    b = None
    GS.close(ds, what)
    ds = None
    GS.reads_back(path, res, what)         # a write error GDAL did not report
    return path


def _write_dem(path, a, gt, wkt, z_m, unit, nodata=-9999.0):
    """_write_geotiff a DEM whose elevations are in the unit `z_m` (metres, by _z_unit) that `unit` names,
    and see that the file says so: a GeoTIFF names a vertical coordinate system's unit by EPSG codes, and
    of one without them GDAL writes the metre. Such a file is written again without that system. Returns
    the warnings. A `z_m` of None, or no `unit`: nothing is known to be said, and nothing is checked."""
    from . import gdalsafe as GS
    _write_geotiff(path, a, gt, wkt, nodata=nodata, unit=unit)
    if not wkt or z_m is None or not unit:
        return []
    _g, _o, osr = _gdal()
    s = osr.SpatialReference()
    GS.call("reading a coordinate system", s.ImportFromWkt, wkt)
    gone = s.GetAttrValue("VERT_CS")
    if not gone:
        return []
    try:
        back = GS.open_raster(path).GetProjection()
        got = _z_unit(path, back)
        b = osr.SpatialReference()
        GS.call("reading a coordinate system", b.ImportFromWkt, back)
        # GDAL 3.4 gives the coordinates that foot too, and the DEM is somewhere else (Boann 17.0.4)
        if got[2] and _near(got[0], z_m) and abs(horizontal_unit(b) - horizontal_unit(s)) < 1e-9:
            return []
    except ValueError:                     # its band and its vertical system differ
        pass
    _strip_vertical(s)
    _write_geotiff(path, a, gt, s.ExportToWkt(), nodata=nodata, unit=unit)
    try:
        named = _unit_in(gone)
    except ValueError:
        named = None
    if named is not None and not _near(named, z_m):
        return ["{}: written without the DEM's vertical coordinate system ({}), whose name says another "
                "unit than its heights are in. Its band says {}".format(path, gone, unit)]
    return ["{}: written without the DEM's vertical coordinate system ({}): a GeoTIFF does not keep the "
            "unit of one that carries no EPSG codes, and would say another. Its band says {}".format(
                path, gone, unit)]


def condition_file(dem_path, out_path, keepout_layers=(), dam_folder=None,
                   buffer_m=DEFAULT_BUFFER_M, freeze_path=None, min_accum_cells=20,
                   classes=B.DEFAULT_CLASSES, max_cut_m=B.DEFAULT_MAX_CUT_M, backend="auto",
                   acknowledge=None, log=None, method="auto", z_unit=None):
    """Condition the GeoTIFF `dem_path` and write `out_path` (GeoTIFF), plus beside it
    <out>.deltalog.sqlite (every carve and refusal) and <out>.json (the counts, the keep-out
    layers used). Keep-out layers are `keepout_layers` plus, when `dam_folder` is given, what
    find_keepout_layers finds there. `freeze_path` is an optional raster (non-zero = frozen
    embankment / dam crest) on the same grid; one that is offset, or in another coordinate system, is
    refused (ValueError), unless the two systems are under 2 m and under a cell apart (a warning).
    `z_unit` ("ft" or "m") is the DEM's elevation unit, by default what the DEM says (the module's note
    on units); the output's band names it. Writing the DEM goes through the delta-log export gate: it is
    refused while a freeze refusal is unresolved, unless `acknowledge` says why it is acceptable. Returns
    the info dict."""
    say = log or (lambda _m: None)
    z, gt, wkt = _read_raster(dem_path)
    h_m = _crs_unit_m(wkt, "the DEM {}".format(dem_path))
    z_m, z_name, stated, out_wkt, warnings = _z_unit(dem_path, wkt, z_unit)
    least, note = 1.0, None
    if z_m is None:                        # a foot CRS, and nothing says what the heights are in
        z_m, least = 1.0, h_m
        note = "height unit not stated: heights and depths are the DEM's own numbers, read as metres"
        warnings.append(
            "{}: its coordinate system is in feet, and nothing in it says whether its elevations are in "
            "feet or in metres. Pass --z-unit ft or --z-unit m (z_unit). Until then a carve must pass "
            "the limits both ways: its cut is measured as if in metres{}, and what is too shallow a "
            "depression in feet is left. The depths and heights reported in metres are the DEM's own "
            "numbers".format(dem_path, "" if max_cut_m is None else
                             " (if they are feet, the {:g} m cap stops cuts over {:g} ft)".format(
                                 max_cut_m, max_cut_m)))
    cell = abs(gt[1]) * h_m
    if not wkt:
        say("[boanngrid] the DEM has no coordinate system: its cells are taken to be in metres")
    for w in warnings:
        say("[boanngrid] WARNING: " + w)
    if note:
        say("[boanngrid] a unit of the DEM's coordinates is {:.7g} m: its distances are converted for "
            "the limits".format(h_m))
    elif h_m != 1.0 or z_m != 1.0:
        say("[boanngrid] converted for the limits, counts and delta log, which are in metres: a unit "
            "of the DEM's coordinates is {:.7g} m, one of its elevations {:.7g} m (z_unit / --z-unit "
            "sets the second). The DEM is written in its own unit".format(h_m, z_m))
    layers = list(keepout_layers or ())
    if dam_folder:
        auto = [p for p in find_keepout_layers(dam_folder) if p not in layers]
        layers += auto
        say("[boanngrid] keep-out layers found in {}: {}".format(
            dam_folder, ", ".join(os.path.basename(p) for p in auto) or "none"))
    keep, per = None, {}
    if layers:
        keep, n_feat, per = keepout_mask(z.shape, gt, wkt, layers, buffer_m=buffer_m)
        say("[boanngrid] keep-out mask: {:,} features, {:,} cells ({:g} m margin)".format(
            n_feat, int(keep.sum()), buffer_m))
    else:
        say("[boanngrid] WARNING: no keep-out layers (building footprints / address points / "
            "town limits); a carve can cross a house lot")
    freeze = None
    if freeze_path:
        fz, fgt, fwkt = _read_raster(freeze_path)
        _check_freeze_grid(freeze_path, fz.shape, fgt, fwkt, dem_path, z.shape, gt, wkt, say)
        freeze = np.isfinite(fz) & (fz != 0)
    zm = z if z_m == 1.0 else z * z_m
    out, records, info = condition(zm, cell, keepout=keep, freeze_mask=freeze,
                                   min_accum_cells=min_accum_cells, classes=classes,
                                   max_cut_m=max_cut_m, backend=backend, log=log, method=method,
                                   least_z_unit=least)
    if z_m != 1.0:
        out = np.where(out < zm, out / z_m, z)  # a cell not carved keeps its own number
    if h_m != 1.0 or z_m != 1.0:
        info.update({"dem_xy_unit_m": h_m, "dem_z_unit_m": None if note else z_m,
                     "dem_z_unit_stated": stated})
    if warnings:
        info["warnings"] = warnings
    run_id = "boanngrid:" + os.path.basename(dem_path)
    db = out_path + ".deltalog.sqlite"
    if os.path.exists(db):
        os.remove(db)                      # the ledger belongs to this output; rewrite it
    with DL.DeltaLog(run_id=run_id, path=db) as dlog:
        DL.log_reconnect(dlog, records, cell_m=cell, note=note)
        dlog.assert_export_allowed(acknowledge=acknowledge)
        for old in (out_path + ".json", out_path + ".deltalog.md"):
            if os.path.exists(old):
                os.remove(old)             # they describe the DEM being replaced
        for w in _write_dem(out_path, out, gt, out_wkt, z_m if stated else None, z_name):
            say("[boanngrid] WARNING: " + w)
            warnings.append(w)
            info["warnings"] = warnings
        summary = dlog.summary()
    info.update({"dem": os.path.abspath(dem_path), "out": os.path.abspath(out_path),
                 "keepout_layers": {os.path.abspath(k): v for k, v in per.items()},
                 "buffer_m": buffer_m, "deltalog": os.path.abspath(db)})
    with open(out_path + ".json", "w") as fh:
        json.dump(info, fh, indent=1, default=float)
    with open(out_path + ".deltalog.md", "w") as fh:
        fh.write(summary)
        if warnings:
            fh.write("\n\n## Warnings\n\n" + "\n".join("- " + w for w in warnings))
    say("[boanngrid] wrote {}".format(out_path))
    return info
