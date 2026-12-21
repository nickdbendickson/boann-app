"""What the dock and the Processing tools share: the app's own code (study, checks, engine,
results, report) from lib/, plus the QGIS side: layers to study inputs, and results back to
styled layers.

lib/ holds a copy of the app (boann_app/), the Boann engine it was tested with (vendor/boann/,
with CPU kernels prebuilt for Windows, macOS and Linux) and BOANN.lock, put there by
tools/build_qgis_plugin.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
if os.path.isdir(LIB) and LIB not in sys.path:
    sys.path.insert(0, LIB)

from qgis.core import (QgsColorRampShader, QgsCoordinateReferenceSystem,  # noqa: E402
                       QgsCoordinateTransform, QgsPalettedRasterRenderer,
                       QgsPointXY, QgsProject, QgsRasterFileWriter, QgsRasterLayer,
                       QgsRasterPipe, QgsRasterShader, QgsRectangle,
                       QgsSingleBandPseudoColorRenderer, QgsVectorLayer, QgsWkbTypes)
from qgis.PyQt.QtGui import QColor  # noqa: E402

from boann_app import checks, engine, raster, report, results  # noqa: E402,F401
from boann_app.study import (PRESETS, Study, StudyError, breach_series, safe_name,  # noqa: E402,F401
                             BREAKLINE_SOLVERS, BRIDGE_SOLVERS, CULVERT_SOLVERS,
                             STRUCTURE_SOLVERS, new_study_id, rain_block, rain_block_of,
                             rain_depth_m, solver_phrase)
from boann_app.version import APP_VERSION  # noqa: E402,F401

WORKSPACE = os.path.join(os.path.expanduser("~"), "Boann Studies")
READABLE = (".tif", ".tiff", ".asc")


def finish(study):
    """After a run: outputs back on a feet DEM's grid, the hazard grid, the PDF report."""
    from boann_app.server import _finish
    _finish(study)


# ------------------------------------------------------------------ inputs from layers

def dem_file(layer, folder, extent=None, margin=0.05):
    """A DEM file the app can read for raster layer `layer`: the layer's own file when the app
    reads it (a GeoTIFF / ASCII grid), else (a VRT, a JPEG-compressed or very large file, a web
    layer) the layer written as a GeoTIFF into the study's inputs/, cut to `extent` (layer CRS)
    plus a margin when given."""
    src = layer.source()
    if os.path.isfile(src) and src.lower().endswith(READABLE):
        try:
            raster.read_dem(src)
            return src
        except (raster.RasterError, OSError, ValueError, MemoryError):
            pass
    inputs = os.path.join(folder, "inputs")
    os.makedirs(inputs, exist_ok=True)
    out = os.path.join(inputs, safe_name(layer.name(), "dem") + "_qgis.tif")
    prov = layer.dataProvider()
    full = layer.extent()
    if extent is not None:
        m = margin * max(extent.width(), extent.height())
        ext = QgsRectangle(extent.xMinimum() - m, extent.yMinimum() - m, extent.xMaximum() + m,
                           extent.yMaximum() + m).intersect(full)
    else:
        ext = full
    px = layer.rasterUnitsPerPixelX()
    py = layer.rasterUnitsPerPixelY() or px
    ncols = max(2, int(round(ext.width() / px)))
    nrows = max(2, int(round(ext.height() / py)))
    if ncols * nrows > 150_000_000:
        raise StudyError("the area holds {:,} DEM cells; draw a smaller area".format(ncols * nrows))
    pipe = QgsRasterPipe()
    if not pipe.set(prov.clone()):
        raise StudyError("QGIS could not read the DEM layer {}".format(layer.name()))
    w = QgsRasterFileWriter(out)
    w.setOutputFormat("GTiff")
    err = w.writeRaster(pipe, ncols, nrows, ext, layer.crs())
    if err != 0:
        raise StudyError("QGIS could not write the DEM to {} (error {})".format(out, err))
    return out


def to_dem_crs(dem_crs, src_crs, x, y):
    if src_crs == dem_crs:
        return x, y
    # One side has a CRS and the other does not: we cannot place the point. Refuse rather than
    # silently treat the layer's coordinates as if they were already in the DEM's system, which
    # would put structures and gauges in the wrong place with no warning.
    if not src_crs.isValid() or not dem_crs.isValid():
        raise StudyError("a layer has no coordinate system set; give the DEM and the input "
                         "layers a CRS so their points can be placed on the DEM")
    t = QgsCoordinateTransform(src_crs, dem_crs, QgsProject.instance())
    p = t.transform(QgsPointXY(x, y))
    return p.x(), p.y()


def _field(f, names, default=None):
    flds = [n.name().lower() for n in f.fields()]
    for n in names:
        if n in flds:
            v = f.attribute(f.fields().indexFromName(f.fields()[flds.index(n)].name()))
            if v is not None and str(v) not in ("", "NULL"):
                return v
    return default


def _crs(layer):
    """A layer's or a Processing feature source's CRS."""
    return layer.sourceCrs() if hasattr(layer, "sourceCrs") else layer.crs()


def _ends(f, dem_crs, layer_crs):
    g = f.geometry()
    if g.isEmpty() or g.type() != QgsWkbTypes.LineGeometry:
        return None
    pts = []
    for part in (g.asMultiPolyline() if g.isMultipart() else [g.asPolyline()]):
        pts.extend(part)
    if len(pts) < 2:
        return None
    a = to_dem_crs(dem_crs, layer_crs, pts[0].x(), pts[0].y())
    b = to_dem_crs(dem_crs, layer_crs, pts[-1].x(), pts[-1].y())
    return a, b


def culverts_from(layer, dem_crs):
    """Culverts from a line layer: each line drawn from the upstream end to the downstream end.
    Fields used when present (any case): name, shape (box|pipe), span, rise (or diameter),
    barrels, inv_up, inv_dn, n, inlet, blocked (share 0-0.9, or percent above 1), block_method
    (area|energy). Sizes and inverts in metres."""
    out = []
    if layer is None:
        return out
    for i, f in enumerate(layer.getFeatures()):
        e = _ends(f, dem_crs, _crs(layer))
        if e is None:
            continue
        (x1, y1), (x2, y2) = e
        rise = _field(f, ("rise", "diameter", "height"), 1.0)
        out.append({"name": str(_field(f, ("name", "id"), "culvert{}".format(i + 1))),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "shape": str(_field(f, ("shape",), "pipe")).lower(),
                    "span": _field(f, ("span", "width"), rise), "rise": rise,
                    "barrels": _field(f, ("barrels",), 1), "inv_up": _field(f, ("inv_up",)),
                    "inv_dn": _field(f, ("inv_dn",)), "n": _field(f, ("n", "mannings_n")),
                    "inlet": str(_field(f, ("inlet",), "") or ""),
                    "blocked": _share(_field(f, ("blocked", "blockage", "br"), 0)),
                    "block_method": str(_field(f, ("block_method", "bm"), "area") or "area")})
    return out


def _share(v):
    try:
        v = float(v or 0)
    except (TypeError, ValueError):
        return 0.0
    return v / 100.0 if v > 1 else v


def bridges_from(layer, dem_crs):
    """Bridges from a line layer: each line along the upstream deck edge, abutment to
    abutment. Fields used when present: name, deck_top, low_chord, piers, pier_width (m)."""
    out = []
    if layer is None:
        return out
    for i, f in enumerate(layer.getFeatures()):
        e = _ends(f, dem_crs, _crs(layer))
        if e is None:
            continue
        (x1, y1), (x2, y2) = e
        out.append({"name": str(_field(f, ("name", "id"), "bridge{}".format(i + 1))),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "deck_top": _field(f, ("deck_top",)), "low_chord": _field(f, ("low_chord",)),
                    "piers": _field(f, ("piers",), 0), "pier_width": _field(f, ("pier_width",))})
    return out


def breaklines_from(layer, dem_crs):
    """Breaklines from a line layer: each line along the top of a road or rail fill, a levee or
    a dam crest. Field used when present: crest_z (m; empty = the highest ground across the line
    from the DEM). A multi-part line becomes one breakline per part."""
    out = []
    if layer is None:
        return out
    lcrs = _crs(layer)
    for i, f in enumerate(layer.getFeatures()):
        g = f.geometry()
        if g.isEmpty() or g.type() != QgsWkbTypes.LineGeometry:
            continue
        parts = g.asMultiPolyline() if g.isMultipart() else [g.asPolyline()]
        name = str(_field(f, ("name", "id"), "breakline{}".format(i + 1)))
        for j, part in enumerate(parts):
            if len(part) < 2:
                continue
            pts = [list(to_dem_crs(dem_crs, lcrs, p.x(), p.y())) for p in part]
            out.append({"name": name if len(parts) == 1 else "{}_{}".format(name, j + 1),
                        "pts": pts, "crest_z": _field(f, ("crest_z", "crest"))})
    return out


def structures_from(layer, dem_crs):
    """Weirs, roads, gates and pumps from a line layer. The type field is weir, road, gate or
    pump. Other fields, when present: crest_z, c, n, culvert (a road), sill, opening, width
    (a gate), on, off, q, radius (a pump). A line with no known type is left out."""
    out = []
    if layer is None:
        return out
    lcrs = _crs(layer)
    for i, f in enumerate(layer.getFeatures()):
        g = f.geometry()
        if g.isEmpty() or g.type() != QgsWkbTypes.LineGeometry:
            continue
        kind = str(_field(f, ("type", "kind"), "") or "").strip().lower()
        if kind not in ("weir", "road", "gate", "pump"):
            continue
        parts = g.asMultiPolyline() if g.isMultipart() else [g.asPolyline()]
        name = str(_field(f, ("name", "id"), "{}{}".format(kind, i + 1)))
        for j, part in enumerate(parts):
            if len(part) < 2:
                continue
            pts = [list(to_dem_crs(dem_crs, lcrs, p.x(), p.y())) for p in part]
            d = {"name": name if len(parts) == 1 else "{}_{}".format(name, j + 1),
                 "kind": kind, "pts": pts,
                 "crest_z": _field(f, ("crest_z", "crest")),
                 "c": _field(f, ("c", "coefficient")), "n": _field(f, ("n",)),
                 "culvert": _field(f, ("culvert",)), "sill": _field(f, ("sill",)),
                 "opening": _field(f, ("opening",), 1.0 if kind == "gate" else None),
                 "width": _field(f, ("width",)), "on": _field(f, ("on", "on_level")),
                 "off": _field(f, ("off", "off_level")), "q": _field(f, ("q", "flow")),
                 "radius": _field(f, ("radius",))}
            out.append(d)
    return out


def points_from(layer, dem_crs, prefix="gauge"):
    out = []
    if layer is None:
        return out
    for i, f in enumerate(layer.getFeatures()):
        g = f.geometry()
        if g.isEmpty():
            continue
        p = g.centroid().asPoint()
        x, y = to_dem_crs(dem_crs, _crs(layer), p.x(), p.y())
        out.append({"name": str(_field(f, ("name", "id"), "{}{}".format(prefix, i + 1))),
                    "x": x, "y": y})
    return out


# ------------------------------------------------------------------ results as layers

RAMPS = {
    "depth": ["#c6e9fa", "#6baed6", "#3182bd", "#08306b"],
    "speed": ["#fff5b4", "#feb24c", "#f03b20", "#800026"],
    "arrival": ["#a50026", "#f46d43", "#fee090", "#e0f3f8"],
}


def _pseudo(layer, ramp, vmin, vmax, clip_below=None):
    cols = RAMPS[ramp]
    items = []
    for k, c in enumerate(cols):
        v = vmin + (vmax - vmin) * k / (len(cols) - 1)
        items.append(QgsColorRampShader.ColorRampItem(v, QColor(c), "{:.2f}".format(v)))
    sh = QgsColorRampShader(vmin, vmax)
    sh.setColorRampType(QgsColorRampShader.Interpolated)
    sh.setColorRampItemList(items)
    sh.setClip(False)
    rs = QgsRasterShader()
    rs.setRasterShaderFunction(sh)
    r = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, rs)
    r.setClassificationMin(vmin)
    r.setClassificationMax(vmax)
    layer.setRenderer(r)
    if clip_below is not None:
        # cells below the threshold drawn clear
        from qgis.core import QgsRasterTransparency
        tr = QgsRasterTransparency()
        px = QgsRasterTransparency.TransparentSingleValuePixel()
        px.min, px.max, px.percentTransparent = -1e30, clip_below, 100.0
        tr.setTransparentSingleValuePixelList([px])
        r.setRasterTransparency(tr)
    layer.setOpacity(0.85)


def load_results(study, project=None):
    """The run's products as layers in a group named after the study (replacing an earlier
    group of the same name). Returns the group."""
    project = project or QgsProject.instance()
    d = results.results_dir(study)
    root = project.layerTreeRoot()
    name = "Boann: " + study.cfg["name"]
    old = root.findGroup(name)
    if old is not None:
        root.removeChildNode(old)
    group = root.insertGroup(0, name)
    meta = {m["key"]: m for m in results.available(study)}
    want = [("run_arrival_time.tif", "Arrival time (h)", "arrival", "arrival", d),
            ("run_peak_speed.tif", "Peak speed (m/s)", "speed", "speed", d),
            ("run_peak_depth.tif", "Peak depth (m)", "depth", "depth", d),
            ("ensemble_peak_depth_p50.tif", "Ensemble median peak depth (m)", "ens_p50", "depth",
             os.path.join(d, "ensemble")),
            ("ensemble_prob_0.3m.tif", "Share of runs reaching 0.3 m", "ens_prob", "depth",
             os.path.join(d, "ensemble"))]
    hz = os.path.join(d, "run_hazard_class.tif")
    if os.path.isfile(hz):
        lyr = QgsRasterLayer(hz, "Hazard class (ARR 2019)")
        if lyr.isValid():
            classes = [QgsPalettedRasterRenderer.Class(c, QColor(*col), "H{} {}".format(c, t))
                       for c, _d, _v, _p, col, t in results.HAZARD]
            lyr.setRenderer(QgsPalettedRasterRenderer(lyr.dataProvider(), 1, classes))
            lyr.setOpacity(0.85)
            project.addMapLayer(lyr, False)
            group.addLayer(lyr)
            group.findLayer(lyr.id()).setItemVisibilityChecked(False)
    for fname, title, key, ramp, folder in want:
        p = os.path.join(folder, fname)
        if not os.path.isfile(p) or key not in meta:
            continue
        lyr = QgsRasterLayer(p, title)
        if not lyr.isValid():
            continue
        m = meta[key]
        _pseudo(lyr, ramp, m["min"], m["max"],
                clip_below=0.03 if key in ("depth", "ens_p50") else None)
        project.addMapLayer(lyr, False)
        group.addLayer(lyr)
        if key != "depth":
            group.findLayer(lyr.id()).setItemVisibilityChecked(False)
    ext = os.path.join(d, "run_extent.geojson")
    if os.path.isfile(ext):
        v = QgsVectorLayer(ext, "Flood extent", "ogr")
        if v.isValid():
            sym = v.renderer().symbol()
            sym.setColor(QColor(0, 0, 0, 0))
            try:
                sym.symbolLayer(0).setStrokeColor(QColor("#08306b"))
                sym.symbolLayer(0).setStrokeWidth(0.4)
            except AttributeError:
                pass
            project.addMapLayer(v, False)
            group.insertLayer(0, v)
    return group


def crs_of(study):
    g = study.source_dem()
    if g.epsg:
        return QgsCoordinateReferenceSystem("EPSG:{}".format(g.epsg))
    if g.wkt:
        return QgsCoordinateReferenceSystem.fromWkt(g.wkt)
    return QgsCoordinateReferenceSystem()
