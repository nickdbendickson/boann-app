"""Score a flood map against a reference: CSI, F1, MCC and the rest (Boann 14.13.0).

Adds no physics and changes no run. It reads a model's peak-depth grid (Boann's .max, or any
depth raster) and a reference, and counts hits, misses and false alarms three ways:

  cells      against a reference flood map (a satellite map, another model's depth grid);
  points     against labelled points (wet / dry marked from aerial photos or field visits);
  marks      against surveyed high-water marks: the model's value at each mark against the
             mark's depth (or, with a water-level grid such as .mxe, its water level),
             as RMSE, mean error, mean absolute error and correlation over the marks the
             model wets, and how many it leaves dry (after Chen et al. 2021, J. Hydrometeor.
             22, 1713: Hurricane Harvey scored at 50 USGS marks);
  buildings  against building footprints: a building is wet when any cell centre inside its
             footprint is wet (the cell under its first vertex when it is smaller than a cell),
             judged on the model grid and, for the reference, on the reference grid or a
             wet / dry field on each footprint.

Why more than CSI: CSI ignores the dry cells both maps agree on, so it rewards a map that wets
everything near the river, and it is low on a small flood even when the map is good. Following
Nikrou et al. (2025, ESS Open Archive preprint, doi:10.22541/essoar.175069446.66758607/v1), the
report adds F1 (the harmonic mean of hit rate and precision) and MCC (Matthews correlation,
which also counts the agreed dry cells and is fair when wet cells are few), and the hit rate /
precision pair that shows whether a map misses water or adds it. Building footprints score what
a hazard class turns on (structures reached), not area.

Definitions (TP hit, FP false alarm, FN miss, TN agreed dry):
  hit rate (TPR, POD) TP/(TP+FN)     miss rate (FNR) FN/(TP+FN)
  precision (PPV) TP/(TP+FP)         false alarm ratio (FAR) FP/(TP+FP)
  false positive rate (POFD) FP/(FP+TN)
  CSI TP/(TP+FP+FN)    F1 2TP/(2TP+FP+FN)    bias (TP+FP)/(TP+FN)
  MCC (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
  kappa (Cohen) (po - pe) / (1 - pe), po = (TP+TN)/n, pe = ((TP+FP)(TP+FN) + (FN+TN)(FP+TN))/n^2
A ratio whose denominator is zero is reported as None (not 0, which would read as a score).
Papers differ on "FAR": the Nikrou et al. tables use the false positive rate; here FAR is the
false alarm ratio and the false positive rate is POFD, both printed.

Grids: ESRI ASCII (.asc, Boann's .max and friends) is read without GDAL; any other raster
(GeoTIFF ...) needs GDAL. The two grids need not line up: the model is read at each reference
cell's centre (nearest cell), and only cells where the reference has data are scored, so a
satellite map that covers part of the run scores only that part. A --mask grid (any non-zero,
non-no-data cell) leaves cells out, such as permanent water. Point and footprint files are
GeoJSON in the grids' own coordinates (not longitude / latitude).

Command line:
  boann score MODEL [--ref REF] [--points PTS.geojson] [--buildings FOOTPRINTS.geojson]
              [--marks HWM.geojson --mark-field FIELD [--levels]]
              [--threshold 0.1] [--ref-threshold T] [--mask GRID] [--label FIELD]
              [--building-label FIELD] [--json OUT.json]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

DEFAULT_THRESHOLD = 0.1        # m: wet at a peak depth above this (the bench's csi_0.1m)
TRUE_WORDS = ("1", "true", "yes", "y", "wet", "flooded", "flood", "inundated", "t")
FALSE_WORDS = ("0", "false", "no", "n", "dry", "not flooded", "nonflooded", "non-flooded", "f")


# --- the counts and the scores ---------------------------------------------------------------

def contingency(model_wet, ref_wet, valid=None):
    """(TP, FP, FN, TN) of two boolean arrays of one shape, over `valid` (all when None)."""
    m = np.asarray(model_wet, bool)
    r = np.asarray(ref_wet, bool)
    if m.shape != r.shape:
        raise ValueError("model {} and reference {} differ in shape".format(m.shape, r.shape))
    if valid is not None:
        v = np.asarray(valid, bool)
        m, r = m[v], r[v]
    tp = int(np.count_nonzero(m & r))
    fp = int(np.count_nonzero(m & ~r))
    fn = int(np.count_nonzero(~m & r))
    tn = int(np.count_nonzero(~m & ~r))
    return tp, fp, fn, tn


def _ratio(a, b):
    return None if b == 0 else a / b


def metrics(tp, fp, fn, tn):
    """Every score of one contingency table (module docstring), as a dict."""
    tp, fp, fn, tn = (int(v) for v in (tp, fp, fn, tn))
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
        "tpr": _ratio(tp, tp + fn), "fnr": _ratio(fn, tp + fn),
        "ppv": _ratio(tp, tp + fp), "far": _ratio(fp, tp + fp),
        "pofd": _ratio(fp, fp + tn),
        "csi": _ratio(tp, tp + fp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "bias": _ratio(tp + fp, tp + fn),
        "mcc": None if den == 0 else (tp * tn - fp * fn) / math.sqrt(den),
        "kappa": _kappa(tp, fp, fn, tn),
    }


def _kappa(tp, fp, fn, tn):
    """Cohen's kappa: agreement beyond what two maps with these wet shares reach by chance."""
    n = tp + fp + fn + tn
    if n == 0:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return None if pe >= 1.0 else (po - pe) / (1.0 - pe)


def score(model_wet, ref_wet, valid=None):
    """metrics(contingency(...)): the shortcut for two boolean maps."""
    return metrics(*contingency(model_wet, ref_wet, valid))


# --- grids -----------------------------------------------------------------------------------

class Grid:
    """A north-up grid: values (NaN = no data), the top-left corner and the cell size (dx, dy)."""

    def __init__(self, a, x0, ytop, dx, dy=None, wkt="", path=""):
        self.a = np.asarray(a, np.float64)
        self.x0, self.ytop, self.dx = float(x0), float(ytop), float(dx)
        self.dy = float(dx if dy is None else dy)
        self.wkt, self.path = wkt, path

    @property
    def shape(self):
        return self.a.shape

    def centres(self):
        ny, nx = self.a.shape
        x = self.x0 + (np.arange(nx) + 0.5) * self.dx
        y = self.ytop - (np.arange(ny) + 0.5) * self.dy
        return x, y

    def index(self, x, y):
        """(row, col, inside) of the cells holding the points x, y (arrays)."""
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        c = np.floor((x - self.x0) / self.dx).astype(np.int64)
        r = np.floor((self.ytop - y) / self.dy).astype(np.int64)
        ny, nx = self.a.shape
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        return np.clip(r, 0, ny - 1), np.clip(c, 0, nx - 1), inside

    def sample(self, x, y):
        """Values at the points (nearest cell), NaN outside the grid."""
        r, c, inside = self.index(x, y)
        return np.where(inside, self.a[r, c], np.nan)

    def bounds(self):
        ny, nx = self.a.shape
        return self.x0, self.ytop - ny * self.dy, self.x0 + nx * self.dx, self.ytop


def read_grid(path, what="grid"):
    """A Grid from an ESRI ASCII file (no GDAL) or any raster GDAL opens."""
    if os.path.splitext(path)[1].lower() == ".asc" or _is_asc(path):
        from . import deckio as dio
        a, xll, yll, dx, nod = dio._load(what, dio._read_asc, path)
        a = np.asarray(a, np.float64)
        a = np.where(np.isfinite(a) & ~np.isclose(a, nod, atol=1e-4), a, np.nan)
        wkt = ""
        prj = os.path.splitext(path)[0] + ".prj"
        if os.path.isfile(prj):
            with open(prj, errors="replace") as f:
                wkt = f.read().strip()
        return Grid(a, xll, yll + a.shape[0] * dx, dx, wkt=wkt, path=path)
    gdal = _osgeo("gdal")
    if gdal is None:
        raise ValueError("the {} {} is not an ESRI ASCII grid, and reading other rasters needs "
                         "GDAL (osgeo), which is not installed".format(what, path))
    gs = _gdalsafe()
    if gs is None:
        raise ValueError("the {} {} is not an ESRI ASCII grid, and reading other rasters needs "
                         "Boann's grid package (boann/grid/gdalsafe.py) beside hydro".format(
                             what, path))
    try:
        ds = gs.open_raster(path)       # the package's one GDAL open: no process-wide mode
    except RuntimeError as e:
        raise ValueError("the {}: {}".format(what, e)) from None
    try:
        gt = ds.GetGeoTransform()
        if gt[2] != 0 or gt[4] != 0 or gt[5] >= 0:
            raise ValueError("the {} {} is rotated or not north-up; warp it first "
                             "(gdalwarp)".format(what, path))
        b = ds.GetRasterBand(1)
        a = b.ReadAsArray().astype(np.float64)
        nod = b.GetNoDataValue()
        if nod is not None:
            a = np.where(np.isclose(a, nod, atol=1e-4), np.nan, a)
        a = np.where(np.isfinite(a), a, np.nan)
        return Grid(a, gt[0], gt[3], gt[1], -gt[5], wkt=ds.GetProjection() or "", path=path)
    finally:
        ds = None


def _gdalsafe():
    """boann/grid/gdalsafe.py (every GDAL open in Boann goes through it), looked up at run time
    so the engine folder keeps its numpy-only imports; None when hydro is used without grid."""
    import importlib
    pkg = (__package__ or "").rpartition(".")[0]
    try:
        return importlib.import_module((pkg + "." if pkg else "") + "grid.gdalsafe")
    except ImportError:
        return None


def _osgeo(name):
    """osgeo.<name> when GDAL's Python bindings are installed, else None (GDAL is optional here:
    the engine folder needs only numpy, so it is looked up at run time)."""
    import importlib
    try:
        return importlib.import_module("osgeo." + name)
    except ImportError:
        return None


def _is_asc(path):
    try:
        with open(path, "rb") as f:
            head = f.read(64).lower()
        return head.lstrip().startswith(b"ncols")
    except OSError:
        return False


def _same_crs(a, b):
    """False only when both grids name a coordinate system and GDAL says they differ."""
    if not (a.wkt and b.wkt):
        return True
    osr = _osgeo("osr")
    if osr is None:
        return True
    sa, sb = osr.SpatialReference(), osr.SpatialReference()
    try:
        sa.ImportFromWkt(a.wkt)
        sb.ImportFromWkt(b.wkt)
    except Exception:                                            # noqa: unreadable .prj
        return True
    return bool(sa.IsSame(sb))


def wet(values, threshold):
    """Wet where a finite value is above the threshold (no data is dry)."""
    v = np.asarray(values, np.float64)
    return np.isfinite(v) & (v > threshold)


def score_cells(model, ref, threshold=DEFAULT_THRESHOLD, ref_threshold=None, mask=None):
    """Scores of `model` (Grid of depth) against `ref` (Grid) on the reference's cells that have
    data (and are not masked out). The model is read at each reference cell centre; reference
    cells beyond the model grid count as model-dry."""
    rt = threshold if ref_threshold is None else ref_threshold
    x, y = ref.centres()
    X, Y = np.meshgrid(x, y)
    m = model.sample(X, Y)
    valid = np.isfinite(ref.a)
    if mask is not None:
        k = mask.sample(X, Y)
        valid &= ~(np.isfinite(k) & (k != 0))
    out = score(wet(m, threshold), wet(ref.a, rt), valid)
    out["cell_area"] = ref.dx * ref.dy
    return out


# --- points and footprints (GeoJSON) ---------------------------------------------------------

def read_features(path):
    """[(geometry dict, properties dict)] of a GeoJSON file (FeatureCollection, Feature or a
    bare geometry)."""
    with open(path, encoding="utf-8") as f:
        g = json.load(f)
    return read_features_obj(g)


def read_features_obj(g):
    """read_features of an already-parsed GeoJSON object."""
    t = g.get("type")
    if t == "FeatureCollection":
        feats = g.get("features") or []
    elif t == "Feature":
        feats = [g]
    else:
        feats = [{"type": "Feature", "geometry": g, "properties": {}}]
    return [(ft.get("geometry"), ft.get("properties") or {}) for ft in feats if ft.get("geometry")]


def label(value):
    """True / False from a wet / dry field value, None when it says neither."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
        return value != 0
    if isinstance(value, str):
        s = value.strip().lower()
        if s in TRUE_WORDS:
            return True
        if s in FALSE_WORDS:
            return False
    return None


def _points(features):
    xs, ys, props = [], [], []
    for geom, p in features:
        t = geom.get("type")
        coords = geom.get("coordinates")
        pts = [coords] if t == "Point" else coords if t == "MultiPoint" else None
        if pts is None:
            raise ValueError("a point file holds a {} (points only)".format(t))
        for c in pts:
            xs.append(float(c[0]))
            ys.append(float(c[1]))
            props.append(p)
    return np.array(xs), np.array(ys), props


def _check_coords(xs, ys, grid, what):
    """Refuse longitude / latitude against a projected grid (the usual GeoJSON mix-up)."""
    if not len(xs):
        return
    x0, y0, x1, y1 = grid.bounds()
    lonlat = np.all(np.abs(xs) <= 180) and np.all(np.abs(ys) <= 90)
    grid_lonlat = abs(x0) <= 180 and abs(x1) <= 180 and abs(y0) <= 90 and abs(y1) <= 90
    if lonlat and not grid_lonlat:
        raise ValueError("the {} look like longitude / latitude but the grid is projected "
                         "({:.0f}..{:.0f}, {:.0f}..{:.0f}); write them in the grid's "
                         "coordinates (ogr2ogr -t_srs)".format(what, x0, x1, y0, y1))


def score_points(model, features, field, threshold=DEFAULT_THRESHOLD):
    """Scores of the model at labelled points (field = the wet / dry property). Points off the
    model grid or without a readable label are left out and counted."""
    xs, ys, props = _points(features)
    _check_coords(xs, ys, model, "points")
    lab = [label(p.get(field)) for p in props]
    known = np.array([v is not None for v in lab], bool)
    ref = np.array([bool(v) for v in lab], bool)
    _r, _c, inside = model.index(xs, ys)
    m = wet(model.sample(xs, ys), threshold)
    out = score(m, ref, known & inside)
    out["left_out_unlabelled"] = int(np.count_nonzero(~known))
    out["left_out_off_grid"] = int(np.count_nonzero(known & ~inside))
    return out


def score_marks(model, features, field, threshold=DEFAULT_THRESHOLD, levels=False):
    """The model against surveyed high-water marks: field = each mark's depth (m) or, with
    levels=True and a water-level grid (.mxe), its water level. A mark the model leaves dry
    (no value, or depth <= threshold when not levels) is counted, not scored; RMSE, mean
    error (model - mark), mean absolute error and Pearson correlation are over the rest."""
    xs, ys, props = _points(features)
    _check_coords(xs, ys, model, "marks")
    obs = []
    for p in props:
        v = p.get(field)
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = math.nan
        obs.append(f if math.isfinite(f) else math.nan)
    obs = np.array(obs, np.float64)
    _r, _c, inside = model.index(xs, ys)
    sim = model.sample(xs, ys)
    known = np.isfinite(obs)
    dry = known & inside & (~np.isfinite(sim) | ((sim <= threshold) if not levels else False))
    use = known & inside & ~dry
    d = sim[use] - obs[use]
    n = int(use.sum())
    cc = None
    if n >= 2 and np.std(sim[use]) > 0 and np.std(obs[use]) > 0:
        cc = float(np.corrcoef(sim[use], obs[use])[0, 1])
    return {"n": n, "rmse": float(np.sqrt(np.mean(d * d))) if n else None,
            "mean_error": float(np.mean(d)) if n else None,
            "mae": float(np.mean(np.abs(d))) if n else None, "cc": cc,
            "model_dry": int(dry.sum()), "levels": bool(levels),
            "left_out_unlabelled": int(np.count_nonzero(~known)),
            "left_out_off_grid": int(np.count_nonzero(known & ~inside))}


def report_marks(m):
    def f(v):
        return "n/a" if v is None else "{:.3f}".format(v)
    what = "water level" if m["levels"] else "depth"
    out = ["high-water marks ({}): {} scored, {} left dry by the model".format(
        what, m["n"], m["model_dry"]),
        "  RMSE {} m, mean error {} m (model - mark), MAE {} m, correlation {}".format(
            f(m["rmse"]), f(m["mean_error"]), f(m["mae"]), f(m["cc"]))]
    notes = ["{} {}".format(m[k], k.replace("left_out_", "left out: ").replace("_", " "))
             for k in ("left_out_off_grid", "left_out_unlabelled") if m.get(k)]
    if notes:
        out.append("  " + ", ".join(notes))
    return "\n".join(out)


def _rings(geom):
    """The outer and inner rings of a Polygon / MultiPolygon, as (outer, [holes]) per part."""
    t, c = geom.get("type"), geom.get("coordinates") or []
    if t == "Polygon":
        parts = [c]
    elif t == "MultiPolygon":
        parts = c
    else:
        raise ValueError("a footprint file holds a {} (polygons only)".format(t))
    out = []
    for p in parts:
        if not p:
            continue
        rings = [np.asarray([[float(v[0]), float(v[1])] for v in ring], np.float64) for ring in p]
        out.append((rings[0], rings[1:]))
    return out


def _in_ring(x, y, ring):
    """Even-odd point-in-polygon of the points x, y (arrays) in one ring."""
    inside = np.zeros(x.shape, bool)
    xa, ya = ring[:, 0], ring[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    for i in range(len(ring)):
        y1, y2 = ya[i], yb[i]
        if y1 == y2:
            continue
        cross = (y1 > y) != (y2 > y)
        xi = xa[i] + (y - y1) * (xb[i] - xa[i]) / (y2 - y1)
        inside ^= cross & (x < xi)
    return inside


def footprint_wet(grid, geom, threshold):
    """True when any cell centre inside the footprint is wet; a footprint holding no cell centre
    takes the cell under its first vertex. None when it lies entirely off the grid."""
    hit_any, seen = False, False
    for outer, holes in _rings(geom):
        if len(outer) < 3:
            continue
        xmin, ymin = outer.min(axis=0)
        xmax, ymax = outer.max(axis=0)
        ny, nx = grid.shape
        c0 = max(int(math.floor((xmin - grid.x0) / grid.dx - 0.5)), 0)
        c1 = min(int(math.ceil((xmax - grid.x0) / grid.dx - 0.5)), nx - 1)
        r0 = max(int(math.floor((grid.ytop - ymax) / grid.dy - 0.5)), 0)
        r1 = min(int(math.ceil((grid.ytop - ymin) / grid.dy - 0.5)), ny - 1)
        if c0 <= c1 and r0 <= r1:
            xc = grid.x0 + (np.arange(c0, c1 + 1) + 0.5) * grid.dx
            yc = grid.ytop - (np.arange(r0, r1 + 1) + 0.5) * grid.dy
            X, Y = np.meshgrid(xc, yc)
            ins = _in_ring(X, Y, outer)
            for h in holes:
                if len(h) >= 3:
                    ins &= ~_in_ring(X, Y, h)
            if ins.any():
                seen = True
                if wet(grid.a[r0:r1 + 1, c0:c1 + 1][ins], threshold).any():
                    return True
                continue
        r, c, inside = grid.index(outer[:1, 0], outer[:1, 1])
        if inside[0]:
            seen = True
            hit_any |= bool(wet(grid.a[r[0], c[0]], threshold))
    if hit_any:
        return True
    return False if seen else None


def score_buildings(model, features, threshold=DEFAULT_THRESHOLD, ref=None, ref_threshold=None,
                    field=None):
    """Scores over building footprints: the model's wet / dry against the reference grid's
    (same footprint rule) or each footprint's `field` label. Footprints off either grid, or with
    no readable label, are left out and counted."""
    if (ref is None) == (field is None):
        raise ValueError("score buildings against a reference grid or a label field (one)")
    rt = threshold if ref_threshold is None else ref_threshold
    allx = np.array([v[0] for g, _p in features for o, _h in _rings(g) for v in o[:1]])
    ally = np.array([v[1] for g, _p in features for o, _h in _rings(g) for v in o[:1]])
    _check_coords(allx, ally, model, "footprints")
    m, r, left = [], [], {"left_out_off_grid": 0, "left_out_unlabelled": 0}
    for geom, p in features:
        mw = footprint_wet(model, geom, threshold)
        if ref is not None:
            rw = footprint_wet(ref, geom, rt)
        else:
            rw = label(p.get(field))
            if rw is None:
                left["left_out_unlabelled"] += 1
                continue
        if mw is None or rw is None:
            left["left_out_off_grid"] += 1
            continue
        m.append(mw)
        r.append(rw)
    out = score(np.array(m, bool), np.array(r, bool))
    out.update(left)
    return out


# --- command line ----------------------------------------------------------------------------

ROWS = (("tpr", "hit rate (TPR)"), ("fnr", "miss rate (FNR)"), ("ppv", "precision (PPV)"),
        ("far", "false alarm ratio"), ("pofd", "false positive rate"), ("csi", "CSI"),
        ("f1", "F1"), ("mcc", "MCC"), ("kappa", "Cohen's kappa"),
        ("bias", "bias"))


def _fmt(v):
    return "  n/a" if v is None else "{:5.3f}".format(v)


def report(results):
    """The printed table of {kind: metrics}."""
    kinds = list(results)
    lines = ["{:<22s}".format("") + "".join("{:>12s}".format(k) for k in kinds)]
    for key in ("tp", "fp", "fn", "tn"):
        lines.append("{:<22s}".format(key.upper()) +
                     "".join("{:>12d}".format(results[k][key]) for k in kinds))
    for key, name in ROWS:
        lines.append("{:<22s}".format(name) +
                     "".join("{:>12s}".format(_fmt(results[k][key])) for k in kinds))
    for k in kinds:
        notes = ["{} {}".format(results[k][n], n.replace("left_out_", "left out: ").replace("_", " "))
                 for n in ("left_out_off_grid", "left_out_unlabelled") if results[k].get(n)]
        if notes:
            lines.append("{}: {}".format(k, ", ".join(notes)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="boann score",
        description="Score a peak-depth map against a reference flood map, labelled points "
                    "and/or building footprints (hit rate, precision, CSI, F1, MCC, kappa), "
                    "and against high-water marks (RMSE, mean error, correlation); see "
                    "hydro/score.py.")
    ap.add_argument("model", help="the model's peak depth grid (.max / .asc, or a GeoTIFF with GDAL)")
    ap.add_argument("--ref", help="reference flood map or depth grid; no-data cells are not scored")
    ap.add_argument("--points", help="GeoJSON points with a wet / dry field (--label)")
    ap.add_argument("--label", default="flooded",
                    help="the points' wet / dry field (default flooded; 1/0, true/false, wet/dry)")
    ap.add_argument("--buildings", help="GeoJSON building footprints (polygons)")
    ap.add_argument("--building-label",
                    help="judge footprints by this wet / dry field instead of the --ref grid")
    ap.add_argument("--marks", help="GeoJSON high-water marks with a depth (or level) field")
    ap.add_argument("--mark-field", default="depth_m",
                    help="the marks' observed depth field, m (default depth_m)")
    ap.add_argument("--levels", action="store_true",
                    help="the marks' field and the model grid are water levels (.mxe), "
                         "not depths")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="model wet above this depth, grid units (default 0.1 m)")
    ap.add_argument("--ref-threshold", type=float,
                    help="reference wet above this value (default --threshold; a 0/1 map "
                         "works with either)")
    ap.add_argument("--mask", help="grid of cells to leave out (non-zero), e.g. permanent water")
    ap.add_argument("--json", help="also write every score here")
    ns = ap.parse_args(argv)
    if not (ns.ref or ns.points or ns.buildings or ns.marks):
        ap.error("give --ref, --points, --buildings and/or --marks")
    if ns.buildings and not (ns.ref or ns.building_label):
        ap.error("--buildings needs --ref or --building-label")
    from .deckio import EngineError
    results = {}
    try:
        model = read_grid(ns.model, "model grid")
        ref = read_grid(ns.ref, "reference grid") if ns.ref else None
        if ref is not None and not _same_crs(model, ref):
            raise ValueError("the model and reference grids are in different coordinate "
                             "systems; warp one onto the other first (gdalwarp)")
        mask = read_grid(ns.mask, "mask grid") if ns.mask else None
        if ref is not None:
            results["cells"] = score_cells(model, ref, ns.threshold, ns.ref_threshold, mask)
        if ns.points:
            results["points"] = score_points(model, read_features(ns.points), ns.label,
                                             ns.threshold)
        if ns.buildings:
            feats = read_features(ns.buildings)
            if ns.building_label:
                results["buildings"] = score_buildings(model, feats, ns.threshold,
                                                       field=ns.building_label)
            else:
                results["buildings"] = score_buildings(model, feats, ns.threshold, ref=ref,
                                                       ref_threshold=ns.ref_threshold)
        marks = (score_marks(model, read_features(ns.marks), ns.mark_field, ns.threshold,
                             ns.levels) if ns.marks else None)
    except (EngineError, OSError, ValueError, RuntimeError) as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 1
    print("{} wet above {:g}".format(os.path.basename(ns.model), ns.threshold))
    if results:
        print(report(results))
    if marks is not None:
        print(report_marks(marks))
    if ns.json:
        out = {"model": ns.model, "threshold": ns.threshold, "results": results}
        if marks is not None:
            out["marks"] = marks
        with open(ns.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
