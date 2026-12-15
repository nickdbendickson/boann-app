"""Reading a finished run for the app: the peak grids as map layers, the gauge series, the mass
balance and the run record (run_run.json)."""
import csv
import json
import os

import numpy as np

from . import raster

# engine grid -> (layer key, title, units, colour ramp, show-from threshold); the GeoTIFF Boann
# writes beside each is read instead when it is there (binary: much faster than the text grid)
TIFS = {"run.max": "run_peak_depth.tif", "run.maxVc": "run_peak_speed.tif",
        "run.maxDV": "run_peak_depth_x_velocity.tif", "run.inittm": "run_arrival_time.tif",
        "run.mxe": "run_peak_wse.tif"}
_CACHE = {}


def read_grid(folder, fname):
    """A result grid, from its GeoTIFF when there is one, kept in memory until the file changes."""
    names = ([TIFS[fname]] if fname in TIFS else []) + [fname]
    for p in (os.path.join(folder, n) for n in names):
        if os.path.isfile(p):
            st = os.stat(p)
            key = (st.st_mtime_ns, st.st_size)
            hit = _CACHE.get(p)
            if hit and hit[0] == key:
                return hit[1]
            g = raster.read_dem(p) if p.lower().endswith(".tif") else raster.read_asc(p)
            if len(_CACHE) > 16:
                _CACHE.clear()
            _CACHE[p] = (key, g)
            return g
    raise FileNotFoundError(os.path.join(folder, fname))


def has_grid(folder, fname):
    return (os.path.isfile(os.path.join(folder, fname))
            or os.path.isfile(os.path.join(folder, TIFS.get(fname, "\0"))))
LAYERS = (
    ("run.max", "depth", "Peak depth", "m", "depth", 0.03),
    ("run.maxVc", "speed", "Peak speed", "m/s", "speed", 0.01),
    ("run.maxDV", "hazard", "Peak depth x velocity", "m2/s", "speed", 0.01),
    ("run.inittm", "arrival", "Arrival time", "h", "arrival", 0.0),
    ("run.mxe", "wse", "Peak water surface", "m", "depth", None),
)
# boann ensemble writes these beside the case, under results/ensemble/. A share is 0 to 1.
ENSEMBLE_LAYERS = (
    ("ensemble_peak_depth_p50.tif", "ens_p50", "Ensemble median peak depth", "m", "depth"),
    ("ensemble_peak_depth_p10.tif", "ens_p10", "Ensemble low (10th) peak depth", "m", "depth"),
    ("ensemble_peak_depth_p90.tif", "ens_p90", "Ensemble high (90th) peak depth", "m", "depth"),
    ("ensemble_peak_depth_max.tif", "ens_max", "Ensemble highest peak depth", "m", "depth"),
    ("ensemble_prob_0.3m.tif", "ens_prob", "Share of runs reaching 0.3 m", "1", "depth"),
    ("ensemble_hazard_max.tif", "ens_hmax", "Ensemble highest hazard class", "H1-H6", "classes"),
)


# Hazard classes H1-H6 from the combined hazard curves of Australian Rainfall and Runoff (2019),
# Book 6 chapter 7 (Smith et al. 2014): a cell is in the first class whose depth, speed and
# depth x speed limits it is within. Peak depth, peak speed and the peak of depth x speed (the
# engine's own track, so the product is taken at one time) are used.
HAZARD = (
    # class, depth max (m), speed max (m/s), depth x speed max (m2/s), colour, meaning
    (1, 0.3, 2.0, 0.3, (44, 160, 44), "Generally safe for people, vehicles and buildings"),
    (2, 0.5, 2.0, 0.6, (166, 217, 106), "Unsafe for small vehicles"),
    (3, 1.2, 2.0, 0.6, (255, 230, 80), "Unsafe for vehicles, children and the elderly"),
    (4, 2.0, 2.0, 1.0, (253, 141, 60), "Unsafe for people and vehicles"),
    (5, 4.0, 4.0, 4.0, (227, 26, 28), "Unsafe for people and vehicles; buildings need "
                                      "engineering design"),
    (6, None, None, None, (103, 0, 13), "Unsafe for people and vehicles; all buildings "
                                        "vulnerable to failure"),
)


def hazard_classes(depth, speed, dv):
    """Class 1-6 per cell (0 = dry, under 3 cm)."""
    d = np.nan_to_num(depth)
    v = np.nan_to_num(speed)
    p = np.nan_to_num(dv) if dv is not None else d * v
    out = np.full(d.shape, 6, dtype=np.uint8)
    for k, dm, vm, pm, _c, _t in reversed(HAZARD[:-1]):
        inside = (d <= dm) & (v <= vm) & (p <= pm)
        out[inside] = k
    out[d < 0.03] = 0
    return out


def _hazard(study):
    d = results_dir(study)
    if not (has_grid(d, "run.max") and has_grid(d, "run.maxVc")):
        return None
    depth = read_grid(d, "run.max")
    speed = read_grid(d, "run.maxVc").z
    dv = read_grid(d, "run.maxDV").z if has_grid(d, "run.maxDV") else None
    if speed.shape != depth.z.shape or (dv is not None and dv.shape != speed.shape):
        return None
    return depth, hazard_classes(depth.z, speed, dv)


def hazard_png(study):
    r = _hazard(study)
    if r is None:
        raise KeyError("hclass")
    cls, _step = raster.decimate(r[1], 1600)
    rgba = np.zeros(cls.shape + (4,), dtype=np.uint8)
    for k, _d, _v, _p, col, _t in HAZARD:
        rgba[cls == k] = col + (215,)
    return raster.png_bytes(rgba)


def ens_hazard_png(study):
    """The ensemble's highest-hazard-class map, painted with the categorical ARR 2019 class
    colours like the single-run hazard map, not a continuous depth ramp. The GeoTIFF holds the
    class per cell (0 dry, 1-6 = H1-H6)."""
    edir = os.path.join(results_dir(study), "ensemble")
    g = read_grid(edir, "ensemble_hazard_max.tif")
    cls, _step = raster.decimate(np.nan_to_num(g.z).round().astype(np.uint8), 1600)
    rgba = np.zeros(cls.shape + (4,), dtype=np.uint8)
    for k, _d, _v, _p, col, _t in HAZARD:
        rgba[cls == k] = col + (215,)
    return raster.png_bytes(rgba)


def hazard_summary(study):
    """[{class, colour, meaning, area_km2}] (area in the DEM's units squared times k^2)."""
    r = _hazard(study)
    if r is None:
        return None
    g, cls = r
    k = 1.0
    p = os.path.join(study.model, "app_frame.json")
    if os.path.isfile(p) and os.path.isfile(os.path.join(results_dir(study), "app_reframed.json")):
        with open(p, encoding="utf-8") as f:
            k = float(json.load(f).get("k", 1.0))
    cell_km2 = (g.dx * k) ** 2 / 1e6
    return [{"class": "H{}".format(c), "colour": "#%02x%02x%02x" % col, "meaning": t,
             "area_km2": float((cls == c).sum() * cell_km2)} for c, _d, _v, _p, col, t in HAZARD]


def write_hazard_tif(study):
    """run_hazard_class.tif (0 dry, 1-6 = H1-H6) beside the other products."""
    r = _hazard(study)
    if r is None:
        return None
    g, cls = r
    out = os.path.join(results_dir(study), "run_hazard_class.tif")
    hg = raster.Grid(cls.astype(np.float64), g.xll, g.yll, g.dx, g.epsg, g.units, g.geographic)
    raster.write_geotiff(out, hg)
    return out


def results_dir(study):
    return os.path.join(study.model, "results")


def has_results(folder):
    """A single run's peak grid, or an ensemble's median depth map, is there to show."""
    return (os.path.isfile(os.path.join(folder, "run.max"))
            or os.path.isfile(os.path.join(folder, "ensemble", "ensemble_peak_depth_p50.tif")))


def available(study):
    d = results_dir(study)
    out = []
    depth = None
    if has_grid(d, "run.max"):
        depth = read_grid(d, "run.max").z
    for fname, key, title, units, ramp, thr in LAYERS:
        if not has_grid(d, fname):
            continue
        g = read_grid(d, fname)
        v = g.z
        wet = np.isfinite(v)
        if depth is not None and depth.shape == v.shape:
            wet &= np.nan_to_num(depth) >= 0.03
        vals = v[wet]
        if key == "arrival":
            vals = vals[vals >= 0]
        if vals.size:
            lo = float(np.nanmin(vals)) if key in ("arrival", "wse") else 0.0
            hi = float(np.nanpercentile(vals, 98 if key != "arrival" else 100))
            mx = float(np.nanmax(vals))
        else:
            lo, hi, mx = 0.0, 1.0, 0.0
        out.append({"key": key, "title": title, "units": units, "ramp": ramp, "min": lo,
                    "max": max(hi, lo + 1e-6), "peak": mx,
                    "bounds": list(g.bounds)})
        if key == "speed" and has_grid(d, "run.max"):
            out.append({"key": "hclass", "title": "Hazard class (ARR 2019)", "units": "H1-H6",
                        "ramp": "classes", "min": 1, "max": 6, "peak": None,
                        "bounds": list(g.bounds),
                        "classes": [{"class": "H{}".format(c), "colour": "#%02x%02x%02x" % col,
                                     "meaning": t} for c, _d, _v, _p, col, t in HAZARD]})
    edir = os.path.join(d, "ensemble")
    for fname, key, title, units, ramp in ENSEMBLE_LAYERS:
        p = os.path.join(edir, fname)
        if not os.path.isfile(p):
            continue
        g = read_grid(edir, fname)
        if key == "ens_hmax":                       # a class grid (0 dry, 1-6), not a depth field
            cls = np.nan_to_num(g.z)
            out.append({"key": key, "title": title, "units": units, "ramp": "classes",
                        "min": 1, "max": 6, "peak": float(cls.max()) if cls.size else 0.0,
                        "bounds": list(g.bounds),
                        "classes": [{"class": "H{}".format(c), "colour": "#%02x%02x%02x" % col,
                                     "meaning": t} for c, _d, _v, _p, col, t in HAZARD]})
            continue
        v = g.z
        vals = v[np.isfinite(v)]
        if key != "ens_prob":
            vals = vals[vals >= 0.03] if vals.size else vals
        if vals.size:
            lo = 0.0
            hi = float(np.nanpercentile(vals, 98))
            mx = float(np.nanmax(vals))
        else:
            lo, hi, mx = 0.0, 1.0, 0.0
        if key == "ens_prob":
            lo, hi = 0.0, 1.0
        out.append({"key": key, "title": title, "units": units, "ramp": ramp, "min": lo,
                    "max": max(hi, lo + 1e-6), "peak": mx, "bounds": list(g.bounds)})
    return out


def layer_png(study, key):
    meta = dict((k, (f, ramp, thr)) for f, k, _t, _u, ramp, thr in LAYERS)
    ens = dict((k, (f, ramp)) for f, k, _t, _u, ramp in ENSEMBLE_LAYERS)
    if key == "hclass":
        return hazard_png(study)
    if key == "ens_hmax":
        return ens_hazard_png(study)
    if key in ens:
        fname, ramp = ens[key]
        edir = os.path.join(results_dir(study), "ensemble")
        g = read_grid(edir, fname)
        info = [m for m in available(study) if m["key"] == key][0]
        v = g.z
        if key != "ens_prob":
            v = np.where(np.nan_to_num(v) >= 0.03, v, np.nan)
        return raster.layer_png(v, ramp, info["min"], info["max"], threshold=None)
    if key not in meta:
        raise KeyError(key)
    fname, ramp, thr = meta[key]
    d = results_dir(study)
    g = read_grid(d, fname)
    v = g.z
    depth = read_grid(d, "run.max").z
    show = np.nan_to_num(depth) >= 0.03
    v = np.where(show, v, np.nan)
    if key == "arrival":
        v = np.where(v >= 0, v, np.nan)
    info = [m for m in available(study) if m["key"] == key][0]
    return raster.layer_png(v, ramp, info["min"], info["max"], threshold=None)


def value_at(study, x, y):
    """Every result's value at a map point, for the click-to-inspect box."""
    d = results_dir(study)
    out = {}
    depth = None
    if has_grid(d, "run.max"):
        depth = read_grid(d, "run.max").value_at(x, y)
    dry = depth is None or not np.isfinite(depth) or depth < 0.03
    for fname, key, title, units, _r, _t in LAYERS:
        if has_grid(d, fname):
            v = None if dry else read_grid(d, fname).value_at(x, y)
            out[key] = {"title": title, "units": units,
                        "value": None if v is None or not np.isfinite(v) or v < 0
                        else round(float(v), 3)}
    edir = os.path.join(d, "ensemble")
    for fname, key, title, units, _r in ENSEMBLE_LAYERS:
        if os.path.isfile(os.path.join(edir, fname)):
            v = read_grid(edir, fname).value_at(x, y)
            if key == "ens_hmax":                   # report the hazard class, not a bare number
                c = 0 if v is None or not np.isfinite(v) else int(round(float(v)))
                out[key] = {"title": title, "units": units,
                            "value": "H{}".format(c) if 1 <= c <= 6 else None}
            else:
                out[key] = {"title": title, "units": units,
                            "value": None if v is None or not np.isfinite(v) else round(float(v), 3)}
    if not dry and "speed" in out and out["speed"]["value"] is not None:
        dv = out.get("hazard", {}).get("value")
        c = int(hazard_classes(np.array([depth]), np.array([out["speed"]["value"]]),
                               None if dv is None else np.array([dv]))[0])
        out["hclass"] = {"title": "Hazard class", "units": "", "value": "H{}".format(c)
                         if c else None}
    return out


def gauges(study):
    p = os.path.join(results_dir(study), "run_points.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return None
    head = rows[0]
    ncol = len(head)

    def _cell(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan                           # "", "nan" or anything unparseable

    # pad/truncate each data row to the header width so a ragged or short row can't crash np.array
    grid = [[_cell(x) for x in r[:ncol]] + [np.nan] * (ncol - len(r)) for r in rows[1:]]
    data = np.array(grid, dtype=float)
    if data.ndim != 2 or data.shape[1] < 1:
        return None
    out = {"time_h": (data[:, 0] / 3600.0).round(4).tolist(), "series": {}}
    for i, h in enumerate(head[1:], 1):
        if h.endswith("_depth_m") or h.endswith("_speed_ms"):
            name, q = h.rsplit("_", 2)[0], h.rsplit("_", 2)[1]
            col = data[:, i]
            out["series"].setdefault(name, {})[q] = [None if not np.isfinite(v) else round(v, 4)
                                                     for v in col]
    return out


def _error_pct(raw):
    """The volume-error percent, or NaN when the cell cannot be read.

    NaN is what the report flags. Substituting 0 would show a perfect balance for a
    corrupt cell. A real 0 stays 0. float('nan') is truthy, so this must not use `or 0`.
    """
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("nan")


def mass(study):
    p = os.path.join(results_dir(study), "run_mass.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    # keep only rows where the three time-series columns are all present and numeric; a renamed
    # or truncated column then yields no points instead of a KeyError/ValueError
    good = []
    for r in rows:
        t, a, v = _f(r.get("time_s")), _f(r.get("wet_area_m2")), _f(r.get("volume_m3"))
        if t is not None and a is not None and v is not None:
            good.append((t, a, v))
    if not good:
        return None
    last = rows[-1]
    out = {"time_h": [t / 3600.0 for t, _a, _v in good],
           "area_km2": [a / 1e6 for _t, a, _v in good],
           "volume_m3": [v for _t, _a, v in good],
           "inflow_total_m3": _f(last.get("inflow_total_m3")) or 0,
           "outflow_total_m3": _f(last.get("outflow_total_m3")) or 0,
           "rain_total_m3": _f(last.get("rain_total_m3")) or 0,
           "error_pct": _error_pct(last.get("cumulative_error_pct"))}
    return out


def record(study):
    p = os.path.join(results_dir(study), "run_run.json")
    ens = os.path.join(results_dir(study), "ensemble", "ensemble.json")
    if not os.path.isfile(p):
        if os.path.isfile(ens):
            try:
                with open(ens, encoding="utf-8") as f:
                    r = json.load(f)
            except (ValueError, OSError):           # truncated or unreadable: still an ensemble
                return {"ensemble": True}
            if not isinstance(r, dict):
                return {"ensemble": True}
            m = r.get("members")                    # a count (int) or the member list
            n = (m if isinstance(m, int) and not isinstance(m, bool)
                 else len(m) if isinstance(m, (list, tuple)) else None)
            return {"solver": r.get("solver"), "members": n, "ensemble": True}
        return None
    with open(p, encoding="utf-8") as f:
        r = json.load(f)
    keep = {}
    for k in ("boann_version", "solver", "solver_version", "device", "backend", "crs",
              "warnings", "started", "finished", "wall_s", "mass_balance", "command", "losses"):
        if k in r:
            keep[k] = r[k]
    keep["outputs"] = [os.path.basename(o.get("path", "")) for o in r.get("outputs", [])]
    return keep


def files(study):
    d = results_dir(study)
    if not os.path.isdir(d):
        return []
    out = []
    names = []
    for n in os.listdir(d):
        p = os.path.join(d, n)
        if os.path.isfile(p) and not n.startswith("app_"):
            names.append((n, p))
    edir = os.path.join(d, "ensemble")
    if os.path.isdir(edir):
        for n in os.listdir(edir):
            p = os.path.join(edir, n)
            if os.path.isfile(p) and (n.endswith(".tif") or n == "ensemble.json"):
                names.append((n, p))
    for n, p in names:
        ext = os.path.splitext(n)[1].lower()
        out.append({"name": n, "bytes": os.path.getsize(p),
                    "kind": "product" if ext in PRODUCT_EXT else "engine"})
    # the GeoTIFF / GeoJSON / CSV products first, then the engine's own grids and logs
    out.sort(key=lambda f: (f["kind"] != "product", f["name"]))
    return out


PRODUCT_EXT = (".tif", ".geojson", ".csv", ".json", ".nc")
