"""Reading a finished run for the app: the peak grids as map layers, the gauge series, the mass
balance and the run record (run_run.json)."""
import csv
import json
import os

import numpy as np

from . import raster

# engine grid -> (layer key, title, units, colour ramp, show-from threshold)
LAYERS = (
    ("run.max", "depth", "Peak depth", "m", "depth", 0.03),
    ("run.maxVc", "speed", "Peak speed", "m/s", "speed", 0.01),
    ("run.maxDV", "hazard", "Peak depth x velocity", "m2/s", "speed", 0.01),
    ("run.inittm", "arrival", "Arrival time", "h", "arrival", 0.0),
    ("run.mxe", "wse", "Peak water surface", "m", "depth", None),
)


def results_dir(study):
    return os.path.join(study.model, "results")


def available(study):
    d = results_dir(study)
    out = []
    depth = None
    p = os.path.join(d, "run.max")
    if os.path.isfile(p):
        depth = raster.read_asc(p).z
    for fname, key, title, units, ramp, thr in LAYERS:
        p = os.path.join(d, fname)
        if not os.path.isfile(p):
            continue
        g = raster.read_asc(p)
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
    return out


def layer_png(study, key):
    meta = dict((k, (f, ramp, thr)) for f, k, _t, _u, ramp, thr in LAYERS)
    if key not in meta:
        raise KeyError(key)
    fname, ramp, thr = meta[key]
    d = results_dir(study)
    g = raster.read_asc(os.path.join(d, fname))
    v = g.z
    depth = raster.read_asc(os.path.join(d, "run.max")).z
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
    p = os.path.join(d, "run.max")
    if os.path.isfile(p):
        depth = raster.read_asc(p).value_at(x, y)
    dry = depth is None or not np.isfinite(depth) or depth < 0.03
    for fname, key, title, units, _r, _t in LAYERS:
        p = os.path.join(d, fname)
        if os.path.isfile(p):
            v = None if dry else raster.read_asc(p).value_at(x, y)
            out[key] = {"title": title, "units": units,
                        "value": None if v is None or not np.isfinite(v) or v < 0
                        else round(v, 3)}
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
    data = np.array([[float(x) if x not in ("", "nan") else np.nan for x in r]
                     for r in rows[1:]])
    out = {"time_h": (data[:, 0] / 3600.0).round(4).tolist(), "series": {}}
    for i, h in enumerate(head[1:], 1):
        if h.endswith("_depth_m") or h.endswith("_speed_ms"):
            name, q = h.rsplit("_", 2)[0], h.rsplit("_", 2)[1]
            col = data[:, i]
            out["series"].setdefault(name, {})[q] = [None if not np.isfinite(v) else round(v, 4)
                                                     for v in col]
    return out


def mass(study):
    p = os.path.join(results_dir(study), "run_mass.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    last = rows[-1]
    return {"time_h": [float(r["time_s"]) / 3600.0 for r in rows],
            "area_km2": [float(r["wet_area_m2"]) / 1e6 for r in rows],
            "volume_m3": [float(r["volume_m3"]) for r in rows],
            "inflow_total_m3": float(last.get("inflow_total_m3") or 0),
            "outflow_total_m3": float(last.get("outflow_total_m3") or 0),
            "rain_total_m3": float(last.get("rain_total_m3") or 0),
            "error_pct": float(last.get("cumulative_error_pct") or 0)}


def record(study):
    p = os.path.join(results_dir(study), "run_run.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        r = json.load(f)
    keep = {}
    for k in ("boann_version", "solver", "solver_version", "device", "backend", "crs",
              "warnings", "started", "finished", "wall_s", "mass_balance", "command"):
        if k in r:
            keep[k] = r[k]
    keep["outputs"] = [os.path.basename(o.get("path", "")) for o in r.get("outputs", [])]
    return keep


def files(study):
    d = results_dir(study)
    if not os.path.isdir(d):
        return []
    out = []
    for n in os.listdir(d):
        p = os.path.join(d, n)
        if os.path.isfile(p) and not n.startswith("app_"):
            ext = os.path.splitext(n)[1].lower()
            out.append({"name": n, "bytes": os.path.getsize(p),
                        "kind": "product" if ext in PRODUCT_EXT else "engine"})
    # the GeoTIFF / GeoJSON / CSV products first, then the engine's own grids and logs
    out.sort(key=lambda f: (f["kind"] != "product", f["name"]))
    return out


PRODUCT_EXT = (".tif", ".geojson", ".csv", ".json", ".nc")
