"""A study: one folder holding what the person set up (study.json), the model Boann runs
(model/: dem.asc, run.bci, run.bdy, storm.rain, points.csv and case.toml) and its results
(model/results/). The TOML case is the record: `boann run model/case.toml` repeats any app run.

study.json
    name, dem (the source DEM's path), area ([xmin, ymin, xmax, ymax] or None = whole DEM),
    preset (screen / everyday / final), cell (m, or None = the preset's), solver (None = the
    preset's), roughness, hours, edges ("NSEW" = water leaves at every edge),
    inflows [{name, x, y, series: [[hour, m3/s], ...]}], rain ([[hour, mm/h], ...] or None),
    gauges [{name, x, y}], z_units ("auto", "m" or "ft": the DEM's height units)

Points and the study area are kept in the DEM's own coordinates. A DEM in feet is run in metres:
the model's grid is the DEM's grid with its coordinates and heights times the foot (Boann's
physics is in metres), and when the run ends every output is put back on the DEM's feet grid
(reframe_results), so the GeoTIFFs and GeoJSON sit where the DEM does. Depths, levels and
speeds stay in metres.
"""
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time

import numpy as np

from . import raster

PRESETS = {
    # the 12-07 recommended settings: a quick screen, an everyday run, a final (record) run
    "screen": {"label": "Screen", "solver": "acc", "cell": 10.0,
               "about": "Quick look. Local-inertial (ACC) on 10 m cells."},
    "everyday": {"label": "Everyday", "solver": "acc", "cell": 4.0,
                 "about": "Most studies. Local-inertial (ACC) on 4 m cells."},
    "final": {"label": "Final", "solver": "fv", "cell": 4.0,
              "about": "Record runs. Shock-capturing finite volume (FV1) on 4 m cells."},
}
SOLVERS = ("acc", "fv", "fv2", "dg2", "nit")
DEFAULTS = {"name": "New study", "dem": None, "area": None, "preset": "everyday", "cell": None,
            "solver": None, "roughness": 0.05, "hours": 24.0, "edges": "NSEW", "inflows": [],
            "rain": None, "gauges": [], "z_units": "auto"}


class StudyError(ValueError):
    pass


def safe_name(s, fallback="p"):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s or "")).strip("_")
    return s[:40] or fallback


def breach_series(peak_cms, time_to_peak_h, duration_h, base_cms=0.0):
    """A simple breach outflow hydrograph: rises in a straight line to the peak, then falls on a
    curve to the base flow at the end. [[hour, m3/s], ...]."""
    peak, tp, d = float(peak_cms), float(time_to_peak_h), float(duration_h)
    if peak <= 0 or tp <= 0 or d <= tp:
        raise StudyError("a breach needs a peak above 0 and a duration longer than the time to peak")
    out = [[0.0, base_cms], [tp, peak]]
    for k in range(1, 9):
        f = k / 8.0
        out.append([tp + f * (d - tp), base_cms + (peak - base_cms) * (1.0 - f) ** 2])
    return [[round(t, 4), round(q, 3)] for t, q in out]


class Study(object):
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.model = os.path.join(self.folder, "model")
        self.cfg = dict(DEFAULTS)
        p = os.path.join(self.folder, "study.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                self.cfg.update(json.load(f))
        self._dem = None
        self._dem_key = None
        self.lock = threading.RLock()

    # ------------------------------------------------------------ settings

    def save(self):
        # the page can send two changes at once: one writer at a time, each with its own temp file
        with self.lock:
            os.makedirs(self.folder, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".study-", suffix=".json", dir=self.folder)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, indent=2)
            os.replace(tmp, os.path.join(self.folder, "study.json"))

    def update(self, changes):
        """Take the person's changes, checking each value's kind (not yet whether it makes
        sense: that is checks.py)."""
        c = dict(self.cfg)
        for k, v in (changes or {}).items():
            if k not in DEFAULTS:
                raise StudyError("unknown setting {!r}".format(k))
            c[k] = v
        if c["preset"] not in PRESETS:
            raise StudyError("preset must be one of {}".format(", ".join(PRESETS)))
        if c["solver"] not in (None, "") and c["solver"] not in SOLVERS:
            raise StudyError("solver must be one of {}".format(", ".join(SOLVERS)))
        for k in ("roughness", "hours"):
            c[k] = _number(c[k], k)
        if c["cell"] not in (None, ""):
            c["cell"] = _number(c["cell"], "cell")
        else:
            c["cell"] = None
        if c["solver"] == "":
            c["solver"] = None
        if c["area"] is not None:
            a = [_number(v, "area") for v in c["area"]]
            if len(a) != 4 or a[2] <= a[0] or a[3] <= a[1]:
                raise StudyError("the study area must be xmin, ymin, xmax, ymax")
            c["area"] = a
        c["edges"] = "".join(e for e in "NSEW" if e in str(c["edges"] or "").upper())
        inflows = []
        for i, q in enumerate(c["inflows"] or []):
            series = [[_number(t, "inflow hour"), _number(v, "inflow")] for t, v in q["series"]]
            if len(series) < 2:
                raise StudyError("inflow {} needs at least two points".format(i + 1))
            inflows.append({"name": safe_name(q.get("name"), "inflow{}".format(i + 1)),
                            "x": _number(q["x"], "x"), "y": _number(q["y"], "y"),
                            "series": series, "kind": q.get("kind", "hydrograph"),
                            "breach": q.get("breach")})
        c["inflows"] = inflows
        if c["rain"]:
            c["rain"] = [[_number(t, "rain hour"), _number(v, "rain")] for t, v in c["rain"]]
        else:
            c["rain"] = None
        gauges = []
        for i, g in enumerate(c["gauges"] or []):
            gauges.append({"name": safe_name(g.get("name"), "g{}".format(i + 1)),
                           "x": _number(g["x"], "x"), "y": _number(g["y"], "y")})
        c["gauges"] = gauges
        c["name"] = str(c["name"] or "Study")[:120]
        if c["z_units"] not in ("auto", "m", "ft"):
            raise StudyError("height units must be auto, m or ft")
        self.cfg = c

    @property
    def solver(self):
        return self.cfg["solver"] or PRESETS[self.cfg["preset"]]["solver"]

    @property
    def cell(self):
        """The model's cell size in metres: the one asked for, else the preset's, never finer
        than the DEM."""
        want = self.cfg["cell"] or PRESETS[self.cfg["preset"]]["cell"]
        g = self.source_dem() if self.cfg["dem"] else None
        if g is not None and g.dx * self.k > want:
            return g.dx * self.k
        return float(want)

    @property
    def k(self):
        """Metres in one of the DEM's horizontal units (1 for a DEM in metres)."""
        if not self.cfg["dem"]:
            return 1.0
        return raster.to_metres(self.source_dem().units)

    @property
    def zk(self):
        """Metres in one of the DEM's height units: as the person set it, else the horizontal
        units' (a state-plane feet DEM has heights in feet)."""
        z = self.cfg.get("z_units", "auto")
        if z == "m":
            return 1.0
        if z == "ft":
            u = self.source_dem().units if self.cfg["dem"] else None
            return raster.to_metres(u if raster.is_feet(u) else "ftUS")
        return self.k

    # ------------------------------------------------------------ the DEM

    def source_dem(self):
        path = self.cfg["dem"]
        if not path:
            raise StudyError("pick a DEM first")
        if not os.path.isfile(path):
            raise StudyError("the DEM {} is not there any more".format(path))
        st = os.stat(path)
        prj = os.path.splitext(path)[0] + ".prj"         # an .asc's coordinate system
        key = (path, st.st_mtime_ns, st.st_size,
               os.stat(prj).st_mtime_ns if os.path.isfile(prj) else 0)
        if self._dem_key != key:
            self._dem = self._cached_read(path, key)
            self._dem_key = key
        return self._dem

    def _cached_read(self, path, key):
        """The DEM, from a float32 copy in the study folder when the file has not changed since
        (a big LZW GeoTIFF takes a while to decode; the copy loads at once)."""
        cache = os.path.join(self.folder, "inputs", ".dem_cache.npz")
        tag = json.dumps([path, key[1], key[2], key[3], 1])
        try:
            with np.load(cache, allow_pickle=False) as d:
                if str(d["tag"]) == tag:
                    m = json.loads(str(d["meta"]))
                    g = raster.Grid(d["z"].astype(np.float64), m["xll"], m["yll"], m["dx"],
                                    m["epsg"], m["units"], m["geographic"])
                    g.wkt = m.get("wkt")
                    return g
        except (OSError, KeyError, ValueError):
            pass
        g = raster.read_dem(path)
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            meta = {"xll": g.xll, "yll": g.yll, "dx": g.dx, "epsg": g.epsg, "units": g.units,
                    "geographic": g.geographic, "wkt": g.wkt}
            tmp = cache + ".tmp.npz"
            np.savez(tmp, z=g.z.astype(np.float32), tag=np.array(tag), meta=np.array(json.dumps(meta)))
            os.replace(tmp, cache)
        except OSError:
            pass
        return g

    def area_dem(self):
        g = self.source_dem()
        if self.cfg["area"]:
            g = raster.clip(g, *self.cfg["area"])
        return g

    def model_dem(self):
        """The grid Boann runs, in metres (coordinates and heights)."""
        k = self.k
        g = raster.resample(self.area_dem(), self.cell / k)
        return raster.scale_grid(g, k, self.zk) if (k != 1.0 or self.zk != 1.0) else g

    # ------------------------------------------------------------ writing the model

    def write_model(self):
        """Write model/ for the current settings and return the TOML case's path. Old results
        are kept in model/results until the next run replaces them."""
        g = self.model_dem()
        os.makedirs(self.model, exist_ok=True)
        for name in ("dem.asc", "run.bci", "run.bdy", "storm.rain", "points.csv", "case.toml"):
            p = os.path.join(self.model, name)
            if os.path.exists(p):
                os.remove(p)
        raster.write_asc(os.path.join(self.model, "dem.asc"), g)
        sim_s = self.cfg["hours"] * 3600.0
        xmin, ymin, xmax, ymax = g.bounds
        k = self.k
        bci = []
        for q in self.cfg["inflows"]:
            bci.append("P {:.3f} {:.3f} QVAR {}".format(q["x"] * k, q["y"] * k, q["name"]))
        for e in self.cfg["edges"]:
            lo, hi = (xmin, xmax) if e in "NS" else (ymin, ymax)
            bci.append("{} {:.3f} {:.3f} FREE".format(e, lo, hi))
        sources = {}
        if bci:
            with open(os.path.join(self.model, "run.bci"), "w") as f:
                f.write("\n".join(bci) + "\n")
            sources["bci"] = "run.bci"
        if self.cfg["inflows"]:
            with open(os.path.join(self.model, "run.bdy"), "w") as f:
                f.write("inflows written by the Boann app\n")
                for q in self.cfg["inflows"]:
                    s = list(q["series"])
                    if s[-1][0] * 3600.0 < sim_s:            # hold the last flow to the end
                        s.append([self.cfg["hours"] + 1.0, s[-1][1]])
                    f.write("{}\n{} seconds\n".format(q["name"], len(s)))
                    for t, v in s:
                        # a point inflow's series is per unit width: m3/s over the cell size
                        f.write("{:.6f} {:.1f}\n".format(v / g.dx, t * 3600.0))
            sources["bdy"] = "run.bdy"
        if self.cfg["rain"]:
            s = list(self.cfg["rain"])
            if s[-1][0] * 3600.0 < sim_s:
                s.append([self.cfg["hours"] + 1.0, 0.0])
            with open(os.path.join(self.model, "storm.rain"), "w") as f:
                f.write("rain written by the Boann app (mm/h, hours)\n{} hours\n".format(len(s)))
                for t, v in s:
                    f.write("{:.4f} {:.4f}\n".format(v, t))
            sources["rain"] = "storm.rain"
        output = {"dirroot": "results", "resroot": "run", "saveint": sim_s + 10.0,
                  "outputs": "tif,csv,geojson"}
        gauges = [p for p in self.cfg["gauges"]                 # outside the model: left out
                  if xmin < p["x"] * k < xmax and ymin < p["y"] * k < ymax]
        if gauges:
            with open(os.path.join(self.model, "points.csv"), "w") as f:
                f.write("name,x,y\n")
                for p in gauges:
                    f.write("{},{:.3f},{:.3f}\n".format(p["name"], p["x"] * k, p["y"] * k))
            output["pointfile"] = "points.csv"
            output["sampleint"] = max(30.0, min(600.0, sim_s / 500.0))
        domain = {"dem": "dem.asc", "roughness": self.cfg["roughness"]}
        if g.epsg:
            domain["crs"] = "EPSG:{}".format(g.epsg)
        tm = {"sim_time": sim_s, "initial_tstep": 1.0,
              "massint": max(30.0, min(900.0, sim_s / 300.0))}
        lines = ["# Boann case written by the Boann app on {}".format(
            time.strftime("%Y-%m-%d %H:%M")),
            "# study: {}".format(self.cfg["name"].replace("\n", " ")),
            "# preset: {}; run it again with: boann run case.toml".format(self.cfg["preset"]), ""]
        for title, table in (("domain", domain), ("time", tm), ("sources", sources),
                             ("output", output), ("solver", {"name": self.solver})):
            if not table:
                continue
            lines.append("[{}]".format(title))
            for key, v in table.items():
                lines.append("{} = {}".format(key, _toml(v)))
            lines.append("")
        if k != 1.0 or self.zk != 1.0:
            lines.insert(3, "# the DEM is in feet: this model is it in metres (coordinates x {:.10g}, "
                         "heights x {:.10g}); the app puts the outputs back on the DEM's grid"
                         .format(k, self.zk))
        with open(os.path.join(self.model, "app_frame.json"), "w", encoding="utf-8") as f:
            json.dump({"k": k, "zk": self.zk, "epsg": g.epsg}, f)
        case = os.path.join(self.model, "case.toml")
        with open(case, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return case

    def reframe_results(self):
        """After a run of a feet DEM: every output's coordinates back on the DEM's grid (values
        stay metres). Writes results/app_reframed.json so it is done once."""
        p = os.path.join(self.model, "app_frame.json")
        res = os.path.join(self.model, "results")
        if not os.path.isfile(p) or not os.path.isdir(res):
            return
        with open(p, encoding="utf-8") as f:
            frame = json.load(f)
        k = float(frame.get("k", 1.0))
        mark = os.path.join(res, "app_reframed.json")
        if k == 1.0 or os.path.exists(mark):
            return
        done = []
        for n in sorted(os.listdir(res)):
            q = os.path.join(res, n)
            if not os.path.isfile(q) or n.startswith("app_"):
                continue
            low = n.lower()
            if low.endswith((".tif", ".tiff")):
                raster.patch_geotiff_frame(q, k)
            elif low.endswith(".geojson"):
                raster.reframe_geojson(q, k)
            elif _is_asc(q):
                raster.reframe_asc(q, k)
            else:
                continue
            done.append(n)
        with open(mark, "w", encoding="utf-8") as f:
            json.dump({"k": k, "files": done, "note": "coordinates divided by k to sit on the "
                       "DEM's feet grid; depths, levels and speeds are metres"}, f, indent=1)

    def clear_results(self):
        p = os.path.join(self.model, "results")
        if os.path.isdir(p):
            shutil.rmtree(p)


def _is_asc(path):
    try:
        with open(path, "rb") as f:
            return f.read(5).lower() == b"ncols"
    except OSError:
        return False


def _number(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise StudyError("{} must be a number, not {!r}".format(what, v))
    if not math.isfinite(x):
        raise StudyError("{} must be a finite number".format(what))
    return x


def _toml(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float, np.floating)):
        return repr(float(v))
    return json.dumps(str(v))
