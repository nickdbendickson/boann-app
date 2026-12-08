"""A study: one folder holding what the person set up (study.json), the model Boann runs
(model/: dem.asc, run.bci, run.bdy, storm.rain, points.csv and case.toml) and its results
(model/results/). The TOML case is the record: `boann run model/case.toml` repeats any app run.

study.json
    name, dem (the source DEM's path), area ([xmin, ymin, xmax, ymax] or None = whole DEM),
    preset (screen / everyday / final), cell (m, or None = the preset's), solver (None = the
    preset's), roughness, hours, edges ("NSEW" = water leaves at every edge),
    inflows [{name, x, y, series: [[hour, m3/s], ...]}], rain ([[hour, mm/h], ...] or None),
    gauges [{name, x, y}], z_units ("auto", "m" or "ft": the DEM's height units),
    landcover (true = Manning's n from NLCD land cover, roughness where a class has none),
    n_table ({NLCD class: n}, the person's changes to fetch.NLCD's values),
    watershed ({outlet, area_km2, bbox, touches_edge} from the last "Find watershed", or None),
    culverts [{name, x1, y1, x2, y2 (upstream end first), shape (box|pipe), span, rise,
    barrels, inv_up, inv_dn (None = the DEM's lowest bed near that end), n, inlet, blocked
    (blocked share of the opening, 0 to 0.9; Boann 10.12.0), block_method (area: sediment on the
    floor; energy: debris at the entrance)}],
    bridges [{name, x1, y1, x2, y2 (the upstream deck edge, abutment to abutment), deck_top,
    low_chord (None = from the DEM / deck depth), piers, pier_width}],
    breaklines [{name, pts: [[x, y], ...], crest_z (m, or None = the highest ground across the
    line on the source DEM)}]: road and rail fills, levees and dam crests put on the cell
    edges, so water crosses them only above the crest (acc and fv; Boann 11.1.0),
    mesh ("uniform", or "quadtree": bigger cells where the ground is flat; fv and acc; Boann
    11.2.0), mesh_tol (m: a bigger cell is used where the ground under it varies less than this),
    losses (None = all rain runs off; Boann 11.2.0 / 13.3.0) {method (scs | greenampt | none),
    cn, cn_landcover (true = curve numbers from NLCD land cover and the soil group hsg A-D),
    texture (Green-Ampt: one of TEXTURES), saturation (0-1, the soil's wetness at the start),
    runon (Green-Ampt: water standing on the ground soaks in too), frozen ("" | restricted |
    limited | unlimited), frozen_cap (mm), frozen_until (hours; None = frozen all run),
    melt ([[hour, mm/h], ...] or None), swe (mm of snow water on the ground, None = no limit),
    recovery_hours (None = the soil does not recover between bursts), return_frac (0-1, the
    share of the soaked-in water that comes back onto the ground; None = none; Boann 13.3.0),
    return_hours (the time constant of that return, hours)}
    Structure sizes, inverts and deck levels are metres; their positions are in the DEM's
    coordinates like every other point.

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
            "rain": None, "gauges": [], "z_units": "auto", "landcover": False, "n_table": {},
            "watershed": None, "culverts": [], "bridges": [], "dem_source": None,
            "breaklines": [], "mesh": "uniform", "mesh_tol": 0.10, "mesh_preview": None,
            "report_basemap": "topo", "losses": None}
# a change to any of these makes the last grid preview stale
MESH_INPUTS = ("dem", "area", "preset", "cell", "mesh", "mesh_tol", "breaklines", "inflows",
               "culverts", "bridges", "gauges", "z_units")
LOSS_METHODS = ("scs", "greenampt", "none")
FROZEN = ("", "restricted", "limited", "unlimited")
HSG = ("A", "B", "C", "D")
# USDA texture classes in the order `boann losses greenampt --texture` numbers them (1-11)
TEXTURES = ("sand", "loamy sand", "sandy loam", "loam", "silt loam", "sandy clay loam",
            "clay loam", "silty clay loam", "sandy clay", "silty clay", "clay")
LOSS_SOLVERS = ("acc", "fv", "nit")
CULVERT_SHAPES = ("box", "pipe")
CULVERT_INLETS = ("", "box_wingwall_30_75", "box_wingwall_90_15", "box_wingwall_0",
                  "pipe_concrete_square_headwall", "pipe_concrete_groove_headwall",
                  "pipe_concrete_groove_projecting", "pipe_cmp_headwall", "pipe_cmp_mitered",
                  "pipe_cmp_projecting")
# solvers that run each kind of structure in the bundled Boann
CULVERT_SOLVERS = ("acc", "fv", "nit")
BRIDGE_SOLVERS = ("acc", "fv", "nit")        # fv and nit from Boann 10.11.0
BREAKLINE_SOLVERS = ("acc", "fv")            # Boann 11.1.0
QUADTREE_SOLVERS = ("acc", "fv")             # fvq (11.2.0) and accq (11.4.0)
QUADTREE_BRIDGE_SOLVERS = ("acc",)           # accq has bridges (11.5.0), fvq not yet
MESH_TOLS = (0.10, 0.25, 0.50)               # the choices the app offers (m)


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
            if k in MESH_INPUTS and v != c.get(k):
                c["mesh_preview"] = None
            c[k] = v
        if c["preset"] not in PRESETS:
            raise StudyError("preset must be one of {}".format(", ".join(PRESETS)))
        if c["solver"] not in (None, "") and c["solver"] not in SOLVERS:
            raise StudyError("solver must be one of {}".format(", ".join(SOLVERS)))
        if c["solver"] not in (None, "") and c["solver"] != self.cfg.get("solver"):
            from . import engine                 # here: engine imports this module
            have = engine.solvers()
            if c["solver"] not in have:
                raise StudyError("this copy of Boann has no {} solver (public builds leave it "
                                 "out); pick one of {}".format(c["solver"], ", ".join(have)))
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
        c["landcover"] = bool(c["landcover"])
        table = {}
        for k, v in (c["n_table"] or {}).items():
            n = _number(v, "Manning's n for class {}".format(k))
            if not 0.005 <= n <= 1.0:
                raise StudyError("Manning's n for class {} should be 0.005 to 1".format(k))
            table[str(int(float(k)))] = n
        c["n_table"] = table
        culverts = []
        for i, q in enumerate(c["culverts"] or []):
            d = {"name": safe_name(q.get("name"), "culvert{}".format(i + 1))}
            for k in ("x1", "y1", "x2", "y2"):
                d[k] = _number(q.get(k), "culvert " + k)
            d["shape"] = str(q.get("shape") or "pipe").lower()
            if d["shape"] not in CULVERT_SHAPES:
                raise StudyError("a culvert's shape is box or pipe")
            for k, lo in (("span", 0.1), ("rise", 0.1)):
                d[k] = _number(q.get(k) if q.get(k) not in (None, "") else
                               (q.get("rise") or 1.0), "culvert " + k)
                if d[k] < lo or d[k] > 30:
                    raise StudyError("culvert {}: {} should be 0.1 to 30 m".format(d["name"], k))
            if d["shape"] == "pipe":
                d["span"] = d["rise"]
            d["barrels"] = int(_number(q.get("barrels") or 1, "barrels"))
            if not 1 <= d["barrels"] <= 20:
                raise StudyError("culvert {}: 1 to 20 barrels".format(d["name"]))
            for k in ("inv_up", "inv_dn"):
                v = q.get(k)
                d[k] = None if v in (None, "") else _number(v, "culvert " + k)
            v = q.get("n")
            d["n"] = None if v in (None, "") else _number(v, "culvert n")
            d["inlet"] = str(q.get("inlet") or "")
            if d["inlet"] not in CULVERT_INLETS:
                raise StudyError("unknown culvert inlet {!r}".format(d["inlet"]))
            v = q.get("blocked")
            d["blocked"] = 0.0 if v in (None, "") else _number(v, "culvert blocked")
            if not 0.0 <= d["blocked"] <= 0.9:
                raise StudyError("culvert {}: blocked is a share of the opening, 0 to 0.9".format(
                    d["name"]))
            d["block_method"] = str(q.get("block_method") or "area").lower()
            if d["block_method"] not in ("area", "energy"):
                raise StudyError("culvert {}: blockage method is area or energy".format(d["name"]))
            culverts.append(d)
        c["culverts"] = culverts
        c["losses"] = _losses(c.get("losses"))
        bridges = []
        for i, q in enumerate(c["bridges"] or []):
            d = {"name": safe_name(q.get("name"), "bridge{}".format(i + 1))}
            for k in ("x1", "y1", "x2", "y2"):
                d[k] = _number(q.get(k), "bridge " + k)
            for k in ("deck_top", "low_chord", "pier_width"):
                v = q.get(k)
                d[k] = None if v in (None, "") else _number(v, "bridge " + k)
            d["piers"] = int(_number(q.get("piers") or 0, "piers"))
            if not 0 <= d["piers"] <= 50:
                raise StudyError("bridge {}: 0 to 50 piers".format(d["name"]))
            if d["deck_top"] is not None and d["low_chord"] is not None and \
                    d["low_chord"] >= d["deck_top"]:
                raise StudyError("bridge {}: the low chord must be below the deck top".format(
                    d["name"]))
            bridges.append(d)
        c["bridges"] = bridges
        lines = []
        for i, q in enumerate(c.get("breaklines") or []):
            d = {"name": safe_name(q.get("name"), "breakline{}".format(i + 1))}
            pts = q.get("pts") or []
            if not isinstance(pts, list) or len(pts) < 2 or len(pts) > 5000:
                raise StudyError("breakline {}: 2 to 5000 points".format(d["name"]))
            d["pts"] = [[_number(p[0], "breakline x"), _number(p[1], "breakline y")]
                        for p in pts]
            v = q.get("crest_z")
            d["crest_z"] = None if v in (None, "") else _number(v, "breakline crest")
            lines.append(d)
        c["breaklines"] = lines
        if c["report_basemap"] not in ("topo", "imagery", "none"):
            raise StudyError("the report's basemap is topo, imagery or none")
        if c["mesh"] not in ("uniform", "quadtree"):
            raise StudyError("the grid is uniform or quadtree")
        c["mesh_tol"] = _number(c["mesh_tol"], "mesh_tol")
        if not 0.02 <= c["mesh_tol"] <= 2.0:
            raise StudyError("the quadtree's ground tolerance should be 0.02 to 2 m")
        if c["watershed"] is not None and not isinstance(c["watershed"], dict):
            raise StudyError("bad watershed")
        c["name"] = str(c["name"] or "Study")[:120]
        if c["z_units"] not in ("auto", "m", "ft"):
            raise StudyError("height units must be auto, m or ft")
        self.cfg = c

    @property
    def solver(self):
        return self.cfg["solver"] or PRESETS[self.cfg["preset"]]["solver"]

    @property
    def quadtree(self):
        return self.cfg.get("mesh") == "quadtree"

    @property
    def engine_solver(self):
        """The solver Boann runs: on the quadtree, fv runs as fvq and acc as accq."""
        if self.quadtree and self.solver in QUADTREE_SOLVERS:
            return self.solver + "q"
        return self.solver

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

    def model_dem_native(self):
        """The model's cells in the DEM's own units (before a feet DEM is put in metres)."""
        return raster.resample(self.area_dem(), self.cell / self.k)

    def model_dem(self):
        """The grid Boann runs, in metres (coordinates and heights)."""
        k = self.k
        g = self.model_dem_native()
        return raster.scale_grid(g, k, self.zk) if (k != 1.0 or self.zk != 1.0) else g

    # ------------------------------------------------------------ land cover

    def landcover_cache(self, g):
        key = "{:.4f}_{:.4f}_{:.6f}_{}x{}_{}".format(g.xll, g.yll, g.dx, g.nx, g.ny, g.epsg)
        return os.path.join(self.folder, "inputs", ".landcover.npz"), key

    def landcover_classes(self, g=None, fetch_now=True):
        """NLCD class per model cell (uint8), downloaded once per model grid and kept in
        inputs/.landcover.npz; None when not fetched and fetch_now is False."""
        from . import fetch
        g = g or self.model_dem_native()
        path, key = self.landcover_cache(g)
        try:
            with np.load(path, allow_pickle=False) as d:
                if str(d["key"]) == key:
                    return d["classes"]
        except (OSError, KeyError, ValueError):
            pass
        if not fetch_now:
            return None
        src = self.source_dem()
        classes = fetch.nlcd_classes(g, src.epsg, src.wkt, self.k)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, classes=classes, key=np.array(key))
        os.replace(tmp, path)
        return classes

    def n_table(self):
        from . import fetch
        t = {int(k): v[1] for k, v in fetch.NLCD.items()}
        t.update({int(k): float(v) for k, v in self.cfg.get("n_table", {}).items()})
        return t

    # ------------------------------------------------------------ structures

    def _bed_near(self, g, x, y, radius):
        """The lowest bed (m) of model grid g within radius metres of (x, y) (metres)."""
        r = max(radius, 1.5 * g.dx)
        top = g.yll + g.ny * g.dx
        c0 = max(0, int((x - r - g.xll) // g.dx))
        c1 = min(g.nx, int((x + r - g.xll) // g.dx) + 1)
        r0 = max(0, int((top - (y + r)) // g.dx))
        r1 = min(g.ny, int((top - (y - r)) // g.dx) + 1)
        if c1 <= c0 or r1 <= r0:
            return None
        win = g.z[r0:r1, c0:c1]
        if not np.isfinite(win).any():
            return None
        return float(np.nanmin(win))

    def structure_lines(self, g):
        """(culvert file lines, bridge file lines, notes) for model grid g (metres)."""
        k = self.k
        cl, notes = [], []
        for q in self.cfg["culverts"]:
            x1, y1, x2, y2 = (q[n] * k for n in ("x1", "y1", "x2", "y2"))
            inv = []
            for end, (x, y), key in (("upstream", (x1, y1), "inv_up"),
                                     ("downstream", (x2, y2), "inv_dn")):
                v = q[key]
                if v is None:
                    v = self._bed_near(g, x, y, 0.5 * q["span"] * q["barrels"])
                    if v is None:
                        raise StudyError("culvert {}: its {} end is outside the model".format(
                            q["name"], end))
                    notes.append("culvert {}: {} invert {:.2f} m taken from the DEM".format(
                        q["name"], end, v))
                inv.append(v)
            parts = [q["name"], "{:.3f} {:.3f} {:.3f} {:.3f}".format(x1, y1, x2, y2),
                     "shape={}".format(q["shape"]), "span={:g}".format(q["span"]),
                     "rise={:g}".format(q["rise"]), "inv_up={:.3f}".format(inv[0]),
                     "inv_dn={:.3f}".format(inv[1]), "barrels={}".format(q["barrels"])]
            if q.get("n") is not None:
                parts.append("n={:g}".format(q["n"]))
            if q.get("inlet"):
                parts.append("inlet={}".format(q["inlet"]))
            if q.get("blocked"):
                parts.append("br={:g}".format(q["blocked"]))
                parts.append("bm={}".format(q.get("block_method") or "area"))
                notes.append("culvert {}: {:.0f} % blocked ({} method)".format(
                    q["name"], 100 * q["blocked"], q.get("block_method") or "area"))
            cl.append(" ".join(parts))
        bl = []
        for b in self.cfg["bridges"]:
            x1, y1, x2, y2 = (b[n] * k for n in ("x1", "y1", "x2", "y2"))
            parts = [b["name"], "{:.3f} {:.3f} {:.3f} {:.3f}".format(x1, y1, x2, y2)]
            for key in ("deck_top", "low_chord", "pier_width"):
                if b.get(key) is not None:
                    parts.append("{}={:g}".format(key, b[key]))
            if b.get("piers"):
                parts.append("piers={}".format(b["piers"]))
            if b.get("deck_top") is None:
                notes.append("bridge {}: deck top taken from the road at the approaches".format(
                    b["name"]))
            if b.get("low_chord") is None:
                notes.append("bridge {}: low chord assumed 1 m below the deck top".format(
                    b["name"]))
            bl.append(" ".join(parts))
        return cl, bl, notes

    # ------------------------------------------------------------ losses

    def _write_losses(self, g, notes):
        """The case's [losses] table (and its grids and melt file in model/), or {} for none.
        Grids come from Boann's own `boann losses` command, so the tables are Boann's."""
        q = self.cfg.get("losses")
        if not q:
            return {}
        from . import engine                     # here: engine imports this module
        t = {"method": q["method"]}
        m = self.model

        def boann_losses(*args):
            rc, so, se = engine.call("losses", *args)
            if rc != 0:
                raise StudyError("boann losses {} failed: {}".format(args[0], (se or so).strip()
                                                                   [-400:]))
        if q["method"] == "scs":
            if q["cn_landcover"]:
                classes = self.landcover_classes(self.model_dem_native())
                raster.write_asc(os.path.join(m, "lc.asc"), raster.Grid(
                    np.where(np.isfinite(g.z), classes, np.nan), g.xll, g.yll, g.dx), fmt="%.0f")
                hsg = float(HSG.index(q["hsg"]) + 1)
                raster.write_asc(os.path.join(m, "hsg.asc"), raster.Grid(
                    np.where(np.isfinite(g.z), hsg, np.nan), g.xll, g.yll, g.dx), fmt="%.0f")
                boann_losses("cn", "--landcover", os.path.join(m, "lc.asc"), "--hsg",
                             os.path.join(m, "hsg.asc"), "--out", os.path.join(m, "cn.asc"))
                t["cn_file"] = "cn.asc"
                t["cn"] = q["cn"]                # cells the table has no class for
                notes.append("Curve numbers from NLCD 2021 land cover and soil group {} "
                             "(TR-55 Tables 2-2a-c; cn.asc)".format(q["hsg"]))
            else:
                t["cn"] = q["cn"]
            if q["recovery_hours"]:
                t["dry_hours"] = q["recovery_hours"]
        elif q["method"] == "greenampt":
            tex = float(TEXTURES.index(q["texture"]) + 1)
            raster.write_asc(os.path.join(m, "tex.asc"), raster.Grid(
                np.where(np.isfinite(g.z), tex, np.nan), g.xll, g.yll, g.dx), fmt="%.0f")
            boann_losses("greenampt", "--texture", os.path.join(m, "tex.asc"), "--out",
                         os.path.join(m, "ga"), "--saturation", "{:g}".format(q["saturation"]))
            t.update(ks_file="ga_ks.asc", psi_file="ga_psi.asc", dtheta_file="ga_dtheta.asc")
            if q["runon"]:
                t["runon"] = True
            if q["recovery_hours"]:
                t["recovery_hours"] = q["recovery_hours"]
            notes.append("Green-Ampt soil: {} at {:.0%} wetness (Rawls et al. 1983 Table 1)"
                         .format(q["texture"], q["saturation"]))
        if q["frozen"]:
            t["frozen"] = q["frozen"]
            if q["frozen_cap"] is not None:
                t["frozen_cap"] = q["frozen_cap"]
            if q["frozen_until"] is not None:
                t["frozen_until"] = q["frozen_until"]
        if q["melt"]:
            s = list(q["melt"])
            if s[-1][0] < self.cfg["hours"]:
                s.append([self.cfg["hours"] + 1.0, s[-1][1]])
            with open(os.path.join(m, "melt.rain"), "w") as f:
                f.write("snowmelt written by the Boann app (mm/h, hours)\n{} hours\n".format(len(s)))
                for tt, v in s:
                    f.write("{:.4f} {:.4f}\n".format(v, tt))
            t["snowmelt_file"] = "melt.rain"
            if q["swe"] is not None:
                t["swe"] = q["swe"]
        if q.get("return_frac"):
            t["return_frac"] = q["return_frac"]
            t["return_hours"] = q.get("return_hours")
        return t

    def write_breaklines(self, g, notes):
        """breaklines.geojson (metres) and, for lines with no crest given, crest_dem.asc: the
        study area's DEM at its own cell size (finer than the model, or the same), cut to the
        lines with a margin, so Boann reads each crest as the highest ground across the line."""
        k = self.k
        feats = []
        need_dem = False
        for b in self.cfg["breaklines"]:
            props = {"name": b["name"]}
            if b["crest_z"] is not None:
                props["crest_z"] = b["crest_z"]
            else:
                need_dem = True
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "LineString",
                                       "coordinates": [[x * k, y * k] for x, y in b["pts"]]}})
        with open(os.path.join(self.model, "breaklines.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
        out = {"breaklines": "breaklines.geojson"}
        if need_dem:
            src = self.area_dem()
            xs = [x for b in self.cfg["breaklines"] for x, _ in b["pts"]]
            ys = [y for b in self.cfg["breaklines"] for _, y in b["pts"]]
            m = 3 * self.cell / k + 20.0 / k
            cut = raster.clip(src, min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m)
            if cut.nx * cut.ny > 40e6:
                raise StudyError("the breaklines span {:,} DEM cells; give them a crest "
                                 "elevation or draw them in a smaller area".format(
                                     cut.nx * cut.ny))
            if k != 1.0 or self.zk != 1.0:
                cut = raster.scale_grid(cut, k, self.zk)
            raster.write_asc(os.path.join(self.model, "crest_dem.asc"), cut)
            out["breakline_dem"] = "crest_dem.asc"
            notes.append("breakline crests read from the source DEM ({:g} m cells) as the highest "
                         "ground across each line".format(cut.dx))
        notes.append("{} breakline(s) on the cell edges".format(len(feats)))
        return out

    # ------------------------------------------------------------ writing the model

    def write_model(self):
        """Write model/ for the current settings and return the TOML case's path. Old results
        are kept in model/results until the next run replaces them."""
        g = self.model_dem()
        os.makedirs(self.model, exist_ok=True)
        for name in ("dem.asc", "run.bci", "run.bdy", "storm.rain", "points.csv", "case.toml",
                     "n.asc", "culverts.txt", "bridges.txt", "app_notes.json", "melt.rain",
                     "lc.asc", "hsg.asc", "cn.asc", "tex.asc", "ga_ks.asc", "ga_psi.asc",
                     "ga_dtheta.asc", "breaklines.geojson", "crest_dem.asc"):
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
        notes = []
        if self.cfg.get("landcover"):
            from . import fetch
            classes = self.landcover_classes(self.model_dem_native())
            n = fetch.n_grid(classes, self.n_table(), self.cfg["roughness"])
            raster.write_asc(os.path.join(self.model, "n.asc"),
                             raster.Grid(n, g.xll, g.yll, g.dx), fmt="%.4f")
            domain["roughness_file"] = "n.asc"
            notes.append("Manning's n from NLCD 2021 land cover (n.asc)")
        cl, bl, snotes = self.structure_lines(g)
        notes += snotes
        if cl:
            with open(os.path.join(self.model, "culverts.txt"), "w") as f:
                f.write("# name x_up y_up x_dn y_dn key=value (metres), written by the Boann app\n")
                f.write("\n".join(cl) + "\n")
            sources["culverts"] = "culverts.txt"
        if bl:
            with open(os.path.join(self.model, "bridges.txt"), "w") as f:
                f.write("# name x1 y1 x2 y2 key=value (metres), written by the Boann app\n")
                f.write("\n".join(bl) + "\n")
            sources["bridges"] = "bridges.txt"
        if self.cfg.get("breaklines"):
            sources.update(self.write_breaklines(g, notes))
        mesh = None
        if self.quadtree:
            mesh = {"kind": "quadtree", "tol": self.cfg["mesh_tol"], "refine_channels": True,
                    "block_map": "results/run_blocks"}
            notes.append("quadtree grid: cells up to {:g} m where the ground varies less than "
                         "{:g} m; channels, breaklines, inflows and culverts kept at {:g} m"
                         .format(8 * g.dx, self.cfg["mesh_tol"], g.dx))
        losses_table = self._write_losses(g, notes)
        with open(os.path.join(self.model, "app_notes.json"), "w", encoding="utf-8") as f:
            json.dump(notes, f, indent=1)
        if g.epsg and k == 1.0:
            # a feet DEM runs as a metre copy of its grid, which is in no real coordinate system:
            # Boann (13.x) refuses a feet crs, so the case has none and the app tags the outputs
            # with the DEM's own crs when it puts them back on the DEM's grid (reframe_results)
            domain["crs"] = "EPSG:{}".format(g.epsg)
        tm = {"sim_time": sim_s, "initial_tstep": 1.0,
              "massint": max(30.0, min(900.0, sim_s / 300.0))}
        lines = ["# Boann case written by the Boann app on {}".format(
            time.strftime("%Y-%m-%d %H:%M")),
            "# study: {}".format(self.cfg["name"].replace("\n", " ")),
            "# preset: {}; run it again with: boann run case.toml".format(self.cfg["preset"]), ""]
        for title, table in (("domain", domain), ("time", tm), ("sources", sources),
                             ("output", output), ("solver", {"name": self.solver}),
                             ("mesh", mesh), ("losses", losses_table)):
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
            json.dump({"k": k, "zk": self.zk, "epsg": g.epsg,
                       "valid_m2": float(np.isfinite(g.z).sum()) * g.dx * g.dx,
                       "rain_m": rain_depth_m(self.cfg["rain"], self.cfg["hours"])}, f)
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
                if frame.get("epsg"):                    # the DEM's crs on the feet grid
                    try:
                        t = raster.read_dem(q)
                        t.epsg = int(frame["epsg"])
                        raster.write_geotiff(q, t)
                    except (raster.RasterError, OSError, ValueError):
                        pass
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


def _losses(q):
    """The losses settings checked for kind and range, or None."""
    if not q:
        return None
    d = {"method": str(q.get("method") or "scs").lower()}
    if d["method"] not in LOSS_METHODS:
        raise StudyError("losses: the method is scs (curve number), greenampt or none")
    d["cn"] = _number(q.get("cn") if q.get("cn") not in (None, "") else 75, "curve number")
    if not 1 <= d["cn"] <= 100:
        raise StudyError("the curve number is 1 to 100")
    d["cn_landcover"] = bool(q.get("cn_landcover"))
    d["hsg"] = str(q.get("hsg") or "C").upper()
    if d["hsg"] not in HSG:
        raise StudyError("the soil group is A, B, C or D")
    d["texture"] = str(q.get("texture") or "loam").lower()
    if d["texture"] not in TEXTURES:
        raise StudyError("unknown soil texture {!r}".format(d["texture"]))
    d["saturation"] = _number(q.get("saturation") if q.get("saturation") not in (None, "")
                              else 0.3, "saturation")
    if not 0.0 <= d["saturation"] <= 1.0:
        raise StudyError("the soil's starting wetness (saturation) is 0 to 1")
    d["runon"] = bool(q.get("runon"))
    d["frozen"] = str(q.get("frozen") or "").lower()
    if d["frozen"] not in FROZEN:
        raise StudyError("frozen ground is restricted, limited or unlimited")
    for k in ("frozen_cap", "frozen_until", "swe", "recovery_hours", "return_frac",
              "return_hours"):
        v = q.get(k)
        d[k] = None if v in (None, "") else _number(v, k.replace("_", " "))
        if d[k] is not None and d[k] < 0:
            raise StudyError("{} must not be negative".format(k.replace("_", " ")))
    if d["return_frac"] is not None and d["return_frac"] > 1:
        raise StudyError("the share of soaked-in water that comes back is 0 to 1")
    if d["return_hours"] is not None and d["return_hours"] <= 0:
        raise StudyError("the return flow's time constant must be more than 0 hours")
    melt = q.get("melt")
    d["melt"] = [[_number(t, "melt hour"), _number(v, "melt")] for t, v in melt] if melt \
        else None
    return d


def rain_depth_m(series, hours):
    """Rain (m) the series puts down over the run: mm/h between points taken as a straight line,
    falling to 0 an hour after the run's end after the last point (as the model file does), cut
    at the run's end."""
    if not series:
        return 0.0
    s = [list(map(float, r)) for r in series]
    if s[-1][0] < hours:
        s.append([hours + 1.0, 0.0])                  # as write_model does
    tot = 0.0
    for (t0, v0), (t1, v1) in zip(s, s[1:]):
        a, b = max(t0, 0.0), min(t1, hours)
        if b <= a or t1 <= t0:
            continue
        va = v0 + (v1 - v0) * (a - t0) / (t1 - t0)
        vb = v0 + (v1 - v0) * (b - t0) / (t1 - t0)
        tot += 0.5 * (va + vb) * (b - a)
    return tot / 1000.0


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
