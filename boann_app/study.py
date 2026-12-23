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
    edges, so water crosses them only above the crest (acc, fv, fv2, dg2, subfv; Boann 14.11.0),
    structures [{name, kind (weir|road|gate|pump), pts: [[x, y], ...], and the kind's fields}]:
    weirs, roads, gates and pumps written as works.geojson (structurefile). On the uniform grid
    for acc, fv, fv2, dg2, subfv and nit (Boann 14.11.0); the quadtree solvers refuse them.
    A weir or road crest_z left empty is read from the source DEM, like a breakline. A gate's
    opening is metres or [[hour, m], ...]. A pump needs an on level and a flow (q) or a curve
    [[lift m, m3/s], ...]. A road may name a culvert (culvert),
    mesh ("uniform", or "quadtree": bigger cells where the ground is flat; fv and acc), mesh_tol
    (m: a bigger cell is used where the ground under it varies less than this),
    mesh_levels (None, or the hand-edited block map {dx, xll, yll, sizes}: cell size in metres
    per tile, written as mesh_levels.asc and run as [mesh] levels; not sent by the page, the
    blocks API writes it, and a change to the grid clears it),
    ensemble (None, or {on, nscale, qscale}: several runs, every combination of the Manning's n
    factors and the inflow factors, mapped as a spread),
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
SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv", "nit")
DEFAULTS = {"name": "New study", "dem": None, "area": None, "preset": "everyday", "cell": None,
            "solver": None, "roughness": 0.05, "hours": 24.0, "edges": "NSEW", "inflows": [],
            "rain": None, "gauges": [], "z_units": "auto", "landcover": False, "n_table": {},
            "watershed": None, "culverts": [], "bridges": [], "dem_source": None,
            "breaklines": [], "structures": [], "mesh": "uniform", "mesh_tol": 0.10,
            "mesh_preview": None, "report_basemap": "topo", "losses": None, "ensemble": None}
# a change to any of these makes the last grid preview stale
MESH_INPUTS = ("dem", "area", "preset", "cell", "mesh", "mesh_tol", "breaklines", "inflows",
               "culverts", "bridges", "gauges", "z_units")
LOSS_METHODS = ("scs", "greenampt", "none")
FROZEN = ("", "restricted", "limited", "unlimited")
HSG = ("A", "B", "C", "D")
# USDA texture classes in the order `boann losses greenampt --texture` numbers them (1-11)
TEXTURES = ("sand", "loamy sand", "sandy loam", "loam", "silt loam", "sandy clay loam",
            "clay loam", "silty clay loam", "sandy clay", "silty clay", "clay")
# What the vendored Boann 14.11.0 actually runs (hydro/version.py, hydro/tomldeck.py,
# hydro/fvdeck.py refuse_* and the engines). Screen / Everyday / Final stay acc / acc / fv.
# Culverts and bridges: uniform acc, fv, fv2 (14.10), dg2 (14.4), subfv (14.11), nit,
# and on the quadtree accq (12.4) and fvq (bridges 13.9).
CULVERT_SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv", "nit")
BRIDGE_SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv", "nit")
# Breaklines: acc, fv, fv2 (14.10), dg2 (14.5), subfv (14.11), including quadtree acc/fv.
# NIT stops on a breakline file.
BREAKLINE_SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv")
# Rainfall, and the losses that ride on it (SCS, Green-Ampt, snowmelt, return flow):
# acc, fv, fv2 (14.10), dg2 (14.8), nit. Sub-grid FV still refuses rainfall (and snowmelt,
# which the deck reader turns into rainfall). Quadtree acc/fv run losses, and run-on
# from 14.14.1 (engine.losses_level 3).
LOSS_SOLVERS = ("acc", "fv", "fv2", "dg2", "nit")
RAIN_SOLVERS = ("acc", "fv", "fv2", "dg2", "nit")
# Weirs, roads, gates, pumps (structurefile): the same uniform solvers as culverts.
# fvq and accq stop on a structure file.
STRUCTURE_KINDS = ("weir", "road", "gate", "pump")
STRUCTURE_SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv", "nit")
CULVERT_SHAPES = ("box", "pipe")
CULVERT_INLETS = ("", "box_wingwall_30_75", "box_wingwall_90_15", "box_wingwall_0",
                  "pipe_concrete_square_headwall", "pipe_concrete_groove_headwall",
                  "pipe_concrete_groove_projecting", "pipe_cmp_headwall", "pipe_cmp_mitered",
                  "pipe_cmp_projecting")
QUADTREE_SOLVERS = ("acc", "fv")             # accq (12.3) and fvq (12.1)
QUADTREE_BRIDGE_SOLVERS = ("acc", "fv")      # accq (12.4) and fvq (13.9)
# empty: both quadtree engines stop on structurefile
QUADTREE_STRUCTURE_SOLVERS = ()
# engine_subfv.MAX_R: the kernel's per-cell scratch is r*r and stops above 8.
# (tomldeck allows 1..16 because NIT does; this app never writes that for subfv.)
SUBFV_MAX_R = 8
# engine_nit.MAX_R. Boann's own default is 4, which would coarsen the model DEM again; the app
# writes the factor (1 to 16) so the solver cells are the cell size asked for.
NIT_MAX_R = 16
ENSEMBLE_MAX = 24                            # combinations, so one click cannot start a hundred runs
BLOCK_RATIOS = (1, 2, 4, 8)                  # tile cell size over the finest, as the quadtree builds
MESH_TOLS = (0.10, 0.25, 0.50)               # the choices the app offers (m)


def solver_phrase(names, conj="and"):
    """'acc, fv and nit' (or 'or') for a check message."""
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return "{} {} {}".format(", ".join(names[:-1]), conj, names[-1])


class StudyError(ValueError):
    pass


def safe_name(s, fallback="p"):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s or "")).strip("_")
    return s[:40] or fallback


def _factors(v, label):
    """A list of positive factors from a list or a '0.8, 1, 1.2' string. Empty means 'do not vary'."""
    if v in (None, "", []):
        return []
    if isinstance(v, str):
        parts = [p for p in re.split(r"[,;\s]+", v.strip()) if p]
    elif isinstance(v, (list, tuple)):
        parts = list(v)
    else:
        raise StudyError("{} should be a list of numbers".format(label))
    if len(parts) > 8:
        raise StudyError("{}: at most 8 values".format(label))
    out = []
    for p in parts:
        n = _number(p, label)
        if not n > 0:
            raise StudyError("{} must be above 0".format(label))
        out.append(round(float(n), 6))
    return out


def _ensemble(v):
    """None, or {on, nscale, qscale}. At least one factor list has two or more values, and the
    combinations stay within ENSEMBLE_MAX."""
    if not v:
        return None
    if not isinstance(v, dict):
        raise StudyError("bad ensemble")
    if not v.get("on"):
        return None
    nscale = _factors(v.get("nscale"), "Manning's n factors")
    qscale = _factors(v.get("qscale"), "inflow factors")
    n = ensemble_count({"on": True, "nscale": nscale, "qscale": qscale})
    if n < 2:
        raise StudyError("an ensemble needs at least two Manning's n factors or two inflow factors")
    if n > ENSEMBLE_MAX:
        raise StudyError("an ensemble of {} runs is more than {}; use fewer factors".format(
            n, ENSEMBLE_MAX))
    return {"on": True, "nscale": nscale, "qscale": qscale}


def ensemble_vary(ensemble):
    """[(key, [values])] for `boann ensemble --vary`.

    A list of one value is included. Dropping it would make Boann use 1 for that factor
    while the checks still show the number the person typed. The member count is the
    product, so one value does not add runs; two lists of one value each is not an ensemble.
    """
    if not ensemble or not ensemble.get("on"):
        return []
    out = []
    for key in ("nscale", "qscale"):
        vals = list(ensemble.get(key) or [])
        if vals:
            out.append((key, vals))
    return out


def ensemble_count(ensemble):
    vary = ensemble_vary(ensemble)
    if not vary:
        return 0
    n = 1
    for _key, vals in vary:
        n *= len(vals)
    return n


def _levels_grid(stored):
    if not isinstance(stored, dict) or not stored.get("sizes"):
        raise StudyError("the saved block map is empty")
    try:
        z = np.array([[np.nan if v is None else float(v) for v in row] for row in stored["sizes"]],
                     dtype=np.float64)
        return raster.Grid(z, float(stored["xll"]), float(stored["yll"]), float(stored["dx"]))
    except (TypeError, ValueError, KeyError) as e:
        raise StudyError("the saved block map cannot be read ({})".format(e))


def _unique(name, seen, what):
    """safe_name collapses punctuation and spaces to '_', so two different display names can map
    to the same identifier. These identifiers key Boann's run.bci/run.bdy/points.csv, so a clash
    would silently bind the wrong series or merge two gauges. Refuse it instead."""
    if name in seen:
        raise StudyError("two {} end up named {!r}; give them different names".format(what, name))
    seen.add(name)
    return name


def new_study_id(workspace, name):
    """The folder name for a NEW study called `name` in `workspace`: safe_name(name) in lower case,
    with -2, -3, ... when that folder is already there. A new study must never land in an existing
    study's folder: Study() loads the study.json it finds, so the old study's settings the new
    one does not set (solver and cell overrides, ensemble, losses, edges, height units, n table,
    watershed) would silently drive the new run. The web app, the QGIS dock and the Processing
    tool all name their folders this way."""
    base = safe_name(name, "study").lower()
    sid, k = base, 1
    while os.path.exists(os.path.join(workspace, sid)):
        k += 1
        sid = "{}-{}".format(base, k)
    return sid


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
        sense: that is checks.py). A value of the wrong shape -- a missing key, a non-dict
        feature, a point that is not a pair -- is reported as a StudyError (a clean 400), not
        a raw KeyError/TypeError that would surface as a 500."""
        try:
            return self._update(changes)
        except StudyError:
            raise
        except (KeyError, TypeError, IndexError, AttributeError) as e:
            raise StudyError("a setting has the wrong shape ({})".format(e))

    def _update(self, changes):
        c = dict(self.cfg)
        for k, v in (changes or {}).items():
            if k not in DEFAULTS:
                raise StudyError("unknown setting {!r}".format(k))
            if k in MESH_INPUTS and v != c.get(k):
                c["mesh_preview"] = None
                c["mesh_levels"] = None          # a hand-edited block map was for the old grid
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
        inflow_names = set()
        for i, q in enumerate(c["inflows"] or []):
            series = [[_number(t, "inflow hour"), _number(v, "inflow")] for t, v in q["series"]]
            if len(series) < 2:
                raise StudyError("inflow {} needs at least two points".format(i + 1))
            inflows.append({"name": _unique(safe_name(q.get("name"), "inflow{}".format(i + 1)),
                                            inflow_names, "inflows"),
                            "x": _number(q["x"], "x"), "y": _number(q["y"], "y"),
                            "series": series, "kind": q.get("kind", "hydrograph"),
                            "breach": q.get("breach")})
        c["inflows"] = inflows
        if c["rain"]:
            c["rain"] = [[_number(t, "rain hour"), _number(v, "rain")] for t, v in c["rain"]]
        else:
            c["rain"] = None
        gauges = []
        gauge_names = set()
        for i, g in enumerate(c["gauges"] or []):
            gauges.append({"name": _unique(safe_name(g.get("name"), "g{}".format(i + 1)),
                                           gauge_names, "gauges"),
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
        culvert_names = set()
        for i, q in enumerate(c["culverts"] or []):
            d = {"name": _unique(safe_name(q.get("name"), "culvert{}".format(i + 1)),
                                 culvert_names, "culverts")}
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
        bridge_names = set()
        for i, q in enumerate(c["bridges"] or []):
            d = {"name": _unique(safe_name(q.get("name"), "bridge{}".format(i + 1)),
                                 bridge_names, "bridges")}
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
        breakline_names = set()
        for i, q in enumerate(c.get("breaklines") or []):
            d = {"name": _unique(safe_name(q.get("name"), "breakline{}".format(i + 1)),
                                 breakline_names, "breaklines")}
            pts = q.get("pts") or []
            if not isinstance(pts, list) or len(pts) < 2 or len(pts) > 5000:
                raise StudyError("breakline {}: 2 to 5000 points".format(d["name"]))
            d["pts"] = [[_number(p[0], "breakline x"), _number(p[1], "breakline y")]
                        for p in pts]
            v = q.get("crest_z")
            d["crest_z"] = None if v in (None, "") else _number(v, "breakline crest")
            lines.append(d)
        c["breaklines"] = lines
        c["structures"] = _structures(c.get("structures"))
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
        c["ensemble"] = _ensemble(c.get("ensemble"))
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
        than the DEM. For sub-grid FV this is the solver (coarse) cell."""
        want = self.cfg["cell"] or PRESETS[self.cfg["preset"]]["cell"]
        g = self.source_dem() if self.cfg["dem"] else None
        if g is not None and g.dx * self.k > want:
            return g.dx * self.k
        return float(want)

    @property
    def subgrid_r(self):
        """Sub-grid factor written for subfv and nit, or None for every other solver.

        The deck DEM is the fine grid and `subgrid r` makes each solver cell r by r fine
        cells. r is the whole number that puts the solver cells on `cell`, written even when
        it is 1 so Boann does not apply its default of 4. subfv stops above 8; NIT allows 16."""
        if self.solver not in ("subfv", "nit"):
            return None
        cap = SUBFV_MAX_R if self.solver == "subfv" else NIT_MAX_R
        if not self.cfg.get("dem"):
            return 1
        fine = self.area_dem().dx * self.k
        want = self.cell
        if fine <= 0:
            return 1
        r = int(want / fine + 0.5)
        return min(cap, max(1, r))

    @property
    def dem_cell(self):
        """Cell size (m) of the DEM written for Boann. Sub-grid FV and NIT write a fine DEM of
        cell / r; every other solver writes the solver cell."""
        r = self.subgrid_r
        if not r:
            return self.cell
        return self.cell / float(r)

    @property
    def placement_r(self):
        """How many written-DEM cells Boann groups into one solver cell when it places
        culverts, pumps and lines. None for solvers that place them on the written DEM."""
        if self.solver in ("subfv", "nit"):
            return self.subgrid_r or 1
        return None

    def _placed(self):
        """The solver grid features are placed on, and which coarse cells hold any ground.
        A coarse cell is valid when any of its fine cells is, as sub-grid FV and NIT do.
        Built from the DEM each time: the source read already notices a replaced file or a
        new .prj, and a saved copy here would not."""
        g = self.model_dem()
        r = self.placement_r or 1
        nxp = ((g.nx + r - 1) // r) * r
        nyp = ((g.ny + r - 1) // r) * r
        fine = np.zeros((nyp, nxp), dtype=bool)
        fine[:g.ny, :g.nx] = np.isfinite(g.z)
        nyc, nxc = nyp // r, nxp // r
        valid = fine.reshape(nyc, r, nxc, r).any(axis=(1, 3))
        ytop = g.yll + g.ny * g.dx
        return (g.xll, ytop, g.dx * r, nxc, nyc), valid

    def placement_grid(self):
        """(xll, ytop, dx, nx, ny) in metres of the grid those features are placed on.
        Matches the coarse grid of sub-grid FV and NIT (pad up to a whole factor, north edge
        kept). For every other solver it is the written DEM."""
        return self._placed()[0]

    def placement_valid(self):
        """Coarse-cell mask: True where the solver cell has any ground."""
        return self._placed()[1]

    def placement_cell(self, x, y, frame=None):
        """(row, col) of a study point on that grid. (x, y) are in the DEM's coordinates.
        frame is a placement_grid() result, so a check does not rebuild the DEM per point."""
        xll, ytop, dx, _nx, _ny = frame or self.placement_grid()
        xm, ym = float(x) * self.k, float(y) * self.k
        return (int(math.floor((ytop - ym) / dx)), int(math.floor((xm - xll) / dx)))

    def crosses_placement_face(self, pts, frame=None, valid=None):
        """Whether a weir, road, gate or breakline snaps to a face between two solver cells
        that both have ground. The walk is Boann's breakline snap; a face on no-data is not
        counted, because the solver drops it and then aborts (or, for a breakline, leaves the
        line out) when none remain."""
        xll, ytop, dx, nx, ny = frame or self.placement_grid()
        if valid is None:
            valid = self.placement_valid()
        xy = [(float(x) * self.k, float(y) * self.k) for x, y in pts]
        return _crosses_cell_face(xy, nx, ny, dx, xll, ytop, valid)

    def crosses_bridge_face(self, pts, frame=None, valid=None):
        """Whether a bridge deck crosses a face between two solver cells that both have ground.
        Boann's bridge test is not the breakline staircase: a face counts when its two cell
        centres lie on opposite sides of the deck line and the face midpoint falls on the
        segment. A diagonal can do that while both ends round to one corner."""
        xll, ytop, dx, nx, ny = frame or self.placement_grid()
        if valid is None:
            valid = self.placement_valid()
        xy = [(float(x) * self.k, float(y) * self.k) for x, y in (pts[0], pts[-1])]
        return _bridge_face(xy, nx, ny, dx, xll, ytop, valid)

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
        """The model's cells in the DEM's own units (before a feet DEM is put in metres).
        Sub-grid FV and NIT resample to the fine cell (solver cell / r); anything else, to the
        solver cell."""
        return raster.resample(self.area_dem(), self.dem_cell / self.k)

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
        """breaklines.geojson (metres). A line with no crest is filled from crest_dem.asc, which
        write_model writes once for every such line (breaklines and weirs / roads share it)."""
        k = self.k
        feats = []
        for b in self.cfg["breaklines"]:
            props = {"name": b["name"]}
            if b["crest_z"] is not None:
                props["crest_z"] = b["crest_z"]
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "LineString",
                                       "coordinates": [[x * k, y * k] for x, y in b["pts"]]}})
        with open(os.path.join(self.model, "breaklines.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
        notes.append("{} breakline(s) on the cell edges".format(len(feats)))
        return {"breaklines": "breaklines.geojson"}

    def write_structures(self, g, notes):
        """works.geojson (metres): one LineString per weir, road, gate or pump. Boann reads it
        as structurefile. A weir or road with no crest uses the same crest DEM as a breakline."""
        k = self.k
        feats = []
        for s in self.cfg.get("structures") or []:
            props = {"name": s["name"], "type": s["kind"]}
            if s["kind"] in ("weir", "road"):
                if s.get("crest_z") is not None:
                    props["crest_z"] = s["crest_z"]
                for key in ("c", "n"):
                    if s.get(key) is not None:
                        props[key] = s[key]
                if s["kind"] == "road" and s.get("culvert"):
                    props["culvert"] = s["culvert"]
            elif s["kind"] == "gate":
                if s.get("sill") is not None:
                    props["sill"] = s["sill"]
                props["opening"] = s["opening_series"] if s.get("opening_series") \
                    else s["opening"]
                for key in ("cc", "cs", "width", "c", "n"):
                    if s.get(key) is not None:
                        props[key] = s[key]
            else:
                if s.get("on") is None:
                    raise StudyError("pump {}: give the level it switches on (m)".format(s["name"]))
                props["on"] = s["on"]
                if s.get("off") is not None:
                    props["off"] = s["off"]
                if s.get("curve"):
                    props["curve"] = s["curve"]
                elif s.get("q") is not None:
                    props["q"] = s["q"]
                else:
                    raise StudyError("pump {}: give a flow (m3/s) or a lift curve".format(s["name"]))
                if s.get("radius"):
                    props["radius"] = s["radius"]
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "LineString",
                                       "coordinates": [[x * k, y * k] for x, y in s["pts"]]}})
        with open(os.path.join(self.model, "works.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
        notes.append("{} structure(s) (weirs, roads, gates, pumps) in works.geojson".format(
            len(feats)))
        return {"structures": "works.geojson"}

    def _crest_sources(self):
        """Polylines (DEM coordinates) whose crest Boann should read from the source DEM, and a
        short name for the note ('breakline' keeps the wording a breakline-only case has always
        used)."""
        lines, bits = [], []
        if any(b.get("crest_z") is None for b in self.cfg.get("breaklines") or []):
            lines += [b["pts"] for b in self.cfg["breaklines"] if b.get("crest_z") is None]
            bits.append("breakline")
        structures = self.cfg.get("structures") or []
        if any(s["kind"] in ("weir", "road") and s.get("crest_z") is None for s in structures):
            lines += [s["pts"] for s in structures
                      if s["kind"] in ("weir", "road") and s.get("crest_z") is None]
            bits.append("weir and road")
        if not lines:
            return [], None
        if bits == ["breakline"]:
            what = "breakline"
        elif bits == ["weir and road"]:
            what = "weir and road"
        else:
            what = "breakline, weir and road"
        return lines, what

    def _write_crest_dem(self, lines, notes, what):
        """crest_dem.asc: the study area's DEM at its own cell size, cut to the lines with a
        margin, so Boann reads each crest as the highest ground across the line."""
        k = self.k
        src = self.area_dem()
        xs = [x for line in lines for x, _ in line]
        ys = [y for line in lines for _, y in line]
        m = 3 * self.cell / k + 20.0 / k
        cut = raster.clip(src, min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m)
        if cut.nx * cut.ny > 40e6:
            raise StudyError("the crests span {:,} DEM cells; give them a crest elevation or "
                             "draw them in a smaller area".format(cut.nx * cut.ny))
        if k != 1.0 or self.zk != 1.0:
            cut = raster.scale_grid(cut, k, self.zk)
        raster.write_asc(os.path.join(self.model, "crest_dem.asc"), cut)
        if what == "breakline":
            notes.append("breakline crests read from the source DEM ({:g} m cells) as the highest "
                         "ground across each line".format(cut.dx))
        else:
            notes.append("{} crests read from the source DEM ({:g} m cells) as the highest "
                         "ground across each line".format(what, cut.dx))

    # ------------------------------------------------------------ writing the model

    def write_model(self):
        """Write model/ for the current settings and return the TOML case's path. Old results
        are kept in model/results until the next run replaces them."""
        g = self.model_dem()
        os.makedirs(self.model, exist_ok=True)
        for name in ("dem.asc", "run.bci", "run.bdy", "storm.rain", "points.csv", "case.toml",
                     "n.asc", "culverts.txt", "bridges.txt", "app_notes.json", "melt.rain",
                     "lc.asc", "hsg.asc", "cn.asc", "tex.asc", "ga_ks.asc", "ga_psi.asc",
                     "ga_dtheta.asc", "breaklines.geojson", "crest_dem.asc", "works.geojson",
                     "mesh_levels.asc"):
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
        if self.solver in ("subfv", "nit"):
            # [domain] r is the deck word "subgrid" (tomldeck). Written even when it is 1, so
            # the solver does not fall back to its default of 4 and coarsen the grid again.
            domain["r"] = int(self.subgrid_r or 1)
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
        if self.cfg.get("structures"):
            sources.update(self.write_structures(g, notes))
        crest_lines, crest_what = self._crest_sources()
        if crest_lines:
            self._write_crest_dem(crest_lines, notes, crest_what)
            sources["breakline_dem"] = "crest_dem.asc"
        mesh = None
        if self.quadtree:
            mesh = {"kind": "quadtree", "tol": self.cfg["mesh_tol"], "refine_channels": True,
                    "block_map": "results/run_blocks"}
            edited = self.write_block_edit()
            if edited:
                mesh["levels"] = edited
                notes.append("quadtree block map edited by hand ({}); Boann still keeps inflows, "
                             "channels, gauges and the 2:1 rule at the fine cell".format(edited))
            else:
                notes.append("quadtree grid: cells up to {:g} m where the ground varies less than "
                             "{:g} m; channels, breaklines, inflows and culverts kept at {:g} m"
                             .format(8 * g.dx, self.cfg["mesh_tol"], g.dx))
        losses_table = self._write_losses(g, notes)
        if self.subgrid_r:
            word = "sub-grid FV" if self.solver == "subfv" else "NIT"
            notes.append("{}: fine DEM {:g} m, solver cells {:g} m (subgrid {})".format(
                word, g.dx, self.cell, int(self.subgrid_r)))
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
            "# study: {}".format(re.sub(r"[\x00-\x1f\x7f]", " ", self.cfg["name"])),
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

    def write_block_edit(self):
        """model/mesh_levels.asc from a hand-edited block map, or None when the rules build it."""
        stored = self.cfg.get("mesh_levels")
        if not stored:
            return None
        g = _levels_grid(stored)
        raster.write_asc(os.path.join(self.model, "mesh_levels.asc"), g)
        return "mesh_levels.asc"

    def edit_block(self, row, col):
        """Cycle one tile of the block map: finest, 2x, 4x, 8x, then finest again."""
        with self.lock:                          # a second click must not overwrite this one
            return self._edit_block(row, col)

    def _edit_block(self, row, col):
        g = self._block_grid()
        row, col = int(row), int(col)
        if row < 0 or col < 0 or row >= g.ny or col >= g.nx:
            raise StudyError("that tile is outside the block map")
        if not np.isfinite(g.z[row, col]):
            raise StudyError("that tile has no cell size")
        stored = self.cfg.get("mesh_levels") or {}
        fin = g.z[np.isfinite(g.z)]
        # the finest size is fixed when the map is first edited: later clicks must still be
        # able to return a tile to it after every tile has been coarsened
        finest = float(stored["finest"]) if stored.get("finest") else (
            float(fin.min()) if fin.size else 0.0)
        if finest <= 0:
            raise StudyError("the block map has no cell size")
        ratio = int(round(float(g.z[row, col]) / finest))
        nxt = BLOCK_RATIOS[(BLOCK_RATIOS.index(ratio) + 1) % len(BLOCK_RATIOS)] \
            if ratio in BLOCK_RATIOS else BLOCK_RATIOS[0]
        g.z[row, col] = finest * nxt
        self._store_blocks(g, finest)
        return {"row": row, "col": col, "cell_m": float(g.z[row, col]), "finest_m": finest}

    def clear_blocks(self):
        """Drop a hand edit. The next Preview grid rebuilds the map from the ground."""
        with self.lock:
            self.cfg["mesh_levels"] = None
            prev = self.cfg.get("mesh_preview")
            if isinstance(prev, dict):
                prev["hand"] = False
                prev.pop("hand_counts", None)
            self.save()

    def _block_grid(self):
        stored = self.cfg.get("mesh_levels")
        if stored:
            return _levels_grid(stored)
        p = os.path.join(self.model, "results", "run_blocks.asc")
        if not os.path.isfile(p):
            raise StudyError("preview the quadtree first, then click a tile")
        return raster.read_asc(p)

    def _store_blocks(self, g, finest):
        sizes = []
        for i in range(g.ny):
            sizes.append([None if not np.isfinite(v) else round(float(v), 3) for v in g.z[i]])
        self.cfg["mesh_levels"] = {"dx": g.dx, "xll": g.xll, "yll": g.yll,
                                   "finest": round(float(finest), 3), "sizes": sizes}
        prev = self.cfg.get("mesh_preview")
        if not isinstance(prev, dict):
            prev = {}
            self.cfg["mesh_preview"] = prev
        prev["hand"] = True
        counts = {}
        for v in g.z[np.isfinite(g.z)]:
            key = "{:g} m".format(float(v))
            counts[key] = counts.get(key, 0) + 1
        prev["hand_counts"] = counts
        p = os.path.join(self.model, "results", "run_blocks.asc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        raster.write_asc(p, g)
        self.save()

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
        files = []
        for n in sorted(os.listdir(res)):
            q = os.path.join(res, n)
            if os.path.isfile(q) and not n.startswith("app_"):
                files.append((n, q))
        ens = os.path.join(res, "ensemble")
        if os.path.isdir(ens):
            for n in sorted(os.listdir(ens)):
                q = os.path.join(ens, n)
                if os.path.isfile(q) and n.lower().endswith((".tif", ".tiff", ".asc", ".geojson")):
                    files.append(("ensemble/" + n, q))
        for n, q in files:
            low = os.path.basename(n).lower()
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


def _opt_num(q, key, what, lo=None, hi=None):
    v = q.get(key)
    if v in (None, ""):
        return None
    x = _number(v, what)
    if lo is not None and x < lo:
        raise StudyError("{} must be {} or more".format(what, lo))
    if hi is not None and x > hi:
        raise StudyError("{} must be {} or less".format(what, hi))
    return x


def _line_length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _cells_hold(valid, a, b):
    """Both cells of a face have ground. valid is None when the caller has not loaded it."""
    if valid is None:
        return True
    (r0, c0), (r1, c1) = a, b
    ny, nx = valid.shape
    if not (0 <= r0 < ny and 0 <= c0 < nx and 0 <= r1 < ny and 0 <= c1 < nx):
        return False
    return bool(valid[r0, c0] and valid[r1, c1])


def _crosses_cell_face(xy, nx, ny, dx, xll, ytop, valid=None):
    """True when the polyline's staircase includes a face between two cells that both have
    ground. The walk and the border rule are Boann's breakline.snap: edges on the grid border
    are domain edges, not faces."""
    if len(xy) < 2 or nx < 1 or ny < 1 or dx <= 0:
        return False
    corners = [(int(round((x - xll) / dx)), int(round((ytop - y) / dx))) for x, y in xy]
    path = [corners[0]]
    for (i0, j0), (i1, j1) in zip(corners[:-1], corners[1:]):
        i, j = i0, j0
        di, dj = i1 - i0, j1 - j0
        steps = 0
        while (i, j) != (i1, j1):
            steps += 1
            if steps > nx + ny + abs(di) + abs(dj) + 4:
                return False
            cand = []
            if i != i1:
                cand.append((i + (1 if di > 0 else -1), j))
            if j != j1:
                cand.append((i, j + (1 if dj > 0 else -1)))
            i, j = min(cand, key=lambda q: abs((q[0] - i0) * dj - (q[1] - j0) * di))
            if len(path) > 1 and path[-2] == (i, j):
                path.pop()
            else:
                path.append((i, j))
    for (i0, j0), (i1, j1) in zip(path[:-1], path[1:]):
        if i0 == i1:
            r, c = min(j0, j1), i0
            pair = ((r, c - 1), (r, c)) if 0 <= r < ny and 0 < c < nx else None
        else:
            r, c = j0, min(i0, i1)
            pair = ((r - 1, c), (r, c)) if 0 < r < ny and 0 <= c < nx else None
        if pair is not None and _cells_hold(valid, *pair):
            return True
    return False


def _bridge_face(xy, nx, ny, dx, xll, ytop, valid):
    """True when a two-point deck crosses a face whose cells both have ground. This is Boann's
    bridge_faces plus the valid-cell filter: centres on opposite sides of the line, and the
    face midpoint projects onto the segment."""
    (x1, y1), (x2, y2) = xy
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0 or nx < 2 or ny < 2 or dx <= 0:
        return False
    ux, uy = (x2 - x1) / length, (y2 - y1) / length

    def cell_of(x, y):
        return (int(math.floor((ytop - y) / dx)), int(math.floor((x - xll) / dx)))

    def x_centre(i):
        return xll + (i + 0.5) * dx

    def y_centre(j):
        return ytop - (j + 0.5) * dx

    j0, i0 = cell_of(min(x1, x2) - dx, max(y1, y2) + dx)
    j1, i1 = cell_of(max(x1, x2) + dx, min(y1, y2) - dx)
    j0, i0 = max(j0, 0), max(i0, 0)
    j1, i1 = min(j1, ny - 1), min(i1, nx - 1)
    if j1 < j0 or i1 < i0:
        return False

    def side(j, i):
        return (x_centre(i) - x1) * uy - (y_centre(j) - y1) * ux

    def along(xm, ym):
        return (xm - x1) * ux + (ym - y1) * uy

    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            if i + 1 < nx:
                sa, sb = side(j, i), side(j, i + 1)
                if (sa > 0.0) != (sb > 0.0):
                    t = along(xll + (i + 1) * dx, y_centre(j))
                    if 0.0 <= t <= length and _cells_hold(valid, (j, i), (j, i + 1)):
                        return True
            if j + 1 < ny:
                sa, sb = side(j, i), side(j + 1, i)
                if (sa > 0.0) != (sb > 0.0):
                    t = along(x_centre(i), ytop - (j + 1) * dx)
                    if 0.0 <= t <= length and _cells_hold(valid, (j, i), (j + 1, i)):
                        return True
    return False


def _structures(items):
    """Weirs, roads, gates and pumps checked for kind and range."""
    out, names = [], set()
    for i, q in enumerate(items or []):
        if not isinstance(q, dict):
            raise StudyError("a structure must be a weir, road, gate or pump")
        kind = str(q.get("kind") or q.get("type") or "").strip().lower()
        if kind not in STRUCTURE_KINDS:
            raise StudyError("a structure is a weir, road, gate or pump")
        name = safe_name(q.get("name"), "{}{}".format(kind, i + 1))
        if name in names:
            raise StudyError("two structures are named {}".format(name))
        names.add(name)
        pts = q.get("pts")
        if pts is None and all(k in q for k in ("x1", "y1", "x2", "y2")):
            pts = [[q["x1"], q["y1"]], [q["x2"], q["y2"]]]
        if not isinstance(pts, list) or len(pts) < 2 or len(pts) > 5000:
            raise StudyError("{} {}: 2 to 5000 points".format(kind, name))
        pts = [[_number(p[0], kind + " x"), _number(p[1], kind + " y")] for p in pts]
        if _line_length(pts) <= 0:
            raise StudyError("{} {}: the line has no length".format(kind, name))
        d = {"name": name, "kind": kind, "pts": pts,
             "crest_z": _opt_num(q, "crest_z", "crest"),
             "c": _opt_num(q, "c", "weir coefficient", 0),
             "n": _opt_num(q, "n", "Villemonte n", 0.1),
             "sill": _opt_num(q, "sill", "sill"),
             "cc": _opt_num(q, "cc", "gate Cc", 0),
             "cs": _opt_num(q, "cs", "gate Cs", 0),
             "width": _opt_num(q, "width", "gate width", 0),
             "on": _opt_num(q, "on", "pump on level"),
             "off": _opt_num(q, "off", "pump off level"),
             "q": _opt_num(q, "q", "pump flow", 0),
             "radius": _opt_num(q, "radius", "pump radius", 0)}
        ref = str(q.get("culvert") or "").strip()
        d["culvert"] = safe_name(ref) if ref else None
        series = q.get("opening_series")
        if series:
            d["opening_series"] = [[_number(t, "opening hour"), _number(v, "opening")]
                                   for t, v in series]
            if any(v < 0 for _t, v in d["opening_series"]):
                raise StudyError("gate {}: openings must be 0 or more".format(name))
            d["opening"] = None
        else:
            d["opening_series"] = None
            d["opening"] = _opt_num(q, "opening", "gate opening", 0)
        curve = q.get("curve")
        if curve:
            pts_c = [[_number(a, "pump lift"), _number(b, "pump flow")] for a, b in curve]
            if any(b < 0 for _a, b in pts_c):
                raise StudyError("pump {}: pump flows must be 0 or more".format(name))
            if any(b2[0] <= b1[0] for b1, b2 in zip(pts_c, pts_c[1:])):
                raise StudyError("pump {}: the curve's lifts must rise".format(name))
            d["curve"] = pts_c
        else:
            d["curve"] = None
        if kind == "gate" and d["opening"] is None and not d["opening_series"]:
            raise StudyError("gate {}: give an opening (m), or a series of hour and opening"
                             .format(name))
        if kind == "pump":
            if d["on"] is not None and d["off"] is not None and d["off"] > d["on"]:
                raise StudyError("pump {}: the off level must not be above the on level".format(
                    name))
            if d["on"] is not None and d["q"] is None and not d["curve"]:
                raise StudyError("pump {}: give a flow (m3/s) or a lift curve".format(name))
        out.append(d)
    return out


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


def rain_block(mm, hours):
    """The rain series for a total of `mm` falling evenly over `hours`: [[0, mm/h], [hours, mm/h],
    [hours + 0.001, 0]], the shape the web page's total-and-hours boxes, the QGIS dock and the
    Processing tool write. None when there is no rain (mm or hours 0)."""
    mm, hours = float(mm or 0), float(hours or 0)
    if mm <= 0 or hours <= 0:
        return None
    return [[0.0, mm / hours], [hours, mm / hours], [hours + 0.001, 0.0]]


def rain_block_of(series):
    """(mm, hours) when `series` is a uniform block as rain_block writes it, else None. Any other
    [[hour, mm/h], ...] series is a hyetograph someone authored (the web page's series box takes
    any points); a form that only has a total and a duration cannot hold it, so it must keep the
    series as it is rather than reduce it to two numbers. Tolerates the float round trip through
    study.json."""
    if not series:
        return None
    try:
        s = [(float(t), float(v)) for t, v in series]
    except (TypeError, ValueError):
        return None
    if len(s) != 3:
        return None
    (t0, v0), (h, v1), (t2, v2) = s
    if t0 != 0.0 or h <= 0.0 or v0 <= 0.0 or v2 != 0.0:
        return None
    if abs(v1 - v0) > 1e-9 * v0 or not 0.0 < t2 - h <= 0.01:
        return None
    return (v0 * h, h)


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
    if isinstance(v, (int, np.integer)):             # a whole number stays a TOML integer
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return json.dumps(str(v))
