"""Checks before a run, in plain words. Each finding is (level, text): "stop" blocks the run,
"warn" lets it go after the person has seen it, "ok" says what was checked and passed.

The run-time estimate is rough on purpose: steps from the time-step limit at a guessed flood
depth and speed, times the cells, over the cell updates a second this computer managed on its
last runs (perf.json in the app's folder), or a cautious guess before the first run.
"""
import json
import math
import os
import shutil

import numpy as np

from . import raster
from .study import (PRESETS, StudyError, BREAKLINE_SOLVERS, BRIDGE_SOLVERS, CULVERT_SOLVERS,
                    LOSS_SOLVERS, NIT_MAX_R, QUADTREE_BRIDGE_SOLVERS, QUADTREE_SOLVERS,
                    QUADTREE_STRUCTURE_SOLVERS, RAIN_SOLVERS, STRUCTURE_SOLVERS, SUBFV_MAX_R,
                    ensemble_count, solver_phrase)

G = 9.81
BYTES_PER_CELL = {"acc": 160, "fv": 220, "fv2": 300, "dg2": 520, "nit": 400, "subfv": 480}
# cell updates a second before this computer has been timed (a cautious CPU guess).
# subfv is counted on its coarse cells (the fine DEM is larger by r*r).
GUESS_RATE = {"acc": 60e6, "fv": 25e6, "fv2": 12e6, "dg2": 5e6, "nit": 15e6, "subfv": 8e6}
MAX_CELLS = 60_000_000
BIG_CELLS = 8_000_000


def perf_path():
    return os.path.join(os.path.expanduser("~"), ".boann-app", "perf.json")


def known_rate(solver):
    try:
        with open(perf_path(), encoding="utf-8") as f:
            r = json.load(f).get(solver)
        return float(r) if r else None
    except (OSError, ValueError):
        return None


def record_rate(solver, cells, steps, wall_s):
    if not (cells and steps and wall_s and wall_s > 1.0):
        return
    p = perf_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        d = {}
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        rate = cells * steps / wall_s
        old = d.get(solver)
        d[solver] = rate if not old else 0.5 * (old + rate)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
    except (OSError, ValueError):
        pass


def _fmt_time(s):
    if s < 90:
        return "under 2 minutes"
    if s < 3600:
        return "about {:.0f} minutes".format(s / 60.0)
    return "about {:.1f} hours".format(s / 3600.0)


def _km2(a):
    return "{:,.1f}".format(a) if a >= 10 else "{:.3g}".format(a)


def run_checks(study):
    """[(level, text)] and a summary dict (cells, estimate_s, memory_mb) for the study."""
    out = []
    c = study.cfg
    summary = {}
    try:
        src = study.source_dem()
    except (StudyError, raster.RasterError, OSError) as e:
        return [("stop", str(e))], summary
    # the DEM's coordinate system
    if src.geographic or src.units == "deg":
        out.append(("stop", "The DEM is in latitude/longitude degrees. Boann needs a projected "
                    "DEM in metres (for example UTM). Reproject it first, e.g. in QGIS: "
                    "Raster > Projections > Warp."))
    elif raster.is_feet(src.units):
        out.append(("ok", "DEM coordinate system {} in {}: the app runs Boann in metres and puts "
                    "the results back on the DEM's grid. Heights are taken as {} (change this "
                    "under Advanced). Depths, levels and speeds are reported in metres.".format(
                        "EPSG:{}".format(src.epsg) if src.epsg else "(no EPSG code)",
                        "US survey feet" if src.units == "ftUS" else "feet",
                        "metres" if study.zk == 1.0 else "feet")))
    elif src.epsg is None:
        out.append(("warn", "The DEM does not say its coordinate system. Results will have no "
                    "coordinate system; check the DEM is in metres."))
    else:
        out.append(("ok", "DEM coordinate system EPSG:{} ({}).".format(
            src.epsg, {"m": "metres"}.get(src.units, "units not known; check they are metres"))))
    try:
        g = study.area_dem()
    except raster.RasterError as e:
        out.append(("stop", "Study area: {}".format(e)))
        return out, summary
    fin = np.isfinite(g.z)
    if not fin.any():
        out.append(("stop", "The study area holds no ground heights (all no-data)."))
        return out, summary
    nd = 1.0 - fin.mean()
    if nd > 0.25:
        out.append(("warn", "{:.0f}% of the study area has no ground height; water cannot enter "
                    "those cells.".format(100 * nd)))
    zk = study.zk
    zr = (float(np.nanmin(g.z)) * zk, float(np.nanmax(g.z)) * zk)
    if zr[1] - zr[0] > 3000 or zr[0] < -500 or zr[1] > 9000:
        out.append(("warn", "Ground heights run from {:.0f} to {:.0f} m: check the DEM's height "
                    "units (Advanced).".format(*zr)))
    # cells, memory, time
    cell = study.cell
    want = c["cell"] or PRESETS[c["preset"]]["cell"]
    k = study.k
    if cell > want:
        out.append(("warn", "The DEM's cells are {:.2f} m, coarser than the {:.2f} m the "
                    "{} setting asks for; the model uses {:.2f} m.".format(
                        src.dx * k, want, PRESETS[c["preset"]]["label"], cell)))
    if cell > 30:
        out.append(("warn", "Cells of {:.0f} m are coarse: small channels, roads and embankments "
                    "will be smoothed away.".format(cell)))
    w = g.nx * g.dx * k
    h = g.ny * g.dx * k
    nx, ny = int(w / cell + 1e-4), int(h / cell + 1e-4)
    cells = nx * ny
    file_cells = cells
    if study.subgrid_r:
        # The written DEM is the fine grid (cell / r). The solver steps the coarse cells, and
        # that is what the run-time guess counts. The stop below uses the fine grid, which is
        # what gets written and read. subfv and NIT both do this.
        grid = study.dem_cell
        rsub = study.subgrid_r or 1
        nx, ny = int(w / grid + 1e-4), int(h / grid + 1e-4)
        file_cells = nx * ny
        cells = max(1, int(round(file_cells / float(rsub * rsub))))
        per = 200 + 16 * rsub * rsub
        mem = (file_cells * 8 + cells * per) / 1e6
        native = src.dx * k
        cap = SUBFV_MAX_R if study.solver == "subfv" else NIT_MAX_R
        word = "Sub-grid FV" if study.solver == "subfv" else "NIT"
        if abs(grid - native) > max(1e-4, 1e-6 * native):
            out.append(("warn", "{} writes a {:.3g} m DEM (the source is {:.3g} m) "
                        "with factor {} so the solver cells stay {:g} m. The factor is a whole "
                        "number from 1 to {}.".format(word, grid, native, rsub, cell, cap)))
    else:
        mem = cells * BYTES_PER_CELL.get(study.solver, 300) / 1e6
    summary["cells"] = cells
    summary["grid"] = [ny, nx]
    summary["cell"] = cell
    summary["memory_mb"] = round(mem)
    shown = file_cells if study.subgrid_r else cells
    if shown > MAX_CELLS:
        out.append(("stop", "{:,} cells is more than this app runs ({:,}). Use larger cells or a "
                    "smaller study area.".format(shown, MAX_CELLS)))
    elif shown > BIG_CELLS:
        out.append(("warn", "{:,} cells is a big model (about {:,.0f} MB of memory).".format(
            shown, mem)))
    elif study.subgrid_r:
        out.append(("ok", "{:,} fine cells of {:g} m ({} x {}); the solver runs on about {:,} "
                    "cells of {:g} m (subgrid {}). About {:,.0f} MB of memory.".format(
                        file_cells, study.dem_cell, nx, ny, cells, cell, study.subgrid_r, mem)))
    else:
        out.append(("ok", "{:,} cells of {:g} m ({} x {}), about {:,.0f} MB of memory.".format(
            cells, cell, nx, ny, mem)))
    # sources
    sim_h = c["hours"]
    if sim_h <= 0:
        out.append(("stop", "The run length must be more than 0 hours."))
    elif sim_h > 240:
        out.append(("warn", "A {:g}-hour run is long; most dam-break studies need 12-48 hours."
                    .format(sim_h)))
    lq = c.get("losses")
    melt = bool(lq and lq.get("melt"))
    if not c["inflows"] and not c["rain"] and not melt:
        out.append(("stop", "Add an inflow (a breach or a flow hydrograph) or rain: nothing puts "
                    "water in the model yet."))
    peak_q = 0.0
    xmin, ymin, xmax, ymax = g.bounds
    for q in c["inflows"]:
        name = q["name"]
        if not (xmin < q["x"] < xmax and ymin < q["y"] < ymax):
            out.append(("stop", "Inflow {} is outside the study area.".format(name)))
            continue
        z = g.value_at(q["x"], q["y"])
        if z is None or not math.isfinite(z):
            out.append(("stop", "Inflow {} sits on a cell with no ground height.".format(name)))
            continue
        ts = [t for t, _v in q["series"]]
        vs = [v for _t, v in q["series"]]
        if any(b < a for a, b in zip(ts, ts[1:])):
            out.append(("stop", "Inflow {}: the hours must go up.".format(name)))
        if min(vs) < 0:
            out.append(("stop", "Inflow {}: a flow below zero.".format(name)))
        peak_q = max(peak_q, max(vs))
        if ts[0] > 0:
            out.append(("warn", "Inflow {} starts at hour {:g}; before that it is {:g} m3/s."
                        .format(name, ts[0], vs[0])))
        if ts[-1] > sim_h:
            out.append(("warn", "Inflow {} runs to hour {:g} but the run stops at hour {:g}."
                        .format(name, ts[-1], sim_h)))
        r, cc = g.cell_of(q["x"], q["y"])
        edge = min(r, cc, g.ny - 1 - r, g.nx - 1 - cc) * g.dx * k
        if edge < 5 * cell and c["edges"]:
            out.append(("warn", "Inflow {} is within {:.0f} m of the model's edge, where water "
                        "can leave.".format(name, edge)))
    if c["rain"]:
        vs = [v for _t, v in c["rain"]]
        if min(vs) < 0:
            out.append(("stop", "Rain below zero."))
        elif max(vs) > 300:
            out.append(("warn", "Rain of {:g} mm/h is extreme; check the units are mm per hour."
                        .format(max(vs))))
        if study.solver not in RAIN_SOLVERS:
            out.append(("stop", "Rainfall does not run on {}. Pick {}.".format(
                study.solver, solver_phrase(RAIN_SOLVERS, "or"))))
    for p in c["gauges"]:
        if not (xmin < p["x"] < xmax and ymin < p["y"] < ymax):
            out.append(("warn", "Gauge {} is outside the study area and will be left out."
                        .format(p["name"])))
    # the watershed: rain falls only inside the model, so the model should hold the watershed
    ws = c.get("watershed")
    if c["rain"]:
        if not ws:
            out.append(("warn", "Rain falls only on the model area, so it should hold the whole "
                        "watershed above the places you care about. Use Find watershed (Area "
                        "step) to check, or add the upstream flow as an inflow."))
        else:
            a = c["area"] or list(src.bounds)
            from .watershed import cut_by
            if cut_by(a, ws["bbox"], src.dx * 2):
                out.append(("warn", "The model area cuts through the watershed above the outlet "
                            "you picked ({} km2): rain on the part outside is not modelled, "
                            "so flows will be low. Use Fit area to watershed.".format(
                                _km2(ws["area_km2"]))))
            else:
                out.append(("ok", "The model area holds the {} km2 watershed above the "
                            "outlet.".format(_km2(ws["area_km2"]))))
            if ws.get("touches_edge"):
                out.append(("warn", "The watershed reaches the edge of the DEM, so part of it "
                            "may lie outside the DEM. Get a larger DEM or add the upstream "
                            "flow as an inflow."))
    # losses
    if lq:
        out += loss_checks(c, lq, study.solver, src)
    # land cover
    if c.get("landcover"):
        if src.epsg is None and not src.wkt:
            out.append(("stop", "Land cover needs the DEM's coordinate system (EPSG code or "
                        ".prj)."))
        else:
            try:
                have = study.landcover_classes(fetch_now=False) is not None
            except Exception:
                have = False
            out.append(("ok", "Manning's n from NLCD 2021 land cover" + (
                ", downloaded for this grid." if have else
                "; it downloads when the run starts (needs the internet).")))
    # structures
    for q in c.get("culverts", []):
        for end, x, y in (("upstream", q["x1"], q["y1"]), ("downstream", q["x2"], q["y2"])):
            if not (xmin < x < xmax and ymin < y < ymax):
                out.append(("stop", "Culvert {}: its {} end is outside the study area.".format(
                    q["name"], end)))
        if q["inv_up"] is not None and q["inv_dn"] is not None:
            length = math.hypot(q["x2"] - q["x1"], q["y2"] - q["y1"]) * k
            if length > 0 and abs(q["inv_up"] - q["inv_dn"]) / length > 0.2:
                out.append(("warn", "Culvert {}: the barrel slope is over 20%; check the inverts "
                            "and which end is upstream.".format(q["name"])))
    for b in c.get("bridges", []):
        for x, y in ((b["x1"], b["y1"]), (b["x2"], b["y2"])):
            if not (xmin < x < xmax and ymin < y < ymax):
                out.append(("stop", "Bridge {}: an end is outside the study area.".format(
                    b["name"])))
                break
    if study.solver in ("subfv", "nit"):
        out.extend(_coarse_placement(study, xmin, ymin, xmax, ymax))
    if c.get("culverts") and study.solver not in CULVERT_SOLVERS:
        out.append(("stop", "Culverts run on {}; this study uses {}. Pick another solver or "
                    "accuracy setting.".format(solver_phrase(CULVERT_SOLVERS), study.solver)))
    if c.get("bridges") and study.solver not in BRIDGE_SOLVERS:
        out.append(("stop", "Bridges run on {}; this study uses {}. Pick another solver or "
                    "accuracy setting.".format(solver_phrase(BRIDGE_SOLVERS), study.solver)))
    for b in c.get("breaklines", []):
        if not all(xmin < x < xmax and ymin < y < ymax for x, y in b["pts"]):
            out.append(("warn", "Breakline {}: part of it is outside the study area; that part "
                        "is left out.".format(b["name"])))
    if c.get("breaklines") and study.solver not in BREAKLINE_SOLVERS:
        out.append(("stop", "Breaklines run on {}; this study uses {}. Pick another solver or "
                    "accuracy setting.".format(solver_phrase(BREAKLINE_SOLVERS), study.solver)))
    elif c.get("breaklines"):
        out.append(("ok", "{} breakline(s): their crests sit on the cell edges, so water crosses "
                    "only above the crest.".format(len(c["breaklines"]))))
    for s in c.get("structures") or []:
        pts = s["pts"]
        inside = [xmin < x < xmax and ymin < y < ymax for x, y in pts]
        if s["kind"] == "pump":
            if not inside[0] or not inside[-1]:
                out.append(("stop", "Pump {}: its intake and outlet must be inside the study "
                            "area.".format(s["name"])))
        elif not any(inside):
            out.append(("stop", "{} {}: the line is outside the study area.".format(
                s["kind"].capitalize(), s["name"])))
        elif not all(inside):
            out.append(("warn", "{} {}: part of it is outside the study area; that part is left "
                        "out.".format(s["kind"].capitalize(), s["name"])))
        if s["kind"] == "pump" and s.get("on") is None:
            out.append(("stop", "Pump {}: give the level it switches on (m).".format(s["name"])))
        if s["kind"] == "pump" and s.get("q") is None and not s.get("curve"):
            out.append(("stop", "Pump {}: give a flow (m3/s) or a lift curve.".format(s["name"])))
        if s["kind"] == "road" and s.get("culvert") and s["culvert"] not in {
                q["name"] for q in c.get("culverts") or []}:
            out.append(("stop", "Road {}: culvert {} is not in this study.".format(
                s["name"], s["culvert"])))
    if c.get("structures"):
        if study.quadtree and study.solver in QUADTREE_SOLVERS \
                and study.solver not in QUADTREE_STRUCTURE_SOLVERS:
            out.append(("stop", "Weirs, roads, gates and pumps do not run on the quadtree. "
                        "Use the uniform grid."))
        elif study.solver not in STRUCTURE_SOLVERS:
            out.append(("stop", "Weirs, roads, gates and pumps run on {}; this study uses {}. "
                        "Pick another solver or the uniform grid.".format(
                            solver_phrase(STRUCTURE_SOLVERS), study.solver)))
        elif not study.quadtree or study.solver in QUADTREE_STRUCTURE_SOLVERS:
            out.append(("ok", "{} weir, road, gate or pump structure(s).".format(
                len(c["structures"]))))
    if study.quadtree:
        if study.solver not in QUADTREE_SOLVERS:
            out.append(("stop", "The quadtree grid runs the acc and fv solvers; this study uses "
                        "{}. Pick acc or fv, or the uniform grid.".format(study.solver)))
        elif c.get("bridges") and study.solver not in QUADTREE_BRIDGE_SOLVERS:
            out.append(("stop", "Bridges do not run on the quadtree with {}. Use the uniform "
                        "grid.".format(study.solver)))
        else:
            out.append(("ok", "Quadtree grid: bigger cells (up to 8x) where the ground varies "
                        "less than {:g} m; channels, breaklines, inflows and culverts stay at the "
                        "finest cell. The run-time guess below is for the uniform grid; use "
                        "Preview grid for the real cell count.".format(c["mesh_tol"])))
            if c.get("mesh_levels"):
                out.append(("ok", "The block map was edited by hand. Boann still refines "
                            "inflows, channels, gauges and neighbours, so a tile you coarsen "
                            "can come back fine."))
    if c.get("culverts") or c.get("bridges"):
        out.append(("ok", "{} culvert(s) and {} bridge(s); the road or rail fill stays in the "
                    "DEM, so water that tops it is modelled as overland flow.".format(
                        len(c.get("culverts", [])), len(c.get("bridges", [])))))
    # roughness, edges, solver
    n = c["roughness"]
    if not 0.01 <= n <= 0.25:
        out.append(("stop", "Manning's n of {:g} is outside 0.01-0.25.".format(n)))
    elif not 0.02 <= n <= 0.15:
        out.append(("warn", "Manning's n of {:g} is unusual for floodplains (0.03-0.10 is "
                    "typical).".format(n)))
    if not c["edges"]:
        out.append(("warn", "No edge lets water out: the model is a closed box and water will "
                    "pond at the edges."))
    if c["solver"] and c["solver"] != PRESETS[c["preset"]]["solver"]:
        out.append(("warn", "Advanced: the solver is set to {} instead of the {} setting's {}."
                    .format(c["solver"], PRESETS[c["preset"]]["label"],
                            PRESETS[c["preset"]]["solver"])))
    from . import engine                         # here: engine imports this module
    if study.solver not in engine.solvers():
        out.append(("stop", "This copy of Boann has no {} solver (public builds leave it out). "
                    "Pick another solver under Advanced.".format(study.solver)))
    if study.solver in ("dg2", "fv2"):
        out.append(("warn", "{} is for second opinions; it is slow and the Final setting (fv) "
                    "is the record run.".format(study.solver)))
    # time estimate: the step at a guessed depth and speed
    hguess = 3.0 if peak_q > 0 else 0.5
    ug = 3.0 if peak_q > 0 else 1.0
    dt = 0.7 * cell / (math.sqrt(G * hguess) + ug)
    steps = sim_h * 3600.0 / dt
    key = study.engine_solver                  # quadtree runs are timed apart (fvq, accq)
    rate = known_rate(key)
    est = cells * steps / (rate or GUESS_RATE.get(key, GUESS_RATE.get(study.solver, 20e6)))
    nrun = ensemble_count(c.get("ensemble")) or 1
    if nrun > 1:
        e = c["ensemble"]
        est *= nrun
        out.append(("ok", "Ensemble: {} runs. Manning's n factors {}; inflow factors {}.".format(
            nrun, ", ".join("{:g}".format(v) for v in e.get("nscale") or []) or "unchanged",
            ", ".join("{:g}".format(v) for v in e.get("qscale") or []) or "unchanged")))
    summary["estimate_s"] = est
    out.append(("ok" if est < 4 * 3600 else "warn",
                "Run time {}{}. Wet cells run faster than this guess; dry ones are skipped."
                .format(_fmt_time(est), "" if rate else " (a first guess; the app times this "
                        "computer on each run)")))
    # disk
    try:
        free = shutil.disk_usage(study.folder if os.path.isdir(study.folder)
                                 else os.path.dirname(study.folder)).free
        # sub-grid solvers write their maps on the fine DEM; every other solver, on `cells`
        need = (file_cells if study.subgrid_r else cells) * 4 * 40 * nrun
        if free < need:
            out.append(("stop", "Not enough disk space for the results ({:,.0f} MB free, about "
                        "{:,.0f} MB needed).".format(free / 1e6, need / 1e6)))
    except OSError:
        pass
    return out, summary


def loss_checks(c, q, solver, src):
    """Findings for the losses settings (study.cfg["losses"])."""
    from . import engine                         # here: engine imports this module
    out = []
    level = engine.losses_level()
    extra = (q["runon"] or q["frozen"] or q["melt"] or q["recovery_hours"]
             or q.get("return_frac"))
    if level == 0:
        return [("stop", "This copy of Boann has no losses (they need Boann 11.2.0 or newer): "
                 "turn the losses off or update the app.")]
    if extra and level < 2:
        out.append(("stop", "Ponded water soaking in, frozen ground, snowmelt, soil recovery "
                    "and return flow need Boann 13.3.0 or newer; this copy only has the rain "
                    "losses."))
    if solver not in LOSS_SOLVERS:
        out.append(("stop", "Losses run on {}; pick one of those (now {}).".format(
            solver_phrase(LOSS_SOLVERS), solver)))
    if c.get("mesh") == "quadtree" and q["runon"] and level >= 2:
        if level < 3:
            out.append(("stop", "Ponded water soaking in (run-on) on the quadtree needs Boann "
                        "14.14.1 or newer. Use the uniform grid, or turn run-on off."))
        else:
            out.append(("warn", "Ponded water soaking in (run-on) is approximate on the "
                        "quadtree's coarse cells: each holds one water level, so more or less water "
                        "can soak in than on the uniform grid, and depths can come out low. "
                        "Compare with a uniform-grid run before relying on the depths."))
    if not c["rain"] and not q["melt"] and not (q["runon"] and c["inflows"]):
        out.append(("warn", "The losses act on rain and snowmelt (and, with ponded water "
                    "soaking in, on inflow water); this study has none, so they do nothing."))
    if q["runon"] and q["method"] != "greenampt":
        out.append(("stop", "Ponded water soaking in needs the Green-Ampt method."))
    if q["frozen"] == "limited" and q["frozen_cap"] is None:
        out.append(("stop", "Frozen ground, limited: give how much water it can take (mm)."))
    if q["method"] == "scs":
        if q["cn_landcover"]:
            if src.epsg is None and not src.wkt:
                out.append(("stop", "Curve numbers from land cover need the DEM's coordinate "
                            "system (EPSG code or .prj)."))
            else:
                out.append(("ok", "Curve numbers from NLCD 2021 land cover with soil group {} "
                            "(TR-55); the land cover downloads when the run starts if it is "
                            "not here yet.".format(q["hsg"])))
        elif q["cn"] < 30:
            out.append(("warn", "A curve number of {:g} lets almost no rain run off; most "
                        "ground is 55-95.".format(q["cn"])))
        else:
            out.append(("ok", "Losses: curve number {:g} on every cell.".format(q["cn"])))
    elif q["method"] == "greenampt":
        out.append(("ok", "Losses: Green-Ampt, {} at {:.0%} wetness{}.".format(
            q["texture"], q["saturation"], "; ponded water soaks in" if q["runon"] else "")))
    if q.get("return_frac"):
        if not q.get("return_hours"):
            out.append(("stop", "Return flow: give the time it takes to come back (hours)."))
        elif q["method"] == "none" and not q["frozen"]:
            out.append(("stop", "Return flow gives back water that soaked in: pick a losses "
                        "method (curve number or Green-Ampt) or frozen ground."))
        else:
            out.append(("ok", "Return flow: {:.0%} of the soaked-in water comes back over about "
                        "{:g} h.".format(q["return_frac"], q["return_hours"])))
    if q["melt"] and q["swe"] is None:
        out.append(("warn", "Snowmelt with no snow water equivalent (SWE) melts for as long as "
                    "the series says; give the SWE on the ground to stop it when the snow is "
                    "gone."))
    if q["frozen"] and q["frozen_until"] is None:
        out.append(("ok", "Frozen ground ({}) for the whole run.".format(q["frozen"])))
    return out


def _coarse_placement(study, xmin, ymin, xmax, ymax):
    """Stops for features sub-grid FV and NIT would drop or abort on.

    Both engines place culverts, pumps, bridges and lines on the coarse solver grid. A culvert
    or pump whose ends share one coarse cell is left out of the run. A weir, road, gate or
    breakline is snapped to cell corners and kept only on faces whose two cells have ground.
    A bridge is kept when the deck separates two cell centres and the face midpoint lies on
    the segment, again only where both cells have ground. Anything else aborts the run, or,
    for a breakline, leaves the line out."""
    c = study.cfg

    def inside(x, y):
        return xmin < x < xmax and ymin < y < ymax

    culverts = [q for q in c.get("culverts") or []
                if inside(q["x1"], q["y1"]) and inside(q["x2"], q["y2"])]
    pumps, faces = [], []
    for s in c.get("structures") or []:
        pts = s["pts"]
        if s["kind"] == "pump":
            if inside(pts[0][0], pts[0][1]) and inside(pts[-1][0], pts[-1][1]):
                pumps.append(s)
        elif any(inside(x, y) for x, y in pts):
            faces.append((s["kind"], s["name"], pts))
    for b in c.get("breaklines") or []:
        if any(inside(x, y) for x, y in b["pts"]):
            faces.append(("breakline", b["name"], b["pts"]))
    bridges = [b for b in c.get("bridges") or []
               if inside(b["x1"], b["y1"]) and inside(b["x2"], b["y2"])]
    if not culverts and not pumps and not faces and not bridges:
        return []
    try:
        frame, valid = study._placed()
    except (StudyError, raster.RasterError, OSError) as e:
        return [("stop", str(e))]
    _xll, _ytop, dx, _nx, _ny = frame
    label = "sub-grid FV" if study.solver == "subfv" else "NIT"
    out = []
    for q in culverts:
        if study.placement_cell(q["x1"], q["y1"], frame) == study.placement_cell(
                q["x2"], q["y2"], frame):
            out.append(("stop", "Culvert {}: both ends fall in one {:g} m {} cell, so the run "
                        "leaves it out. Draw it so the ends are in different solver cells, or "
                        "use a smaller cell size.".format(q["name"], dx, label)))
    for s in pumps:
        a, b = s["pts"][0], s["pts"][-1]
        ca, cb = (study.placement_cell(a[0], a[1], frame),
                  study.placement_cell(b[0], b[1], frame))
        if ca == cb:
            out.append(("stop", "Pump {}: its intake and outlet fall in one {:g} m {} cell, so "
                        "the run leaves it out. Place the ends in different solver cells, or "
                        "use a smaller cell size.".format(s["name"], dx, label)))
            continue
        for end, cell in (("intake", ca), ("outlet", cb)):
            j, i = cell
            ny, nx = valid.shape
            if 0 <= j < ny and 0 <= i < nx and valid[j, i]:
                continue
            out.append(("stop", "Pump {}: its {} is on a {:g} m {} cell with no ground, so the "
                        "run stops. Move that end onto the ground.".format(
                            s["name"], end, dx, label)))
    titles = {"breakline": "Breakline"}
    for kind, name, pts in faces:
        if study.crosses_placement_face(pts, frame, valid):
            continue
        title = titles.get(kind, kind.capitalize())
        out.append(("stop", "{} {}: the line does not cross a face between two {:g} m {} "
                    "cells that both have ground, so it never reaches the solver. Draw it "
                    "further across the flow, or use a smaller cell size.".format(
                        title, name, dx, label)))
    for b in bridges:
        pts = [[b["x1"], b["y1"]], [b["x2"], b["y2"]]]
        if study.crosses_bridge_face(pts, frame, valid):
            continue
        out.append(("stop", "Bridge {}: its deck does not cross a face between two {:g} m {} "
                    "cells that both have ground, so the run stops. Draw it across the "
                    "opening, or use a smaller cell size.".format(b["name"], dx, label)))
    return out


def blocking(findings):
    return [t for lv, t in findings if lv == "stop"]
