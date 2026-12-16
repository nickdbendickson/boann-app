"""The one-page (two-sided) run report as a PDF: what went in, the peak-depth and arrival maps,
the gauges, the volume check and how to repeat the run. Written into the results folder as
run_report.pdf and offered for download."""
import datetime
import math
import os

import numpy as np

from . import basemap, raster, results
from .pdf import Document
from .study import PRESETS
from .version import APP_VERSION

INK = (0.11, 0.15, 0.2)
MUTED = (0.4, 0.44, 0.5)
BLUE = (0.12, 0.37, 0.6)
RED = (0.7, 0.15, 0.12)


def _terrain_like(study, grid):
    """The DEM's hillshade on a result grid's cells (source coordinates)."""
    try:
        g = raster.resample(raster.clip(study.source_dem(), *grid.bounds), grid.dx)
    except raster.RasterError:
        return np.full(grid.z.shape, 0.8)
    z = np.full(grid.z.shape, np.nan)
    ny, nx = min(g.ny, grid.ny), min(g.nx, grid.nx)
    z[:ny, :nx] = g.z[:ny, :nx]
    return raster.hillshade(z * study.zk, grid.dx * study.k)


BASEMAP_PX = 1600            # the basemap picture's longer side in a report map


def basemap_png(study, g, step, shape):
    """The study's basemap (USGS topo or imagery, drawn by the service in the DEM's coordinate
    system) over the picture's box, as PNG bytes; None when off or not to be had."""
    src = study.cfg.get("report_basemap") or "topo"
    if src == "none":
        return None
    dem = study.source_dem()
    if dem.geographic:
        return None
    rows, cols = shape
    dx = g.dx * step
    top = g.yll + g.ny * g.dx
    box = (g.xll, top - rows * dx, g.xll + cols * dx, top)
    f = max(1, int(math.ceil(BASEMAP_PX / float(max(rows, cols)))))
    while f > 1 and max(rows, cols) * f > basemap.EXPORT_MAX:
        f -= 1
    if max(rows, cols) * f > basemap.EXPORT_MAX:
        return None
    return basemap.export_image(src, box, cols * f, rows * f, dem.epsg, dem.wkt)


def picture(study, key, max_side=900, base=True):
    """(picture, the layer's meta, its grid, basemap PNG or None). With a basemap the picture is
    RGBA (the result over it, dry cells clear); without, RGB over the hillshade. Markers on."""
    res = results.results_dir(study)
    meta = [m for m in results.available(study) if m["key"] == key][0]
    classes = None
    ens = dict((k, f) for f, k, _t, _u, _r in results.ENSEMBLE_LAYERS)
    if key == "hclass":
        g, classes = results._hazard(study)
        depth = results.read_grid(res, "run.max").z
    elif key == "ens_hmax":                         # a class grid: paint categorical, like hclass
        g = results.read_grid(os.path.join(res, "ensemble"), ens[key])
        classes = np.nan_to_num(g.z).round().astype(int)
        depth = g.z
    elif key in ens:
        g = results.read_grid(os.path.join(res, "ensemble"), ens[key])
        depth = g.z if key != "ens_prob" else np.where(np.isfinite(g.z), 1.0, np.nan)
    else:
        fname = dict((k, f) for f, k, _t, _u, _r, _th in results.LAYERS)[key]
        g = results.read_grid(res, fname)
        depth = results.read_grid(res, "run.max").z
    hs = _terrain_like(study, g)
    step = max(1, int(math.ceil(max(g.ny, g.nx) / float(max_side))))
    v = g.z[::step, ::step]
    wet = (np.nan_to_num(depth) >= 0.03)[::step, ::step]
    if key == "arrival":
        wet &= np.nan_to_num(v, nan=-1) >= 0
    hs = hs[::step, ::step]
    png = basemap_png(study, g, step, v.shape) if base else None
    shade = 205 + 50 * (hs - 0.5)
    rgb = np.repeat(np.clip(shade, 0, 255)[..., None], 3, axis=2)
    if classes is not None:
        cl = classes[::step, ::step]
        col = np.zeros(cl.shape + (3,))
        for k, _d, _v, _p, c, _t in results.HAZARD:
            col[cl == k] = c
    else:
        col = raster.colourise(v, meta["ramp"], meta["min"], meta["max"]).astype(float)
    if png is not None:
        rgb = np.clip(col, 0, 255)
    else:
        rgb = np.where(wet[..., None], 0.15 * rgb + 0.85 * col, rgb)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    alpha = np.where(wet, 215, 0).astype(np.uint8)
    dx = g.dx * step
    top = g.yll + g.ny * g.dx

    def mark(x, y, colour, size):
        c = int((x - g.xll) / dx)
        r = int((top - y) / dx)
        r0, r1 = max(r - size, 0), min(r + size + 1, rgb.shape[0])
        c0, c1 = max(c - size, 0), min(c + size + 1, rgb.shape[1])
        if r0 < r1 and c0 < c1:
            rgb[r0:r1, c0:c1] = (255, 255, 255)
            rgb[r0 + 1:r1 - 1, c0 + 1:c1 - 1] = colour
            alpha[r0:r1, c0:c1] = 255

    s = max(3, rgb.shape[1] // 180)
    for q in study.cfg["inflows"]:
        mark(q["x"], q["y"], (211, 47, 47), s)
    for p in study.cfg["gauges"]:
        mark(p["x"], p["y"], (31, 95, 153), s)
    if png is not None:
        return np.dstack([rgb, alpha]), meta, g, png
    return rgb, meta, g, None


def gauge_rows(study):
    g = results.gauges(study)
    rows = []
    if not g:
        return rows
    t = np.array(g["time_h"])
    for name, s in g["series"].items():
        d = np.array([np.nan if v is None else v for v in s.get("depth", [])], dtype=float)
        sp = np.array([np.nan if v is None else v for v in s.get("speed", [])], dtype=float)
        if not d.size or not np.isfinite(d).any():
            rows.append((name, None, None, None, None))
            continue
        i = int(np.nanargmax(d))
        wet = np.where(d >= 0.03)[0]
        arrive = float(t[wet[0]]) if wet.size else None
        rows.append((name, float(d[i]) if d[i] >= 0.03 else 0.0, float(t[i]) if d[i] >= 0.03
                     else None, arrive, float(np.nanmax(sp)) if sp.size else None))
    return rows


def _f(v, d=2, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return "{:,.{}f}{}".format(v, d, unit)


def _mass_suspect(error_pct):
    """A mass balance to flag: a volume error over 1%, or a non-finite one. NaN fails every
    comparison, so `abs(nan) > 1` is False -- a broken balance must not read as acceptable."""
    if not isinstance(error_pct, (int, float)):
        return False
    return not math.isfinite(error_pct) or abs(error_pct) > 1


def _legend(p, x, y, w, meta):
    stops = raster.RAMPS[meta["ramp"]]
    n = 60
    bar = np.zeros((1, n, 3), dtype=np.uint8)
    for i in range(n):
        bar[0, i] = raster.colourise(np.array([meta["min"] + (meta["max"] - meta["min"]) * i / (n - 1)]),
                                     meta["ramp"], meta["min"], meta["max"])[0]
    del stops
    p.image(bar, x, y, w, 8)
    p.text(x, y - 10, _f(meta["min"], 2), 8, color=MUTED)
    p.text(x + w, y - 10, _f(meta["max"], 2) + ("+" if meta["key"] != "arrival" else "") + " "
           + meta["units"], 8, color=MUTED, align="right")


def _map_box(p, rgb, x, y, w, h, base=None):
    """rgb fitted in the box, centred, over the basemap PNG when there is one; returns the box
    it took."""
    rh, rw = rgb.shape[:2]
    if rw <= 0 or rh <= 0:                      # a degenerate (0-dimension) result image
        return x, y, 0, 0
    s = min(w / rw, h / rh)
    dw, dh = rw * s, rh * s
    ox, oy = x + (w - dw) / 2, y + (h - dh) / 2
    if base is not None:
        p.image(base, ox, oy, dw, dh)
    p.image(rgb, ox, oy, dw, dh)
    p.rect(ox, oy, dw, dh, stroke=(0.6, 0.65, 0.7), width=0.5)
    return ox, oy, dw, dh


def build(study, run_status=None):
    """The report's bytes."""
    c = study.cfg
    dem = study.source_dem()
    layers = results.available(study)
    ensemble_only = not any(m["key"] == "depth" for m in layers)
    if ensemble_only and not any(m["key"] == "ens_p50" for m in layers):
        raise ValueError("there are no results to report yet")
    mass = results.mass(study) or {}
    rec = results.record(study) or {}
    doc = Document(title="Boann flood study: " + c["name"])
    W, H = doc.size
    L, R = 40, W - 40
    p = doc.page()
    # heading
    p.rect(0, H - 62, W, 62, fill=(0.08, 0.2, 0.31))
    p.text(L, H - 32, "Flood study: " + c["name"], 17, True, (1, 1, 1))
    p.text(L, H - 50, "Boann app {} - engine {} - {}".format(
        APP_VERSION, rec.get("boann_version", "?"), datetime.date.today().isoformat()), 9,
        color=(0.75, 0.82, 0.9))
    p.rect(L, H - 88, R - L, 18, fill=(1.0, 0.96, 0.84))
    p.text(L + 6, H - 82, "For planning and screening. Not an official hazard classification; "
           "the results depend on the inputs below.", 8.5, color=INK)
    # inputs
    y = H - 110
    p.text(L, y, "Inputs", 11, True, INK)
    y -= 14
    area = c["area"] or list(dem.bounds)
    um = study.k
    inflow_txt = "; ".join(
        "{} peak {:,.0f} m3/s".format(q["name"], max((v for _t, v in q["series"]), default=0.0))
        for q in c["inflows"]) or "none"
    rain_txt = "none"
    if c["rain"]:
        s = c["rain"]
        tot = sum(0.5 * (s[i][1] + s[i + 1][1]) * (s[i + 1][0] - s[i][0]) for i in range(len(s) - 1))
        rain_txt = "{:,.0f} mm in all, peak {:,.1f} mm/h".format(
            tot, max((v for _t, v in s), default=0.0))
    items = [
        ("Terrain", "{} ({}, {:g} {} cells{})".format(
            os.path.basename(c["dem"]), "EPSG:{}".format(dem.epsg) if dem.epsg else "no CRS",
            dem.dx, dem.units or "?", ", heights x {:.4g} to metres".format(study.zk)
            if study.zk != 1.0 else "")),
        ("Model", "{} setting: {} solver, {:g} m cells, Manning's n {:g}, {:g} h{}".format(
            PRESETS[c["preset"]]["label"], study.solver, study.cell, c["roughness"], c["hours"],
            "" if not study.subgrid_r else ", sub-grid r {} on a {:g} m DEM".format(
                study.subgrid_r, study.dem_cell))),
        ("Area", "{:,.2f} x {:,.2f} km; water leaves at edges {}".format(
            (area[2] - area[0]) * um / 1000, (area[3] - area[1]) * um / 1000, c["edges"] or "none")),
        ("Inflows", inflow_txt),
        ("Rain", rain_txt),
    ]
    lq = c.get("losses")
    if lq:
        parts = [{"scs": "curve number " + ("from land cover, soil group " + lq["hsg"]
                                            if lq["cn_landcover"] else "{:g}".format(lq["cn"])),
                  "greenampt": "Green-Ampt, {} at {:.0%} wetness".format(lq["texture"],
                                                                         lq["saturation"]),
                  "none": "no soil method"}[lq["method"]]]
        if lq["runon"]:
            parts.append("ponded water soaks in")
        if lq["frozen"]:
            parts.append("frozen ground ({})".format(lq["frozen"]))
        if lq["melt"]:
            parts.append("snowmelt" + (", {:g} mm SWE".format(lq["swe"]) if lq["swe"] is not None
                                       else ""))
        if lq["recovery_hours"]:
            parts.append("recovers after {:g} h dry".format(lq["recovery_hours"]))
        if lq.get("return_frac"):
            parts.append("{:.0%} returns (time constant {:g} h)".format(
                lq["return_frac"], lq.get("return_hours") or 0))
        rl = (results.record(study) or {}).get("losses")
        if rl and rl.get("loss_m3") is not None:
            parts.append("{:,.0f} m3 soaked up".format(rl["loss_m3"]))
            if rl.get("mean_return_depth_m"):      # Boann's run record has no return_m3
                parts.append("{:.1f} mm came back on average".format(
                    1000.0 * rl["mean_return_depth_m"]))
        items.append(("Losses", "; ".join(parts)))
    e = c.get("ensemble")
    if e and e.get("on"):
        from .study import ensemble_count
        items.append(("Ensemble", "{} runs; Manning's n factors {}; inflow factors {}".format(
            ensemble_count(e),
            ", ".join("{:g}".format(v) for v in e.get("nscale") or []) or "unchanged",
            ", ".join("{:g}".format(v) for v in e.get("qscale") or []) or "unchanged")))
    if c.get("dem_source"):
        items.insert(1, ("Source", c["dem_source"]))
    if c.get("landcover"):
        items.append(("Roughness", "Manning's n from NLCD 2021 land cover by class; {:g} where "
                      "no class".format(c["roughness"])))
    parts = []
    if c.get("culverts") or c.get("bridges"):
        parts.append("{} culvert(s): {}; {} bridge(s): {}".format(
            len(c.get("culverts", [])), ", ".join(q["name"] for q in c.get("culverts", []))
            or "-", len(c.get("bridges", [])), ", ".join(b["name"] for b in c.get("bridges", []))
            or "-"))
    if c.get("structures"):
        parts.append(", ".join("{} {}".format(s["kind"], s["name"]) for s in c["structures"]))
    if parts:
        items.append(("Structures", "; ".join(parts)))
    ws = c.get("watershed")
    if ws:
        items.append(("Watershed", "{:.3g} km2 above the outlet picked{}".format(
            ws["area_km2"], "; it reaches the DEM's edge" if ws.get("touches_edge") else "")))
    for k, v in items:
        p.text(L, y, k, 8.5, True, MUTED)
        y = p.para(L + 62, y, v, R - L - 62, 8.5, color=INK, leading=1.25) - 1
    if ensemble_only:
        return _ensemble_pages(doc, p, study, y, L, R)
    # depth map
    y -= 6
    rgb, meta, _g, base = picture(study, "depth")
    mh = 300
    p.text(L, y, "Peak depth", 11, True, INK)
    _legend(p, R - 170, y - 2, 170, meta)
    _map_box(p, rgb, L, y - 16 - mh, R - L, mh, base)
    y = y - 16 - mh - 14
    p.text(L, y, "Red squares: inflows. Blue squares: gauges. " + (
        "Basemap: {}.".format((basemap.SOURCES.get(c.get("report_basemap") or "topo")
                               or basemap.SOURCES["topo"])[1])
        if base is not None else "Shading: the terrain."), 7.5, color=MUTED)
    # numbers
    y -= 18
    p.text(L, y, "Results", 11, True, INK)
    y -= 14
    by = dict((m["key"], m) for m in layers)
    area_max = max(mass.get("area_km2") or [0])
    rows = [("Highest peak depth", _f(by["depth"]["peak"], 2, " m")),
            ("Highest peak speed", _f(by.get("speed", {}).get("peak"), 2, " m/s")
             + " (the inflow cell can be fastest)"),
            ("Largest wet area", _f(area_max, 3, " km2")),
            ("Last arrival in the area", _f(by.get("arrival", {}).get("peak"), 2, " h")),
            ("Water in / out at edges", "{} / {} m3".format(
                _f((mass.get("inflow_total_m3") or 0) + (mass.get("rain_total_m3") or 0), 0),
                _f(mass.get("outflow_total_m3"), 0))),
            ("Volume error", _f(mass.get("error_pct"), 4, " %")
             + ("  CHECK THE RUN" if _mass_suspect(mass.get("error_pct")) else "")),
            ("Run", "{} on {}, {}".format(rec.get("solver", "?"), rec.get("device", "?"),
                                          _f(rec.get("wall_s"), 0, " s")))]
    for k, v in rows:
        p.text(L, y, k, 8.5, True, MUTED)
        y = p.para(L + 130, y, v, R - L - 130, 8.5, color=INK, leading=1.25) - 1
    if rec.get("warnings"):
        for wtxt in rec["warnings"]:
            y = p.para(L, y, "Warning: " + str(wtxt), R - L, 8.5, color=RED) - 1
    p.text(W / 2, 20, "Page 1 of 3", 7.5, color=MUTED, align="center")

    # page 2
    q = doc.page()
    y = H - 50
    if "arrival" in by:
        rgb, meta, _g, base = picture(study, "arrival")
        q.text(L, y, "Arrival time (water deeper than 3 cm)", 11, True, INK)
        _legend(q, R - 170, y - 2, 170, meta)
        _map_box(q, rgb, L, y - 16 - 280, R - L, 280, base)
        y = y - 16 - 280 - 26
    rows = gauge_rows(study)
    if rows:
        q.text(L, y, "Gauges", 11, True, INK)
        y -= 15
        cols = [L, L + 140, L + 240, L + 340, L + 440]
        for i, h in enumerate(("Gauge", "Peak depth (m)", "Time of peak (h)", "Arrival (h)",
                               "Peak speed (m/s)")):
            q.text(cols[i], y, h, 8.5, True, MUTED)
        y -= 12
        for name, d, tp, ta, sp in rows[:18]:
            for i, v in enumerate((name, _f(d, 2), _f(tp, 2), _f(ta, 2), _f(sp, 2))):
                q.text(cols[i], y, v, 8.5, color=INK)
            y -= 11.5
        y -= 10
    if mass.get("time_h"):
        q.text(L, y, "Wet area over time", 11, True, INK)
        y -= 10
        cx0, cy0, cw, ch = L + 30, y - 120, R - L - 40, 110
        q.rect(cx0, cy0, cw, ch, stroke=(0.8, 0.83, 0.86), width=0.5)
        t = mass["time_h"]
        a = mass["area_km2"]
        t1 = max(t) or 1.0
        a1 = (max(a) or 1.0) * 1.05
        q.line([(cx0 + cw * ti / t1, cy0 + ch * ai / a1) for ti, ai in zip(t, a)], BLUE, 1.2)
        for k in range(5):
            q.text(cx0 - 4, cy0 + ch * k / 4 - 3, _f(a1 * k / 4, 3), 7, color=MUTED, align="right")
            q.text(cx0 + cw * k / 4, cy0 - 10, _f(t1 * k / 4, 1), 7, color=MUTED, align="center")
        q.text(cx0 + cw, cy0 - 20, "hours", 7, color=MUTED, align="right")
        q.text(cx0, cy0 + ch + 4, "km2", 7, color=MUTED)
        y = cy0 - 34
    q.text(L, y, "Repeat this run", 11, True, INK)
    y -= 14
    y = q.para(L, y, "The study folder holds the Boann case this run used. From the model folder: "
               "boann run case.toml  (or python -m boann.hydro run case.toml). Outputs "
               "(GeoTIFF, GeoJSON, CSV) and the run record run_run.json are in model/results.",
               R - L, 8.5, color=INK)
    y = q.para(L, y - 2, "Study folder: " + study.folder, R - L, 8, color=MUTED)
    if study.k != 1.0:
        y = q.para(L, y - 2, "The DEM is in feet: Boann ran it in metres and the app put the "
                   "outputs back on the DEM's grid. Depths, levels and speeds are in metres.",
                   R - L, 8, color=MUTED)
    q.text(W / 2, 20, "Page 2 of 3", 7.5, color=MUTED, align="center")

    # page 3: hazard classes and the notes the app made writing the model
    h = doc.page()
    y = H - 50
    hz = results.hazard_summary(study)
    if hz:
        try:
            rgb, _meta, _g, base = picture(study, "hclass")
            h.text(L, y, "Hazard class (Australian Rainfall and Runoff 2019, H1-H6)", 11, True, INK)
            _map_box(h, rgb, L, y - 16 - 260, R - L, 260, base)
            y = y - 16 - 260 - 22
        except Exception:
            h.text(L, y, "Hazard class (Australian Rainfall and Runoff 2019, H1-H6)", 11, True, INK)
            y -= 18
        for row in hz:
            col = tuple(int(row["colour"][i:i + 2], 16) / 255.0 for i in (1, 3, 5))
            h.rect(L, y - 2, 12, 9, fill=col)
            h.text(L + 18, y, row["class"], 8.5, True, INK)
            h.text(L + 44, y, _f(row["area_km2"], 3, " km2"), 8.5, color=INK)
            y = h.para(L + 120, y, row["meaning"], R - L - 120, 8.5, color=INK) - 2
        y = h.para(L, y - 4, "Classes use each cell's peak depth, peak speed and peak depth x "
                   "speed over the whole run. They describe the danger to people, vehicles and "
                   "buildings; they are not a dam's hazard classification.", R - L, 8,
                   color=MUTED) - 8
    notes = []
    p_notes = os.path.join(study.model, "app_notes.json")
    if os.path.isfile(p_notes):
        import json
        with open(p_notes, encoding="utf-8") as f:
            notes = json.load(f)
    if notes:
        h.text(L, y, "Model notes", 11, True, INK)
        y -= 14
        for n in notes[:30]:
            y = h.para(L, y, "- " + str(n), R - L, 8.5, color=INK) - 1
    h.text(W / 2, 20, "Page 3 of 3", 7.5, color=MUTED, align="center")
    del run_status
    return doc.bytes()


def _ensemble_pages(doc, p, study, y, L, R):
    """The spread, when the run was an ensemble and there is no single-run peak grid."""
    if y < 360:
        p = doc.page()
        y = doc.size[1] - 48
    y -= 6
    rgb, meta, _g, base = picture(study, "ens_p50")
    mh = 280
    p.text(L, y, "Median peak depth", 11, True, INK)
    _legend(p, R - 170, y - 2, 170, meta)
    _map_box(p, rgb, L, y - 16 - mh, R - L, mh, base)
    y = y - 16 - mh - 16
    rec = results.record(study) or {}
    p.para(L, y, "Ensemble of {} runs. This map is the median peak depth across them. The "
           "files also hold the 10th and 90th percentile, the highest peak of any run, and "
           "the share of runs whose peak depth reaches 0.3 m.".format(rec.get("members") or "?"),
           R - L, 8.5, color=INK)
    return doc.bytes()


def write(study):
    data = build(study)
    out = os.path.join(results.results_dir(study), "run_report.pdf")
    with open(out, "wb") as f:
        f.write(data)
    return out
