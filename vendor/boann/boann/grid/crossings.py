"""Culvert finder and culvert-file tools (Boann 10.10.0): one shared list of culverts for every
engine.

Where a road or rail line crosses a drainage line, water passes under it through a culvert or
a bridge that a bare-earth DEM does not show. This module finds those crossings, writes them
to ONE editable culvert file (GeoJSON), and turns that file into the culvert file a Boann deck
reads (`culvertfile`). The Runner, a standalone Boann case and an export to another model all
read the same list, so their results can be compared crossing for crossing.

Every crossing it finds is a GUESS, never a survey: its name starts with "guess:", `surveyed`
is false and its size is a placeholder (one 1.2 x 0.9 m box) until an engineer sizes it. The
flood engines never call this module: a case models only the culverts in its culvert file.

    from DamSafety_Core.boann.grid import crossings as X
    rows = X.guess_crossings(roads, channels)                 # roads x channels -> guesses
    chans = X.channels_from_dem(z, x0, y0, dx, min_area_m2)   # drainage lines from a DEM
    X.set_inverts(rows, z, x0, y0, dx)                        # lowest ground near each end
    X.write_geojson("culverts.geojson", rows, crs="EPSG:26914")
    rows = X.read_geojson("culverts.geojson")
    X.write_culvert_file("run.culvert", X.specs(rows), x0=xll, y0=yll)
    problems = X.check(culverts, grid, z)                     # before a run, not during it

`boann prep culverts | deck | check` are the commands.
"""
import json
import math

import numpy as np

GUESS_SPAN_M = 1.2             # a guess is one box this wide ...
GUESS_RISE_M = 0.9             # ... and this high, until an engineer sizes it
GUESS_LENGTH_M = 12.0          # the short line across the road a guess starts as
BURN_MARGIN_M = 10.0           # added on each side of the barrel for the side slopes
MATCH_M = 75.0                 # a guess this near a known culvert is the same crossing
INVERT_RADIUS_M = 5.0          # inverts: lowest ground within this (or the opening) of an end
CHECK_INVERT_TOL_M = 0.5       # an invert this far above the ground at its end floats
N_DEFAULT = 0.013
FT = 0.3048                    # the shared file's US unit (international foot), in metres


# ------------------------------------------------------------------------- geometry --
def _cross(a, b, c, d):
    """Intersection of segments a-b and c-d, or None."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    den = rx * sy - ry * sx
    if abs(den) < 1e-9:
        return None
    t = ((cx - ax) * sy - (cy - ay) * sx) / den
    u = ((cx - ax) * ry - (cy - ay) * rx) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (ax + t * rx, ay + t * ry)
    return None


def first_cross(line_a, line_b, with_seg=False):
    """The first crossing of polyline a (in a's order) with polyline b; with_seg also returns
    the segment of b it crosses."""
    for i in range(len(line_a) - 1):
        for j in range(len(line_b) - 1):
            hit = _cross(line_a[i], line_a[i + 1], line_b[j], line_b[j + 1])
            if hit:
                return (hit, (line_b[j], line_b[j + 1])) if with_seg else hit
    return (None, None) if with_seg else None


def unit(a, b):
    dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 0 else None


def mid(line):
    pts = list(line)
    if not pts:
        return None
    if len(pts) == 1:
        return (float(pts[0][0]), float(pts[0][1]))
    a, b = pts[0], pts[-1]
    return ((float(a[0]) + float(b[0])) / 2.0, (float(a[1]) + float(b[1])) / 2.0)


def dist_to_line(x, y, line):
    pts = [(float(p[0]), float(p[1])) for p in line]
    if len(pts) == 1:
        return math.hypot(x - pts[0][0], y - pts[0][1])
    best = float("inf")
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def _bbox(line):
    a = np.asarray(line, dtype=float)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


# --------------------------------------------------------------------------- finder --
def guess_crossings(roads, channels, length_m=GUESS_LENGTH_M):
    """A road crossing a channel or a mapped depression is a guess, not a survey: one row per
    (road, channel) pair that cross, at their first crossing along the road.

    roads and channels are lists of polylines, each a list of (x, y). Each row: name, kind,
    shape, barrels, width_m, height_m, source "guess", surveyed False, line (a length_m line
    across the road's chord through the crossing), note, xy (the crossing) and chan_dir (the
    crossed channel segment's direction)."""
    out = []
    cboxes = [(_bbox(c) if len(c) >= 2 else None) for c in (channels or [])]
    for ri, road in enumerate(roads or []):
        if len(road) < 2:
            continue
        rx0, ry0, rx1, ry1 = _bbox(road)
        for ci, chan in enumerate(channels or []):
            if len(chan) < 2:
                continue
            cx0, cy0, cx1, cy1 = cboxes[ci]
            if cx0 > rx1 or cx1 < rx0 or cy0 > ry1 or cy1 < ry0:
                continue                         # cannot cross; same rows, found faster
            hit, seg = first_cross(road, chan, with_seg=True)
            if not hit:
                continue
            # a short line across the road, so the barrel has two ends
            ax, ay = road[0]
            bx, by = road[-1]
            dx, dy = bx - ax, by - ay
            n = (dx * dx + dy * dy) ** 0.5 or 1.0
            px, py = -dy / n * (length_m / 2.0), dx / n * (length_m / 2.0)
            out.append({
                "name": "guess: road {} crosses channel {}".format(ri + 1, ci + 1),
                "kind": "culvert",
                "shape": "box",
                "barrels": 1,
                "width_m": GUESS_SPAN_M,
                "height_m": GUESS_RISE_M,
                "source": "guess",
                "surveyed": False,
                "line": [(hit[0] - px, hit[1] - py), (hit[0] + px, hit[1] + py)],
                "note": "not surveyed; a road crossing a depression or channel",
                "xy": (hit[0], hit[1]),
                "chan_dir": unit(seg[0], seg[1]),
            })
    return out


def burn_line(g, margin_m=BURN_MARGIN_M, crs_unit_m=1.0):
    """A crossing's barrel line, upstream end first: along the channel through the crossing
    point (a guess's own line is across the road chord and only 12 m long), barrel length +
    2 x margin long (the guess length when there is no barrel length). The line and the margin
    are in CRS units of crs_unit_m metres; barrel_len_m is metres."""
    line = [(float(p[0]), float(p[1])) for p in g["line"]]
    xy = g.get("xy") or mid(line)
    d = g.get("chan_dir")
    if d is None:
        (ax, ay), (bx, by) = line[0], line[-1]
        d = unit((ax, ay), (bx, by)) or (1.0, 0.0)
    L0 = math.hypot(line[-1][0] - line[0][0], line[-1][1] - line[0][1])
    L = (float(g["barrel_len_m"]) / crs_unit_m + 2.0 * margin_m if g.get("barrel_len_m")
         else L0)
    L = max(L, L0)
    h = 0.5 * L
    return [(xy[0] - d[0] * h, xy[1] - d[1] * h), (xy[0] + d[0] * h, xy[1] + d[1] * h)]


def drop_near(guesses, lines, drop_m=MATCH_M):
    """(kept, dropped): a guess whose line's middle is within drop_m of any of `lines` (known
    culverts or bridges) is the same crossing and is dropped."""
    lines = [ln for ln in lines or [] if ln is not None and len(ln)]
    kept, dropped = [], []
    for g in guesses or []:
        c = mid(g.get("line") or [])
        if c is not None and any(dist_to_line(c[0], c[1], ln) <= drop_m for ln in lines):
            dropped.append(g)
        else:
            kept.append(g)
    return kept, dropped


def merge_close(rows, min_sep):
    """(kept, merged): a guess whose crossing point is within min_sep of one already kept is
    the same crossing (drainage lines traced from a DEM can run side by side along a flat
    valley floor) and is merged into it; the first one stays."""
    kept, merged = [], []
    for g in rows or []:
        x, y = g.get("xy") or mid(g["line"])
        if any(math.hypot(x - k[0], y - k[1]) < min_sep for k in
               ((q.get("xy") or mid(q["line"])) for q in kept)):
            merged.append(g)
        else:
            kept.append(g)
    return kept, merged


_STEP = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}      # flow.py D4 codes: N E S W


def channels_from_dem(z, x0, y0, dx, min_area_m2, backend="auto", log=None):
    """Drainage lines of a north-up DEM (top-left x0 / y0, cell dx; NaN = no data): the cells
    draining at least min_area_m2, traced downstream from each channel head to the edge or to a
    line already traced, as polylines of cell centres (D4, on the filled surface, as
    grid/flow.py routes it)."""
    from . import flow as FL
    z = np.asarray(z, dtype=np.float64)
    direction, accum, _info = FL.flow_accum(z, backend=backend, log=log)
    ny, nx = z.shape
    chan = (accum * dx * dx >= float(min_area_m2)) & (direction >= 0)
    # a head is a channel cell no channel cell drains into
    fed = np.zeros_like(chan)
    jj, ii = np.nonzero(chan)
    for j, i in zip(jj.tolist(), ii.tolist()):
        d = int(direction[j, i])
        if d in _STEP:
            a, b = j + _STEP[d][0], i + _STEP[d][1]
            if 0 <= a < ny and 0 <= b < nx:
                fed[a, b] = True
    heads = chan & ~fed
    order = np.argsort(-accum[heads], kind="stable")       # nothing depends on it; tidy ids
    hj, hi = np.nonzero(heads)
    seen = np.zeros_like(chan)
    out = []
    for k in order.tolist():
        j, i = int(hj[k]), int(hi[k])
        pts = []
        while True:
            pts.append((x0 + (i + 0.5) * dx, y0 - (j + 0.5) * dx))
            if seen[j, i]:
                break
            seen[j, i] = True
            d = int(direction[j, i])
            if d not in _STEP:
                break
            a, b = j + _STEP[d][0], i + _STEP[d][1]
            if not (0 <= a < ny and 0 <= b < nx) or direction[a, b] < 0:
                break
            j, i = a, b
        if len(pts) >= 2:
            out.append(pts)
    return out


def lowest_ground(z, x0, y0, dx, x, y, r):
    """Lowest finite cell of a north-up grid whose centre is within r of (x, y), or None."""
    z = np.asarray(z, dtype=float)
    ny, nx = z.shape
    c0 = max(0, int(math.floor((x - r - x0) / dx)))
    c1 = min(nx, int(math.ceil((x + r - x0) / dx)) + 1)
    r0 = max(0, int(math.floor((y0 - y - r) / dx)))
    r1 = min(ny, int(math.ceil((y0 - y + r) / dx)) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    xs = x0 + (np.arange(c0, c1) + 0.5) * dx
    ys = y0 - (np.arange(r0, r1) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys)
    w = z[r0:r1, c0:c1]
    ok = np.isfinite(w) & (np.hypot(X - x, Y - y) <= r)
    return float(w[ok].min()) if ok.any() else None


def invert_radius(width_m, barrels):
    return max(INVERT_RADIUS_M, float(width_m) * max(1, int(barrels)))


def set_inverts(rows, z, x0, y0, dx, crs_unit_m=1.0):
    """Rows without inverts get the lowest ground within invert_radius of each end of their
    barrel line (burn_line), read on the given (fine) grid of elevations in metres; the grid's
    coordinates are in a CRS unit of crs_unit_m metres. Returns notes."""
    notes = []
    for g in rows or []:
        if g.get("invert_up_m") is not None and g.get("invert_dn_m") is not None:
            continue
        line = g.get("barrel_line") or burn_line(g, BURN_MARGIN_M / crs_unit_m, crs_unit_m)
        r = invert_radius(g.get("width_m") or GUESS_SPAN_M, g.get("barrels") or 1) / crs_unit_m
        inv = [lowest_ground(z, x0, y0, dx, p[0], p[1], r) for p in (line[0], line[-1])]
        if None in inv:
            notes.append("{}: no ground at an end; inverts left unset".format(g.get("name")))
            continue
        g["invert_up_m"], g["invert_dn_m"] = inv
        g["invert_note"] = "inverts = lowest ground within {:.0f} m of each end".format(
            r * crs_unit_m)
    return notes


# -------------------------------------------------------------------- culvert files --
# The shared culvert file carries its sizes and inverts in US units (feet; the default) or in
# metres: the keys say which (span_ft / span_m ...) and "units" records it. Coordinates are the
# DEM's own. read_geojson accepts either and hands back metres.
SIZE_KEYS = ("span", "rise", "invert_up", "invert_dn", "length")
UNITS = {"us": ("ft", FT), "si": ("m", 1.0)}
GEOMETRY_WORDS = ("polyline", "line", "multiline", "point", "polygon", "geometry")


def _shape(row, name):
    """A row's shape, "box" or "pipe", in whatever case it was written; "box" without one.
    Anything else is refused: as a box it would run with an opening nobody asked for."""
    word = row.get("shape")
    s = "box" if _blank(word) else str(word).strip().lower()
    if s not in ("box", "pipe"):
        raise ValueError("culvert {}: shape must be box or pipe, not {!r} (a round culvert is a "
                         "pipe; give an arch as a box of its span and rise)".format(name, word))
    return s


def _blank(v):
    """True for a property a file leaves out: null, NaN or an empty text cell."""
    return v is None or v != v or (isinstance(v, str) and not v.strip())


def _any_case(p):
    """A feature's properties with shape, barrels and the sizes under their own names where the
    file spells them in another case ("Barrels"); the name as documented goes first unless it is
    blank. A "Shape" that is the geometry's type (Polyline), as GIS tables have, is no shape."""
    for k in list(p):
        key = str(k).strip().lower()
        base, _, unit = key.rpartition("_")
        if key == k or not (key in ("shape", "barrels") or
                            (unit in ("ft", "m") and base in SIZE_KEYS)):
            continue
        if key == "shape" and str(p[k]).strip().lower().startswith(GEOMETRY_WORDS):
            continue
        if _blank(p.get(key)):
            p[key] = p[k]
    return p


def guessed_sizes(row, name):
    """Which of a read_geojson row's "span" and "rise" to_feature would fill with the guess: a
    size left out or 0. None for a pipe with either, its diameter."""
    gone = [k for k in ("span", "rise") if not row.get(k + "_m")]
    return [] if len(gone) == 1 and _shape(row, name) == "pipe" else gone


def to_feature(g, units="us"):
    """One row (sizes in metres, *_m keys) as a GeoJSON LineString feature (the barrel line,
    upstream end first) with its sizes in `units` ("us" feet, "si" metres). A size a row lacks is
    the guess's; a pipe is round, so one with a single size has it for both. A shape that is
    neither box nor pipe is refused."""
    sfx, f = UNITS[units]
    line = g.get("barrel_line") or burn_line(g)

    def conv(v):
        return None if v is None else round(float(v) / f, 4)

    name = g.get("name") or "culvert"
    shape = _shape(g, name)
    span, rise = g.get("width_m"), g.get("height_m")
    if shape == "pipe":
        rise = rise or span or GUESS_RISE_M
        span = span or rise
    props = {"name": name,
             "shape": shape,
             "span_" + sfx: conv(span or GUESS_SPAN_M),
             "rise_" + sfx: conv(rise or GUESS_RISE_M),
             "barrels": int(g.get("barrels") or 1),
             "n": float(g.get("n") or N_DEFAULT),
             "invert_up_" + sfx: conv(g.get("invert_up_m")),
             "invert_dn_" + sfx: conv(g.get("invert_dn_m")),
             "length_" + sfx: conv(g.get("barrel_len_m")),
             "source": g.get("source") or "guess",
             "surveyed": bool(g.get("surveyed")) and str(g["surveyed"]).strip().lower()
             not in ("", "false", "f", "no", "n", "0"),
             "note": g.get("note") or "",
             "units": "feet" if units == "us" else "metres"}
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString",
                         "coordinates": [[float(p[0]), float(p[1])] for p in line]}}


def write_geojson(path, rows, crs=None, units="us"):
    """The shared culvert file: a GeoJSON FeatureCollection of barrel lines (upstream end
    first), sizes and inverts in `units` ("us" feet by default, "si" metres). `crs` (e.g.
    'EPSG:2266') is recorded as the collection's "crs" name."""
    fc = {"type": "FeatureCollection", "features": [to_feature(g, units) for g in rows or []]}
    if crs:
        fc["crs"] = {"type": "name", "properties": {"name": str(crs)}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=1)
    return path


def read_geojson(path):
    """Rows of a shared culvert file: dicts with its properties, the sizes and inverts as
    span_m, rise_m, invert_up_m, invert_dn_m and length_m in metres whichever unit the file
    used (a key ending _ft is feet; a blank one is left out), shape and barrels under those
    names whatever case the file has them in, and "line" (the barrel line, upstream end first).
    A feature without two points, or with a size that is no number, is refused."""
    with open(path, encoding="utf-8") as f:
        fc = json.load(f)
    rows = []
    for k, ft in enumerate(fc.get("features") or [], 1):
        g = ft.get("geometry") or {}
        coords = g.get("coordinates") or []
        if g.get("type") == "MultiLineString" and coords:
            coords = coords[0]
        if g.get("type") not in ("LineString", "MultiLineString") or len(coords) < 2:
            raise ValueError("{} feature {}: a culvert needs a line with two ends".format(path, k))
        p = _any_case(dict(ft.get("properties") or {}))
        for key in SIZE_KEYS:
            v_ft, v_m = p.pop(key + "_ft", None), p.pop(key + "_m", None)
            v, sfx, f = (v_ft, "_ft", FT) if _blank(v_m) else (v_m, "_m", 1.0)
            if _blank(v):
                continue
            try:
                p[key + "_m"] = float(v) * f
            except (TypeError, ValueError):
                raise ValueError("culvert {}: {} is not a number: {!r}".format(
                    p.get("name") or "feature {}".format(k), key + sfx, v)) from None
        p["line"] = [(float(c[0]), float(c[1])) for c in coords]
        rows.append(p)
    return rows


def safe_name(nm):
    return "".join(ch if ch.isalnum() or ch in "-_.:" else "_" for ch in str(nm or "culvert"))


def specs(rows):
    """write_culvert_file specs from read_geojson rows (ends = the line's first and last
    points; repeated names get "-<n>"). A pipe's one size is its diameter. A row without both
    inverts or a size it needs, or with a shape that is neither box nor pipe, is refused."""
    counts = {}
    for r in rows:
        counts[r.get("name") or ""] = counts.get(r.get("name") or "", 0) + 1
    out = []
    for k, r in enumerate(rows):
        nm = r.get("name") or "culvert"
        if not r.get("name") or counts[r["name"]] > 1:
            nm = "{}-{}".format(nm, k + 1)
        if r.get("invert_up_m") is None or r.get("invert_dn_m") is None:
            raise ValueError("culvert {}: invert_up_m and invert_dn_m are needed".format(nm))
        shape = _shape(r, nm)
        span, rise = r.get("span_m"), r.get("rise_m")
        if shape == "pipe":
            span = rise if span is None else span
            rise = span if rise is None else rise
        if span is None or rise is None:
            raise ValueError("culvert {}: {} needed for a {}".format(
                nm, "span or rise (its diameter) is" if shape == "pipe" else
                "span and rise are" if span is None and rise is None else
                "span is" if span is None else "rise is", shape))
        a, b = r["line"][0], r["line"][-1]
        out.append({"name": safe_name(nm), "up": [float(a[0]), float(a[1])],
                    "dn": [float(b[0]), float(b[1])],
                    "shape": shape, "span": float(span), "rise": float(rise),
                    "inv_up": float(r["invert_up_m"]), "inv_dn": float(r["invert_dn_m"]),
                    "barrels": max(1, int(r.get("barrels") or 1)),
                    "n": float(r.get("n") or N_DEFAULT),
                    "length": float(r["length_m"]) if r.get("length_m") else None})
    return out


def write_culvert_file(path, specs_, x0=0.0, y0=0.0, writer="Boann"):
    """A deck's culvert file (hydro/culvert.py read_culverts): one line per spec, the ends
    shifted by (-x0, -y0) into the deck's coordinates."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# culvert links written by {}: name x_up y_up x_dn y_dn key=value\n"
                .format(writer))
        for sp in specs_:
            kv = ["shape={}".format(sp["shape"]), "span={:.4f}".format(sp["span"]),
                  "rise={:.4f}".format(sp["rise"]), "inv_up={:.4f}".format(sp["inv_up"]),
                  "inv_dn={:.4f}".format(sp["inv_dn"]), "barrels={}".format(sp["barrels"]),
                  "n={:.4f}".format(sp["n"])]
            if sp.get("length"):
                kv.append("length={:.3f}".format(sp["length"]))
            f.write("{} {:.3f} {:.3f} {:.3f} {:.3f} {}\n".format(
                sp["name"], sp["up"][0] - x0, sp["up"][1] - y0, sp["dn"][0] - x0,
                sp["dn"][1] - y0, " ".join(kv)))
    return path


# --------------------------------------------------------------------------- checks --
def check(culverts, grid, z, coupling="patch", depth_for=None, sense_for=None, units="si"):
    """Problems a culvert file would cause on a deck, found before the run: a list of
    (culvert name, "error" | "warning", text). `culverts` are hydro/culvert.py Culverts in
    the deck's coordinates, `grid` a bc9.Grid, `z` its bed (m). Errors: an end off the grid,
    an end with no cell below the soffit, inlet and outlet patches that overlap, two culverts
    sharing cells. Warning: an invert more than CHECK_INVERT_TOL_M above the lowest ground of
    its end patch (the barrel floats above the channel). Elevations are metres; `units` "us"
    words the warnings in feet."""
    from ..hydro import culvert as CV
    out = []
    owner = {}
    for c in culverts:
        for end, nm in ((c.up, "upstream"), (c.dn, "downstream")):
            j, i = grid.cell_of(*end)
            if not grid.inside(j, i) or not grid.valid[j, i]:
                out.append((c.name, "error", "its {} end is off the grid".format(nm)))
        if any(p[0] == c.name and p[1] == "error" for p in out):
            continue
        try:
            pin, pout, _sin, _sout = CV.patches(
                c, grid, z, coupling, depth_for(c) if depth_for else 0.0,
                sense_for(c) if sense_for else 0.0)
        except CV.CulvertError as e:
            out.append((c.name, "error", str(e)))
            continue
        for cells, inv, nm in ((pin, c.inv_up, "upstream"), (pout, c.inv_dn, "downstream")):
            low = min(float(z[j, i]) for j, i in cells)
            if inv > low + CHECK_INVERT_TOL_M:
                sfx, f = UNITS[units]
                out.append((c.name, "warning", "its {} invert {:.2f} {s} is {:.2f} {s} above "
                            "the lowest ground at that end ({:.2f} {s})".format(
                                nm, inv / f, (inv - low) / f, low / f, s=sfx)))
        for cell in set(pin) | set(pout):
            if cell in owner and owner[cell] != c.name:
                out.append((c.name, "error", "it shares cells with culvert {}".format(
                    owner[cell])))
                break
            owner[cell] = c.name
    return out
