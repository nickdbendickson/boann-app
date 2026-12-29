"""Boann quadtree mesh builder (quadtree design, phase Q4, 2026-12-07): the refinement rules that
set each tile's level from the deck, the block map a user can look at and edit, and
`boann mesh`, which builds and writes the block map without running.

Each tile takes the finest level any rule asks for, then the 2:1 rule refines its neighbours
(qtmesh.balance). The rules, with their .par words (a TOML case's [mesh] table writes them):

    qt_coarsest M       the coarsest cell in metres (default 8x the DEM cell; at most the tile)
    qt_tol M            relief: the coarsest level whose leaf mean beds stand within M metres
                        of every fine bed under them (default 0.10)
    qt_relief plane     (Boann 13.7.0) measure the relief from each leaf's least-squares plane
                        instead of its mean: an even slope coarsens, its ditches and roads do
                        not (default mean)
    qt_channels         refine the main channels: D4 flow accumulation on the filled DEM above
                        qt_channel_km2 (default 1.0 km2), plus qt_channel_buffer metres each
                        side (default 20), at the finest level
    qt_line_buffer M    breakline faces and the M metres each side (default 20) finest
    qt_point_radius M   inflow points (the dam, a breach hydrograph) and M metres around
                        (default 300) finest
    qt_areas FILE       GeoJSON polygons; each sets the cells inside to its cell_m property
                        (metres; default the finest), towns, building footprints, a reach
    qt_levels FILE      the block map itself: a tile-resolution grid (.asc, values are cell
                        sizes in metres, as written here) or a plain text grid of tile levels;
                        replaces every rule above but the fixed ones
Fixed: NoData, the grid's edge past the last whole tile, gauge lines and tiles part wet at the
start stay at the finest level.

The block map (qt_blockmap STEM, default <resroot>_blocks in the results folder): STEM.asc (cell
size in metres per tile; edit it and give it back as qt_levels), STEM.tif (the same as a GeoTIFF
in the case's coordinate system) and STEM.geojson (one polygon per cell size). Where one of them
is a file the deck itself names (the edited map given back under its own name), the three are
written as STEM_run instead: a run does not write over its own input.

Pure numpy; the channel rule uses BoannGrid's fill and flow accumulation (grid/flow.py)."""
import importlib
import json
import math
import os

import numpy as np

from . import deckio as bl
from . import deckwords
from . import qtmesh

TOL_DEFAULT = 0.10
CHANNEL_KM2 = 1.0
CHANNEL_BUFFER = 20.0
LINE_BUFFER = 20.0
POINT_RADIUS = 300.0
ROUNDED = 0.000501      # m: a cell size of a block map with 3 decimals may lie this far below its own

EngineError = bl.EngineError


def _num(par, key, default):
    v = par.get(key, default)
    if v is True:
        raise EngineError("the .par file's '{}' needs a value".format(key))
    try:
        return float(v)
    except (TypeError, ValueError):
        raise EngineError("the .par file's '{}' is not a number ({!r})".format(key, v))


def _path(d, key):
    v = d.par.get(key)
    if v in (None, True):
        return None
    wd = os.path.dirname(getattr(d, "boann_par_path", "") or "") or os.getcwd()
    return v if os.path.isabs(str(v)) else os.path.join(wd, str(v))


def options(d):
    """the mesh words of deck d, checked"""
    par = d.par
    tile = int(_num(par, "qt_tile", qtmesh.TILE))
    if tile < 2 or tile & (tile - 1) or tile > 64:
        raise EngineError("qt_tile must be a power of two from 2 to 64 (got {})".format(tile))
    top = tile.bit_length() - 1
    if "qt_coarsest" in par:
        cm = _num(par, "qt_coarsest", 0)
        if cm < d.dx * (1 - 1e-6):
            raise EngineError("qt_coarsest ({} m) is finer than the DEM's cells ({} m)".format(
                cm, d.dx))
        # a map given back may hold the coarsest cells rounded, as may the word that allows them
        kmax = level_of(cm, d.dx, top, ROUNDED if _path(d, "qt_levels") else 0.0)
    else:
        kmax = int(_num(par, "qt_maxlevel", qtmesh.MAX_LEVEL))
    if "qt_finest" in par:
        fm = _num(par, "qt_finest", d.dx)
        if abs(fm - d.dx) > 1e-6 * d.dx:
            raise EngineError("[mesh] finest is {} m but the DEM's cells are {} m: resample the "
                              "DEM to the finest cell first".format(fm, d.dx))
    return {"tile": tile, "kmax": max(0, min(kmax, top)),
            "tol": _num(par, "qt_tol", TOL_DEFAULT),
            "plane": _relief(par),
            "channels": "qt_channels" in par and not bl.word_off(par["qt_channels"]),
            "channel_km2": _num(par, "qt_channel_km2", CHANNEL_KM2),
            "channel_buffer": _num(par, "qt_channel_buffer", CHANNEL_BUFFER),
            "line_buffer": _num(par, "qt_line_buffer", LINE_BUFFER),
            "point_radius": _num(par, "qt_point_radius", POINT_RADIUS),
            "areas": _path(d, "qt_areas"), "levels": _path(d, "qt_levels"),
            "blockmap": _path(d, "qt_blockmap")}


def _relief(par):
    v = str(par.get("qt_relief", "mean")).strip().lower()
    if v not in ("mean", "plane"):
        raise EngineError("the .par file's 'qt_relief' is mean or plane, not {!r}".format(v))
    return v == "plane"


# -- raster helpers ----------------------------------------------------------------------------

def dilate(mask, k):
    """mask grown by k cells in each direction (a square), in O(cells) whatever k is"""
    m = np.asarray(mask, bool)
    k = int(k)
    if k <= 0 or not m.any():
        return m.copy()
    for ax in (0, 1):
        c = np.cumsum(m, axis=ax, dtype=np.int64)
        n = m.shape[ax]
        idx = np.arange(n)
        hi = np.minimum(idx + k, n - 1)
        lo = idx - k - 1
        top = np.take(c, hi, axis=ax)
        low = np.where((lo >= 0).reshape([-1 if a == ax else 1 for a in range(2)]),
                       np.take(c, np.maximum(lo, 0), axis=ax), 0)
        m = (top - low) > 0
    return m


def tile_any(mask, tile):
    ny, nx = mask.shape
    nty, ntx = qtmesh.tiles_of(ny, nx, tile)
    p = np.zeros((nty * tile, ntx * tile), bool)
    p[:ny, :nx] = mask
    return p.reshape(nty, tile, ntx, tile).any(axis=(1, 3))


def tile_min(a, tile, fill):
    ny, nx = a.shape
    nty, ntx = qtmesh.tiles_of(ny, nx, tile)
    p = np.full((nty * tile, ntx * tile), fill, dtype=a.dtype)
    p[:ny, :nx] = a
    return p.reshape(nty, tile, ntx, tile).min(axis=(1, 3))


def _rings(geom):
    t = geom.get("type")
    if t == "Polygon":
        return [geom["coordinates"]]
    if t == "MultiPolygon":
        return list(geom["coordinates"])
    return []


def polygon_cells(poly, ny, nx, dx, xll, yll):
    """cells whose centres fall in polygon poly ([outer ring, holes...]; even-odd rule)"""
    inside = np.zeros((ny, nx), bool)
    outer = np.asarray(poly[0], float)
    if outer.ndim != 2 or len(outer) < 3:
        return inside
    ytop = yll + ny * dx
    c0 = max(0, int(math.floor((outer[:, 0].min() - xll) / dx)))
    c1 = min(nx, int(math.ceil((outer[:, 0].max() - xll) / dx)) + 1)
    r0 = max(0, int(math.floor((ytop - outer[:, 1].max()) / dx)))
    r1 = min(ny, int(math.ceil((ytop - outer[:, 1].min()) / dx)) + 1)
    if c0 >= c1 or r0 >= r1:
        return inside
    xs = xll + (np.arange(c0, c1) + 0.5) * dx
    ys = ytop - (np.arange(r0, r1) + 0.5) * dx
    px, py = np.meshgrid(xs, ys)
    sub = np.zeros(px.shape, bool)
    for ring in poly:
        r = np.asarray(ring, float)[:, :2]
        x1, y1 = r[:, 0], r[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for a, b, c, e in zip(x1, y1, x2, y2):
            if b == e:
                continue
            cross = ((b > py) != (e > py)) & (px < a + (py - b) * (c - a) / (e - b))
            sub ^= cross
    inside[r0:r1, c0:c1] = sub
    return inside


def read_areas(path):
    """[(polygon rings, cell_m or None)] of a GeoJSON file"""
    try:
        with open(path, encoding="utf-8") as f:
            gj = json.load(f)
    except (OSError, ValueError) as e:
        raise EngineError("cannot read the qt_areas file: {}".format(e))
    feats = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    out = []
    for ft in feats:
        props = ft.get("properties") or {}
        cm = props.get("cell_m")
        try:
            cm = None if cm in (None, "") else float(cm)
        except (TypeError, ValueError):
            raise EngineError("qt_areas: cell_m must be a number (got {!r})".format(cm))
        for poly in _rings(ft.get("geometry") or {}):
            out.append((poly, cm))
    return out


def level_of(cell_m, dx, kmax, slack=0.0):
    """the coarsest level whose cells are at most cell_m, or slack more: ROUNDED where cell_m has 3
    decimals (13.333 for the 13.3333 m of four 3.33333 m cells)"""
    if cell_m is None or cell_m <= dx:
        return 0
    cell_m += min(slack, 0.01 * cell_m)
    return int(max(0, min(kmax, math.floor(math.log2(cell_m / dx) + 1e-6))))


# -- the block map -----------------------------------------------------------------------------

def read_levels(path, d, tile, kmax):
    """tile levels from a block map .asc (cell sizes, m) or a text grid of levels"""
    nty, ntx = qtmesh.tiles_of(d.ny, d.nx, tile)
    try:
        with open(path, encoding="utf-8") as f:
            head = f.readline().split()
        if head and head[0].lower() == "ncols":
            from . import outputs
            a, _x, _y, _c = outputs.read_grid(path)
            a = np.where(np.isfinite(a), a, d.dx)
            lv = np.vectorize(lambda v: level_of(float(v), d.dx, kmax, ROUNDED))(a).astype(np.int64)
        else:
            lv = np.loadtxt(path, dtype=np.int64, ndmin=2)
    except (OSError, ValueError) as e:
        raise EngineError("cannot read the block map {}: {}".format(path, e))
    if lv.shape != (nty, ntx):
        raise EngineError("the block map {} is {} x {} tiles; this grid needs {} x {} tiles of {} "
                          "cells".format(path, lv.shape[0], lv.shape[1], nty, ntx, tile))
    return np.clip(lv, 0, kmax)


def levels_for_deck(d, log=None):
    """(tile, levels, notes): the deck's tile levels from its rules (or its block map), with the
    fixed fine tiles and the 2:1 rule; notes says what each rule refined"""
    o = options(d)
    tile, kmax = o["tile"], o["kmax"]
    ny, nx, dx = d.ny, d.nx, d.dx
    notes = {}
    if o["levels"]:
        lv = read_levels(o["levels"], d, tile, kmax)
        # by the deck word's name: block_map in a run's or a mesh's stats is the files written
        notes["qt_levels"] = os.path.basename(o["levels"])
    else:
        lv = qtmesh.levels_by_relief(d.z, d.valid, o["tol"], kmax, tile, plane=o["plane"])
        notes["relief_tol_m"] = o["tol"]
        if o["plane"]:
            notes["relief"] = "plane"
        want = np.full((ny, nx), kmax, np.int64)     # the finest level any rule asks, per cell
        if o["channels"]:
            # looked up by name, as cli.py finds prep: this folder also runs alone (a copy of
            # hydro/ without the grid package), and then the channel rule is not there
            try:
                flow = importlib.import_module(__name__.rsplit(".", 2)[0] + ".grid.flow")
            except ImportError as e:
                raise EngineError("qt_channels needs the whole Boann package (its grid "
                                  "folder): {}".format(e))
            dem = np.where(d.valid, d.z, np.nan)
            _dir, acc, _info = flow.flow_accum(dem, backend="auto")
            ch = d.valid & (np.asarray(acc, float).reshape(ny, nx) * dx * dx
                            >= o["channel_km2"] * 1e6)
            ch = dilate(ch, int(math.ceil(o["channel_buffer"] / dx)))
            want[ch] = 0
            notes["channel_cells"] = int(ch.sum())
        crest = getattr(d, "crest", None) or {}
        if crest:
            m = np.zeros((ny, nx), bool)
            for r, c in qtmesh.crest_cells(crest, nx):
                if 0 <= r < ny and 0 <= c < nx:
                    m[r, c] = True
            want[dilate(m, int(math.ceil(o["line_buffer"] / dx)))] = 0
        if o["areas"]:
            areas = read_areas(o["areas"])
            for poly, cm in areas:
                inside = polygon_cells(poly, ny, nx, dx, d.xll, d.yll)
                want[inside] = np.minimum(want[inside], level_of(cm, dx, kmax))
            notes["areas"] = len(areas)
        lv = np.minimum(lv, tile_min(want, tile, kmax))
        # inflow points: every tile within point_radius of one
        pts = [(r, c) for r, c, _k in getattr(d, "src_cells", [])]
        if pts and o["point_radius"] > 0:
            nty, ntx = lv.shape
            ty0 = np.arange(nty)[:, None] * tile
            tx0 = np.arange(ntx)[None, :] * tile
            rad = o["point_radius"] / dx
            for r, c in set(pts):
                dr = np.maximum(np.maximum(ty0 - (r + 0.5), (r + 0.5) - (ty0 + tile)), 0)
                dc = np.maximum(np.maximum(tx0 - (c + 0.5), (c + 0.5) - (tx0 + tile)), 0)
                lv[(dr * dr + dc * dc) <= rad * rad] = 0
            notes["inflow_points"] = len(set(pts))
    cells = qtmesh.gauge_cells(getattr(d, "gauges", []), ny, nx, dx, d.xll, d.yll)
    cells += qtmesh.crest_cells(getattr(d, "crest", None) or {}, nx)
    # the inflow (breach) cells themselves, also on a block map given back (review fix
    # 2026-12-07): a coarse leaf there spreads the jet over the leaf, too shallow and too slow;
    # the point_radius neighbourhood stays a rule of the generated map
    cells += [(int(r), int(c)) for r, c, _k in getattr(d, "src_cells", [])]
    lv[qtmesh.forced_fine(d.valid, tile, cells)] = 0
    lv[wetdry_tiles(d.h0, d.valid, tile)] = 0
    return tile, qtmesh.balance(lv), notes


def wetdry_tiles(h0, valid, tile):
    """tiles part wet and part dry at the start (a coarse leaf there would lift the lake)"""
    wet = (np.asarray(h0) > 0) & valid
    return tile_any(wet, tile) & tile_any(valid & ~wet, tile)


def write_block_map(stem, lv, d, tile, crs=None):
    """STEM.asc / .tif / .geojson of the tile levels as cell sizes (m); returns the paths"""
    from . import outputs
    ny, dx = d.ny, d.dx
    nty, _ntx = lv.shape
    tdx = tile * dx
    yll = d.yll + ny * dx - nty * tdx
    cell = (dx * (2.0 ** lv)).astype(np.float64)
    folder = os.path.dirname(os.path.abspath(stem))
    os.makedirs(folder, exist_ok=True)
    out = []
    # 3 decimals where they hold the cell size, else more (3.333 is not a 3.33333 m cell)
    fmt = "%.3f" if abs(round(dx, 3) - dx) <= 1e-7 * dx else "%.9f"
    bl._write_asc(stem + ".asc", cell, d.xll, yll, tdx, fmt=fmt)
    out.append(stem + ".asc")
    outputs.write_geotiff(stem + ".tif", cell, d.xll, yll, tdx, crs=crs, units="m",
                          description="Boann quadtree cell size (m) per {}-cell tile".format(tile))
    out.append(stem + ".tif")
    feats = []
    for k in np.unique(lv):
        polys = outputs.polygonize(lv == k, d.xll, yll, tdx)
        feats.append(({"level": int(k), "cell_m": round(dx * 2 ** int(k), 3)}, polys))
    outputs.write_geojson(stem + ".geojson", feats, crs=crs, name="boann_blocks")
    out.append(stem + ".geojson")
    return out


def blockmap_stem(d, log=None):
    """where deck d's block map goes: qt_blockmap or <resroot>_blocks, with _run added where that
    would write over a file the deck names (the edited map given back as qt_levels); log is told"""
    o = options(d)
    stem = first = os.path.splitext(o["blockmap"])[0] if o["blockmap"] else d.root + "_blocks"
    own = None
    while True:
        hit = _own_input(d, stem)
        if hit is None:
            break
        own = own or hit
        stem += "_run"
    if own and log:
        log("Block map: written as {}.asc / .tif / .geojson, not as {}: {} is the deck's own {} "
            "file, which is left as it is".format(stem, os.path.basename(first), own[1], own[0]))
    return stem


def _own_input(d, stem):
    """(deck word, path) of an input file of deck d that a block map at stem would write over, or
    None"""
    outs = [p for p in (stem + e for e in (".asc", ".tif", ".geojson")) if os.path.exists(p)]
    for k in deckwords.FILES if outs else ():
        p = _path(d, k)
        if p and os.path.isfile(p) and any(os.path.samefile(p, q) for q in outs):
            return k, p
    return None


def case_crs(d):
    from . import outputs
    try:
        return outputs.case_crs(d.par, os.path.dirname(getattr(d, "boann_par_path", "") or "."))
    except Exception:  # noqa: BLE001 - a bad crs stops the products later, not the mesh
        return None


def mesh_command(par_path, log=print):
    """`boann mesh`: build the deck's quadtree, write its block map and say what it holds"""
    from .fvdeck import Deck
    d = Deck(par_path)
    d.boann_par_path = os.path.abspath(par_path)
    tile, lv, notes = levels_for_deck(d)
    m = qtmesh.Mesh(d.z, d.valid, d.n, d.h0, d.dx, lv, tile, crest=getattr(d, "crest", None))
    paths = write_block_map(blockmap_stem(d, log), lv, d, tile, case_crs(d))
    st = m.stats()
    st.update(notes)
    st["block_map"] = paths
    bw = list(getattr(d, "breakline_warnings", None) or [])    # breakline.load's (Boann 14.1.0)
    if bw:
        st["breakline_warnings"] = bw
    if log:
        for w in deckwords.unread(d.par):
            log("warning: " + w)
        log("Quadtree: {:,} cells for {:,} fine cells ({}x fewer), {:,} faces".format(
            st["leaf_cells"], st["fine_cells"], st["reduction"], st["faces"]))
        log("  cells by side: " + ", ".join("{:g} m: {:,}".format(s * d.dx, n)
                                            for s, n in sorted(st["cells_by_size"].items())))
        for k in ("relief_tol_m", "channel_cells", "areas", "inflow_points", "qt_levels"):
            if k in notes:
                log("  {}: {}".format(k, notes[k]))
        for p in paths:
            log("  wrote " + p)
        for w in bw:
            log("warning: " + w)                    # as `boann run` prints them (outputs.post_run)
    return st
