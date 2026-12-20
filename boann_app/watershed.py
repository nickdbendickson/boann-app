"""The watershed above an outlet, from the DEM: what drains to the point the person clicks.

Method: priority-flood (Barnes, Lehman and Mulla 2014, "Priority-Flood: an optimal depression-
filling and watershed-labeling algorithm"). Cells are taken lowest first from the DEM's edge
inwards; each cell taken drains to the cell that took it, so pits fill and flats drain without a
separate fill step. That gives every cell one downstream cell (a drainage tree); flow
accumulation sums cells down the tree, the clicked outlet snaps to the largest accumulation
within a short distance (so a click near the stream lands on it), and the watershed is every cell
whose path reaches the outlet.

Works on a thinned copy of the DEM (at most MAX_CELLS) so it answers in seconds; the outline is
for drawing the model area, not for a hydrology report.
"""
import heapq
import math

import numpy as np

from . import raster

MAX_CELLS = 1_000_000
SNAP_CELLS = 5


class WatershedError(ValueError):
    pass


def _thin(g):
    step = max(1, int(math.ceil(math.sqrt(g.ny * g.nx / float(MAX_CELLS)))))
    if step == 1:
        return g, 1
    ny, nx = g.ny // step, g.nx // step
    b = g.z[:ny * step, :nx * step].reshape(ny, step, nx, step)
    with np.errstate(all="ignore"):
        z = np.nanmin(b, axis=(1, 3))           # the lowest bed keeps narrow channels connected
    top = g.yll + g.ny * g.dx
    return raster.Grid(z, g.xll, top - ny * step * g.dx, g.dx * step, g.epsg, g.units,
                       g.geographic), step


def drainage(z):
    """(down, order): down[i] = flat index of the cell i drains to (-1 for outlets: the edge and
    cells beside no data), order = cells in the order taken (upstream cells come later)."""
    ny, nx = z.shape
    n = ny * nx
    valid = np.isfinite(z).ravel()
    zf = np.where(valid, z.ravel(), np.inf)
    down = np.full(n, -1, dtype=np.int64)
    seen = ~valid.copy()
    heap = []
    # seeds: valid cells on the edge or beside no data
    vz = np.isfinite(z)
    pad = np.pad(vz, 1, constant_values=False)
    inner = (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    seeds = np.flatnonzero((vz & ~inner).ravel())
    for i in seeds:
        heap.append((zf[i], int(i)))
        seen[i] = True
    heapq.heapify(heap)
    order = []
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        h, i = pop(heap)
        order.append(i)
        r, c = divmod(i, nx)
        for dr, dc in nbr:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx:
                j = rr * nx + cc
                if not seen[j]:
                    seen[j] = True
                    down[j] = i
                    zj = zf[j]
                    push(heap, (zj if zj > h else h, j))
    return down, np.array(order, dtype=np.int64)


def accumulation(down, order):
    acc = np.ones(len(down), dtype=np.float64)
    for i in order[::-1]:
        d = down[i]
        if d >= 0:
            acc[d] += acc[i]
    return acc


def find(g, x, y, unit_m=1.0):
    """The watershed above (x, y) on DEM g (coordinates in g's units; unit_m metres per unit).
    Returns {outlet: [x, y], area_km2, bbox: [xmin, ymin, xmax, ymax], touches_edge, mask (bool,
    on the thinned grid), grid (the thinned grid)}. A DEM in latitude/longitude degrees is
    refused: its cells have no area in km2 (a degree is not a length), so the figure would be
    off by ten orders of magnitude; the app's checks stop such a DEM before a run too."""
    if g.geographic or g.units == "deg":
        raise WatershedError("the DEM is in latitude/longitude degrees, so a watershed area in "
                             "km2 cannot be measured on it; reproject it to a projected system "
                             "in metres or feet (for example UTM) first")
    t, _step = _thin(g)
    rc = t.cell_of(x, y)
    if rc is None:
        raise WatershedError("the outlet is outside the DEM")
    down, order = drainage(t.z)
    acc = accumulation(down, order)
    ny, nx = t.z.shape
    r, c = rc
    r0, r1 = max(0, r - SNAP_CELLS), min(ny, r + SNAP_CELLS + 1)
    c0, c1 = max(0, c - SNAP_CELLS), min(nx, c + SNAP_CELLS + 1)
    win = acc.reshape(ny, nx)[r0:r1, c0:c1]
    k = int(np.argmax(win))
    rr, cc = r0 + k // win.shape[1], c0 + k % win.shape[1]
    out = rr * nx + cc
    if not np.isfinite(t.z[rr, cc]):
        raise WatershedError("the outlet is on no-data cells")
    # every cell whose path reaches the outlet: walk the tree upstream from it
    children_order = np.argsort(down, kind="stable")
    sorted_down = down[children_order]
    mask = np.zeros(ny * nx, dtype=bool)
    mask[out] = True
    stack = [out]
    while stack:
        i = stack.pop()
        lo = np.searchsorted(sorted_down, i, "left")
        hi = np.searchsorted(sorted_down, i, "right")
        for j in children_order[lo:hi]:
            if not mask[j]:
                mask[j] = True
                stack.append(int(j))
    mask = mask.reshape(ny, nx)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top = t.yll + ny * t.dx
    bbox = [t.xll + cols[0] * t.dx, top - (rows[-1] + 1) * t.dx,
            t.xll + (cols[-1] + 1) * t.dx, top - rows[0] * t.dx]
    vz = np.isfinite(t.z)
    pad = np.pad(vz, 1, constant_values=False)
    inner = (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    edge = vz & ~inner
    # the watershed reaches the DEM's edge (or no data) when a cell of it borders an edge cell
    # other than the outlet's own neighbours: the true divide may lie outside the DEM
    m = np.pad(mask, 1, constant_values=False)
    near = (m[:-2, 1:-1] | m[2:, 1:-1] | m[1:-1, :-2] | m[1:-1, 2:] | mask)
    near[max(0, rr - 2):rr + 3, max(0, cc - 2):cc + 3] = False
    touches = bool((near & edge).any())
    cell_km2 = (t.dx * unit_m) ** 2 / 1e6
    return {"outlet": [t.xll + (cc + 0.5) * t.dx, top - (rr + 0.5) * t.dx],
            "area_km2": float(mask.sum() * cell_km2), "bbox": [float(v) for v in bbox],
            "touches_edge": touches, "mask": mask, "grid": t}


def cut_by(area, ws_bbox, dx):
    """True when the study area (a box) leaves part of the watershed's box outside (more than a
    cell)."""
    if area is None:
        return False
    return (ws_bbox[0] < area[0] - dx or ws_bbox[1] < area[1] - dx or
            ws_bbox[2] > area[2] + dx or ws_bbox[3] > area[3] + dx)
