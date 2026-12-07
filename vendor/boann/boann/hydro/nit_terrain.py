"""NIT grid-side inputs (Boann 9.0.0): the hidden-barrier scan and the channel sinuosity.

Spec "Grid-side inputs (BoannGrid, not the solver)". Both are ported from SegaisGrid (Segais's
clean-room conditioner: segais/grid/crest.py barrier_scan / faces_from_scan and
segais/grid/sinuosity.py cell_sinuosity). They live in this folder, not in boann/grid, because the
standalone Boann launcher loads this folder alone; BoannGrid re-exports them (boann/grid/nit_inputs.py).

Barrier scan. A coarse cell holds one water level, so a road or embankment that runs through a cell
holds no water back. For each coarse cell the scan finds the level water must reach to cross the
cell west-east and north-south through its fine pixels (a minimax path); where that level stands
more than min_height (default 0.15 m) above the higher of the two opposite faces' lowest sills, the
barrier's crossing level goes onto the nearer face as a crest. Default on with a fine DEM.

Sinuosity. A coarse cell routes water across its faces in straight lines at the valley slope; where
the channel meanders inside the cells the real path is longer and flatter, so the model over-conveys
(van Ormondt et al. 2025 [vO25] Eq. 26). Flow tree from the fine DEM (8-connected Priority-Flood),
channel pixels where the upstream area is at least channel_area (default 1 km2), sinuosity = path
length over the shortest 8-connected path across chord_cells (3) coarse cells, averaged over each
cell's main-stem pixels; the cell's Manning n is multiplied by sinuosity ** 1.5. Default on.
"""
import ctypes
import heapq
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLOW_SOURCE = os.path.join(HERE, "cpu_nit_flow.cpp")
_LIB = {}


def flow_spec():
    """The kernel Spec of the flow-tree / barrier library (tools/build_boann_cpu.py ships it)."""
    from . import backends as be
    return be.Spec("nitflow", FLOW_SOURCE, be.SHIM, FLOW_SOURCE, (), be.Params, lambda p: [])


def _lib():
    """The compiled flow-tree / barrier library (cached like the kernels), or None."""
    if "lib" in _LIB:
        return _LIB["lib"]
    lib = None
    try:
        from . import backends as be
        lib = ctypes.CDLL(be.build_cpu_library(flow_spec()))
        P = ctypes.POINTER
        lib.flow_tree8.argtypes = [P(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                                   P(ctypes.c_int64), P(ctypes.c_double)]
        lib.chord_sinuosity.argtypes = [P(ctypes.c_int64), P(ctypes.c_uint8), ctypes.c_int,
                                        ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                        P(ctypes.c_double)]
        lib.nit_barrier_through.argtypes = [P(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, P(ctypes.c_double), P(ctypes.c_double)]
    except Exception:                       # no compiler here: the NumPy / Python paths run
        lib = None
    _LIB["lib"] = lib
    return lib


def _ptr(a, t=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(t))


# -- barrier scan ------------------------------------------------------------------------------

def _through_np(blocks):
    """Lowest level at which the first column of each (r, r) block connects to the last column."""
    r = blocks.shape[-1]
    cost = np.full(blocks.shape, np.inf)
    cost[..., :, 0] = blocks[..., :, 0]
    for _ in range(r * r):
        nb = np.full(blocks.shape, np.inf)
        nb[..., 1:, :] = np.minimum(nb[..., 1:, :], cost[..., :-1, :])
        nb[..., :-1, :] = np.minimum(nb[..., :-1, :], cost[..., 1:, :])
        nb[..., :, 1:] = np.minimum(nb[..., :, 1:], cost[..., :, :-1])
        nb[..., :, :-1] = np.minimum(nb[..., :, :-1], cost[..., :, 1:])
        new = np.minimum(cost, np.maximum(blocks, nb))
        if np.array_equal(new, cost):
            break
        cost = new
    return cost[..., :, -1].min(axis=-1)


def through_levels(z, r, backend="auto"):
    """(t_we, t_ns) per coarse cell of the fine DEM z (a multiple of r on both axes)."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    nyf, nxf = z.shape
    nyc, nxc = nyf // r, nxf // r
    lib = _lib() if backend != "python" else None
    if lib is not None:
        t_we = np.empty((nyc, nxc))
        t_ns = np.empty((nyc, nxc))
        lib.nit_barrier_through(_ptr(z), nyf, nxf, r, _ptr(t_we), _ptr(t_ns))
        return t_we, t_ns
    b = z.reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)
    t_we = np.empty((nyc, nxc))
    t_ns = np.empty((nyc, nxc))
    step = max(1, (1 << 22) // max(nxc * r * r, 1))          # rows of cells per chunk
    for j0 in range(0, nyc, step):
        bb = b[j0:j0 + step]
        t_we[j0:j0 + step] = _through_np(bb)
        t_ns[j0:j0 + step] = _through_np(bb.transpose(0, 1, 3, 2))
    return t_we, t_ns


def barrier_crests(z, r, min_height=0.15, backend="auto"):
    """(crest_x (nyc, nxc + 1), crest_y (nyc + 1, nxc), record): the hidden-barrier scan of the
    fine DEM z, its crests on the nearer face (-inf = none). Non-finite pixels count as walls."""
    z = np.where(np.isfinite(z), np.asarray(z, np.float64), np.inf)
    nyf, nxf = z.shape
    nyc, nxc = nyf // r, nxf // r
    b = z[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)
    t_we, t_ns = through_levels(np.where(np.isfinite(z), z, 1e300)[:nyc * r, :nxc * r], r, backend)
    west, east = b[..., :, 0], b[..., :, -1]
    north, south = b[..., 0, :], b[..., -1, :]
    # each face's lowest sill (the higher of the two pixels across it); the outer edge its own pixels
    fx = np.empty((nyc, nxc + 1))
    fx[:, 1:-1] = np.maximum(east[:, :-1], west[:, 1:]).min(axis=-1)
    fx[:, 0] = west[:, 0].min(axis=-1)
    fx[:, -1] = east[:, -1].min(axis=-1)
    fy = np.empty((nyc + 1, nxc))
    fy[1:-1, :] = np.maximum(south[:-1, :], north[1:, :]).min(axis=-1)
    fy[0, :] = north[0, :].min(axis=-1)
    fy[-1, :] = south[-1, :].min(axis=-1)
    fin = np.isfinite(t_we) & np.isfinite(t_ns) & (t_we < 1e299) & (t_ns < 1e299)
    leak_we = np.where(fin, t_we - np.maximum(fx[:, :-1], fx[:, 1:]), 0.0)
    leak_ns = np.where(fin, t_ns - np.maximum(fy[:-1, :], fy[1:, :]), 0.0)
    leak_we = np.where(np.isfinite(leak_we), leak_we, 0.0)
    leak_ns = np.where(np.isfinite(leak_ns), leak_ns, 0.0)
    # the barrier goes on the nearer face: the column (row) whose lowest pixel is highest
    side_we = (np.argmax(b.min(axis=-2), axis=-1) >= r / 2).astype(np.int64)
    side_ns = (np.argmax(b.min(axis=-1), axis=-1) >= r / 2).astype(np.int64)
    cx = np.full((nyc, nxc + 1), -np.inf)
    cy = np.full((nyc + 1, nxc), -np.inf)
    raised = 0
    for j, i in zip(*np.nonzero(leak_we > min_height)):
        ii = int(i + side_we[j, i])
        if t_we[j, i] > cx[j, ii]:
            cx[j, ii] = t_we[j, i]
            raised += 1
    for j, i in zip(*np.nonzero(leak_ns > min_height)):
        jj = int(j + side_ns[j, i])
        if t_ns[j, i] > cy[jj, i]:
            cy[jj, i] = t_ns[j, i]
            raised += 1
    leak = np.maximum(leak_we, leak_ns)
    rec = {"cells_with_hidden_barrier": int((leak > min_height).sum()),
           "largest_leak_m": float(leak.max()) if leak.size else 0.0,
           "faces_raised": raised, "min_height_m": float(min_height)}
    return cx, cy, rec


# -- sinuosity ---------------------------------------------------------------------------------

_NB8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def flow_tree_py(z):
    """(receiver per pixel, -1 at outlets; upstream pixel count): the Python reference."""
    z = np.asarray(z, float)
    ny, nx = z.shape
    zl = z.ravel().tolist()
    rec = [-1] * (ny * nx)
    closed = bytearray(ny * nx)
    heap = []

    def seed(j, i):
        k = j * nx + i
        if not closed[k]:
            closed[k] = 1
            heap.append((zl[k], k))
    for j in range(ny):
        seed(j, 0)
        seed(j, nx - 1)
    for i in range(nx):
        seed(0, i)
        seed(ny - 1, i)
    heapq.heapify(heap)
    order = []
    while heap:
        e, k = heapq.heappop(heap)
        order.append(k)
        j, i = divmod(k, nx)
        for dj, di in _NB8:
            a, b = j + dj, i + di
            if a < 0 or b < 0 or a >= ny or b >= nx:
                continue
            m = a * nx + b
            if closed[m]:
                continue
            closed[m] = 1
            rec[m] = k
            heapq.heappush(heap, (max(zl[m], e), m))
    acc = [1.0] * (ny * nx)
    for k in reversed(order):
        if rec[k] >= 0:
            acc[rec[k]] += acc[k]
    return np.array(rec, np.int64), np.array(acc).reshape(ny, nx)


def _chord_py(rec, chan, ny, nx, dx, chord):
    sig = np.full(ny * nx, np.nan)
    recl = rec.tolist()
    for k in np.flatnonzero(chan.ravel()):
        j0, i0 = divmod(int(k), nx)
        path, m = 0.0, int(k)
        while recl[m] >= 0:
            n = recl[m]
            ja, ia = divmod(m, nx)
            jb, ib = divmod(n, nx)
            path += dx * (2.0 ** 0.5 if (ja != jb and ia != ib) else 1.0)
            m = n
            d = dx * float(((jb - j0) * (jb - j0) + (ib - i0) * (ib - i0)) ** 0.5)
            if d >= chord:
                aj, ai = abs(jb - j0), abs(ib - i0)
                sig[k] = path / (dx * (max(aj, ai) + (2.0 ** 0.5 - 1.0) * min(aj, ai)))
                break
    return sig.reshape(ny, nx)


def cell_sinuosity(z_fine, dx_fine, r, channel_area=1.0e6, chord_cells=3.0, backend="auto"):
    """Sinuosity per coarse cell (>= 1) and what it was built from; see the module notes."""
    z = np.ascontiguousarray(z_fine, dtype=np.float64)
    ny, nx = z.shape
    lib = _lib() if backend != "python" else None
    if lib is not None:
        rec = np.empty(ny * nx, np.int64)
        acc = np.empty((ny, nx))
        lib.flow_tree8(_ptr(z), ny, nx, _ptr(rec, ctypes.c_int64), _ptr(acc))
    else:
        rec, acc = flow_tree_py(z)
    chan = acc * dx_fine * dx_fine >= channel_area
    chord = chord_cells * r * dx_fine
    if lib is not None:
        sig = np.empty((ny, nx))
        c8 = np.ascontiguousarray(chan, dtype=np.uint8)
        lib.chord_sinuosity(_ptr(rec, ctypes.c_int64), _ptr(c8, ctypes.c_uint8), ny, nx,
                            float(dx_fine), float(chord), _ptr(sig))
    else:
        sig = _chord_py(rec, chan, ny, nx, float(dx_fine), chord)
    nyc, nxc = ny // r, nx // r

    def blocks(a):
        return a[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3).reshape(
            nyc, nxc, -1)
    A, S, Cm = blocks(acc), blocks(sig), blocks(chan)
    amax = np.where(Cm, A, 0.0).max(axis=-1)
    main = Cm & (A >= 0.5 * amax[..., None]) & np.isfinite(S)
    cnt = main.sum(axis=-1)
    tot = np.where(main, S, 0.0).sum(axis=-1)
    out = np.where(cnt > 0, np.maximum(tot / np.maximum(cnt, 1), 1.0), 1.0)
    return {"sinuosity": out, "channel_cells": int((cnt > 0).sum()),
            "mean_in_channel_cells": float(out[cnt > 0].mean()) if (cnt > 0).any() else 1.0,
            "max": float(out.max()) if out.size else 1.0, "channel_area_m2": float(channel_area),
            "chord_cells": float(chord_cells)}
