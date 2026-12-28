"""Depth-varying Manning n (Boann 14.6.0): a two-point n against depth curve per land-cover class.

Off unless the deck asks for it (`ndepth`, or `nclassfile` with `ndepthfile`), so a deck without
those words runs exactly as before.

Why. A single n per cell is set for flow some depth deep. Rain on the grid runs most of its path as
a sheet a few millimetres to centimetres deep, where grass, crop rows and litter hold it back far
more than they hold a flood a metre deep; with the flood n the sheet runs too fast and the peak
comes too early. Rain-on-grid practice therefore gives each land cover a higher n at sheet depth
and the usual n once the water is deep (common practice takes an n at a shallow depth y1 and at
a deeper depth y2; the shape of the curve here is Boann's own, written from that idea). Vegetation
that bends or is overtopped (Baptist et al. 2007) gives the same direction of change; this module
does not compute vegetation n from plant data, the modeller gives the two points.

The curve (per cell):
    n(h) = n1                                   for h <= y1
    n(h) = n1 + (n2 - n1) (h - y1) / (y2 - y1)  for y1 < h < y2
    n(h) = n2                                   for h >= y2
with h the cell's depth (under an ice cover, the depth under the ice; the cover's composite n is
then taken on n(h), ice.py).

How a run uses it. The curve points go to the GPU (or the CPU build) once, as five grids after the
n grid; at the start of every step a kernel (k_ndep on ACC, k_ndep_fv on FV1, k_ndep_dg2 on DG2)
works out n(h) on the cells that have a curve from their depth at that moment and writes it where
the friction reads n. The step's friction uses the step-start depth: one step's lag. (Updating from
the host every batch of 16-64 steps was tried first: on a strip whose n falls steeply with depth
the lag set the flow oscillating and it never came steady.) Cells without a curve keep their
manningfile / fpfric n. Runs on ACC, FV1 and DG2; FV2, NIT, sub-grid FV and the quadtree solvers
stop with a message (FV2 is not wired; the others keep n on sub-grid faces or leaf cells).

Deck words (.par; TOML [domain] roughness_depth / roughness_classes / roughness_depth_table):
  ndepth Y1 N1 Y2 N2      one curve for every cell (depths in m); with nclassfile, for the cells
                          whose class is not in the table
  nclassfile GRID         land-cover class codes, an ASCII grid on the DEM's grid (integers, for
                          example NLCD codes)
  ndepthfile TABLE        text, one row per class: CLASS Y1 N1 Y2 N2 (blank lines and # comments
                          skipped); a class not in the table keeps the base n (or ndepth)
"""
import math
import os

import numpy as np

from . import deckio as dio


class RoughnessError(ValueError):
    pass


def curve(h, y1, n1, y2, n2):
    """n at depth h on the two-point curve (arrays broadcast)."""
    h = np.asarray(h, np.float64)
    f = np.clip((h - y1) / (y2 - y1), 0.0, 1.0)
    return n1 + (n2 - n1) * f


def _check(row, what):
    y1, n1, y2, n2 = row
    if not all(math.isfinite(v) for v in row):
        raise RoughnessError("{}: Y1 N1 Y2 N2 must be finite numbers (got {})".format(what, row))
    if not 0.0 <= y1 < y2:
        raise RoughnessError("{}: needs 0 <= Y1 < Y2 (got Y1 {} Y2 {})".format(what, y1, y2))
    if not (0.0 < n1 < 1.0 and 0.0 < n2 < 1.0):
        raise RoughnessError("{}: Manning n must be between 0 and 1 (got {} and {})"
                             .format(what, n1, n2))
    return row


def _four(v, what):
    try:
        row = tuple(float(x) for x in str(v).replace(",", " ").split())
    except ValueError:
        raise RoughnessError("{} needs four numbers, Y1 N1 Y2 N2 (got {!r})".format(what, v))
    if len(row) != 4:
        raise RoughnessError("{} needs four numbers, Y1 N1 Y2 N2 (got {!r})".format(what, v))
    return _check(row, what)


def _is_number(s):
    try:
        float(s)
    except ValueError:
        return False
    return True


def read_table(path):
    """{class code: (y1, n1, y2, n2)} of an ndepthfile."""
    out = {}
    try:
        with open(path, encoding="utf-8-sig") as f:     # a byte-order mark is not part of row 1
            lines = f.read().splitlines()
    except OSError as e:
        raise RoughnessError("cannot read the ndepthfile: {}".format(e))
    first = True                            # no row read yet: only that one may be a header
    for k, ln in enumerate(lines):
        s = ln.split("#", 1)[0].replace(",", " ").split()
        if not s:
            continue
        was_first, first = first, False
        if len(s) != 5:
            raise RoughnessError("ndepthfile line {}: needs CLASS Y1 N1 Y2 N2 (got {!r})"
                                 .format(k + 1, ln.strip()))
        try:
            code = int(round(float(s[0])))
            row = tuple(float(x) for x in s[1:])
        except ValueError:
            # a header row: the first row, when it names its class column. One that starts with
            # a number is a row of the table with a slip in it, and was dropped as a header
            # without a word, its class left on the deck's n (16.1.6)
            if was_first and not _is_number(s[0]):
                continue
            raise RoughnessError("ndepthfile line {}: not numbers ({!r})".format(k + 1, ln.strip()))
        if code in out:
            raise RoughnessError("ndepthfile: class {} is given twice".format(code))
        out[code] = _check(row, "ndepthfile class {}".format(code))
    if not out:
        raise RoughnessError("the ndepthfile has no rows")
    return out


class DepthN:
    """The cells with a curve (mask) and their curve points; n_at() gives the whole n grid."""

    def __init__(self, mask, y1, n1, y2, n2, classes):
        self.mask = mask
        self.idx = np.flatnonzero(mask.ravel())
        self.y1, self.n1, self.y2, self.n2 = (a.ravel()[self.idx] for a in (y1, n1, y2, n2))
        self.classes = classes
        self.ice = None              # ice.IceCover: its composite n on the curve's n
        self.ice_sel = None

    def attach_ice(self, ice):
        """Under an ice cover the cell's n is the cover's composite of the curve's n."""
        if ice is None:
            return
        self.ice = ice
        self.ice_sel = ice.mask.ravel()[self.idx]

    def summary(self, dx):
        return {"cells": int(self.idx.size), "area_m2": float(self.idx.size) * dx * dx,
                "classes": self.classes}


def from_par(par, wd, shape, valid):
    """The deck's depth-varying n, or None. Errors are RoughnessError (a message)."""
    one = par.get("ndepth")
    cf = par.get("nclassfile")
    tf = par.get("ndepthfile")
    for k, v in (("ndepth", one), ("nclassfile", cf), ("ndepthfile", tf)):
        if v is True:
            raise RoughnessError("'{}' needs a value".format(k))
    if one is None and cf is None and tf is None:
        return None
    if (cf is None) != (tf is None):
        raise RoughnessError("nclassfile and ndepthfile go together (the classes and their curves)")
    y1 = np.full(shape, np.nan)
    n1, y2, n2 = y1.copy(), y1.copy(), y1.copy()
    mask = np.zeros(shape, bool)
    classes = []
    if one is not None:
        row = _four(one, "ndepth")
        mask[:] = True
        y1[:], n1[:], y2[:], n2[:] = row
    if cf is not None:
        table = read_table(os.path.join(wd, str(tf)))
        try:
            g, *_r, nod = dio._load("nclassfile", dio._read_asc, os.path.join(wd, str(cf)), shape)
        except (dio.EngineError, OSError) as e:
            raise RoughnessError("cannot read the nclassfile: {}".format(e))
        g = np.asarray(g, np.float64)
        good = np.isfinite(g) & (g != nod)
        code = np.where(good, np.round(g), -2 ** 31).astype(np.int64)
        for c, row in sorted(table.items()):
            m = good & (code == c)
            if m.any():
                classes.append(c)
            mask |= m
            y1[m], n1[m], y2[m], n2[m] = row
    mask &= valid
    if not mask.any():
        raise RoughnessError("depth-varying n: no valid cell has a curve (check the class codes)")
    return DepthN(mask, y1, n1, y2, n2, classes)


def kernel_grids(dn, cells):
    """The five grids the k_ndep kernels read, flat: y1 (-1 where a cell has no curve), n1, y2, n2,
    and the ice underside n (0 where there is no cover or no curve)."""
    g = np.zeros(5 * cells)
    g[:cells] = -1.0
    for k, v in enumerate((dn.y1, dn.n1, dn.y2, dn.n2)):
        g[k * cells + dn.idx] = v
    if dn.ice is not None:
        ni = dn.ice.n_ice.ravel()[dn.idx]
        g[4 * cells + dn.idx] = np.where(dn.ice_sel, ni, 0.0)
    return g


def deck_extras(par, wd, z, n, valid, dx, xll, yll):
    """The ice cover and the depth-varying n of a deck, applied to its bed z and n grids:
    (z, n, ice or None, DepthN or None). z and n come back unchanged (the same arrays) without
    an icefile. Errors are deckio.EngineError, with the message."""
    from . import ice as icem
    try:
        cover = icem.from_par(par, wd, np.shape(z), dx, xll, yll)
        dn = from_par(par, wd, np.shape(z), valid)
    except (icem.IceError, RoughnessError) as e:
        raise dio.EngineError(str(e))
    if cover is not None:
        z, n = cover.apply(z, n, valid)
    if dn is not None:
        dn.attach_ice(cover)
    return z, n, cover, dn


def refuse(deck, solver):
    """Stop a solver that cannot vary n with depth on a deck that asks for it."""
    if getattr(deck, "depth_n", None) is not None:
        raise dio.EngineError(
            "{} does not vary Manning n with depth (ndepth / nclassfile): its n lives on sub-grid "
            "faces or leaf cells. Use ACC, FV1, FV2 or DG2, or take the words out.".format(solver))


def note_lines(deck):
    """What the run log says about the ice cover and the depth-varying n."""
    out = []
    cover = getattr(deck, "ice", None)
    if cover is not None:
        s = cover.summary(1.0)
        out.append("ice cover: {} cells, {} polygon(s), thickness mean {} m (max {} m), underside "
                   "n mean {}, bed lifted by {} x thickness".format(
                       s["cells"], s["features"], s["thickness_m_mean"], s["thickness_m_max"],
                       s["n_ice_mean"], s["sg"]))
    dn = getattr(deck, "depth_n", None)
    if dn is not None:
        out.append("depth-varying n on {} cells{} (n at each step's start depth)".format(
            dn.idx.size, "" if not dn.classes else
            ", classes " + ", ".join(str(c) for c in dn.classes)))
    return out


# -- the eddy viscosity deck word (DG2's Wu closure, kernels_dg2.metal k_viscn_dg2) ----------------
VISC_C3D = 6.0     # Collecutt et al. 2020 Table 1, Wu 3D: 6 (90-degree bend), 3 (EA Test 6A), 7
VISC_C2D = 0.0     # (Brisbane River); the 2D part's best value moved with scale (0.4 to 4), so off


def visc_from_par(par):
    """(C3D, C2D) of the deck's `visc wu [C3D [C2D]]`, or None (absent, or `visc off`)."""
    v = par.get("visc")
    if v is None:
        return None
    if v is True:
        raise dio.EngineError("'visc' needs a model: visc wu [C3D [C2D]] (or visc off)")
    s = str(v).replace(",", " ").split()
    if s[0].lower() in ("off", "none", "0"):
        return None
    if s[0].lower() != "wu" or len(s) > 3:
        raise dio.EngineError("visc takes: wu [C3D [C2D]] (got {!r})".format(v))
    try:
        c3 = float(s[1]) if len(s) > 1 else VISC_C3D
        c2 = float(s[2]) if len(s) > 2 else VISC_C2D
    except ValueError:
        raise dio.EngineError("visc wu: C3D and C2D must be numbers (got {!r})".format(v))
    if not (math.isfinite(c3) and math.isfinite(c2) and c3 >= 0.0 and c2 >= 0.0) \
            or c3 + c2 <= 0.0:
        raise dio.EngineError("visc wu: C3D and C2D must not be negative, and not both 0 "
                              "(got {!r})".format(v))
    return (c3, c2)


def refuse_visc(par, solver):
    """Stop a solver other than DG2 on a deck that asks for the eddy viscosity."""
    if visc_from_par(par) is not None:
        raise dio.EngineError(
            "{} does not run the eddy viscosity (visc): it is a DG2 term (ACC carries no advection "
            "for it to act on, and FV1's own numerical mixing already exceeds it). Run DG2, or "
            "take the word out.".format(solver))
