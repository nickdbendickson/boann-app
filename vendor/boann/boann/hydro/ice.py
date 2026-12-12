"""A static ice cover (Boann 14.6.0): the user draws where the ice is, how thick it is and how rough
its underside is; Boann does not predict where ice forms or where a jam lodges, it shows the effect
of the cover the user places (a sheet over a reach, or a thick rough jam).

Off unless the deck names an `icefile`, so a deck without it runs exactly as before.

Clean-room: written from the published method only, never from another model's source.
  Floating cover  the cover floats, so the water under it carries its weight: the water level a
                  hole in the ice would show is the bed + the flow depth under the ice + s t, with
                  t the ice thickness and s its specific gravity (about 0.916 for fresh-water ice).
                  This is the usual treatment of a stationary floating cover in steady river
                  models (e.g. Beltaos, River Ice Jams, 1995; the CRREL ice engineering manuals).
  Roughness       the water touches two boundaries, the bed (n_b) and the ice underside (n_i).
                  The composite n is the Belokon-Sabaneev formula,
                      n_c = ((n_b^(3/2) + n_i^(3/2)) / 2)^(2/3),
                  and for a wide channel the hydraulic radius is half the depth under the ice
                  (CRREL design guidance; USACE 1982 is cited there for the composite form).

How Boann carries it. Every solver's friction uses the flow depth as the hydraulic radius
(Manning, S_f = n^2 |V| V / h^(4/3)). Under the cover R = h / 2, so S_f = n_c^2 2^(4/3) |V| V /
h^(4/3): the cell carries n_eff = 2^(2/3) n_c. The weight of the ice enters as a lift of the bed by
s t (the solver's "bed" under a cover is the ice's floating line), so the solver's depth is the
liquid depth under the ice, its water level is the level a hole in the ice would show, and its
volume is the liquid water (the ice is not water in the mass balance). A cell under the polygon
where the liquid is thinner than the lift is grounded ice: water has to rise over it, as it would
have to pass a grounded jam. Both changes are made to the deck's bed and n grids before the
solver starts, so the cover works on every solver (ACC, NIT, FV1, FV2, DG2, sub-grid FV and the
quadtree solvers) with no kernel change.

What it does not do: the ice does not move, break up, thicken or melt during the run (a dam-break
wave would break a real cover; this is the "cover holds" scenario), and the cover does not
spread the load to the banks. The result depth grids (.max, -NNNN.wd) are the liquid depth under
the ice; .mxe is the water level (a hole in the ice). Draw the polygon on the reach that is iced;
floodplain cells under it are lifted too.

Deck words (.par; TOML [sources] ice and [solver] keys):
  icefile FILE        GeoJSON polygons (Polygon / MultiPolygon features). Properties per feature:
                        thickness  ice thickness, m (or the deck's ice_thickness)
                        n_ice      Manning n of the ice underside (or the deck's ice_n)
                      a cell whose centre is in a polygon gets that feature's values; a later
                      feature wins where two overlap.
  ice_thickness T     m, for features without a thickness property
  ice_n N             for features without an n_ice property (no default: rough sheet ice is
                      about 0.01-0.03, a jam 0.04-0.10; the modeller picks)
  ice_sg S            specific gravity of the ice (default 0.916)
"""
import json
import math

import numpy as np

SG_DEFAULT = 0.916
R_FACTOR = 2.0 ** (2.0 / 3.0)       # n_eff / n_c for R = h / 2 (Manning's R^(2/3))


class IceError(ValueError):
    pass


def composite_n(n_bed, n_ice):
    """Belokon-Sabaneev composite Manning n of a bed and an ice underside."""
    nb = np.asarray(n_bed, np.float64)
    ni = np.asarray(n_ice, np.float64)
    return ((np.power(np.maximum(nb, 0.0), 1.5) + np.power(np.maximum(ni, 0.0), 1.5)) / 2.0) \
        ** (2.0 / 3.0)


class IceCover:
    """Where the cover is (mask), its thickness t (m) and underside n per cell, and the lift s t."""

    def __init__(self, mask, thickness, n_ice, sg, features):
        self.mask = mask
        self.thickness = thickness
        self.n_ice = n_ice
        self.sg = float(sg)
        self.lift = np.where(mask, self.sg * thickness, 0.0)
        self.features = features

    def n_eff(self, n_bed, mask=None):
        """The n a cell under the cover carries, from its bed n (all cells, or those of mask)."""
        m = self.mask if mask is None else mask
        return R_FACTOR * composite_n(n_bed, self.n_ice[m])

    def apply(self, z, n, valid):
        """(z, n) with the lift and the composite n on the covered valid cells."""
        m = self.mask & valid
        z2 = np.array(z, np.float64, copy=True)
        n2 = np.array(n, np.float64, copy=True)
        z2[m] = z2[m] + self.lift[m]
        n2[m] = R_FACTOR * composite_n(n2[m], self.n_ice[m])
        return z2, n2

    def summary(self, dx, valid=None):
        m = self.mask if valid is None else (self.mask & valid)
        k = int(m.sum())
        return {"cells": k, "area_m2": k * dx * dx, "features": self.features,
                "thickness_m_mean": round(float(self.thickness[m].mean()), 4) if k else 0.0,
                "thickness_m_max": round(float(self.thickness[m].max()), 4) if k else 0.0,
                "n_ice_mean": round(float(self.n_ice[m].mean()), 4) if k else 0.0,
                "sg": self.sg}


def _num(par, key, default):
    v = par.get(key, default)
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise IceError("{} must be a number (the .par gives {!r})".format(key, v))
    if not math.isfinite(x):
        raise IceError("{} must be a finite number (the .par gives {!r})".format(key, v))
    return x


def from_par(par, wd, shape, dx, xll, yll):
    """The deck's ice cover, or None without an icefile. Errors are IceError (a message)."""
    import os
    from .qtbuild import polygon_cells, _rings
    words = ("ice_thickness", "ice_n", "ice_sg")
    fname = par.get("icefile")
    if fname in (None, True, ""):
        if fname is True:
            raise IceError("icefile needs a GeoJSON file name")
        for w in words:
            if w in par:
                raise IceError("'{}' does nothing without an icefile (the polygons of the cover)"
                               .format(w))
        return None
    sg = _num(par, "ice_sg", SG_DEFAULT)
    if not 0.0 < sg <= 1.0:
        raise IceError("ice_sg must be in (0, 1] (got {})".format(sg))
    t_def = _num(par, "ice_thickness", None)
    n_def = _num(par, "ice_n", None)
    path = os.path.join(wd, str(fname))
    try:
        with open(path, encoding="utf-8") as f:
            gj = json.load(f)
    except (OSError, ValueError) as e:
        raise IceError("cannot read the ice file {}: {}".format(fname, e))
    feats = gj.get("features", [gj] if gj.get("type") == "Feature" else []) \
        if isinstance(gj, dict) else []
    ny, nx = shape
    mask = np.zeros(shape, bool)
    thick = np.zeros(shape)
    nice = np.zeros(shape)
    used = 0
    for k, ft in enumerate(feats):
        props = ft.get("properties") or {}
        polys = _rings(ft.get("geometry") or {})
        if not polys:
            continue

        def val(key, dflt, what):
            v = props.get(key)
            if v in (None, ""):
                if dflt is None:
                    raise IceError("ice feature {}: no {} property and no deck {} (it has no "
                                   "default)".format(k + 1, key, what))
                return dflt
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise IceError("ice feature {}: {} must be a number (got {!r})".format(k + 1, key, v))
            if not math.isfinite(x):
                raise IceError("ice feature {}: {} must be finite (got {!r})".format(k + 1, key, v))
            return x
        t = val("thickness", t_def, "ice_thickness")
        ni = val("n_ice", n_def, "ice_n")
        if not t >= 0.0:
            raise IceError("ice feature {}: thickness must not be negative (got {})".format(k + 1, t))
        if not 0.0 < ni < 1.0:
            raise IceError("ice feature {}: n_ice must be between 0 and 1 (got {})".format(k + 1, ni))
        cells = np.zeros(shape, bool)
        for poly in polys:
            cells |= polygon_cells(poly, ny, nx, dx, xll, yll)
        if cells.any():
            used += 1
        mask |= cells
        thick[cells] = t
        nice[cells] = ni
    if not mask.any():
        raise IceError("the ice file {} covers no cell of the grid (wrong coordinate system?)"
                       .format(fname))
    return IceCover(mask, thick, nice, sg, used)
