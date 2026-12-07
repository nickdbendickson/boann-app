"""Bridges for Boann: rules on the grid faces under a bridge deck (Boann culvert and bridge
design, 2026-12-05).

A bridge stays a terrain opening: bare-earth LiDAR already leaves the deck out, so the channel
under it is in the DEM. The faces that cross the bridge's upstream deck edge, between the
abutments, become bridge faces and take up to three extra rules:

  below the low chord   pier drag as a form loss, added to the face's implicit friction:
                          head loss = Cd (pier frontal area / flow area) V^2 / 2g
                        which, spread over one cell, is a momentum loss of
                          Cd beta' q |q| / (2 h dx)    (beta' = pier width share below the chord)
  above the low chord   the face discharge (per metre) is capped at flow through the opening
                        under the deck, less the piers, a = (low chord - bed)(1 - beta), driven by
                        the upstream ENERGY level E = eta_up + V^2 / 2g (V the approach velocity,
                        the face's discharge over the upstream depth, at most critical):
                          outlet free (sluice)       q = Cd_free a sqrt(2 g (E - bed - a_h / 2))
                          outlet submerged (orifice) q = Cd_sub  a sqrt(2 g (E - eta_down))
                        the orifice once the downstream level is above the low chord (a straight
                        blend over the first 5 % of the opening height, so the switch is
                        continuous). Pressure flow starts when E reaches the low chord.
  above the deck top    plus weir flow over the deck, q = C H^1.5, H = E - deck top,
                        drowned once the downstream head passes M H (modular limit), as
                          q = C H^1.5 min(1, s sqrt(1 - s) / (M sqrt(1 - M))), s = H_down / H
                        which equals the free weir at s = M and falls to 0 at s = 1.
                        (11.0.0: the energy level and the outlet switch; 10.8-10.12 used the water
                        level and the smaller of sluice and orifice, 0.1-0.7 m high against
                        an independent 1D steady bridge model on the B1 channel.)

The cap only ever lowers a face discharge that runs from the higher level to the lower one, so a
pool at rest stays at rest. Rules 'drag' (design candidate B1) uses the pier drag alone, 'full'
(B2) adds the cap and the deck weir.

The low chord is rarely on record for a waterway crossing. When the file gives none it is the deck
top less a deck depth (1.0 m unless the file says otherwise), and the run's report marks it as
assumed. The deck top, when not given, is the road crest at the approaches: the lower of the
highest beds found near each end of the line.

Written from the design text and textbook sluice, orifice and weir equations. No other model's
code was read.
"""
import math
import os

import numpy as np

G = 9.80665
BLOCK = 12                  # reals per bridge face in the kernel's bridge block
KEY_BASE = 4096.0           # face keys are stored as hi, lo = divmod(2 f + axis, KEY_BASE)
DECK_DEPTH = 1.0            # m: low chord = deck top - this, when the low chord is not given
APPROACH_CELLS = 3          # cells either side of each end searched for the road crest
SWITCH_BAND = 0.05          # outlet sluice -> orifice blend: tailwater 0..this x opening
#                             height above the low chord
OK_BX, OK_BY = 8, 16        # cell bits: the x face east of / the y face south of the cell is a
#                             bridge face (acc9 A9_OK_BX / A9_OK_BY)
RULES = {"drag": 1, "full": 2}

KEYS = ("deck_top", "low_chord", "deck_depth", "piers", "pier_width", "pier_cd", "cd_free",
        "cd_sub", "weir_c", "modular")


class BridgeError(ValueError):
    pass


class Bridge:
    """One bridge: the upstream deck edge from (x1, y1) to (x2, y2), abutment to abutment."""

    def __init__(self, name, x1, y1, x2, y2, deck_top=None, low_chord=None, deck_depth=None,
                 piers=0, pier_width=0.6, pier_cd=1.2, cd_free=0.5, cd_sub=0.8, weir_c=1.6,
                 modular=0.5):
        self.name = name
        self.p1, self.p2 = (float(x1), float(y1)), (float(x2), float(y2))
        self.length = math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])
        if self.length <= 0.0:
            raise BridgeError("the two ends are the same point")
        self.deck_top = None if deck_top is None else float(deck_top)
        self.low_chord = None if low_chord is None else float(low_chord)
        self.deck_depth = DECK_DEPTH if deck_depth is None else float(deck_depth)
        self.piers = int(piers)
        self.pier_width = float(pier_width)
        self.pier_cd = float(pier_cd)
        self.cd_free, self.cd_sub = float(cd_free), float(cd_sub)
        self.weir_c = float(weir_c)
        self.modular = float(modular)
        if self.piers < 0 or self.pier_width < 0.0 or self.pier_cd < 0.0:
            raise BridgeError("piers, pier_width and pier_cd must be 0 or more")
        if self.deck_depth < 0.0:
            raise BridgeError("deck_depth must be 0 or more")
        if not (0.0 < self.cd_free <= 1.5 and 0.0 < self.cd_sub <= 1.5):
            raise BridgeError("cd_free and cd_sub must be in (0, 1.5]")
        if not self.weir_c > 0.0:
            raise BridgeError("weir_c must be above 0")
        if not 0.0 < self.modular < 1.0:
            raise BridgeError("modular must be in (0, 1)")
        if self.beta >= 1.0:
            raise BridgeError("the piers ({} x {:g} m) fill the whole {:.1f} m opening".format(
                self.piers, self.pier_width, self.length))
        if (self.deck_top is not None and self.low_chord is not None
                and self.low_chord > self.deck_top):
            raise BridgeError("low_chord is above deck_top")
        self.low_chord_assumed = self.low_chord is None
        self.deck_top_from_dem = self.deck_top is None

    @property
    def beta(self):
        """share of the line's width the piers fill (Placed.beta uses the opening on the grid)"""
        return self.piers * self.pier_width / self.length


def read_bridges(path):
    """Bridges from a bridge file: one per line,
        name x1 y1 x2 y2 key=value ...
    (x1, y1)-(x2, y2) is the upstream edge of the deck from one abutment to the other, in map
    coordinates. Keys, all optional: deck_top (m; default the road crest at the approaches, from
    the DEM), low_chord (m; default deck_top - deck_depth, marked assumed), deck_depth (1.0 m),
    piers (count, 0), pier_width (0.6 m), pier_cd (pier drag coefficient, 1.2), cd_free (0.5),
    cd_sub (0.8), weir_c (deck weir C in q = C H^1.5, SI, 1.6), modular (drowned-weir limit,
    0.5). '#' starts a comment."""
    out = []
    with open(path) as f:
        for k, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            where = "{} line {}".format(os.path.basename(path), k)
            if len(parts) < 5:
                raise BridgeError("{}: needs name x1 y1 x2 y2 key=value ...".format(where))
            try:
                xy = [float(v) for v in parts[1:5]]
            except ValueError:
                raise BridgeError("{}: the end coordinates are not numbers".format(where))
            args = {}
            for tok in parts[5:]:
                if "=" not in tok:
                    raise BridgeError("{}: {!r} is not key=value".format(where, tok))
                key, val = tok.split("=", 1)
                key = key.lower()
                if key not in KEYS:
                    raise BridgeError("{}: unknown key {!r}".format(where, key))
                try:
                    args[key] = int(val) if key == "piers" else float(val)
                except ValueError:
                    raise BridgeError("{}: {} = {!r} is not a number".format(where, key, val))
            try:
                out.append(Bridge(parts[0], *xy, **args))
            except BridgeError as e:
                raise BridgeError("{}: {}".format(where, e))
    return out


def bridge_faces(b, grid):
    """[(axis, f, L, R)] of the faces the deck line crosses: axis 0 for an x face (f = r (nx + 1)
    + c, between cells L = (r, c - 1) and R = (r, c)), 1 for a y face (f = r nx + c, between
    L = (r - 1, c) and R = (r, c)); L and R as flat cell indices. A face is crossed when its two
    cell centres lie on opposite sides of the line and the face's midpoint projects onto the
    segment, so any path of cells across the opening passes one of them."""
    (x1, y1), (x2, y2) = b.p1, b.p2
    ux, uy = (x2 - x1) / b.length, (y2 - y1) / b.length
    nx, ny, dx = grid.nx, grid.ny, grid.dx
    pad = dx
    j0, i0 = grid.cell_of(min(x1, x2) - pad, max(y1, y2) + pad)
    j1, i1 = grid.cell_of(max(x1, x2) + pad, min(y1, y2) - pad)
    j0, i0 = max(j0, 0), max(i0, 0)
    j1, i1 = min(j1, ny - 1), min(i1, nx - 1)
    out = []
    if j1 < j0 or i1 < i0:
        return out

    def side(j, i):
        return (grid.x_centre(i) - x1) * uy - (grid.y_centre(j) - y1) * ux

    def along(xm, ym):
        return (xm - x1) * ux + (ym - y1) * uy

    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            # x face east of (j, i)
            if i + 1 < nx:
                sa, sb = side(j, i), side(j, i + 1)
                if (sa > 0.0) != (sb > 0.0):
                    t = along(float(grid.xll + (i + 1) * dx), float(grid.y_centre(j)))
                    if 0.0 <= t <= b.length:
                        out.append((0, j * (nx + 1) + i + 1, j * nx + i, j * nx + i + 1))
            # y face south of (j, i)
            if j + 1 < ny:
                sa, sb = side(j, i), side(j + 1, i)
                if (sa > 0.0) != (sb > 0.0):
                    t = along(float(grid.x_centre(i)), float(grid.ytop - (j + 1) * dx))
                    if 0.0 <= t <= b.length:
                        out.append((1, (j + 1) * nx + i, j * nx + i, (j + 1) * nx + i))
    return out


def road_crest(b, grid, z):
    """The deck top read from the DEM: the lower of the highest valid beds within APPROACH_CELLS
    cells of each end of the line, along it (the road at the two approaches)."""
    (x1, y1), (x2, y2) = b.p1, b.p2
    ux, uy = (x2 - x1) / b.length, (y2 - y1) / b.length
    tops = []
    for (px, py), s in (((x1, y1), -1.0), ((x2, y2), 1.0)):
        top = -np.inf
        for m in range(-APPROACH_CELLS * 2, APPROACH_CELLS * 2 + 1):
            d = 0.5 * grid.dx * m * s
            j, i = grid.cell_of(px + ux * d, py + uy * d)
            if grid.inside(j, i) and grid.valid[j, i]:
                top = max(top, float(z[j, i]))
        tops.append(top)
    top = min(tops)
    if not np.isfinite(top):
        raise BridgeError("bridge {}: no valid DEM cell beyond its ends to read the road crest "
                          "from; give deck_top".format(b.name))
    return top


def _valid_faces(b, grid):
    v = grid.valid.ravel()
    return [f for f in bridge_faces(b, grid) if v[f[2]] and v[f[3]]]


class Placed:
    """A bridge on the grid: its faces and the levels they use."""

    def __init__(self, b, grid, z, fine=None):
        """fine: (grid, z) of the deck's own DEM when `grid` is a coarser solver grid (NIT): the
        road crest and the opening are read there, the faces are `grid`'s."""
        self.b = b
        self.faces = _valid_faces(b, grid)
        if not self.faces:
            raise BridgeError("bridge {}: its deck line crosses no face between two valid "
                              "cells".format(b.name))
        fgrid, fz = fine if fine is not None else (grid, z)
        self.deck_top = b.deck_top if b.deck_top is not None else road_crest(b, fgrid, fz)
        self.low_chord = b.low_chord if b.low_chord is not None else \
            self.deck_top - b.deck_depth
        if self.low_chord > self.deck_top:
            raise BridgeError("bridge {}: low chord {:.2f} m is above the deck top {:.2f} "
                              "m".format(b.name, self.low_chord, self.deck_top))
        # the opening: the width of the faces the line crosses across the flow (a line drawn
        # past the banks counts only where there are cells), at most the line's length
        (x1, y1), (x2, y2) = b.p1, b.p2
        ux, uy = abs(x2 - x1) / b.length, abs(y2 - y1) / b.length
        nfine = len(self.faces) if fine is None else len(_valid_faces(b, fgrid))
        self.opening = min(b.length, nfine * fgrid.dx / (ux + uy))
        self.beta = b.piers * b.pier_width / self.opening
        if self.beta >= 1.0:
            raise BridgeError("bridge {}: the piers ({} x {:g} m) fill the whole {:.1f} m "
                              "opening".format(b.name, b.piers, b.pier_width, self.opening))
        zf = z.ravel()
        self.face_bed = [max(float(zf[L]), float(zf[R])) for _, _, L, R in self.faces]
        self.lowest_bed = min(self.face_bed)


class Settings:
    """The .par's bridge keys."""

    def __init__(self, rules="full"):
        if rules not in RULES:
            raise BridgeError("bridge_rules must be drag or full, not {!r}".format(rules))
        self.rules = rules

    @classmethod
    def from_par(cls, par):
        r = par.get("bridge_rules")
        r = "full" if r is None or r is True else str(r).strip().lower()
        return cls(r)


def load(path, grid, z, par, fine=None):
    """(settings, [Placed]) for the deck's bridge file. Two bridges may not share a face. fine:
    (grid, z) of the deck's own DEM when grid is a coarser solver grid (Placed)."""
    settings = Settings.from_par(par)
    placed = [Placed(b, grid, z, fine) for b in read_bridges(path)]
    seen = {}
    for pb in placed:
        for ax, f, _, _ in pb.faces:
            if (ax, f) in seen:
                raise BridgeError("bridges {} and {} cross the same face".format(
                    seen[(ax, f)], pb.b.name))
            seen[(ax, f)] = pb.b.name
    return settings, placed


def kernel_pack(placed, settings, zshift=0.0):
    """(block, ok_bits) for acc9: block holds BLOCK reals per bridge face, sorted by key:
    key hi, key lo (key = 2 f + axis), low chord, deck top, pier share beta, pier Cd, Cd free,
    Cd submerged, weir C, modular limit, rules (1 drag, 2 full), bridge index. ok_bits: [(cell,
    bit)] marking the face on the cell west / north of it. zshift is taken off both levels."""
    rows, bits = [], []
    for k, pb in enumerate(placed):
        b = pb.b
        for ax, f, L, R in pb.faces:
            key = 2 * f + ax
            hi, lo = divmod(key, int(KEY_BASE))
            rows.append([hi, lo, pb.low_chord - zshift, pb.deck_top - zshift, pb.beta, b.pier_cd,
                         b.cd_free, b.cd_sub, b.weir_c, b.modular, RULES[settings.rules], k])
            bits.append((L, OK_BX if ax == 0 else OK_BY))
    rows.sort(key=lambda r: r[0] * KEY_BASE + r[1])
    return np.asarray(rows, float).ravel(), bits


def face_q(etaL, etaR, zL, zR, q, row, dx, dt, nf2=0.0, g=G, h_dry=1e-3, h_max=1e10):
    """The kernel's bridge face update in float64 for one face (theta 1, |q| friction), for
    tests: row as kernel_pack packs it."""
    zlow, ztop, beta, cdp, cdf, cds, cw, M, rules = row[2:11]
    hf = max(etaL, etaR) - max(zL, zR)
    if hf <= h_dry:
        return 0.0
    hc = min(hf, h_max)
    zf = max(zL, zR)
    S = (etaR - etaL) / dx
    Q = abs(q)
    bel = min(max((zlow - zf) / hf, 0.0), 1.0)
    denom = 1.0 + g * dt * nf2 * Q * hc ** (-7.0 / 3.0) + dt * cdp * beta * bel * Q / (2.0 * hc * dx)
    qn = (q - g * hc * dt * S) / denom
    if rules >= 2 and etaL != etaR:
        eu, ed = max(etaL, etaR), min(etaL, etaR)
        sgn = 1.0 if etaL > etaR else -1.0
        hu = eu - (zL if etaL > etaR else zR)
        E = eu + approach_head(q * sgn, hu, g)
        if E > zlow and qn * sgn > 0.0:
            qn = sgn * min(abs(qn), cap(E, ed, zf, zlow, ztop, beta, cdf, cds, cw, M, g))
    return qn


def approach_head(qa, h, g=G):
    """Velocity head of the approach flow, qa^2 / (2 g h^2) for qa running toward the bridge
    (0 otherwise or when dry), at most h / 2 (critical flow)."""
    if qa <= 0.0 or h <= 0.0:
        return 0.0
    return min(qa * qa / (2.0 * g * h * h), 0.5 * h)


def cap(E, ed, zf, zlow, ztop, beta, cdf, cds, cw, M, g=G):
    """Most discharge per metre a bridge face passes with upstream energy level E (water level +
    approach velocity head) and downstream level ed < E (float64, tests). Below the low chord at
    the outlet: free sluice; from SWITCH_BAND x opening height above it: submerged orifice; a
    straight blend between."""
    Z = max(zlow - zf, 0.0)
    a = Z * (1.0 - beta)
    qf = cdf * a * math.sqrt(2.0 * g * max(E - zf - 0.5 * Z, 0.0))
    qs = cds * a * math.sqrt(2.0 * g * max(E - ed, 0.0))
    w = min(max((ed - zlow) / (SWITCH_BAND * Z), 0.0), 1.0) if Z > 0.0 else 1.0
    c = qf + w * (qs - qf)
    if E > ztop:
        H = E - ztop
        wq = cw * H * math.sqrt(H)
        Hd = ed - ztop
        if Hd > M * H:
            s = Hd / H
            wq *= min(1.0, s * math.sqrt(1.0 - s) / (M * math.sqrt(1.0 - M)))
        c += wq
    return c


def summary(placed, settings, say=None):
    """The run stats' bridges list; says one line per bridge."""
    out = []
    for pb in placed:
        b = pb.b
        out.append({"name": b.name, "faces": len(pb.faces), "rules": settings.rules,
                    "deck_top_m": pb.deck_top, "deck_top_from_dem": b.deck_top_from_dem,
                    "low_chord_m": pb.low_chord, "low_chord_assumed": b.low_chord_assumed,
                    "piers": b.piers, "pier_width_m": b.pier_width,
                    "opening_m": pb.opening, "pier_share": pb.beta,
                    "lowest_bed_m": pb.lowest_bed})
        if say:
            say("bridge {}: {} faces, deck top {:.2f} m{}, low chord {:.2f} m{}, {} piers, rules "
                "{}".format(b.name, len(pb.faces), pb.deck_top,
                            " (road crest from the DEM)" if b.deck_top_from_dem else "",
                            pb.low_chord,
                            " (ASSUMED: deck top - {:g} m)".format(b.deck_depth)
                            if b.low_chord_assumed else "", b.piers, settings.rules))
    return out
