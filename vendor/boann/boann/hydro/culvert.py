"""Culverts for Boann: HDS-5 culvert hydraulics, rating tables, and the inlet / outlet patches a
culvert link draws from and feeds (Boann culvert design, 2026-12-05).

A culvert is a link that, each step, takes Q*dt from the cells at its inlet end and adds it to the
cells at its outlet end. The road or rail fill stays in the DEM, so water that tops the fill is
the 2-D solver's. Q comes from a rating table Q(headwater, tailwater) solved here at load from the
FHWA HDS-5 culvert equations (Schall et al. 2012, HDS-5 3rd edition, FHWA-HIF-12-026; US
government work), and the kernels look the table up every step.

Written from the HDS-5 equations and the papers' text only (Fernandez-Pato et al. 2020 for
spreading the link over the barrel width; De Vos et al. 2026 for the draw cap). No other model's
code was read.

HDS-5 (SI, per barrel; D = rise, A = full barrel area, S = barrel slope):
  inlet control, X = Ku Q / (A D^0.5), Ku = 1.811
    unsubmerged form 1   HW/D = Hc/D + K X^M + Ks S       (Hc: specific head at critical depth)
    unsubmerged form 2   HW/D = K X^M
    submerged            HW/D = c X^2 + Y + Ks S          Ks = -0.5 (+0.7 for mitered inlets)
    unsubmerged up to X = 3.5, submerged from X = 4.0, a straight line between.
  outlet control
    full barrel          HW = ho + (1 + ke + 2 g n^2 L / R^(4/3)) V^2 / 2g - L S,
                         ho = max(TW, (dc + D) / 2)
    part-full barrel     a standard-step backwater profile from the outlet (start max(TW, dc))
                         to the inlet: HW = y_in + (1 + ke) V_in^2 / 2g; when the profile reaches
                         the soffit the full-barrel line is used. A steep barrel (normal depth
                         below critical) with tailwater below critical depth is not outlet
                         controlled.
  The headwater a flow needs is the larger of the two; Q(HW, TW) is its inverse.

The inlet constants (form, K, M, c, Y) below were checked line by line against the printed HDS-5
Table A.1 (charts 1, 2 and 8) on 2026-12-06: all nine match. The concrete box with 30 to 75 degree
wingwall flares is chart 8 scale 1, equation form 1 in that table. Ks and the default entrance
loss ke are not in Table A.1 (Ks from the inlet-control equations' text; ke defaults are
typical values an engineer should override from the culvert's own entrance).
"""
import hashlib
import math
import os
import sys

import numpy as np

G = 9.80665
KU = 1.811                    # HDS-5 SI unit factor
X_UNSUB = 3.5                 # unsubmerged inlet equations up to Ku Q / (A D^0.5) = 3.5
X_SUB = 4.0                   # submerged from 4.0

# HDS-5 Table A.1 inlet constants (checked, see above): form, K, M, c, Y, Ks, default ke
INLETS = {
    "box_wingwall_30_75": (1, 0.026, 1.0, 0.0347, 0.81, -0.5, 0.4),
    "box_wingwall_90_15": (1, 0.061, 0.75, 0.0400, 0.80, -0.5, 0.5),
    "box_wingwall_0": (1, 0.061, 0.75, 0.0423, 0.82, -0.5, 0.5),
    "pipe_concrete_square_headwall": (1, 0.0098, 2.0, 0.0398, 0.67, -0.5, 0.5),
    "pipe_concrete_groove_headwall": (1, 0.0018, 2.0, 0.0292, 0.74, -0.5, 0.2),
    "pipe_concrete_groove_projecting": (1, 0.0045, 2.0, 0.0317, 0.69, -0.5, 0.2),
    "pipe_cmp_headwall": (1, 0.0078, 2.0, 0.0379, 0.69, -0.5, 0.5),
    "pipe_cmp_mitered": (1, 0.0210, 1.33, 0.0463, 0.75, 0.7, 0.7),
    "pipe_cmp_projecting": (1, 0.0340, 1.50, 0.0553, 0.54, -0.5, 0.9),
}
PIPE_ROUND_TOL = 0.01      # a pipe's span and rise may differ by this share of the rise (rounding)
DEFAULT_INLET = {"box": "box_wingwall_30_75", "pipe": "pipe_concrete_square_headwall"}

NH, NT = 96, 48               # rating-table nodes: headwater, tailwater (square-root spaced)
NQ = 400                      # flows the table is solved at before inverting
STEP_SEGMENTS = 16            # backwater profile segments along the barrel
BLOCK = 24                    # reals per culvert in the kernel's culvert block
N_STATE = 7                   # state words per culvert: Q, eta_in, eta_out, |Q|max, eta_in max,
                              # eta_out max, blocked (0 open, 1 blocked; 10.12.0)
DRAWCAP = 0.5                 # culvert_drawcap when the deck gives none
CUT_NAMED = 1e-3              # the share of a link's water, cut, that a run warns of
PATCH_TRIES = 3               # cells a patch may search outward to find bed below the soffit


class CulvertError(ValueError):
    pass


# -- barrel sections ------------------------------------------------------------------------------

class Section:
    """One barrel: 'box' (span x rise) or 'pipe' (diameter = rise)."""

    def __init__(self, shape, span, rise):
        if shape not in ("box", "pipe"):
            raise CulvertError("shape must be box or pipe, not {!r}".format(shape))
        self.shape = shape
        self.D = float(rise)
        self.B = float(span) if shape == "box" else float(rise)
        if not (self.D > 0.0 and self.B > 0.0):
            raise CulvertError("span and rise must be positive")
        self.A_full = self.B * self.D if shape == "box" else math.pi * self.D ** 2 / 4.0
        self.P_full = 2.0 * (self.B + self.D) if shape == "box" else math.pi * self.D
        self.R_full = self.A_full / self.P_full

    def geom(self, y):
        """(area, wetted perimeter, top width) at depth y (array), y clipped to (0, D]."""
        y = np.clip(np.asarray(y, float), 1e-9, self.D)
        if self.shape == "box":
            return self.B * y, self.B + 2.0 * y, np.full_like(y, self.B)
        th = 2.0 * np.arccos(np.clip(1.0 - 2.0 * y / self.D, -1.0, 1.0))
        a = self.D ** 2 / 8.0 * (th - np.sin(th))
        p = self.D * th / 2.0
        t = np.maximum(self.D * np.sin(th / 2.0), 1e-6 * self.D)
        return a, p, t


def _bisect(f, lo, hi, n=50):
    """Root of increasing f on [lo, hi] (arrays), elementwise."""
    lo = np.array(lo, float)
    hi = np.array(hi, float)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return 0.5 * (lo + hi)


def _energy_depth(sec, Q, target, lo, D, n=10):
    """The subcritical depth y in [lo, D] with y + Q^2 / (2 g A(y)^2) = target (arrays), lo at or
    above critical depth. Newton steps from D (specific energy is increasing and convex there, so
    they come down onto the root from above), each kept inside the bracket that the signs so far
    leave, with a halving whenever a step would leave it. Callers clip targets outside
    [E(lo), E(D)] themselves."""
    lo = np.array(lo, float) + np.zeros_like(target)
    hi = np.full_like(lo, D)
    y = hi.copy()
    with np.errstate(all="ignore"):
        for _ in range(n):
            a, _p, t = sec.geom(y)
            f = y + Q ** 2 / (2.0 * G * a ** 2) - target
            pos = f > 0.0
            hi = np.where(pos, y, hi)
            lo = np.where(pos, lo, y)
            d = 1.0 - Q ** 2 * t / (G * a ** 3)
            yn = y - f / d
            bad = ~np.isfinite(yn) | (yn <= lo) | (yn >= hi)
            y = np.where(bad, 0.5 * (lo + hi), yn)
    return y


def critical_depth(sec, Q):
    """dc per barrel flow Q (array), at most D."""
    Q = np.asarray(Q, float)

    def f(y):                       # Froude^2 - 1 falls with depth: return 1 - Fr^2 (rises)
        a, _p, t = sec.geom(y)
        return 1.0 - Q ** 2 * t / (G * a ** 3)
    dc = _bisect(f, np.full(Q.shape, 1e-9), np.full(Q.shape, sec.D))
    return np.where(Q > 0.0, dc, 0.0)


def normal_depth(sec, Q, n, S):
    """yn per barrel flow (array); inf on a flat or adverse barrel or above full Manning flow."""
    Q = np.asarray(Q, float)
    if S <= 0.0:
        return np.full(Q.shape, np.inf)

    def f(y):
        a, p, _t = sec.geom(y)
        return a * (a / p) ** (2.0 / 3.0) * math.sqrt(S) / n - Q
    qfull = sec.A_full * sec.R_full ** (2.0 / 3.0) * math.sqrt(S) / n
    yn = _bisect(f, np.full(Q.shape, 1e-9), np.full(Q.shape, sec.D))
    return np.where(Q >= qfull, np.inf, yn)


# -- one culvert ----------------------------------------------------------------------------------

class Culvert:
    """A culvert as the deck gives it. Lengths and levels in metres, map coordinates."""

    def __init__(self, name, x_up, y_up, x_dn, y_dn, shape, span, rise, inv_up, inv_dn,
                 barrels=1, length=None, n=0.013, ke=None, inlet=None, wall=0.15, br=None,
                 tr=None, bm=None):
        self.name = str(name)
        for key, v in (("x_up", x_up), ("y_up", y_up), ("x_dn", x_dn), ("y_dn", y_dn),
                       ("span", span), ("rise", rise), ("inv_up", inv_up), ("inv_dn", inv_dn),
                       ("barrels", barrels), ("br", br), ("tr", tr)):
            if v is not None and not math.isfinite(float(v)):
                raise CulvertError("{}: {} must be a finite number, not {!r}".format(
                    self.name, key, float(v)))
        self.up = (float(x_up), float(y_up))
        self.dn = (float(x_dn), float(y_dn))
        self.sec = Section(shape, span, rise)
        self.shape = shape
        # (the 1e-9 lets a span exactly 1 % off pass however its decimals round)
        if shape == "pipe" and (abs(float(span) - float(rise))
                                > PIPE_ROUND_TOL * float(rise) * (1.0 + 1e-9)):
            raise CulvertError("{}: a pipe is round, so its span must equal its rise (the "
                               "diameter), not span {:g} m and rise {:g} m".format(
                                   self.name, float(span), float(rise)))
        # a pipe's span is its diameter, so the opening's width and its hydraulics are one pipe's
        self.span, self.rise = self.sec.B, self.sec.D
        self.inv_up, self.inv_dn = float(inv_up), float(inv_dn)
        self.barrels = int(barrels)
        if self.barrels < 1:
            raise CulvertError("{}: barrels must be 1 or more".format(self.name))
        d = math.hypot(self.dn[0] - self.up[0], self.dn[1] - self.up[1])
        if d <= 0.0:
            raise CulvertError("{}: the two ends are the same point".format(self.name))
        self.length = float(length) if length is not None else d
        self.n = float(n)
        self.inlet = inlet or DEFAULT_INLET[shape]
        if self.inlet not in INLETS:
            raise CulvertError("{}: unknown inlet type {!r} (one of {})".format(
                self.name, self.inlet, ", ".join(sorted(INLETS))))
        self.ke = float(ke) if ke is not None else INLETS[self.inlet][6]
        self.wall = float(wall)
        # written so that NaN, which compares False, is refused too
        for key, v in (("length", self.length), ("n", self.n)):
            if not 0.0 < v < math.inf:
                raise CulvertError("{}: {} must be a finite number above 0, not {!r}".format(
                    self.name, key, v))
        for key, v in (("ke", self.ke), ("wall", self.wall)):
            if not 0.0 <= v < math.inf:
                raise CulvertError("{}: {} must be a finite number, 0 or more, not {!r}".format(
                    self.name, key, v))
        # blockage scenario (10.12.0): None = the deck's culvert_blockage / _trigger words
        self.br = None if br is None else float(br)
        self.tr = None if tr is None else float(tr)
        self.bm = None if bm is None else str(bm).lower()
        if self.bm is not None and self.bm not in BLOCKAGE_METHODS:
            raise CulvertError("{}: bm (blockage method) must be area or energy".format(self.name))
        self.inlet_open = 1.0            # an entrance-blocked culvert's open share (ELM, inlet)
        if self.br is not None and not 0.0 <= self.br < 1.0:
            raise CulvertError("{}: br (blockage ratio) must be in [0, 1)".format(self.name))
        if self.tr is not None and self.tr < 0.0:
            raise CulvertError("{}: tr (blockage trigger) must be 0 or more".format(self.name))

    def blocked(self, br, method="area"):
        """The culvert with blockage ratio br (blocked share of the area).

        'area', the reduced-area method for bottom-up blockage (sediment on the floor, the whole
        barrel; Ollett et al. 2017): rise (1 - br), both inverts raised by br x rise, everything
        else the same. A pipe stays a pipe of the reduced diameter (sitting on the sediment): the
        HDS-5 inlet equations have no silted-pipe form.

        'energy', the energy-loss method for blockage at the entrance (debris; the barrel stays
        clear): outlet control takes the blocked entrance loss of Ollett et al. (2017) Eq. 10,
        the same as Sellevold et al. (2023) Eq. 6,
            k'e = ((1 + sqrt(ke)) / (1 - br) - 1)^2     (on the full barrel's velocity),
        a thin orifice in front of the inlet. Inlet control has no energy form (Ollett et al.):
        it takes the reduced-area discharge ratio Qb / Q = 1 - br at the same headwater
        (Sellevold et al. Eq. 8), i.e. the open inlet's headwater for Q / (1 - br). Sellevold et
        al. measured k'e below this for bevelled and socket inlets (up to 124 % over), so the
        method leans conservative."""
        if method == "energy":
            ke = ((1.0 + math.sqrt(self.ke)) / (1.0 - br) - 1.0) ** 2
            c = Culvert(self.name, self.up[0], self.up[1], self.dn[0], self.dn[1], self.shape,
                        self.span, self.rise, self.inv_up, self.inv_dn, self.barrels,
                        self.length, self.n, ke, self.inlet, self.wall)
            c.inlet_open = 1.0 - br
            return c
        s = br * self.rise
        c = Culvert(self.name, self.up[0], self.up[1], self.dn[0], self.dn[1], self.shape,
                    self.span if self.shape == "box" else self.span * (1.0 - br),
                    self.rise * (1.0 - br), self.inv_up + s, self.inv_dn + s, self.barrels,
                    self.length, self.n, self.ke, self.inlet, self.wall)
        return c

    @property
    def width(self):
        """Opening width across all barrels (m)."""
        return self.barrels * self.span + (self.barrels - 1) * self.wall

    # HDS-5, per barrel, headwater depth above the upstream invert of the flow direction --------

    def inlet_hw(self, Q, S):
        form, K, M, c, Y, Ks, _ke = INLETS[self.inlet]
        sec = self.sec
        D = sec.D
        Q = np.asarray(Q, float) / self.inlet_open
        X = KU * Q / (sec.A_full * math.sqrt(D))
        if form == 1:
            dc = critical_depth(sec, Q)
            a, _p, _t = sec.geom(dc)
            hc = np.where(Q > 0.0, dc + Q ** 2 / (2.0 * G * a ** 2), 0.0)
            unsub = hc + D * (K * X ** M + Ks * S)
        else:
            unsub = D * K * X ** M
        sub = D * (c * X ** 2 + Y + Ks * S)
        w = np.clip((X - X_UNSUB) / (X_SUB - X_UNSUB), 0.0, 1.0)
        hw = (1.0 - w) * unsub + w * sub
        return np.where(Q > 0.0, np.maximum(hw, 0.0), 0.0)

    def outlet_hw(self, Q, tw, drop):
        """Headwater (above the inlet invert) outlet control needs, per barrel flow Q (array),
        tailwater depth tw above the outlet invert (scalar), drop = inlet invert - outlet invert.
        -inf where the barrel is not outlet controlled."""
        sec = self.sec
        D = sec.D
        L = self.length
        S = drop / L
        Q = np.asarray(Q, float)
        tw = np.maximum(np.asarray(tw, float), 0.0) + np.zeros_like(Q)
        Vf = Q / sec.A_full
        hf = (1.0 + self.ke + 2.0 * G * self.n ** 2 * L / sec.R_full ** (4.0 / 3.0)) * \
            Vf ** 2 / (2.0 * G)
        dc = critical_depth(sec, Q)
        full = np.maximum(tw, 0.5 * (dc + D)) + hf - drop
        yn = normal_depth(sec, Q, self.n, S)
        steep = (yn < dc) & (tw < dc)
        y = np.maximum(tw, dc)
        is_full = y >= D
        dx = L / STEP_SEGMENTS
        ok = ~is_full

        def energy(yy):
            a, _p, _t = sec.geom(yy)
            return yy + Q ** 2 / (2.0 * G * a ** 2)

        def sf(yy):
            a, p, _t = sec.geom(yy)
            return (self.n * Q / a) ** 2 / (a / p) ** (4.0 / 3.0)

        for _seg in range(STEP_SEGMENTS):
            e_dn = energy(y)
            s_dn = sf(y)
            y_up = y.copy()
            for _it in range(3):
                target = e_dn + dx * (0.5 * (s_dn + sf(y_up)) - S)
                e_c = energy(dc)
                e_d = energy(np.full_like(y, D))
                over = target >= e_d
                under = target <= e_c
                y_up = _energy_depth(sec, Q, target, np.maximum(dc, 1e-9), D)
                y_up = np.where(under, dc, y_up)
                y_up = np.where(over, D, y_up)
            is_full = is_full | (ok & (y_up >= D * (1.0 - 1e-9)))
            y = np.where(is_full, D, y_up)
        a_in, _p, _t = sec.geom(y)
        part = y + (1.0 + self.ke) * Q ** 2 / (2.0 * G * a_in ** 2)
        hw = np.where(is_full, full, part)
        hw = np.where(steep, -np.inf, hw)
        return np.where(Q > 0.0, hw, np.maximum(tw - drop, 0.0))

    def headwater(self, Q_total, tw, reverse=False):
        """Headwater depth above the upstream invert (of the flow direction) the culvert needs to
        pass Q_total (array, all barrels) against tailwater depth tw, and which control governs
        (True: inlet)."""
        drop = (self.inv_up - self.inv_dn) * (-1.0 if reverse else 1.0)
        S = drop / self.length
        q = np.asarray(Q_total, float) / self.barrels
        hi = self.inlet_hw(q, S)
        ho = self.outlet_hw(q, tw, drop)
        return np.maximum(hi, ho), hi >= ho

    def q_direct(self, hw, tw, reverse=False, nq=6000):
        """Q (all barrels) for headwater depth hw (scalar or array) and tailwater depth tw
        (scalar), from HW(Q) solved at nq flows (float64): the reference the rating table is
        checked against (40 times the table's flow resolution)."""
        hw = np.asarray(hw, float)
        qmax = self.q_bound(float(np.max(hw)) if hw.size else 1.0)
        qs = qmax * (np.arange(nq) / (nq - 1.0)) ** 2
        req, _inl = self.headwater(qs, tw, reverse)
        req = np.maximum.accumulate(np.where(np.isfinite(req), req, 0.0))
        q = np.interp(hw, req, qs, left=0.0, right=qs[-1])
        return np.where(hw <= req[0], 0.0, q)

    def q_bound(self, hw):
        """A flow the culvert cannot reach at headwater depth hw: orifice flow x 2."""
        return 2.0 * self.barrels * self.sec.A_full * math.sqrt(2.0 * G * max(hw, 1e-6)) + 1e-6

    def rating_table(self, hwmax, dhmax, reverse=False, nh=NH, nt=NT, iters=32, shift=0.0):
        """Q[nh, nt] (m3/s, all barrels) at headwater depth hw_i = hwmax*(i/(nh-1))^2 above the
        upstream invert and head difference dh_j = dhmax*(j/(nt-1))^2 between the two ends'
        water levels (of the flow direction); tailwater depth tw = max(hw + drop - dh, 0).
        Every node is solved by bisection on Q (float64, all nodes at once). Near equal levels Q
        grows as sqrt(dh), so the kernels interpolate Q^2, close to linear in both node
        coordinates. shift: the nodes' headwater is measured from an invert this much lower than
        this culvert's own (a blocked culvert's table on the open culvert's axes, 10.12.0)."""
        drop = (self.inv_up - self.inv_dn) * (-1.0 if reverse else 1.0)
        hw = hwmax * (np.arange(nh) / (nh - 1.0)) ** 2
        dh = dhmax * (np.arange(nt) / (nt - 1.0)) ** 2
        HW, DH = np.meshgrid(hw, dh, indexing="ij")
        hwf = HW.ravel() - shift
        twf = np.maximum(hwf + drop - DH.ravel(), 0.0)
        lo = np.zeros_like(hwf)
        hi = 2.0 * self.barrels * self.sec.A_full * np.sqrt(2.0 * G * np.maximum(hwf, 1e-6)) + 1e-6
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            req, _inl = self.headwater(mid, twf, reverse)
            big = req > hwf
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        q = 0.5 * (lo + hi)
        q = np.where((hwf <= 0.0) | (DH.ravel() <= 0.0), 0.0, q)
        return q.reshape(nh, nt)


# -- the deck's culvert file -----------------------------------------------------------------------

REQUIRED = ("shape", "span", "rise", "inv_up", "inv_dn")
OPTIONAL = ("barrels", "length", "n", "ke", "inlet", "wall", "br", "tr", "bm")
BLOCKAGE_METHODS = ("area", "energy")


def read_culverts(path):
    """Culverts from a culvert file: one per line,
        name x_up y_up x_dn y_dn key=value ...
    keys shape (box|pipe), span, rise, inv_up, inv_dn (m) required, a pipe's span equal to its
    rise (the diameter); barrels, length (m; default the distance between the ends), n (barrel
    Manning, 0.013), ke (entrance loss; default by inlet type), inlet (HDS-5 inlet type), wall (m
    between barrels, 0.15), br (blockage ratio, 0 to below 1), tr (blockage trigger, headwater /
    rise) and bm (blockage method, area or energy) optional. '#' starts a comment.
    Upstream end first."""
    out = []
    with open(path) as f:
        for k, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            where = "{} line {}".format(os.path.basename(path), k)
            if len(parts) < 5:
                raise CulvertError("{}: needs name x_up y_up x_dn y_dn key=value ...".format(where))
            try:
                xy = [float(v) for v in parts[1:5]]
            except ValueError:
                raise CulvertError("{}: the end coordinates are not numbers".format(where))
            kv = {}
            for tok in parts[5:]:
                if "=" not in tok:
                    raise CulvertError("{}: {!r} is not key=value".format(where, tok))
                key, val = tok.split("=", 1)
                key = key.lower()
                if key not in REQUIRED + OPTIONAL:
                    raise CulvertError("{}: unknown key {!r}".format(where, key))
                kv[key] = val
            miss = [r for r in REQUIRED if r not in kv]
            if miss:
                raise CulvertError("{}: missing {}".format(where, ", ".join(miss)))
            args = {}
            for key, val in kv.items():
                if key in ("shape", "inlet", "bm"):
                    args[key] = val.lower()
                elif key == "barrels":
                    try:
                        args[key] = int(val)
                    except ValueError:
                        raise CulvertError("{}: barrels = {!r} is not a whole number".format(
                            where, val))
                else:
                    try:
                        args[key] = float(val)
                    except ValueError:
                        raise CulvertError("{}: {} = {!r} is not a number".format(where, key, val))
            try:
                out.append(Culvert(parts[0], *xy, **args))
            except CulvertError as e:
                raise CulvertError("{}: {}".format(where, e))
    return out


# -- patches --------------------------------------------------------------------------------------

def _below_soffit(grid, z, cells, soffit):
    """The candidate cells that exist, are valid, and whose bed is below the soffit."""
    return [(j, i) for j, i in cells
            if grid.inside(j, i) and grid.valid[j, i] and z[j, i] < soffit]


def _neighborhood_below(grid, z, end, outward, soffit):
    """Valid cells within PATCH_TRIES of `end` whose bed is below `soffit` and that are not
    back down the barrel.

    The on-axis strip is only as wide as the opening (one cell on a coarse grid). A road-fill
    cell on that strip is above the soffit while the channel cell beside it, the cell the
    invert was taken from, is below it and off the strip. The nearest such cell is the patch,
    with any other within half a cell of it (the end sitting on a shared corner)."""
    dx = grid.dx
    ux, uy = outward
    j0, i0 = grid.cell_of(end[0], end[1])
    found = []
    for dj in range(-PATCH_TRIES, PATCH_TRIES + 1):
        for di in range(-PATCH_TRIES, PATCH_TRIES + 1):
            j, i = j0 + dj, i0 + di
            if not grid.inside(j, i) or not grid.valid[j, i] or not z[j, i] < soffit:
                continue
            cx = float(grid.x_centre(i))
            cy = float(grid.y_centre(j))
            along = (cx - end[0]) * ux + (cy - end[1]) * uy
            if along < -0.5 * dx:
                continue
            found.append((math.hypot(cx - end[0], cy - end[1]), j, i))
    if not found:
        return []
    found.sort()
    nearest = found[0][0]
    return [(j, i) for dist, j, i in found if dist <= nearest + 0.5 * dx]


def _end_patch(c, grid, z, end, outward, coupling, depth=0.0, shift=0.0, wide=True):
    """(rows, cols) of the cells a culvert end draws from or feeds.

    'patch' (design candidate C2): one layer of cells across the barrel direction at the end,
    as wide as the opening (at least one cell), and `depth` metres deep away from the culvert
    (at least the one layer); 'cell' (C1): the one cell holding the end point. `shift` moves
    the layer that many metres further out (the cells a culvert reads its levels from).
    Only valid cells whose bed is below the soffit (end invert + rise) count; with none, the
    layer steps one cell further out, up to PATCH_TRIES times. With `wide` (the exchange
    patch), the same reach is then searched off the barrel axis for the channel cell beside
    the road fill. The level layer leaves `wide` off: a side pit out there is not the gauge,
    and the caller reads the level from the inlet cell instead."""
    dx = grid.dx
    upstream = end is c.up
    inv = c.inv_up if upstream else c.inv_dn
    soffit = inv + c.rise
    ux, uy = outward
    end = (end[0] + ux * shift, end[1] + uy * shift)
    vx, vy = -uy, ux
    half = max(0.5 * c.width, 0.5 * dx)
    thick = dx * max(abs(ux), abs(uy))
    for m in range(PATCH_TRIES + 1):
        px, py = end[0] + ux * dx * m, end[1] + uy * dx * m
        if coupling == "cell":
            j, i = grid.cell_of(px, py)
            cand = [(j, i)] if grid.inside(j, i) else []
        else:
            r = max(half, depth) + dx
            j0, i0 = grid.cell_of(px - r, py + r)
            j1, i1 = grid.cell_of(px + r, py - r)
            jj, ii = np.mgrid[max(j0, 0):min(j1, grid.ny - 1) + 1,
                              max(i0, 0):min(i1, grid.nx - 1) + 1]
            xc = grid.x_centre(ii)
            yc = grid.y_centre(jj)
            a = (xc - px) * ux + (yc - py) * uy
            b = (xc - px) * vx + (yc - py) * vy
            sel = (a >= -0.5 * thick) & (a < max(0.5 * thick, depth - 0.5 * thick)) & \
                (np.abs(b) <= half)
            cand = list(zip(jj[sel].tolist(), ii[sel].tolist()))
            if not cand:
                j, i = grid.cell_of(px, py)
                cand = [(j, i)] if grid.inside(j, i) else []
        keep = _below_soffit(grid, z, cand, soffit)
        if keep:
            return keep
    # 14.11.2: the strip missed. A fill cell on the barrel axis is above the soffit; the
    # channel cell beside it, within the same reach, is the one the link can draw from.
    # 14.11.3: not for the level layer. That search is already a cell outward, and this
    # neighbourhood drops the inlet (it lies back toward the barrel), so a different low
    # cell would become the gauge and the road would stay uncut.
    if wide:
        found = _neighborhood_below(grid, z, end, outward, soffit)
        if found:
            return found
    raise CulvertError("culvert {}: no valid cell with bed below the soffit ({:.2f} m) within {} "
                       "cells of its {} end".format(c.name, soffit, PATCH_TRIES,
                                                    "upstream" if upstream else "downstream"))


def _end_patch_or_none(c, grid, z, end, outward, coupling, depth=0.0, shift=0.0):
    """The on-axis level layer, or None when it is all above the soffit.

    No off-axis search: the inlet cell is behind this layer, and a side pit in the window
    is not its gauge. The caller then reads the level from the exchange patch."""
    try:
        return _end_patch(c, grid, z, end, outward, coupling, depth, shift, wide=False)
    except CulvertError:
        return None


def patches(c, grid, z, coupling="patch", depth=0.0, sense=0.0):
    """(inlet cells, outlet cells, inlet level cells, outlet level cells) as lists of (row, col);
    the level cells are the patches themselves when sense is 0, else the layer `sense` metres
    (at least one cell) further out, on the barrel axis only. When that layer is all above
    the soffit (the bank one cell past a ditch, or only a side pit further out), the levels
    are read from the patches: the inlet cell is the gauge."""
    ux = (c.dn[0] - c.up[0])
    uy = (c.dn[1] - c.up[1])
    L = math.hypot(ux, uy)
    ux, uy = ux / L, uy / L
    pin = _end_patch(c, grid, z, c.up, (-ux, -uy), coupling, depth)
    pout = _end_patch(c, grid, z, c.dn, (ux, uy), coupling, depth)
    if set(pin) & set(pout):
        raise CulvertError("culvert {}: its inlet and outlet cells overlap; the ends need to be "
                           "at least two cells apart".format(c.name))
    if sense <= 0.0:
        return pin, pout, pin, pout
    sense = max(sense, grid.dx)          # at least the next layer out
    sin = _end_patch_or_none(c, grid, z, c.up, (-ux, -uy), coupling, 0.0, sense) or pin
    sout = _end_patch_or_none(c, grid, z, c.dn, (ux, uy), coupling, 0.0, sense) or pout
    return pin, pout, sin, sout


def crest_above(c, grid, z):
    """Highest bed on the straight line between the ends, minus the higher invert (m, >= 0):
    the fill the culvert runs under."""
    n = max(2, int(math.ceil(math.hypot(c.dn[0] - c.up[0], c.dn[1] - c.up[1]) / (0.5 * grid.dx))))
    top = -np.inf
    for k in range(n + 1):
        f = k / float(n)
        j, i = grid.cell_of(c.up[0] + f * (c.dn[0] - c.up[0]), c.up[1] + f * (c.dn[1] - c.up[1]))
        if grid.inside(j, i) and grid.valid[j, i]:
            top = max(top, float(z[j, i]))
    if not np.isfinite(top):
        return 0.0
    return max(top - max(c.inv_up, c.inv_dn), 0.0)


# -- the kernel's view ----------------------------------------------------------------------------

class Settings:
    """The .par's culvert keys."""

    def __init__(self, coupling="patch", relax=10.0, drawcap=DRAWCAP, eqcap=0.0, depth=0.0,
                 sense=-1.0, blockage=0.0, trigger=0.0, method="area"):
        if coupling not in ("patch", "cell"):
            raise CulvertError("culvert_coupling must be patch or cell, not {!r}".format(coupling))
        if not relax >= 0.0:
            raise CulvertError("culvert_relax must be 0 or more seconds")
        if not 0.0 < drawcap <= 1.0:
            raise CulvertError("culvert_drawcap must be in (0, 1]")
        if not eqcap >= 0.0:
            raise CulvertError("culvert_eqcap must be 0 (off) or more")
        if not 0.0 <= blockage < 1.0:
            raise CulvertError("culvert_blockage must be in [0, 1)")
        if not trigger >= 0.0:
            raise CulvertError("culvert_blockage_trigger must be 0 or more")
        if method not in BLOCKAGE_METHODS:
            raise CulvertError("culvert_blockage_method must be area or energy, not {!r}"
                               .format(method))
        self.method = method             # ... and method (area: sediment; energy: entrance)
        self.blockage = float(blockage)  # every culvert's blockage ratio unless its line has br
        self.trigger = float(trigger)    # ... and trigger (headwater / rise; 0: from the start)
        self.coupling = coupling
        self.relax = float(relax)
        self.drawcap = float(drawcap)
        self.eqcap = float(eqcap)
        self.depth = float(depth)        # patch depth (m); below 0: the culvert's rise
        self.sense = float(sense)        # level cells this far beyond the patches (m); below
        #                                  0: the culvert's rise

    def sense_for(self, c):
        if self.coupling == "cell":
            return 0.0
        return c.rise if self.sense < 0.0 else self.sense

    def depth_for(self, c):
        return c.rise if self.depth < 0.0 else self.depth

    def blockage_for(self, c):
        """(blockage ratio, trigger headwater above the upstream invert in m, method) for
        culvert c"""
        br = self.blockage if c.br is None else c.br
        tr = self.trigger if c.tr is None else c.tr
        return br, tr * c.rise, (self.method if c.bm is None else c.bm)

    @classmethod
    def from_par(cls, par):
        def num(key, d):
            v = par.get(key)
            if v is None or v is True:
                return d
            try:
                return float(v)
            except ValueError:
                raise CulvertError("the .par value of {} ({!r}) is not a number".format(key, v))
        cp = par.get("culvert_coupling")
        cp = "patch" if cp is None or cp is True else str(cp).strip().lower()
        bm = par.get("culvert_blockage_method")
        bm = "area" if bm is None or bm is True else str(bm).strip().lower()
        return cls(cp, num("culvert_relax", 10.0), num("culvert_drawcap", DRAWCAP),
                   num("culvert_eqcap", 0.0), num("culvert_patch_depth", 0.0),
                   num("culvert_sense", -1.0), num("culvert_blockage", 0.0),
                   num("culvert_blockage_trigger", 0.0), bm)


class Link:
    """A culvert placed on the grid: its patches and rating tables. crest: the fill height over
    the higher invert (m) when the caller reads it from a finer grid than the one the patches are
    on (NIT reads it from the deck's own DEM); None reads it from `grid`."""

    def __init__(self, c, grid, z, settings, crest=None):
        self.c = c
        self.pin, self.pout, self.sin, self.sout = patches(
            c, grid, z, settings.coupling, settings.depth_for(c), settings.sense_for(c))
        if crest is None:
            crest = crest_above(c, grid, z)
        self.hwmax = max(3.0 * c.rise, crest + 2.0, 1.0)
        drop = c.inv_up - c.inv_dn
        self.dhmax_f = self.hwmax + max(drop, 0.0)
        self.dhmax_r = self.hwmax + max(-drop, 0.0)
        self.tab_f = cached_table(c, self.hwmax, self.dhmax_f, False)
        self.tab_r = cached_table(c, self.hwmax, self.dhmax_r, True)
        # blockage scenario (10.12.0): the blocked culvert's tables on the same axes
        self.br, self.trig, self.bmethod = settings.blockage_for(c)
        if self.br > 0.0:
            cb = c.blocked(self.br, self.bmethod)
            sh = self.br * c.rise if self.bmethod == "area" else 0.0
            self.tab_fb = cached_table(cb, self.hwmax, self.dhmax_f, False, shift=sh)
            self.tab_rb = cached_table(cb, self.hwmax, self.dhmax_r, True, shift=sh)
        else:
            self.tab_fb = self.tab_rb = None


TABLE_CACHE_VERSION = "1"     # bump when rating_table's numbers change


def _table_cache_dir():
    """Boann's cache folder (DAMSAFETY_MF_CACHE, as the compiled kernels use) + culvert_tables;
    None when it cannot be made."""
    d = os.environ.get("DAMSAFETY_MF_CACHE")
    if not d:
        if sys.platform == "darwin":
            d = os.path.expanduser("~/Library/Caches/DamSafety/metalflood")
        else:
            d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                             "DamSafety", "metalflood")
    d = os.path.join(d, "culvert_tables")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    try:
        # user-private: a planted rating table would silently alter flood/hazard results (L3);
        # best-effort, a no-op on Windows
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _table_verified(path):
    """True if the cached table's bytes match the hash Boann wrote beside it. A table swapped under
    its hashed name (right shape, finite, wrong numbers) passes the shape/finiteness checks but not
    this, so it is recomputed rather than trusted (L3)."""
    try:
        with open(path + ".sha256") as f:
            want = f.read().strip()
        return bool(want) and _sha256_file(path) == want
    except OSError:
        return False


def cached_table(c, hwmax, dhmax, reverse, shift=0.0):
    """c.rating_table(hwmax, dhmax, reverse), kept on disk under a hash of everything it depends
    on, so the passes of a run (and later runs) build each culvert's tables once. A missing or
    unreadable cache only means the table is solved again."""
    key = repr((TABLE_CACHE_VERSION, c.shape, c.span, c.rise, c.inv_up, c.inv_dn, c.barrels,
                c.length, c.n, c.ke, c.inlet, c.wall, float(hwmax), float(dhmax), bool(reverse),
                NH, NT, X_UNSUB, X_SUB, STEP_SEGMENTS, INLETS[c.inlet])
               + ((float(shift),) if shift else ())
               + ((float(c.inlet_open),) if c.inlet_open != 1.0 else ()))
    d = _table_cache_dir()
    path = None
    if d is not None:
        path = os.path.join(d, hashlib.sha256(key.encode()).hexdigest()[:32] + ".npy")
        try:
            if _table_verified(path):
                tab = np.load(path)
                if tab.shape == (NH, NT) and np.all(np.isfinite(tab)):
                    return tab
        except (OSError, ValueError):
            pass
    tab = c.rating_table(hwmax, dhmax, reverse=reverse, shift=shift)
    if path is not None:
        tmp = "{}.{}.tmp.npy".format(path[:-4], os.getpid())
        try:
            np.save(tmp, tab)
            os.replace(tmp, path)
            with open(path + ".sha256", "w") as f:    # bind the bytes for a later run to verify (L3)
                f.write(_sha256_file(path))
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return tab


def table_lookup(tab, hw, dh, hwmax, dhmax):
    """The kernels' table lookup, in float64 (tests): bilinear in Q^2 on the square-root node
    spacing; dh clamped to [0, dhmax]; above hwmax the flow grows as sqrt(hw)."""
    if hw <= 0.0 or dh <= 0.0:
        return 0.0
    nh, nt = tab.shape
    scale = 1.0
    if hw > hwmax:
        scale = math.sqrt(hw / hwmax)
        hw = hwmax
    dh = min(dh, dhmax)
    sh = math.sqrt(hw / hwmax) * (nh - 1)
    i = min(int(sh), nh - 2)
    fh = sh - i
    sd = math.sqrt(dh / dhmax) * (nt - 1)
    j = min(int(sd), nt - 2)
    fd = sd - j
    q2 = ((1 - fh) * ((1 - fd) * tab[i, j] ** 2 + fd * tab[i, j + 1] ** 2) +
          fh * ((1 - fd) * tab[i + 1, j] ** 2 + fd * tab[i + 1, j + 1] ** 2))
    return scale * math.sqrt(max(q2, 0.0))


def share_table(gives, takes, n_src, src0, points, every):
    """What the kernels need to hold links to the water of a cell several of them draw from: only
    the patch entries on those cells, so that a step costs what they are and not all links times
    all links. gives / takes: per link the {cell: entry} it may draw from and can only deliver to;
    n_src: the end of the sources; points: the cells of the deck's own point sources, flat indices as
    gives and takes have them (a cell that matched none would lose its inflow in silence), for the
    kernels that must look those up; every: list each cell a link draws from, shared or not.

    Returns ([whether each link draws from such a cell], table), the table [] when none does. It
    holds the number of cells, the shift from a source to its second word (a patch entry's: the
    draw asked for; a link's state words': the Q asked for, whether it was cut, the volumes asked
    for and cut so far, the first stage's Q), how many words that makes with the cells' own, the
    first of the cells' (what each can give, then what each gets from point sources), how many
    cells have a point source (they come first), where each cell's entries start and end, and the
    entries: source, link + 1 (0: a point source)."""
    for c in points or ():
        if not isinstance(c, (int, np.integer)):
            raise TypeError("share_table wants each point source's flat cell index, not {!r}".format(c))
    drawn = {}
    for k, g in enumerate(gives):
        for c in g:
            drawn.setdefault(c, []).append(k)
    held = {c for c, ks in drawn.items() if every or len(ks) > 1}
    marked = [any(c in held for c in g) for g in gives]
    if not held:
        return marked, []
    on = {c: [] for c in held}
    for i, c in enumerate(points or ()):
        if c in on:
            on[c].append((i, 0))
    for k, (g, t) in enumerate(zip(gives, takes)):
        for d in (g, t):
            for c, s in d.items():
                if c in on:
                    on[c].append((s, k + 1))
    cells = sorted(held, key=lambda c: min(on[c]))
    n = n_src - src0
    head = [len(cells), n, n + 2 * len(cells), n_src + n,
            sum(1 for c in cells if min(on[c])[1] == 0)]
    starts, pairs = [], []
    at = len(head) + len(cells) + 1
    for c in cells:
        starts.append(at + len(pairs))
        for s, k in sorted(on[c]):
            pairs += [s, k]
    return marked, head + starts + [at + len(pairs)] + pairs


def kernel_pack(links, grid, settings, src0, zshift=0.0, points=None, every=False, twice=False):
    """Sources and the culvert block for the kernels.

    Returns (cells, kinds, culvert_index, block): per source its cell (flat index), kind
    ('in' / 'out' patch cell, 'sense' level cell, 'state' word) and culvert; block = BLOCK reals
    per culvert, then share_table's table when links share a cell, then every rating table. src0 =
    the number of deck point sources before these (their indices in the kernels' source arrays).
    zshift is taken off both inverts, for kernels that hold the bed relative to a datum (FV: the
    lowest cell). points, every: share_table's. twice: the kernel has two runs of a word per source
    (ACC's sdh), and the second words come after both."""
    cells, kinds, cidx = [], [], []
    heads, tables = [], []
    gives, takes = [], []
    s = src0
    for lk in links:                     # the entries, as laid out below
        ends = []
        for patch in (lk.pin, lk.pout):
            ends.append({j * grid.nx + i: s + n for n, (j, i) in enumerate(patch)})
            s += len(patch)
        if not (lk.sin is lk.pin and lk.sout is lk.pout):
            s += len(lk.sin) + len(lk.sout)
        s += N_STATE
        if getattr(lk, "pump", False):   # a pump only draws at its intake
            gives.append(ends[0])
            takes.append(ends[1])
        else:
            gives.append({**ends[1], **ends[0]})
            takes.append({})
    # the links that share a cell they may draw from carry their draw cap negative: the kernels
    # then hold their combined draw to what the cell has
    marked, share = share_table(gives, takes, s, src0, points, every)
    for c in points or ():               # a cell of another grid (the deck's finer one) may lie past it
        if not 0 <= c < grid.nx * grid.ny:
            raise ValueError("point source cell {} is off the links' grid of {} x {} cells".format(
                c, grid.nx, grid.ny))
    if share and twice:
        share[1] += s
        share[3] += s
    tab_off = BLOCK * len(links) + len(share)
    for k, lk in enumerate(links):
        s_in0 = src0 + len(cells)
        for j, i in lk.pin:
            cells.append(j * grid.nx + i)
            kinds.append("in")
            cidx.append(k)
        s_out0 = src0 + len(cells)
        for j, i in lk.pout:
            cells.append(j * grid.nx + i)
            kinds.append("out")
            cidx.append(k)
        if lk.sin is lk.pin and lk.sout is lk.pout:
            s_sin0, s_sout0 = s_in0, s_out0
        else:                            # one end alone can fall back to its patch (patches())
            s_sin0 = src0 + len(cells)
            for j, i in lk.sin:
                cells.append(j * grid.nx + i)
                kinds.append("sense")
                cidx.append(k)
            s_sout0 = src0 + len(cells)
            for j, i in lk.sout:
                cells.append(j * grid.nx + i)
                kinds.append("sense")
                cidx.append(k)
        s_state = src0 + len(cells)
        j0, i0 = lk.pin[0]
        for _w in range(N_STATE):
            cells.append(j0 * grid.nx + i0)
            kinds.append("state")
            cidx.append(k)
        nh, nt = lk.tab_f.shape
        off_f = tab_off
        tab_off += nh * nt
        off_r = tab_off
        tab_off += nh * nt
        tables += [lk.tab_f.ravel(), lk.tab_r.ravel()]
        if lk.tab_fb is not None:
            off_fb = tab_off
            tab_off += nh * nt
            off_rb = tab_off
            tab_off += nh * nt
            tables += [lk.tab_fb.ravel(), lk.tab_rb.ravel()]
            trig = lk.trig
        else:
            off_fb, off_rb, trig = off_f, off_r, 3.0e38         # never blocks
        if getattr(lk, "pump", False):
            # a pump (structure.py): eqcap -1 marks it; hwmax / dhmax forward carry its on / off
            # intake levels (on the kernel's datum); its table is the curve's lifts, then flows
            hw, dhf, eqc = lk.on - zshift, lk.off - zshift, -1.0
        else:
            hw, dhf, eqc = lk.hwmax, lk.dhmax_f, settings.eqcap
        heads.append([lk.c.inv_up - zshift, lk.c.inv_dn - zshift, hw, dhf, lk.dhmax_r, nh, nt,
                      off_f, off_r, s_in0, len(lk.pin), s_out0, len(lk.pout), s_state,
                      settings.relax,
                      -settings.drawcap if marked[k] else settings.drawcap, eqc,
                      s_sin0, len(lk.sin), s_sout0, len(lk.sout), off_fb, off_rb, trig])
    block = np.concatenate([np.asarray(heads, np.float64).ravel(),
                            np.asarray(share, np.float64)] + tables) if links \
        else np.zeros(0)
    if block.size >= 2 ** 24:
        raise CulvertError("the culvert tables need {} values; float32 kernels index exactly only "
                           "below 2^24".format(block.size))
    return cells, kinds, cidx, block


def shares(block, n):
    """Whether any of the n links of kernel_pack's block shares a cell it draws from (or is held to
    what its cells have for another reason, share_table's every)."""
    return bool(n) and bool((np.asarray(block[15:n * BLOCK:BLOCK]) < 0.0).any())


def shared_cells(block, n):
    """How many cells the n links of kernel_pack's block share (0: none; see shares)."""
    return int(round(float(block[n * BLOCK]))) if shares(block, n) else 0


def share_words(block, n):
    """How many second words the kernels want for kernel_pack's block of n links (share_table)."""
    return int(round(float(block[n * BLOCK + 2]))) if shares(block, n) else 0


def cuts(words, first, block, n):
    """[(m3 asked for, m3 cut)] of each of the n links over the run, from the kernels' words;
    first: each link's first state word in them. (0, 0) for a link never held to a shared cell."""
    if not shares(block, n):
        return [(0.0, 0.0)] * n
    off = int(round(float(block[n * BLOCK + 1])))
    return [(float(words[w + off + 2]), float(words[w + off + 3]))
            if block[k * BLOCK + 15] < 0.0 else (0.0, 0.0) for k, w in enumerate(first)]


def load(path, grid, z, par):
    """(settings, [Link]) for the deck's culvert file."""
    settings = Settings.from_par(par)
    links = [Link(c, grid, z, settings) for c in read_culverts(path)]
    return settings, links


def load_coarse(path, fine_grid, fine_z, grid, z, par):
    """(settings, [Link], notes) for a solver on a coarser grid than the deck's (NIT): patches on
    `grid` (its bed `z`, e.g. each coarse cell's lowest pixel), the fill height read on the deck's
    own grid. A culvert whose two ends fall in the same coarse cell joins that cell to itself, so it
    is left out and named in the notes."""
    settings = Settings.from_par(par)
    links, notes = [], []
    for c in read_culverts(path):
        if grid.cell_of(*c.up) == grid.cell_of(*c.dn):
            notes.append("culvert {}: both ends are in one {:g} m cell, so it is left out (the "
                         "cell holds the fill and both sides of it)".format(c.name, grid.dx))
            continue
        links.append(Link(c, grid, z, settings, crest=crest_above(c, fine_grid, fine_z)))
    return settings, links, notes


def write_series(root, links, rows):
    """<root>.culvert: time, then Q (m3/s), the inlet and the outlet level (m) per culvert."""
    names = [lk.c.name for lk in links]
    with open(root + ".culvert", "w", encoding="utf-8") as f:
        f.write("Time " + " ".join("{0}_Q {0}_eta_in {0}_eta_out".format(n) for n in names) + "\n")
        for r in rows:
            f.write("{:.3f} ".format(r[0]) + " ".join("{:.4f}".format(v) for v in r[1:]) + "\n")


def cut_warnings(culverts):
    """{"culvert_warnings": [the warning for run.json]} on the links that got less than they asked
    for, because the cells they draw from had no more to give; {} without. culverts: summary's."""
    named = [c for c in culverts
             if c.get("shared_cut_m3", 0.0) > CUT_NAMED * c.get("shared_asked_m3", 0.0)]
    if not named:
        return {}
    named.sort(key=lambda c: -c["shared_cut_m3"] / c["shared_asked_m3"])
    more = "" if len(named) <= 6 else " and {} more".format(len(named) - 6)
    said = ("{} delivered less than asked for: the cells they draw from had no more water to give. "
            "Not moved, of what each asked for: {}{}. A wider intake (radius on a pump, "
            "culvert_patch_depth) or fewer links on a cell lets them draw more").format(
                "1 culvert or pump" if len(named) == 1 else
                "{} culverts or pumps".format(len(named)),
                ", ".join("{} {:.2g}% ({:.4g} m3)".format(
                    c["name"], 100.0 * c["shared_cut_m3"] / c["shared_asked_m3"],
                    c["shared_cut_m3"]) for c in named[:6]), more)
    return {"culvert_warnings": [said]}


def summary(links, states, say=None, cut=None):
    """The run stats' culverts list, from each culvert's state words (Q, eta_in, eta_out, |Q|
    max, eta_in max, eta_out max); says one line per culvert. cut: cuts' list, for the links the
    cells they share held to less than they asked for."""
    out = []
    for lk, stt, (asked, less) in zip(links, states, cut or [(0.0, 0.0)] * len(links)):
        out.append({"name": lk.c.name, "peak_q_m3s": stt[3], "peak_eta_in_m": stt[4],
                    "peak_eta_out_m": stt[5], "inlet_cells": len(lk.pin),
                    "outlet_cells": len(lk.pout)})
        if getattr(lk, "pump", False):
            out[-1]["pump"] = True
        if less > 0.0:
            out[-1].update({"shared_asked_m3": asked, "shared_cut_m3": less})
        if getattr(lk, "br", 0.0) > 0.0:
            out[-1].update({"blockage_ratio": lk.br, "blockage_trigger_hw_m": lk.trig,
                            "blockage_method": lk.bmethod,
                            "blocked": len(stt) > 6 and stt[6] != 0.0})
            if say:
                say("culvert {}: blockage {:.0%} ({}), trigger at {:.2f} m headwater: {}".format(
                    lk.c.name, lk.br, "reduced area, bottom-up" if lk.bmethod == "area" else
                    "entrance energy loss", lk.trig,
                                           "BLOCKED" if out[-1]["blocked"] else "not reached"))
        if say:
            say("{} {}: peak Q {:.3f} m3/s, peak level {:.3f} m at the inlet, {:.3f} m at "
                "the outlet ({} + {} cells)".format("pump" if getattr(lk, "pump", False)
                                                    else "culvert", lk.c.name, stt[3], stt[4], stt[5],
                                                    len(lk.pin), len(lk.pout)))
    return out
