"""Rainfall losses for rain on the grid (Boann 11.2.0): the SCS curve number and Green-Ampt
methods, applied to the rainfall before it reaches the grid (rainfall excess), per cell.

Off unless the deck names a method, so a deck without the `losses` word runs exactly as before.

Clean-room: written from the published methods only, never from another model's source.
  SCS curve number  USDA NRCS, National Engineering Handbook Part 630 Hydrology, Chapter 10
                    "Estimation of Direct Runoff from Storm Rainfall" (2004), Eq. 10-9 to 10-12:
                    S = 1000 / CN - 10 (inches), Ia = lambda S (lambda = 0.2 in the handbook),
                    Q = (P - Ia)^2 / (P - Ia + S) for P > Ia, else 0.
  Green-Ampt        Green and Ampt (1911); the ponding-time form for a rainfall of known intensity
                    in Chow, Maidment and Mays, Applied Hydrology (1988), sections 4.3-4.4 (Eq.
                    4.3.6 and 4.3.8 for capacity and cumulative infiltration, 4.4.1-4.4.5 for the
                    ponding time and the infiltration after ponding): capacity
                    f = Ks (1 + psi dtheta / F); before ponding all rain soaks in; ponding starts
                    at Fp = Ks psi dtheta / (i - Ks); after it F solves
                    F - Fp - psi dtheta ln((F + psi dtheta) / (Fp + psi dtheta)) = Ks (t - tp).
                    Parameter table by soil texture: Rawls, Brakensiek and Miller (1983), "Green-
                    Ampt infiltration parameters from soils data", J. Hydraul. Eng. 109(1) 62-70,
                    Table 1 (also Chow et al. 1988 Table 4.3.1).

How a run uses it. The losses take only the rain (as the excess-rainfall methods are written):
water that runs onto a cell from upstream does not soak in, and the soil does not recover between
bursts. Every `lossint` seconds (default 60) the engine asks plan() for each cell's share of the
coming interval's rain that reaches the grid (the factor, 0..1); the kernels add rain x factor
per cell; after the interval commit() books what fell (the kernels' own rain depth), so the
cumulative excess follows the method exactly whatever the interval (a cell given too much or too
little in one interval gets the difference in the next). The lost volume is gross rain - net rain
from the kernels' own totals, so the engine's mass check stays exact.

Deck words (.par; [losses] in a TOML case):
  losses scs | greenampt      the method (absent or `none`: no losses)
  lossint S                   seconds between factor updates (default 60)
  scs: cn N / cnfile GRID     curve number, one value or an ASCII grid on the DEM's grid (1-100)
       scs_lambda L           initial abstraction ratio (default 0.2, NEH 630 Ch. 10)
  greenampt: ga_ks K / ga_ksfile GRID          saturated hydraulic conductivity, mm/h
             ga_psi P / ga_psifile GRID        wetting-front suction head, mm
             ga_dtheta D / ga_dthetafile GRID  moisture deficit (effective porosity x (1 - initial
                                               saturation)), 0..1
             ga_f0 F                           infiltrated depth at the start, mm (default 0)
A grid's no-data cells take the single value if one is given, else the no-loss value (CN 100,
Ks 0). Grids derived from land cover and soils: losses_prep.py.

Outputs: <resroot>.infil, the cumulative lost depth per cell (m), and the run stats rain_gross_m3,
loss_m3 (rain_m3 is the rain that reached the grid, which the mass check uses).
"""
import math
import os

import numpy as np

from .deckio import EngineError, _load, _read_asc

METHODS = ("scs", "greenampt")
LOSSINT_DEFAULT = 60.0
SCS_LAMBDA_DEFAULT = 0.2
MM = 0.001
MM_PER_H = 0.001 / 3600.0
_NEWTON_ITERS = 40


def _num(par, key, default):
    v = par.get(key)
    if v is None or v is True:
        return default
    try:
        return float(v)
    except ValueError:
        raise EngineError("the .par value of {} ({!r}) is not a number".format(key, v))


def _grid(par, wd, key, shape, fallback):
    """(values, from_file): the grid file named by key<file>, or the one value key, or fallback."""
    one = _num(par, key, None)
    fkey = key + "file"
    v = par.get(fkey)
    if v is None or v is True:
        return np.full(shape, fallback if one is None else one, np.float64), False
    p = os.path.join(wd, str(v))
    if not os.path.isfile(p):
        raise EngineError("the {} file {} does not exist".format(fkey, v))
    a, *_r, nod = _load("{} grid".format(key), _read_asc, p, shape)
    a = np.asarray(a, np.float64)
    good = np.isfinite(a) & ~np.isclose(a, nod, atol=1e-4)
    return np.where(good, a, fallback if one is None else one), True


def from_par(par, wd, shape, valid):
    """The deck's Losses, or None when it asks for none."""
    m = par.get("losses")
    if m is None or m is True:
        if m is True:
            raise EngineError("'losses' needs a method: scs or greenampt")
        return None
    m = str(m).strip().lower().replace("-", "").replace("_", "")
    if m in ("none", "off", "0"):
        return None
    if m in ("scs", "cn", "curvenumber", "scscn"):
        m = "scs"
    if m not in METHODS:
        raise EngineError("losses must be scs or greenampt (got {!r})".format(par.get("losses")))
    lossint = _num(par, "lossint", LOSSINT_DEFAULT)
    if not lossint > 0.0:
        raise EngineError("lossint must be positive")
    if m == "scs":
        if par.get("cn") is None and par.get("cnfile") is None:
            raise EngineError("losses scs needs cn or cnfile")
        cn, _ = _grid(par, wd, "cn", shape, 100.0)
        lam = _num(par, "scs_lambda", SCS_LAMBDA_DEFAULT)
        if not 0.0 <= lam <= 1.0:
            raise EngineError("scs_lambda must be in [0, 1]")
        return ScsLosses(cn, valid, lam, lossint)
    for k in ("ga_ks", "ga_psi", "ga_dtheta"):
        if par.get(k) is None and par.get(k + "file") is None:
            raise EngineError("losses greenampt needs {0} or {0}file".format(k))
    ks, _ = _grid(par, wd, "ga_ks", shape, 0.0)
    psi, _ = _grid(par, wd, "ga_psi", shape, 0.0)
    dth, _ = _grid(par, wd, "ga_dtheta", shape, 0.0)
    f0 = _num(par, "ga_f0", 0.0)
    if f0 < 0.0:
        raise EngineError("ga_f0 must not be negative")
    return GreenAmptLosses(ks * MM_PER_H, psi * MM, dth, valid, lossint, f0 * MM)


def rain_depth(ts, rate, t0, t1):
    """Depth (m) of a rain series (times s, rate m/s, linear between the times, held past the
    ends) over [t0, t1]: the trapezoid sum over the knots inside."""
    if t1 <= t0:
        return 0.0
    ts = np.asarray(ts, np.float64)
    rate = np.asarray(rate, np.float64)
    inner = ts[(ts > t0) & (ts < t1)]
    tt = np.concatenate([[t0], inner, [t1]])
    rr = np.maximum(np.interp(tt, ts, rate), 0.0)
    return float(np.sum(0.5 * (rr[1:] + rr[:-1]) * np.diff(tt)))


class _Losses:
    method = "?"

    def __init__(self, valid, lossint):
        self.valid = np.asarray(valid, bool)
        self.lossint = float(lossint)
        self.p_cum = 0.0                                   # gross rain so far (m, every cell)
        self.lost = np.zeros(self.valid.shape)             # lost depth so far per cell (m)
        self.factor = np.ones(self.valid.shape)            # the planned interval's factor

    def times(self, sim_time):
        """The factor-update times in (0, sim_time]."""
        n = int(math.floor(sim_time / self.lossint + 1e-9))
        return np.arange(1, n + 1, dtype=np.float64) * self.lossint

    def next_time(self, t):
        """The first factor-update time after t."""
        k = math.floor(t / self.lossint + 1e-9) + 1
        return k * self.lossint

    def commit(self, depth):
        """The interval's gross rain depth `depth` (m) fell with the planned factors: book it."""
        if depth <= 0.0:
            return
        self._commit(depth)
        self.lost += np.where(self.valid, (1.0 - self.factor) * depth, 0.0)
        self.p_cum += depth

    def state(self):
        return {"p_cum": self.p_cum, "lost": self.lost.tolist(), "factor": self.factor.tolist(),
                "extra": self._state()}

    def _restore_common(self, s):
        self.p_cum = float(s["p_cum"])
        self.lost = np.asarray(s["lost"], np.float64).reshape(self.valid.shape)
        self.factor = np.asarray(s["factor"], np.float64).reshape(self.valid.shape)

    def summary(self):
        lost = self.lost[self.valid]
        return {"method": self.method, "lossint_s": self.lossint,
                "rain_gross_depth_m": self.p_cum,
                "mean_lost_depth_m": float(lost.mean()) if lost.size else 0.0,
                "max_lost_depth_m": float(lost.max()) if lost.size else 0.0}


class ScsLosses(_Losses):
    """SCS curve number (NEH 630 Ch. 10): cumulative excess Q(P) per cell."""
    method = "scs"

    def __init__(self, cn, valid, lam, lossint):
        super().__init__(valid, lossint)
        cn = np.clip(np.asarray(cn, np.float64), 1.0, 100.0)
        self.cn = cn
        self.S = (1000.0 / cn - 10.0) * 0.0254             # m (NEH 630 Eq. 10-12, inches -> m)
        self.Ia = lam * self.S
        self.lam = lam
        self.excess = np.zeros(cn.shape)                   # net depth delivered so far (m)

    def q_of(self, P):
        """Cumulative direct runoff (m) for cumulative rain P (m), NEH 630 Eq. 10-11."""
        pe = np.maximum(P - self.Ia, 0.0)
        den = pe + self.S
        return np.where(den > 0.0, pe * pe / np.where(den > 0.0, den, 1.0), P)

    def plan(self, t0, t1, ts, rate):
        r = rain_depth(ts, rate, t0, t1)
        if r <= 0.0:
            self.factor = np.ones(self.valid.shape)
            return self.factor
        want = self.q_of(self.p_cum + r) - self.excess
        self.factor = np.where(self.valid, np.clip(want / r, 0.0, 1.0), 1.0)
        return self.factor

    def _commit(self, depth):
        self.excess += np.where(self.valid, self.factor * depth, 0.0)

    def _state(self):
        return {"excess": self.excess.tolist()}

    def restore(self, s):
        self._restore_common(s)
        self.excess = np.asarray(s["extra"]["excess"], np.float64).reshape(self.valid.shape)


def ga_after_ponding(F0, tau, K, S):
    """Cumulative infiltration (m) after tau seconds of ponded Green-Ampt infiltration from F0:
    F - F0 - S ln((F + S) / (F0 + S)) = K tau (Chow et al. 1988 Eq. 4.3.8 from F0), Newton from
    F0 + K tau (the root is at or above it; g is convex and increasing there)."""
    F0 = np.asarray(F0, np.float64)
    target = K * tau
    F = F0 + target
    s_pos = S > 0.0
    Ss = np.where(s_pos, S, 1.0)
    for _ in range(_NEWTON_ITERS):
        g = F - F0 - np.where(s_pos, Ss * np.log((F + Ss) / (F0 + Ss)), 0.0) - target
        gp = np.where(s_pos, F / (F + Ss), 1.0)
        step = np.where(gp > 0.0, g / np.where(gp > 0.0, gp, 1.0), 0.0)
        F = np.maximum(F - step, F0 + target)
        if np.all(np.abs(step) <= 1e-12 * np.maximum(F, 1e-6)):
            break
    return F


def ga_interval(F, i, dt, K, S):
    """Cumulative infiltration (m) at the end of an interval of dt seconds of rain at intensity i
    (m/s) from F, by the ponding-time method (Chow et al. 1988 sec. 4.4). Never more than the rain."""
    F = np.asarray(F, np.float64)
    rain = i * dt
    if rain <= 0.0:
        return F.copy()
    Fc = F + rain                                      # all the rain soaks in
    with np.errstate(divide="ignore", invalid="ignore"):
        cap0 = np.where(F > 0.0, K * (1.0 + S / np.where(F > 0.0, F, 1.0)),
                        np.where(S > 0.0, np.inf, K))
        cap1 = K * (1.0 + S / Fc)
        ponded0 = i > cap0                             # ponded from the start
        ponds = ~ponded0 & (i > cap1)                  # ponds within the interval
        Fp = np.where(i > K, K * S / np.where(i > K, i - K, 1.0), Fc)
        dtp = np.clip((Fp - F) / i, 0.0, dt)
    out = Fc.copy()
    if ponded0.any():
        out = np.where(ponded0, ga_after_ponding(F, dt, K, S), out)
    if ponds.any():
        Fp_ = np.maximum(Fp, F)
        out = np.where(ponds, ga_after_ponding(Fp_, dt - dtp, K, S), out)
    return np.clip(out, F, Fc)


class GreenAmptLosses(_Losses):
    """Green-Ampt on the rainfall (ponding-time method) per cell."""
    method = "greenampt"

    def __init__(self, ks, psi, dtheta, valid, lossint, f0=0.0):
        super().__init__(valid, lossint)
        self.K = np.maximum(np.asarray(ks, np.float64), 0.0)
        self.S = np.maximum(np.asarray(psi, np.float64), 0.0) * np.clip(
            np.asarray(dtheta, np.float64), 0.0, 1.0)
        self.F = np.full(self.K.shape, float(f0))

    def plan(self, t0, t1, ts, rate):
        r = rain_depth(ts, rate, t0, t1)
        dt = t1 - t0
        if r <= 0.0 or dt <= 0.0:
            self.factor = np.ones(self.valid.shape)
            return self.factor
        Fe = ga_interval(self.F, r / dt, dt, self.K, self.S)
        self.factor = np.where(self.valid, np.clip(1.0 - (Fe - self.F) / r, 0.0, 1.0), 1.0)
        return self.factor

    def _commit(self, depth):
        self.F += np.where(self.valid, (1.0 - self.factor) * depth, 0.0)

    def _state(self):
        return {"F": self.F.tolist()}

    def restore(self, s):
        self._restore_common(s)
        self.F = np.asarray(s["extra"]["F"], np.float64).reshape(self.valid.shape)


def block_mean(f, valid, r, shape_c):
    """The coarse factor of each r x r block: the mean over its valid fine cells (1 where none),
    so the coarse cell's net rain is the sum its fine cells would get (NIT)."""
    nyc, nxc = shape_c
    nyp, nxp = nyc * r, nxc * r
    fp = np.zeros((nyp, nxp))
    vp = np.zeros((nyp, nxp))
    ny, nx = f.shape
    fp[:ny, :nx] = np.where(valid, f, 0.0)
    vp[:ny, :nx] = valid
    s = fp.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
    n = vp.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
    return np.where(n > 0, s / np.maximum(n, 1.0), 1.0)
