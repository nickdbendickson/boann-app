"""Losses for Boann (11.2.0 rainfall losses; 13.3.0 run-on infiltration, frozen ground, snowmelt
input and soil recovery): the SCS curve number and Green-Ampt methods per cell.

Off unless the deck asks for it (`losses`, `frozen` or a snowmelt word), so a deck without those
words runs exactly as before.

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
  Frozen ground     the three classes of Gray, Toth, Zhao, Pomeroy and Granger (2001), "Estimating
                    areal snowmelt infiltration into frozen soils", Hydrol. Process. 15 3095-3111:
                    restricted (an ice lens: nothing soaks in), limited (soaks in up to a total the
                    user gives, as their limited-class relation estimates), unlimited (everything
                    soaks in). Boann does not compute the limited-class total itself: the deck gives
                    it (frozen_cap).
  Snowmelt          degree-day melt M = ddf (T - Tbase) for T > Tbase (the temperature-index method,
                    e.g. NEH 630 Chapter 11 "Snowmelt"), or a melt-rate series the user supplies,
                    limited per cell by the snow water equivalent on the cell.
  Recovery          the soil does not recover by default. Two user-set rules: SCS: a cell that has
                    had no water for scs_dry_h hours starts a new storm (NEH 630 Ch. 10 applies the
                    curve number per storm); Green-Ampt: the infiltrated depth relaxes back toward
                    ga_f0 with an e-folding time ga_recover_h while the cell is dry. Boann carries no
                    default for either; the times are the modeller's.
  Return flow       off by default: water that soaks in is gone for good, so a long storm or one
                    with more than one burst runs low between the bursts and on the falling limb
                    (Godara, Bruland and Alfredsen 2024, Frontiers in Water 6:1384205, found this
                    in two rain-on-grid models and traced it to the missing return flow, not to
                    the soil's recovery). With return_frac B and return_k_h K each cell puts the
                    share B of what soaks in into a store S and lets it back onto its own surface
                    as a linear reservoir: over an interval dt the store gives S (1 - exp(-dt / K))
                    and keeps the rest; the share 1 - B goes deep and does not come back. This is
                    the textbook linear reservoir (outflow = S / K), solved exactly per interval;
                    it is a lumped stand-in for interflow, not a groundwater model. The store does
                    not change the soil's infiltration state (Green-Ampt F, the SCS storm sums).

How a run uses it. Every `lossint` seconds (default 60) the engine asks plan() for each cell's
share of the coming interval's grid input that reaches the grid as water (the factor). The grid
input is one series the kernels add everywhere: the rain plus the snowmelt rate the snow could give
(the potential melt); a cell whose snow is gone gets only the rain, which its factor says. After
the interval commit() books what fell (the kernels' own depth of that series), so the cumulative
excess follows the method exactly whatever the interval. With `runon` (Green-Ampt) the engine also
asks, at each interval's end, how much of the water standing on each cell soaks in over the
interval (runon_capacity), takes it off the grid and books what it took (book_runon). Run-on
infiltration is only on cells that start the run dry, so a river or a reservoir does not drain into
its bed.

Deck words (.par; [losses] in a TOML case):
  losses scs | greenampt | none   the method (absent: none, unless frozen or snowmelt words are given)
  lossint S                   seconds between factor updates (default 60)
  scs: cn N / cnfile GRID     curve number, one value or an ASCII grid on the DEM's grid (1-100)
       scs_lambda L           initial abstraction ratio (default 0.2, NEH 630 Ch. 10)
       scs_dry_h H            hours without water after which a cell starts a new storm (default: never)
  greenampt: ga_ks K / ga_ksfile GRID          saturated hydraulic conductivity, mm/h
             ga_psi P / ga_psifile GRID        wetting-front suction head, mm
             ga_dtheta D / ga_dthetafile GRID  moisture deficit (effective porosity x (1 - initial
                                               saturation)), 0..1
             ga_f0 F                           infiltrated depth at the start, mm (default 0)
             ga_recover_h T                    e-folding hours of the soil's recovery while dry
                                               (default: no recovery)
             runon                             water standing on a cell soaks in too
  frozen restricted | limited | unlimited      frozen ground (Gray et al. 2001 classes)
  frozen_cap C / frozen_capfile GRID           limited: the total that soaks in while frozen, mm
  frozen_until H              hours from the start at which the ground thaws (default: frozen all run)
  snowmelt FILE               potential melt rate series, mm/h, in the .rain file layout
  snow_tempfile FILE          air temperature series, deg C, in the .rain file layout; with
  snow_ddf D                  degree-day factor, mm/(deg C day), and
  snow_tbase T                base temperature, deg C (default 0)
  swe W / swefile GRID        snow water equivalent on the ground, mm (default: no limit)
  return_frac B / return_fracfile GRID   share of the soaked-in water that comes back, 0..1
                              (default 0: none); needs a rain or snowmelt series
  return_k_h K                the store's time constant, hours (needed with return_frac)
A grid's no-data cells take the single value if one is given, else the no-loss value (CN 100,
Ks 0, frozen_cap 0, swe 0). A curve number outside 1-100, a dtheta outside 0-1 and a negative Ks
or psi on a cell of the DEM stop the run (soil_grid). Grids derived from land cover and soils: losses_prep.py.

Outputs: <resroot>.infil, the cumulative infiltrated depth per cell (m); with snow, <resroot>.swe,
the snow water equivalent left (m). Run stats: rain_gross_m3 (the water that reached the ground:
rain plus melt), melt_m3, loss_m3 (infiltrated, run-on included), runon_m3 (the run-on part);
return_m3 (what came back onto the grid) and soil_store_m3 (still in the store at the end);
rain_m3 stays the water the kernels added to the grid, which the mass check uses.
"""
import math
import os

import numpy as np

from .bc9 import side_values
from .deckio import EngineError, _load, _read_asc, _time_scale, word_off

METHODS = ("scs", "greenampt", "none")
FROZEN = ("restricted", "limited", "unlimited")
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


def _given(par, key):
    return par.get(key) is not None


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


# the soil parameters a grid or a value must keep to: (lowest, highest, the rounding let through, the
# unit). The rounding is a float32 raster's: 100 may read 100.00001
SOIL = {"cn": (1.0, 100.0, 1e-4, ""), "ga_dtheta": (0.0, 1.0, 1e-6, ""),
        "ga_ks": (0.0, math.inf, 1e-4, " mm/h"), "ga_psi": (0.0, math.inf, 1e-4, " mm")}


def soil_grid(par, wd, key, valid, fallback):
    """_grid of a SOIL parameter, refused when a cell the DEM covers holds a value outside its range.
    They used to be clipped to it without a word: a curve number of 0.75 ran as 1 and a dtheta of 30
    as 1, and the soil took in nearly all of the rain."""
    a, from_file = _grid(par, wd, key, np.shape(valid), fallback)
    lo, hi, tol, unit = SOIL[key]
    at = a[np.asarray(valid, bool)]
    bad = ~(np.isfinite(at) & (at >= lo - tol) & (at <= hi + tol))
    if bad.any():
        least, most = float(at[bad].min()), float(at[bad].max())
        slip = ""
        if key == "cn" and 0.0 < least and most < 1.0:
            slip = "Give a curve number of 75 as 75, not 0.75. "
        elif key == "ga_dtheta" and least > 1.0:
            slip = "Give a moisture deficit of 30 per cent as 0.3, not 30. "
        what = "the deck's {} {}".format(key, par.get(key))
        found = ""
        if from_file:
            what = "the {}file {}".format(key, par.get(key + "file"))
            if _given(par, key):
                what += " (its no-data cells take {} {})".format(key, par.get(key))
            found = " on {} of the DEM's {} cells: they hold {:g} to {:g}".format(
                int(bad.sum()), at.size, least, most)
        raise EngineError("{} is outside the valid range, {}{}{}. {}{}".format(
            what, "{:g} to {:g}".format(lo, hi) if hi < math.inf else "{:g} or more".format(lo), unit,
            found, slip, "Correct the grid, or if those cells have no data declare "
            "their value as its NODATA_value" if from_file else "Correct the value"))
    return a


def read_series(path, allow_negative=False):
    """(t s, values) from a file in the .rain layout: line 1 a comment, then '<count> <unit>'
    (seconds / minutes / hours / days or their usual abbreviations, the table read_bdy / bc9.py
    use), then count '<value> <time>' lines. An unknown unit word is refused (Boann audit #43
    follow-up): this reader used to map only 'minutes'/'hours'/'days' and read every other word --
    'min', 'hr', 'h' or a typo -- as seconds silently, so a 'snowmelt' series in 'h' ran 3600x too
    fast and understated the melt a cell had already taken."""
    with open(path) as f:
        lines = [ln.split() for ln in f]
    lines = [p for p in lines[1:] if p]
    if not lines:
        raise ValueError("no '<count> <unit>' line")
    n = int(float(lines[0][0]))
    unit = lines[0][1] if len(lines[0]) > 1 else "seconds"
    scale = _time_scale(os.path.basename(path), unit)
    rows = lines[1:1 + n]
    if len(rows) < n or n < 1:
        raise ValueError("the file has {} of the {} values it announces".format(len(rows), n))
    v = np.array([float(r[0]) for r in rows])
    t = np.array([float(r[1]) for r in rows]) * scale
    if np.any(np.diff(t) < 0.0):
        raise ValueError("the times go backwards")
    if not allow_negative and np.any(v < 0.0):
        raise ValueError("a negative value is refused")
    return t, v


def _series_file(par, wd, key, allow_negative=False):
    v = par.get(key)
    if v is None or v is True:
        if v is True:
            raise EngineError("'{}' needs a file name".format(key))
        return None
    p = os.path.join(wd, str(v))
    if not os.path.isfile(p):
        raise EngineError("the {} file {} does not exist".format(key, v))
    return _load("{} file".format(key), read_series, p, allow_negative)


def degree_day_melt(ts, temp, ddf, tbase):
    """(t, melt m/s): ddf (mm per deg C per day) x (T - tbase) above tbase, for T linear between the
    knots; a knot is added where T crosses tbase, so the melt series is exact in the same layout."""
    ts = np.asarray(ts, np.float64)
    temp = np.asarray(temp, np.float64)
    tt, vv = [float(ts[0])], [float(temp[0])]
    for k in range(1, len(ts)):
        a, b = temp[k - 1] - tbase, temp[k] - tbase
        if a * b < 0.0 and ts[k] > ts[k - 1]:
            tc = ts[k - 1] + (ts[k] - ts[k - 1]) * a / (a - b)
            tt.append(float(tc))
            vv.append(float(tbase))
        tt.append(float(ts[k]))
        vv.append(float(temp[k]))
    tt = np.asarray(tt)
    melt = np.maximum(np.asarray(vv) - tbase, 0.0) * ddf * MM / 86400.0
    return tt, melt


def add_series(a, b):
    """The sum of two series (t, rate), each linear between its knots and held past its ends, on
    the union of their knots (exact: the sum of two such series is linear between those knots). A
    sudden step in either (two or more knots at one time) is one in the sum. Either may be None."""
    if a is None:
        return b
    if b is None:
        return a
    t = np.union1d(np.asarray(a[0], np.float64), np.asarray(b[0], np.float64))
    left, right = (side_values(t, a[0], a[1], r) + side_values(t, b[0], b[1], r)
                   for r in (False, True))
    keep = np.stack([np.ones(t.size, bool), left != right], axis=1)
    return np.repeat(t, 2)[keep.ravel()], np.stack([left, right], axis=1)[keep]


def from_par(par, wd, shape, valid, has_rain=True):
    """The deck's Losses, or None when it asks for none."""
    m = par.get("losses")
    if m is True:
        raise EngineError("'losses' needs a method: scs, greenampt or none")
    m = "none" if m is None else str(m).strip().lower().replace("-", "").replace("_", "")
    if m in ("off", "0"):
        m = "none"
    if m in ("scs", "cn", "curvenumber", "scscn"):
        m = "scs"
    if m not in METHODS:
        raise EngineError("losses must be scs, greenampt or none (got {!r})"
                          .format(par.get("losses")))
    fz = par.get("frozen")
    if fz is True:
        raise EngineError("'frozen' needs a class: restricted, limited or unlimited")
    fz = None if fz is None else str(fz).strip().lower()
    if fz in ("none", "off", "no", "0", "thawed"):
        fz = None
    if fz is not None and fz not in FROZEN:
        raise EngineError("frozen must be restricted, limited or unlimited (got {!r})"
                          .format(par.get("frozen")))
    melt = _series_file(par, wd, "snowmelt")
    temp = _series_file(par, wd, "snow_tempfile", allow_negative=True)
    if melt is not None and temp is not None:
        raise EngineError("give snowmelt (a melt-rate series) or snow_tempfile (degree-day melt), "
                          "not both")
    if temp is not None:
        ddf = _num(par, "snow_ddf", None)
        if ddf is None or not ddf > 0.0:
            raise EngineError("snow_tempfile needs snow_ddf, the degree-day factor in mm per deg C "
                              "per day (positive)")
        melt = degree_day_melt(temp[0], temp[1], ddf, _num(par, "snow_tbase", 0.0))
    elif melt is not None:
        melt = (np.asarray(melt[0], np.float64), np.asarray(melt[1], np.float64) * MM_PER_H)
    elif any(_given(par, k) for k in ("snow_ddf", "snow_tbase", "swe", "swefile")):
        raise EngineError("the snow words need snowmelt (a melt-rate series) or snow_tempfile")
    runon = _given(par, "runon") and not word_off(par.get("runon"))
    if m == "none" and fz is None and melt is None:
        if runon:
            raise EngineError("'runon' needs losses greenampt")
        if any(_given(par, k) for k in ("return_frac", "return_fracfile", "return_k_h")):
            raise EngineError("return flow needs a losses method (scs or greenampt) or frozen "
                              "ground: only water that soaks in can come back")
        return None
    if runon and m != "greenampt":
        raise EngineError("'runon' (water standing on a cell soaks in) needs losses greenampt: the "
                          "curve number is a storm-rainfall relation, not an infiltration rate")
    lossint = _num(par, "lossint", LOSSINT_DEFAULT)
    if not lossint > 0.0:
        raise EngineError("lossint must be positive")
    lo = Losses(valid, lossint, m)
    if m == "scs":
        if not (_given(par, "cn") or _given(par, "cnfile")):
            raise EngineError("losses scs needs cn or cnfile")
        cn = soil_grid(par, wd, "cn", valid, 100.0)
        lam = _num(par, "scs_lambda", SCS_LAMBDA_DEFAULT)
        if not 0.0 <= lam <= 1.0:
            raise EngineError("scs_lambda must be in [0, 1]")
        lo.set_scs(cn, lam)
        dry = _num(par, "scs_dry_h", None)
        if dry is not None:
            if not dry > 0.0:
                raise EngineError("scs_dry_h must be positive")
            lo.scs_dry = dry * 3600.0
    elif m == "greenampt":
        for k in ("ga_ks", "ga_psi", "ga_dtheta"):
            if not (_given(par, k) or _given(par, k + "file")):
                raise EngineError("losses greenampt needs {0} or {0}file".format(k))
        ks = soil_grid(par, wd, "ga_ks", valid, 0.0)
        psi = soil_grid(par, wd, "ga_psi", valid, 0.0)
        dth = soil_grid(par, wd, "ga_dtheta", valid, 0.0)
        f0 = _num(par, "ga_f0", 0.0)
        if f0 < 0.0:
            raise EngineError("ga_f0 must not be negative")
        lo.set_greenampt(ks * MM_PER_H, psi * MM, dth, f0 * MM)
        rec = _num(par, "ga_recover_h", None)
        if rec is not None:
            if not rec > 0.0:
                raise EngineError("ga_recover_h must be positive")
            lo.ga_recover = rec * 3600.0
        lo.runon = runon
    if fz is not None:
        cap = None
        if fz == "limited":
            if not (_given(par, "frozen_cap") or _given(par, "frozen_capfile")):
                raise EngineError("frozen limited needs frozen_cap or frozen_capfile (mm)")
            cap, _ = _grid(par, wd, "frozen_cap", shape, 0.0)
            if np.any(cap < 0.0):
                raise EngineError("frozen_cap must not be negative")
            cap = cap * MM
        until = _num(par, "frozen_until", None)
        if until is not None and until < 0.0:
            raise EngineError("frozen_until must not be negative")
        lo.set_frozen(fz, cap, math.inf if until is None else until * 3600.0)
    if melt is not None:
        swe = None
        if _given(par, "swe") or _given(par, "swefile"):
            swe, _ = _grid(par, wd, "swe", shape, 0.0)
            if np.any(swe < 0.0):
                raise EngineError("swe must not be negative")
            swe = swe * MM
        lo.set_snow(melt, swe)
    if _given(par, "return_frac") or _given(par, "return_fracfile"):
        frac, _ = _grid(par, wd, "return_frac", shape, 0.0)
        if np.any(frac < 0.0) or np.any(frac > 1.0):
            raise EngineError("return_frac must be in [0, 1]")
        k = _num(par, "return_k_h", None)
        if k is None or not k > 0.0:
            raise EngineError("return_frac needs return_k_h, the store's time constant in hours "
                              "(positive)")
        if np.any(frac[np.asarray(valid, bool)] > 0.0):
            lo.set_return(frac, k * 3600.0)
    elif _given(par, "return_k_h"):
        raise EngineError("return_k_h needs return_frac (the share of the soaked-in water that "
                          "comes back)")
    return lo


def rain_depth(ts, rate, t0, t1):
    """Depth (m) of a rain series (times s, rate m/s, linear between the times, held past the
    ends) over [t0, t1]: the trapezoid sum over the knots inside, each piece between its own
    end values where the series steps."""
    if t1 <= t0:
        return 0.0
    ts = np.asarray(ts, np.float64)
    rate = np.asarray(rate, np.float64)
    inner = ts[(ts > t0) & (ts < t1)]
    tt = np.concatenate([[t0], inner, [t1]])
    before, after = (np.maximum(side_values(tt, ts, rate, r), 0.0) for r in (False, True))
    return float(np.sum(0.5 * (before[1:] + after[:-1]) * np.diff(tt)))


def scs_q(P, Ia, S):
    """Cumulative direct runoff (m) for cumulative rain P (m), NEH 630 Eq. 10-11."""
    pe = np.maximum(P - Ia, 0.0)
    den = pe + S
    return np.where(den > 0.0, pe * pe / np.where(den > 0.0, den, 1.0), P)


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
    """Cumulative infiltration (m) at the end of an interval of dt seconds of water supplied at
    intensity i (m/s, one value or per cell) from F, by the ponding-time method (Chow et al. 1988
    sec. 4.4). Never more than the water supplied."""
    F = np.asarray(F, np.float64)
    i = np.broadcast_to(np.asarray(i, np.float64), F.shape)
    some = i > 0.0
    if not some.any() or dt <= 0.0:
        return F.copy()
    isafe = np.where(some, i, 1.0)
    Fc = F + np.where(some, i, 0.0) * dt                   # all the water soaks in
    with np.errstate(divide="ignore", invalid="ignore"):
        cap0 = np.where(F > 0.0, K * (1.0 + S / np.where(F > 0.0, F, 1.0)),
                        np.where(S > 0.0, np.inf, K))
        cap1 = K * (1.0 + S / np.where(Fc > 0.0, Fc, 1.0))
        ponded0 = some & (i > cap0)                        # ponded from the start
        ponds = some & ~ponded0 & (i > cap1)               # ponds within the interval
        Fp = np.where(i > K, K * S / np.where(i > K, i - K, 1.0), Fc)
        dtp = np.clip((Fp - F) / isafe, 0.0, dt)
    out = Fc.copy()
    if ponded0.any():
        out = np.where(ponded0, ga_after_ponding(F, dt, K, S), out)
    if ponds.any():
        Fp_ = np.maximum(Fp, F)
        out = np.where(ponds, ga_after_ponding(Fp_, dt - dtp, K, S), out)
    return np.clip(out, F, Fc)


_STATE_GRIDS = ("lost", "factor", "w", "wm", "P", "E", "F", "Ffz", "dry", "swe", "runon_lost",
                "runon_seen_ga", "runon_seen_fz", "F_start", "store", "ret_cum",
                "lost_seen", "owed")


class Losses:
    """The losses of one run, per cell (see the module notes)."""

    def __init__(self, valid, lossint, method="none"):
        self.valid = np.asarray(valid, bool)
        shp = self.valid.shape
        self.lossint = float(lossint)
        self.method = method
        self.runon = False
        self.runon_mask = None
        self.scs_dry = None
        self.ga_recover = None
        self.frozen = None
        self.frozen_cap = None
        self.thaw = math.inf
        self.melt = None
        self.rain = None
        self.p_cum = 0.0                       # gross series depth so far (m, every cell)
        self.lost = np.zeros(shp)              # infiltrated depth so far per cell (m)
        self.factor = np.ones(shp)             # share of the series that reaches the grid
        self.w = np.ones(shp)                  # share of the series that reaches the ground
        self.wm = np.zeros(shp)                # the melt part of w
        self.P = np.zeros(shp)                 # SCS: this storm's water so far (m)
        self.E = np.zeros(shp)                 # SCS: this storm's excess so far (m)
        self.F = np.zeros(shp)                 # Green-Ampt: infiltrated depth (m)
        self.Ffz = np.zeros(shp)               # infiltrated while frozen (m)
        self.dry = np.zeros(shp)               # seconds since the cell last had water
        self.swe = np.full(shp, np.inf)        # snow water equivalent left (m)
        self.swe0 = self.swe                   # the deck's own grid, never spent (14.14.1)
        self.runon_lost = np.zeros(shp)        # the run-on part of lost (m)
        # water (m, summed over the intervals) that run-on has offered each cell under each room
        # rule: Green-Ampt's (Ks, psi x dtheta) or frozen ground's own cap. A cell offered water
        # but given no room is the case runon_subgrid most needs to see, so these count what was
        # offered, not what soaked (14.14.1).
        self.runon_seen_ga = np.zeros(shp)
        self.runon_seen_fz = np.zeros(shp)
        self.F_start = np.zeros(shp)           # F at the interval's start
        self.f0 = 0.0
        self.t0 = 0.0
        self.t1 = 0.0
        self.melt_cum = np.zeros(shp)          # melt that reached the ground (m)
        self.ret_frac = None                   # return flow: share that comes back (None: off)
        self.ret_k = math.inf                  # its time constant (s)
        self.store = np.zeros(shp)             # water waiting to come back (m)
        self.ret_cum = np.zeros(shp)           # water that came back (m)
        self.lost_seen = np.zeros(shp)         # lost when the store last took its share
        self.owed = np.zeros(shp)              # water the store gave that has yet to land (m)
        self.sumw = float(self.valid.sum())
        self.sumf = float(self.valid.sum())

    # -- set up ------------------------------------------------------------------------------
    def set_scs(self, cn, lam):
        cn = np.clip(np.asarray(cn, np.float64), 1.0, 100.0)
        self.cn = cn
        self.S = (1000.0 / cn - 10.0) * 0.0254             # m (NEH 630 Eq. 10-12, inches -> m)
        self.Ia = lam * self.S
        self.lam = lam

    def set_greenampt(self, ks, psi, dtheta, f0=0.0):
        self.K = np.maximum(np.asarray(ks, np.float64), 0.0)
        self.S = np.maximum(np.asarray(psi, np.float64), 0.0) * np.clip(
            np.asarray(dtheta, np.float64), 0.0, 1.0)
        self.f0 = float(f0)
        self.F = np.full(self.K.shape, self.f0)
        self.F_start = self.F.copy()

    def set_frozen(self, cls, cap, thaw):
        self.frozen = cls
        self.frozen_cap = cap
        self.thaw = float(thaw)

    def set_snow(self, melt, swe):
        self.melt = melt
        if swe is not None:
            self.swe = np.where(self.valid, swe, 0.0)
            self.swe0 = self.swe.copy()        # runon_subgrid compares the deck's snow, not what
                                               # is left of it (commit spends self.swe)

    def set_return(self, frac, k):
        self.ret_frac = np.where(self.valid, np.clip(np.asarray(frac, np.float64), 0.0, 1.0), 0.0)
        self.ret_k = float(k)

    @property
    def returns(self):
        return self.ret_frac is not None

    def set_runon_cells(self, h0):
        """Run-on infiltration only on the cells dry at the start (h0 on the loss grid)."""
        self.runon_mask = self.valid & (np.asarray(h0, np.float64) <= 0.0)

    def grid_series(self, rain):
        """The series the kernels add on every cell: the rain (t, m/s) or None, plus the potential
        melt. Keeps it for plan()."""
        self.rain = rain
        return add_series(rain, self.melt)

    # -- the intervals -----------------------------------------------------------------------
    def times(self, sim_time):
        """The factor-update times in (0, sim_time]."""
        n = int(math.floor(sim_time / self.lossint + 1e-9))
        t = list(np.arange(1, n + 1, dtype=np.float64) * self.lossint)
        if 0.0 < self.thaw < sim_time:
            t.append(self.thaw)
        return np.unique(np.asarray(t, np.float64))

    def next_time(self, t):
        """The first factor-update time after t (the thaw is one)."""
        # t a rounding of the clock before one is that one, or the next interval had no length, and
        # its shares (all of the rain) held for the whole of the one after
        k = math.floor((t + 1e-9 * max(1.0, t)) / self.lossint + 1e-9) + 1
        nt = k * self.lossint
        if t + 1e-9 * max(1.0, t) < self.thaw < nt:
            nt = self.thaw
        return nt

    def frozen_now(self, t):
        if self.frozen is None:
            return False
        return math.isinf(self.thaw) or t < self.thaw - 1e-9 * max(1.0, self.thaw)

    def plan(self, t0, t1, ts=None, rate=None):
        """Each cell's factor for [t0, t1]. (ts, rate) is the rain when grid_series was not used
        (11.2.0 callers)."""
        if ts is not None and self.rain is None:
            self.rain = (np.asarray(ts, np.float64), np.asarray(rate, np.float64))
        self.t0, self.t1 = float(t0), float(t1)
        if self.method == "greenampt":
            self.F_start = self.F.copy()
        dt = t1 - t0
        r = rain_depth(self.rain[0], self.rain[1], t0, t1) if self.rain is not None else 0.0
        mp = rain_depth(self.melt[0], self.melt[1], t0, t1) if self.melt is not None else 0.0
        G = r + mp
        v = self.valid
        if G <= 0.0 or dt <= 0.0:
            self.factor = np.ones(v.shape)
            self.w = np.where(v, 0.0, 1.0)
            self.wm = np.zeros(v.shape)
            self.sumf = float(v.sum())
            self.sumw = 0.0
            return self.factor
        mc = np.minimum(mp, self.swe) if self.melt is not None else np.zeros(v.shape)
        inp = r + mc                                        # water reaching each cell's ground
        self.w = np.where(v, inp / G, 1.0)
        self.wm = np.where(v, mc / G, 0.0)
        # (the 11.2.0 expressions where there is no snow, so its results do not move)
        if self.method == "scs" and not self.frozen_now(t0):
            want = scs_q(self.P + inp, self.Ia, self.S) - self.E
            f = np.clip(want, 0.0, inp) / G
        else:
            if self.frozen_now(t0):
                if self.frozen == "restricted":
                    infl = np.zeros(v.shape)
                elif self.frozen == "limited":
                    infl = np.minimum(inp, np.maximum(self.frozen_cap - self.Ffz, 0.0))
                else:
                    infl = inp
            elif self.method == "greenampt":
                Fe = ga_interval(self.F, inp / dt, dt, self.K, self.S)
                infl = Fe - self.F
            else:
                infl = np.zeros(v.shape)
            f = self.w - infl / G
        self.factor = np.where(v, np.clip(f, 0.0, self.w), 1.0)
        self.sumw = float(self.w[v].sum())
        self.sumf = float(self.factor[v].sum())
        return self.factor

    def commit(self, depth):
        """The interval's series depth `depth` (m) fell with the planned factors: book it.
        Returns (ground, net, melt) in m x cells (sums over the valid cells)."""
        if depth <= 0.0:
            return 0.0, 0.0, 0.0
        v = self.valid
        inp = np.where(v, self.w * depth, 0.0)
        net = np.where(v, self.factor * depth, 0.0)
        mel = np.where(v, self.wm * depth, 0.0)
        inf = np.where(v, np.maximum(self.w - self.factor, 0.0) * depth, 0.0)
        self.swe = np.maximum(self.swe - mel, 0.0)
        self.melt_cum += mel
        if self.frozen_now(self.t0):
            # frozen: the frozen rule took it; the method starts after the thaw where it was
            # before the frost (the curve number: a new storm)
            self.Ffz += inf
        else:
            self.P += inp
            self.E += net
            if self.method == "greenampt":
                self.F += inf
        self.lost += inf
        self.p_cum += depth
        return float(inp.sum()), float(net.sum()), float(mel.sum())

    def runon_capacity(self, h):
        """Depth (m) per cell that the water standing on it (h, m, on the loss grid) can soak in
        over the interval [t0, t1] just ended, besides what the interval's rain and melt did."""
        if not self.runon:
            return None
        dt = self.t1 - self.t0
        if dt <= 0.0:
            return None
        h = np.where(self.runon_mask, np.maximum(np.asarray(h, np.float64), 0.0), 0.0)
        if not np.any(h > 0.0):
            return None
        if self.frozen_now(self.t0):
            if self.frozen == "restricted":
                return None
            if self.frozen == "limited":
                cap = np.maximum(self.frozen_cap - self.Ffz, 0.0)
                # frozen ground caps the soak by frozen_cap and reads neither K nor S, so that is
                # the field runon_subgrid must compare over this interval: record per cell that
                # run-on met the frozen rule here (runon_seen_fz), Boann 14.14.1
                self.runon_seen_fz += h
                return np.minimum(h, cap)
        pot = ga_after_ponding(self.F_start, dt, self.K, self.S)
        room = np.maximum(pot - self.F, 0.0)
        self.runon_seen_ga += h          # per cell: run-on met the Green-Ampt rule here (14.14.1)
        return np.minimum(h, room)

    def runon_subgrid(self, group, ngroups):
        """For an engine that holds ONE water level over a group of loss cells (a quadtree leaf):
        of the groups that actually soaked run-on, how many did so over more than one kind of
        ground. Returns None when run-on is off. Call it after the run, once book_runon has
        recorded what each cell took.

        Pouring a group's water into its low cells, as such an engine must, soaks a different
        amount than spreading it over the cells at their own depths. Where every cell of a group
        takes run-on and they share one remaining capacity `room`, min(depth, room) is concave in
        depth, so pouring can only soak LESS than spreading: the closure understates infiltration
        and leaves more water on the grid than the uniform grid would -- the safe direction.

        Where the group's `room` is not one number that argument does not hold. The pour puts the
        group's water on its lowest cells, which may be exactly the cells that drink fastest, and
        the group can then soak MORE than the uniform grid: peak depths come out LOWER than a
        uniform-grid run of the same deck (Boann 14.14.1 -- measured at 1.11x the run-on and
        -0.012 m of peak depth on a valley with a ga_ksfile). `room` is not one number when:

          * only some of the group's cells take run-on (they started dry), so the rest hold
            poured water they cannot soak -- room is positive on some cells and zero on others;
          * the ground the deck gives them differs. Which fields set `room` depends on when a
            cell was offered water, not on the run: Green-Ampt reads Ks and psi x dtheta, frozen
            ground under `frozen limited` caps the soak by frozen_cap and reads neither, and a
            run with `frozen_until` does both, so runon_seen_ga and runon_seen_fz record per cell
            which rule it actually met and each field is compared only over the cells it governed.
            A snow grid (swefile) is compared under either rule: it sets how much of the water a
            cell's ground has already taken, hence its room.

        The comparison is over the cells run-on OFFERED water to, not the cells that soaked: a
        cell offered water and given no room is the clearest case of a leaf whose room is not one
        number, and it soaks nothing by definition.

        Only groups where run-on really soaked are counted (self.runon_lost): a leaf whose cells
        could have soaked but never saw water cannot soak too much, and on a wide DEM under a
        soils grid most leaves are of that kind -- counting them would bury the ones that matter.

        What this deliberately does NOT compare is the infiltrated depth each cell has built up
        (F, or Ffz on frozen ground), which also enters `room` and does drift apart inside a group
        -- run-on itself makes it drift, since book_runon adds each cell's own take. That drift is
        safe to leave out: `room` falls as a cell's F rises, so a cell that has soaked more has
        less capacity left and soaks less next interval. The feedback is negative and self-
        limiting, the conservative direction, whereas ground the deck itself varies can push the
        pour the dangerous way. So uniform ground is necessary for the conservative direction, not
        sufficient, and this count is the deck's part of that question.
        """
        if not self.runon:
            return None
        g = np.asarray(group, np.int64)
        inside = g >= 0
        n = int(ngroups)
        if n <= 0 or not inside.any():
            return None
        gi = g[inside]
        if gi.max() >= n:                    # a group index past ngroups would mis-size the
            return None                      # bincounts below; the mesh does not produce one
        size = np.bincount(gi, minlength=n)
        mask = (self.runon_mask if self.runon_mask is not None
                else np.ones(self.valid.shape, bool))
        soaks = np.asarray(mask, bool)[inside]
        n_soak = np.bincount(gi[soaks], minlength=n)
        lost = np.asarray(self.runon_lost, np.float64)[inside]
        took = np.bincount(gi, weights=lost, minlength=n)
        # Which room each cell actually soaked under, cell by cell rather than once for the run:
        # frozen ground reads frozen_cap and neither Ks nor psi x dtheta, so on a run that thawed
        # part-way a leaf that only ponded afterwards never saw frozen_cap and must not be judged
        # on it (and the other way round).
        ga = np.asarray(self.runon_seen_ga, np.float64)[inside] > 0.0
        fz = np.asarray(self.runon_seen_fz, np.float64)[inside] > 0.0
        pairs = [(self.K, ga), (self.S, ga)]
        if self.frozen_cap is not None:
            pairs.append((self.frozen_cap, fz))
        if self.melt is not None:
            # Snow is a deck grid (swefile) that changes how much of the interval's water each
            # cell's ground already took, and so its room, under either room rule.
            pairs.append((getattr(self, "swe0", self.swe), ga | fz))
        varies = np.zeros(n, bool)
        for f, who in pairs:
            if not who.any():
                continue
            idx = gi[who]
            fv = np.asarray(f, np.float64)[inside][who]
            flo = np.full(n, np.inf)
            fhi = np.full(n, -np.inf)
            np.minimum.at(flo, idx, fv)
            np.maximum.at(fhi, idx, fv)
            seen = np.bincount(idx, minlength=n) > 0
            # a group no cell of which soaked under this rule keeps flo = +inf, fhi = -inf and is
            # not compared; an infinite bound on a real one (unlimited snow beside a finite depth)
            # is a spread, and inf on both (no swefile) subtracts to nan, which compares False
            with np.errstate(invalid="ignore"):
                span = np.where(seen, fhi - flo, 0.0)
                varies |= span > 1e-12 * np.maximum(np.maximum(np.abs(flo), np.abs(fhi)), 1.0)
        varies |= n_soak < size              # some cells of the group cannot soak what is poured
        takes = (size > 1) & (n_soak > 0) & (took > 0.0)   # a one-cell group is the uniform grid;
        varies &= takes                                    # one that soaked nothing cannot soak
        return {"coarse_groups": int(takes.sum()), "varying_groups": int(varies.sum()),   # too much
                "cells_in_varying_groups": int(size[varies].sum())}

    def book_runon(self, took):
        """The engine took `took` (m per cell) off the grid: it soaked in."""
        took = np.where(self.valid, np.maximum(np.asarray(took, np.float64), 0.0), 0.0)
        if self.frozen_now(self.t0):
            self.Ffz += took
        else:
            self.F += took
        self.lost += took
        self.runon_lost += took
        return float(took.sum())

    def release(self):
        """Return flow over the interval [t0, t1] just ended (call after any run-on, before
        end_interval): the store takes its share of what soaked in since the last call and gives
        back S (1 - exp(-dt / K)). Returns the depth (m per cell) to put on the grid, or None: with
        it goes what the grid did not take before. A float32 cell under deep water rounds the
        few micrometres of one interval away, or up, the same way each time, and up to 14.19.1 that
        water was lost and booked nowhere (15.0.0)."""
        if self.ret_frac is None:
            return None
        dt = self.t1 - self.t0
        if dt <= 0.0:
            return None
        new = np.maximum(self.lost - self.lost_seen, 0.0)
        self.lost_seen = self.lost.copy()
        self.store = self.store + self.ret_frac * new
        out = self.store * (1.0 - math.exp(-dt / self.ret_k))
        self.store = self.store - out
        self.owed = self.owed + out
        return self.owed.copy() if np.any(self.owed > 0.0) else None

    def book_return(self, added):
        """The engine put `added` (m per cell) on the grid: it came back; the rest is still owed."""
        added = np.where(self.valid, np.maximum(np.asarray(added, np.float64), 0.0), 0.0)
        self.ret_cum += added
        rest = self.owed - added               # under 1e-12 m it is float64's own rounding: let it go
        self.owed = np.where(np.abs(rest) > 1e-12, rest, 0.0)
        return float(added.sum())

    def stored(self):
        """Water (m per cell) that has not come back yet."""
        return self.store + self.owed

    def ran_to(self, t):
        """The interval's last solver step ended at t, past its planned end (FV1, FV2, fv2h and
        the quadtree FV1 run the first step past it): run-on, return flow and recovery get the time
        that really passed. The next interval starts at t, so up to 16.2.0 the time between was
        nobody's: 2 to 5 % of the run at the default lossint, more where a step is near it."""
        if self.t1 > self.t0 and t > self.t1:
            self.t1 = float(t)

    def end_interval(self, h=None):
        """After the interval [t0, t1] and any run-on: the dry cells' soil recovers."""
        dt = self.t1 - self.t0
        if dt <= 0.0:
            return
        had = self.w * (self.t1 > self.t0) > 0.0
        if h is not None:
            had = had | (np.asarray(h, np.float64) > 0.0)
        self.dry = np.where(had, 0.0, self.dry + dt)
        if self.method == "scs" and self.scs_dry is not None:
            new = self.dry >= self.scs_dry
            if new.any():
                self.P = np.where(new, 0.0, self.P)
                self.E = np.where(new, 0.0, self.E)
        if self.method == "greenampt" and self.ga_recover is not None:
            k = math.exp(-dt / self.ga_recover)
            self.F = np.where(had, self.F, self.f0 + (self.F - self.f0) * k)
        self.t0 = self.t1                     # closed: a second call does nothing

    # -- restart and output ------------------------------------------------------------------
    def state(self):
        s = {k: getattr(self, k).tolist() for k in _STATE_GRIDS}
        s.update(p_cum=self.p_cum, t0=self.t0, t1=self.t1, sumw=self.sumw, sumf=self.sumf,
                 melt_cum=self.melt_cum.tolist())
        return s

    def restore(self, s):
        shp = self.valid.shape
        for k in _STATE_GRIDS + ("melt_cum",):
            if k in s:
                setattr(self, k, np.asarray(s[k], np.float64).reshape(shp))
        for k in ("p_cum", "t0", "t1", "sumw", "sumf"):
            if k in s:
                setattr(self, k, float(s[k]))

    def summary(self):
        lost = self.lost[self.valid]
        out = {"method": self.method, "lossint_s": self.lossint,
               "rain_gross_depth_m": self.p_cum,
               "mean_lost_depth_m": float(lost.mean()) if lost.size else 0.0,
               "max_lost_depth_m": float(lost.max()) if lost.size else 0.0}
        if self.runon:
            out["runon"] = True
            out["mean_runon_depth_m"] = float(self.runon_lost[self.valid].mean()) \
                if lost.size else 0.0
        if self.frozen is not None:
            out["frozen"] = self.frozen
            out["thaw_s"] = None if math.isinf(self.thaw) else self.thaw
        if self.melt is not None:
            out["snow"] = True
            out["mean_melt_depth_m"] = float(self.melt_cum[self.valid].mean()) \
                if lost.size else 0.0
        if self.scs_dry is not None:
            out["scs_dry_s"] = self.scs_dry
        if self.ga_recover is not None:
            out["ga_recover_s"] = self.ga_recover
        if self.ret_frac is not None:
            v = self.valid
            out["return_k_s"] = self.ret_k
            out["mean_return_frac"] = float(self.ret_frac[v].mean()) if lost.size else 0.0
            out["mean_return_depth_m"] = float(self.ret_cum[v].mean()) if lost.size else 0.0
            out["mean_store_left_m"] = float(self.stored()[v].mean()) if lost.size else 0.0
        return out

    def wants_depth(self):
        """end_interval needs the depths: with run-on, a cell under water does not recover
        (without it, standing water does not soak in, so only the cell's rain and melt count)."""
        return self.runon and (self.scs_dry is not None or self.ga_recover is not None)

    def has_swe(self):
        return self.melt is not None and np.isfinite(self.swe[self.valid]).all()

    # -- 11.2.0 names --------------------------------------------------------------------------
    def q_of(self, P):
        return scs_q(P, self.Ia, self.S)

    @property
    def excess(self):
        return self.E


def ScsLosses(cn, valid, lam, lossint):
    """The 11.2.0 constructor: SCS curve number on the rain."""
    lo = Losses(valid, lossint, "scs")
    lo.set_scs(cn, lam)
    return lo


def GreenAmptLosses(ks, psi, dtheta, valid, lossint, f0=0.0):
    """The 11.2.0 constructor: Green-Ampt on the rain."""
    lo = Losses(valid, lossint, "greenampt")
    lo.set_greenampt(ks, psi, dtheta, f0)
    return lo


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


def block_sum(f, r, shape_c):
    """The sum of each r x r block of a fine grid (zero padding past the deck's edge)."""
    nyc, nxc = shape_c
    fp = np.zeros((nyc * r, nxc * r))
    ny, nx = f.shape
    fp[:ny, :nx] = f
    return fp.reshape(nyc, r, nxc, r).sum(axis=(1, 3))
