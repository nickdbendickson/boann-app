"""Start an in-terrain breach when the water stands high enough for long enough (Boann 14.13.0).

Optional keys in a breach file (`breachfile`, version 1), read by every engine that cuts the
notch (FV1 / FV2 / DG2 through fvdeck.TerrainBreach, ACC and the quadtree solvers through
bc9.Breach):

  trigger_level_m     water surface (m, the DEM's datum) that starts the breach
  trigger_duration_s  how long it must stay at or above that level first (s, default 0)

Without trigger_level_m nothing changes: the breach starts at start_s as before. With it,
start_s is the earliest time the breach may start, and the water level is checked at
start_s, start_s + update_s, start_s + 2 update_s, ... (the bed-update grid the run already
lands on). The level checked is the highest water surface (depth + bed) at the breach cells and
their four neighbours, so it sees the pool standing against the embankment before it overtops,
and trigger_level_m at the crest means "fail once overtopped". The breach starts at the first
check where the level has been at or above trigger_level_m at every check since one
that is trigger_duration_s or more earlier; it then forms exactly as a fixed start_s breach
would from that time. A breach whose level never gets there is never cut, and the run record
says so (triggered_at_s null).

Once rain or snowmelt falls on the grid every cell is wet, and until 14.16.1 the film on a dry
crest, or on a higher abutment beside it, met the trigger with the pool well below. From then on
only standing water counts (Watch): neighbouring cells with FILM_M or more of water, the surface of
each above the bed of the other, make a body of water, and a body is standing water where it is
DEEP_M deep or covers WIDE_M2. Its level is read where it reaches the breach cells or their
neighbours, whatever their bed. A sheet of SHEET_M or more counts too when it joins a body that
covers WIDE_M2 or is POOL_M deep, at a level no higher than that water's, so shallow overtopping of
a wide crest is seen. What is not told from the river: rain ponded DEEP_M deep in a hollow at the
breach, a pond that wide or POOL_M deep near it that drains onto it, and rain ponded on its land
side (for a trigger below the crest). Seen late or never: a sheet under SHEET_M, a shallow pool
under WIDE_M2 (or WIDE_CELLS), and a flood under DEEP_M (POOL_M where no breach cell touches it)
that runs down steps higher than it is deep. Before rain or melt falls every wet cell at the
breach counts, as without it.

After Shustikova (2020, PhD thesis, University of Bologna, ch. 4): a levee breach triggered by
a threshold level held for a set duration. Unlike there, the notch still grows over
formation_s (a zero formation_s is her instantaneous drop), and its outflow comes from the 2-D
solver on the lowered bed, not from a weir formula. The duration is resolved to update_s.
"""
import math

import numpy as np


class TriggerError(ValueError):
    pass


def watch_cells(rows, cols, valid):
    """rows, cols (int64) of the breach cells and their four neighbours on valid cells, each
    once, in raster order: the cells whose water level a trigger reads."""
    valid = np.asarray(valid, bool)
    ny, nx = valid.shape
    r = np.asarray(rows, np.int64)
    c = np.asarray(cols, np.int64)
    rr = np.concatenate([r, r - 1, r + 1, r, r])
    cc = np.concatenate([c, c, c, c - 1, c + 1])
    ok = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
    rr, cc = rr[ok], cc[ok]
    keep = valid[rr, cc]
    flat = np.unique(rr[keep] * nx + cc[keep])
    return flat // nx, flat % nx


FILM_M = 0.05           # m, a rain film or trickle is thinner
DEEP_M = 0.3            # m, a body of water this deep is no puddle, however small
WIDE_M2, WIDE_CELLS = 1000.0, 5     # nor is one that covers this (the larger)
POOL_M = 1.0            # m, one this deep, or that wide, is followed over the sheet it runs onto
SHEET_M = 0.01          # m, rain alone runs thinner than this over a crest
NEAR_M, NEAR_CELLS = 200.0, 5   # how far from the breach cells a body is followed (the larger)


def falls_from(series):
    """The time (s) rain or melt starts to fall: (t, rate) knots, linear between; inf for never."""
    if series is None:
        return math.inf
    t, v = (np.asarray(a, np.float64) for a in series)
    k = np.nonzero(v > 0)[0]
    return math.inf if not k.size else -math.inf if k[0] == 0 else float(t[k[0] - 1])


class Watch:
    """The water level at the breach. rows, cols: the valid cells whose depth and bed surface()
    wants: the breach cells and their neighbours and, with rain or melt (falling from time rain
    on, falls_from), the ground near them."""

    def __init__(self, rows, cols, valid, dx, rain=math.inf):
        valid = np.asarray(valid, bool)
        ny, nx = valid.shape
        self.rows, self.cols = watch_cells(rows, cols, valid)
        self.at = slice(None)                   # the cells whose level is read
        self.rain = float(rain)
        if self.rain == math.inf:
            return
        n = max(NEAR_CELLS, int(math.ceil(NEAR_M / float(dx))))
        near = np.zeros((ny, nx), bool)
        for r, c in zip(np.asarray(rows, np.int64), np.asarray(cols, np.int64)):
            near[max(0, r - n):r + n + 1, max(0, c - n):c + n + 1] = True
        r, c = np.nonzero(near & valid)
        num = np.full((ny + 2, nx + 2), r.size, np.int64)       # r.size: no cell there
        num[r + 1, c + 1] = np.arange(r.size)
        self.next_to = np.stack([num[r, c + 1], num[r + 2, c + 1],
                                 num[r + 1, c], num[r + 1, c + 2]])
        self.at = num[self.rows + 1, self.cols + 1]
        self.wide = max(WIDE_CELLS, int(math.ceil(WIDE_M2 / float(dx) ** 2)))
        self.rows, self.cols = r, c

    def _bodies(self, h, z):
        """(standing, large): True on the cells of standing water, and of the bodies of it that
        cover WIDE_M2 or are POOL_M deep."""
        n = h.size
        cell = np.nonzero(h >= FILM_M)[0]
        tag = np.full(n + 1, n, np.int64)
        tag[cell] = cell
        near = self.next_to[:, cell]
        hh, zz = np.append(h, 0.0), np.append(z, np.inf)
        eta = hh + zz
        joined = (hh[near] >= FILM_M) & (eta[near] > zz[cell]) & (eta[cell] > zz[near])
        near = np.where(joined, near, cell)
        while cell.size:                        # number the bodies by their lowest cell
            least = np.minimum(tag[near].min(axis=0), tag[cell])
            new = tag.copy()
            np.minimum.at(new, tag[cell], least)
            while True:
                hop = new[new]
                if np.array_equal(hop, new):
                    break
                new = hop
            if np.array_equal(new, tag):
                break
            tag = new
        deepest = np.zeros(n + 1)
        np.maximum.at(deepest, tag, hh)
        large = (np.bincount(tag, minlength=n + 1) >= self.wide) | (deepest >= POOL_M)
        standing = large | (deepest >= DEEP_M)
        large[n] = standing[n] = False          # the cells of no body
        return standing[tag[:-1]], large[tag[:-1]]

    def surface(self, h, z, t=math.inf):
        """Highest water surface at the breach at time t, once rain or melt falls only of standing
        water and what runs from it; -inf for none."""
        h, z = np.asarray(h, np.float64), np.asarray(z, np.float64)
        if t <= self.rain:
            return surface(h[self.at], z[self.at])
        eta = np.where(h > 0, z + h, -np.inf)
        standing, large = self._bodies(h, z)
        head = np.append(np.where(standing, eta, -np.inf), -np.inf)
        # the large bodies' water over the sheet it stands above, its head never rising
        took = np.nonzero(large)[0]
        run = np.append(np.where(large, eta, -np.inf), -np.inf)
        while took.size:
            cell = np.unique(self.next_to[:, took])
            cell = cell[cell < h.size]
            cell = cell[h[cell] >= SHEET_M]
            up = run[self.next_to[:, cell]].max(axis=0)
            new = np.where(up > z[cell], np.minimum(up, eta[cell]), -np.inf)
            more = new > run[cell]
            took = cell[more]
            run[took] = new[more]
        return float(np.maximum(head, run)[self.at].max()) if self.at.size else -math.inf


def surface(h, z):
    """Highest water surface h + z over the wet cells (h > 0); -inf when none is wet."""
    h = np.asarray(h, np.float64)
    wet = h > 0
    return float((h + np.asarray(z, np.float64))[wet].max()) if wet.any() else -math.inf


class LevelTrigger:
    """Level-and-duration start rule; observe() once per check time, in time order."""

    def __init__(self, level, duration):
        self.level = float(level)
        self.duration = float(duration)
        self.since = None
        self.fired_at = None
        self.peak = -math.inf

    @classmethod
    def from_spec(cls, spec):
        """None when the spec has no trigger_level_m; TriggerError on a bad value."""
        if spec.get("trigger_level_m") is None:
            if spec.get("trigger_duration_s") is not None:
                raise TriggerError("the breach file has trigger_duration_s but no "
                                   "trigger_level_m")
            return None
        vals = {}
        for k, default in (("trigger_level_m", None), ("trigger_duration_s", 0.0)):
            v = spec.get(k, default)
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise TriggerError("the breach file's {} is not a number ({!r})".format(k, v))
            if not math.isfinite(f):
                raise TriggerError("the breach file's {} is not finite ({!r})".format(k, v))
            vals[k] = f
        if vals["trigger_duration_s"] < 0.0:
            raise TriggerError("the breach file's trigger_duration_s is negative")
        return cls(vals["trigger_level_m"], vals["trigger_duration_s"])

    def observe(self, t, level):
        """Record the water level at check time t; True the first time the rule is met."""
        if self.fired_at is not None:
            return False
        t = float(t)
        level = float(level)
        if math.isfinite(level):
            self.peak = max(self.peak, level)
        if math.isfinite(level) and level >= self.level:
            if self.since is None:
                self.since = t
            if t - self.since >= self.duration - 1e-9 * max(1.0, t):     # the run loops' tolerance
                self.fired_at = t
                return True
        else:
            self.since = None
        return False

    def stats(self):
        return {"trigger_level_m": self.level, "trigger_duration_s": self.duration,
                "triggered_at_s": self.fired_at,
                "peak_checked_level_m": None if self.peak == -math.inf else self.peak}
