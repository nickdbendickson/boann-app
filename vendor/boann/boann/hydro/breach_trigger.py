"""Start an in-terrain breach when the water stands high enough for long enough (Boann 14.13.0).

Optional keys in a breach file (`breachfile`, version 1), read by every engine that cuts the
notch (FV1 / FV2 / DG2 through fvdeck.TerrainBreach, ACC and the quadtree solvers through
bc9.Breach):

  trigger_level_m     water surface (m, the DEM's datum) that starts the breach
  trigger_duration_s  how long it must stay at or above that level first (s, default 0)

Without trigger_level_m nothing changes: the breach starts at start_s as before. With it,
start_s is the earliest time the breach may start, and the water level is checked at
start_s, start_s + update_s, start_s + 2 update_s, ... (the bed-update grid the run already
lands on). The level checked is the highest water surface (depth + bed) over the wet cells
among the breach cells and their four neighbours (watch_cells), so it sees the pool standing
against the embankment before it overtops, and trigger_level_m at the crest means "fail once
overtopped". The breach starts at
the first check where the level has been at or above trigger_level_m at every check since one
that is trigger_duration_s or more earlier; it then forms exactly as a fixed start_s breach
would from that time. A breach whose level never gets there is never cut, and the run record
says so (triggered_at_s null).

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
            if t - self.since >= self.duration - 1e-9:
                self.fired_at = t
                return True
        else:
            self.since = None
        return False

    def stats(self):
        return {"trigger_level_m": self.level, "trigger_duration_s": self.duration,
                "triggered_at_s": self.fired_at,
                "peak_checked_level_m": None if self.peak == -math.inf else self.peak}
