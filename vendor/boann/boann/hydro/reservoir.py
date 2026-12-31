"""Level-pool reservoir with a breach, as a boundary of the grid (Boann 13.4.0).

A small dam's reservoir often has a stage-storage curve but no bathymetry in the DEM (lidar
returns the water surface). This module keeps the reservoir OFF the grid: it routes the pool
through a growing breach (plus an optional spillway rating) and puts the outflow onto the grid
as point inflows (QVAR) spread over the cells along an injection line below the dam. It needs no
kernel: `boann run` writes the outflow series into a copy of the deck's .bci / .bdy and runs
that, so every solver that takes point inflows (acc, fv, fv2, dg2, nit, the quadtree ones) can
use it. Off unless the deck has `reservoirfile` (TOML [sources] reservoir), so no result moves.

    reservoirfile dam.reservoir.json

The JSON (version 1; levels in m, flows in m3/s, times in hours unless the key says _s):

    "version": 1,
    "inject": [[x1, y1], [x2, y2]]   the outflow line (or one [x, y] point): the flow is shared
                                     equally by the valid cells the segment(s) pass through
    "storage": [[level, volume_m3], ...]   stage-storage (rising levels), or a CSV path with
                                     level,volume rows, or
    "area": [[level, area_m2], ...]  stage-area (volume by the trapezoid rule from the first
                                     level), or "area_m2": A with "floor": z (a prism)
                                     Give it down to the breach bottom (else see route)
    "start_level": z                 pool level at t = 0
    "inflow": [[t_h, Q], ...] | CSV  inflow to the pool (held at its end values), or
    "inflow_cms": Q                  a constant inflow (default 0)
    "spillway": [[level, Q], ...]    optional spillway / outlet rating; its flow is put on the
                                     grid with the breach flow
    "crest": z                       top of dam
    "breach": {
        "mode": "overtopping" | "piping" | "erosion",
        "bottom": z,                 final breach invert (foundation)
        "width": b | "froehlich2008",          final bottom width, m
        "hours": tf | "froehlich2008",         formation time
        "side_slope": z_h (H:V, default 1.0 overtopping, 0.7 piping, or Froehlich's),
        "start_h": t0 | null,        breach starts at t0 ...
        "trigger_level": z | null,   ... or when the pool first reaches this level (default:
                                     the crest for overtopping / erosion, t = 0 for piping)
        "progression": "linear" | "sine",
        "weir_c": 1.0,               multiplier on the ideal critical-flow weir (below)
        "pipe_level": z,             piping: pipe invert (default the final bottom)
        "pipe_cd": 0.6,              piping: orifice coefficient
        "kd_cm3_per_Ns": kd, "tau_c_Pa": tc, "n": 0.03, "b0": 1.0   erosion mode (below)
    }
    "tailwater": [[Q, level], ...]   optional downstream rating: drowns the breach weir, or
    "tailwater": "grid"              the grid's own water level at tailwater_point (default the
                                     middle of the inject line) drowns it: the
                                     run is repeated, each pass routing the pool against the
                                     level the last pass computed, up to "passes" (default 4)
                                     runs or until the peak outflow moves under "tol" (0.01).
                                     Put the point on the stream bed just below the dam: while
                                     it is dry its ground is the tailwater, so a point on ground
                                     as high as the pool stops the case
    "dt_s": 2.0                      routing step (RK4)

The breach opening is a trapezoid. Its flow is critical flow over a broad crest, derived from
first principles: a rectangle of width b at head H passes (2/3)^1.5 sqrt(g) b H^1.5
= 1.705 b H^1.5, and the two side triangles (slope z H:V, critical depth 4H/5) pass
sqrt(g/2) z (4H/5)^2.5 = 1.268 z H^2.5. weir_c scales both. A rising tailwater drowns each part
by Villemonte (1947): Q = Qfree (1 - (Ht/H)^n)^0.385, n = 1.5 for the rectangle and 2.5 for the
triangles, Ht = tailwater above the breach invert.

Overtopping: from the start the invert falls linearly (or along half a cosine, "sine") from
min(pool, crest) to the bottom and the bottom width grows from 0 to b over the formation time.
Piping: a square pipe with its invert at pipe_level grows from 0 to the side min(b, crest -
pipe_level) over the formation time and flows as an orifice (Cd A sqrt(2 g (pool - centre)))
while the pool is above its top, as a weir of the pipe's width below. When the pool falls below
the pipe top, or at the end of the formation, the roof is taken as fallen and the opening
becomes the trapezoid at the pipe invert, growing to the full breach by the formation time.
Erosion ("simplified physical", an option for when the soil's erodibility is known or is to be
swept in an ensemble): the opening starts as a notch b0 wide once the pool passes the trigger,
its invert at the lower of the crest and trigger_level, and the excess-shear law
eps = kd (tau - tau_c) (m/s; kd entered in cm3/(N s), the jet-test convention) lowers its
invert (down to the bottom) and widens its bottom by
2 eps (both banks). tau = rho g n^2 V^2 / R^(1/3) from the opening's flow at critical depth
(2/3 of the head), so the breach grows faster as more water goes through it. This is our own
lumped formulation of the excess-shear idea (Partheniades 1965; Hanson & Cook 2004 for the jet
test); it has no headcut and no slope failure, so its timing is only as good as kd, which spans
orders of magnitude between soils: sweep kd in `boann ensemble` (res_kd=...).

froehlich2008 fills width / hours / side slope from Froehlich (2008, J. Hydraul. Eng.
134(12)): average width 0.27 k0 Vw^0.32 hb^0.04 (k0 1.3 overtopping, 1.0 piping), time
63.2 sqrt(Vw / (g hb^2)) s, side slope 1.0 / 0.7; Vw = pool volume above the bottom at the
start of the breach, hb = crest - bottom. The bottom width is the average width less z hb.

Outputs: <resroot>.reservoir.csv (t_s, level_m, volume_m3, inflow_m3s, breach_m3s,
spillway_m3s, tailwater_m, invert_m, bottom_width_m) and the run stats reservoir_*.
"""
import csv
import json
import math
import os

import numpy as np

G = 9.80665
RHO = 1000.0
C_RECT = (2.0 / 3.0) ** 1.5 * math.sqrt(G)            # 1.705 SI
C_TRI = math.sqrt(G / 2.0) * 0.8 ** 2.5                 # 1.268 SI
MODES = ("overtopping", "piping", "erosion")
VERSION = 1
SERIES_NAME = "reservoir_out"


class ReservoirError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# reading

def _table(v, base, what, ncol=2):
    """[[a, b], ...] from an inline list or a CSV path (header lines that do not parse skipped)."""
    if isinstance(v, str):
        path = v if os.path.isabs(v) else os.path.join(base, v)
        rows = []
        try:
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.reader(f):
                    try:
                        rows.append([float(x) for x in r[:ncol]])
                    except (ValueError, IndexError):
                        continue
        except OSError as e:
            raise ReservoirError("{}: cannot read {} ({})".format(what, path, e))
        v = rows
    try:
        a = np.array(v, np.float64)
    except (TypeError, ValueError):
        raise ReservoirError("{} must be a list of [{}] pairs".format(what, ", ".join("ab"[:ncol])))
    if a.ndim != 2 or a.shape[1] != ncol or a.shape[0] < 1 or not np.all(np.isfinite(a)):
        raise ReservoirError("{} must be a list of number pairs".format(what))
    return a


def _rising(a, what, col=0, strict=True):
    d = np.diff(a[:, col])
    if np.any(d <= 0.0 if strict else d < 0.0):
        raise ReservoirError("{}: the {} column must rise".format(what, "first" if col == 0
                                                                     else "second"))


def _num(d, k, default=None, what="reservoir"):
    v = d.get(k, default)
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ReservoirError("{}: {} is not a number".format(what, k))
    if not math.isfinite(v):
        raise ReservoirError("{}: {} is not finite".format(what, k))
    return v


class Storage:
    """Volume <-> level of the pool, piecewise linear in a stage-storage table (extrapolated
    above the top at the top's surface area). given: the reservoir file's word for the pool."""

    def __init__(self, levels, volumes, given="storage"):
        self.given = given
        self.z = np.asarray(levels, np.float64)
        self.v = np.asarray(volumes, np.float64)
        if self.z.size < 2:
            raise ReservoirError("storage needs at least two levels")
        self.top_area = (self.v[-1] - self.v[-2]) / (self.z[-1] - self.z[-2])

    def volume(self, z):
        if z > self.z[-1]:
            return float(self.v[-1] + (z - self.z[-1]) * self.top_area)
        return float(np.interp(z, self.z, self.v))

    def level(self, v):
        if v > self.v[-1]:
            return float(self.z[-1] + (v - self.v[-1]) / max(self.top_area, 1e-9))
        return float(np.interp(v, self.v, self.z))


def storage_from(spec, base):
    if "storage" in spec:
        a = _table(spec["storage"], base, "storage")
        _rising(a, "storage")
        _rising(a, "storage", 1, strict=False)
        return Storage(a[:, 0], a[:, 1])
    if "area" in spec:
        a = _table(spec["area"], base, "area")
        _rising(a, "area")
        if np.any(a[:, 1] < 0.0):
            raise ReservoirError("area: a negative area")
        vol = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:, 1] + a[:-1, 1]) * np.diff(a[:, 0]))])
        return Storage(a[:, 0], vol, "area")
    if "area_m2" in spec:
        A = _num(spec, "area_m2")
        fl = _num(spec, "floor")
        if fl is None or not A or A <= 0.0:
            raise ReservoirError("area_m2 needs a positive area and a floor level")
        return Storage([fl, fl + 1.0], [0.0, A], "area_m2")
    raise ReservoirError("the reservoir needs storage, area, or area_m2 + floor")


class Breach:
    """The opening's state and its flow law (module notes)."""

    def __init__(self, b, crest):
        self.mode = str(b.get("mode", "overtopping")).lower()
        if self.mode not in MODES:
            raise ReservoirError("breach mode must be one of {}".format(", ".join(MODES)))
        self.crest = crest
        self.bottom = _num(b, "bottom", what="breach")
        if self.bottom is None:
            raise ReservoirError("breach: bottom (the final invert) is needed")
        if self.bottom >= crest:
            raise ReservoirError("breach: bottom {} is not below the crest {}"
                                 .format(self.bottom, crest))
        self.width_in = b.get("width")
        self.hours_in = b.get("hours")
        self.z_in = b.get("side_slope")
        self.start_h = _num(b, "start_h", what="breach")
        self.trigger = _num(b, "trigger_level", what="breach")
        self.prog = str(b.get("progression", "linear")).lower()
        if self.prog not in ("linear", "sine"):
            raise ReservoirError("breach progression must be linear or sine")
        self.weir_c = _num(b, "weir_c", 1.0, "breach")
        if not 0.3 <= self.weir_c <= 1.5:
            raise ReservoirError("breach weir_c {} is outside 0.3-1.5 (a multiplier on the ideal "
                                 "critical-flow weir)".format(self.weir_c))
        self.pipe_level = _num(b, "pipe_level", self.bottom, "breach")
        if not self.bottom <= self.pipe_level < crest:
            raise ReservoirError("breach: pipe_level must lie between the bottom and the crest")
        self.pipe_cd = _num(b, "pipe_cd", 0.6, "breach")
        self.kd = _num(b, "kd_cm3_per_Ns", None, "breach")
        self.tau_c = _num(b, "tau_c_Pa", 0.0, "breach")
        self.n = _num(b, "n", 0.03, "breach")
        self.b0 = _num(b, "b0", 1.0, "breach")
        if self.mode == "erosion":
            if self.kd is None or self.kd <= 0.0:
                raise ReservoirError("breach mode erosion needs kd_cm3_per_Ns > 0")
            if self.tau_c < 0.0 or self.n <= 0.0 or self.b0 <= 0.0:
                raise ReservoirError("breach: tau_c_Pa >= 0, n > 0 and b0 > 0 please")
        self.width = self.hours = self.z = None
        self.t0 = None                    # start time, s (None until triggered)
        self.collapsed = False
        self.zb = None                    # erosion: current invert
        self.bb = None                    # erosion: current bottom width
        self.source = []

    # -- parameters
    def resolve(self, storage, start_level):
        """Fill width / hours / side slope (froehlich2008 from the start level and storage)."""
        hb = self.crest - self.bottom
        over = self.mode != "piping"              # erosion grows from the crest: overtopping
        ko = 1.3 if over else 1.0
        z_fr = 1.0 if over else 0.7
        lvl = start_level
        if self.trigger is not None:
            lvl = max(lvl, self.trigger)
        elif self.mode != "piping" and self.start_h is None:
            lvl = max(lvl, self.crest)
        vw = max(storage.volume(lvl) - storage.volume(self.bottom), 0.0)
        z = self.z_in
        if z is None or z == "froehlich2008":
            z = z_fr
            self.source.append("side slope {} (Froehlich 2008)".format(z))
        self.z = float(z)
        if self.z < 0.0:
            raise ReservoirError("breach side_slope cannot be negative")
        w = self.width_in
        if w == "froehlich2008" or (w is None and self.mode != "erosion"):
            if vw <= 0.0:
                raise ReservoirError("froehlich2008 width: no pool volume above the bottom")
            b_avg = 0.27 * ko * vw ** 0.32 * hb ** 0.04
            w = max(b_avg - self.z * hb, 0.0)
            self.source.append("bottom width {:.1f} m from Froehlich 2008 (average {:.1f} m, Vw "
                               "{:.0f} m3, hb {:.2f} m)".format(w, b_avg, vw, hb))
        self.width = None if w is None else float(w)
        if self.width is not None and self.width < 0.0:
            raise ReservoirError("breach width cannot be negative")
        h = self.hours_in
        if h == "froehlich2008" or (h is None and self.mode != "erosion"):
            if vw <= 0.0:
                raise ReservoirError("froehlich2008 time: no pool volume above the bottom")
            h = 63.2 * math.sqrt(vw / (G * hb * hb)) / 3600.0
            self.source.append("formation {:.2f} h from Froehlich 2008".format(h))
        self.hours = None if h is None else float(h)
        if self.hours is not None and self.hours < 0.0:
            raise ReservoirError("breach hours cannot be negative")
        if self.mode == "erosion" and self.width is None:
            self.width = float("inf")              # widens without a cap
        if self.mode == "erosion" and self.width < self.b0:
            raise ReservoirError("breach erosion: width cap is below the starting notch b0")

    # -- timing
    def check_start(self, t, level):
        if self.t0 is not None:
            return
        if self.start_h is not None:
            if t >= self.start_h * 3600.0:
                self.t0 = self.start_h * 3600.0
        elif self.trigger is not None:
            if level >= self.trigger:
                self.t0 = t
        elif self.mode == "piping":
            self.t0 = 0.0
        elif level >= self.crest:
            self.t0 = t
        if self.t0 is not None and self.mode == "erosion":
            # the notch starts at the lower of the crest and the trigger level (a trigger below
            # the crest stands for a low spot or defect in the crest)
            lo = self.crest if self.trigger is None else min(self.crest, self.trigger)
            self.zb, self.bb = max(lo, self.bottom), self.b0
        if self.t0 is not None:
            self.zc0 = min(level, self.crest)

    def frac(self, t):
        if self.t0 is None:
            return 0.0
        tf = self.hours * 3600.0
        f = 1.0 if tf <= 0.0 else min(max((t - self.t0) / tf, 0.0), 1.0)
        if self.prog == "sine":
            f = 0.5 * (1.0 - math.cos(math.pi * f))
        return f

    # -- geometry
    def opening(self, t, level):
        """(kind, invert, bottom width, side slope, pipe top or None) at time t."""
        if self.t0 is None:
            return None
        if self.mode == "erosion":
            return ("weir", self.zb, self.bb, self.z, None)
        f = self.frac(t)
        if self.mode == "overtopping":
            zb = self.zc0 - f * (self.zc0 - self.bottom)
            return ("weir", zb, f * self.width, self.z, None)
        side_max = min(self.width, self.crest - self.pipe_level) if self.width > 0 else \
            self.crest - self.pipe_level
        s = f * side_max
        top = self.pipe_level + s
        if not self.collapsed and (f >= 1.0 or (s > 0.0 and level < top)):
            self.collapsed = True
            self.t_coll, self.s_coll = t, s
        if not self.collapsed:
            return ("pipe", self.pipe_level, s, 0.0, top)
        # after the roof falls: trapezoid at the pipe invert growing to the full breach
        tf = self.hours * 3600.0
        rest = max(self.t0 + tf - self.t_coll, 0.0)
        g = 1.0 if rest <= 0.0 else min(max((t - self.t_coll) / rest, 0.0), 1.0)
        zb = self.pipe_level - g * (self.pipe_level - self.bottom)
        b = self.s_coll + g * max(self.width - self.s_coll, 0.0)
        return ("weir", zb, b, g * self.z, None)

    def q(self, t, level, tw=None):
        """Breach discharge (m3/s) at pool level `level`, tailwater `tw` (None = free)."""
        op = self.opening(t, level)
        if op is None:
            return 0.0
        kind, zb, b, z, top = op
        H = level - zb
        if H <= 0.0 or (b <= 0.0 and z <= 0.0):
            return 0.0
        if kind == "pipe" and level > top:
            area = b * b
            centre = zb + 0.5 * b
            if tw is not None and tw > centre:
                head = level - tw                    # drowned outlet: the head across it
            else:
                head = level - centre
            return self.pipe_cd * area * math.sqrt(2.0 * G * max(head, 0.0))
        qr = self.weir_c * C_RECT * b * H ** 1.5
        qt = self.weir_c * C_TRI * z * H ** 2.5
        if tw is not None and tw > zb:
            r = min((tw - zb) / H, 1.0)
            qr *= (1.0 - r ** 1.5) ** 0.385
            qt *= (1.0 - r ** 2.5) ** 0.385
        return qr + qt

    def erode(self, t, level, q, dt):
        """Erosion mode: grow the opening over dt from the flow q through it."""
        if self.mode != "erosion" or self.t0 is None or q <= 0.0:
            return
        H = level - self.zb
        if H <= 0.0:
            return
        y = 2.0 * H / 3.0
        A = (self.bb + self.z * y) * y
        P = self.bb + 2.0 * y * math.sqrt(1.0 + self.z * self.z)
        V = q / max(A, 1e-9)
        R = A / max(P, 1e-9)
        tau = RHO * G * self.n * self.n * V * V / R ** (1.0 / 3.0)
        eps = self.kd * 1e-6 * max(tau - self.tau_c, 0.0)          # cm3/(N s) -> m3/(N s)
        if eps <= 0.0:
            return
        self.zb = max(self.zb - eps * dt, self.bottom)
        self.bb = min(self.bb + 2.0 * eps * dt, self.width)

    def invert_width(self, t, level):
        op = self.opening(t, level)
        if op is None:
            return self.crest, 0.0
        return op[1], op[2]


# ---------------------------------------------------------------------------------------------

class Reservoir:
    def __init__(self, spec, base):
        if not isinstance(spec, dict):
            raise ReservoirError("the reservoir file is not a JSON object")
        if spec.get("version", VERSION) != VERSION:
            raise ReservoirError("reservoir file version {} (this engine reads 1)"
                                 .format(spec.get("version")))
        self.storage = storage_from(spec, base)
        self.start_level = _num(spec, "start_level")
        if self.start_level is None:
            raise ReservoirError("start_level is needed")
        self.crest = _num(spec, "crest")
        if self.crest is None:
            raise ReservoirError("crest (top of dam) is needed")
        if "inflow" in spec:
            a = _table(spec["inflow"], base, "inflow")
            _rising(a, "inflow")
            if np.any(a[:, 1] < 0.0):
                raise ReservoirError("inflow: a negative flow")
            self.inflow = (a[:, 0] * 3600.0, a[:, 1])
        else:
            q = _num(spec, "inflow_cms", 0.0)
            if q < 0.0:
                raise ReservoirError("inflow_cms is negative")
            self.inflow = (np.array([0.0]), np.array([q]))
        self.spill = None
        if spec.get("spillway") is not None:
            a = _table(spec["spillway"], base, "spillway")
            _rising(a, "spillway")
            if np.any(a[:, 1] < 0.0):
                raise ReservoirError("spillway: a negative flow")
            self.spill = a
        self.tail = None
        self.tail_grid = False
        self.tw_series = None                      # (t_s, level) from the last pass
        self.passes = int(_num(spec, "passes", 4))
        self.tol = _num(spec, "tol", 0.01)
        if not 1 <= self.passes <= 10 or not self.tol > 0.0:
            raise ReservoirError("passes must be 1-10 and tol positive")
        tp = spec.get("tailwater_point")
        if isinstance(spec.get("tailwater"), str) and spec["tailwater"].strip().lower() == "grid":
            self.tail_grid = True
        elif spec.get("tailwater") is not None:
            a = _table(spec["tailwater"], base, "tailwater")
            _rising(a, "tailwater")
            self.tail = a
        self.dt = _num(spec, "dt_s", 2.0)
        if not self.dt > 0.0:
            raise ReservoirError("dt_s must be positive")
        b = spec.get("breach")
        if not isinstance(b, dict):
            raise ReservoirError("the reservoir needs a breach table")
        self.breach = Breach(b, self.crest)
        self.breach.resolve(self.storage, self.start_level)
        inj = spec.get("inject")
        try:
            a = np.array(inj, np.float64)
        except (TypeError, ValueError):
            a = None
        if a is None or a.size == 0 or not np.all(np.isfinite(a)):
            raise ReservoirError("inject must be an [x, y] point or a list of [x, y] points")
        self.inject = a.reshape(-1, 2)
        if tp is not None:
            try:
                tp = np.array(tp, np.float64).reshape(2)
            except (TypeError, ValueError):
                raise ReservoirError("tailwater_point must be [x, y]")
        else:
            seg = self.inject
            tp = seg.mean(axis=0) if len(seg) <= 2 else seg[len(seg) // 2]
        self.tail_point = (float(tp[0]), float(tp[1]))
        self.tail_note = None                         # tail_ground() sets it
        self.below_table_s = self.empty_s = None      # route() sets them

    def tail_ground(self, ground, table):
        """Check the ground at the tailwater point against the pool of the free routing `table`
        (tailwater "grid", where a dry point counts as its ground). On ground as high as the pool the
        breach shuts, dry or wet, and no water then comes to say otherwise: the run used to end with
        no outflow and pass for settled. It stops here (17.0.5). Ground that is lower but well above
        the breach bottom holds water back by itself, which is said in run.json."""
        if not table["breach_m3s"].max() > 0.0:
            return                                           # nothing for a tailwater to drown
        top, low = float(table["level_m"].max()), self.breach.bottom
        where = "the tailwater point ({:.1f}, {:.1f}) is on ground at {:.2f} m".format(*self.tail_point, ground)
        move = ("Give tailwater_point as a point on the stream bed just below the dam (without one it is the "
                "middle of the inject line), or leave tailwater out")
        if ground >= top:
            raise ReservoirError("{}, and the pool never stands above {:.2f} m: read there, the tailwater would "
                                 "shut the breach and the run would show no flood. {}".format(where, top, move))
        if ground > low:
            held = 1.0 - (1.0 - ((ground - low) / (top - low)) ** 1.5) ** 0.385
            if held >= 0.1:
                self.tail_note = ("{}, {:.2f} m above the breach bottom ({:g} m). The tailwater is never taken lower "
                                  "than that ground, which by itself holds back about {:.0f} % of the breach's flow at "
                                  "the highest pool. If the stream bed below the dam is lower, the flood is too small. "
                                  "{}".format(where, ground - low, low, 100.0 * held, move))

    def q_in(self, t):
        return float(np.interp(t, *self.inflow))

    def q_spill(self, level):
        if self.spill is None or level <= self.spill[0, 0]:
            return 0.0
        return float(np.interp(level, self.spill[:, 0], self.spill[:, 1]))

    def tailwater(self, q, t=None):
        if self.tw_series is not None and t is not None:
            tw = float(np.interp(t, *self.tw_series))
            return tw if math.isfinite(tw) else None
        if self.tail is None:
            return None
        return float(np.interp(q, self.tail[:, 0], self.tail[:, 1]))

    def q_breach(self, t, level):
        if self.tw_series is not None:
            return self.breach.q(t, level, self.tailwater(0.0, t))
        if self.tail is None:
            return self.breach.q(t, level)
        # the tailwater depends on the total outflow: a few damped fixed-point passes
        q = self.breach.q(t, level)
        sp = self.q_spill(level)
        for _ in range(6):
            q2 = self.breach.q(t, level, self.tailwater(q + sp))
            if abs(q2 - q) <= 1e-6 * max(q, 1.0):
                q = q2
                break
            q = 0.5 * (q + q2)
        return q

    def route(self, t_end):
        """Route the pool from t = 0 to t_end by RK4 at dt. Returns a dict of arrays.

        A pool the table holds no level for stays at the table's lowest one. Where the breach (or
        the spillway) still flows at that level, it used to go on flowing from a pool with no water
        left. Now the volume the table gives there drains too, and the outflow of an empty pool is
        its inflow. The time it empties is a knot of its own, with the flow before and after, so the
        outflow's volume is the pool's. self.below_table_s and self.empty_s say when (else None)."""
        import copy
        if not hasattr(self, "_breach0"):
            self._breach0 = copy.deepcopy(self.breach)
        self.breach = br = copy.deepcopy(self._breach0)      # a fresh opening every pass
        st = self.storage
        dt = self.dt
        v = st.volume(self.start_level)
        vmin = st.v[0]
        zmin = st.level(vmin)
        short = zmin > br.bottom or self.q_spill(zmin) > 0.0     # an opening below the table
        dry = min(vmin, 0.0)
        self.below_table_s = self.empty_s = None
        t = 0.0
        rows = []

        def out(tt, vv):
            lv = st.level(max(vv, vmin))
            return self.q_breach(tt, lv) + self.q_spill(lv), lv

        def deriv(tt, vv):
            o, _l = out(tt, vv)
            d = self.q_in(tt) - o
            return max(d, 0.0) if empty and vv <= dry else d

        def flows(tt, lv, vv, emptied):
            """(breach, spillway) flow; of an empty pool no more than comes in."""
            qb, qs = self.q_breach(tt, lv), self.q_spill(lv)
            if emptied and vv <= dry and qb + qs > self.q_in(tt):
                f = self.q_in(tt) / (qb + qs)
                qb, qs = qb * f, qs * f
            return qb, qs

        def record(tt, vv, emptied=short):
            lv = st.level(max(vv, vmin))
            qb, qs = flows(tt, lv, vv, emptied)
            tw = self.tailwater(qb + qs, tt)
            inv, bw = br.invert_width(tt, lv)
            rows.append((tt, lv, vv, self.q_in(tt), qb, qs, np.nan if tw is None else tw, inv,
                         bw))
            return qb

        br.check_start(t, st.level(v))
        empty = short and v <= dry
        if empty and out(t, v)[0] > self.q_in(t):
            self.below_table_s = self.empty_s = t
        record(t, v)
        n = int(math.ceil(t_end / dt - 1e-9))
        # dt_s > 0 is checked at load, but a tiny positive dt_s still makes n (and the per-step
        # rows list) astronomically large: bound it (Boann audit L8). 2e7 RK4 steps is far above
        # any real routing (48 h at dt_s 2 s is ~86k steps).
        if n > 20_000_000:
            raise ReservoirError(
                "dt_s {:g} s is too small for a {:g} s routing ({:,} steps): raise dt_s".format(
                    dt, t_end, n))
        for k in range(n):
            h = min(dt, t_end - t)
            k1 = deriv(t, v)
            k2 = deriv(t + h / 2, v + h / 2 * k1)
            k3 = deriv(t + h / 2, v + h / 2 * k2)
            k4 = deriv(t + h, v + h * k3)
            v_try = v + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            # below the table only while something flows there: a rounding under vmin is no water
            below = short and v_try <= vmin and (v < vmin or out(t + h, vmin)[0] > 0.0)
            v_new = max(v_try, dry if below else vmin)
            if br.mode == "erosion" and br.t0 is not None:
                lv = st.level(max(v, vmin))
                qb = flows(t, lv, v, empty)[0]
                br.erode(t, lv, qb, h)
            t1 = t + h
            if below:
                if self.below_table_s is None:
                    self.below_table_s = t1
                if v_try <= dry and out(t1, dry)[0] > self.q_in(t1):
                    te = t + h * (v - dry) / (v - v_try) if v > dry else t1
                    if self.empty_s is None:
                        self.empty_s = te
                    if v > dry:                                  # it empties within the step
                        record(te, dry, False)
                        if te < t1:
                            record(te, dry)
            v, t = v_new, t1
            empty = short and v <= dry
            br.check_start(t, st.level(v))
            record(t, v)
        a = np.array(rows, np.float64)
        keys = ("t_s", "level_m", "volume_m3", "inflow_m3s", "breach_m3s", "spillway_m3s",
                "tailwater_m", "invert_m", "bottom_width_m")
        return {k: a[:, i] for i, k in enumerate(keys)}

    @property
    def warnings(self):
        """What to say of the last routing, for run.json."""
        if self.below_table_s is None:
            return []
        z, v = self.storage.level(self.storage.v[0]), float(self.storage.v[0])
        low, br = float(self.storage.z[0]), self.breach
        breached = br.t0 is not None and z > br.bottom
        opening = "the breach (bottom {:g} m)".format(br.bottom) if breached else "the spillway"
        came = "The pool came down to that level at {:.2f} h{}. ".format(
            self.below_table_s / 3600.0, "" if self.empty_s is None else
            " and held no more water at {:.2f} h".format(self.empty_s / 3600.0))
        if low < z and v <= 0.0:                # the table says so itself: there is nothing to add to it
            return ["the reservoir's storage table holds no water from level {:g} m down to {:g} m, and {} still "
                    "flows at {:g} m. {}From then on the outflow is no more than the inflow. The volume let out is "
                    "the table's; only if the pool does hold water below {:g} m is the end of the outflow "
                    "wrong".format(z, low, opening, z, came, z)]
        if low < z:
            return ["the reservoir's storage table gives the same {:g} m3 at every level from {:g} m up to {:g} m, "
                    "and {} still flows at {:g} m. {}Boann holds the pool at that level until those {:g} m3 have "
                    "run out too, and an empty pool lets out only its inflow, so the end of the outflow is "
                    "approximate. Give the volumes below {:g} m as they fall, to 0 m3 at the pool's floor".format(
                        v, low, z, opening, z, came, v, z)]
        if self.storage.given != "storage":     # empty at its first level, whatever the areas: no volume to ask for
            flat = self.storage.given == "area_m2"
            return ["the reservoir's {} level {:g} m, so its storage table holds no water below that, and {} still "
                    "flows there. {}From then on the outflow is no more than the inflow. Only if the pool does hold "
                    "water below {:g} m is the end of the outflow wrong: then give {}".format(
                        "floor is at" if flat else "areas (m2) start at", z, opening, came, z,
                        "its true floor, or in place of area_m2 and floor an area table (level, m2)" if flat else
                        "its areas (m2) further down, to its floor")]
        return ["the reservoir's storage table stops at level {:g} m ({:g} m3), and {} still flows there. {}Boann "
                "holds the pool at that level{}, and an empty pool lets out only its inflow, so the end of "
                "the outflow is approximate. Give the table down to {}".format(
                    z, v, opening, came,
                    " until the {:g} m3 below it have run out too".format(v) if v > 0.0 else "",
                    "the level where the spillway stops" if not breached else "the breach bottom" if v > 0.0 else
                    "the breach bottom, with 0 m3 there if the pool holds no water below {:g} m".format(z))]


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
    except (OSError, ValueError) as e:
        raise ReservoirError("{}: cannot read the reservoir file ({})".format(path, e))
    try:
        return Reservoir(spec, os.path.dirname(os.path.abspath(path)))
    except ReservoirError as e:
        raise ReservoirError("{}: {}".format(path, e))


# ---------------------------------------------------------------------------------------------
# outflow -> point inflows

def thin(t, q, tol_frac=0.002, max_knots=4000):
    """Indices of knots kept so the piecewise-linear series stays within tol_frac of the peak
    everywhere (Douglas-Peucker on the flow), first and last always kept."""
    peak = float(np.max(np.abs(q))) if q.size else 0.0
    if q.size <= 2 or peak <= 0.0:
        return np.array(sorted({0, q.size - 1}), np.int64)
    tol = tol_frac * peak
    keep = np.zeros(q.size, bool)
    keep[0] = keep[-1] = True
    stack = [(0, q.size - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        tt = t[a + 1:b]
        line = q[a] + (q[b] - q[a]) * (tt - t[a]) / max(t[b] - t[a], 1e-12)
        err = np.abs(q[a + 1:b] - line)
        k = int(np.argmax(err))
        if err[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    idx = np.nonzero(keep)[0]
    if idx.size > max_knots:
        return thin(t, q, tol_frac * 2.0, max_knots)
    return idx


def line_cells(points, xll, yll, dx, ny, nx, valid):
    """[(row, col)] of the valid cells the polyline through points passes (in order, unique)."""
    ytop = yll + ny * dx
    cells = []

    def add(x, y):
        i = int(math.floor((x - xll) / dx))
        j = int(math.floor((ytop - y) / dx))
        if 0 <= i < nx and 0 <= j < ny and valid[j, i] and (j, i) not in cells:
            cells.append((j, i))

    if len(points) == 1:
        add(*points[0])
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(int(math.ceil(L / (0.25 * dx))), 1)
        for s in range(n + 1):
            f = s / n
            add(x0 + f * (x1 - x0), y0 + f * (y1 - y0))
    return cells


def _dem_header(path):
    head = {}
    with open(path, encoding="utf-8") as f:
        for _ in range(6):
            p = f.readline().split()
            if len(p) == 2:
                head[p[0].lower()] = float(p[1])
    return head


def write_table(path, table):
    """The routed table as CSV (results/<resroot>.reservoir.csv), its folder made if need be.
    Written to a temp file and renamed (Boann audit L6), so a crash mid-write never leaves a
    half-written table that looks complete."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    keys = list(table)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in zip(*(table[k] for k in keys)):
            f.write(",".join("" if not np.isfinite(x) else "{:.6g}".format(x) for x in r) + "\n")
    os.replace(tmp, path)


TW_NAME = "reservoir_tw"


def read_tailwater(points_csv):
    """(t_s, level) of the tailwater point from a run's <resroot>_points.csv (dry = NaN)."""
    with open(points_csv, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
        col = head.index(TW_NAME + "_wse_m")
        t, w = [], []
        for line in f:
            p = line.rstrip("\n").split(",")
            t.append(float(p[0]))
            w.append(float(p[col]) if p[col] else np.nan)
    return np.array(t), np.array(w)


def relax(old, new, w=0.5):
    """Under-relaxed tailwater for the next pass: w new + (1 - w) old on new's times. Without
    it the passes swing (a drowned pass lets out less, the next sees a low tailwater, ...)."""
    if old is None:
        return new
    o = np.interp(new[0], old[0], old[1])
    n = np.asarray(new[1], np.float64)
    mix = w * n + (1.0 - w) * o
    mix = np.where(np.isfinite(n) & ~np.isfinite(o), n, mix)      # one side dry: the other
    mix = np.where(~np.isfinite(n) & np.isfinite(o), o, mix)
    return new[0], mix


def passes(par_path):
    """The most passes `boann run` makes of this deck: 1 but for a pool with tailwater "grid"."""
    from .deckio import read_par
    rf = read_par(par_path).get("reservoirfile")
    if not rf or rf is True:
        return 1
    res = load(os.path.join(os.path.dirname(os.path.abspath(par_path)), rf))
    return res.passes if res.tail_grid else 1


def prepare(par_path, sim_time=None, log=None, tw_series=None, table_now=True):
    """When the .par has reservoirfile: route the pool, write <stem>.reservoir.bci / .bdy / .par
    beside it (the deck's own lines, its bcifile / bdyfile swapped) and the routed table, and
    return (path of the deck to run, summary dict). Without it: (par_path, None).
    tw_series (t_s, level), read at the tailwater point by a pass of `boann run`, drowns the
    breach of a pool with tailwater "grid" (Boann 13.5.0). With table_now False the table is not written but kept in the summary as reservoir_table,
    for write_table once the run has finished: `boann run` does so (Boann 14.1.0), so a case
    the engine stops (the breakline unit checks run there) leaves an earlier run's table as it
    was. The derived deck is written beside the deck either way (for a TOML case, in its results
    folder)."""
    from .deckio import deck_text, read_par
    from . import bc9
    par = read_par(par_path)
    if not par.get("reservoirfile"):
        return par_path, None
    base = os.path.dirname(os.path.abspath(par_path))

    def p(k):
        v = par.get(k)
        return None if not v else (v if os.path.isabs(v) else os.path.join(base, v))

    res = load(p("reservoirfile"))
    t_end = float(sim_time if sim_time is not None else par.get("sim_time", 0) or 0)
    if not t_end > 0.0:
        raise ReservoirError("the deck needs a positive sim_time for the reservoir routing")
    table = res.route(t_end)
    # injection cells on the deck grid
    dem = p("demfile")
    if not dem:
        raise ReservoirError("the deck has no DEMfile")
    head, z = bc9.read_asc(dem)
    dx = float(head["cellsize"])
    ny, nx = z.shape
    nod = float(head.get("nodata_value", -9999))
    valid = np.isfinite(z) & (z != nod)
    xll = float(head.get("xllcorner", head.get("xllcenter", 0.0)))
    yll = float(head.get("yllcorner", head.get("yllcenter", 0.0)))
    if "xllcenter" in head and "xllcorner" not in head:
        xll -= dx / 2.0
        yll -= dx / 2.0
    cells = line_cells([tuple(c) for c in res.inject], xll, yll, dx, ny, nx, valid)
    if res.tail_grid:
        tc = line_cells([res.tail_point], xll, yll, dx, ny, nx, valid)
        if not tc:
            raise ReservoirError("the tailwater point is off the grid or on a no-data cell")
        ground = float(z[tc[0]])
        if res.passes > 1:
            res.tail_ground(ground, table)             # table: the free routing, in every pass
        if tw_series is not None:                      # a dry sample is the ground level
            t_tw, w_tw = tw_series
            res.tw_series = (np.asarray(t_tw, np.float64),
                             np.where(np.isfinite(w_tw), w_tw, ground))
            table = res.route(t_end)
    if not cells:
        raise ReservoirError("the inject line passes no valid cell of the DEM")
    qtot = table["breach_m3s"] + table["spillway_m3s"]
    keep = thin(table["t_s"], qtot)
    q_unit = qtot[keep] / (len(cells) * dx)                 # m2/s per cell (QVAR convention)
    # thinning keeps the shape within 0.2 % of the peak; scale so the grid gets the routed volume
    tk = table["t_s"][keep]
    v_thin = float(np.sum(0.5 * (q_unit[1:] + q_unit[:-1]) * np.diff(tk))) * len(cells) * dx
    v_full = float(np.sum(0.5 * (qtot[1:] + qtot[:-1]) * np.diff(table["t_s"])))
    if v_thin > 0.0:
        q_unit = q_unit * (v_full / v_thin)
    ytop = yll + ny * dx
    stem = os.path.splitext(os.path.abspath(par_path))[0]
    bci_out, bdy_out, par_out = stem + ".reservoir.bci", stem + ".reservoir.bdy", \
        stem + ".reservoir.par"
    with open(bci_out, "w", encoding="utf-8") as f:
        if p("bcifile"):
            with open(p("bcifile"), encoding="utf-8") as g:
                f.write(g.read().rstrip("\n") + "\n")
        f.write("# reservoir outflow ({} cells, reservoir.py)\n".format(len(cells)))
        for j, i in cells:
            f.write("P {!r} {!r} QVAR {}\n".format(xll + (i + 0.5) * dx, ytop - (j + 0.5) * dx,
                                                  SERIES_NAME))
    with open(bdy_out, "w", encoding="utf-8") as f:
        if p("bdyfile"):
            series = bc9.read_bdy(p("bdyfile"))
            if SERIES_NAME in series:
                raise ReservoirError("the .bdy already has a series named " + SERIES_NAME)
            f.write("boundaries + reservoir outflow (reservoir.py)\n")
            for name, s in series.items():
                f.write("{}\n{} seconds\n".format(name, s.t.size))
                for tt, vv in zip(s.t, s.v):
                    f.write("{!r} {!r}\n".format(float(vv), float(tt)))
        else:
            f.write("reservoir outflow (reservoir.py)\n")
        f.write("{}\n{} seconds\n".format(SERIES_NAME, keep.size))
        for tt, qq in zip(table["t_s"][keep], q_unit):
            f.write("{!r} {!r}\n".format(float(qq), float(tt)))
    seen = set()
    swap = {"bcifile": bci_out, "bdyfile": bdy_out}
    if res.tail_grid:
        # the grid's level at the tailwater point is sampled as a point gauge (tracker.py)
        pts_out = stem + ".reservoir.points"
        with open(pts_out, "w", encoding="utf-8") as f:
            f.write("name,x,y\n")
            if p("pointfile"):
                from .tracker import read_points
                for name, x, y in read_points(p("pointfile")):
                    f.write("{},{!r},{!r}\n".format(name.replace(",", " "), x, y))
            f.write("{},{!r},{!r}\n".format(TW_NAME, *res.tail_point))
        swap["pointfile"] = pts_out
    lines = deck_text(par_path).splitlines()
    with open(par_out, "w", encoding="utf-8") as f:
        for line in lines:
            body = line.split("#", 1)[0].strip()
            k = body.split(None, 1)[0].lower() if body else ""
            if k in swap or k == "reservoirfile":
                if k in swap and k not in seen:
                    f.write("{} {}\n".format(k, os.path.basename(swap[k])))
                seen.add(k)
                continue
            f.write(line + "\n")
        for k, v in swap.items():
            if k not in seen:
                f.write("{} {}\n".format(k, os.path.basename(v)))
    # routed table into the results folder
    dirroot = str(par.get("dirroot") or "results")
    resroot = par.get("resroot") or "run"
    rdir = dirroot if os.path.isabs(dirroot) else os.path.join(base, dirroot)
    csv_out = os.path.join(rdir, resroot + ".reservoir.csv")
    k = int(np.argmax(qtot))
    br = res.breach
    vol_out = float(np.sum(0.5 * (qtot[1:] + qtot[:-1]) * np.diff(table["t_s"])))
    vol_in_grid = float(np.sum(0.5 * (q_unit[1:] + q_unit[:-1]) * np.diff(table["t_s"][keep]))) \
        * len(cells) * dx
    summary = {"reservoir_peak_m3s": float(qtot[k]), "reservoir_peak_h": float(table["t_s"][k])
               / 3600.0, "reservoir_outflow_m3": vol_out, "reservoir_to_grid_m3": vol_in_grid,
               "reservoir_breach_start_h": None if br.t0 is None else br.t0 / 3600.0,
               "reservoir_mode": br.mode,
               "reservoir_width_m": br.width if math.isfinite(br.width) else None,
               "reservoir_hours": br.hours, "reservoir_side_slope": br.z,
               "reservoir_cells": len(cells), "reservoir_knots": int(keep.size),
               "reservoir_tailwater": "grid" if res.tail_grid else
               ("rating" if res.tail is not None else "free"),
               "reservoir_passes_max": res.passes, "reservoir_tol": res.tol,
               "reservoir_notes": list(br.source), "reservoir_csv": csv_out,
               "reservoir_deck": par_out}
    said = res.warnings + ([res.tail_note] if res.tail_note else [])
    if said:
        summary["reservoir_warnings"] = said
    if table_now:
        write_table(csv_out, table)
    else:
        summary["reservoir_table"] = table
    if log:
        log("reservoir: {} breach, peak {:.1f} m3/s at {:.2f} h, {:.0f} m3 out over {} cells{}"
            .format(br.mode, summary["reservoir_peak_m3s"], summary["reservoir_peak_h"],
                    vol_out, len(cells), "; " + "; ".join(br.source) if br.source else ""))
    return par_out, summary
