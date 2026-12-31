"""Boann's time-sampled products: what the engines hand over every `sampleint` seconds of
simulated time while `boann run` asks for standalone products (outputs.ACTIVE is set).

* Threshold time maps for each depth in `arrival_depths` (default 0.001 0.3 0.6 m): arrival (first
  sample at or over the depth), duration (time at or over it) and recession (first sample back
  under it after the last one over; NODATA while still over at the end), in hours.
* A CF NetCDF of depth, water surface and x / y velocity every `ncint` seconds, with the peak grids
  (outputs "nc").
* Point gauges (`pointfile`: name, x, y per line) with depth, water surface, velocity and speed.
* Flow lines (`flowlines`: GeoJSON LineStrings, or text lines `name x1 y1 x2 y2 ...`) with the
  discharge across each, positive from the line's left to its right as drawn.

Sampling reads the engine's state between steps: it never shortens a step, so no result of the
engine moves, not even the rounding of its mass log. FV1, FV2 and DG2 are read at the first batch end at
or after each sampleint, which is the sample's time, so the times in their products are good to the
larger of sampleint and one batch (64 steps). A batch of ACC (64 steps) or NIT (256) halts for each
sample due on its way and goes on with its totals running, which moves no result either: their times
are good to sampleint and the step that reaches it. The largest gap between samples is in run.json as
sampling.largest_gap_s. The engine's own arrival grid (depth over 1 mm) is exact to the step.
"""
import json
import math
import os
import re

import numpy as np

from . import outputs

DEFAULT_THRESHOLDS = (0.001, 0.3, 0.6)          # m
DEFAULT_SAMPLEINT = 60.0                        # s
FR_SHOWN, GRAVITY = 2.0, 9.81                   # kernels_acc9.metal A9_FR_SHOWN; m/s2
VEL_DEPTH = 0.01                                # m: no velocity in shallower water
FRAME_TARGET = 96                               # default NetCDF frames over the run


def _num(par, key, default):
    v = par.get(key)
    if v in (None, True, ""):
        return default
    return float(v)


def past(nxt, step, t):
    """The first of nxt, nxt + step, ... past t. Added up one by one (the sample times rest on that
    sum's rounding) but for a step so short that t is over ten thousand of them away."""
    lim = t + 1e-9 * max(1.0, t)
    if lim - nxt > 1e4 * step:
        nxt += step * (math.floor((lim - nxt) / step) - 1.0)
    while nxt <= lim:
        nxt += step
    return nxt


def _path(base, v):
    return v if os.path.isabs(v) else os.path.join(base, v)


def _is_number(s):
    try:
        float(s)
    except ValueError:
        return False
    return True


def read_points(path):
    """[(name, x, y)] from a text / CSV file of `name, x, y` lines (a header line is skipped)."""
    pts = []
    first = True                            # no row read yet: only that one may be a header
    with open(path, encoding="utf-8-sig") as f:
        for k, line in enumerate(f):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            p = [s for s in re.split(r"[,\s;]+", line) if s]
            was_first, first = first, False
            try:
                x, y = float(p[-2]), float(p[-1])
            except (ValueError, IndexError):
                # a header: the first row, when neither of its last two fields is a number
                # (name,x,y). A first row with one coordinate that does not read is a point with
                # a slip in it; it was dropped as a header and its gauge was missing without a
                # word (16.2.1)
                if not was_first or any(_is_number(s) for s in p[-2:]):
                    raise ValueError("{} line {}: expected name, x, y".format(path, k + 1))
                continue
            name = " ".join(p[:-2]) or "p{}".format(len(pts) + 1)
            pts.append((name, x, y))
    return pts


def read_lines(path):
    """[(name, [(x, y), ...])] from GeoJSON (LineString / MultiLineString features, name from the
    'name' property) or text lines `name x1 y1 x2 y2 ...`."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    out = []
    if text.lstrip().startswith("{"):
        gj = json.loads(text)
        feats = gj.get("features", [gj]) if gj.get("type") == "FeatureCollection" else [gj]
        for i, ft in enumerate(feats):
            try:
                g = ft.get("geometry", ft)
                name = str((ft.get("properties") or {}).get("name") or "line{}".format(i + 1))
                parts = [g["coordinates"]] if g["type"] == "LineString" else (
                    g["coordinates"] if g["type"] == "MultiLineString" else None)
                if parts is None:
                    raise ValueError("{}: feature {} is a {}, not a line".format(path, i + 1,
                                                                                 g["type"]))
                for j, part in enumerate(parts):
                    out.append((name if len(parts) == 1 else "{}_{}".format(name, j + 1),
                                [(float(c[0]), float(c[1])) for c in part]))
            except (AttributeError, IndexError, KeyError, TypeError):
                raise ValueError("{}: feature {} has no line geometry".format(path, i + 1))
        return out
    for k, line in enumerate(text.splitlines()):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        p = line.split()
        nums = p[1:]
        if len(nums) < 4 or len(nums) % 2:
            raise ValueError("{} line {}: expected name x1 y1 x2 y2 ...".format(path, k + 1))
        xy = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums), 2)]
        out.append((p[0], xy))
    return out


class Tracker(object):
    """Samples one run. grid: (ny, nx) cells of dx from (xll, yll), row 0 north; z: the bed
    the run starts from (for the water surface; sample() takes a breached one); valid: cells in the domain."""

    def __init__(self, par, base, root, ny, nx, xll, yll, dx, z, valid, sim, saveint, products,
                 frames=()):
        self.root = root
        self.ny, self.nx, self.xll, self.yll, self.dx = ny, nx, xll, yll, dx
        self.ytop = yll + ny * dx
        self.z = np.asarray(z, np.float64)
        self.valid = np.asarray(valid, bool)
        self.sim = float(sim)
        self.crs = outputs.case_crs(par, base)
        self.products = set(products)

        def interval(v):
            """0, and longer than the run, is no interval: the default (deckwords.unread says so in
            run.json). One sample, at t = 0, left the whole flood out of the maps."""
            return v if v <= self.sim else 0.0
        self.dt = max(interval(_num(par, "sampleint", 0.0)) or
                      (DEFAULT_SAMPLEINT if DEFAULT_SAMPLEINT <= self.sim else
                       self.sim / FRAME_TARGET), 1e-6)
        self.thresholds = outputs.parse_list(par.get("arrival_depths"), DEFAULT_THRESHOLDS)
        if not self.thresholds:
            raise ValueError("arrival_depths {}: no depth in it".format(par.get("arrival_depths")))
        # a depth under `reach` is under every threshold, in float32 and in float64
        low = min((d for d in self.thresholds if d == d), default=math.inf)
        low = min(low, float(np.finfo(np.float32).max))
        self.reach = float(np.nextafter(np.float32(low), np.float32(-np.inf)))
        self.next_t = 0.0
        self.t_prev = None
        self.over_prev = None           # bool per threshold: over it at the last sample
        self.box = None                 # (rows, cols) slices round every cell over_prev marks
        n = (len(self.thresholds), ny, nx)
        self.arr = np.full(n, np.nan)
        self.last_over = np.full(n, np.nan)
        self.rec = np.full(n, np.nan)
        self.dur = np.zeros(n)
        self.samples = 0
        self.gap_max = 0.0
        self.since = 0.0                # the samples begin here: later when a resume had none
        self.nc_since = 0.0             # and the NetCDF's frames
        self.written = []
        # point gauges and flow lines, read before the NetCDF: a bad file stops the run here, with
        # no file open
        self.points = []
        if par.get("pointfile") not in (None, True, ""):
            for name, x, y in read_points(_path(base, par["pointfile"])):
                r, c = self._cell(x, y, "point " + name)
                self.points.append((name, r, c))
        self.point_rows = []
        self.line_xy = []
        if par.get("flowlines") not in (None, True, ""):
            self.line_xy = read_lines(_path(base, par["flowlines"]))
        self.set_face_grid(ny, nx, dx)
        self.line_rows = []
        # NetCDF frames
        self.checkpointed = False       # True once a restart file of this run counts its frames
        self.nc = None
        if "nc" in self.products:
            si = float(saveint) if saveint and 0.0 < float(saveint) <= self.sim else None
            # over 0, as self.dt is, or the next frame would never come (Boann audit L7)
            self.ncint = max(interval(_num(par, "ncint", 0.0)) or si or
                             max(self.dt, self.sim / FRAME_TARGET), 1e-6)
            self.next_frame = 0.0
            self.nc_path = root + "_results.nc"
            fixed = [(name, units, desc, None) for ext, name, units, desc in outputs.GRIDS
                     if not ext.startswith(".coarse") and ext != ".bed"]
            self.nc = outputs.NetcdfFrames(
                self.nc_path, nx, ny, xll, yll, dx, self.crs,
                frame_vars=[("depth", "m", "water depth", None),
                            ("wse", "m", "water surface elevation", None),
                            ("u", "m/s", "velocity, east component", None),
                            ("v", "m/s", "velocity, north component", None)],
                fixed_vars=fixed, resume=len(frames), sums=frames)
            self.nc_fixed = fixed

    # -- geometry ----------------------------------------------------------------------------
    def _cell(self, x, y, what):
        c = int(math.floor((x - self.xll) / self.dx))
        r = int(math.floor((self.ytop - y) / self.dx))
        if not (0 <= r < self.ny and 0 <= c < self.nx) or not self.valid[r, c]:
            raise ValueError("{} ({:g}, {:g}) is not on a cell of the grid".format(what, x, y))
        return r, c

    def set_face_grid(self, ny, nx, dx):
        """The grid whose faces the engine hands to sample() (a sub-grid solver's coarse grid,
        sharing this grid's north-west corner); flow lines are snapped to its cell edges."""
        self.fny, self.fnx, self.fdx = int(ny), int(nx), float(dx)
        self.lines = [(name,) + self._line_faces(name, xy) for name, xy in self.line_xy]

    def _line_faces(self, name, xy):
        """The line snapped to cell edges of the face grid: a staircase of unit edges from
        corner to corner. Returns (x-face rows, x-face cols, x signs, y-face rows, y-face cols,
        y signs): the line's discharge is sum(sign * q) * dx over those faces, positive from the
        line's left to its right as drawn."""
        ny, nx, dx = self.fny, self.fnx, self.fdx
        corners = []
        for x, y in xy:
            i = int(round((x - self.xll) / dx))
            j = int(round((self.ytop - y) / dx))
            if not (0 <= i <= nx and 0 <= j <= ny):
                raise ValueError("flow line {} leaves the grid".format(name))
            corners.append((i, j))
        path = [corners[0]]
        for (i0, j0), (i1, j1) in zip(corners[:-1], corners[1:]):
            i, j = i0, j0
            di, dj = i1 - i0, j1 - j0
            while (i, j) != (i1, j1):
                # step along the axis that keeps the path nearest the straight segment
                cand = []
                if i != i1:
                    cand.append((i + (1 if di > 0 else -1), j))
                if j != j1:
                    cand.append((i, j + (1 if dj > 0 else -1)))
                i, j = min(cand, key=lambda p: abs((p[0] - i0) * dj - (p[1] - j0) * di))
                if len(path) > 1 and path[-2] == (i, j):
                    path.pop()                                     # no doubling back
                else:
                    path.append((i, j))
        xr, xc, xs, yr, yc, ys = [], [], [], [], [], []
        for (i0, j0), (i1, j1) in zip(path[:-1], path[1:]):
            if i0 == i1:
                # vertical edge on column line i0, between rows min(j)..: an x face
                r = min(j0, j1)
                c = i0
                north = j1 < j0                   # j grows southward
                # right-hand normal of a northward edge points east: + qx
                if 0 <= r < ny and 0 <= c <= nx:
                    xr.append(r)
                    xc.append(c)
                    xs.append(1.0 if north else -1.0)
            else:
                r = j0
                c = min(i0, i1)
                east = i1 > i0
                # right-hand normal of an eastward edge points south: + qy (positive south)
                if 0 <= r <= ny and 0 <= c < nx:
                    yr.append(r)
                    yc.append(c)
                    ys.append(1.0 if east else -1.0)
        if not xr and not yr:
            raise ValueError("flow line {} crosses no cell edge".format(name))
        a = lambda v, t: np.asarray(v, t)       # noqa: E731
        return (a(xr, int), a(xc, int), a(xs, float), a(yr, int), a(yc, int), a(ys, float))

    # -- sampling ----------------------------------------------------------------------------
    def due(self, t):
        return t >= self.next_t - 1e-9 * max(1.0, t)

    def _frame_due(self, t):
        return self.nc is not None and t >= self.next_frame - 1e-9 * max(1.0, t)

    def needs(self, t):
        """(velocities, faces): which of them sample() reads at time t. An engine need not work
        out the others (None will do)."""
        return bool(self.points) or self._frame_due(t), bool(self.lines)

    def _over_box(self, h):
        """(rows, cols) slices round every cell of h that may be at or over a threshold; None when
        there is none."""
        if not self.reach > 0.0:                # a threshold of 0 or less: dry cells are over it
            return slice(0, self.ny), slice(0, self.nx)
        return _box(h >= self.reach)

    def _sample_maps(self, t, h):
        """The threshold time maps. A cell under every threshold now and at the last sample keeps
        its values, so only the box round the others is worked on."""
        first = self.t_prev is None
        span = 0.0 if first else t - self.t_prev
        self.gap_max = max(self.gap_max, span)
        if self.over_prev is None:
            self.over_prev = np.zeros((len(self.thresholds), self.ny, self.nx), bool)
        now = self._over_box(h)
        b = _join(now, self.box)
        self.box = now
        if b is None:
            return
        hb = np.where(self.valid[b], np.asarray(h[b], np.float64), 0.0)
        for i, d in enumerate(self.thresholds):
            over = hb >= d
            prev = self.over_prev[i][b]         # views: what is written below lands in the maps
            arr, rec = self.arr[i][b], self.rec[i][b]
            if not first:
                self.dur[i][b] += span * 0.5 * (over.astype(np.float64) + prev)
                rec[prev & ~over] = t
            arr[over & np.isnan(arr)] = t
            self.last_over[i][b][over] = t
            rec[over] = np.nan
            prev[...] = over

    def sample(self, t, h, u=None, v=None, faces=None, z=None):
        """h: depth (m); u, v: velocity east / north (m/s), all (ny, nx) on this grid. faces:
        (qx, qy) unit discharges (m2/s) on the face grid's faces, qx (ny, nx + 1) positive
        east, qy (ny + 1, nx) positive south: the engine's own fluxes, which the flow lines
        sum so their discharge is the water the engine moves. z: the bed at this time where it
        is no longer the run's first one (an in-terrain breach cuts it down); the water surface
        of this sample stands on it (16.1.6: it stood on the uncut bed, too high by the cut).
        u, v and faces may be None when needs(t) says they are not read; z is read with u and v.
        Nothing handed over is kept or written to."""
        h = np.asarray(h)
        self._sample_maps(t, h)
        self.t_prev = t
        self.samples += 1
        frame = self._frame_due(t)
        if frame or self.points:
            if u is None or v is None:
                raise ValueError("point gauges and NetCDF frames need the engine's velocities")
            bed = self.z if z is None else np.asarray(z, np.float64)
            h = np.where(self.valid, np.asarray(h, np.float64), 0.0)
            u = np.where(h > VEL_DEPTH, np.asarray(u, np.float64), 0.0)
            v = np.where(h > VEL_DEPTH, np.asarray(v, np.float64), 0.0)
        if frame:
            self.nc.add(t, {"depth": np.where(self.valid, h, np.nan),
                            "wse": np.where(self.valid & (h > outputs.DRY), bed + h, np.nan),
                            "u": np.where(self.valid, u, np.nan),
                            "v": np.where(self.valid, v, np.nan)})
            self.next_frame = past(self.next_frame, self.ncint, t)
        if self.points:
            row = [t]
            for _name, r, c in self.points:
                hh = h[r, c]
                row += [hh, bed[r, c] + hh if hh > outputs.DRY else np.nan, u[r, c], v[r, c],
                        math.hypot(u[r, c], v[r, c])]
            self.point_rows.append(row)
        if self.lines:
            if faces is None:
                raise ValueError("flow lines need the engine's face discharges")
            qx, qy = np.asarray(faces[0]), np.asarray(faces[1])
            row = [t]
            for _name, xr, xc, xs, yr, yc, ys in self.lines:
                row.append((float(np.sum(xs * qx[xr, xc].astype(np.float64)))
                            + float(np.sum(ys * qy[yr, yc].astype(np.float64)))) * self.fdx)
            self.line_rows.append(row)
        self.next_t = past(self.next_t, self.dt, t)

    # -- restart files -----------------------------------------------------------------------
    def flush(self):
        if self.nc is not None and self.nc.f is not None:
            self.nc.f.flush()

    def state(self):
        st = {"arr": self.arr, "last_over": self.last_over, "rec": self.rec, "dur": self.dur,
              "scalars": np.asarray([self.next_t, np.nan if self.t_prev is None else self.t_prev,
                                     self.samples, self.gap_max,
                                     getattr(self, "next_frame", 0.0), self.since, self.nc_since],
                                    np.float64),
              "frame_sums": np.asarray(self.nc.sums if self.nc is not None else [], np.uint32)}
        if self.over_prev is not None:
            st["over_prev"] = self.over_prev.astype(np.float64)     # as before 16.1.8
        if self.point_rows:
            st["point_rows"] = np.asarray(self.point_rows, np.float64)
        if self.line_rows:
            st["line_rows"] = np.asarray(self.line_rows, np.float64)
        return st

    def restore(self, st, t):
        """Go on from the state st of a restart file for time t. False when it holds none (the run
        that wrote it did not sample): the samples then begin at t, and run.json says so."""
        if not st:
            self.since = self.nc_since = t
            return False
        self.arr, self.last_over = st["arr"].copy(), st["last_over"].copy()
        self.rec, self.dur = st["rec"].copy(), st["dur"].copy()
        sc = st["scalars"]
        self.next_t = float(sc[0])
        self.t_prev = None if np.isnan(sc[1]) else float(sc[1])
        self.samples, self.gap_max = int(sc[2]), float(sc[3])
        self.over_prev = st["over_prev"].astype(bool) if "over_prev" in st else None
        self.box = None if self.over_prev is None else _box(self.over_prev.any(axis=0))
        self.point_rows = [list(r) for r in st["point_rows"]] if "point_rows" in st else []
        self.line_rows = [list(r) for r in st["line_rows"]] if "line_rows" in st else []
        self.since = float(sc[5])
        if self.nc is not None:
            self.next_frame = float(sc[4])
            self.nc.unfinish()
            self.nc_since = float(sc[6]) if self.nc.resumed else t
        return True

    def warnings(self):
        """What the products miss of the run before a restart, for run.json."""
        w = []
        what = []
        if "tif" in self.products:
            what.append("arrival, duration and recession maps (arrivals before {0:g} s read as "
                        "{0:g} s, durations are too short)".format(self.since))
        if "csv" in self.products and (self.points or self.lines):
            what.append("points and flow lines (earlier peaks are missing)")
        if self.since > 0.0 and what:
            w.append("the run was resumed at {:g} s from a restart file without samples (the run "
                     "that wrote it was not asked for these products), so nothing of the time "
                     "before is in its {}. Run the case from the start for whole ones; the engine's "
                     "own grids (peak depth, arrival_time) are whole".format(
                         self.since, " and its ".join(what)))
        if self.nc is not None and self.nc_since > 0.0:
            w.append("{} lacks the frames before {:g} s, where the run was resumed: the run before "
                     "it wrote no NetCDF. Its peak grids are whole".format(
                         os.path.basename(self.nc_path), self.nc_since))
        return w

    # -- results -----------------------------------------------------------------------------
    def finish(self, root=None):
        """Write the products; returns {"outputs_written": [...], "netcdf_path": ...}."""
        root = root or self.root
        begin = {}                      # {a product that misses the time before: that time}
        out = {"outputs_written": self.written, "sample_interval_s": self.dt,
               "samples": self.samples, "sample_gap_max_s": self.gap_max}
        if self.warnings():
            out["resume_warnings"] = self.warnings()
        part = " (from {:g} s on only)".format(self.since) if self.since > 0.0 else ""
        hours = lambda a: np.where(np.isfinite(a), a / 3600.0, np.nan)     # noqa: E731
        if "tif" in self.products:
            for i, d in enumerate(self.thresholds):
                tag = "{:g}m".format(d)
                ok = self.valid
                dur = np.where(ok & np.isfinite(self.arr[i]), self.dur[i] / 3600.0, np.nan)
                for name, a, desc in (
                        ("arrival", hours(self.arr[i]), "first time depth >= {:g} m".format(d)),
                        ("duration", dur, "time with depth >= {:g} m".format(d)),
                        ("recession", hours(self.rec[i]),
                         "time depth fell back under {:g} m for the last time".format(d))):
                    p = "{}_{}_{}.tif".format(root, name, tag)
                    outputs.write_geotiff(p, np.where(ok, a, np.nan), self.xll, self.yll,
                                          self.dx, self.crs, units="h", description=desc + part,
                                          metadata={"sample_interval_s": self.dt})
                    self.written.append(p)
        if self.points and "csv" in self.products:
            p = root + "_points.csv"
            cols = ["time_s"]
            for name, _r, _c in self.points:
                cols += ["{}_{}".format(name, q) for q in ("depth_m", "wse_m", "u_ms", "v_ms",
                                                            "speed_ms")]
            _write_csv(p, cols, self.point_rows)
            self.written.append(p)
        if self.lines and "csv" in self.products:
            p = root + "_flowlines.csv"
            _write_csv(p, ["time_s"] + ["{}_q_m3s".format(L[0]) for L in self.lines],
                       self.line_rows)
            self.written.append(p)
        if self.since > 0.0:
            begin.update((p, self.since) for p in self.written)
        if self.nc is not None:
            fixed = {}
            old = outputs.left_over(root, outputs.EARLIER)
            for ext, name, _u, _d in outputs.GRIDS:
                if any(f[0] == name for f in self.nc_fixed) and os.path.isfile(root + ext) and \
                        os.path.basename(root) + ext not in old:
                    g = outputs.read_grid(root + ext)[0]
                    if g.shape == (self.ny, self.nx):
                        fixed[name] = g
            self.nc.close(fixed)
            self.written.append(self.nc_path)
            out["netcdf_path"] = self.nc_path
            if self.nc_since > 0.0:
                begin[self.nc_path] = self.nc_since
        if begin:
            out["outputs_begin_s"] = begin
        return out

    def abort(self):
        """Failure or cancel path: drop any open NetCDF handle without writing the fixed grids.
        A frame file is only complete once ``finish`` has written the fixed grids and the record
        count, so one left open here reads as empty, its peak grids no data. For a file this run CREATED, remove it, so an
        aborted run leaves no result that looks finished. For a file this run RESUMED (reopened
        from a restart checkpoint, ``resumed`` True), or one a restart file of this run already
        counts frames of (``checkpointed``, Boann 14.16.1), keep it: the next resume continues
        from those frames -- removing it would destroy recoverable progress on a cancel/error
        after a checkpoint (Boann audit 2026-12-15). Safe to call when
        nothing was opened or after ``finish`` (which clears the handle)."""
        nc = getattr(self, "nc", None)
        if nc is None:
            return
        nc._new = None                  # a file not made yet is never made
        f = getattr(nc, "f", None)
        if f is None:
            return                      # not made, or closed by finish(): a real product
        try:
            f.close()
        except OSError:
            pass
        nc.f = None
        if getattr(nc, "resumed", False) or getattr(self, "checkpointed", False):
            return                      # a restart file counts frames this file holds: keep it
        p = getattr(nc, "path", None)
        if p:
            try:
                os.remove(p)
            except OSError:
                pass


def _box(mask):
    """(rows, cols) slices round the True cells of a 2-D mask, None when it has none."""
    r = np.flatnonzero(mask.any(axis=1))
    if not r.size:
        return None
    rows = slice(int(r[0]), int(r[-1]) + 1)
    c = np.flatnonzero(mask[rows].any(axis=0))
    return rows, slice(int(c[0]), int(c[-1]) + 1)


def _join(a, b):
    """The box round two boxes (None: no cells)."""
    if a is None or b is None:
        return b if a is None else a
    return tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(a, b))


def _write_csv(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if (isinstance(v, float) and not math.isfinite(v))
                             else "{:.6g}".format(v) if k else "{:.3f}".format(v)
                             for k, v in enumerate(r)) + "\n")


def for_run(par_path, ny, nx, xll, yll, dx, z, valid, sim, saveint, frames=()):
    """A Tracker when `boann run` asked for products (outputs.ACTIVE), else None. frames: the checksums
    of the NetCDF frames the restart file it resumes from counts (restart.frame_sums)."""
    if outputs.ACTIVE is None:
        return None
    from .deckio import read_par
    par = read_par(par_path)
    base = os.path.dirname(os.path.abspath(par_path))
    root = os.path.join(base, str(par.get("dirroot", "results")), str(par.get("resroot", "run")))
    want = set(outputs.ACTIVE)
    needs = want & {"tif", "nc"} or par.get("pointfile") or par.get("flowlines")
    if not needs:
        return None
    return Tracker(par, base, root, ny, nx, xll, yll, dx, z, valid, sim, saveint, want, frames)


def _shown(v, h, eta, n, dx, axis):
    """Velocity component v along axis (positive toward a higher index) as ACC and NIT show it (Boann
    17.0.7; why: kernels_acc9.metal a9_shown): at most FR_SHOWN times the wave speed, or the Manning
    speed where the surface falls along v on both sides of the cell. eta: level, NaN off the DEM."""
    fall = np.nan_to_num(-np.diff(eta, axis=axis)) / dx
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 1)
    fall = np.pad(fall, pad)                        # level with the cell past the grid's edge
    a, b = (fall[:-1], fall[1:]) if axis == 0 else (fall[:, :-1], fall[:, 1:])
    s = np.maximum(np.where(v > 0.0, np.minimum(a, b), np.minimum(-a, -b)), 0.0)
    rough = n > 0.0                                 # without friction nothing bounds the speed
    steady = h ** (2.0 / 3.0) * np.sqrt(s) / np.where(rough, n, 1.0)
    top = np.maximum(FR_SHOWN * np.sqrt(GRAVITY * h), steady)
    return np.where(rough, np.clip(v, -top, top), v)


def cell_velocity(qx, qy, h, depth=VEL_DEPTH, surface=None):
    """East / north velocity at cell centres from face unit discharges: qx (ny, nx + 1) east
    positive, qy (ny + 1, nx) positive toward increasing row (south). surface: (water level, NaN off
    the DEM; Manning n; cell size; the depth the bound goes by) holds each component to what the peak
    speed map shows (_shown)."""
    qx = np.asarray(qx, np.float64)
    qy = np.asarray(qy, np.float64)
    h = np.asarray(h, np.float64)
    qe = 0.5 * (qx[:, :-1] + qx[:, 1:])
    qs = 0.5 * (qy[:-1, :] + qy[1:, :])
    wet = h > depth
    hs = np.where(wet, h, 1.0)
    u, vs = np.where(wet, qe / hs, 0.0), np.where(wet, qs / hs, 0.0)
    if surface is not None:
        eta, n, dx, deep = surface
        u, vs = (_shown(v, np.maximum(deep, 0.0), eta, n, dx, ax) for v, ax in ((u, 1), (vs, 0)))
    return u, -vs
