"""NIT sub-grid local inertial: the float64 NumPy reference step (Boann 9.0.0).

The source of truth the compiled kernels (kernels_nit.metal) are tested against. Written from the
Boann 9.0 clean-engine spec, sections "NIT sub-grid solver", "Dry cells, positivity and continuity",
"Boundaries" and "Time series, sources and step order", and from Segais's clean-room NIT
(segais/kernel), after Nithila Devi & Kuiry (2024) [N24], with the compound conveyance of
van Ormondt et al. (2025) [vO25] and the local-inertial update of Bates et al. (2010) [B10].

Grid (spec "Grid, state and constants"): cell (j, i), row 0 north; qx[j, i] is the face west of
cell (j, i), positive east, shape (ny, nx + 1); qy[j, i] the face north of cell (j, i), positive
south, shape (ny + 1, nx). Each cell holds one level eta and the volume V(eta) of its table.

Face update (spec, NIT "Face update"), between cells L and R (L west or north):
  eta_f = max(eta_L, eta_R) - d. Rule "slope" (default): d = half the fall of zmean from the
          upstream (higher-surface; L on a tie) cell to the downstream one, limited to
          [0, |eta_L - eta_R| / 2]. Rule "subedge": d = 0.
  d_k = max(eta_f - z_k, 0) over the r sub-edges; A = sum(d_k) dx_f; A <= 1e-9 m2 is dry (q = 0).
  h = A / dx;  K = sum(d_k^(5/3)) dx_f / dx [vO25];  S = (eta_R - eta_L) / dx;  n_f the face mean.
  q_new = (q - g h dt S) / (1 + g dt n_f^2 |q| h / K^2)            [B10 with the NIT conveyance]
No [A12] weighting and no H_MAX cap (spec decision 5). On a face wet across its width at one depth
h / K^2 = h^(-7/3): the ACC update with theta = 1.

Options (10.5.0, ported from Segais's clean-room NIT, segais #24 / #25; both off unless the deck asks):
  * theta_min > 0, adaptive theta blend: the q in the numerator is theta q + (1 - theta) q_nb, q_nb
    the old discharge of the parallel face one cell upstream by the sign of q, theta =
    1 - (dt / dx) min(|q| / h, sqrt(g h)) held at or above theta_min (de Almeida et al. 2012
    weighting, theta after Sridharan et al. 2020 as in [N24] Eq. 7-8). Friction keeps |q|.
  * slope_gate (lo, hi): the slope rule's drop d is multiplied by gate(|zmean_L - zmean_R| / dx),
    0 at or below bed slope lo, 1 at or above hi, linear between, so gentle faces fall back toward
    the subedge rule.
Conveyance ladders (13.1.0, off unless the tables carry them, nit_tables.conv_ladders): every
face's sum(d_k) and sum(d_k^(5/3)) come from its ladder (nit_tables.conv_lookup) instead of the
r sub-edges; the rest of the step is unchanged.

Spec gaps decided here (and reported to the spec owner):
  * K has a floor of 1e-10 m (Segais's value), so a face whose sub-edge depths underflow in float32
    cannot divide by zero. It changes nothing on any face deeper than about 1e-6 m.
  * The FREE and water-level edge face of a cell uses the cell's own n (spec "Boundaries": "Friction
    uses the cell's own n") and the cell's own outer sills; its level is max(eta_c, eta_g) with no
    slope drop (the ghost has the cell's own mean bed, so d = 0).
  * The cell speed for the time step and .maxVc counts an edge face at the cell's own level.
  * "The cell's bed" for NIT is zbed (the lowest sub-cell): FREE's ghost level when the inner
    neighbour is missing, and the water-level edge's "below the bed" outfall test.
  * The storage limit runs over inner faces only (an edge's ghost cell has no plan area).
"""
import numpy as np

from .nit_tables import conv_lookup

G = 9.81
H_DRY = 1e-3
H_VEL = 0.01
FILL = 1.25          # how much deeper than its cell a level edge's water is, to count in the step (outside)
A_DRY = 1e-9           # m2: a face with less wet area carries no flow
K_MIN = 1e-10          # m: conveyance-depth floor (see the gaps above)
CFL_MAX = 0.7

FACE_RULES = ("slope", "subedge")
RULE_CODE = {"slope": 0, "subedge": 1}

# edge kinds (spec "Edge kinds")
CLOSED, FREE, HFIX, HVAR = 0, 1, 2, 3
SIDES = ("N", "S", "W", "E")


def gate_weight(s0, lo, hi):
    """Bed-slope gate weight: 0 at or below bed slope lo, 1 at or above hi, linear between (a step
    at lo when hi <= lo). Works on scalars or arrays."""
    s0 = np.asarray(s0, np.float64)
    if hi <= lo:
        return np.where(s0 >= lo, 1.0, 0.0)
    return np.clip((s0 - lo) / (hi - lo), 0.0, 1.0)


def edge_index(side, k, nx, ny):
    """Position of edge cell k on a side in the edge arrays: N 0..nx-1, S nx.., W 2nx.., E 2nx+ny.."""
    return {"N": 0, "S": nx, "W": 2 * nx, "E": 2 * nx + ny}[side] + k


def series_at(series, t):
    """Linear interpolation, held at the end values outside the knots (spec "Time series")."""
    ts, vs = series
    if len(ts) == 0:
        return 0.0
    return float(np.interp(t, ts, vs))


def series_hat(series, c, w):
    """The series' mean under a hat centred on c, w either side: each straight piece by Simpson, exactly."""
    ts = np.asarray(series[0], np.float64)
    p = np.unique(np.concatenate([[c - w, c, c + w], ts[(ts > c - w) & (ts < c + w)]]))
    total = 0.0
    for a, b in zip(p[:-1], p[1:]):
        # the piece's line from two points inside it: a sudden step may stand at either end
        x = a + (b - a) * np.array([0.25, 0.75])
        v = [series_at(series, t) for t in x]
        t = np.array([a, 0.5 * (a + b), b])
        f = (1.0 - np.abs(t - c) / w) / w * (v[0] + (v[1] - v[0]) * (t - x[0]) / (x[1] - x[0]))
        total += (b - a) / 6.0 * (f[0] + 4.0 * f[1] + f[2])
    return total


def next_knot(series, t, eps=1e-9):
    """The first knot after t, or None."""
    ts = np.asarray(series[0], np.float64)
    k = ts[ts > t + eps]
    return float(k[0]) if k.size else None


class Model:
    """One NIT model state and its float64 step.

    tables   nit_tables.Tables
    ok       (ny, nx) bool, False = no-data cell (holds no water; every face touching it is 0)
    n        (ny, nx) Manning n per cell (sinuosity already folded in)
    series   [(t_s array, value array)]: every time series of the deck (QVAR q in m2/s, HVAR level m)
    points   [(j, i, kind, series index or None, value)] in deck order; kind "QVAR", "HFIX", "HVAR"
    ekind, elev, eser   edge arrays (length 2 (nx + ny), see edge_index): kind, HFIX level, series
    rain     None or (t_s, rate m/s): one rate over the grid
    """

    def __init__(self, tables, ok, n, series=(), points=(), ekind=None, elev=None, eser=None,
                 rain=None, face_rule="slope", cfl=0.7, dt_max=10.0, eta0=None, theta_min=0.0,
                 slope_gate=None, depth_floor=False):
        t = self.t = tables
        if face_rule not in FACE_RULES:
            raise ValueError("face rule must be one of {}".format(FACE_RULES))
        self.rule = face_rule
        self.theta_min = float(theta_min)
        self.gate = None if (slope_gate is None or face_rule != "slope") else \
            (float(slope_gate[0]), float(slope_gate[1]))
        self.floor = bool(depth_floor) and face_rule == "slope"
        self.ny, self.nx = t.nyc, t.nxc
        ny, nx = self.ny, self.nx
        self.ok = np.asarray(ok, bool)
        self.n = np.where(self.ok, np.asarray(n, np.float64), 0.0)
        self.series = [(np.asarray(a, np.float64), np.asarray(b, np.float64)) for a, b in series]
        self.points = list(points)
        ne = 2 * (nx + ny)
        self.ekind = np.zeros(ne, np.int64) if ekind is None else np.asarray(ekind, np.int64)
        self.elev = np.zeros(ne) if elev is None else np.asarray(elev, np.float64)
        self.eser = np.full(ne, -1, np.int64) if eser is None else np.asarray(eser, np.int64)
        self.rain = None if rain is None else (np.asarray(rain[0], np.float64),
                                               np.asarray(rain[1], np.float64))
        self.alpha = min(float(cfl), CFL_MAX)
        self.dt_max = float(dt_max)
        self.eta = np.where(self.ok, t.zbed if eta0 is None else np.maximum(eta0, t.zbed), t.zbed)
        self.V = np.where(self.ok, t.volume(self.eta), 0.0)
        self.qx = np.zeros((ny, nx + 1))
        self.qy = np.zeros((ny + 1, nx))
        self.time = 0.0
        self.vol_in = self.vol_out = self.vol_rain = self.vol_clipped = 0.0
        self.V0 = self.volume()

    # -- geometry --------------------------------------------------------------------------

    def volume(self):
        return float(np.sum(np.where(self.ok, self.V, 0.0)))

    def _drop(self, eL, eR, zL, zR):
        if self.rule != "slope":
            return np.zeros_like(eL)
        d = np.where(eL >= eR, 0.5 * (zL - zR), 0.5 * (zR - zL))
        cap = 0.5 * np.abs(eL - eR)
        d = np.where(d > cap, cap, d)
        d = np.where(d > 0.0, d, 0.0)
        if self.gate is not None:
            d = d * gate_weight(np.abs(zL - zR) / self.t.dx, *self.gate)
        return d

    def _floor(self, d, eL, eR, hL, hR, sill, top):
        """With the depth floor on (nitfloor 1, 13.2.0): the drop held so the face's depth over its
        mean sill stays at least the upstream (higher-surface, L on a tie) cell's mean depth
        V / dx^2 (kernels_nit.metal nit_face_level). Both means leave out what lies outside the grid
        (Tables.wall). Off: d unchanged."""
        if not self.floor:
            return d
        up = sill < self.t.wall
        sm = np.cumsum(np.where(up, sill, 0.0), axis=-1)[..., -1] / np.maximum(up.sum(axis=-1), 1)
        hu = np.where(eL >= eR, hL, hR)
        dm = np.maximum(top - (sm + hu), 0.0)
        return np.where((d > 0.0) & (d > dm), dm, d)

    def _mean_depth(self):
        """Each cell's water over its plan area inside the grid."""
        t = self.t
        n = np.maximum((t.s < t.wall).sum(axis=-1), 1)
        return self.V / (t.dx * t.dx * (n / t.m))

    def _inner_x(self, eta):
        """(face (A, h, K), wet top level max(eL, eR)) on the inner x faces 1..nx-1."""
        t = self.t
        eL, eR = eta[:, :-1], eta[:, 1:]
        top = np.maximum(eL, eR)
        drop = self._drop(eL, eR, t.zmean[:, :-1], t.zmean[:, 1:])
        hc = self._mean_depth() if self.floor else self.V
        ef = top - self._floor(drop, eL, eR, hc[:, :-1], hc[:, 1:], t.sx[:, 1:-1, :], top)
        return self._face(ef, t.sx[:, 1:-1, :], None if t.cx is None else t.cx[:, 1:-1, :]), top

    def _inner_y(self, eta):
        t = self.t
        eL, eR = eta[:-1, :], eta[1:, :]
        top = np.maximum(eL, eR)
        drop = self._drop(eL, eR, t.zmean[:-1, :], t.zmean[1:, :])
        hc = self._mean_depth() if self.floor else self.V
        ef = top - self._floor(drop, eL, eR, hc[:-1, :], hc[1:, :], t.sy[1:-1, :, :], top)
        return self._face(ef, t.sy[1:-1, :, :], None if t.cy is None else t.cy[1:-1, :, :]), top

    def _face(self, ef, sill, lad):
        """(A, h, K) of faces at levels ef: from the sub-edges, or from the ladders when on."""
        if lad is None:
            return self._hk(np.maximum(ef[..., None] - sill, 0.0))
        t = self.t
        sd, sk = conv_lookup(lad, ef)
        A = sd * t.dxf
        K = np.maximum(sk * t.dxf / t.dx, K_MIN)
        return A, A / t.dx, K

    def _hk(self, d):
        """(wet area A, mean depth h, conveyance depth K) of faces with sub-edge depths d."""
        t = self.t
        A = np.cumsum(d, axis=-1)[..., -1] * t.dxf
        K = np.maximum(np.cumsum(d ** (5.0 / 3.0), axis=-1)[..., -1] * t.dxf / t.dx, K_MIN)
        return A, A / t.dx, K

    def _q(self, q, hk, S, nf, dt, q_up=None, q_dn=None):
        A, h, K = hk
        qb = q
        if self.theta_min > 0.0 and q_up is not None:       # inner faces only
            hs = np.where(A > A_DRY, h, 1.0)
            c = np.minimum(np.abs(q) / hs, np.sqrt(G * hs))
            th = np.maximum(1.0 - dt / self.t.dx * c, self.theta_min)
            qb = th * q + (1.0 - th) * np.where(q >= 0.0, q_up, q_dn)
        # friction on the NEW discharge, q (1 + c |q|) = num solved exactly (13.0.0)
        num = qb - G * h * dt * S
        c = G * dt * nf * nf * h / (K * K)
        qn = 2.0 * num / (1.0 + np.sqrt(1.0 + 4.0 * c * np.abs(num)))
        return np.where(A > A_DRY, qn, 0.0)

    # -- edges -----------------------------------------------------------------------------

    def _edge_cells(self, side):
        """(rows, cols, sills (k, r), inner rows, inner cols, outward sign) of a side's edge cells."""
        t, ny, nx = self.t, self.ny, self.nx
        if side == "N":
            j, i = np.zeros(nx, int), np.arange(nx)
            return j, i, t.sy[0], np.minimum(j + 1, ny - 1), i, -1.0
        if side == "S":
            j, i = np.full(nx, ny - 1), np.arange(nx)
            return j, i, t.sy[ny], np.maximum(j - 1, 0), i, 1.0
        if side == "W":
            j, i = np.arange(ny), np.zeros(ny, int)
            return j, i, t.sx[:, 0], j, np.minimum(i + 1, nx - 1), -1.0
        j, i = np.arange(ny), np.full(ny, nx - 1)
        return j, i, t.sx[:, nx], j, np.maximum(i - 1, 0), 1.0

    def _edge_lad(self, side):
        """The conveyance ladders of a side's edge faces, or None (off)."""
        t = self.t
        if t.cx is None:
            return None
        return {"N": t.cy[0], "S": t.cy[self.ny], "W": t.cx[:, 0], "E": t.cx[:, self.nx]}[side]

    def _edge_faces(self, eta, q_prev, side, dt, levels):
        """New discharge (east/south positive) of one side's edge faces."""
        t = self.t
        j, i, sill, jn, inn, sgn = self._edge_cells(side)
        k0 = edge_index(side, 0, self.nx, self.ny)
        kind = self.ekind[k0:k0 + len(j)]
        lev = levels[k0:k0 + len(j)]
        ec = eta[j, i]
        one_wide = (self.nx == 1) if side in ("W", "E") else (self.ny == 1)
        inner_ok = self.ok[jn, inn] & (not one_wide)
        ein = np.where(inner_ok, eta[jn, inn], t.zbed[j, i])
        eg = np.where(kind == FREE, ec - np.abs(ec - ein), lev)
        ef = np.maximum(ec, eg)
        qo_prev = sgn * q_prev                                   # outward previous discharge
        q0 = np.where(kind == FREE, np.abs(qo_prev), qo_prev)
        S = (eg - ec) / t.dx                                     # outward surface slope
        qo = self._q(q0, self._face(ef, sill, self._edge_lad(side)), S, self.n[j, i], dt)
        out_only = (kind == FREE) | (lev < t.zbed[j, i])
        qo = np.where(out_only & (qo < 0.0), 0.0, qo)
        qo = np.where((kind != CLOSED) & self.ok[j, i], qo, 0.0)
        return sgn * qo

    # -- one step ---------------------------------------------------------------------------

    def cell_speed(self):
        """(u_x, u_y) per cell: the larger |q| / h_f of each axis's two faces, faces with
        h_f <= H_VEL counting 0 (spec "Outputs and maxima" / "Time step")."""
        eta = self.eta
        ny, nx = self.ny, self.nx
        ux = np.zeros((ny, nx))
        uy = np.zeros((ny, nx))

        def spd(q, hk):
            _A, h, _K = hk
            out = np.zeros(q.shape)
            np.divide(np.abs(q), h, out=out, where=h > H_VEL)
            return out
        if nx > 1:
            hk, _top = self._inner_x(eta)
            v = spd(self.qx[:, 1:-1], hk)
            v = np.where(self.ok[:, :-1] & self.ok[:, 1:], v, 0.0)
            ux[:, :-1] = np.maximum(ux[:, :-1], v)
            ux[:, 1:] = np.maximum(ux[:, 1:], v)
        if ny > 1:
            hk, _top = self._inner_y(eta)
            v = spd(self.qy[1:-1, :], hk)
            v = np.where(self.ok[:-1, :] & self.ok[1:, :], v, 0.0)
            uy[:-1, :] = np.maximum(uy[:-1, :], v)
            uy[1:, :] = np.maximum(uy[1:, :], v)
        # edge faces at the cell's own level
        for side, q, a in (("W", self.qx[:, 0], ux), ("E", self.qx[:, nx], ux),
                           ("N", self.qy[0, :], uy), ("S", self.qy[ny, :], uy)):
            j, i, sill, _jn, _in, _s = self._edge_cells(side)
            hk = self._face(eta[j, i], sill, self._edge_lad(side))
            a[j, i] = np.maximum(a[j, i], np.where(self.ok[j, i], spd(q, hk), 0.0))
        return ux, uy

    def depth(self):
        return np.where(self.ok, np.maximum(self.eta - self.t.zbed, 0.0), 0.0)

    def outside(self):
        """(wave speed, storage rate) of the water outside the level edges, over the cells it is about
        to fill: those it stands over FILL times as deep as (17.0.2; kernels_nit.metal k_track_nit,
        and why: kernels_acc9.metal a9_outside). The level is the higher of now's and the one dt_max on."""
        t, h = self.t, self.depth()
        sig = rate = 0.0
        for side in "NSWE":
            j, i, sill, _jn, _in, _s = self._edge_cells(side)
            k0 = edge_index(side, 0, self.nx, self.ny)
            kind = self.ekind[k0:k0 + len(j)]
            lev = np.array(self.elev[k0:k0 + len(j)], np.float64)
            for k in np.nonzero(kind == HVAR)[0]:
                s = self.series[self.eser[k0 + k]]
                lev[k] = max(series_at(s, self.time), series_at(s, self.time + self.dt_max))
            on = self.ok[j, i] & ((kind == HFIX) | (kind == HVAR))
            H = np.where(on, lev - t.zbed[j, i], 0.0)
            on &= (H > H_DRY) & (H > FILL * h[j, i])
            if not on.any():
                continue
            sig = max(sig, float(np.sqrt(G * H[on]).max()))
            _A, hf, _K = self._face(np.where(on, lev, self.eta[j, i]), sill, self._edge_lad(side))
            a = np.maximum(np.sum(t.s[j, i] < lev[:, None], axis=-1) * t.asub, t.asub)
            on &= hf > H_DRY
            if on.any():
                rate = max(rate, float(np.sqrt(G * hf[on] / a[on]).max()))
        return sig, rate

    def stable_dt(self):
        """dt <= alpha dx / max_wet(sqrt(g h) + |u|), <= alpha sqrt(A_store / (g h_f)) on every wet
        inner face, <= dt_max, and by outside(); a dry grid steps dt_max but for that (spec ACC "Time step" + NIT storage limit)."""
        t = self.t
        h = self.depth()
        wet = h > H_DRY
        dt = self.dt_max
        out, fill = self.outside()
        if out > 0.0:
            dt = min(dt, self.alpha * t.dx / out)
        if fill > 0.0:
            dt = min(dt, self.alpha / fill)
        if not wet.any():
            return dt
        ux, uy = self.cell_speed()
        u = np.maximum(ux, uy)
        sig = np.where(wet, np.sqrt(G * h) + u, 0.0).max()
        if sig > 0.0:
            dt = min(dt, self.alpha * t.dx / sig)
        rate = 0.0
        for inner, sl, sr, okp in ((self._inner_x, t.s[:, :-1], t.s[:, 1:],
                                    self.ok[:, :-1] & self.ok[:, 1:]),
                                   (self._inner_y, t.s[:-1, :], t.s[1:, :],
                                    self.ok[:-1, :] & self.ok[1:, :])):
            if okp.size == 0:
                continue
            (_A, hf, _K), top = inner(self.eta)
            aL = np.sum(sl < top[..., None], axis=-1) * t.asub
            aR = np.sum(sr < top[..., None], axis=-1) * t.asub
            a = np.maximum(np.minimum(aL, aR), t.asub)
            r = np.where(okp & (hf > H_DRY), np.sqrt(G * hf / a), 0.0)
            if r.size:
                rate = max(rate, float(r.max()))
        if rate > 0.0:
            dt = min(dt, self.alpha / rate)
        return dt

    def series_dt_cut(self, dt):
        """dt cut so the step ends on the next knot of any series (spec "Time step")."""
        t0 = self.time
        allser = list(self.series) + ([self.rain] if self.rain is not None else [])
        for s in allser:
            k = next_knot(s, t0)
            if k is not None and k - t0 < dt:
                dt = k - t0
        return dt

    def step(self, dt, full=None, share=1.0, rest=False, part=0.0):
        """One step of the spec's order ("One step, in order", items 2-10). dt is already cut.
        15.0.0 (kernels_nit.metal nit_step): the faces are updated over full (default: dt) and the
        volumes over dt; rest: the volumes move on with the discharges of the full step before, its
        faces stand; share < 1: the state's discharges go only that share of the way to them; part: the
        time of the full step still to go. Where events split the full step a level edge's faces see
        the level's mean about its middle (series_hat), and a point level's cell goes straight to it."""
        t, ny, nx = self.t, self.ny, self.nx
        dx = t.dx
        tm = self.time + 0.5 * dt
        samp = [series_at(s, tm) for s in self.series]
        rain_rate = series_at(self.rain, tm) if self.rain is not None else 0.0
        levels = self.elev.copy()
        hv = self.ekind == HVAR
        if hv.any():
            levels[hv] = [series_hat(self.series[k], tm + 0.5 * part, dt + part) if part > 0.0
                          else samp[k] for k in self.eser[hv]]
        if not rest:
            self.full_from = self.time
        eta, ok = self.eta, self.ok
        # 3. inner faces from the old state (Jacobi)
        full = dt if full is None else full
        q0x, q0y = self.qx, self.qy
        qx = np.zeros_like(self.qx)
        qy = np.zeros_like(self.qy)
        if nx > 1 and not rest:
            hk, _top = self._inner_x(eta)
            S = (eta[:, 1:] - eta[:, :-1]) / dx
            nf = 0.5 * (self.n[:, :-1] + self.n[:, 1:])
            q = self._q(self.qx[:, 1:-1], hk, S, nf, full, self.qx[:, :-2], self.qx[:, 2:])
            qx[:, 1:-1] = np.where(ok[:, :-1] & ok[:, 1:], q, 0.0)
        if ny > 1 and not rest:
            hk, _top = self._inner_y(eta)
            S = (eta[1:, :] - eta[:-1, :]) / dx
            nf = 0.5 * (self.n[:-1, :] + self.n[1:, :])
            q = self._q(self.qy[1:-1, :], hk, S, nf, full, self.qy[:-2, :], self.qy[2:, :])
            qy[1:-1, :] = np.where(ok[:-1, :] & ok[1:, :], q, 0.0)
        # 4. open edge faces
        if rest:
            qx, qy = self.raw[0].copy(), self.raw[1].copy()
        else:
            qx[:, 0] = self._edge_faces(eta, self.qx[:, 0], "W", full, levels)
            qx[:, nx] = self._edge_faces(eta, self.qx[:, nx], "E", full, levels)
            qy[0, :] = self._edge_faces(eta, self.qy[0, :], "N", full, levels)
            qy[ny, :] = self._edge_faces(eta, self.qy[ny, :], "S", full, levels)
        self.raw = (qx.copy(), qy.copy())
        # 5. positivity limiter: available water = held + this step's point inflow and rain
        avail = np.where(ok, self.V, 0.0)
        src = np.zeros((ny, nx))
        for k, (j, i, kind, si, _v) in enumerate(self.points):
            if kind == "QVAR":
                src[j, i] += max(samp[si], 0.0) * dx * dt
        avail = avail + src + np.where(ok, rain_rate * dt * dx * dx * t.share, 0.0)
        out = (np.maximum(qx[:, 1:], 0.0) + np.maximum(-qx[:, :-1], 0.0)
               + np.maximum(qy[1:, :], 0.0) + np.maximum(-qy[:-1, :], 0.0)) * dt * dx
        lim = np.ones((ny, nx))
        np.divide(avail, out, out=lim, where=out > avail)
        # each face takes its donor's factor; an inbound edge face has no donor in the grid
        f = qx[:, 1:-1]
        qx[:, 1:-1] = f * np.where(f > 0.0, lim[:, :-1], lim[:, 1:])
        f = qy[1:-1, :]
        qy[1:-1, :] = f * np.where(f > 0.0, lim[:-1, :], lim[1:, :])
        qx[:, 0] = np.where(qx[:, 0] < 0.0, qx[:, 0] * lim[:, 0], qx[:, 0])
        qx[:, nx] = np.where(qx[:, nx] > 0.0, qx[:, nx] * lim[:, nx - 1], qx[:, nx])
        qy[0, :] = np.where(qy[0, :] < 0.0, qy[0, :] * lim[0, :], qy[0, :])
        qy[ny, :] = np.where(qy[ny, :] > 0.0, qy[ny, :] * lim[ny - 1, :], qy[ny, :])
        # edge volumes
        e_out = (np.maximum(-qx[:, 0], 0.0).sum() + np.maximum(qx[:, nx], 0.0).sum()
                 + np.maximum(-qy[0, :], 0.0).sum() + np.maximum(qy[ny, :], 0.0).sum())
        e_in = (np.maximum(qx[:, 0], 0.0).sum() + np.maximum(-qx[:, nx], 0.0).sum()
                + np.maximum(qy[0, :], 0.0).sum() + np.maximum(-qy[ny, :], 0.0).sum())
        self.vol_out += float(e_out) * dt * dx
        self.vol_in += float(e_in) * dt * dx
        # 6. continuity on volume (no clamp yet: the limiter counted this step's point inflow and
        # rain as available, so the volume may dip below 0 until they are added; 13.0.0)
        dV = dt * dx * ((qx[:, :-1] - qx[:, 1:]) + (qy[:-1, :] - qy[1:, :]))
        V = np.where(ok, self.V + dV, 0.0)
        # 7. point inflows, in deck order
        for (j, i, kind, si, _v) in self.points:
            if kind != "QVAR":
                continue
            add = samp[si] * dx * dt
            if add < 0.0 and V[j, i] + add < 0.0:
                add = -V[j, i] if V[j, i] > 0.0 else 0.0
            V[j, i] += add
            self.vol_in += add
        # 8. rainfall, on the cell's ground inside the grid
        if rain_rate > 0.0:
            r = np.where(ok, rain_rate * dt * dx * dx * t.share, 0.0)
            V = V + r
            self.vol_rain += float(r.sum())
            self.vol_in += float(r.sum())
        # clamp at 0 after the step's inflow and rain
        clip = np.where(V < 0.0, -V, 0.0)
        self.vol_clipped += float(clip.sum())
        V = np.maximum(V, 0.0)
        # 9. point levels
        for (j, i, kind, si, v) in self.points:
            if kind == "QVAR":
                continue
            lev = v
            if kind == "HVAR":
                lev = samp[si]
                if rest or part > 0.0:
                    w = self.time + dt + part - self.full_from
                    lev = series_hat(self.series[si], self.full_from + 0.5 * w, w)
            vt = float(np.cumsum(np.maximum(max(lev, t.zbed[j, i]) - t.s[j, i], 0.0))[-1]
                       * t.asub)
            if part > 0.0:
                vt = self.V[j, i] + (vt - self.V[j, i]) * (dt / (dt + part))
            self.vol_in += vt - V[j, i]
            V[j, i] = vt
        # a cell whose volume did not change keeps its level bit for bit (so a lake at rest stays
        # exactly at rest: re-inverting an unchanged volume can move eta by one rounding)
        self.eta = np.where(ok, np.where(V != self.V, t.invert(V), self.eta), t.zbed)
        self.V = V
        if share < 1.0:
            qx = np.where(self.raw[0] != 0.0, q0x + share * (qx - q0x), qx)
            qy = np.where(self.raw[1] != 0.0, q0y + share * (qy - q0y), qy)
        self.qx, self.qy = qx, qy
        self.time += dt

    def mass_error(self):
        return self.volume() - self.V0 - self.vol_in + self.vol_out
