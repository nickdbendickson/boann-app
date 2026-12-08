"""NIT sub-grid tables: per-cell volume curves and per-face sub-edge sills (Boann 9.0.0).

Written from the Boann 9.0 clean-engine spec (section "NIT sub-grid solver") and Segais's
clean-room NIT (segais/kernel/nit_tables.py), after Nithila Devi & Kuiry (2024) [N24]:

  Volume [N24 Eq. 10]: sort the cell's r*r fine beds, s_1 <= ... <= s_m.
      V(eta) = a_f * sum_k max(eta - s_k, 0),  a_f = dx_f**2;  zbed = s_1, zmean = mean(s_k).
  Exact inverse: V is piecewise linear in eta. With m sub-cells below the surface,
      eta = (V / a_f + sum_{k <= m} s_k) / m, m = the count of knots with V(s_k) < V (>= 1).
      V <= 0 gives eta = zbed. No iteration.
  Face sills [N24 Eq. 11]: a face is r sub-edges long; sub-edge k sits at the higher of the two
      fine pixels across the shared edge, raised to an optional crest level (BoannGrid's barrier
      scan or a breakline). Edge faces use the cell's own outer pixels.

Conveyance ladders (13.1.0, opt-in; after Segais's clean-room conveyance tables, segais #18-#20):
  instead of summing the r sub-edges at every face evaluation, each face keeps its two sums on a
  depth ladder built once at the start, after the crests are applied. Node k of L sits at
      z0 + span (k / (L - 1))^2,  z0 = the face's lowest sill, span = its sill spread + pad,
  so the node below a level is found with one square root. Node k stores
      Sh_k = sum_j max(z_k - s_j, 0)                (linear in level between the sills)
      T_k  = (sum_j max(z_k - s_j, 0)^(5/3))^(3/5)  (the conveyance sum to the 3/5 power)
  and a lookup interpolates both linearly in level, then raises T back to 5/3. Segais stores the
  5/3 sum itself; interpolating its 3/5 power is exact for a flat-bottomed face and cuts the error
  on shallow faces (the convex sum is over-estimated by a straight chord) about tenfold for the
  same L. Squared spacing packs the nodes toward the invert, as Segais's power 1.5 does. Above
  the top node the last segment extrapolates. Below z0 the face is dry.

Nothing here comes from Boann's older sub-grid modules.
"""
import numpy as np


def _blocks(dem_fine, r):
    """(nyc, nxc, r, r): the r x r fine pixels of each coarse cell, [row in cell, col in cell]."""
    nyf, nxf = dem_fine.shape
    nyc, nxc = nyf // r, nxf // r
    return dem_fine[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)


def face_sills(dem_fine, r, edge_dem=None):
    """(sx (nyc, nxc + 1, r), sy (nyc + 1, nxc, r)): the sub-edge sills of every face.

    sx[j, i, k] is the face west of cell (j, i), sub-edge k counted from the north; sy[j, i, k]
    the face north of cell (j, i), sub-edge k counted from the west. An inner sub-edge is the higher
    of the two fine pixels that meet there [N24 Eq. 11]. A grid-edge sub-edge is the edge cell's own
    outer pixel, taken from edge_dem when given (the same grid as dem_fine; the engine passes a copy
    whose padding repeats the deck's last real row and column, so an edge in the padding is the
    deck's own edge, not the wall the padding is in the volume tables)."""
    b = _blocks(np.asarray(dem_fine, np.float64), r)
    nyc, nxc = b.shape[:2]
    e = b if edge_dem is None else _blocks(np.asarray(edge_dem, np.float64), r)
    sx = np.empty((nyc, nxc + 1, r))
    sx[:, 1:-1, :] = np.maximum(b[:, :-1, :, -1], b[:, 1:, :, 0])
    sx[:, 0, :] = e[:, 0, :, 0]
    sx[:, -1, :] = e[:, -1, :, -1]
    sy = np.empty((nyc + 1, nxc, r))
    sy[1:-1, :, :] = np.maximum(b[:-1, :, -1, :], b[1:, :, 0, :])
    sy[0, :, :] = e[0, :, 0, :]
    sy[-1, :, :] = e[-1, :, -1, :]
    return sx, sy


def apply_crests(sx, sy, crest_x=None, crest_y=None):
    """Raise the sills to the crest levels in place: z_k = max(z_k, crest). A crest is one level per
    face ((nyc, nxc + 1) / (nyc + 1, nxc)) or one per sub-edge (with a trailing axis r); -inf means
    none. Returns the number of sub-edges raised."""
    n = 0
    for sill, crest in ((sx, crest_x), (sy, crest_y)):
        if crest is None:
            continue
        c = np.asarray(crest, np.float64)
        if c.shape == sill.shape[:2]:
            c = np.repeat(c[..., None], sill.shape[-1], axis=-1)
        if c.shape != sill.shape:
            raise ValueError("crest grid is {}; the faces are {} (or {} per sub-edge)".format(
                c.shape, sill.shape[:2], sill.shape))
        up = c > sill
        n += int(up.sum())
        np.maximum(sill, c, out=sill)
    return n


def conv_ladders(sills, n_levels, pad):
    """Conveyance ladders of faces with sub-edge sills (..., r): (..., 2 L + 2) per face, laid out
    [z0, span, Sh_0 .. Sh_{L-1}, T_0 .. T_{L-1}] (see the module notes)."""
    s = np.asarray(sills, np.float64)
    L = int(n_levels)
    if L < 2:
        raise ValueError("a conveyance ladder needs at least 2 levels (got {})".format(L))
    z0 = s.min(axis=-1)
    span = (s.max(axis=-1) - z0) + float(pad)
    u = np.arange(L, dtype=np.float64) / float(L - 1)
    lev = z0[..., None] + span[..., None] * (u * u)                      # (..., L)
    d = np.maximum(lev[..., :, None] - s[..., None, :], 0.0)             # (..., L, r)
    sh = d.sum(axis=-1)
    t = (d ** (5.0 / 3.0)).sum(axis=-1) ** 0.6
    out = np.empty(s.shape[:-1] + (2 * L + 2,))
    out[..., 0] = z0
    out[..., 1] = span
    out[..., 2:2 + L] = sh
    out[..., 2 + L:] = t
    return out


def conv_lookup(lad, ef):
    """(sum of depths, sum of depths^(5/3)) of faces with ladders lad (..., 2 L + 2) at levels ef
    (...), interpolated as the kernels do (nit_face_p in kernels_nit.metal), operation for
    operation."""
    lad = np.asarray(lad, np.float64)
    ef = np.asarray(ef, np.float64)
    L = (lad.shape[-1] - 2) // 2
    z0, span = lad[..., 0], lad[..., 1]
    m2 = float(L - 1) * float(L - 1)
    tt = (ef - z0) / span
    x = float(L - 1) * np.sqrt(np.maximum(tt, 0.0))
    k = np.minimum(np.floor(x), L - 2).astype(np.int64)
    kf = k.astype(np.float64)
    a = kf * kf / m2
    b = (kf + 1.0) * (kf + 1.0) / m2
    w = (tt - a) / (b - a)
    kk = k[..., None]
    sh0 = np.take_along_axis(lad, 2 + kk, axis=-1)[..., 0]
    sh1 = np.take_along_axis(lad, 3 + kk, axis=-1)[..., 0]
    t0 = np.take_along_axis(lad, 2 + L + kk, axis=-1)[..., 0]
    t1 = np.take_along_axis(lad, 3 + L + kk, axis=-1)[..., 0]
    sd = sh0 + w * (sh1 - sh0)
    tv = t0 + w * (t1 - t0)
    sk = np.where(tv > 0.0, np.maximum(tv, 0.0) ** (5.0 / 3.0), 0.0)
    dry = ef <= z0
    return np.where(dry, 0.0, sd), np.where(dry, 0.0, sk)


class Tables:
    """The NIT tables of one coarse grid.

    s      (nyc, nxc, m) sorted fine beds per cell (m = r*r)
    zbed   (nyc, nxc)    lowest fine bed, s[..., 0]
    zmean  (nyc, nxc)    mean fine bed
    sx, sy               face sills (face_sills), crests applied
    cx, cy               conveyance ladders of the faces (conv_ladders), or None (off)
    rank   (nyf, nxf)    each fine pixel's place in its cell's sorted list (for per-pixel arrival)
    dx, dxf, asub, r
    """

    def __init__(self, dem_fine, r, dxf, edge_dem=None, crest_x=None, crest_y=None,
                 conv_levels=0, conv_pad=10.0):
        z = np.asarray(dem_fine, np.float64)
        if z.shape[0] % r or z.shape[1] % r:
            raise ValueError("the fine grid ({} x {}) is not a whole number of {} x {} cells"
                             .format(z.shape[0], z.shape[1], r, r))
        self.r = int(r)
        self.m = self.r * self.r
        self.dxf = float(dxf)
        self.dx = self.dxf * self.r
        self.asub = self.dxf * self.dxf
        b = _blocks(z, self.r)
        self.nyc, self.nxc = b.shape[:2]
        flat = b.reshape(self.nyc, self.nxc, self.m)
        order = np.argsort(flat, axis=-1, kind="stable")
        self.s = np.take_along_axis(flat, order, axis=-1)
        self.zbed = self.s[..., 0].copy()
        self.zmean = self.s.mean(axis=-1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(self.m)[None, None, :], axis=-1)
        self.rank = (rank.reshape(self.nyc, self.nxc, self.r, self.r).transpose(0, 2, 1, 3)
                     .reshape(self.nyc * self.r, self.nxc * self.r))
        self.sx, self.sy = face_sills(z, self.r, edge_dem)
        self.crest_subedges = apply_crests(self.sx, self.sy, crest_x, crest_y)
        self.nlev = int(conv_levels)
        self.cx = self.cy = None
        if self.nlev:
            self.cx = conv_ladders(self.sx, self.nlev, conv_pad)
            self.cy = conv_ladders(self.sy, self.nlev, conv_pad)
        # running sums of the sorted beds, for the exact inverse
        self.csum = np.cumsum(self.s, axis=-1)
        k = np.arange(self.m, dtype=np.float64)
        below = self.csum - self.s                      # sum of the beds under each knot
        self.vknot = self.asub * (k * self.s - below)   # V at eta = s_k

    def volume(self, eta):
        """V(eta) per cell [N24 Eq. 10], summed in sorted order."""
        eta = np.asarray(eta, np.float64)
        d = np.maximum(eta[..., None] - self.s, 0.0)
        return np.cumsum(d, axis=-1)[..., -1] * self.asub

    def invert(self, V):
        """eta from V, exactly (see the module notes)."""
        V = np.asarray(V, np.float64)
        m = np.maximum(np.sum(self.vknot < V[..., None], axis=-1), 1)
        c = np.take_along_axis(self.csum, (m - 1)[..., None], axis=-1)[..., 0]
        eta = (V / self.asub + c) / m
        return np.where(V <= 0.0, self.zbed, eta)

    def wet_area(self, eta):
        """Plan area of the cell below the level eta (m2): a_f times the sub-cells under it."""
        eta = np.asarray(eta, np.float64)
        return np.sum(self.s < eta[..., None], axis=-1) * self.asub
