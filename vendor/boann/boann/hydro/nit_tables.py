"""NIT sub-grid tables: per-cell volume curves and per-face sub-edge sills (Boann 9.0.0).

Written from the Boann 9.0 clean-engine spec (section "NIT sub-grid solver") and Segais's
clean-room NIT (segais/kernel/nit_tables.py), after Nithila Devi & Kuiry (2024) [N24]:

  Volume [N24 Eq. 10]: sort the cell's r*r fine beds, s_1 <= ... <= s_m.
      V(eta) = a_f * sum_k max(eta - s_k, 0),  a_f = dx_f**2;  zbed = s_1, zmean = mean(s_k).
      No-data and padding pixels are walls in the table (they hold no water); zmean leaves them out.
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

Representative roughness (14.2.0, opt-in "nitsubn 1"; after the face tables of van Ormondt et al.
2025 [vO25], GMD 18:843, which carry a roughness that represents the wet part of the face at each
level): each sub-edge keeps its own Manning n (the mean of the two fine pixels across it), and the
ladder's conveyance sum weights each sub-edge by n_face / n_k (roughness_weights), so a smooth
channel and a rough wooded bank in one face convey as their own n say instead of at the cell mean.
It lives in the ladders only (the kernels read the weighted T unchanged), so it needs them on.

Not added, and why: a wet-fraction table (SFINCS's) is algebraically the same update as the
compound face here (the fraction cancels through the step; Segais 12-05, checked to 7e-15), and
equal-volume cell tables are an approximation of the exact sorted-bed inverse NIT already uses.

Nothing here comes from Boann's older sub-grid modules.
"""
import numpy as np


def _blocks(dem_fine, r):
    """(nyc, nxc, r, r): the r x r fine pixels of each coarse cell, [row in cell, col in cell]."""
    nyf, nxf = dem_fine.shape
    nyc, nxc = nyf // r, nxf // r
    return dem_fine[:nyc * r, :nxc * r].reshape(nyc, r, nxc, r).transpose(0, 2, 1, 3)


def face_sills(dem_fine, r, fine_shape=None):
    """(sx (nyc, nxc + 1, r), sy (nyc + 1, nxc, r)): the sub-edge sills of every face.

    sx[j, i, k] is the face west of cell (j, i), sub-edge k counted from the north; sy[j, i, k]
    the face north of cell (j, i), sub-edge k counted from the west. An inner sub-edge is the higher
    of the two fine pixels that meet there [N24 Eq. 11]. A grid-edge sub-edge is the edge cell's own
    outer pixel. fine_shape: the (rows, cols) of the deck's own grid when dem_fine is padded south and
    east to whole cells: the south and east edges are then the deck's last row and column, not the
    padding past them. Sub-edges past the end of that row or column are the padding's walls."""
    z = np.asarray(dem_fine, np.float64)
    b = _blocks(z, r)
    nyc, nxc = b.shape[:2]
    rows, cols = z.shape if fine_shape is None else fine_shape
    sx = np.empty((nyc, nxc + 1, r))
    sx[:, 1:-1, :] = np.maximum(b[:, :-1, :, -1], b[:, 1:, :, 0])
    sx[:, 0, :] = b[:, 0, :, 0]
    sx[:, -1, :] = z[:, cols - 1].reshape(nyc, r)
    sy = np.empty((nyc + 1, nxc, r))
    sy[1:-1, :, :] = np.maximum(b[:-1, :, -1, :], b[1:, :, 0, :])
    sy[0, :, :] = b[0, :, 0, :]
    sy[-1, :, :] = z[rows - 1, :].reshape(nxc, r)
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


def subedge_n(n_fine, r, valid=None):
    """(nx (nyc, nxc + 1, r), ny (nyc + 1, nxc, r)): Manning n of every sub-edge, laid out as
    face_sills. An inner sub-edge takes the mean n of the two fine pixels that meet there (one
    of them when the other is outside the domain); a grid-edge sub-edge its own pixel's n. NaN
    where neither pixel is in the domain."""
    n = np.asarray(n_fine, np.float64)
    if valid is not None:
        n = np.where(valid, n, np.nan)
    n = np.where(np.isfinite(n) & (n > 0), n, np.nan)
    b = _blocks(n, r)
    nyc, nxc = b.shape[:2]

    def mean2(a, c):
        with np.errstate(invalid="ignore"):
            return np.where(np.isnan(a), c, np.where(np.isnan(c), a, 0.5 * (a + c)))
    nx = np.empty((nyc, nxc + 1, r))
    nx[:, 1:-1, :] = mean2(b[:, :-1, :, -1], b[:, 1:, :, 0])
    nx[:, 0, :] = b[:, 0, :, 0]
    nx[:, -1, :] = b[:, -1, :, -1]
    ny = np.empty((nyc + 1, nxc, r))
    ny[1:-1, :, :] = mean2(b[:-1, :, -1, :], b[1:, :, 0, :])
    ny[0, :, :] = b[0, :, 0, :]
    ny[-1, :, :] = b[-1, :, -1, :]
    return nx, ny


def roughness_weights(nsub_x, nsub_y, ncell):
    """Per-sub-edge conveyance weights w_k = n_face / n_k (14.2.0, nitsubn).

    The face's friction uses n_face (nit_ref: the mean of the two cells' n; an edge face its own
    cell's n) over the conveyance K = sum d_k^(5/3) dx_f / dx. Weighting each sub-edge's term by
    n_face / n_k makes n_face^2 / K_w^2 = 1 / (sum d_k^(5/3) / n_k dx_f / dx)^2: the compound
    Manning conveyance of the sub-edges with their own n, the representative roughness of the
    face at each level [vO25]. ncell is the cell n WITHOUT the sinuosity factor, so a sinuosity
    factor carried by n_face still multiplies the friction. A uniform n gives w = 1 exactly."""
    c = np.asarray(ncell, np.float64)
    fx = np.empty(nsub_x.shape[:2])
    fx[:, 1:-1] = 0.5 * (c[:, :-1] + c[:, 1:])
    fx[:, 0], fx[:, -1] = c[:, 0], c[:, -1]
    fy = np.empty(nsub_y.shape[:2])
    fy[1:-1, :] = 0.5 * (c[:-1, :] + c[1:, :])
    fy[0, :], fy[-1, :] = c[0, :], c[-1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        wx = np.where(np.isfinite(nsub_x), fx[..., None] / nsub_x, 1.0)
        wy = np.where(np.isfinite(nsub_y), fy[..., None] / nsub_y, 1.0)
    wx = np.where(np.isfinite(wx) & (wx > 0), wx, 1.0)
    wy = np.where(np.isfinite(wy) & (wy > 0), wy, 1.0)
    return wx, wy


def conv_ladders(sills, n_levels, pad, weights=None, top=None):
    """Conveyance ladders of faces with sub-edge sills (..., r): (..., 2 L + 2) per face, laid out
    [z0, span, Sh_0 .. Sh_{L-1}, T_0 .. T_{L-1}] (see the module notes). With weights (..., r)
    (14.2.0, roughness_weights) T_k = (sum_j w_j max(z_k - s_j, 0)^(5/3))^(3/5); Sh is unweighted.
    top (...): each face's highest sill, when some of its sub-edges are walls that no ladder need
    reach (it would have a node or two in the depths that occur)."""
    s = np.asarray(sills, np.float64)
    L = int(n_levels)
    if L < 2:
        raise ValueError("a conveyance ladder needs at least 2 levels (got {})".format(L))
    z0 = s.min(axis=-1)
    span = ((s.max(axis=-1) if top is None else top) - z0) + float(pad)
    u = np.arange(L, dtype=np.float64) / float(L - 1)
    lev = z0[..., None] + span[..., None] * (u * u)                      # (..., L)
    d = np.maximum(lev[..., :, None] - s[..., None, :], 0.0)             # (..., L, r)
    sh = d.sum(axis=-1)
    p = d ** (5.0 / 3.0)
    if weights is not None:
        p = p * np.asarray(weights, np.float64)[..., None, :]
    t = p.sum(axis=-1) ** 0.6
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
    zmean  (nyc, nxc)    mean fine bed, of the pixels inside the grid
    wall   the level of the pixels outside it (valid False: no-data, padding), inf when there are none
    share  (nyc, nxc)    the share of the cell's plan area inside it, which is what the rain falls on
           (1 in a cell with no pixel inside, which takes none)
    sx, sy               face sills (face_sills), crests applied
    cx, cy               conveyance ladders of the faces (conv_ladders), or None (off)
    rank   (nyf, nxf)    each fine pixel's place in its cell's sorted list (for per-pixel arrival)
    dx, dxf, asub, r
    """

    def __init__(self, dem_fine, r, dxf, fine_shape=None, crest_x=None, crest_y=None,
                 conv_levels=0, conv_pad=10.0, valid=None):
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
        self.wall = np.inf
        self.share = np.ones(self.zmean.shape)
        if valid is not None and not np.all(valid):
            # the walls of the pixels outside the grid are no ground: with them a flat bed at 100 m
            # and one pixel in four outside had its mean at 350 m
            self.wall = float(z[~valid].min())
            inside = np.take_along_axis(_blocks(valid, self.r).reshape(flat.shape), order, axis=-1)
            n = inside.sum(axis=-1)
            part = (n > 0) & (n < self.m)
            self.zmean[part] = np.where(inside, self.s, 0.0).sum(axis=-1)[part] / n[part]
            self.share[part] = n[part] / float(self.m)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(self.m)[None, None, :], axis=-1)
        self.rank = (rank.reshape(self.nyc, self.nxc, self.r, self.r).transpose(0, 2, 1, 3)
                     .reshape(self.nyc * self.r, self.nxc * self.r))
        self.sx, self.sy = face_sills(z, self.r, fine_shape)
        self.crest_subedges = apply_crests(self.sx, self.sy, crest_x, crest_y)
        self.nlev = int(conv_levels)
        self.cx = self.cy = None
        self.conv_pad = float(conv_pad)
        # the grid-edge faces' ladders stop at the deck's own sub-edges, below the padding's walls
        self.topx, self.topy = self.sx.max(axis=-1), self.sy.max(axis=-1)
        if fine_shape is not None:
            nr, nc = (n - (k - 1) * self.r for n, k in zip(fine_shape, (self.nyc, self.nxc)))
            self.topx[-1, [0, -1]] = self.sx[-1, [0, -1], :nr].max(axis=-1)
            self.topy[[0, -1], -1] = self.sy[[0, -1], -1, :nc].max(axis=-1)
        if self.nlev:
            self.cx = conv_ladders(self.sx, self.nlev, conv_pad, top=self.topx)
            self.cy = conv_ladders(self.sy, self.nlev, conv_pad, top=self.topy)
        # running sums of the sorted beds, for the exact inverse
        self.csum = np.cumsum(self.s, axis=-1)
        k = np.arange(self.m, dtype=np.float64)
        below = self.csum - self.s                      # sum of the beds under each knot
        self.vknot = self.asub * (k * self.s - below)   # V at eta = s_k

    def weight_ladders(self, wx, wy):
        """Rebuild the conveyance ladders with per-sub-edge weights (roughness_weights); needs
        the ladders on (conv_levels > 0): the r-sum kernels carry no weights."""
        if not self.nlev:
            raise ValueError("per-sub-edge roughness needs the conveyance ladders (nitconvtable)")
        self.cx = conv_ladders(self.sx, self.nlev, self.conv_pad, wx, self.topx)
        self.cy = conv_ladders(self.sy, self.nlev, self.conv_pad, wy, self.topy)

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
