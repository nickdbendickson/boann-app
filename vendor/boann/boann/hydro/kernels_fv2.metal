// DamSafety shock-capturing flood kernels, 2nd order (FV2): a well-balanced, positivity-preserving
// MUSCL finite-volume solver for the 2-D shallow-water equations, one GPU thread per cell or face.
// It is the 2nd-order companion of kernels_fv.metal (the first-order HLLC scheme): same HLLC flux,
// same buffers-as-numpy design, same fixed-point atomic reductions, same CPU build path, but it is
// second order in space (slope-limited reconstruction) and in time (SSP-RK2), so it holds a
// dam-break bore and a hydraulic jump even sharper and with less numerical diffusion than FV1.
//
// Numerics (differences from FV1 noted):
//   - conserved cell variables U = (h, hu, hv); bed z (relative to the lowest cell, float32 care);
//   - MUSCL reconstruction (2nd order in space): per cell, minmod-limited slopes of the free
//     surface eta = z + h and of the VELOCITIES u = qx / h, v = qy / h (Runner 3.66.0; before it the
//     discharges qx, qy were reconstructed and divided by the reconstructed depth eta_face - z,
//     which on a steep bank can be a few mm under a full cell's discharge: face velocities of
//     20-30 m/s, momentum spikes in 0.5-2 m of water, and answers that moved by 15 cm with the
//     last bit of rounding), in x and y. At a face the + and - states are the cell-centre values
//     extrapolated a half cell with the limited slope, so a face velocity lies between the cell's
//     and its neighbours' velocities. Reconstructing eta (not h) is what keeps a lake at rest at 2nd order; the
//     minmod limiter is TVD, so no new extrema and no spurious oscillation at the front;
//   - Audusse et al. (2004) hydrostatic reconstruction at each face on the *reconstructed* states:
//     the edge depth h is reconstructed too (minmod slope of h) and the edge bed is z+ = eta+ - h+
//     (2nd-order hydrostatic reconstruction, fv2_bed; it was the cell-centre bed before), face bed
//     z_face = max(z_L+, z_R-); h*_L = max(0, eta_L+ - z_face), h*_R = max(0, eta_R- - z_face).
//     Positivity-preserving over a wet/dry front;
//   - HLLC approximate Riemann flux (Toro) with Einfeldt-style wave speeds (identical mf_hllc as
//     FV1); the tangential momentum rides the contact;
//   - the Audusse bed source (0.5 g (h_rec^2 - h*^2)) added per face, built from the *reconstructed*
//     cell-edge depths, plus the centred term -g hbar (z+ - z-) of the 2nd-order scheme, written as
//     g hbar s_eta so a lake at rest stays still in float32 (fv2_bed v2);
//   - SSP-RK2 (Heun) in time: U* = F(U^n + dt L(U^n)); U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*)),
//     F the implicit Manning friction, inside each stage (Boann 8.11.0). Each stage is a full
//     slopes -> faces -> cont sweep; dt is set once from U^n. The source, depth>=0 clip and the
//     running maxima are applied as in FV1, the maxima on the final stage;
//   - dt = min(initial_tstep, cfl dx / max_cell(|u|+c, |v|+c)), cfl capped at MF_CFL_CAP, computed
//     on the GPU every step from the wave speeds of U^n, and at a point source also from the depth
//     its inflow reaches in the step (mf_src_dt, 15.0.1);
//   - domain edges use first-order ghost cells (Boann 9 spec, "FV1, FV2 and DG2 edge rules"; see
//     mf_edge_face): closed = reflective wall; FREE = transmissive for OUTFLOW only (an inward
//     velocity is cut to 0); HFIX / HVAR = a water-level ghost from the outgoing Riemann
//     invariant [Toro 2001];
//
// Compiled two ways, exactly like kernels_fv.metal: by Metal at run time on a Mac, and as C++ with
// mf_shim.h (cpu_kernels_fv2.cpp) everywhere else. So: plain functions, B(i)/GID for the Metal
// attributes, metal:: math names <cmath> also has, simd_*/atomic_* the shim maps to serial code.
// Every kernel shares one argument list (MF_ARGS_FV2) so one dispatcher serves all.

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#define MF_NODATA (-9999.0f)
#define MF_TEPS 1.0e-3f
#define MF_CFL_CAP 0.45f         // 2-D explicit Godunov stability ceiling
#define MF_HVEL 1.0e-6f          // depth below which a cell carries no velocity (desingularisation)
#define MF_SLOPE_EPS 1.0e-6f     // FREE-edge normal-depth floor deadband: a surface flat to
//                                 within this slope has no drainage drive (sqrt(slope) ill-
//                                 conditioned as slope -> 0); below it the transmissive flux stands.

// edges in Params.free_mask (FV1, FV2 and DG2 use the same bits)
#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u

// words of the state buffer (uint; the float ones are read through a float pointer). Shared with
// kernels_fv.metal: S_WMAX/S_WNEXT carry the max wave speed. S_STAGE carries the RK stage (0 or 1).
#define S_T 0          // float: time since the batch started (s)
#define S_DT 1         // float: this step's dt (0 = the batch already reached its end time)
#define S_WMAX 2       // uint (float bits): max wave speed now (m/s), sets the next dt
#define S_WNEXT 3      // uint (float bits), atomic: max wave speed after this step
#define S_VIN 4        // float: volume injected by the sources in this batch (m3)
#define S_VOUT 5       // float: volume out through the free edges in this batch (m3)
#define S_CLIP 6       // uint, atomic: volume the depth >= 0 clip added in this batch (MF_FIX m3)
#define S_STEPS 7      // uint: steps taken in this batch
#define S_MINDT 8      // float: shortest dt in this batch
#define S_RMIN 9       // uint, atomic: wet rows / columns seen in this batch
#define S_RMAX 10
#define S_CMIN 11
#define S_CMAX 12
#define S_QIN 13       // float: inflow of the sources this step (m3/s)
#define S_QOUT 14      // uint, atomic: outflow through the free edges this step (MF_FIX m3/s)
#define S_LASTDT 15    // float: dt of the last step taken
#define S_STAGE 16     // uint: current RK2 stage (0 = predictor, 1 = corrector)
#define S_RAIND 17     // float: rainfall depth added in this batch (m; x valid cells x dx^2 = m3), FV1's word
#define S_TILES 18     // uint: 0 = every cell runs; 1 = the host turned the skip on (this batch's first redraw scans every cell); 2 = k_tgrow_fv2 has written ton
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define S_QOUT2 21     // uint, atomic: where it rains, what S_QOUT's coarser unit leaves over (mf_book)
#define S_QBIN2 22     // uint, atomic: the same of S_QBIN
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f

// Dry-tile skip. Same tiles as FV1 (MF_TILE 16, state word 18), with a wider reach.
// Exact when all three hold (tests/test_boann_fv_tiles.py, bit for bit):
// 1. A cell with h = hu = hv = 0 between dry cells stays exactly 0. It reconstructs eta = z,
//    so a dry-dry face's minmod eta-slope is a minmod of bed differences. A wet neighbour only
//    shrinks its one-sided difference, so the slope stays inside the dry-bed minmod, which is
//    no larger than the bed step on that side. The reconstructed surface at the face is then
//    not above the higher of the two beds: both hydrostatic depths are exactly 0. The velocity
//    slope against the dry neighbour is 0 (minmod with a zero difference), so the reconstructed
//    velocities are 0 (MF_HVEL). The flux is 0. The bed source can be nonzero on a slope, but
//    the depth update is the flux and a non-positive depth is stored as +0 with momentum
//    cleared, so the cell stays +0, matching a cell the skip never writes.
// 2. Two stages per step, each a faces-and-cont sweep, so influence moves one cell per stage:
//    R = 2. The slope reads one more neighbour (stencil 2). A chunk of 4 with a 1-tile ring
//    covers 4 * 2 + 2 = 10 cells, and an off cell is at least MF_TILE * MF_TILE_RING + 1 = 17
//    cells from a seed.
// 3. h0, hu0, hv0 and hs are written by k_save_fv2 at the start of a stage, and the face fluxes
//    by k_faces_fv2, before k_cont_fv2 reads them. A face runs when either cell beside it is on,
//    so an on cell never reads a flux the skip left stale. An off cell is dry, so the hs a
//    neighbour would read is 0, the same as its depth.
// Reductions still include every lane, with a dry cell's values. The host sets S_TILES to 1
// once per batch so the first redraw reads every cell; k_tgrow_fv2 then sets it to 2.
#define MF_TILE 16u
#define MF_TILE_RING 1u

struct Params {
    uint nx, ny;
    uint r0, c0;
    uint wr, wc;
    uint free_mask;
    uint n_src;
    uint n_series;
    uint fric2d;          // unused by the FV scheme (friction is a cell source term here)
    uint clip_end;
    uint n_culv;          // culverts and pumps (Boann 14.10.0; 0: none), see k_culv_rate_fv2. Was pad2
    float dx;
    float dt0;
    float alpha;          // CFL factor from the deck (capped at MF_CFL_CAP internally)
    float g;
    float dry;            // 1e-3 m: below this a cell carries no momentum
    float maxhflow;       // unused by the FV scheme (kept for the layout)
    float velmin;         // unused
    float arr_depth;      // depth that counts as arrival (inittm_depth)
    float t0;
    float t_end;
    float theta;          // unused
    uint rain;            // rainfall (Boann 14.10.0; FV1's switch): 0 off, 1 on every valid cell,
                          // 2: the same, times each cell's share n2[nx*ny + i] (rainfall losses). Was pad4
    uint n_wl;            // water-level (HFIX / HVAR) edge faces, s_cell / s_series [n_src ..)
    uint n_bface;         // bridge faces (Boann 14.10.0; 0: none), see mf_bface
    uint bbase;           // their block's offset in ser_q
    uint n_zface;         // breakline crest faces (FV1's, 11.1.0; FV2 14.10.0), see mf_zfind
    uint zbase;           // ser_q offset of the crest block
    float visc3d;         // DG2's eddy viscosity (Boann 14.6.0); 0 here, keeps the layout
    float visc2d;
    uint ndep;            // Boann 14.6.0: where the depth-varying n grids start in n2 (0 = off; FV1, DG2)
};

// Buffer layout for the FV2 scheme (its own order, 0..29; Params at 30, the last Metal slot).
// 0..23 match FV1 without the tile buffers, then h0/hu0/hv0/hs, then tseed/ton (see MF_TILE).
inline uint mf_cells(constant Params& p) { return p.nx * p.ny; }

#define MF_ARGS_FV2 \
    device const float* z B(0), \
    device const float* n2 B(1), \
    device float* h B(2), \
    device float* hu B(3), \
    device float* hv B(4), \
    device float* src B(5), \
    device float* hmax B(6), \
    device float* tmax B(7), \
    device float* arr B(8), \
    device float* vmax B(9), \
    device const uchar* ok B(10), \
    device const uint* s_cell B(11), \
    device const uint* s_series B(12), \
    device const uint* ser_off B(13), \
    device const float* ser_t B(14), \
    device const float* ser_q B(15), \
    device uint* cursor B(16), \
    device uint* st B(17), \
    device float* fxh B(18), \
    device float* fxhu B(19), \
    device float* fxhv B(20), \
    device float* fyh B(21), \
    device float* fyhu B(22), \
    device float* fyhv B(23), \
    device float* h0 B(24), \
    device float* hu0 B(25), \
    device float* hv0 B(26), \
    device float* hs B(27), \
    device uint* tseed B(28), \
    device uint* ton B(29), \
    constant Params& p B(30), \
    uint2 gid GID

struct F3 { float h, mn, mt; };   // flux: mass, normal momentum, tangential momentum

// -- helpers ------------------------------------------------------------------------------

inline float mf_vel(float hq, float hh) {
    return (hh > MF_HVEL) ? hq / hh : 0.0f;
}

// h + d with what the rounding leaves over kept for the cell's next sum (Boann 16.0.0; ACC's a9_add). left:
// vmax's third grid, allocated when it rains; a run without rain keeps the plain sums below bit for bit. A
// step adds a few micrometres of rain to metres of water, and at a constant step a cell rounds the same sum
// the same way each time, so rain was lost whole, or made. d carries all the step puts into the cell: the
// rain, the flow through its faces and its sources. What is left over is at most half the spacing of float32
// numbers at the depth, and exact (the two-sum of Knuth 1969).
inline float mf_add(device float* left, float h, float d) {
    float y = left[0] + d;
    float sum = h + y;
    float b = sum - h;
    left[0] = (h - (sum - b)) + (y - b);
    return sum;
}

// Book a flow q (m3/s) through the grid's edge in word w of the step's state, and read the sum back. Without
// rain in units of MF_FIX, as up to 15.0.0. That rounds each cell's thin runoff: small plots booked up to 18 %
// more outflow than ran off, and warned of the volume error. Where it rains (Boann 16.0.0) w counts units of
// MF_FIXR and w2 what is left over, in units of MF_FIXR / MF_FIXN: 6e-8 m3/s, and 4e6 m3/s before w is full.
inline void mf_book(device uint* st, uint w, uint w2, float q, bool rain) {
    if (!rain) {
        atomic_fetch_add_explicit((device atomic_uint*)(st + w), uint(q / MF_FIX + 0.5f),
                                  memory_order_relaxed);
        return;
    }
    float u = q / MF_FIXR;
    uint k = uint(u);
    atomic_fetch_add_explicit((device atomic_uint*)(st + w), k, memory_order_relaxed);
    atomic_fetch_add_explicit((device atomic_uint*)(st + w2), uint((u - float(k)) * MF_FIXN + 0.5f),
                              memory_order_relaxed);
}

inline float mf_booked(device uint* st, uint w, uint w2, bool rain) {
    return rain ? (float(st[w]) + float(st[w2]) / MF_FIXN) * MF_FIXR : float(st[w]) * MF_FIX;
}

// the same through an SSP-RK2 step, U^{n+1} = 1/2 U^n + 1/2 (U* + dt L(U*)): each stage's depth is off the
// true one by what its rounding left over (e^n and e*), so the blend is h^n + 1/2 ((h* - h^n) + d + e^n + e*).
// left: vmax's third grid (e of the state in h) and, cells further on, its fourth (e^n, kept at the predictor).
inline float mf_add_rk(device float* left, uint cells, uint stage, float hn, float hs, float d) {
    if (stage == 0u) {
        left[cells] = left[0];
        return mf_add(left, hs, d);
    }
    float y = 0.5f * (((hs - hn) + d) + (left[cells] + left[0]));
    left[0] = 0.0f;
    return mf_add(left, hn, y);
}

// minmod of two slopes: 0 if they disagree in sign, else the one of smaller magnitude. TVD.
inline float mf_minmod(float a, float b) {
    if (a > 0.0f && b > 0.0f) {
        return fmin(a, b);
    }
    if (a < 0.0f && b < 0.0f) {
        return fmax(a, b);
    }
    return 0.0f;
}

// Boann 14.0.0: minmod of a cell's two one-sided differences where ext marks a cell on a FREE
// domain edge: the ground and the flow go on past the edge, so the missing difference is the
// inward one and the slope is that difference (a free edge was first order, its slope 0: the
// edge cell then felt half the gravity of a sloping reach, and a river backed up from the edge,
// 0.8 m over 800 m of a 1.42 m-deep channel). A wall, a water-level edge or NoData keeps 0.
inline float mf_minmod_e(float dl, float dh, bool hlo, bool hhi, bool ext) {
    if (ext && hlo != hhi) {
        return hlo ? dl : dh;
    }
    return mf_minmod(dl, dh);
}

// minmod-limited slope of a cell-centred field across cell i, given its low and high neighbours in
// one direction and whether each exists (a missing neighbour makes that one-sided difference 0, so
// the slope collapses to 0 there — first order at a boundary or beside a NoData cell). The neighbour
// index is read only when its flag is set, so an out-of-range index passed with the flag off is safe.
inline float mf_sl(device const float* a, uint i, uint lo, uint hi, bool hlo, bool hhi, bool ext) {
    float c = a[i];
    float dl = hlo ? (c - a[lo]) : 0.0f;
    float dh = hhi ? (a[hi] - c) : 0.0f;
    float s = mf_minmod_e(dl, dh, hlo, hhi, ext);
    return ext ? fmin(fmax(s, -2.0f * fmax(c, 0.0f)), 2.0f * fmax(c, 0.0f)) : s;
}

// the same for the free surface eta = z + h (reconstructing eta, not h, is what keeps rest well
// balanced at 2nd order).
inline float mf_sle(device const float* z, device const float* h, uint i, uint lo, uint hi,
                    bool hlo, bool hhi, bool ext) {
    float c = z[i] + h[i];
    float dl = hlo ? (c - (z[lo] + h[lo])) : 0.0f;
    float dh = hhi ? ((z[hi] + h[hi]) - c) : 0.0f;
    return mf_minmod_e(dl, dh, hlo, hhi, ext);
}

// the stage-start depth of cell (r, c) for k_cont_fv2's neighbour slopes: hs inside the compute
// window (k_save_fv2 refreshed it this stage), h outside it (no kernel writes h there, and hs may be
// stale from a batch when the window was bigger).
inline float mf_hstart(device const float* h, device const float* hs, uint r, uint c, uint nx,
                       constant Params& p) {
    uint i = r * nx + c;
    bool in = r >= p.r0 && r < p.r0 + p.wr && c >= p.c0 && c < p.c0 + p.wc;
    return in ? hs[i] : h[i];
}

// mf_sle on stage-start depths: the cell's own (hc) and its two neighbours' (hlo_d, hhi_d).
inline float mf_sle_d(device const float* z, uint i, uint lo, uint hi, float hc, float hlo_d,
                      float hhi_d, bool hlo, bool hhi, bool ext) {
    float c = z[i] + hc;
    float dl = hlo ? (c - (z[lo] + hlo_d)) : 0.0f;
    float dh = hhi ? ((z[hi] + hhi_d) - c) : 0.0f;
    return mf_minmod_e(dl, dh, hlo, hhi, ext);
}

// fv2_bed: minmod-limited slope of the DEPTH from given depths (k_cont_fv2's stage-start depths)
inline float mf_slh_d(float hc, float hlo_d, float hhi_d, bool hlo, bool hhi, bool ext) {
    float dl = hlo ? (hc - hlo_d) : 0.0f;
    float dh = hhi ? (hhi_d - hc) : 0.0f;
    float s = mf_minmod_e(dl, dh, hlo, hhi, ext);
    return ext ? fmin(fmax(s, -2.0f * fmax(hc, 0.0f)), 2.0f * fmax(hc, 0.0f)) : s;
}

// minmod-limited slope of the VELOCITY q / h across cell i (primitive variable): the face velocity
// is then bounded by the cell's and its neighbours' velocities (TVD in u), however thin the
// reconstructed depth at the face.
inline float mf_slv(device const float* q, device const float* h, uint i, uint lo, uint hi,
                    bool hlo, bool hhi, bool ext) {
    float c = mf_vel(q[i], h[i]);
    float dl = hlo ? (c - mf_vel(q[lo], h[lo])) : 0.0f;
    float dh = hhi ? (mf_vel(q[hi], h[hi]) - c) : 0.0f;
    return mf_minmod_e(dl, dh, hlo, hhi, ext);
}

struct Slp { float e, u, v, h; };   // slopes of eta, u, v and (fv2_bed) the depth h

// the reconstructed face velocity: the cell's velocity plus half its limited slope, or 0 where the
// reconstructed depth at the face (eta_face - bed) leaves no water to carry it.
inline float mf_fvel(float q, float hc, float half_slope, float hface) {
    return (hface > MF_HVEL) ? mf_vel(q, hc) + half_slope : 0.0f;
}   // minmod slopes of (eta, hu, hv) in one direction

inline Slp mf_slopes(device const float* z, device const float* h, device const float* hu,
                     device const float* hv, uint i, uint lo, uint hi, bool hlo, bool hhi,
                     bool ext) {
    Slp s;
    s.e = mf_sle(z, h, i, lo, hi, hlo, hhi, ext);
    s.u = mf_slv(hu, h, i, lo, hi, hlo, hhi, ext);
    s.v = mf_slv(hv, h, i, lo, hi, hlo, hhi, ext);
    s.h = mf_sl(h, i, lo, hi, hlo, hhi, ext);   // fv2_bed: depth slope, for the reconstructed bed
    return s;
}

// HLLC flux across a face, in the face-normal frame (identical to kernels_fv.metal).
inline F3 mf_hllc(float hL, float hnL, float htL, float hR, float hnR, float htR, float g) {
    F3 f;
    bool dryL = hL <= 0.0f;
    bool dryR = hR <= 0.0f;
    if (dryL && dryR) {
        f.h = 0.0f; f.mn = 0.0f; f.mt = 0.0f;
        return f;
    }
    float cL = sqrt(g * fmax(hL, 0.0f));
    float cR = sqrt(g * fmax(hR, 0.0f));
    float SL, SR;
    if (dryL) {
        SL = hnR - 2.0f * cR;
        SR = hnR + cR;
    } else if (dryR) {
        SL = hnL - cL;
        SR = hnL + 2.0f * cL;
    } else {
        float ustar = 0.5f * (hnL + hnR) + cL - cR;
        float cstar = 0.5f * (cL + cR) + 0.25f * (hnL - hnR);
        SL = fmin(hnL - cL, ustar - cstar);
        SR = fmax(hnR + cR, ustar + cstar);
    }
    float FhL = hL * hnL;
    float FmL = hL * hnL * hnL + 0.5f * g * hL * hL;
    float FhR = hR * hnR;
    float FmR = hR * hnR * hnR + 0.5f * g * hR * hR;
    if (SL >= 0.0f) {
        f.h = FhL; f.mn = FmL; f.mt = FhL * htL;
        return f;
    }
    if (SR <= 0.0f) {
        f.h = FhR; f.mn = FmR; f.mt = FhR * htR;
        return f;
    }
    float inv = 1.0f / (SR - SL);
    float Fh = (SR * FhL - SL * FhR + SL * SR * (hR - hL)) * inv;
    float Fm = (SR * FmL - SL * FmR + SL * SR * (hR * hnR - hL * hnL)) * inv;
    float num = SL * hR * (hnR - SR) - SR * hL * (hnL - SL);
    float den = hR * (hnR - SR) - hL * (hnL - SL);
    float Sstar = (fabs(den) > 1.0e-12f) ? num / den : 0.5f * (SL + SR);
    f.h = Fh;
    f.mn = Fm;
    f.mt = Fh * (Sstar >= 0.0f ? htL : htR);
    return f;
}

// -- water-level (stage) boundary --------------------------------------------------------
// Water-level face j (0 <= j < n_wl) is s_cell[n_src + j] = its edge position
// (W: row, E: ny + row, N: 2 ny + column, S: 2 ny + nx + column) and s_series[n_src + j] = its
// level series (relative to the bed reference). k_begin writes each face's level into
// src[cells + position] at the step start; a position that is not a water-level face holds
// MF_WL_NONE. A deck without water levels has n_wl = 0, src has no slots past the cells, and none
// of this runs.
#define MF_WL_NONE (-1.0e30f)
#define MF_WL_CUT (-1.0e29f)        // a slot above this holds a level
#define S_QBIN 19      // uint, atomic: inflow through the water-level edges this step (MF_FIX m3/s)
#define S_RAIN 20      // float: rainfall rate this step (m/s), added to every valid cell at each stage

// the edge cell of edge position pos
inline uint mf_wl_cell(uint pos, constant Params& p) {
    if (pos < p.ny) {
        return pos * p.nx;                                   // W
    }
    pos -= p.ny;
    if (pos < p.ny) {
        return pos * p.nx + p.nx - 1u;                       // E
    }
    pos -= p.ny;
    if (pos < p.nx) {
        return pos;                                          // N
    }
    return (p.ny - 1u) * p.nx + (pos - p.nx);                // S
}

// -- domain-edge ghost cells (Boann 9 spec, "FV1, FV2 and DG2 edge rules") ------------------
// An edge face is solved exactly like an interior face: a ghost state is built outside the grid
// from the edge cell's own state, and the face takes the same HLLC flux [Toro 2001] between the
// two. The ghost bed is the edge cell's bed, so the Audusse reconstruction [Audusse et al. 2004]
// leaves both depths as they are. The ghost is piecewise constant, so an FV2 / DG2 edge face is
// first order. Velocities are in grid axes; sgn is +1 when the outward normal points along the
// + axis (E and S edges) and -1 when it points along the - axis (W and N edges).
struct Gh { float h, un, ut; };   // ghost depth, normal velocity, tangential velocity

// closed edge: the mirror image of the edge cell (reflection: normal velocity reversed)
inline Gh mf_ghost_wall(float hi, float un, float ut) {
    Gh q;
    q.h = hi;
    q.un = -un;
    q.ut = ut;
    return q;
}

// FREE edge, outflow only: the normal velocity both sides of the face carry. The outward part is
// kept, raised to the normal-depth floor und >= 0 (mf_free_und) and an inward part is cut to 0,
// so the face passes the physical flux of the edge cell's state and never draws water in.
inline float mf_free_un(float un, float und, float sgn) {
    float uo = un;
    if (und > 0.0f) {
        uo = sgn > 0.0f ? fmax(un, und) : fmin(un, -und);
    }
    return sgn > 0.0f ? fmax(uo, 0.0f) : fmin(uo, 0.0f);
}

// HFIX / HVAR edge: water level lev over the edge cell's bed zi. Ghost depth max(lev - zi, 0).
// Subcritical flow: the characteristic leaving the domain carries the Riemann invariant
// u_out + 2 sqrt(g h) to the boundary, so the ghost's outward velocity is
// u_out + 2 (sqrt(g hi) - sqrt(g hg)) [Toro 2001, boundary conditions]. Supercritical outflow
// (u_out >= sqrt(g hi)) takes no condition from outside: the ghost copies the cell. A dry ghost,
// or a ghost next to a dry cell, is at rest (the HLLC dry-bed solution then fills the cell).
// At rest with the level equal to the surface the ghost equals the cell: a lake stays at rest.
inline Gh mf_ghost_level(float lev, float zi, float hi, float un, float ut, float sgn, float g) {
    Gh q;
    q.ut = ut;
    float uo = sgn * un;                      // the cell's normal velocity, + out of the domain
    float ci = sqrt(g * hi);
    if (hi > MF_HVEL && uo >= ci) {
        q.h = hi;
        q.un = un;
        return q;
    }
    q.h = fmax(lev - zi, 0.0f);
    if (q.h <= 0.0f || hi <= MF_HVEL) {
        q.un = 0.0f;
        return q;
    }
    q.un = sgn * (uo + 2.0f * (ci - sqrt(g * q.h)));
    return q;
}

// a water-level face's outward sign (edge position: W rows, then E rows, then N, then S columns)
inline float mf_wl_sgn(uint pos, constant Params& p) {
    return (pos < p.ny || (pos >= 2u * p.ny && pos < 2u * p.ny + p.nx)) ? -1.0f : 1.0f;
}

// whether a water-level face's normal is the x axis (W / E) rather than y (N / S)
inline bool mf_wl_xnormal(uint pos, constant Params& p) {
    return pos < 2u * p.ny;
}

// time series k at time tm (s): linear between the two knots that bracket tm, held at the first
// and last values outside the series, 0 for an empty series. cursor[k] remembers the bracket of
// the previous call (time only moves forward), so a long series is not searched from the start.
inline float mf_series(uint k, float tm, device const uint* ser_off,
                       device const float* ser_t, device const float* ser_q,
                       device uint* cursor) {
    uint first = ser_off[k];
    uint end = ser_off[k + 1];
    if (end <= first) {
        return 0.0f;
    }
    uint last = end - 1u;
    if (tm <= ser_t[first]) {
        return ser_q[first];
    }
    if (tm >= ser_t[last]) {
        return ser_q[last];
    }
    // bracket [a, a + 1] with ser_t[a] < tm <= ser_t[a + 1]; restart if the remembered one is past tm
    uint a = cursor[k];
    if (a < first || a >= last || ser_t[a] > tm) {
        a = first;
    }
    while (a + 1u < last && ser_t[a + 1u] < tm) {
        a += 1u;
    }
    cursor[k] = a;
    float t0 = ser_t[a];
    float span = ser_t[a + 1u] - t0;
    float w = span > 0.0f ? (tm - t0) / span : 1.0f;
    return ser_q[a] + w * (ser_q[a + 1u] - ser_q[a]);
}

inline bool mf_on(device const uint* st, device const uint* ton, uint gx, uint gy,
                  constant Params& p) {
    if (st[S_TILES] == 0u) {
        return true;
    }
    uint tx = (gx < p.wc ? gx : p.wc - 1u) / MF_TILE;
    uint ty = (gy < p.wr ? gy : p.wr - 1u) / MF_TILE;
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    return ton[ty * ntx + tx] != 0u;
}

inline bool mf_face_x(device const uint* st, device const uint* ton, uint gx, uint gy,
                      constant Params& p) {
    if (gy >= p.wr) {
        return false;
    }
    bool right = mf_on(st, ton, gx, gy, p);
    bool left = gx > 0u && mf_on(st, ton, gx - 1u, gy, p);
    return left || right;
}

inline bool mf_face_y(device const uint* st, device const uint* ton, uint gx, uint gy,
                      constant Params& p) {
    if (gx >= p.wc) {
        return false;
    }
    bool south = mf_on(st, ton, gx, gy, p);
    bool north = gy > 0u && mf_on(st, ton, gx, gy - 1u, p);
    return north || south;
}

// -- breaklines (FV2, Boann 14.10.0; FV1's crest-face rules of 11.1.0) -------------------------
//
// The same crest file, block and rules as kernels_fv.metal (breakline.kernel_pack at Params.zbase,
// ok bit 32 / 64 on the face's west / north cell). mf_zfind, mf_crest and mf_crest_cap are
// byte-for-byte copies of FV1's (test_metalflood guards it). A crest face standing above both
// cells' beds is reconstructed on the crest (Audusse 2004, mf_crest) from the two cells' AVERAGE
// depths, not from the MUSCL edge values: a crest is a step, not a resolved slope. k_faces_fv2
// takes the HLLC flux with the crest face depths and the cell-average velocities, then FV1's
// broad-crest cap (mf_crest_cap); k_cont_fv2 takes the same face depth h* back out of that face
// (its -g/2 h*^2 term), so a lake below the crest meets a wall and a lake above it stays at rest.
struct SRM { float sL, sR, bL, bR; };
#define MF_OK_CX 32u
#define MF_OK_CY 64u
#define MF_ZBLK 4u
#define MF_NOCREST (-3.0e38f)

// ser_q offset of crest face (f, axis)'s entry, 0xFFFFFFFF when it has none (13.4.0: structure
// faces read their word 3)
inline uint mf_zfind(device const float* ser_q, uchar okL, uint f, uint axis, constant Params& p) {
    if (p.n_zface == 0u || (okL & (axis == 0u ? MF_OK_CX : MF_OK_CY)) == 0u) {
        return 0xFFFFFFFFu;
    }
    uint key = 2u * f + axis;
    float hi = (float)(key >> 12), lo = (float)(key & 4095u);
    uint a = 0u, b = p.n_zface;
    while (a < b) {
        uint m = (a + b) >> 1;
        uint o = p.zbase + m * MF_ZBLK;
        if (ser_q[o] < hi || (ser_q[o] == hi && ser_q[o + 1u] < lo)) a = m + 1u; else b = m;
    }
    if (a < p.n_zface) {
        uint o = p.zbase + a * MF_ZBLK;
        if (ser_q[o] == hi && ser_q[o + 1u] == lo) return o;
    }
    return 0xFFFFFFFFu;
}

// face depths and bed terms on a crest zc above both cells (Audusse 2004 on the crest)
inline SRM mf_crest(float zL, float hL, float zR, float hR, float zc, float g) {
    SRM o;
    float hg = 0.5f * g;
    o.sL = fmax(0.0f, zL + hL - zc);
    o.sR = fmax(0.0f, zR + hR - zc);
    o.bL = hg * (hL * hL - o.sL * o.sL);
    o.bR = hg * (hR * hR - o.sR * o.sR);
    return o;
}

// the crest's free-overflow cap (Boann 11.1.0): FV1's mf_crest_cap, byte for byte.
#define MF_CREST_C 1.7046f
#define MF_CREST_M 0.67f
inline F3 mf_crest_cap(F3 fl, float etaL, float etaR, float zc, float wc) {
    float eu = fmax(etaL, etaR), ed = fmin(etaL, etaR);
    float sg = etaL > etaR ? 1.0f : -1.0f;
    if (!(eu > zc) || fl.h * sg <= 0.0f) {
        return fl;
    }
    float H = eu - zc, Hd = ed - zc;
    float w = (wc < 0.0f ? -wc : MF_CREST_C) * H * sqrt(H);   // wc < 0: the line's own C is -wc
    if (Hd > MF_CREST_M * H) {
        float s = Hd / H;
        w = w * fmin(1.0f, s * sqrt(1.0f - s) / (MF_CREST_M * sqrt(1.0f - MF_CREST_M)));
    }
    float a = fabs(fl.h);
    if (a > w) {
        float r = w / a;
        fl.h *= r;
        fl.mn *= r;
        fl.mt *= r;
    }
    return fl;
}

// the push a capped crest face owes its upstream cell, on a line with its own C only (wc < 0). The
// cap scales the whole momentum flux, its pressure too, by |q| / |q0|; the stopped part of the
// water still leans on the crest, so without this the next cell piles up and the pool behind it
// stands too low (C 1.2 gave the level of 1.43 on 2 m cells). 0 at the default C.
inline float mf_crest_push(float q0, float q, float etaL, float etaR, float zc, float wc, float g) {
    if (!(wc < 0.0f) || !(fabs(q0) > fabs(q))) {
        return 0.0f;
    }
    float H = fmax(etaL, etaR) - zc;
    return (1.0f - fabs(q) / fabs(q0)) * 0.5f * g * H * H;
}

// -- culverts and pumps (FV2, Boann 14.10.0; FV1's culvert link of 10.7.0 and pump of 13.4.0) ----
//
// The same link as kernels_fv.metal's, on the same inputs (culvert.kernel_pack: the block in ser_q
// at s_cell[n_src + n_wl], one s_cell entry per patch / level / state word, one float per entry at
// the end of src, MF_CBLK floats per culvert), and the same rule functions, byte for byte
// (mf_ctab to mf_culvert_apply; test_boann_culvert guards the copy). k_culv_rate_fv2 (one thread
// per culvert) and k_culv_apply_fv2 (one thread, deck order) run once a step, after the
// predictor's k_begin_fv2, on the cell averages of U^n, and the planned rate is held through both
// SSP-RK2 stages like a point source: each stage adds rate * dt to the cell average and the Heun
// blend leaves exactly rate * dt, so the link moves the planned volume and the two patches keep
// their water to rounding. An outlet cell gets water only (no momentum, FV1's design candidate
// C2); a giving cell keeps the share of its momentum its depth keeps (k_cont_fv2), so its velocity
// does not change and the drawn water takes its momentum. The MUSCL slopes need nothing: they are
// rebuilt from the cell averages every stage. At rest the plan is 0 and nothing moves.
#define MF_CBLK 24u

inline uint mf_cbase(constant Params& p) { return p.n_src + p.n_wl + 1u; }
inline uint mf_ctail(constant Params& p) {
    return mf_cells(p) + (p.n_wl != 0u ? 2u * (p.nx + p.ny) : 0u);
}

inline float mf_ctab(device const float* tb, float hw, float dh, float hwmax, float dhmax,
                     uint nh, uint nt) {
    if (hw <= 0.0f || dh <= 0.0f) {
        return 0.0f;
    }
    float scale = 1.0f;
    if (hw > hwmax) {
        scale = sqrt(hw / hwmax);       // above the table: flow grows as sqrt(head)
        hw = hwmax;
    }
    dh = fmin(dh, dhmax);
    float sh = sqrt(hw / hwmax) * (float)(nh - 1u);
    uint i = (uint)sh;
    i = i > nh - 2u ? nh - 2u : i;
    float fh = sh - (float)i;
    float sd = sqrt(dh / dhmax) * (float)(nt - 1u);
    uint j = (uint)sd;
    j = j > nt - 2u ? nt - 2u : j;
    float fd = sd - (float)j;
    float q00 = tb[i * nt + j], q01 = tb[i * nt + j + 1u];
    float q10 = tb[(i + 1u) * nt + j], q11 = tb[(i + 1u) * nt + j + 1u];
    float q2 = (1.0f - fh) * ((1.0f - fd) * q00 * q00 + fd * q01 * q01) +
               fh * ((1.0f - fd) * q10 * q10 + fd * q11 * q11);
    return scale * sqrt(fmax(q2, 0.0f));
}

// mean level over a patch's wet cells (its lowest bed when none is wet)
inline float mf_patch_eta(device const float* z, device const float* h,
                          device const uint* s_cell, uint s0, uint n, float dry) {
    float es = 0.0f, ws = 0.0f, zmin = 0.0f;
    for (uint s = s0; s < s0 + n; ++s) {
        uint c = s_cell[s];
        zmin = s == s0 ? z[c] : fmin(zmin, z[c]);
        if (h[c] > dry) {
            es += h[c] + z[c];
            ws += 1.0f;
        }
    }
    return ws > 0.0f ? es / ws : zmin;
}

// depth summed over a patch (m; x dx^2 = its water)
inline float mf_patch_depth(device const float* h, device const uint* s_cell, uint s0, uint n) {
    float w = 0.0f;
    for (uint s = s0; s < s0 + n; ++s) {
        w += fmax(h[s_cell[s]], 0.0f);
    }
    return w;
}

// every culvert patch cell's source back to 0
inline void mf_culvert_clear(device float* src, device const uint* s_cell,
                             device const float* ser_q, constant Params& p) {
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const float* hd = blk + k * MF_CBLK;
        uint s0 = (uint)(hd[9] + 0.5f), n = (uint)(hd[10] + 0.5f);
        for (uint s = s0; s < s0 + n; ++s) {
            src[s_cell[s]] = 0.0f;
        }
        s0 = (uint)(hd[11] + 0.5f);
        n = (uint)(hd[12] + 0.5f);
        for (uint s = s0; s < s0 + n; ++s) {
            src[s_cell[s]] = 0.0f;
        }
    }
}

// a pump on the culvert link (Boann 13.4.0; structure.py; kernels_acc9.metal's a9_pump): eqcap < 0
// marks it, hd[2] / hd[3] its on / off intake levels, its table (nt lifts, then nt flows) the
// curve; state word 6 says whether it runs
inline float mf_pump(device const float* tb, uint nt, float e_in, float e_out, float on, float off,
                     device float* stw) {
    float run = stw[6];
    if (run == 0.0f && e_in >= on) {
        run = 1.0f;
    } else if (run != 0.0f && e_in <= off) {
        run = 0.0f;
    }
    stw[6] = run;
    if (run == 0.0f) {
        return 0.0f;
    }
    float lift = e_out - e_in;
    if (lift <= tb[0]) {
        return tb[nt];
    }
    for (uint j = 1u; j < nt; ++j) {
        if (lift <= tb[j]) {
            float f = (lift - tb[j - 1u]) / (tb[j] - tb[j - 1u]);
            return tb[nt + j - 1u] + f * (tb[nt + j] - tb[nt + j - 1u]);
        }
    }
    return tb[2u * nt - 1u];
}

// one culvert's planned rate and state for this step: reads only the settled h / z (U^n) and the
// culvert's own header, and writes only culvert k's own state words cw[s_st..s_st+6] and its patch
// entries' rates cw[s]. It never touches a patch cell's src or the inflow sum, which
// mf_culvert_apply books serially (k_culv_apply_fv2) so two culverts sharing a cell settle the same
// every run.
inline void mf_culvert_rate(device const float* z, device const float* h, device float* src,
                            device const uint* s_cell, device const float* ser_q, float dt,
                            constant Params& p, uint k) {
    uint cb = mf_cbase(p);
    uint ct = mf_ctail(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + ct - cb;          // cw[s]: the float of culvert entry s
    float a = p.dx * p.dx;
    device const float* hd = blk + k * MF_CBLK;
    uint nh = (uint)(hd[5] + 0.5f), nt = (uint)(hd[6] + 0.5f);
    uint s_in = (uint)(hd[9] + 0.5f), n_in = (uint)(hd[10] + 0.5f);
    uint s_out = (uint)(hd[11] + 0.5f), n_out = (uint)(hd[12] + 0.5f);
    uint s_st = (uint)(hd[13] + 0.5f);
    uint l_in = (uint)(hd[17] + 0.5f), m_in = (uint)(hd[18] + 0.5f);
    uint l_out = (uint)(hd[19] + 0.5f), m_out = (uint)(hd[20] + 0.5f);
    float e_in = mf_patch_eta(z, h, s_cell, l_in, m_in, p.dry);
    float e_out = mf_patch_eta(z, h, s_cell, l_out, m_out, p.dry);
    float d_in = mf_patch_depth(h, s_cell, s_in, n_in);
    float d_out = mf_patch_depth(h, s_cell, s_out, n_out);
    float de = e_in - e_out;
    // blockage scenario (10.12.0): sticky once the inlet headwater reaches the trigger
    if (cw[s_st + 6u] == 0.0f && e_in - hd[0] >= hd[23]) {
        cw[s_st + 6u] = 1.0f;
    }
    bool bl = cw[s_st + 6u] != 0.0f;
    float q = 0.0f;
    if (hd[16] < 0.0f) {       // a pump on the link (13.4.0): state word 6 is its run flag
        q = mf_pump(blk + (uint)(hd[7] + 0.5f), nt, e_in, e_out, hd[2], hd[3], cw + s_st);
    } else if (de > 0.0f) {
        q = mf_ctab(blk + (uint)(hd[bl ? 21 : 7] + 0.5f), e_in - hd[0], de, hd[2], hd[3], nh, nt);
    } else if (de < 0.0f) {
        q = -mf_ctab(blk + (uint)(hd[bl ? 22 : 8] + 0.5f), e_out - hd[1], -de, hd[2], hd[4], nh,
                     nt);
    }
    float ain = (float)n_in * a, aout = (float)n_out * a;
    float m = hd[16];
    float qeq = m > 0.0f ? m * fabs(de) * (ain * aout / (ain + aout)) / dt : 3.0e38f;
    if (fabs(q) > qeq) {
        q = q > 0.0f ? qeq : -qeq;
    }
    float tau = hd[14];
    if (tau > 0.0f) {
        float qp = cw[s_st];
        q = qp + (q - qp) * fmin(1.0f, dt / tau);
        if (fabs(q) > qeq) {
            q = q > 0.0f ? qeq : -qeq;
        }
    }
    float dsrc = q > 0.0f ? d_in : d_out;
    if (fabs(q) * dt > hd[15] * dsrc * a) {
        q = (q > 0.0f ? 1.0f : -1.0f) * hd[15] * dsrc * a / dt;
    }
    cw[s_st] = q;
    cw[s_st + 1u] = e_in;
    cw[s_st + 2u] = e_out;
    cw[s_st + 3u] = fmax(cw[s_st + 3u], fabs(q));
    cw[s_st + 4u] = fmax(cw[s_st + 4u], e_in);
    cw[s_st + 5u] = fmax(cw[s_st + 5u], e_out);
    float aq = fabs(q);
    uint g0 = q > 0.0f ? s_in : s_out, gn = q > 0.0f ? n_in : n_out;
    uint r0 = q > 0.0f ? s_out : s_in, rn = q > 0.0f ? n_out : n_in;
    for (uint s = g0; s < g0 + gn; ++s) {
        uint c = s_cell[s];
        float r = (aq > 0.0f && dsrc > 0.0f) ? aq * (fmax(h[c], 0.0f) / dsrc) : 0.0f;
        cw[s] = -r;
    }
    float give = aq / (float)rn;
    for (uint s = r0; s < r0 + rn; ++s) {
        cw[s] = give;
    }
}

// books every culvert's planned patch sources into src, serially in deck order (one thread). Reads
// the rates mf_culvert_rate wrote into cw[], adds each to its patch cell's src, and sums them
// giving-then-receiving per culvert exactly as the old mf_culverts loop did, so a cell shared by
// two culverts and the returned inflow sum (zero but for rounding) stay bit-for-bit across runs.
inline float mf_culvert_apply(device float* src, device const uint* s_cell,
                              device const float* ser_q, constant Params& p) {
    uint cb = mf_cbase(p);
    uint ct = mf_ctail(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + ct - cb;
    float net = 0.0f;
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const float* hd = blk + k * MF_CBLK;
        uint s_in = (uint)(hd[9] + 0.5f), n_in = (uint)(hd[10] + 0.5f);
        uint s_out = (uint)(hd[11] + 0.5f), n_out = (uint)(hd[12] + 0.5f);
        uint s_st = (uint)(hd[13] + 0.5f);
        float q = cw[s_st];
        uint g0 = q > 0.0f ? s_in : s_out, gn = q > 0.0f ? n_in : n_out;
        uint r0 = q > 0.0f ? s_out : s_in, rn = q > 0.0f ? n_out : n_in;
        for (uint s = g0; s < g0 + gn; ++s) {
            src[s_cell[s]] += cw[s];
            net += cw[s];
        }
        for (uint s = r0; s < r0 + rn; ++s) {
            src[s_cell[s]] += cw[s];
            net += cw[s];
        }
    }
    return net;
}

// -- bridges (FV2, Boann 14.10.0; FV1's bridge rules of 10.11.0 / 11.0.0) ----------------------
//
// The same bridgefile, block (bridge.kernel_pack at Params.bbase, ok bit 8 / 16 on the face's west
// / north cell) and rules as kernels_fv.metal, MF_OK_BX to the end of mf_bdrag copied byte for byte
// (test_boann_bridge guards the copy). k_faces_fv2 caps an interior bridge face's HLLC flux on the
// two cell-average levels, with the face's reconstructed depths and velocities; the push each side
// keeps at a capped face (as at a wall: the deck takes the difference) goes into that side's normal
// momentum flux. FV2 keeps one normal momentum flux per face (fxhu / fyhv, the - side's view), so
// the + side's surplus over it is kept past the cells in hs (mf_fsplit, allocated only for a deck
// with bridges) and k_cont_fv2 adds it. The pier drag is FV1's exact implicit loss on each stage's
// momentum. At rest (equal levels) the cap leaves the flux alone and nothing moves.
#define MF_OK_BX 8u
#define MF_OK_BY 16u
#define MF_BBLK 12u
#define MF_BSWITCH 0.05f   // bridge.SWITCH_BAND
#define MF_NOFACE 0xFFFFFFFFu

// ser_q offset of bridge face (f, axis)'s entry; MF_NOFACE when it has none
inline uint mf_bface(device const float* ser_q, uint f, uint axis, constant Params& p) {
    uint key = 2u * f + axis;
    float hi = (float)(key >> 12), lo = (float)(key & 4095u);
    uint a = 0u, b = p.n_bface;              // binary search over the sorted keys
    while (a < b) {
        uint m = (a + b) >> 1;
        uint o = p.bbase + m * MF_BBLK;
        if (ser_q[o] < hi || (ser_q[o] == hi && ser_q[o + 1u] < lo)) a = m + 1u; else b = m;
    }
    if (a < p.n_bface) {
        uint o = p.bbase + a * MF_BBLK;
        if (ser_q[o] == hi && ser_q[o + 1u] == lo) return o;
    }
    return MF_NOFACE;
}

struct BF { float h, mn, mt, bL, bR; };

// the cap of rules 2 on an interior bridge face's flux fl (face-normal frame): eL / eR the two
// surfaces, zf the face bed, sL / sR the face depths, tL / tR the tangential velocities, bL / bR
// the bed terms
inline BF mf_bridge_cap(device const float* ser_q, uint o, float eL, float eR, float zf, float sL,
                        float sR, float tL, float tR, float g, F3 fl, float bL, float bR,
                        float hL, float hR, float nL, float nR) {
    BF out;
    out.h = fl.h; out.mn = fl.mn; out.mt = fl.mt; out.bL = bL; out.bR = bR;
    if (ser_q[o + 10u] < 1.5f || eL == eR) {
        return out;
    }
    float zlow = ser_q[o + 2u], ztop = ser_q[o + 3u], beta = ser_q[o + 4u];
    float eu = fmax(eL, eR), ed = fmin(eL, eR);
    float sg = eL > eR ? 1.0f : -1.0f;
    // upstream energy level: + the upstream cell's velocity head (moving toward the bridge only,
    // at most critical: h / 2) [11.0.0]
    float hu = sg > 0.0f ? hL : hR;
    float nu = (sg > 0.0f ? nL : nR) * sg, tu = sg > 0.0f ? tL : tR;
    float E = eu;
    if (nu > 0.0f && hu > MF_HVEL) {
        E = eu + fmin((nu * nu + tu * tu) / (2.0f * g), 0.5f * hu);
    }
    if (E <= zlow || fl.h * sg <= 0.0f) {
        return out;
    }
    float Z = fmax(zlow - zf, 0.0f);
    float a = Z * (1.0f - beta);
    float qf = ser_q[o + 6u] * a * sqrt(2.0f * g * fmax(E - zf - 0.5f * Z, 0.0f));
    float qs = ser_q[o + 7u] * a * sqrt(2.0f * g * (E - ed));
    // outlet free: sluice; tailwater above the low chord: orifice (straight blend over the first
    // MF_BSWITCH of the opening height)
    float wb = Z > 0.0f ? fmin(fmax((ed - zlow) / (MF_BSWITCH * Z), 0.0f), 1.0f) : 1.0f;
    float cap = qf + wb * (qs - qf);
    if (E > ztop) {
        float H = E - ztop, Hd = ed - ztop, M = ser_q[o + 9u];
        float w = ser_q[o + 8u] * H * sqrt(H);
        if (Hd > M * H) {
            float sr = Hd / H;
            w = w * fmin(1.0f, sr * sqrt(1.0f - sr) / (M * sqrt(1.0f - M)));
        }
        cap = cap + w;
    }
    if (fabs(fl.h) <= cap) {
        return out;
    }
    float q = sg * cap;
    // the upstream cell gives the water at its own face velocity; the water leaves through the
    // opening (at most the upstream face depth deep, less the piers, plus the depth over the deck)
    // and carries the opening's velocity into the downstream cell. The deck takes the difference.
    float su = sg > 0.0f ? sL : sR;
    float ao = fmin(su, Z) * (1.0f - beta) + (eu > ztop ? fmin(eu - ztop, su) : 0.0f);
    float mu = su > MF_HVEL ? q * q / su : 0.0f;
    float md = ao > MF_HVEL ? q * q / ao : mu;
    out.h = q;
    out.mn = sg > 0.0f ? mu : md;                // the - (L) side's view
    float mo = sg > 0.0f ? md : mu;              // the + (R) side's view
    out.mt = q * (sg > 0.0f ? tL : tR);
    out.bL = bL + 0.5f * g * sL * sL;
    out.bR = bR + 0.5f * g * sR * sR + (mo - out.mn);
    return out;
}

// a bridge face's pier drag rate on one of its cells, per unit speed: Cd beta' / (4 dx), the
// cell's surface eta, the face's two beds zL / zR (0 when the face has no entry or the cell is
// at or below the face bed)
inline float mf_bdrag(device const float* ser_q, uint f, uint axis, float zL, float zR, float eta,
                      constant Params& p) {
    uint o = mf_bface(ser_q, f, axis, p);
    if (o == MF_NOFACE) {
        return 0.0f;
    }
    float zf = fmax(zL, zR);
    if (eta <= zf) {
        return 0.0f;
    }
    float below = fmin(fmax((ser_q[o + 2u] - zf) / (eta - zf), 0.0f), 1.0f);
    return ser_q[o + 5u] * ser_q[o + 4u] * below / (4.0f * p.dx);
}


// where the + side's normal momentum surplus of face (f, axis) is kept: past the cells in hs, x
// faces then y faces (only a deck with bridges has the room; see the bridges above)
inline uint mf_fsplit(uint f, uint axis, constant Params& p) {
    return mf_cells(p) + (axis == 0u ? f : p.ny * (p.nx + 1u) + f);
}

// -- weirs, roads and gates (FV2, Boann 14.10.0; FV1's face structures of 13.4.0) -------------
//
// The same structure file, block and laws as kernels_fv.metal: a structure face is a crest face
// whose word 3 is 1 + its structure's row in the law block after the crest entries. MF_SBLK to
// the end of mf_structure is a byte-for-byte copy of FV1's (a test guards it). k_faces_fv2
// reconstructs the face on its crest / sill from the cell averages and takes the law's flux and
// each side's momentum from mf_structure, called with zero bed terms: it then returns the push
// each side adds (the - side's rides fxhu, the + side's surplus the face's hs word, as bridges),
// and k_cont_fv2 takes the crest face depth h* back out on each side. Pumps ride the culvert link.
#define MF_SBLK 8u
#define MF_SLIN 0.95f
#define MF_SSWITCH 0.05f

inline float mf_villemonte(float s, float n) {
    if (s <= 0.0f) return 1.0f;
    if (s >= 1.0f) return 0.0f;
    if (s < MF_SLIN) return pow(1.0f - pow(s, n), 0.385f);
    return pow(1.0f - pow(MF_SLIN, n), 0.385f) * (1.0f - s) / (1.0f - MF_SLIN);
}

// series k at time tm without the shared cursor (k_faces runs on many threads): linear between
// knots, held at the ends
inline float mf_series_ro(uint k, float tm, device const uint* ser_off,
                          device const float* ser_t, device const float* ser_q) {
    uint first = ser_off[k], end = ser_off[k + 1];
    if (end <= first) return 0.0f;
    if (tm <= ser_t[first]) return ser_q[first];
    for (uint a = first + 1u; a < end; ++a) {
        if (tm <= ser_t[a]) {
            float span = ser_t[a] - ser_t[a - 1u];
            float w = span > 0.0f ? (tm - ser_t[a - 1u]) / span : 1.0f;
            return ser_q[a - 1u] + w * (ser_q[a] - ser_q[a - 1u]);
        }
    }
    return ser_q[end - 1u];
}

// a structure face's flux. o: its crest entry; zs: its crest / sill (on the bed datum); sL / sR,
// bL / bR: the face depths and bed terms on it; aL / aR, atL / atR: the depths and tangential
// velocities of the face's own two cells; eL / eR, nL / nR, tL / tR, hL / hR: the level, normal
// and tangential velocity and depth of the cells the law reads, one cell further out on each
// side (the cell next to a crest sits in its drawdown; the face's own cell at the grid's edge)
inline BF mf_structure(device const float* ser_q, uint o, float zs, float sL, float sR, float bL,
                       float bR, float aL, float aR, float atL, float atR, float eL, float eR,
                       float nL, float nR, float tL, float tR, float hL, float hR, float g,
                       float tm, device const uint* ser_off, device const float* ser_t,
                       constant Params& p) {
    BF out;
    uint w0 = p.zbase + p.n_zface * MF_ZBLK + ((uint)(ser_q[o + 3u] + 0.5f) - 1u) * MF_SBLK;
    device const float* w = ser_q + w0;
    float eu = fmax(eL, eR), ed = fmin(eL, eR);
    float q = 0.0f;
    float a = 3.0e38f;
    if (w[0] > 1.5f) {
        a = fmax(mf_series_ro((uint)(w[5] + 0.5f), tm, ser_off, ser_t, ser_q), 0.0f);
    }
    if (eu - zs > p.dry && eL != eR && a > 0.0f) {
        // upstream energy level: + the read cell's velocity head (moving toward the face only,
        // at most critical: h / 2), as bridges
        float sg = eL > eR ? 1.0f : -1.0f;
        float hu = sg > 0.0f ? hL : hR;
        float nu = (sg > 0.0f ? nL : nR) * sg, tu = sg > 0.0f ? tL : tR;
        float E = eu;
        if (nu > 0.0f && hu > MF_HVEL) {
            E = eu + fmin((nu * nu + tu * tu) / (2.0f * g), 0.5f * hu);
        }
        float H = E - zs, Hd = fmax(ed - zs, 0.0f);
        q = w[1] * H * sqrt(H) * mf_villemonte(Hd / H, w[4]);
        if (w[0] > 1.5f && H > a) {
            float qf = w[2] * a * sqrt(2.0f * g * H) / sqrt(1.0f + w[2] * a / H);
            float qg = qf;
            if (Hd > a) {
                float qs = w[3] * a * sqrt(2.0f * g * fmax(H - Hd, 0.0f));
                float wb = fmin(fmax((Hd - a) / (MF_SSWITCH * a), 0.0f), 1.0f);
                qg = qf + wb * (fmin(qs, qf) - qf);
            }
            q = fmin(q, qg);
        }
        q = q * w[6];
    }
    // the law replaces the flux (an HLLC flux reconstructed on a step passes about half the
    // broad-crest flow, 0.93 against 1.705 H^1.5, so a cap would rarely bind), from the higher
    // read level to the lower
    bool fromL = eL > eR;
    float sgv = fromL ? sL : sR;
    // no more than the giving cell's own face depth can pass in a step (its wave speed bounds
    // it, as the CFL step assumes): the read cell one further out can be full while this one is
    // still filling
    q = fmin(q, sgv * sqrt(g * sgv));
    float qc = fromL ? q : -q;
    // the jet: at most as fast as over the crest / through the opening, no slower than the
    // receiving cell's own depth carries it (a drowned jet spreads into the pool)
    float ao = fmax(fromL ? aR : aL, fmin(sgv, a));
    float mg = sgv > MF_HVEL ? qc * qc / sgv : 0.0f;
    float mj = ao > MF_HVEL ? qc * qc / ao : mg;
    out.h = qc;
    out.mn = fromL ? mg : mj;                    // the - (L) side's view
    float mo = fromL ? mj : mg;                  // the + (R) side's view
    out.mt = qc * (fromL ? atL : atR);
    out.bL = bL + 0.5f * g * sL * sL;
    out.bR = bR + 0.5f * g * sR * sR + (mo - out.mn);
    return out;
}

// -- kernels --------------------------------------------------------------------------------

// one thread each: set the RK2 stage for the dispatches that follow in the plan.
kernel void k_stage_p_fv2(MF_ARGS_FV2) { st[S_STAGE] = 0u; }
kernel void k_stage_c_fv2(MF_ARGS_FV2) { st[S_STAGE] = 1u; }

// The step for a cell that a point source fills (15.0.1). S_WMAX knows only the water already there,
// so on dry ground a step used to be initial_tstep long whatever the inflow: the predictor stood the
// step's whole inflow up in the cell and the corrector, its dt set before that water was there,
// drained more than the cell held (the depth clip then made the difference). Where the step would
// more than double the cell's depth, the wave speed of the depth it ends at counts too:
// dt (un + sqrt(g (hc + r dt))) <= cfl dx, r = q / dx^2, un the cell's larger |velocity component|.
// Newton from above on a convex function: every iterate stays on the upper side of the root. A
// source in water it does not double (an established flow) leaves the step alone.
inline float mf_src_dt(float dt, float q, float hc, float un, float cfl, float dx, float g) {
    float r = q / (dx * dx);
    float h0 = fmax(hc, 0.0f);
    if (!(r * dt > h0)) {
        return dt;
    }
    float t = dt;
    for (uint k = 0u; k < 40u; ++k) {
        float c = sqrt(g * (h0 + r * t));
        float f = t * (un + c) - cfl * dx;
        if (!(f > 1.0e-4f * cfl * dx)) {
            break;                                     // the step already fits, or has converged
        }
        t -= f / (un + c + 0.5f * t * g * r / c);
    }
    return t;
}

// one thread: at stage 0, the step's dt from the CFL condition (max wave speed of U^n over the
// window) and the source rates at the start of the step, and save U^n for the RK2 blend. At stage
// 1 dt is already set (reused) and U^n is already saved, so this only resets the per-step atomics.
kernel void k_begin_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    uint stage = st[S_STAGE];
    if (stage == 0u) {
        float t = sf[S_T];
        float rem = p.t_end - t;
        if (!(rem > MF_TEPS)) {
            sf[S_DT] = 0.0f;
            return;
        }
        float wm = as_type<float>(st[S_WMAX]);
        // water levels at the step start, written where k_faces reads them
        for (uint j = 0; j < p.n_wl; ++j) {
            uint k = p.n_src + j;
            float lev = mf_series(s_series[k], p.t0 + t, ser_off, ser_t, ser_q, cursor);
            src[mf_cells(p) + s_cell[k]] = lev;
            uint e = mf_wl_cell(s_cell[k], p);
            // the ghost's own wave speed counts in the CFL (spec ghost, see mf_ghost_level)
            float he = h[e];
            bool xn = mf_wl_xnormal(s_cell[k], p);
            float ue = mf_vel(hu[e], he);
            float ve = mf_vel(hv[e], he);
            Gh gq = mf_ghost_level(lev, z[e], he, xn ? ue : ve, xn ? ve : ue,
                                   mf_wl_sgn(s_cell[k], p), p.g);
            wm = fmax(wm, sqrt(gq.un * gq.un + gq.ut * gq.ut) + sqrt(p.g * gq.h));
        }
        float cfl = fmin(p.alpha, MF_CFL_CAP);
        float dt = p.dt0;
        if (wm > 1.0e-6f) {
            dt = fmin(dt, cfl * p.dx / wm);
        }
        float tm = p.t0 + t;
        if (p.n_culv != 0u) {
            mf_culvert_clear(src, s_cell, ser_q, p);   // before the point sources, which a cell may share
        }
        for (uint i = 0; i < p.n_src; ++i) {
            src[s_cell[i]] = 0.0f;
        }
        float qin = 0.0f;
        for (uint i = 0; i < p.n_src; ++i) {
            float q = mf_series(s_series[i], tm, ser_off, ser_t, ser_q, cursor);
            src[s_cell[i]] += q;
            qin += q;
        }
        // the inflow's own wave speed counts in the CFL (mf_src_dt); sources sharing a cell are
        // summed by now
        for (uint i = 0; i < p.n_src; ++i) {
            uint e = s_cell[i];
            if (src[e] > 0.0f) {
                float he = h[e];
                dt = mf_src_dt(dt, src[e], he, fmax(fabs(mf_vel(hu[e], he)), fabs(mf_vel(hv[e], he))),
                               cfl, p.dx, p.g);
            }
        }
        if (p.clip_end != 0u && dt >= rem) {
            dt = rem;
        }
        sf[S_DT] = dt;
        sf[S_QIN] = qin;
        sf[S_VIN] += qin * dt;
        // the culverts are planned by k_culv_rate_fv2 and booked by k_culv_apply_fv2, dispatched
        // after this kernel at the predictor only when p.n_culv != 0 (backends._fv2_plan, the CPU
        // mf_run_batch); the corrector keeps the src they set
        // rainfall: one rate (m/s) over the whole grid, sampled at the step start like the other
        // series (FV1's); k_cont_fv2 adds rate * dt of depth at each stage, so the Heun blend
        // books rate * dt
        if (p.rain != 0u) {
            float rr = fmax(mf_series(p.n_series, tm, ser_off, ser_t, ser_q, cursor), 0.0f);
            sf[S_RAIN] = rr;
            sf[S_RAIND] += rr * dt;
        }
    }
    st[S_WNEXT] = 0u;
    // the edge outflow is summed over BOTH stages: the Heun blend U^n+1 = (U^n + U* + dt L(U*)) / 2
    // moves 0.5 dt (F(U^n) + F(U*)) through each face, so k_end books half the two-stage sum
    // (counting only the corrector's flux mis-booked up to ~1 % of a draining basin's volume)
    if (stage == 0u) {
        st[S_QOUT] = 0u;
        st[S_QOUT2] = 0u;
        st[S_QBIN] = 0u;
        st[S_QBIN2] = 0u;
    }
}

// every cell of the window, at both stages: save the stage-start depth into hs, which k_cont_fv2
// reads for its neighbours' eta-slopes (it overwrites h in place, so reading h there would be a
// read-after-write race between cells: the answer would depend on the order the cells run in). At the
// predictor (stage 0) it also saves U^n into h0/hu0/hv0 for the RK2 blend. The minmod slopes are not
// stored (Metal's 31-buffer cap); they are recomputed inline in k_faces_fv2 and k_cont_fv2.
kernel void k_save_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * p.nx + c;
    hs[i] = h[i];
    if (st[S_STAGE] != 0u) {
        return;
    }
    h0[i] = h[i];
    hu0[i] = hu[i];
    hv0[i] = hv[i];
}

// FREE-edge outflow floor: the Manning normal-depth velocity of the edge cell's depth, on the
// smaller of the water-surface fall and the bed fall to the edge cell from the cell one step
// inward, so a flooded basin that decelerates into a FREE boundary still drains instead of
// ponding. 0 when either does not fall outward, and at an established outflow the cell's own
// velocity already exceeds it, so the transmissive outflow is only ever raised, never cut.
// Boann 14.0.0: the bed fall caps it. On the surface fall alone the floor fed itself: it drained
// the edge cell, which steepened the surface into it, which raised the floor, until the edge cell
// held a few cm moving at 20 m/s and the momentum it carried out backed the river up behind it
// (a 200 m channel at normal depth 1.42 m stood at 2.6 m at 2 m cells, 4.6 m at 1 m).
inline float mf_free_und(float etac, float etain, float hc, float n2c, float dx, float zc,
                         float zin) {
    float slope = fmin(etain - etac, zin - zc) / dx;
    // deadband: a surface flat to within MF_SLOPE_EPS has no drainage drive, and sqrt(slope) is
    // ill-conditioned as slope -> 0, so below it the transmissive flux stands (keeps engines matched).
    if (slope <= MF_SLOPE_EPS || hc <= MF_HVEL) {
        return 0.0f;
    }
    return sqrt(slope) * pow(hc, 2.0f / 3.0f) / sqrt(fmax(n2c, 1e-12f));
}

// one domain-edge face, built from the spec's ghost table and solved with the interior HLLC flux,
// the ghost on the outward side. lev: the face's water level (> MF_WL_CUT on an HFIX / HVAR face);
// fr: the edge is FREE (else closed); hi, un, ut, zi, n2i: the edge cell (grid-axis velocities);
// etain, zin: the surface and bed of the cell one step inward, has_in false on a one-cell-wide
// grid; sgn: the outward sign. The flux is in grid axes. qout / qin collect the volume rate per unit width that
// leaves / enters through the face (FREE and water-level faces; a closed face passes none).
inline F3 mf_edge_face(float lev, bool fr, bool has_in, float etain, float zin, float zi, float hi,
                       float un, float ut, float n2i, float sgn, float dx, float g,
                       thread float* qout, thread float* qin) {
    F3 fl;
    fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
    bool level = lev > MF_WL_CUT;
    Gh gq;
    if (level) {
        gq = mf_ghost_level(lev, zi, hi, un, ut, sgn, g);
    } else if (!(hi > MF_HVEL)) {
        return fl;                    // a dry cell at a FREE or closed edge: nothing crosses
    } else if (fr) {
        float und = has_in ? mf_free_und(zi + hi, etain, hi, n2i, dx, zi, zin) : 0.0f;
        un = mf_free_un(un, und, sgn);
        gq.h = hi;
        gq.un = un;
        gq.ut = ut;
    } else {
        gq = mf_ghost_wall(hi, un, ut);
    }
    fl = sgn > 0.0f ? mf_hllc(hi, un, ut, gq.h, gq.un, gq.ut, g)
                    : mf_hllc(gq.h, gq.un, gq.ut, hi, un, ut, g);
    if (level || fr) {
        float qo = sgn > 0.0f ? fl.h : -fl.h;      // mass flux out of the domain
        *qout += fmax(qo, 0.0f);
        if (level) {
            *qin += fmax(-qo, 0.0f);
        }
    }
    return fl;
}

// every face of the window: HLLC flux of the MUSCL-reconstructed, hydrostatically reconstructed
// states. Same face ownership and domain-edge ghosting as kernels_fv.metal, but each side's state
// is extrapolated a half cell with its limited slope. The Audusse bed source is added in k_cont_fv2
// (it recomputes the cell's own reconstructed edge depths and edge beds from the same slopes),
// well balanced at 2nd order: at rest the eta-slope vanishes, both face depths are min(h_L+, h_R-),
// and the cell terms reduce to g hbar s_eta = 0 (fv2_bed v2).
kernel void k_faces_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    float g = p.g;
    float outflow = 0.0f;
    float wlin = 0.0f;               // water in through a water-level edge
    bool xon = mf_face_x(st, ton, gid.x, gid.y, p);
    bool yon = mf_face_y(st, ton, gid.x, gid.y, p);

    if (xon) {                        // x-face at (row r, face column c), 0..nx
        uint f = r * (nx + 1u) + c;
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (c > 0u && c < nx) {       // interior face between l and rr
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            if (ok[l] != 0 && ok[rr] != 0) {
                // x-slopes of L and R, computed inline from their own x-neighbours
                bool hlL = (c > 1u) && ok[l - 1u] != 0;          // L's left neighbour
                Slp sL = mf_slopes(z, h, hu, hv, l, (c > 1u) ? l - 1u : l, rr, hlL, true,
                                   c == 1u && (p.free_mask & MF_W) != 0u);
                bool hhR = (c + 1u < nx) && ok[rr + 1u] != 0;    // R's right neighbour
                Slp sR = mf_slopes(z, h, hu, hv, rr, l, (c + 1u < nx) ? rr + 1u : rr, true, hhR,
                                   c + 1u == nx && (p.free_mask & MF_E) != 0u);
                // reconstructed free surface at the shared face: L from its +x edge, R from its -x
                float etaL = (z[l] + h[l]) + 0.5f * sL.e;
                float etaR = (z[rr] + h[rr]) - 0.5f * sR.e;
                // fv2_bed: second-order hydrostatic reconstruction (Audusse et al. 2004): the edge
                // depth is reconstructed too, and the edge bed is eta - h there, so the face bed
                // matches the reconstructed surface (it was the first-order max(z_l, z_r))
                float hLe = h[l] + 0.5f * sL.h;
                float hRe = h[rr] - 0.5f * sR.h;
                float zf = fmax(etaL - hLe, etaR - hRe);
                float hLs = fmax(0.0f, etaL - zf);
                float hRs = fmax(0.0f, etaR - zf);
                float uL = mf_fvel(hu[l], h[l], 0.5f * sL.u, hLe);
                float vL = mf_fvel(hv[l], h[l], 0.5f * sL.v, hLe);
                float uR = mf_fvel(hu[rr], h[rr], -0.5f * sR.u, hRe);
                float vR = mf_fvel(hv[rr], h[rr], -0.5f * sR.v, hRe);
                float zl = z[l], zr = z[rr];
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[l], f, 0u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zl, zr);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                float zs = fmax(zc, fmax(zl, zr));     // a crest's, or a structure's crest / sill
                if (crest || sface) {
                    // on the crest from the cell averages (a crest is a step, not a slope);
                    // k_cont_fv2 takes the same h* back out
                    SRM sc = mf_crest(zl, h[l], zr, h[rr], zs, g);
                    hLs = sc.sL; hRs = sc.sR;
                    uL = mf_vel(hu[l], h[l]); vL = mf_vel(hv[l], h[l]);
                    uR = mf_vel(hu[rr], h[rr]); vR = mf_vel(hv[rr], h[rr]);
                }
                fl = mf_hllc(hLs, uL, vL, hRs, uR, vR, g);
                // a structure or capped bridge face: the push each side adds (FV1's laws, called
                // with zero bed terms); the - side's rides fxhu, the + side's surplus hs
                float bxL = 0.0f, bxR = 0.0f;
                bool split = false;
                if (sface) {
                    uint l2 = (c >= 2u && ok[l - 1u] != 0) ? l - 1u : l;
                    uint r2 = (c + 1u < nx && ok[rr + 1u] != 0) ? rr + 1u : rr;
                    BF sf2 = mf_structure(ser_q, zo, zs, hLs, hRs, 0.0f, 0.0f, h[l], h[rr], vL, vR,
                                          z[l2] + h[l2], z[r2] + h[r2], mf_vel(hu[l2], h[l2]),
                                          mf_vel(hu[r2], h[r2]), mf_vel(hv[l2], h[l2]),
                                          mf_vel(hv[r2], h[r2]), h[l2], h[r2], g, p.t0 + sf[S_T],
                                          ser_off, ser_t, p);
                    fl.h = sf2.h; fl.mn = sf2.mn; fl.mt = sf2.mt; bxL = sf2.bL; bxR = sf2.bR;
                    split = true;
                } else if (crest) {
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zl + h[l], zr + h[rr], zc, ser_q[zo + 3u]);
                    if (ser_q[zo + 3u] < 0.0f) {   // a line with its own C: the push
                        float pu = mf_crest_push(q0, fl.h, zl + h[l], zr + h[rr], zc,
                                                 ser_q[zo + 3u], g);
                        if (fl.h > 0.0f) { bxL += pu; pL = pu; } else { bxR += pu; pR = pu; }
                        split = true;
                    }
                }
                if (p.n_bface != 0u && (ok[l] & MF_OK_BX) != 0u) {
                    uint bo = mf_bface(ser_q, f, 0u, p);
                    if (bo != MF_NOFACE) {
                        BF bf = mf_bridge_cap(ser_q, bo, zl + h[l], zr + h[rr],
                                              crest ? zc : fmax(zl, zr), hLs, hRs, vL, vR, g, fl,
                                              bxL, bxR, h[l], h[rr], uL, uR);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt; bxL = bf.bL; bxR = bf.bR;
                        split = true;
                    }
                }
                if (split) {
                    fl.mn += bxL;
                    hs[mf_fsplit(f, 0u, p)] = bxR - bxL;
                }
            } else if (ok[l] != 0 && h[l] > MF_HVEL) {  // NoData on the right: a wall, as at the domain edge
                float wn = mf_vel(hu[l], h[l]);
                float wt = mf_vel(hv[l], h[l]);
                fl = mf_hllc(h[l], wn, wt, h[l], -wn, wt, g);
            } else if (ok[rr] != 0 && h[rr] > MF_HVEL) {  // NoData on the left: a wall
                float wn = mf_vel(hu[rr], h[rr]);
                float wt = mf_vel(hv[rr], h[rr]);
                fl = mf_hllc(h[rr], -wn, wt, h[rr], wn, wt, g);
            }
        } else {                      // domain edge: W (c == 0, cell on the + side) or E (c == nx)
            bool west = c == 0u;
            uint ii = west ? r * nx : r * nx + nx - 1u;
            if (ok[ii] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + (west ? r : ny + r)] : MF_WL_NONE;
                uint jn = nx > 1u ? (west ? ii + 1u : ii - 1u) : ii;   // one step inward
                bool fr = (p.free_mask & (west ? MF_W : MF_E)) != 0u;
                // the edge cell's state at the edge (its slope is 0 but at a FREE edge, so
                // elsewhere this is the cell's own state, bit for bit)
                bool hin = nx > 1u && ok[jn] != 0;
                Slp se = west ? mf_slopes(z, h, hu, hv, ii, ii, jn, false, hin, fr)
                              : mf_slopes(z, h, hu, hv, ii, jn, ii, hin, false, fr);
                float hs2 = west ? -0.5f : 0.5f;
                float hi = h[ii] + hs2 * se.h;
                fl = mf_edge_face(lev, fr, nx > 1u, z[jn] + h[jn], z[jn], z[ii], hi,
                                  mf_fvel(hu[ii], h[ii], hs2 * se.u, hi),
                                  mf_fvel(hv[ii], h[ii], hs2 * se.v, hi), n2[ii],
                                  west ? -1.0f : 1.0f, p.dx, g, &outflow, &wlin);
            }
        }
        fxh[f] = fl.h;
        fxhu[f] = fl.mn;
        fxhv[f] = fl.mt;
    }

    if (yon) {                        // y-face at (face row r, col c), 0..ny. Normal = y (south +).
        uint f = r * nx + c;
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (r > 0u && r < ny) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0) {
                // y-slopes of U and D, computed inline from their own y-neighbours (stride nx)
                bool hlU = (r > 1u) && ok[u - nx] != 0;          // U's up neighbour
                Slp sU = mf_slopes(z, h, hu, hv, u, (r > 1u) ? u - nx : u, d, hlU, true,
                                   r == 1u && (p.free_mask & MF_N) != 0u);
                bool hhD = (r + 1u < ny) && ok[d + nx] != 0;     // D's down neighbour
                Slp sD = mf_slopes(z, h, hu, hv, d, u, (r + 1u < ny) ? d + nx : d, true, hhD,
                                   r + 1u == ny && (p.free_mask & MF_S) != 0u);
                float etaU = (z[u] + h[u]) + 0.5f * sU.e;
                float etaD = (z[d] + h[d]) - 0.5f * sD.e;
                float hUe = h[u] + 0.5f * sU.h;   // fv2_bed: reconstructed edge depths and bed
                float hDe = h[d] - 0.5f * sD.h;
                float zf = fmax(etaU - hUe, etaD - hDe);
                float hUs = fmax(0.0f, etaU - zf);
                float hDs = fmax(0.0f, etaD - zf);
                float nU = mf_fvel(hv[u], h[u], 0.5f * sU.v, hUe);
                float tU = mf_fvel(hu[u], h[u], 0.5f * sU.u, hUe);
                float nD = mf_fvel(hv[d], h[d], -0.5f * sD.v, hDe);
                float tD = mf_fvel(hu[d], h[d], -0.5f * sD.u, hDe);
                float zu = z[u], zd = z[d];
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[u], f, 1u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zu, zd);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                float zs = fmax(zc, fmax(zu, zd));
                if (crest || sface) {
                    SRM sc = mf_crest(zu, h[u], zd, h[d], zs, g);
                    hUs = sc.sL; hDs = sc.sR;
                    nU = mf_vel(hv[u], h[u]); tU = mf_vel(hu[u], h[u]);
                    nD = mf_vel(hv[d], h[d]); tD = mf_vel(hu[d], h[d]);
                }
                fl = mf_hllc(hUs, nU, tU, hDs, nD, tD, g);
                float byU = 0.0f, byD = 0.0f;
                bool split = false;
                if (sface) {
                    uint u2 = (r >= 2u && ok[u - nx] != 0) ? u - nx : u;
                    uint d2 = (r + 1u < ny && ok[d + nx] != 0) ? d + nx : d;
                    BF sf2 = mf_structure(ser_q, zo, zs, hUs, hDs, 0.0f, 0.0f, h[u], h[d], tU, tD,
                                          z[u2] + h[u2], z[d2] + h[d2], mf_vel(hv[u2], h[u2]),
                                          mf_vel(hv[d2], h[d2]), mf_vel(hu[u2], h[u2]),
                                          mf_vel(hu[d2], h[d2]), h[u2], h[d2], g, p.t0 + sf[S_T],
                                          ser_off, ser_t, p);
                    fl.h = sf2.h; fl.mn = sf2.mn; fl.mt = sf2.mt; byU = sf2.bL; byD = sf2.bR;
                    split = true;
                } else if (crest) {
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zu + h[u], zd + h[d], zc, ser_q[zo + 3u]);
                    if (ser_q[zo + 3u] < 0.0f) {   // a line with its own C: the push
                        float pu = mf_crest_push(q0, fl.h, zu + h[u], zd + h[d], zc,
                                                 ser_q[zo + 3u], g);
                        if (fl.h > 0.0f) { byU += pu; pL = pu; } else { byD += pu; pR = pu; }
                        split = true;
                    }
                }
                if (p.n_bface != 0u && (ok[u] & MF_OK_BY) != 0u) {
                    uint bo = mf_bface(ser_q, f, 1u, p);
                    if (bo != MF_NOFACE) {
                        BF bf = mf_bridge_cap(ser_q, bo, zu + h[u], zd + h[d],
                                              crest ? zc : fmax(zu, zd), hUs, hDs, tU, tD, g, fl,
                                              byU, byD, h[u], h[d], nU, nD);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt; byU = bf.bL; byD = bf.bR;
                        split = true;
                    }
                }
                if (split) {
                    fl.mn += byU;
                    hs[mf_fsplit(f, 1u, p)] = byD - byU;
                }
            } else if (ok[u] != 0 && h[u] > MF_HVEL) {  // NoData on the south: a wall, as at the domain edge
                float wn = mf_vel(hv[u], h[u]);
                float wt = mf_vel(hu[u], h[u]);
                fl = mf_hllc(h[u], wn, wt, h[u], -wn, wt, g);
            } else if (ok[d] != 0 && h[d] > MF_HVEL) {  // NoData on the north: a wall
                float wn = mf_vel(hv[d], h[d]);
                float wt = mf_vel(hu[d], h[d]);
                fl = mf_hllc(h[d], -wn, wt, h[d], wn, wt, g);
            }
        } else {                      // domain edge: N (r == 0, cell on the + side) or S (r == ny)
            bool north = r == 0u;
            uint ii = north ? c : (ny - 1u) * nx + c;
            if (ok[ii] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + 2u * ny + (north ? c : nx + c)] : MF_WL_NONE;
                uint jn = ny > 1u ? (north ? ii + nx : ii - nx) : ii;   // one step inward
                bool fr = (p.free_mask & (north ? MF_N : MF_S)) != 0u;
                bool hin = ny > 1u && ok[jn] != 0;
                Slp se = north ? mf_slopes(z, h, hu, hv, ii, ii, jn, false, hin, fr)
                               : mf_slopes(z, h, hu, hv, ii, jn, ii, hin, false, fr);
                float hs2 = north ? -0.5f : 0.5f;
                float hi = h[ii] + hs2 * se.h;
                fl = mf_edge_face(lev, fr, ny > 1u, z[jn] + h[jn], z[jn], z[ii], hi,
                                  mf_fvel(hv[ii], h[ii], hs2 * se.v, hi),
                                  mf_fvel(hu[ii], h[ii], hs2 * se.u, hi), n2[ii],
                                  north ? -1.0f : 1.0f, p.dx, g, &outflow, &wlin);
            }
        }
        fyh[f] = fl.h;
        fyhu[f] = fl.mt;
        fyhv[f] = fl.mn;
    }

    float tot = simd_sum(outflow);
    if (simd_is_first() && tot != 0.0f) {
        mf_book(st, S_QOUT, S_QOUT2, tot * p.dx, p.rain != 0u);
    }
    if (p.n_wl != 0u) {
        float tin = simd_sum(wlin);
        if (simd_is_first() && tin != 0.0f) {
            mf_book(st, S_QBIN, S_QBIN2, tin * p.dx, p.rain != 0u);
        }
    }
}

// every cell of the window: the RK2 update. At stage 0 this forms U* = F(U^n + dt L(U^n)) and saves
// it in place (U^n having been copied to h0/hu0/hv0 by the driver before stage 0). At stage 1 it
// forms U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*)), F the implicit friction. The Audusse bed source
// uses the reconstructed cell-edge depths of the *current* stage's state. Source, clip and maxima
// as in FV1; maxima and the next wave speed are taken on the corrector (stage 1) only.
kernel void k_cont_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint stage = st[S_STAGE];
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    // a skipped cell stays exactly dry and joins the stage-1 reductions with zeros (see MF_TILE).
    // Stage 0 has no reduction: every thread returns together, on or off.
    float hL = 0.0f;
    float clip = 0.0f;
    float wcell = 0.0f;
    uint i = r * nx + c;
    if (mf_on(st, ton, gid.x, gid.y, p)) {
    uint fx = r * (nx + 1u) + c;
    float dx = p.dx;
    float g = p.g;

    // stage-start depths (hs, saved by k_save_fv2): this kernel writes h in place, so a neighbour's h
    // may already hold its new value here; hs never does, whatever order the cells run in
    float h0c = hs[i];
    float etaI = z[i] + h0c;
    // the cell's own eta-slopes, recomputed inline (consistent with k_faces_fv2's reconstruction)
    bool hlx = (c > 0u) && ok[i - 1u] != 0;
    bool hhx = (c + 1u < nx) && ok[i + 1u] != 0;
    float hW = (c > 0u) ? mf_hstart(h, hs, r, c - 1u, nx, p) : h0c;
    float hE = (c + 1u < nx) ? mf_hstart(h, hs, r, c + 1u, nx, p) : h0c;
    // a FREE edge cell extends its inward slope outward (mf_minmod_e)
    bool exx = (c == 0u && (p.free_mask & MF_W) != 0u) || (c + 1u == nx && (p.free_mask & MF_E) != 0u);
    bool exy = (r == 0u && (p.free_mask & MF_N) != 0u) || (r + 1u == ny && (p.free_mask & MF_S) != 0u);
    float sxe_i = mf_sle_d(z, i, (c > 0u) ? i - 1u : i, (c + 1u < nx) ? i + 1u : i, h0c, hW, hE,
                           hlx, hhx, exx);
    bool hly = (r > 0u) && ok[i - nx] != 0;
    bool hhy = (r + 1u < ny) && ok[i + nx] != 0;
    float hN = (r > 0u) ? mf_hstart(h, hs, r - 1u, c, nx, p) : h0c;
    float hS = (r + 1u < ny) ? mf_hstart(h, hs, r + 1u, c, nx, p) : h0c;
    float sye_i = mf_sle_d(z, i, (r > 0u) ? i - nx : i, (r + 1u < ny) ? i + nx : i, h0c, hN, hS,
                           hly, hhy, exy);
    // fv2_bed: second-order hydrostatic reconstruction (Audusse et al. 2004), consistent with
    // k_faces_fv2. The cell's edge depths are reconstructed (depth slope shx_i / shy_i) and its edge
    // beds are eta - h there; each face bed is the max of the two cells' reconstructed edge beds
    // (the neighbour's from its own slopes, stage-start depths two cells out); the Audusse terms
    // S = g/2 (h_edge^2 - h*^2) at each face plus the centred term Sc = -g hbar (z_edge+ - z_edge-).
    float shx_i = mf_slh_d(h0c, hW, hE, hlx, hhx, exx);
    float shy_i = mf_slh_d(h0c, hN, hS, hly, hhy, exy);
    float etaxR = etaI + 0.5f * sxe_i;
    float etaxL = etaI - 0.5f * sxe_i;
    float etayD = etaI + 0.5f * sye_i;
    float etayU = etaI - 0.5f * sye_i;
    float hcxR = h0c + 0.5f * shx_i;
    float hcxL = h0c - 0.5f * shx_i;
    float hcyD = h0c + 0.5f * shy_i;
    float hcyU = h0c - 0.5f * shy_i;
    float zexR = etaxR - hcxR;          // the cell's own reconstructed edge beds
    float zexL = etaxL - hcxL;
    float zeyD = etayD - hcyD;
    float zeyU = etayU - hcyU;
    float zxR = zexR, zxL = zexL, zyD = zeyD, zyU = zeyU;
    if (hhx) {                          // east neighbour i+1: its west edge bed
        bool h2 = (c + 2u < nx) && ok[i + 2u] != 0;
        float hEE = (c + 2u < nx) ? mf_hstart(h, hs, r, c + 2u, nx, p) : hE;
        bool e2 = c + 2u == nx && (p.free_mask & MF_E) != 0u;
        float se = mf_sle_d(z, i + 1u, i, (c + 2u < nx) ? i + 2u : i + 1u, hE, h0c, hEE, true, h2, e2);
        float sh = mf_slh_d(hE, h0c, hEE, true, h2, e2);
        zxR = fmax(zexR, ((z[i + 1u] + hE) - 0.5f * se) - (hE - 0.5f * sh));
    }
    if (hlx) {                          // west neighbour i-1: its east edge bed
        bool h2 = (c > 1u) && ok[i - 2u] != 0;
        float hWW = (c > 1u) ? mf_hstart(h, hs, r, c - 2u, nx, p) : hW;
        bool e2 = c == 1u && (p.free_mask & MF_W) != 0u;
        float se = mf_sle_d(z, i - 1u, (c > 1u) ? i - 2u : i - 1u, i, hW, hWW, h0c, h2, true, e2);
        float sh = mf_slh_d(hW, hWW, h0c, h2, true, e2);
        zxL = fmax(((z[i - 1u] + hW) + 0.5f * se) - (hW + 0.5f * sh), zexL);
    }
    if (hhy) {                          // south neighbour i+nx: its north edge bed
        bool h2 = (r + 2u < ny) && ok[i + 2u * nx] != 0;
        float hSS = (r + 2u < ny) ? mf_hstart(h, hs, r + 2u, c, nx, p) : hS;
        bool e2 = r + 2u == ny && (p.free_mask & MF_S) != 0u;
        float se = mf_sle_d(z, i + nx, i, (r + 2u < ny) ? i + 2u * nx : i + nx, hS, h0c, hSS, true, h2, e2);
        float sh = mf_slh_d(hS, h0c, hSS, true, h2, e2);
        zyD = fmax(zeyD, ((z[i + nx] + hS) - 0.5f * se) - (hS - 0.5f * sh));
    }
    if (hly) {                          // north neighbour i-nx: its south edge bed
        bool h2 = (r > 1u) && ok[i - 2u * nx] != 0;
        float hNN = (r > 1u) ? mf_hstart(h, hs, r - 2u, c, nx, p) : hN;
        bool e2 = r == 1u && (p.free_mask & MF_N) != 0u;
        float se = mf_sle_d(z, i - nx, (r > 1u) ? i - 2u * nx : i - nx, i, hN, hNN, h0c, h2, true, e2);
        float sh = mf_slh_d(hN, hNN, h0c, h2, true, e2);
        zyU = fmax(((z[i - nx] + hN) + 0.5f * se) - (hN + 0.5f * sh), zeyU);
    }
    float hxR = fmax(0.0f, etaxR - zxR);
    float hxL = fmax(0.0f, etaxL - zxL);
    float hyD = fmax(0.0f, etayD - zyD);
    float hyU = fmax(0.0f, etayU - zyU);
    bool sW = false, sN = false;       // the west / north face has an hs word
    if (p.n_zface != 0u) {
        // a crest or structure face's h* on its crest / sill from the cell's average depth, as
        // k_faces_fv2 took it
        float zi = z[i];
        if (hhx) {
            uint zo = mf_zfind(ser_q, ok[i], fx + 1u, 0u, p);
            float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
            float zb = fmax(zi, z[i + 1u]);
            if (zc > zb || (zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f))
                hxR = fmax(0.0f, zi + h0c - fmax(zc, zb));
        }
        if (hlx) {
            uint zo = mf_zfind(ser_q, ok[i - 1u], fx, 0u, p);
            float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
            float zb = fmax(z[i - 1u], zi);
            sW = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
            if (zc > zb || sW) hxL = fmax(0.0f, zi + h0c - fmax(zc, zb));
            sW = sW || (zc > zb && ser_q[zo + 3u] < 0.0f);   // a crest with its own C: hs too
        }
        if (hhy) {
            uint zo = mf_zfind(ser_q, ok[i], i + nx, 1u, p);
            float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
            float zb = fmax(zi, z[i + nx]);
            if (zc > zb || (zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f))
                hyD = fmax(0.0f, zi + h0c - fmax(zc, zb));
        }
        if (hly) {
            uint zo = mf_zfind(ser_q, ok[i - nx], i, 1u, p);
            float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
            float zb = fmax(z[i - nx], zi);
            sN = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
            if (zc > zb || sN) hyU = fmax(0.0f, zi + h0c - fmax(zc, zb));
            sN = sN || (zc > zb && ser_q[zo + 3u] < 0.0f);   // a crest with its own C: hs too
        }
    }
    float half_g = 0.5f * g;
    // the Audusse cell terms: per face -g/2 h*^2 (taking the hydrostatic pressure back out of the
    // face flux), and for the cell g/2 (h_edge+^2 - h_edge-^2) - Sc with the centred bed term
    // Sc = -g hbar (z_edge+ - z_edge-). Since z_edge = eta_edge - h_edge, that sum is exactly
    // g hbar (eta_edge+ - eta_edge-) = g hbar s_eta: written so, it is 0 in float32 whenever the
    // eta-slope is 0 (a lake at rest), as the first-order-bed form was. (fv2_bed v2)
    float SxR = -half_g * (hxR * hxR);
    float SxL = -half_g * (hxL * hxL);
    float SyD = -half_g * (hyD * hyD);
    float SyU = -half_g * (hyU * hyU);
    float Scx = g * 0.5f * (hcxL + hcxR) * sxe_i;
    float Scy = g * 0.5f * (hcyU + hcyD) * sye_i;

    // the normal momentum flux of the west / north face as this cell (their + side) sees it: a
    // structure or capped bridge face adds its + side's surplus (mf_fsplit)
    float fW = fxhu[fx];
    float fN = fyhv[i];
    if (sW || (p.n_bface != 0u && c > 0u && (ok[i - 1u] & MF_OK_BX) != 0u)) {
        fW += hs[mf_fsplit(fx, 0u, p)];
    }
    if (sN || (p.n_bface != 0u && r > 0u && (ok[i - nx] & MF_OK_BY) != 0u)) {
        fN += hs[mf_fsplit(i, 1u, p)];
    }
    float invdx = dt / dx;
    float dh  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu = -invdx * (((fxhu[fx + 1u] + SxR) - (fW + SxL) + Scx)
                          + (fyhu[i + nx] - fyhu[i]));
    float dhv = -invdx * ((fxhv[fx + 1u] - fxhv[fx])
                          + ((fyhv[i + nx] + SyD) - (fN + SyU) + Scy));

    float srcterm = src[i] * dt / (dx * dx);
    // this stage's forward-Euler state U + dt L(U) + source, then the implicit Manning friction on
    // it (the exact pointwise solve of q = q* - dt g n^2 |q| q / h^(7/3), as kernels_fv.metal), and
    // only then the SSP-RK2 blend: predictor U* = F(U^n + dt L(U^n)), corrector
    // U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*)) (Boann 8.11.0). Friction inside each stage keeps the
    // predictor's velocities at the friction-bounded value: with friction only on the blended
    // U^{n+1} (8.9.0) the predictor ran a whole step frictionless, and on a thin sheet down a slope
    // (dt ~ 7 s, friction time ~ 0.1 s) it reached 10-20x the steady speed, the corrector's fluxes
    // then broke the CFL limit and the sheet never settled (inflow-fed plane, 1-50 mm: 50-85 % too
    // shallow, depth jumping cell to cell, water made by the depth clip). A steady uniform sheet is
    // a fixed point of either stage (F(U + dt g h S) = U, the FV1 balance), so normal depth comes
    // out exact. Friction applied to the blended U^{n+1} after the predictor's (the form before
    // 8.9.0) is the one that doubled it: a steady momentum of (2 + a) / (3 + 2a) of the true one.
    float hSt = h0c + dh + srcterm;
    float huSt = hu[i] + dhu;
    float hvSt = hv[i] + dhv;
    if (p.n_culv != 0u && src[i] < 0.0f && hSt > 0.0f) {
        // a culvert inlet cell: the water drawn takes its share of the stage's momentum (FV1)
        float f = hSt / (hSt - srcterm);
        huSt *= f;
        hvSt *= f;
    }
    float hR = 0.0f;                 // with rain: this stage's depth, its rounding kept (mf_add_rk)
    if (p.rain != 0u) {
        // rainfall on every valid cell, wet or dry (FV1's; p.rain 2: the cell's share, losses.py)
        float rd = sf[S_RAIN] * dt;
        rd = p.rain == 2u ? rd * n2[mf_cells(p) + i] : rd;
        hSt += rd;
        hR = mf_add_rk(vmax + 2u * mf_cells(p) + i, mf_cells(p), stage, h0[i], h0c, dh + srcterm + rd);
    }
    if (hSt > MF_HVEL) {
        float un = mf_vel(huSt, hSt);
        float vn = mf_vel(hvSt, hSt);
        float spd = sqrt(un * un + vn * vn);
        if (spd > 0.0f) {
            float a = g * n2[i] * dt * spd / pow(hSt, 4.0f / 3.0f);
            float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));   // = (1 + sqrt(1 + 4a)) / 2, no cancellation near 1
            huSt /= cf;
            hvSt /= cf;
        }
        if (p.n_bface != 0u) {
            // pier drag of the cell's bridge faces (mf_bdrag), each component solved exactly as
            // the friction above, on the stage's state (FV1's loss)
            float e = z[i] + hSt;
            float kx = 0.0f, ky = 0.0f;
            if (c + 1u < nx && (ok[i] & MF_OK_BX) != 0u)
                kx += mf_bdrag(ser_q, fx + 1u, 0u, z[i], z[i + 1u], e, p);
            if (c > 0u && (ok[i - 1u] & MF_OK_BX) != 0u)
                kx += mf_bdrag(ser_q, fx, 0u, z[i - 1u], z[i], e, p);
            if (r + 1u < ny && (ok[i] & MF_OK_BY) != 0u)
                ky += mf_bdrag(ser_q, i + nx, 1u, z[i], z[i + nx], e, p);
            if (r > 0u && (ok[i - nx] & MF_OK_BY) != 0u)
                ky += mf_bdrag(ser_q, i, 1u, z[i - nx], z[i], e, p);
            if (kx > 0.0f) {
                float a = dt * kx * fabs(huSt / hSt);
                huSt /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
            }
            if (ky > 0.0f) {
                float a = dt * ky * fabs(hvSt / hSt);
                hvSt /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
            }
        }
    } else {                         // a stage state with no water carries no momentum (else the
        huSt = 0.0f;                 // blend below divides an unretarded discharge by a film:
        hvSt = 0.0f;                 // 89 m/s in a 0.1 mm cell on the valley deck)
    }
    float huL, hvL;
    if (stage == 0u) {               // predictor: U* = F(U^n + dt L(U^n) + source)
        hL = p.rain != 0u ? hR : hSt;
        huL = huSt;
        hvL = hvSt;
    } else {                         // corrector: U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*) + source)
        hL = p.rain != 0u ? hR : 0.5f * (h0[i] + hSt);
        huL = 0.5f * (hu0[i] + huSt);
        hvL = 0.5f * (hv0[i] + hvSt);
        if (hSt <= MF_HVEL && hL > MF_HVEL) {   // overdrawn stage: retard the blend instead
            float un = mf_vel(huL, hL);
            float vn = mf_vel(hvL, hL);
            float spd = sqrt(un * un + vn * vn);
            if (spd > 0.0f) {
                float a = g * n2[i] * dt * spd / pow(hL, 4.0f / 3.0f);
                float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
                huL /= cf;
                hvL /= cf;
            }
        }
    }

    if (hL <= 0.0f) {
        clip = -hL * dx * dx;
        if (p.rain != 0u) {
            vmax[2u * mf_cells(p) + i] = 0.0f;     // an empty cell has nothing left over
        }
        hL = 0.0f;
        huL = 0.0f;
        hvL = 0.0f;
    }
    if (ok[i] == 0) {
        hL = 0.0f; huL = 0.0f; hvL = 0.0f;
    }
    h[i] = hL;
    hu[i] = huL;
    hv[i] = hvL;
    }

    // the predictor's clip is a transient of the half step; every thread returns before any
    // reduction (stage 0 has none). Maxima are the corrector's, and only in an on tile.
    if (stage == 0u) {
        return;
    }
    if (mf_on(st, ton, gid.x, gid.y, p)) {
    float th = (p.t0 + sf[S_T] + dt) / 3600.0f;
    float vmagn = 0.0f;
    if (hL > MF_HVEL) {
        float un = mf_vel(hu[i], hL);
        float vn = mf_vel(hv[i], hL);
        float cc = sqrt(p.g * hL);
        wcell = fmax(fabs(un) + cc, fabs(vn) + cc);
        vmagn = sqrt(un * un + vn * vn);
    }
    if (hL > p.dry) {
        if (hL > hmax[i]) {
            hmax[i] = hL;
            tmax[i] = th;
        }
        if (hL > p.arr_depth && arr[i] == MF_NODATA) {
            arr[i] = th;
        }
    }
    if (vmagn > vmax[i]) {
        vmax[i] = vmagn;
    }
    if (hL > p.dry) {
        float dv = hL * vmagn;
        uint j = mf_cells(p) + i;
        if (dv > vmax[j]) {
            vmax[j] = dv;
        }
    }
    }

    bool wet = hL > 0.0f;
    float wm = simd_max(wcell);
    uint rmin = simd_min(wet ? r : 0xffffffffu);
    uint rmax = simd_max(wet ? r : 0u);
    uint cmin = simd_min(wet ? c : 0xffffffffu);
    uint cmax = simd_max(wet ? c : 0u);
    float cl = simd_sum(clip);
    if (simd_is_first()) {
        if (wm > 0.0f) {
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_WNEXT), as_type<uint>(wm),
                                      memory_order_relaxed);
        }
        if (rmin != 0xffffffffu) {   // any wet cell in the group, not only this first one
            atomic_fetch_min_explicit((device atomic_uint*)(st + S_RMIN), rmin, memory_order_relaxed);
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_RMAX), rmax, memory_order_relaxed);
            atomic_fetch_min_explicit((device atomic_uint*)(st + S_CMIN), cmin, memory_order_relaxed);
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_CMAX), cmax, memory_order_relaxed);
        }
        if (cl > 0.0f) {
            atomic_fetch_add_explicit((device atomic_uint*)(st + S_CLIP),
                                      uint(cl / MF_FIX + 0.5f), memory_order_relaxed);
        }
    }
}

// one thread: close the step (only after the corrector stage).
kernel void k_end_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    sf[S_T] = sf[S_T] + dt;
    st[S_STEPS] = st[S_STEPS] + 1u;
    sf[S_MINDT] = fmin(sf[S_MINDT], dt);
    sf[S_LASTDT] = dt;
    // half the two-stage sum (k_begin)
    sf[S_VOUT] += 0.5f * mf_booked(st, S_QOUT, S_QOUT2, p.rain != 0u) * dt;
    if (st[S_QBIN] != 0u || st[S_QBIN2] != 0u) {
        // water-level inflow, half the two-stage sum as the outflow
        float qb = 0.5f * mf_booked(st, S_QBIN, S_QBIN2, p.rain != 0u);
        sf[S_QIN] += qb;
        sf[S_VIN] += qb * dt;
    }
    st[S_WMAX] = st[S_WNEXT];
}

// one thread per culvert, after the predictor's k_begin_fv2: plan its rate and state for this step
// from U^n (mf_culvert_rate); the culverts read only the settled h / z, so they run in parallel.
kernel void k_culv_rate_fv2(MF_ARGS_FV2) {
    if (gid.x >= p.n_culv) {
        return;
    }
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f || st[S_STAGE] != 0u) {
        return;
    }
    mf_culvert_rate(z, h, src, s_cell, ser_q, dt, p, gid.x);
}

// one thread, after k_culv_rate_fv2: book every culvert's planned patch sources into src in deck
// order and add their inflow (zero but for rounding) to Vin once a step (mf_culvert_apply).
kernel void k_culv_apply_fv2(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f || st[S_STAGE] != 0u) {
        return;
    }
    sf[S_VIN] += mf_culvert_apply(src, s_cell, ser_q, p) * dt;
}

// -- dry-tile skip (see MF_TILE) ---------------------------------------------------------------

kernel void k_tclear_fv2(MF_ARGS_FV2) {
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    if (gid.x < ntx && gid.y < nty) {
        tseed[gid.y * ntx + gid.x] = 0u;
    }
}

kernel void k_tseed_fv2(MF_ARGS_FV2) {
    if (gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint nx = p.nx;
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint tile = (gid.y / MF_TILE) * ntx + gid.x / MF_TILE;
    if (st[S_TILES] != 2u || ton[tile] != 0u) {
        uint i = (p.r0 + gid.y) * nx + (p.c0 + gid.x);
        if (h[i] != 0.0f || hu[i] != 0.0f || hv[i] != 0.0f) {
            atomic_fetch_max_explicit((device atomic_uint*)(tseed + tile),
                                      1u, memory_order_relaxed);
        }
    }
    if (gid.x == 0u && gid.y == 0u) {
        for (uint k = 0; k < p.n_src; ++k) {
            uint sr = s_cell[k] / nx;
            uint sc = s_cell[k] % nx;
            if (sr >= p.r0 && sr < p.r0 + p.wr && sc >= p.c0 && sc < p.c0 + p.wc) {
                atomic_fetch_max_explicit((device atomic_uint*)(tseed + ((sr - p.r0) / MF_TILE)
                                                                * ntx + (sc - p.c0) / MF_TILE),
                                          1u, memory_order_relaxed);
            }
        }
        // a culvert's cells are seeds like a source: its outlet can get water at any step
        if (p.n_culv != 0u) {
            device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
            for (uint k = 0u; k < p.n_culv; ++k) {
                device const float* hd = blk + k * MF_CBLK;
                for (uint e = 0u; e < 2u; ++e) {
                    uint s0 = (uint)(hd[9u + 2u * e] + 0.5f), n = (uint)(hd[10u + 2u * e] + 0.5f);
                    for (uint s = s0; s < s0 + n; ++s) {
                        uint sr = s_cell[s] / nx;
                        uint sc = s_cell[s] % nx;
                        if (sr >= p.r0 && sr < p.r0 + p.wr && sc >= p.c0 && sc < p.c0 + p.wc) {
                            atomic_fetch_max_explicit((device atomic_uint*)(tseed + ((sr - p.r0) /
                                                      MF_TILE) * ntx + (sc - p.c0) / MF_TILE),
                                                      1u, memory_order_relaxed);
                        }
                    }
                }
            }
        }
        // a water-level edge cell is a seed like a source: water can come in there at any step
        for (uint j = 0; j < p.n_wl; ++j) {
            uint e = mf_wl_cell(s_cell[p.n_src + j], p);
            uint sr = e / nx;
            uint sc = e % nx;
            if (sr >= p.r0 && sr < p.r0 + p.wr && sc >= p.c0 && sc < p.c0 + p.wc) {
                atomic_fetch_max_explicit((device atomic_uint*)(tseed + ((sr - p.r0) / MF_TILE)
                                                                * ntx + (sc - p.c0) / MF_TILE),
                                          1u, memory_order_relaxed);
            }
        }
    }
}

kernel void k_tgrow_fv2(MF_ARGS_FV2) {
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    if (gid.x >= ntx || gid.y >= nty) {
        return;
    }
    uint on = p.rain != 0u ? 1u : 0u;   // rain falls on every tile
    uint y0 = gid.y > MF_TILE_RING ? gid.y - MF_TILE_RING : 0u;
    uint y1 = gid.y + MF_TILE_RING < nty ? gid.y + MF_TILE_RING : nty - 1u;
    uint x0 = gid.x > MF_TILE_RING ? gid.x - MF_TILE_RING : 0u;
    uint x1 = gid.x + MF_TILE_RING < ntx ? gid.x + MF_TILE_RING : ntx - 1u;
    for (uint y = y0; y <= y1; ++y) {
        for (uint x = x0; x <= x1; ++x) {
            if (tseed[y * ntx + x] != 0u) {
                on = 1u;
            }
        }
    }
    ton[gid.y * ntx + gid.x] = on;
    if (gid.x == 0u && gid.y == 0u) {
        st[S_TILES] = 2u;
    }
}
