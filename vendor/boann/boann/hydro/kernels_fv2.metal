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
//     on the GPU every step from the wave speeds of U^n;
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
#define S_TILES 18     // uint: 0 = every cell runs; 1 = the host turned the skip on (this batch's first redraw scans every cell); 2 = k_tgrow_fv2 has written ton
#define S_WORDS 32
#define MF_FIX 1.0e-4f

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
    uint pad2;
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
    float pad4;
    uint n_wl;            // water-level (HFIX / HVAR) edge faces, s_cell / s_series [n_src ..)
    uint n_bface;         // unused here (FV1's bridge faces, 10.11.0; keeps the layout)
    uint bbase;           // unused here (FV1's bridge block offset; keeps the layout)
    uint n_zface;         // unused here (FV1's breakline crest faces, 11.1.0; keeps the layout)
    uint zbase;           // unused here (FV1's crest block offset; keeps the layout)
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

// minmod-limited slope of a cell-centred field across cell i, given its low and high neighbours in
// one direction and whether each exists (a missing neighbour makes that one-sided difference 0, so
// the slope collapses to 0 there — first order at a boundary or beside a NoData cell). The neighbour
// index is read only when its flag is set, so an out-of-range index passed with the flag off is safe.
inline float mf_sl(device const float* a, uint i, uint lo, uint hi, bool hlo, bool hhi) {
    float c = a[i];
    float dl = hlo ? (c - a[lo]) : 0.0f;
    float dh = hhi ? (a[hi] - c) : 0.0f;
    return mf_minmod(dl, dh);
}

// the same for the free surface eta = z + h (reconstructing eta, not h, is what keeps rest well
// balanced at 2nd order).
inline float mf_sle(device const float* z, device const float* h, uint i, uint lo, uint hi,
                    bool hlo, bool hhi) {
    float c = z[i] + h[i];
    float dl = hlo ? (c - (z[lo] + h[lo])) : 0.0f;
    float dh = hhi ? ((z[hi] + h[hi]) - c) : 0.0f;
    return mf_minmod(dl, dh);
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
                      float hhi_d, bool hlo, bool hhi) {
    float c = z[i] + hc;
    float dl = hlo ? (c - (z[lo] + hlo_d)) : 0.0f;
    float dh = hhi ? ((z[hi] + hhi_d) - c) : 0.0f;
    return mf_minmod(dl, dh);
}

// fv2_bed: minmod-limited slope of the DEPTH from given depths (k_cont_fv2's stage-start depths)
inline float mf_slh_d(float hc, float hlo_d, float hhi_d, bool hlo, bool hhi) {
    float dl = hlo ? (hc - hlo_d) : 0.0f;
    float dh = hhi ? (hhi_d - hc) : 0.0f;
    return mf_minmod(dl, dh);
}

// minmod-limited slope of the VELOCITY q / h across cell i (primitive variable): the face velocity
// is then bounded by the cell's and its neighbours' velocities (TVD in u), however thin the
// reconstructed depth at the face.
inline float mf_slv(device const float* q, device const float* h, uint i, uint lo, uint hi,
                    bool hlo, bool hhi) {
    float c = mf_vel(q[i], h[i]);
    float dl = hlo ? (c - mf_vel(q[lo], h[lo])) : 0.0f;
    float dh = hhi ? (mf_vel(q[hi], h[hi]) - c) : 0.0f;
    return mf_minmod(dl, dh);
}

struct Slp { float e, u, v, h; };   // slopes of eta, u, v and (fv2_bed) the depth h

// the reconstructed face velocity: the cell's velocity plus half its limited slope, or 0 where the
// reconstructed depth at the face (eta_face - bed) leaves no water to carry it.
inline float mf_fvel(float q, float hc, float half_slope, float hface) {
    return (hface > MF_HVEL) ? mf_vel(q, hc) + half_slope : 0.0f;
}   // minmod slopes of (eta, hu, hv) in one direction

inline Slp mf_slopes(device const float* z, device const float* h, device const float* hu,
                     device const float* hv, uint i, uint lo, uint hi, bool hlo, bool hhi) {
    Slp s;
    s.e = mf_sle(z, h, i, lo, hi, hlo, hhi);
    s.u = mf_slv(hu, h, i, lo, hi, hlo, hhi);
    s.v = mf_slv(hv, h, i, lo, hi, hlo, hhi);
    s.h = mf_sl(h, i, lo, hi, hlo, hhi);   // fv2_bed: depth slope, for the reconstructed bed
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

// -- kernels --------------------------------------------------------------------------------

// one thread each: set the RK2 stage for the dispatches that follow in the plan.
kernel void k_stage_p_fv2(MF_ARGS_FV2) { st[S_STAGE] = 0u; }
kernel void k_stage_c_fv2(MF_ARGS_FV2) { st[S_STAGE] = 1u; }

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
        if (p.clip_end != 0u && dt >= rem) {
            dt = rem;
        }
        sf[S_DT] = dt;
        float tm = p.t0 + t;
        for (uint i = 0; i < p.n_src; ++i) {
            src[s_cell[i]] = 0.0f;
        }
        float qin = 0.0f;
        for (uint i = 0; i < p.n_src; ++i) {
            float q = mf_series(s_series[i], tm, ser_off, ser_t, ser_q, cursor);
            src[s_cell[i]] += q;
            qin += q;
        }
        sf[S_QIN] = qin;
        sf[S_VIN] += qin * dt;
    }
    st[S_WNEXT] = 0u;
    // the edge outflow is summed over BOTH stages: the Heun blend U^n+1 = (U^n + U* + dt L(U*)) / 2
    // moves 0.5 dt (F(U^n) + F(U*)) through each face, so k_end books half the two-stage sum
    // (counting only the corrector's flux mis-booked up to ~1 % of a draining basin's volume)
    if (stage == 0u) {
        st[S_QOUT] = 0u;
        st[S_QBIN] = 0u;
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

// FREE-edge outflow floor: the Manning normal-depth velocity that the water-surface slope to the
// inner cell drives, so a flooded basin that decelerates into a FREE boundary still drains instead
// of ponding. 0 when the surface does not slope outward, and at an established outflow the cell's
// own velocity already exceeds it, so the transmissive outflow is only ever raised, never cut.
inline float mf_free_und(float etac, float etain, float hc, float n2c, float dx) {
    float slope = (etain - etac) / dx;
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
// etain: the surface of the cell one step inward, has_in false on a one-cell-wide grid; sgn: the
// outward sign. The flux is in grid axes. qout / qin collect the volume rate per unit width that
// leaves / enters through the face (FREE and water-level faces; a closed face passes none).
inline F3 mf_edge_face(float lev, bool fr, bool has_in, float etain, float zi, float hi, float un,
                       float ut, float n2i, float sgn, float dx, float g,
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
        float und = has_in ? mf_free_und(zi + hi, etain, hi, n2i, dx) : 0.0f;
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
                Slp sL = mf_slopes(z, h, hu, hv, l, (c > 1u) ? l - 1u : l, rr, hlL, true);
                bool hhR = (c + 1u < nx) && ok[rr + 1u] != 0;    // R's right neighbour
                Slp sR = mf_slopes(z, h, hu, hv, rr, l, (c + 1u < nx) ? rr + 1u : rr, true, hhR);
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
                fl = mf_hllc(hLs, uL, vL, hRs, uR, vR, g);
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
                float hi = h[ii];
                uint jn = nx > 1u ? (west ? ii + 1u : ii - 1u) : ii;   // one step inward
                fl = mf_edge_face(lev, (p.free_mask & (west ? MF_W : MF_E)) != 0u, nx > 1u,
                                  z[jn] + h[jn], z[ii], hi, mf_vel(hu[ii], hi),
                                  mf_vel(hv[ii], hi), n2[ii], west ? -1.0f : 1.0f, p.dx, g,
                                  &outflow, &wlin);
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
                Slp sU = mf_slopes(z, h, hu, hv, u, (r > 1u) ? u - nx : u, d, hlU, true);
                bool hhD = (r + 1u < ny) && ok[d + nx] != 0;     // D's down neighbour
                Slp sD = mf_slopes(z, h, hu, hv, d, u, (r + 1u < ny) ? d + nx : d, true, hhD);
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
                fl = mf_hllc(hUs, nU, tU, hDs, nD, tD, g);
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
                float hi = h[ii];
                uint jn = ny > 1u ? (north ? ii + nx : ii - nx) : ii;   // one step inward
                fl = mf_edge_face(lev, (p.free_mask & (north ? MF_N : MF_S)) != 0u, ny > 1u,
                                  z[jn] + h[jn], z[ii], hi, mf_vel(hv[ii], hi),
                                  mf_vel(hu[ii], hi), n2[ii], north ? -1.0f : 1.0f, p.dx, g,
                                  &outflow, &wlin);
            }
        }
        fyh[f] = fl.h;
        fyhu[f] = fl.mt;
        fyhv[f] = fl.mn;
    }

    float tot = simd_sum(outflow);
    if (simd_is_first() && tot != 0.0f) {
        atomic_fetch_add_explicit((device atomic_uint*)(st + S_QOUT),
                                  uint(tot * p.dx / MF_FIX + 0.5f), memory_order_relaxed);
    }
    if (p.n_wl != 0u) {
        float tin = simd_sum(wlin);
        if (simd_is_first() && tin != 0.0f) {
            atomic_fetch_add_explicit((device atomic_uint*)(st + S_QBIN),
                                      uint(tin * p.dx / MF_FIX + 0.5f), memory_order_relaxed);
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
    float sxe_i = mf_sle_d(z, i, (c > 0u) ? i - 1u : i, (c + 1u < nx) ? i + 1u : i, h0c, hW, hE,
                           hlx, hhx);
    bool hly = (r > 0u) && ok[i - nx] != 0;
    bool hhy = (r + 1u < ny) && ok[i + nx] != 0;
    float hN = (r > 0u) ? mf_hstart(h, hs, r - 1u, c, nx, p) : h0c;
    float hS = (r + 1u < ny) ? mf_hstart(h, hs, r + 1u, c, nx, p) : h0c;
    float sye_i = mf_sle_d(z, i, (r > 0u) ? i - nx : i, (r + 1u < ny) ? i + nx : i, h0c, hN, hS,
                           hly, hhy);
    // fv2_bed: second-order hydrostatic reconstruction (Audusse et al. 2004), consistent with
    // k_faces_fv2. The cell's edge depths are reconstructed (depth slope shx_i / shy_i) and its edge
    // beds are eta - h there; each face bed is the max of the two cells' reconstructed edge beds
    // (the neighbour's from its own slopes, stage-start depths two cells out); the Audusse terms
    // S = g/2 (h_edge^2 - h*^2) at each face plus the centred term Sc = -g hbar (z_edge+ - z_edge-).
    float shx_i = mf_slh_d(h0c, hW, hE, hlx, hhx);
    float shy_i = mf_slh_d(h0c, hN, hS, hly, hhy);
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
        float se = mf_sle_d(z, i + 1u, i, (c + 2u < nx) ? i + 2u : i + 1u, hE, h0c, hEE, true, h2);
        float sh = mf_slh_d(hE, h0c, hEE, true, h2);
        zxR = fmax(zexR, ((z[i + 1u] + hE) - 0.5f * se) - (hE - 0.5f * sh));
    }
    if (hlx) {                          // west neighbour i-1: its east edge bed
        bool h2 = (c > 1u) && ok[i - 2u] != 0;
        float hWW = (c > 1u) ? mf_hstart(h, hs, r, c - 2u, nx, p) : hW;
        float se = mf_sle_d(z, i - 1u, (c > 1u) ? i - 2u : i - 1u, i, hW, hWW, h0c, h2, true);
        float sh = mf_slh_d(hW, hWW, h0c, h2, true);
        zxL = fmax(((z[i - 1u] + hW) + 0.5f * se) - (hW + 0.5f * sh), zexL);
    }
    if (hhy) {                          // south neighbour i+nx: its north edge bed
        bool h2 = (r + 2u < ny) && ok[i + 2u * nx] != 0;
        float hSS = (r + 2u < ny) ? mf_hstart(h, hs, r + 2u, c, nx, p) : hS;
        float se = mf_sle_d(z, i + nx, i, (r + 2u < ny) ? i + 2u * nx : i + nx, hS, h0c, hSS, true, h2);
        float sh = mf_slh_d(hS, h0c, hSS, true, h2);
        zyD = fmax(zeyD, ((z[i + nx] + hS) - 0.5f * se) - (hS - 0.5f * sh));
    }
    if (hly) {                          // north neighbour i-nx: its south edge bed
        bool h2 = (r > 1u) && ok[i - 2u * nx] != 0;
        float hNN = (r > 1u) ? mf_hstart(h, hs, r - 2u, c, nx, p) : hN;
        float se = mf_sle_d(z, i - nx, (r > 1u) ? i - 2u * nx : i - nx, i, hN, hNN, h0c, h2, true);
        float sh = mf_slh_d(hN, hNN, h0c, h2, true);
        zyU = fmax(((z[i - nx] + hN) + 0.5f * se) - (hN + 0.5f * sh), zeyU);
    }
    float hxR = fmax(0.0f, etaxR - zxR);
    float hxL = fmax(0.0f, etaxL - zxL);
    float hyD = fmax(0.0f, etayD - zyD);
    float hyU = fmax(0.0f, etayU - zyU);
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

    float invdx = dt / dx;
    float dh  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu = -invdx * (((fxhu[fx + 1u] + SxR) - (fxhu[fx] + SxL) + Scx)
                          + (fyhu[i + nx] - fyhu[i]));
    float dhv = -invdx * ((fxhv[fx + 1u] - fxhv[fx])
                          + ((fyhv[i + nx] + SyD) - (fyhv[i] + SyU) + Scy));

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
    } else {                         // a stage state with no water carries no momentum (else the
        huSt = 0.0f;                 // blend below divides an unretarded discharge by a film:
        hvSt = 0.0f;                 // 89 m/s in a 0.1 mm cell on the valley deck)
    }
    float huL, hvL;
    if (stage == 0u) {               // predictor: U* = F(U^n + dt L(U^n) + source)
        hL = hSt;
        huL = huSt;
        hvL = hvSt;
    } else {                         // corrector: U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*) + source)
        hL = 0.5f * (h0[i] + hSt);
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
        if (wet) {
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
    sf[S_VOUT] += 0.5f * float(st[S_QOUT]) * MF_FIX * dt;   // half the two-stage sum (k_begin)
    if (st[S_QBIN] != 0u) {         // water-level inflow, half the two-stage sum as the outflow
        float qb = 0.5f * float(st[S_QBIN]) * MF_FIX;
        sf[S_QIN] += qb;
        sf[S_VIN] += qb * dt;
    }
    st[S_WMAX] = st[S_WNEXT];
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
    uint on = 0u;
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
