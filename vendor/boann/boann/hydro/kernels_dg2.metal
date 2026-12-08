// DamSafety shock-capturing flood kernels, DG2: a well-balanced, positivity-preserving second-order
// Runge-Kutta discontinuous Galerkin (RKDG2) solver for the 2-D shallow-water equations, one GPU
// thread per cell or face. It is the discontinuous-Galerkin companion of kernels_fv2.metal (the
// 2nd-order MUSCL finite-volume scheme): same HLLC flux, same Audusse well-balancing, same
// buffers-as-numpy design, same SSP-RK2 time stepping and CPU build path. The difference is the
// 2nd-order representation: DG2 carries, per cell and per conserved variable, a local planar
// expansion (an element-average coefficient and an x- and a y-slope coefficient) that is EVOLVED as
// its own unknown through the Galerkin weak form, rather than reconstructed from the neighbours each
// step (MUSCL). This is the "slope-decoupled" DG2 of Kesserwani et al. (2018) and Shaw et al.
// (2021): the x-slope evolves from the x-direction fluxes, the y-slope from the y-direction
// fluxes, so it maps onto the raster the same way the finite-volume schemes do.
//
// Numerics:
//   - per cell and per variable w in {h, hu, hv}: three modal coefficients (w0, w1x, w1y) in the
//     orthonormal Legendre basis {1, sqrt(3) xi, sqrt(3) eta}, xi,eta in [-1,1] over the cell. The
//     value at the +x cell edge is w0 + sqrt(3) w1x, at -x it is w0 - sqrt(3) w1x; the two internal
//     x-Gauss points (xi = +/- 1/sqrt(3)) carry w0 +/- w1x. Likewise in y. The modal coefficients
//     are stored packed, three per cell: Uh[3 i + 0] = h0, Uh[3 i + 1] = h1x, Uh[3 i + 2] = h1y;
//   - the bed z is piecewise constant per cell (its cell average, relative to the lowest cell), as
//     in kernels_fv2.metal: the sub-cell free-surface variation lives in the h slopes, and a lake at
//     rest has eta = z + h flat so every h slope is zero and DG2 reduces exactly to FV1 there;
//   - MUSCL is replaced by the DG weak form. At each interface the + and - edge states are the two
//     cells' modal edge values; the surface reconstruction (mf_srm, FV1's, Boann 12; plain Audusse
//     et al. (2004) hydrostatic reconstruction, face bed z_face = max(z_L, z_R),
//     h* = max(0, eta_edge - z_face), wherever it lifts nothing) gives the face depths, then an HLLC
//     flux (identical mf_hllc as the FV kernels). The element-average coefficient is updated from the
//     interface fluxes plus the reconstruction's bed terms; each slope coefficient is updated from the
//     interface fluxes weighted by the edge basis value sqrt(3) MINUS the physical flux at the two
//     internal Gauss points, which is the DG2 volume term, with the Audusse-form bed term
//     0.5 g (h_edge^2 - h*^2) at each face. That combined face momentum keeps the slope equation well
//     balanced: at rest every face and internal flux is 0.5 g (eta - z_cell)^2 and the weighted
//     combination cancels, so the slopes stay zero;
//   - positivity / wetting-drying: a cell at or below the dry depth is treated as first order (its
//     slopes are read as zero), and every reconstructed edge/Gauss depth is clamped to >= 0;
//   - edge / Gauss VELOCITIES are reconstructed as primitives (Runner 3.67.0): u at a reconstruction
//     point is u0 + fac (w1_hu - u0 w1_h) / h0 (fac = +/-sqrt(3) at an edge, +/-1 at an internal Gauss
//     point), with the cell-mean depth h0 as the denominator (mf_pvel). Before, the point velocity was
//     the reconstructed point discharge divided by the reconstructed point depth eta_point - z, which
//     on a steep bank collapses to a few mm under a full cell's discharge: the velocity (and so the
//     result) swung with the last bit of float32 rounding, which is why DG2 on the Metal GPU differed
//     from the CPU build by ~1 cm. This is the FV2 fix of Runner 3.66.0, carried to DG2;
//   - an optional local slope limiter (Params.limiter != 0, deck keyword "limitslopes"):
//     a minmod limiter of the modal slopes against the neighbour element-average jumps, limiting the
//     free surface eta for mass (so it stays well balanced) and the discharge slopes directly. Off
//     by default in the plain scheme, which Kesserwani et al. (2018) report is
//     better for typical flood flows; on, it is applied only where it actually clips a slope;
//   - SSP-RK2 (Heun) in time, exactly as kernels_fv2.metal: U* = U^n + dt L(U^n);
//     U^{n+1} = 1/2 U^n + 1/2 (U* + dt L(U*)); dt set once from U^n;
//   - dt = min(initial_tstep, cfl dx / max_cell(|u|+c, |v|+c)), cfl capped at MF_DG2_CFL = 1/3 (the
//     RKDG2 linear-stability limit, below the finite-volume 0.45), computed on the GPU every step;
//   - domain edges use first-order ghost cells (Boann 9 spec, "FV1, FV2 and DG2 edge rules"; see
//     mf_edge_face): closed = reflective wall; FREE = transmissive for OUTFLOW only (an inward
//     velocity is cut to 0); HFIX / HVAR = a water-level ghost from the outgoing Riemann
//     invariant [Toro 2001];
//
// Compiled two ways, exactly like kernels_fv2.metal: by Metal at run time on a Mac, and as C++ with
// mf_shim.h (cpu_kernels_dg2.cpp) everywhere else. Every kernel shares one argument list
// (MF_ARGS_DG2, 27 buffers 0..26 + Params at 27, within Metal's 31-slot cap) so one dispatcher
// serves all.

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#define MF_NODATA (-9999.0f)
#define MF_TEPS 1.0e-3f
#define MF_DG2_CFL 0.3333333f    // RKDG2 linear-stability ceiling (1/3), below the FV 0.45
#define MF_HVEL 1.0e-6f          // depth below which a cell carries no velocity (desingularisation)
#define MF_SLOPE_EPS 1.0e-6f     // FREE-edge normal-depth floor deadband: a surface flat to
//                                 within this slope has no drainage drive (sqrt(slope) ill-
//                                 conditioned as slope -> 0); below it the transmissive flux stands.
#define MF_SQ3 1.7320508075688772f   // sqrt(3): edge value = w0 +/- sqrt(3) w1
#define MF_DRYSLOPE 1.0e-3f      // at/below this cell-average depth a cell is first order (slopes 0)

// edges in Params.free_mask (FV1, FV2 and DG2 use the same bits)
#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u

// words of the state buffer (shared with kernels_fv2.metal)
#define S_T 0
#define S_DT 1
#define S_WMAX 2
#define S_WNEXT 3
#define S_VIN 4
#define S_VOUT 5
#define S_CLIP 6
#define S_STEPS 7
#define S_MINDT 8
#define S_RMIN 9
#define S_RMAX 10
#define S_CMIN 11
#define S_CMAX 12
#define S_QIN 13
#define S_QOUT 14
#define S_LASTDT 15
#define S_STAGE 16     // uint: current RK2 stage (0 = predictor, 1 = corrector)
#define S_TILES 18     // uint: 0 = every cell runs; 1 = the host turned the skip on (this batch's first redraw scans every cell); 2 = k_tgrow_dg2 has written ton
#define S_WORDS 32
#define MF_FIX 1.0e-4f

// Dry-tile skip. Same tiles as FV1 (MF_TILE 16, state word 18). Exact when all three hold
// (tests/test_boann_fv_tiles.py, bit for bit):
// 1. A dry element (average depth 0) stays dry. mf_sx / mf_sy return 0 at or below MF_DRYSLOPE
//    and mf_pvel returns 0 at or below MF_HVEL, so the edge state is zero depth and zero velocity
//    even if a slope coefficient were nonzero. k_limit_dg2, when it runs, writes a dry cell's six
//    slope coefficients to 0. A cell with any of the nine coefficients nonzero is a seed, so a
//    cell the skip leaves out already holds nine zeros. The positivity clip stores +0 for all
//    nine when the average is not positive. A face between two dry cells therefore has a zero
//    flux, and the volume integral of a zero state is zero (the two Gauss mass fluxes sum to
//    twice the mean discharge).
// 2. Two stages a step, each one faces-and-cont sweep: R = 2. The limiter reads one neighbour,
//    and only while the cell is above MF_DRYSLOPE, so that read does not write the neighbour.
//    Chunk 4 and a 1-tile ring cover 4 * 2 + 2 = 10 cells; an off cell is at least 17 away.
// 3. Uh0, Uhu0, Uhv0 are written by k_save_dg2 at stage 0, and the face fluxes by k_faces_dg2,
//    before k_cont_dg2 reads them. A face runs when either cell beside it is on.
// Reductions still include every lane with a dry cell's values. S_TILES is 1 for the batch's
// first redraw and 2 after k_tgrow_dg2.
#define MF_TILE 16u
#define MF_TILE_RING 1u

struct Params {
    uint nx, ny;
    uint r0, c0;
    uint wr, wc;
    uint free_mask;
    uint n_src;
    uint n_series;
    uint limiter;         // DG2: 0 = no slope limiter (default), 1 = local minmod ("limitslopes")
    uint clip_end;
    uint pad2;
    float dx;
    float dt0;
    float alpha;          // CFL factor from the deck (capped at MF_DG2_CFL internally)
    float g;
    float dry;            // 1e-3 m: below this a cell carries no momentum
    float maxhflow;       // unused by the DG scheme (kept for the layout)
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

// Buffer layout for the DG2 scheme (its own order, 0..29; Params at 30). The three conserved
// variables and their previous-step copy are stored packed (three modal coefficients per cell):
// Uh/Uhu/Uhv and Uh0/Uhu0/Uhv0 each hold 3*cells floats. The bed z is one float per cell (piecewise
// constant). The interface fluxes fxh..fyhv are as in the FV kernels. fs holds the surface
// reconstruction's bed terms per face (Boann 12, see mf_fs). tseed and ton are the dry-tile skip
// (one uint per tile). 30 buffers plus Params fill Metal's 31-slot cap.
inline uint mf_cells(constant Params& p) { return p.nx * p.ny; }

#define MF_ARGS_DG2 \
    device const float* z B(0), \
    device const float* n2 B(1), \
    device float* Uh B(2), \
    device float* Uhu B(3), \
    device float* Uhv B(4), \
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
    device float* Uh0 B(24), \
    device float* Uhu0 B(25), \
    device float* Uhv0 B(26), \
    device float* fs B(27), \
    device uint* tseed B(28), \
    device uint* ton B(29), \
    constant Params& p B(30), \
    uint2 gid GID

struct F3 { float h, mn, mt; };   // flux: mass, normal momentum, tangential momentum

// -- helpers ------------------------------------------------------------------------------

inline float mf_vel(float hq, float hh) {
    return (hh > MF_HVEL) ? hq / hh : 0.0f;
}

inline float mf_minmod(float a, float b) {
    if (a > 0.0f && b > 0.0f) { return fmin(a, b); }
    if (a < 0.0f && b < 0.0f) { return fmax(a, b); }
    return 0.0f;
}

inline float mf_minmod3(float a, float b, float c) {
    return mf_minmod(a, mf_minmod(b, c));
}

// one implicit Manning retardation of the discharge q (tangential discharge qt) at depth h over dt
// (Boann 8.9.0): q / cf, cf = (1 + sqrt(1 + 4a)) / 2, a = g n^2 dt |u| / h^(4/3), the exact solve of
// q = q* - dt g n^2 |q| q / h^(7/3) (was 1 + a, which over-damps thin films); 0 velocity at or
// below MF_HVEL (the FV form, so a uniform cell gives exactly what the element average gets).
// gauss = true at a Gauss point: a point whose clamped depth is at or below MF_HVEL carries no
// discharge (as the depth clip), so a thin front edge keeps no unretarded discharge slope.
inline float mf_fric_q(float q, float qt, float h, float n2, float dt, float g, bool gauss) {
    if (h <= MF_HVEL) { return gauss ? 0.0f : q; }
    float spd = sqrt(q * q + qt * qt) / h;
    float a = g * n2 * dt * spd / pow(h, 4.0f / 3.0f);
    return q / (1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a)));   // cf = (1 + sqrt(1 + 4a)) / 2, no cancellation near 1
}

// implicit Manning friction on one element's modal state over dt, piecewise planar (Shaw et al. 2021,
// Eq. 12a-c): the average discharges from the element-centre state, each discharge slope from the
// retarded discharges at its two Gauss points (w0 -/+ w1). Depth coefficients are not changed.
inline void mf_dg2_fric(float h0, float hx, float hy, thread float* qu0, thread float* qux,
                        thread float* quy, thread float* qv0, thread float* qvx, thread float* qvy,
                        float n2, float dt, float g) {
    float u0 = *qu0, ux = *qux, uy = *quy, v0 = *qv0, vx = *qvx, vy = *qvy;
    float hcxm = fmax(0.0f, h0 - hx), hcxp = fmax(0.0f, h0 + hx);
    float hcym = fmax(0.0f, h0 - hy), hcyp = fmax(0.0f, h0 + hy);
    float qxXm = mf_fric_q(u0 - ux, v0 - vx, hcxm, n2, dt, g, true);
    float qxXp = mf_fric_q(u0 + ux, v0 + vx, hcxp, n2, dt, g, true);
    float qyXm = mf_fric_q(v0 - vx, u0 - ux, hcxm, n2, dt, g, true);
    float qyXp = mf_fric_q(v0 + vx, u0 + ux, hcxp, n2, dt, g, true);
    float qxYm = mf_fric_q(u0 - uy, v0 - vy, hcym, n2, dt, g, true);
    float qxYp = mf_fric_q(u0 + uy, v0 + vy, hcyp, n2, dt, g, true);
    float qyYm = mf_fric_q(v0 - vy, u0 - uy, hcym, n2, dt, g, true);
    float qyYp = mf_fric_q(v0 + vy, u0 + uy, hcyp, n2, dt, g, true);
    *qu0 = mf_fric_q(u0, v0, h0, n2, dt, g, false);
    *qv0 = mf_fric_q(v0, u0, h0, n2, dt, g, false);
    *qux = 0.5f * (qxXp - qxXm);  *qvx = 0.5f * (qyXp - qyXm);
    *quy = 0.5f * (qxYp - qxYm);  *qvy = 0.5f * (qyYp - qyYm);
}

// ---- surface reconstruction, BYTE-IDENTICAL copy of kernels_fv.metal's (from "The larger Froude
// number" to the end of mf_srm; test_metalflood checks the two copies match) -------------------
// The larger Froude number of a face's two sides (0 for a side at or below MF_HVEL): mf_srm
// keeps the surface reconstruction in moving water and fades it in still deep water.
inline float mf_froude(float uL, float vL, float hL, float uR, float vR, float hR, float g) {
    float fL = hL > MF_HVEL ? sqrt((uL * uL + vL * vL) / (g * hL)) : 0.0f;
    float fR = hR > MF_HVEL ? sqrt((uR * uR + vR * vR) / (g * hR)) : 0.0f;
    return fmax(fL, fR);
}

// fade of the surface raise in still deep water (project rule, Boann 8.10.0): full raise while the
// shallower side is at most MF_SRM_D0 face bed steps deep or the faster side moves at Froude
// MF_SRM_F1 or more; no raise from MF_SRM_D1 steps deep and below Froude MF_SRM_F0; linear between,
// the larger of the two factors
#define MF_SRM_D0 3.0f
#define MF_SRM_D1 6.0f
#define MF_SRM_F0 0.05f
#define MF_SRM_F1 0.1f

// one side's bed term for a face, as that side sees it (clean-room, Boann 10).
//   h, s   the side's own depth and its Riemann (face) depth
//   e      face bed above the side's own bed (max(zL, zR) - z, >= 0)
//   db     magnitude of the bed jump left over by the two cells' limited slopes at the face
//   ho     the other side's depth
//   raised whether the surface reconstruction lifted this side's face depth
// Xia et al. (2017) eq. (32)-(34): b = 1/2 g (h + s)(e - Db). Db, the local lowering of the face
// bed, only acts when the side's own surface is below the face bed (lift = e - h > 0, a bank):
// next to a wet neighbour Db = max(0, min(db, lift)) keeps a smooth slope's force and cuts a
// genuine step at the side's own surface; next to a dry one Db = lift, a wall, which is the
// Audusse form 1/2 g (h^2 - s^2) with s = 0. Below a bank the project blends the wet form with
// the wall (Audusse) form by w = min(1, ho / h), so a lake under a thin beach film meets a wall
// and a sheet keeps the slope force, instead of switching at a tiny neighbour depth. A surface at
// or above the face bed takes the paper's form unblended (Db = 0), so moving deep water keeps the
// whole drive of the lifted surface. Within the other side's depth of the face bed (lift < ho)
// the blend eases in, w = 1 - (1 - min(1, ho / h)) lift / ho (Boann 12), so the bed term is
// continuous where a surface crosses the face bed; a surface lower than that, and any surface
// against a dry side, keep the full blend. The step there (Boann 10-11) let a last-bit rounding
// difference (fused multiply-adds) flip a side across it and grow to millimetres.
inline float mf_srm_bed(float h, float s, float e, float db, float ho, bool raised, float hg) {
    float aud = hg * (h * h - s * s);            // Audusse float form, also the wall form
    if (h <= MF_HVEL) {                          // a film with no velocity: no slope force
        return aud;
    }
    float lift = e - h;                          // face bed above the side's own surface
    if (lift <= 0.0f) {
        return raised ? hg * (h + s) * e : aud;  // Db = 0; unraised this IS Audusse (s = h - e)
    }
    float dbw = fmin(db, lift);                  // wet-neighbour lowering, > 0 unless db is 0
    if (!raised && dbw >= lift) {
        return aud;                              // the step is cut to a wall: Audusse, same bits
    }
    float wet = hg * (h + s) * (e - dbw);
    float w = fmin(1.0f, ho / h);
    if (lift < ho) {
        w = 1.0f - (1.0f - w) * (lift / ho);     // eases in from the face bed (continuous)
    }
    return aud + w * (wet - aud);
}

// mf_srm: face depths and bed terms of the surface reconstruction method (SRM) of Xia, Liang,
// Ming & Hou (2017, Water Resources Research 53:3730, section 4.2), written clean-room from the
// paper and the project's functional spec (Boann 10).
//   zL, hL / zR, hR  bed and depth of the - (L) and + (R) cells along the face normal
//   mL, mR           each cell's minmod-limited bed change across one cell, signed L -> R
//   fr               the faster side's Froude number (mf_froude)
// Returns the face depths sL / sR handed to HLLC and the bed terms bL / bR added to the L cell's
// and the R cell's normal momentum flux (the cell update subtracts its right / south face as L
// and adds its left / north face as R).
// The paper's steps, in face-relative terms (d = zR - zL, so only depth-sized numbers meet):
//   (25)-(26) limited bed at the face from each side: zL + mL/2 and zR - mR/2; their jump
//             db = d - (mL + mR)/2 has the sign of d and |db| <= |d| (minmod is monotone);
//   (24)      lift the LOWER surface toward the higher one, by at most the part of the bed step
//             the smooth slopes explain (|d| - |db|): a sheet on a resolved slope meets its
//             neighbour at full depth instead of falling off a cliff ("waterfall effect");
//   (28)-(30) face bed max(zL, zR) (unchanged by the lift), face depths max(0, eta' - z_face);
//   (32)-(34) bed terms, mf_srm_bed.
// Project rules on top: a flat face, equal surfaces, and the faded-out raise give Audusse to the
// bit; the raise fades in still deep water (MF_SRM_*).
struct SRM { float sL, sR, bL, bR; };
inline SRM mf_srm(float zL, float hL, float zR, float hR, float mL, float mR, float fr, float g) {
    SRM o;
    float hg = 0.5f * g;
    float zf = fmax(zL, zR);
    float etaL = zL + hL;
    float etaR = zR + hR;
    // Audusse (2004): the answer for a flat face, a lake at rest and wherever nothing is raised
    o.sL = fmax(0.0f, etaL - zf);
    o.sR = fmax(0.0f, etaR - zf);
    o.bL = hg * (hL * hL - o.sL * o.sL);
    o.bR = hg * (hR * hR - o.sR * o.sR);
    float d = zR - zL;
    if (d == 0.0f || etaL == etaR || (hL <= 0.0f && hR <= 0.0f)) {
        return o;
    }
    float ad = fabs(d);
    float jump = d - 0.5f * (mL + mR);           // eq. (25), signed like d
    float adb = fmin(ad, fmax(0.0f, jump * (d > 0.0f ? 1.0f : -1.0f)));
    float deta = d + (hR - hL);                  // etaR - etaL, depth-sized arithmetic
    bool rup = d > 0.0f;                         // R is the higher cell, L is lifted
    float hlo = rup ? hL : hR;                   // the lower cell
    float hhi = rup ? hR : hL;
    float up = rup ? deta : -deta;               // how far the higher surface stands above
    float raise = fmax(0.0f, fmin(ad - adb, up));  // eq. (24)
    // project rule: fade the raise in still deep water
    float hmin = fmin(hL, hR);
    float fd = fmin(1.0f, fmax(0.0f, (MF_SRM_D1 * ad - hmin) / ((MF_SRM_D1 - MF_SRM_D0) * ad)));
    float ff = fmin(1.0f, fmax(0.0f, (fr - MF_SRM_F0) / (MF_SRM_F1 - MF_SRM_F0)));
    raise *= fmax(fd, ff);
    // the lower side's face depth: its own depth plus the raise, less the step up to the face bed
    float slo = raise > 0.0f ? fmax(0.0f, hlo + raise - ad) : (rup ? o.sL : o.sR);
    float blo = mf_srm_bed(hlo, slo, ad, adb, hhi, raise > 0.0f, hg);
    // the higher side is untouched: its face bed is its own bed, its face depth its own depth
    if (rup) {
        o.sL = slo;
        o.bL = blo;
    } else {
        o.sR = slo;
        o.bR = blo;
    }
    return o;
}

// ---- end of the copy ---------------------------------------------------------------------------

// HLLC flux across a face, in the face-normal frame (identical to kernels_fv2.metal / kernels_fv.metal).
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

// the modal slope of a cell's variable, read as 0 when the cell is at or below the dry depth (a
// dry / near-dry cell is first order: positivity-preserving at a wet/dry front). `comp` is 1 for the
// x-slope, 2 for the y-slope within the packed triplet.
inline float mf_sx(device const float* U, uint i, float h0c) {
    return (h0c > MF_DRYSLOPE) ? U[3u * i + 1u] : 0.0f;
}
inline float mf_sy(device const float* U, uint i, float h0c) {
    return (h0c > MF_DRYSLOPE) ? U[3u * i + 2u] : 0.0f;
}

// velocity at a reconstruction point, as a PRIMITIVE (quotient rule): u = q0/h0 + fac*(sq - u0*sh)/h0,
// where sq, sh are the cell's modal discharge and depth slopes and fac is the basis value at the point
// (+/-sqrt(3) at an edge, +/-1 at an internal Gauss point). This never divides a reconstructed point
// discharge by a reconstructed point depth, which on a steep bank collapses to a few mm and makes the
// velocity (and so the result) swing with the last bit of float32 rounding - the GPU-vs-CPU gap PierreD
// saw on DG2 (1 cm), the same cause as the FV2 fix in Runner 3.66.0. The cell-mean depth h0c is the
// denominator, so the edge/Gauss velocity stays bounded by the cell's.
inline float mf_pvel(float q0, float h0c, float sq, float sh, float fac) {
    if (h0c <= MF_HVEL) { return 0.0f; }
    float u0 = q0 / h0c;
    return u0 + fac * (sq - u0 * sh) / h0c;
}

// DG2's use of the surface reconstruction (Boann 12, clean-room): at a face, mf_srm takes the two
// cells' modal EDGE depths (their linear modes evaluated at the face) and the cells' minmod bed changes
// across one cell, exactly as FV1 takes cell averages. Its face depths feed HLLC; its bed terms
// bL / bR enter only the element-average momentum equation (project rule a). The slope (first-moment)
// equations take the bed term in the Audusse form 1/2 g (h_edge^2 - s^2) with the reconstruction's face
// depth s (project rule b): the reconstruction's own bed term in the slope equation forces a uniform
// sheet's discharge slope every stage. k_faces_dg2 computes each face's reconstruction once and
// stores its four bed terms in fs (mf_fs); k_cont_dg2 reads them there and never a neighbour's state,
// which other threads of the same dispatch are overwriting.
struct DS { SRM s; float hL, hR; };

// fs layout: for the x faces (xf = ny (nx + 1) of them, index r (nx + 1) + c) four runs of xf:
// [0] bL, [1] bR (the average equation's bed term of the west / east cell, rule a), [2] and [3] the
// slope equation's Audusse-form term of the west / east cell, rule b; then the same four runs over
// the y faces (yf = (ny + 1) nx, index r nx + c; north = L, south = R). 0 on a domain-edge or NoData
// face.
inline uint mf_fs_x(constant Params& p) { return p.ny * (p.nx + 1u); }
inline uint mf_fs_y(constant Params& p) { return (p.ny + 1u) * p.nx; }
inline void mf_fs(device float* fs, uint base, uint n, uint f, DS q, float g) {
    float hg = 0.5f * g;
    fs[base + f] = q.s.bL;
    fs[base + n + f] = q.s.bR;
    fs[base + 2u * n + f] = hg * (q.hL * q.hL - q.s.sL * q.s.sL);
    fs[base + 3u * n + f] = hg * (q.hR * q.hR - q.s.sR * q.s.sR);
}
inline void mf_fs_zero(device float* fs, uint base, uint n, uint f) {
    fs[base + f] = 0.0f;
    fs[base + n + f] = 0.0f;
    fs[base + 2u * n + f] = 0.0f;
    fs[base + 3u * n + f] = 0.0f;
}   // the reconstruction plus the two edge depths it was given

// the x-face between cells l (west, its +x edge) and l + 1 (east, its -x edge); c = l's column
inline DS mf_dg2_srm_x(device const float* z, device const float* Uh, device const float* Uhu,
                       device const float* Uhv, device const uchar* ok, uint l, uint c, uint nx,
                       float g) {
    uint rr = l + 1u;
    float h0l = Uh[3u * l], h0r = Uh[3u * rr];
    float sel = mf_sx(Uh, l, h0l), ser = mf_sx(Uh, rr, h0r);
    float zl = z[l], zr = z[rr];
    DS o;
    o.hL = fmax(0.0f, h0l + MF_SQ3 * sel);
    o.hR = fmax(0.0f, h0r - MF_SQ3 * ser);
    float mL = (c >= 1u && ok[l - 1u] != 0) ? mf_minmod(zl - z[l - 1u], zr - zl) : 0.0f;
    float mR = (c + 2u < nx && ok[rr + 1u] != 0) ? mf_minmod(zr - zl, z[rr + 1u] - zr) : 0.0f;
    float uL = mf_pvel(Uhu[3u * l], h0l, mf_sx(Uhu, l, h0l), sel,  MF_SQ3);
    float vL = mf_pvel(Uhv[3u * l], h0l, mf_sx(Uhv, l, h0l), sel,  MF_SQ3);
    float uR = mf_pvel(Uhu[3u * rr], h0r, mf_sx(Uhu, rr, h0r), ser, -MF_SQ3);
    float vR = mf_pvel(Uhv[3u * rr], h0r, mf_sx(Uhv, rr, h0r), ser, -MF_SQ3);
    o.s = mf_srm(zl, o.hL, zr, o.hR, mL, mR, mf_froude(uL, vL, o.hL, uR, vR, o.hR, g), g);
    return o;
}

// the y-face between cells u (north, its +y edge) and u + nx (south, its -y edge); r = u's row
inline DS mf_dg2_srm_y(device const float* z, device const float* Uh, device const float* Uhu,
                       device const float* Uhv, device const uchar* ok, uint u, uint r, uint nx,
                       uint ny, float g) {
    uint d = u + nx;
    float h0u = Uh[3u * u], h0d = Uh[3u * d];
    float seu = mf_sy(Uh, u, h0u), sed = mf_sy(Uh, d, h0d);
    float zu = z[u], zd = z[d];
    DS o;
    o.hL = fmax(0.0f, h0u + MF_SQ3 * seu);
    o.hR = fmax(0.0f, h0d - MF_SQ3 * sed);
    float mU = (r >= 1u && ok[u - nx] != 0) ? mf_minmod(zu - z[u - nx], zd - zu) : 0.0f;
    float mD = (r + 2u < ny && ok[d + nx] != 0) ? mf_minmod(zd - zu, z[d + nx] - zd) : 0.0f;
    float nU = mf_pvel(Uhv[3u * u], h0u, mf_sy(Uhv, u, h0u), seu,  MF_SQ3);
    float tU = mf_pvel(Uhu[3u * u], h0u, mf_sy(Uhu, u, h0u), seu,  MF_SQ3);
    float nD = mf_pvel(Uhv[3u * d], h0d, mf_sy(Uhv, d, h0d), sed, -MF_SQ3);
    float tD = mf_pvel(Uhu[3u * d], h0d, mf_sy(Uhu, d, h0d), sed, -MF_SQ3);
    o.s = mf_srm(zu, o.hL, zd, o.hR, mU, mD, mf_froude(nU, tU, o.hL, nD, tD, o.hR, g), g);
    return o;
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
kernel void k_stage_p_dg2(MF_ARGS_DG2) { st[S_STAGE] = 0u; }
kernel void k_stage_c_dg2(MF_ARGS_DG2) { st[S_STAGE] = 1u; }

// one thread: at stage 0, the step's dt from the CFL condition (max wave speed of U^n over the
// window, DG2's CFL = 1/3) and the source rates at the start of the step. At stage 1 dt is reused.
kernel void k_begin_dg2(MF_ARGS_DG2) {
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
            float he = Uh[3u * e];
            bool xn = mf_wl_xnormal(s_cell[k], p);
            float ue = mf_vel(Uhu[3u * e], he);
            float ve = mf_vel(Uhv[3u * e], he);
            Gh gq = mf_ghost_level(lev, z[e], he, xn ? ue : ve, xn ? ve : ue,
                                   mf_wl_sgn(s_cell[k], p), p.g);
            wm = fmax(wm, sqrt(gq.un * gq.un + gq.ut * gq.ut) + sqrt(p.g * gq.h));
        }
        float cfl = fmin(p.alpha, MF_DG2_CFL);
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

// every cell of the window: at the predictor (stage 0) save U^n (all three modal coefficients of
// each variable) for the RK2 blend, before k_cont_dg2 overwrites the state. A no-op at the corrector.
kernel void k_save_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f || st[S_STAGE] != 0u || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * p.nx + c;
    uint j = 3u * i;
    for (uint m = 0u; m < 3u; ++m) {
        Uh0[j + m] = Uh[j + m];
        Uhu0[j + m] = Uhu[j + m];
        Uhv0[j + m] = Uhv[j + m];
    }
}

// every cell of the window: the optional local slope limiter (Params.limiter != 0). A minmod limiter
// of the modal slopes against the neighbour element-average jumps: the free surface eta = z + h for
// the mass slope (so a limited lake stays well balanced), the discharges directly. Applied before
// the face sweep of each RK stage, only where a slope is actually clipped. A no-op when limiter == 0.
kernel void k_limit_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f || p.limiter == 0u || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * nx + c;
    if (ok[i] == 0) { return; }
    float h0c = Uh[3u * i + 0u];
    if (h0c <= MF_DRYSLOPE) {       // dry / near-dry: already first order, nothing to limit
        Uh[3u * i + 1u] = 0.0f; Uh[3u * i + 2u] = 0.0f;
        Uhu[3u * i + 1u] = 0.0f; Uhu[3u * i + 2u] = 0.0f;
        Uhv[3u * i + 1u] = 0.0f; Uhv[3u * i + 2u] = 0.0f;
        return;
    }
    // the edge value is w0 +/- sqrt(3) w1, so the modal slope that matches a neighbour-average jump
    // dW is dW / sqrt(3). Limit sqrt(3) w1 against the one-sided jumps, then divide back.
    float etaC = z[i] + h0c;
    bool hlx = (c > 0u) && ok[i - 1u] != 0;
    bool hhx = (c + 1u < nx) && ok[i + 1u] != 0;
    float dEtaL = hlx ? (etaC - (z[i - 1u] + Uh[3u * (i - 1u)])) : 0.0f;
    float dEtaR = hhx ? ((z[i + 1u] + Uh[3u * (i + 1u)]) - etaC) : 0.0f;
    Uh[3u * i + 1u] = mf_minmod3(MF_SQ3 * Uh[3u * i + 1u], dEtaL, dEtaR) / MF_SQ3;
    float dUL = hlx ? (Uhu[3u * i] - Uhu[3u * (i - 1u)]) : 0.0f;
    float dUR = hhx ? (Uhu[3u * (i + 1u)] - Uhu[3u * i]) : 0.0f;
    Uhu[3u * i + 1u] = mf_minmod3(MF_SQ3 * Uhu[3u * i + 1u], dUL, dUR) / MF_SQ3;
    float dVL = hlx ? (Uhv[3u * i] - Uhv[3u * (i - 1u)]) : 0.0f;
    float dVR = hhx ? (Uhv[3u * (i + 1u)] - Uhv[3u * i]) : 0.0f;
    Uhv[3u * i + 1u] = mf_minmod3(MF_SQ3 * Uhv[3u * i + 1u], dVL, dVR) / MF_SQ3;
    bool hly = (r > 0u) && ok[i - nx] != 0;
    bool hhy = (r + 1u < ny) && ok[i + nx] != 0;
    float dEtaN = hly ? (etaC - (z[i - nx] + Uh[3u * (i - nx)])) : 0.0f;
    float dEtaS = hhy ? ((z[i + nx] + Uh[3u * (i + nx)]) - etaC) : 0.0f;
    Uh[3u * i + 2u] = mf_minmod3(MF_SQ3 * Uh[3u * i + 2u], dEtaN, dEtaS) / MF_SQ3;
    float dUN = hly ? (Uhu[3u * i] - Uhu[3u * (i - nx)]) : 0.0f;
    float dUS = hhy ? (Uhu[3u * (i + nx)] - Uhu[3u * i]) : 0.0f;
    Uhu[3u * i + 2u] = mf_minmod3(MF_SQ3 * Uhu[3u * i + 2u], dUN, dUS) / MF_SQ3;
    float dVN = hly ? (Uhv[3u * i] - Uhv[3u * (i - nx)]) : 0.0f;
    float dVS = hhy ? (Uhv[3u * (i + nx)] - Uhv[3u * i]) : 0.0f;
    Uhv[3u * i + 2u] = mf_minmod3(MF_SQ3 * Uhv[3u * i + 2u], dVN, dVS) / MF_SQ3;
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

// every face of the window: HLLC flux of the DG2 modal edge states at the surface reconstruction's
// face depths. Same face ownership and domain-edge ghosting as kernels_fv2.metal; each side's edge
// value is w0 +/- sqrt(3) w1 (the modal value at the shared edge). The bed terms are added in
// k_cont_dg2 (per cell, from the same reconstruction).
kernel void k_faces_dg2(MF_ARGS_DG2) {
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
        uint xfn = mf_fs_x(p);
        mf_fs_zero(fs, 0u, xfn, f);
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (c > 0u && c < nx) {       // interior face between l (+x edge) and rr (-x edge)
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            if (ok[l] != 0 && ok[rr] != 0) {
                float h0l = Uh[3u * l], h0r = Uh[3u * rr];
                float sel = mf_sx(Uh, l, h0l), ser = mf_sx(Uh, rr, h0r);
                // face depths from the surface reconstruction of the two modal edge depths
                DS q = mf_dg2_srm_x(z, Uh, Uhu, Uhv, ok, l, c - 1u, nx, g);
                mf_fs(fs, 0u, xfn, f, q, g);
                float hLs = q.s.sL;
                float hRs = q.s.sR;
                float uL = mf_pvel(Uhu[3u * l], h0l, mf_sx(Uhu, l, h0l), sel,  MF_SQ3);
                float vL = mf_pvel(Uhv[3u * l], h0l, mf_sx(Uhv, l, h0l), sel,  MF_SQ3);
                float uR = mf_pvel(Uhu[3u * rr], h0r, mf_sx(Uhu, rr, h0r), ser, -MF_SQ3);
                float vR = mf_pvel(Uhv[3u * rr], h0r, mf_sx(Uhv, rr, h0r), ser, -MF_SQ3);
                fl = mf_hllc(hLs, uL, vL, hRs, uR, vR, g);
            } else if (ok[l] != 0 && Uh[3u * l] > MF_HVEL) {  // NoData on the right: a wall, as at the domain edge
                float wn = mf_vel(Uhu[3u * l], Uh[3u * l]);
                float wt = mf_vel(Uhv[3u * l], Uh[3u * l]);
                fl = mf_hllc(Uh[3u * l], wn, wt, Uh[3u * l], -wn, wt, g);
            } else if (ok[rr] != 0 && Uh[3u * rr] > MF_HVEL) {  // NoData on the left: a wall
                float wn = mf_vel(Uhu[3u * rr], Uh[3u * rr]);
                float wt = mf_vel(Uhv[3u * rr], Uh[3u * rr]);
                fl = mf_hllc(Uh[3u * rr], -wn, wt, Uh[3u * rr], wn, wt, g);
            }
        } else {                      // domain edge: W (c == 0, cell on the + side) or E (c == nx)
            bool west = c == 0u;
            uint ii = west ? r * nx : r * nx + nx - 1u;
            if (ok[ii] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + (west ? r : ny + r)] : MF_WL_NONE;
                float hi = Uh[3u * ii];
                uint jn = nx > 1u ? (west ? ii + 1u : ii - 1u) : ii;   // one step inward
                fl = mf_edge_face(lev, (p.free_mask & (west ? MF_W : MF_E)) != 0u, nx > 1u,
                                  z[jn] + Uh[3u * jn], z[ii], hi, mf_vel(Uhu[3u * ii], hi),
                                  mf_vel(Uhv[3u * ii], hi), n2[ii], west ? -1.0f : 1.0f, p.dx, g,
                                  &outflow, &wlin);
            }
        }
        fxh[f] = fl.h;
        fxhu[f] = fl.mn;
        fxhv[f] = fl.mt;
    }

    if (yon) {                        // y-face at (face row r, col c), 0..ny. Normal = y (south +).
        uint f = r * nx + c;
        uint yb = 4u * mf_fs_x(p), yfn = mf_fs_y(p);
        mf_fs_zero(fs, yb, yfn, f);
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (r > 0u && r < ny) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0) {
                float h0u = Uh[3u * u], h0d = Uh[3u * d];
                float seu = mf_sy(Uh, u, h0u), sed = mf_sy(Uh, d, h0d);
                DS q = mf_dg2_srm_y(z, Uh, Uhu, Uhv, ok, u, r - 1u, nx, ny, g);
                mf_fs(fs, yb, yfn, f, q, g);
                float hUs = q.s.sL;
                float hDs = q.s.sR;
                float nU = mf_pvel(Uhv[3u * u], h0u, mf_sy(Uhv, u, h0u), seu,  MF_SQ3);
                float tU = mf_pvel(Uhu[3u * u], h0u, mf_sy(Uhu, u, h0u), seu,  MF_SQ3);
                float nD = mf_pvel(Uhv[3u * d], h0d, mf_sy(Uhv, d, h0d), sed, -MF_SQ3);
                float tD = mf_pvel(Uhu[3u * d], h0d, mf_sy(Uhu, d, h0d), sed, -MF_SQ3);
                fl = mf_hllc(hUs, nU, tU, hDs, nD, tD, g);
            } else if (ok[u] != 0 && Uh[3u * u] > MF_HVEL) {  // NoData on the south: a wall, as at the domain edge
                float wn = mf_vel(Uhv[3u * u], Uh[3u * u]);
                float wt = mf_vel(Uhu[3u * u], Uh[3u * u]);
                fl = mf_hllc(Uh[3u * u], wn, wt, Uh[3u * u], -wn, wt, g);
            } else if (ok[d] != 0 && Uh[3u * d] > MF_HVEL) {  // NoData on the north: a wall
                float wn = mf_vel(Uhv[3u * d], Uh[3u * d]);
                float wt = mf_vel(Uhu[3u * d], Uh[3u * d]);
                fl = mf_hllc(Uh[3u * d], -wn, wt, Uh[3u * d], wn, wt, g);
            }
        } else {                      // domain edge: N (r == 0, cell on the + side) or S (r == ny)
            bool north = r == 0u;
            uint ii = north ? c : (ny - 1u) * nx + c;
            if (ok[ii] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + 2u * ny + (north ? c : nx + c)] : MF_WL_NONE;
                float hi = Uh[3u * ii];
                uint jn = ny > 1u ? (north ? ii + nx : ii - nx) : ii;   // one step inward
                fl = mf_edge_face(lev, (p.free_mask & (north ? MF_N : MF_S)) != 0u, ny > 1u,
                                  z[jn] + Uh[3u * jn], z[ii], hi, mf_vel(Uhv[3u * ii], hi),
                                  mf_vel(Uhu[3u * ii], hi), n2[ii], north ? -1.0f : 1.0f, p.dx, g,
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

// every cell of the window: the DG2 RK2 update of all three modal coefficients of each variable. The
// element-average coefficient is updated from the interface fluxes plus the surface reconstruction's
// bed terms; each slope coefficient from the interface fluxes (with the Audusse-form bed term)
// weighted by sqrt(3) minus the physical flux at the two internal Gauss points (the DG2 volume term).
// Friction acts on each stage's state (Boann 12); the depth >= 0 clip acts on the element average,
// and the running maxima on the corrector stage.
kernel void k_cont_dg2(MF_ARGS_DG2) {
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
    uint i = r * nx + c;
    uint j = 3u * i;
    // a skipped cell stays at nine zeros and joins the stage-1 reductions with zeros (see MF_TILE).
    // Stage 0 has no reduction: every thread returns together, on or off.
    float nh0 = 0.0f;
    float clip = 0.0f;
    float wcell = 0.0f;
    if (mf_on(st, ton, gid.x, gid.y, p)) {
    uint fx = r * (nx + 1u) + c;
    float dx = p.dx;
    float g = p.g;
    float half_g = 0.5f * g;

    // current-stage modal coefficients (slopes zeroed when the cell is dry / near-dry)
    float h0 = Uh[j], hu0 = Uhu[j], hv0 = Uhv[j];
    float hx = mf_sx(Uh, i, h0), hy = mf_sy(Uh, i, h0);
    float ux = mf_sx(Uhu, i, h0), uy = mf_sy(Uhu, i, h0);
    float vx = mf_sx(Uhv, i, h0), vy = mf_sy(Uhv, i, h0);

    // -- bed terms per face (surface reconstruction, Boann 12), as k_faces_dg2 stored them in fs:
    // bA the reconstruction's bed term for the element average (rule a), bS the Audusse form
    // 1/2 g (h_edge^2 - s^2) for the slope equation (rule b); this cell is the east face's L side,
    // the west face's R side, the south face's L (north) side and the north face's R (south) side.
    // 0 on a domain-edge or NoData face (its flux is a ghost or a wall).
    uint xfn = mf_fs_x(p), yb = 4u * xfn, yfn = mf_fs_y(p);
    float bAxR = fs[fx + 1u],                bAxL = fs[xfn + fx];
    float bSxR = fs[2u * xfn + fx + 1u],     bSxL = fs[3u * xfn + fx];
    float bAyD = fs[yb + i + nx],            bAyU = fs[yb + yfn + i];
    float bSyD = fs[yb + 2u * yfn + i + nx], bSyU = fs[yb + 3u * yfn + i];

    // face momentum fluxes plus bed terms: average (A, rule a) and slope (S, rule b)
    float ChuE = fxhu[fx + 1u] + bAxR, ChuW = fxhu[fx] + bAxL;     // x normal momentum
    float ChvS = fyhv[i + nx] + bAyD, ChvN = fyhv[i] + bAyU;       // y normal momentum
    float ShuE = fxhu[fx + 1u] + bSxR, ShuW = fxhu[fx] + bSxL;
    float ShvS = fyhv[i + nx] + bSyD, ShvN = fyhv[i] + bSyU;

    // -- internal Gauss-point physical fluxes (cell's own bed; xi,eta = +/- 1/sqrt(3)) -------
    // x direction: states w0 +/- w1x
    float hxp = fmax(0.0f, h0 + hx), hxm = fmax(0.0f, h0 - hx);
    float huxp = hu0 + ux, huxm = hu0 - ux;
    // (hv at the x-Gauss points is no longer formed: the tangential velocity vxp/vxm is primitive)
    float uxp = mf_pvel(hu0, h0, ux, hx,  1.0f), uxm = mf_pvel(hu0, h0, ux, hx, -1.0f);
    float vxp = mf_pvel(hv0, h0, vx, hx,  1.0f), vxm = mf_pvel(hv0, h0, vx, hx, -1.0f);
    float Fh_xp = huxp,                         Fh_xm = huxm;                       // mass
    float Fhu_xp = huxp * uxp + half_g * hxp * hxp, Fhu_xm = huxm * uxm + half_g * hxm * hxm;
    float Fhv_xp = huxp * vxp,                  Fhv_xm = huxm * vxm;                // tangential
    // y direction: states w0 +/- w1y
    float hyp = fmax(0.0f, h0 + hy), hym = fmax(0.0f, h0 - hy);
    // (hu at the y-Gauss points is no longer formed: the tangential velocity uyp/uym is primitive)
    float hvyp = hv0 + vy, hvym = hv0 - vy;
    float vyp = mf_pvel(hv0, h0, vy, hy,  1.0f), vym = mf_pvel(hv0, h0, vy, hy, -1.0f);
    float uyp = mf_pvel(hu0, h0, uy, hy,  1.0f), uym = mf_pvel(hu0, h0, uy, hy, -1.0f);
    float Gh_yp = hvyp,                         Gh_ym = hvym;                       // mass
    float Ghv_yp = hvyp * vyp + half_g * hyp * hyp, Ghv_ym = hvym * vym + half_g * hym * hym;
    float Ghu_yp = hvyp * uyp,                  Ghu_ym = hvym * uym;                // tangential

    float invdx = dt / dx;
    float s3 = MF_SQ3 * invdx;

    // -- residuals L(U) for the three modal coefficients of each variable --------------------
    // element average (coefficient 0): interface-flux divergence + source (as FV2)
    float dh0  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu0 = -invdx * ((ChuE - ChuW) + (fyhu[i + nx] - fyhu[i]));
    float dhv0 = -invdx * ((fxhv[fx + 1u] - fxhv[fx]) + (ChvS - ChvN));
    // x-slope (coefficient 1): sqrt(3) (interface sum) - sqrt(3) (internal Gauss sum), x only
    float dhx  = -s3 * ((fxh[fx + 1u] + fxh[fx]) - (Fh_xp + Fh_xm));
    float dhux = -s3 * ((ShuE + ShuW) - (Fhu_xp + Fhu_xm));
    float dhvx = -s3 * ((fxhv[fx + 1u] + fxhv[fx]) - (Fhv_xp + Fhv_xm));
    // y-slope (coefficient 2): y only
    float dhy  = -s3 * ((fyh[i + nx] + fyh[i]) - (Gh_yp + Gh_ym));
    float dhuy = -s3 * ((fyhu[i + nx] + fyhu[i]) - (Ghu_yp + Ghu_ym));
    float dhvy = -s3 * ((ShvS + ShvN) - (Ghv_yp + Ghv_ym));

    float srcterm = src[i] * dt / (dx * dx);     // point source into the element average

    // -- this stage's state, its friction, then the SSP-RK2 blend ------------------------------
    // F(S): the stage's forward-Euler state S = U + dt L(U) + source, retarded by the implicit Manning
    // friction (mf_dg2_fric, piecewise planar). Predictor U* = F(U^n + dt L(U^n)); corrector
    // U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*)) (Boann 12, as FV2 since 8.11.0). With friction only on
    // the blended U^{n+1}, the predictor ran a whole step frictionless; on a thin sheet down a slope the
    // corrector then moved water at many times the steady speed and the sheet settled 35-90 % too
    // shallow. A steady uniform sheet is a fixed point of each stage.
    float sh0 = h0 + dh0 + srcterm, shu0 = hu0 + dhu0, shv0 = hv0 + dhv0;
    float shx = hx + dhx, shux = ux + dhux, shvx = vx + dhvx;
    float shy = hy + dhy, shuy = uy + dhuy, shvy = vy + dhvy;
    if (sh0 > MF_HVEL) {
        mf_dg2_fric(sh0, shx, shy, &shu0, &shux, &shuy, &shv0, &shvx, &shvy, n2[i], dt, g);
    } else {                         // a stage state with no water carries no momentum
        shu0 = 0.0f; shux = 0.0f; shuy = 0.0f;
        shv0 = 0.0f; shvx = 0.0f; shvy = 0.0f;
    }
    float nhu0, nhv0, nhx, nhux, nhvx, nhy, nhuy, nhvy;
    if (stage == 0u) {
        nh0 = sh0;  nhu0 = shu0;  nhv0 = shv0;
        nhx = shx;  nhux = shux;  nhvx = shvx;
        nhy = shy;  nhuy = shuy;  nhvy = shvy;
    } else {
        nh0  = 0.5f * (Uh0[j]       + sh0);
        nhu0 = 0.5f * (Uhu0[j]      + shu0);
        nhv0 = 0.5f * (Uhv0[j]      + shv0);
        nhx  = 0.5f * (Uh0[j + 1u]  + shx);
        nhux = 0.5f * (Uhu0[j + 1u] + shux);
        nhvx = 0.5f * (Uhv0[j + 1u] + shvx);
        nhy  = 0.5f * (Uh0[j + 2u]  + shy);
        nhuy = 0.5f * (Uhu0[j + 2u] + shuy);
        nhvy = 0.5f * (Uhv0[j + 2u] + shvy);
        if (sh0 <= MF_HVEL && nh0 > MF_HVEL) {   // overdrawn stage: retard the blend instead
            mf_dg2_fric(nh0, nhx, nhy, &nhu0, &nhux, &nhuy, &nhv0, &nhvx, &nhvy, n2[i], dt, g);
        }
    }

    if (nh0 <= 0.0f) {               // positivity: a dry element average is first order and still
        clip = -nh0 * dx * dx;
        nh0 = 0.0f;
        nhu0 = 0.0f; nhv0 = 0.0f;
        nhx = 0.0f; nhux = 0.0f; nhvx = 0.0f;
        nhy = 0.0f; nhuy = 0.0f; nhvy = 0.0f;
    }
    if (ok[i] == 0) {
        nh0 = 0.0f; nhu0 = 0.0f; nhv0 = 0.0f;
        nhx = 0.0f; nhux = 0.0f; nhvx = 0.0f;
        nhy = 0.0f; nhuy = 0.0f; nhvy = 0.0f;
    }
    Uh[j] = nh0;   Uh[j + 1u] = nhx;   Uh[j + 2u] = nhy;
    Uhu[j] = nhu0; Uhu[j + 1u] = nhux; Uhu[j + 2u] = nhuy;
    Uhv[j] = nhv0; Uhv[j + 1u] = nhvx; Uhv[j + 2u] = nhvy;
    }

    // the predictor's clip is a half-step transient; every thread returns before any
    // reduction (stage 0 has none). Maxima are the corrector's, and only in an on tile.
    if (stage == 0u) {
        return;
    }
    if (mf_on(st, ton, gid.x, gid.y, p)) {
    float th = (p.t0 + sf[S_T] + dt) / 3600.0f;
    float vmagn = 0.0f;
    if (nh0 > MF_HVEL) {
        float un = mf_vel(Uhu[j], nh0);
        float vn = mf_vel(Uhv[j], nh0);
        float cc = sqrt(p.g * nh0);
        wcell = fmax(fabs(un) + cc, fabs(vn) + cc);
        vmagn = sqrt(un * un + vn * vn);
    }
    if (nh0 > p.dry) {
        if (nh0 > hmax[i]) {
            hmax[i] = nh0;
            tmax[i] = th;
        }
        if (nh0 > p.arr_depth && arr[i] == MF_NODATA) {
            arr[i] = th;
        }
    }
    if (vmagn > vmax[i]) {
        vmax[i] = vmagn;
    }
    if (nh0 > p.dry) {
        float dv = nh0 * vmagn;
        uint jd = mf_cells(p) + i;
        if (dv > vmax[jd]) {
            vmax[jd] = dv;
        }
    }
    }

    bool wet = nh0 > 0.0f;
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
kernel void k_end_dg2(MF_ARGS_DG2) {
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

kernel void k_tclear_dg2(MF_ARGS_DG2) {
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    if (gid.x < ntx && gid.y < nty) {
        tseed[gid.y * ntx + gid.x] = 0u;
    }
}

kernel void k_tseed_dg2(MF_ARGS_DG2) {
    if (gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint nx = p.nx;
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint tile = (gid.y / MF_TILE) * ntx + gid.x / MF_TILE;
    if (st[S_TILES] != 2u || ton[tile] != 0u) {
        uint j = 3u * ((p.r0 + gid.y) * nx + (p.c0 + gid.x));
        bool seed = false;
        for (uint m = 0u; m < 3u; ++m) {
            if (Uh[j + m] != 0.0f || Uhu[j + m] != 0.0f || Uhv[j + m] != 0.0f) {
                seed = true;
            }
        }
        if (seed) {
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

kernel void k_tgrow_dg2(MF_ARGS_DG2) {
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
