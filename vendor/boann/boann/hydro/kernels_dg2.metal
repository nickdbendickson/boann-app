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
//     RKDG2 linear-stability limit, below the finite-volume 0.45), computed on the GPU every step,
//     at a point source also from the depth its inflow reaches in the step (mf_src_dt, 15.0.1);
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
// A shared word that the threads of a dispatch only raise (the next step's wave speed, a side of the
// wet box, a tile's mark), only lower or only set bits in is read first, and the atomic is done only when this
// thread's value would move the word (Boann 17.1.2). The word moves one way within a dispatch, so a
// value that does not move the word as read cannot move the word as it now is: the word ends as it
// did when every SIMD group did the atomic. Far fewer atomics on one address. mf_shim.h (the CPU
// build) and ocl_shim.h (OpenCL) do the same under these names. No kernel reads what they return.
inline uint mf_fetch_max(device atomic_uint* a, uint v) {
    uint o = atomic_load_explicit(a, memory_order_relaxed);
    return v > o ? atomic_fetch_max_explicit(a, v, memory_order_relaxed) : o;
}
inline uint mf_fetch_min(device atomic_uint* a, uint v) {
    uint o = atomic_load_explicit(a, memory_order_relaxed);
    return v < o ? atomic_fetch_min_explicit(a, v, memory_order_relaxed) : o;
}
inline uint mf_fetch_or(device atomic_uint* a, uint v) {
    uint o = atomic_load_explicit(a, memory_order_relaxed);
    return (o & v) != v ? atomic_fetch_or_explicit(a, v, memory_order_relaxed) : o;
}
#define atomic_fetch_max_explicit(a, v, o) mf_fetch_max((a), (v))
#define atomic_fetch_min_explicit(a, v, o) mf_fetch_min((a), (v))
#define atomic_fetch_or_explicit(a, v, o) mf_fetch_or((a), (v))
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
#define MF_PART 16u     // some cells of a FREE side are not FREE (mf_free_x / mf_free_y)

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
#define S_RAIND 17     // float: rainfall depth added in this batch (m; x valid cells x dx^2 = m3), as FV1's
#define S_RAIN 20      // float: rainfall rate this step (m/s); FV1 keeps it in 16, DG2's S_STAGE
#define S_TILES 18     // uint: 0 = every cell runs; 1 = the host turned the skip on (this batch's first redraw scans every cell); 2 = k_tgrow_dg2 has written ton
#define S_LACK 23      // uint, atomic: 1: a shared cell lacks water for its links; 2: one did
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define S_QOUT2 21     // uint, atomic: where it rains, what S_QOUT's coarser unit leaves over (mf_book)
#define S_QBIN2 22     // uint, atomic: the same of S_QBIN
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f

// Dry-tile skip. Same tiles as FV1 (MF_TILE 8, state word 18). Exact when all three hold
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
//    Chunk 3 and a 1-tile ring cover 3 * 2 + 2 = 8 cells; an off cell is at least 9 away.
// 3. Uh0, Uhu0, Uhv0 are written by k_save_dg2 at stage 0, and the face fluxes by k_faces_dg2,
//    before k_cont_dg2 reads them. A face runs when either cell beside it is on.
// Reductions still include every lane of a group that works, with a dry cell's values (a group
// that is all idle returns ahead of them: MF_IDLE_RETURN, 17.1.2). S_TILES is 1 for the batch's
// first redraw and 2 after k_tgrow_dg2.
#define MF_TILE 8u
#define MF_TILE_RING 1u
// Threads with nothing to do return before the kernel's reductions (Boann 17.1.2): they would add
// only zeros to them and write nothing. A SIMD group (Metal) or a subgroup (OpenCL) returns only
// when every thread of it is idle, so a group that goes on still holds all its threads, and its
// sums and its first thread are what they were: an idle thread beside a busy one goes on with its
// zeros as before. The vote is reached by every thread of the group (the tests ahead of it are the
// same for all). On the CPU build and an OpenCL device without subgroups a thread is its own group.
#if defined(MF_CL_SUBGROUPS)
#define MF_IDLE_RETURN(idle) if (sub_group_all((idle) ? 1 : 0) != 0) { return; }
#elif defined(MF_CPU)
#define MF_IDLE_RETURN(idle) if (idle) { return; }
#else
#define MF_IDLE_RETURN(idle) if (simd_all(idle)) { return; }
#endif
// The dry shortcuts of the face and cell kernels leave out work whose result is known (nothing passes
// between two dry cells; a dry cell that nothing reaches stays dry):
// MF_DRY_EXIT(c) is c. A build with MF_DRY_FULL defined takes the full path everywhere;
// tests/test_boann_dry_exit.py builds both and compares every result file byte for byte, so a later
// change to the full path cannot part from a shortcut unseen.
#if defined(MF_DRY_FULL)
#define MF_DRY_EXIT(c) false
#else
#define MF_DRY_EXIT(c) (c)
#endif

struct Params {
    uint nx, ny;
    uint r0, c0;
    uint wr, wc;
    uint free_mask;
    uint n_src;
    uint n_series;
    uint limiter;         // DG2: 0 = no slope limiter (default), 1 = local minmod ("limitslopes")
    uint clip_end;
    uint n_culv;          // culverts (Boann 14.1.0; 0: none), see mf_culverts_dg2. Was pad2
    float dx;
    float dt0;
    float alpha;          // CFL factor from the deck (capped at MF_DG2_CFL internally)
    float g;
    float dry;            // 1e-3 m: below this a cell carries no momentum
    float maxhflow;       // p-adaptivity (p-adaptive DG2): > 0 turns it on and is the free-surface
                          // -jump front threshold (m); 0 = off (uniform DG2). Otherwise unused here.
    float velmin;         // p-adaptivity: the Froude front threshold; <= 0 forces every wet cell p1
    float arr_depth;      // depth that counts as arrival (inittm_depth)
    float t0;
    float t_end;
    float theta;          // unused
    uint rain;            // Boann 14.8.0, was pad4 (0): 1 = series n_series is a rainfall rate (m/s)
                          // added to every valid cell's element average; 2 = the same times each
                          // cell's share n2[nx*ny + i] (rainfall losses). FV1's rule, see k_cont_dg2
    uint n_wl;            // water-level (HFIX / HVAR) edge faces, s_cell / s_series [n_src ..)
    uint n_bface;         // bridge faces (Boann 14.1.0; 0: none), see mf_bface
    uint bbase;           // their block's offset in ser_q
    uint n_zface;         // breakline crest faces (FV1's, 11.1.0; DG2 14.4.0), see mf_zfind; the
                          // structure law rows follow them (DG2 14.9.0), see mf_structure
    uint zbase;           // their block's offset in ser_q
    float visc3d;         // Boann 14.6.0: Wu eddy viscosity, C3D (0 = off; k_viscn_dg2)
    float visc2d;         // Boann 14.6.0: Wu eddy viscosity, C2D (0 = off)
    uint ndep;            // Boann 14.6.0: where the depth-varying n grids start in n2 (0 = off; FV1, DG2)
};

// Buffer layout for the DG2 scheme (its own order, 0..29; Params at 30). The three conserved
// variables and their previous-step copy are stored packed (three modal coefficients per cell):
// Uh/Uhu/Uhv and Uh0/Uhu0/Uhv0 each hold 3*cells floats. The bed z is one float per cell (piecewise
// constant). The interface fluxes fxh..fyhv are as in the FV kernels, except the normal-momentum
// flux (fxhu on x faces, fyhv on y) is folded into fs rather than stored raw in the main step (see
// k_faces_dg2 / k_cont_dg2); those buffers stay allocated and are reused by the viscosity kernels.
// fs holds the surface reconstruction's bed terms per face (Boann 12, see mf_fs), now with the
// normal-momentum flux folded in. tseed and ton are the dry-tile skip (one uint per tile). 30
// buffers plus Params fill Metal's 31-slot cap.
inline uint mf_cells(constant Params& p) { return p.nx * p.ny; }

// The FREE sides as row r's W / E edge cell and column c's N / S edge cell see them. A .bci line may
// make only part of a side FREE; then free_mask has MF_PART and ok goes on past the cells with one
// byte per row, then one per column: the bits of the sides not FREE there (fvdeck.shut_bytes).
inline uint mf_free_x(device const uchar* ok, uint r, constant Params& p) {
    return (p.free_mask & MF_PART) != 0u ? p.free_mask & ~(uint)ok[mf_cells(p) + r] : p.free_mask;
}
inline uint mf_free_y(device const uchar* ok, uint c, constant Params& p) {
    return (p.free_mask & MF_PART) != 0u ? p.free_mask & ~(uint)ok[mf_cells(p) + p.ny + c] : p.free_mask;
}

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
// (u_out >= sqrt(g hi)) takes no condition from outside, and the ghost copies the cell, as long as the
// level is no deeper than the depth a hydraulic jump would throw that flow up to (its conjugate depth,
// 2 hi u_out^2 = g hg (hg + hi)). Above it a bore runs in against the flow and the level rules. A dry
// ghost, or a ghost next to a dry cell, is at rest (the HLLC dry-bed solution then fills the cell).
// At rest with the level equal to the surface the ghost equals the cell: a lake stays at rest.
// Boann 16.1.7: water comes in no faster than the ghost's own wave speed, its speed along the edge
// counted in (FV1's rule, mf_ghost_level in kernels_fv.metal, which tells why and at what price).
// Boann 17.0.1: a level above the conjugate depth (kernels_fv.metal tells why).
inline Gh mf_ghost_level(float lev, float zi, float hi, float un, float ut, float sgn, float g) {
    Gh q;
    q.ut = ut;
    float uo = sgn * un;                      // the cell's normal velocity, + out of the domain
    float ci = sqrt(g * hi);
    q.h = fmax(lev - zi, 0.0f);
    if (hi > MF_HVEL && uo >= ci
        && (q.h <= hi || 2.0f * hi * uo * uo >= g * q.h * (q.h + hi))) {
        q.h = hi;
        q.un = un;
        return q;
    }
    if (q.h <= 0.0f || hi <= MF_HVEL) {
        q.un = 0.0f;
        return q;
    }
    float cg = sqrt(g * q.h);
    uo += 2.0f * (ci - cg);
    if (uo < 0.0f && uo * uo + ut * ut > cg * cg) {
        uo = fmax(uo, -cg);
        float tm = sqrt(fmax(cg * cg - uo * uo, 0.0f));
        q.ut = fmin(fmax(ut, -tm), tm);
    }
    q.un = sgn * uo;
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
// stores its four bed terms in fs (mf_fs), plus the normal-momentum flux; k_cont_dg2 reads them there and never a neighbour's state,
// which other threads of the same dispatch are overwriting.
struct DS { SRM s; float hL, hR; };

// fs layout: for the x faces (xf = ny (nx + 1) of them, index r (nx + 1) + c) four runs of xf:
// [0] bL, [1] bR (the average equation's bed term of the west / east cell, rule a), [2] and [3] the
// slope equation's Audusse-form term of the west / east cell, rule b; then the same four runs over
// the y faces (yf = (ny + 1) nx, index r nx + c; north = L, south = R). The bed part is 0 on a
// domain-edge or NoData face. k_faces_dg2 then adds the face's normal-momentum flux to all four, so
// what k_cont_dg2 reads there is the wall's or ghost's flux, not 0.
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
                       uint free, float g) {
    uint rr = l + 1u;
    float h0l = Uh[3u * l], h0r = Uh[3u * rr];
    float sel = mf_sx(Uh, l, h0l), ser = mf_sx(Uh, rr, h0r);
    float zl = z[l], zr = z[rr];
    DS o;
    o.hL = fmax(0.0f, h0l + MF_SQ3 * sel);
    o.hR = fmax(0.0f, h0r - MF_SQ3 * ser);
    // next to a FREE domain edge the edge cell's slope is its inward one (Boann 14.0.0, as FV1)
    float mL = (c >= 1u && ok[l - 1u] != 0) ? mf_minmod(zl - z[l - 1u], zr - zl)
             : (c == 0u && (free & MF_W) != 0u) ? fmax(zr - zl, 0.0f) : 0.0f;
    float mR = (c + 2u < nx && ok[rr + 1u] != 0) ? mf_minmod(zr - zl, z[rr + 1u] - zr)
             : (c + 2u == nx && (free & MF_E) != 0u) ? fmin(zr - zl, 0.0f) : 0.0f;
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
                       uint ny, uint free, float g) {
    uint d = u + nx;
    float h0u = Uh[3u * u], h0d = Uh[3u * d];
    float seu = mf_sy(Uh, u, h0u), sed = mf_sy(Uh, d, h0d);
    float zu = z[u], zd = z[d];
    DS o;
    o.hL = fmax(0.0f, h0u + MF_SQ3 * seu);
    o.hR = fmax(0.0f, h0d - MF_SQ3 * sed);
    float mU = (r >= 1u && ok[u - nx] != 0) ? mf_minmod(zu - z[u - nx], zd - zu)
             : (r == 0u && (free & MF_N) != 0u) ? fmax(zd - zu, 0.0f) : 0.0f;
    float mD = (r + 2u < ny && ok[d + nx] != 0) ? mf_minmod(zd - zu, z[d + nx] - zd)
             : (r + 2u == ny && (free & MF_S) != 0u) ? fmin(zd - zu, 0.0f) : 0.0f;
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
    return (ton[ty * ntx + tx] & 1u) != 0u;   // bit 0 = tile on; bit 1 = p1 (p-adaptivity)
}

// -- p-adaptive order (Boann p-adaptive DG2) --------------------------------------------------
// With p.maxhflow > 0 the DG2 run is p-adaptive: a tile is p1 (full DG2) only where k_tseed_dg2
// flagged a wave front or an active inflow / structure, and p0 (its six slope modes held at 0,
// a flat well-balanced reconstruction, exactly as a dry cell) everywhere else. p0/p1 faces need
// no new flux code: mf_srm / mf_hllc take arbitrary L/R and are well balanced at rest. The p1
// flag rides in bit 1 of the same ton tile word as the dry-tile skip, so there is no new buffer.
// When p.maxhflow <= 0 (the default) or the skip is off, every on cell is p1 = uniform DG2,
// bit for bit.
inline bool mf_p1(device const uint* st, device const uint* ton, uint gx, uint gy,
                  constant Params& p) {
    if (p.maxhflow <= 0.0f || st[S_TILES] == 0u) {
        return true;
    }
    uint tx = (gx < p.wc ? gx : p.wc - 1u) / MF_TILE;
    uint ty = (gy < p.wr ? gy : p.wr - 1u) / MF_TILE;
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    return (ton[ty * ntx + tx] & 2u) != 0u;
}
// mf_dg2_front (the p1 indicator) is defined below, after the bridge / crest ok-bit constants.

// an x-face / y-face runs when either cell beside it is on, so a face on the edge of an on tile
// is still computed and its flux is rewritten before the on cell reads it. `on` is the thread's own
// mark, mf_on of (gx, gy). The cell west or north of the thread lies in the thread's own tile and
// has that mark, unless the thread is in the tile's first column or row: only there is a second
// tile looked up (Boann 17.1.2; before, every thread looked up both cells of both its faces). The
// closing face (gx = wc, gy = wr) belongs to the window's last tile, as the cell before it does.
inline bool mf_face_x(bool on, device const uint* st, device const uint* ton, uint gx, uint gy,
                      constant Params& p) {
    if (gy >= p.wr) {
        return false;
    }
    return on || (gx % MF_TILE == 0u && gx > 0u && mf_on(st, ton, gx - 1u, gy, p));
}

inline bool mf_face_y(bool on, device const uint* st, device const uint* ton, uint gx, uint gy,
                      constant Params& p) {
    if (gx >= p.wc) {
        return false;
    }
    return on || (gy % MF_TILE == 0u && gy > 0u && mf_on(st, ton, gx, gy - 1u, p));
}

// -- culverts (DG2, Boann 14.1.0; FV1's culvert link of 10.7.0 carried to the modal state) ------
//
// The same link as kernels_fv.metal's mf_culverts, on the same inputs (culvert.kernel_pack: the
// block in ser_q at s_cell[n_src + n_wl], one s_cell entry per patch / level cell / state word,
// one float per entry at the end of src, MF_CBLK floats per culvert). k_begin_dg2 plans each
// culvert's rate once a step, at the predictor, from the element averages of U^n (a culvert end
// reads the cells' mean depth and the cell bed; the planar part of a cell sums to nothing over
// it) and holds that rate through both SSP-RK2 stages, as it holds the point sources: each stage
// adds rate * dt to the element average and the Heun blend leaves exactly rate * dt, so the link
// moves the planned volume and the two patches together keep their water to rounding.
//
// The slope coefficients. The rate is spread evenly over a receiving cell (the source is constant
// over the cell), and the Galerkin projection of a constant onto the two slope modes is zero: an
// outlet cell gets depth in its element average only, its depth slopes and all its discharge modes
// unchanged (mass only, no momentum, FV1's design candidate C2). A giving cell gives its water in
// proportion to the depth it holds at each point of the cell, so every point keeps the same share
// f = (stage depth after the draw) / (before): k_cont_dg2 multiplies the cell's two depth slopes and
// its six discharge coefficients by f. The cell's planar surface keeps its shape scaled toward the
// bed, its edge depths stay >= 0 when they were, its velocities (q / h at every point) do not change
// and the water drawn takes its momentum with it, as on FV1. At rest the plan is 0 and nothing moves.
#define MF_CBLK 24u

inline uint mf_cbase(constant Params& p) { return p.n_src + p.n_wl + 1u; }
inline uint mf_ctail(constant Params& p) {
    return mf_cells(p) + (p.n_wl != 0u ? 2u * (p.nx + p.ny) : 0u);
}

// a rating-table lookup (culvert.table_lookup): bilinear in Q^2 on sqrt-spaced axes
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

// mean level over a patch's wet cells (element averages; its lowest bed when none is wet)
inline float mf_patch_eta_dg2(device const float* z, device const float* Uh,
                              device const uint* s_cell, uint s0, uint n, float dry) {
    float es = 0.0f, ws = 0.0f, zmin = 0.0f;
    for (uint s = s0; s < s0 + n; ++s) {
        uint c = s_cell[s];
        zmin = s == s0 ? z[c] : fmin(zmin, z[c]);
        float hc = Uh[3u * c];
        if (hc > dry) {
            es += hc + z[c];
            ws += 1.0f;
        }
    }
    return ws > 0.0f ? es / ws : zmin;
}

// element-average depth summed over a patch (m; x dx^2 = its water)
inline float mf_patch_depth_dg2(device const float* Uh, device const uint* s_cell, uint s0,
                                uint n) {
    float w = 0.0f;
    for (uint s = s0; s < s0 + n; ++s) {
        w += fmax(Uh[3u * s_cell[s]], 0.0f);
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

// where a link that shares a cell keeps what it asks for (culvert.share_table; mf_culvert_share)
inline uint mf_share_off(device const float* blk, constant Params& p) {
    return (uint)(blk[p.n_culv * MF_CBLK + 1u] + 0.5f);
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

// Links that share a cell they may draw from (culvert.kernel_pack marks them: hd[15], the draw
// cap, is negative). Each is capped on its own, so together they can ask a cell for more than it
// has: water would be delivered that nothing gave. Only where they do, the draws on that cell are
// all scaled by the one factor that takes just what it has, and a link so cut gives, and reports,
// what it draws. Who shares what is worked out once (culvert.share_table): its table follows the
// links' heads and lists the entries on each shared cell, so a step costs one look at each of
// them. A source has a second word off words on: a patch entry's holds the draw asked for; a
// link's state words' hold the Q asked for, whether it was cut, the volumes asked for and cut so
// far, and room for one more. The cells have a word each after those, what they can give without
// the links (m3/s), which the kernels write before they call mf_culvert_share, and one more to
// keep a value in.
#define MF_CPASS 8u       // the most passes of mf_culvert_share

inline bool mf_culvert_shared(device const float* blk, constant Params& p) {
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * MF_CBLK + 15u] < 0.0f) {
            return true;
        }
    }
    return false;
}

// whether the last mf_culvert_share cut a link
inline bool mf_culvert_share_was_cut(device const float* cw, device const float* blk,
                                     constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * MF_CBLK + 1u] + 0.5f);
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const float* hd = blk + k * MF_CBLK;
        if (hd[15] < 0.0f && cw[(uint)(hd[13] + 0.5f) + off + 1u] != 0.0f) {
            return true;
        }
    }
    return false;
}

// whether the plans in cw ask shared cell i for more than it has (but for the rounding)
inline bool mf_culvert_share_lacks(device const float* cw, device const float* sh, uint i) {
    const uint e1 = (uint)(sh[6u + i] + 0.5f);
    float ask = 0.0f, got = 0.0f;
    for (uint e = (uint)(sh[5u + i] + 0.5f); e < e1; e += 2u) {
        if (sh[e + 1u] > 0.5f) {                       // not a point source
            const float v = cw[(uint)(sh[e] + 0.5f)];
            ask -= v < 0.0f ? v : 0.0f;
            got += v > 0.0f ? v : 0.0f;
        }
    }
    return ask * 0.999999f > fmax(cw[(uint)(sh[3] + 0.5f) + i] + got, 0.0f);
}

inline bool mf_culvert_share_short(device const float* cw, device const float* sh) {
    const uint nc = (uint)(sh[0] + 0.5f);
    for (uint i = 0u; i < nc; ++i) {
        if (mf_culvert_share_lacks(cw, sh, i)) {
            return true;
        }
    }
    return false;
}

// Holds the marked links' draws to what the shared cells have. unit: 1, a link's draw over its Q.
// What a cell gets from other links counts as its own once they are sure to deliver it: the draws
// are built up from none, each pass counting what the pass before it moved, so no cell gives
// water it has not, whichever pass is the last.
inline void mf_culvert_share(device float* cw, device const float* blk, float unit,
                             constant Params& p) {
    device const float* sh = blk + p.n_culv * MF_CBLK;
    const uint nc = (uint)(sh[0] + 0.5f), off = (uint)(sh[1] + 0.5f), room = (uint)(sh[3] + 0.5f);
    for (uint k = 0u; k < p.n_culv; ++k) {       // the plans as asked for, if they were cut
        device const float* hd = blk + k * MF_CBLK;
        const uint s_st = (uint)(hd[13] + 0.5f);
        if (hd[15] >= 0.0f || cw[s_st + off + 1u] == 0.0f) {
            continue;
        }
        for (uint w = 9u; w < 12u; w += 2u) {
            const uint s0 = (uint)(hd[w] + 0.5f), n = (uint)(hd[w + 1u] + 0.5f);
            for (uint s = s0; s < s0 + n; ++s) {
                cw[s] = cw[s + off];
            }
        }
        cw[s_st] = cw[s_st + off];
        cw[s_st + off + 1u] = 0.0f;
    }
    if (!mf_culvert_share_short(cw, sh)) {
        return;
    }
    bool more = true;
    for (uint pass = 0u; pass <= MF_CPASS && more; ++pass) {
        for (uint k = 0u; k < p.n_culv && pass != 0u; ++k) {
            if (blk[k * MF_CBLK + 15u] < 0.0f) {
                cw[(uint)(blk[k * MF_CBLK + 13u] + 0.5f) + off + 1u] = 0.0f;
            }
        }
        // the cells: pass 0 leaves them out, so that nothing is delivered yet
        for (uint i = 0u; i < nc && pass != 0u; ++i) {
            const uint e0 = (uint)(sh[5u + i] + 0.5f), e1 = (uint)(sh[6u + i] + 0.5f);
            float ask = 0.0f, got = 0.0f, f = 1.0f;
            for (uint turn = 0u; turn < 2u; ++turn) {      // adds up, then sets
                for (uint e = e0; e < e1; e += 2u) {
                    const uint s = (uint)(sh[e] + 0.5f), l = (uint)(sh[e + 1u] + 0.5f);
                    if (l == 0u) {
                        continue;                          // a point source
                    }
                    device const float* hd = blk + (l - 1u) * MF_CBLK;
                    const uint s_st = (uint)(hd[13] + 0.5f);
                    const float q = hd[15] < 0.0f ? cw[s_st + off] : 0.0f;
                    if (q == 0.0f || (s < (uint)(hd[11] + 0.5f)) != (q > 0.0f)) {
                        got += turn == 0u ? cw[s] : 0.0f;
                    } else if (turn == 0u) {
                        ask -= cw[s + off];
                    } else if (f < 1.0f) {
                        cw[s] = cw[s + off] * f;
                        cw[s_st + off + 1u] = 1.0f;
                    } else {
                        cw[s] = cw[s + off];
                    }
                }
                if (turn == 0u) {
                    const float has = fmax(cw[room + i] + got, 0.0f);
                    f = ask > has ? has / ask : 1.0f;
                }
            }
        }
        // the links: what each one draws in all is what it delivers
        more = pass == 0u;
        for (uint k = 0u; k < p.n_culv; ++k) {
            device const float* hd = blk + k * MF_CBLK;
            const uint s_st = (uint)(hd[13] + 0.5f);
            if (hd[15] >= 0.0f || cw[s_st + off] == 0.0f) {
                continue;
            }
            const bool fw = cw[s_st + off] > 0.0f;
            const uint g0 = (uint)(hd[fw ? 9 : 11] + 0.5f), gn = (uint)(hd[fw ? 10 : 12] + 0.5f);
            const uint r0 = (uint)(hd[fw ? 11 : 9] + 0.5f), rn = (uint)(hd[fw ? 12 : 10] + 0.5f);
            float give = pass == 0u ? 0.0f : cw[r0 + off];
            cw[s_st] = cw[s_st + off];
            if (cw[s_st + off + 1u] != 0.0f) {
                float v = 0.0f;
                for (uint s = g0; s < g0 + gn; ++s) {
                    v -= cw[s];
                }
                cw[s_st] = (fw ? v : 0.0f - v) / unit;
                give = v / (float)rn;
            }
            more = more || give > cw[r0];
            for (uint s = r0; s < r0 + rn; ++s) {
                cw[s] = give;
            }
        }
    }
}

// what marked link k moved this step of dt, and what it asked for, once it is settled
inline void mf_culvert_share_book(device float* cw, device const float* blk, uint k, float dt,
                                  constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * MF_CBLK + 1u] + 0.5f);
    const uint s_st = (uint)(blk[k * MF_CBLK + 13u] + 0.5f);
    const float q = fabs(cw[s_st]), ask = fabs(cw[s_st + off]);
    cw[s_st + 3u] = fmax(cw[s_st + 3u], q);
    if (ask > 0.0f) {
        cw[s_st + off + 2u] += ask * dt;
        cw[s_st + off + 3u] += (ask - q) * dt;
    }
}

// how many cells links share (0: none do), for the CPU drivers
inline uint mf_share_cells(device const uint* s_cell, device const float* ser_q,
                           constant Params& p) {
    if (p.n_culv == 0u) {
        return 0u;
    }
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    return mf_culvert_shared(blk, p) ? (uint)(blk[p.n_culv * MF_CBLK] + 0.5f) : 0u;
}

// for a kernel that books its links before the faces are known: what a shared cell gets from its
// point sources is kept, before the links' plans are added to it (cells that have any come first)
inline void mf_culvert_share_keep(device const float* src, device float* cw,
                                  device const uint* s_cell, device const float* blk,
                                  constant Params& p) {
    device const float* sh = blk + p.n_culv * MF_CBLK;
    const uint np = (uint)(sh[4] + 0.5f), kept = (uint)(sh[3] + 0.5f) + (uint)(sh[0] + 0.5f);
    for (uint i = 0u; i < np; ++i) {
        cw[kept + i] = src[s_cell[(uint)(sh[(uint)(sh[5u + i] + 0.5f)] + 0.5f)]];
    }
}

// settles the draws (mf_culvert_share) that src already holds, and puts src right
inline void mf_culvert_settle(device float* src, device float* cw, device const uint* s_cell,
                              device const float* blk, constant Params& p) {
    device const float* sh = blk + p.n_culv * MF_CBLK;
    const uint nc = (uint)(sh[0] + 0.5f), off = (uint)(sh[1] + 0.5f), room = (uint)(sh[3] + 0.5f);
    for (uint turn = 0u; turn < 2u; ++turn) {              // what the links deliver: out, then in
        for (uint k = 0u; k < p.n_culv; ++k) {
            device const float* hd = blk + k * MF_CBLK;
            if (hd[15] >= 0.0f) {
                continue;
            }
            const uint w = cw[(uint)(hd[13] + 0.5f) + off] > 0.0f ? 11u : 9u;
            const uint r0 = (uint)(hd[w] + 0.5f), rn = (uint)(hd[w + 1u] + 0.5f);
            for (uint s = r0; s < r0 + rn; ++s) {
                src[s_cell[s]] += turn == 0u ? -cw[s] : cw[s];
            }
        }
        if (turn == 0u) {
            mf_culvert_share(cw, blk, 1.0f, p);
        }
    }
    for (uint i = 0u; i < nc; ++i) {                       // the shared cells: summed again
        const uint e0 = (uint)(sh[5u + i] + 0.5f), e1 = (uint)(sh[6u + i] + 0.5f);
        float r = cw[room + nc + i];
        for (uint e = e0; e < e1; e += 2u) {
            if (sh[e + 1u] > 0.5f) {                       // the point sources are in r already
                r += cw[(uint)(sh[e] + 0.5f)];
            }
        }
        src[s_cell[(uint)(sh[e0] + 0.5f)]] = r;
    }
}

// the culverts' planned rates for this step (k_culv_plan_dg2 at the predictor, after the point
// sources), FV1's rules on the element averages: HDS-5 table, equalisation cap m, relaxation over
// tau, at most kcap of the giving patch's water, blockage (10.12.0), pumps (Boann 14.9.0: FV1's
// mf_pump, byte for byte, on the patches' element-average levels; planned and held like a
// culvert's rate). Returns their sum (zero but for rounding), which the step books as inflow.
inline float mf_culverts_dg2(device const float* z, device const float* Uh, device float* src,
                             device const uint* s_cell, device const float* ser_q, float dt,
                             constant Params& p) {
    uint cb = mf_cbase(p);
    uint ct = mf_ctail(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + ct - cb;          // cw[s]: the float of culvert entry s
    float a = p.dx * p.dx;
    float net = 0.0f;
    uint off = 0u;                     // where what the links ask for is kept, if any share a cell
    if (mf_culvert_shared(blk, p)) {   // booked as asked for; mf_culvert_settle holds them
        mf_culvert_share_keep(src, cw, s_cell, blk, p);
        off = mf_share_off(blk, p);
    }
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const float* hd = blk + k * MF_CBLK;
        uint nh = (uint)(hd[5] + 0.5f), nt = (uint)(hd[6] + 0.5f);
        uint s_in = (uint)(hd[9] + 0.5f), n_in = (uint)(hd[10] + 0.5f);
        uint s_out = (uint)(hd[11] + 0.5f), n_out = (uint)(hd[12] + 0.5f);
        uint s_st = (uint)(hd[13] + 0.5f);
        uint l_in = (uint)(hd[17] + 0.5f), m_in = (uint)(hd[18] + 0.5f);
        uint l_out = (uint)(hd[19] + 0.5f), m_out = (uint)(hd[20] + 0.5f);
        float e_in = mf_patch_eta_dg2(z, Uh, s_cell, l_in, m_in, p.dry);
        float e_out = mf_patch_eta_dg2(z, Uh, s_cell, l_out, m_out, p.dry);
        float d_in = mf_patch_depth_dg2(Uh, s_cell, s_in, n_in);
        float d_out = mf_patch_depth_dg2(Uh, s_cell, s_out, n_out);
        float de = e_in - e_out;
        // blockage scenario: sticky once the inlet headwater reaches the trigger
        if (cw[s_st + 6u] == 0.0f && e_in - hd[0] >= hd[23]) {
            cw[s_st + 6u] = 1.0f;
        }
        bool bl = cw[s_st + 6u] != 0.0f;
        float q = 0.0f;
        if (hd[16] < 0.0f) {       // a pump on the link: state word 6 is its run flag
            q = mf_pump(blk + (uint)(hd[7] + 0.5f), nt, e_in, e_out, hd[2], hd[3], cw + s_st);
        } else if (de > 0.0f) {
            q = mf_ctab(blk + (uint)(hd[bl ? 21 : 7] + 0.5f), e_in - hd[0], de, hd[2], hd[3], nh,
                        nt);
        } else if (de < 0.0f) {
            q = -mf_ctab(blk + (uint)(hd[bl ? 22 : 8] + 0.5f), e_out - hd[1], -de, hd[2], hd[4],
                         nh, nt);
        }
        float ain = (float)n_in * a, aout = (float)n_out * a;
        float m = hd[16];
        float qeq = m > 0.0f ? m * fabs(de) * (ain * aout / (ain + aout)) / dt : 3.0e38f;
        if (fabs(q) > qeq) {
            q = q > 0.0f ? qeq : -qeq;
        }
        float tau = hd[14];
        if (tau > 0.0f) {
            float qp = hd[15] < 0.0f ? cw[s_st + mf_share_off(blk, p)] : cw[s_st];
            q = qp + (q - qp) * fmin(1.0f, dt / tau);
            if (fabs(q) > qeq) {
                q = q > 0.0f ? qeq : -qeq;
            }
        }
        float dsrc = q > 0.0f ? d_in : d_out;
        if (fabs(q) * dt > fabs(hd[15]) * dsrc * a) {
            q = (q > 0.0f ? 1.0f : -1.0f) * fabs(hd[15]) * dsrc * a / dt;
        }
        cw[s_st] = q;
        cw[s_st + 1u] = e_in;
        cw[s_st + 2u] = e_out;
        if (hd[15] >= 0.0f) {
            cw[s_st + 3u] = fmax(cw[s_st + 3u], fabs(q));
        }
        cw[s_st + 4u] = fmax(cw[s_st + 4u], e_in);
        cw[s_st + 5u] = fmax(cw[s_st + 5u], e_out);
        float aq = fabs(q);
        uint g0 = q > 0.0f ? s_in : s_out, gn = q > 0.0f ? n_in : n_out;
        uint r0 = q > 0.0f ? s_out : s_in, rn = q > 0.0f ? n_out : n_in;
        for (uint s = g0; s < g0 + gn; ++s) {
            uint c = s_cell[s];
            float r = (aq > 0.0f && dsrc > 0.0f) ? aq * (fmax(Uh[3u * c], 0.0f) / dsrc) : 0.0f;
            cw[s] = -r;
            cw[s + off] = -r;
            src[c] -= r;
            net -= r;
        }
        float give = aq / (float)rn;
        for (uint s = r0; s < r0 + rn; ++s) {
            cw[s] = give;
            cw[s + off] = give;
            src[s_cell[s]] += give;
            net += give;
        }
        if (off != 0u) {
            cw[s_st + off] = q;
            cw[s_st + off + 1u] = 0.0f;
        }
    }
    return net;
}

// -- breaklines (DG2, Boann 14.4.0; FV1's crest-face rules of 11.1.0 carried to the modal state) --
//
// The same crest file, block and rules as kernels_fv.metal (breakline.kernel_pack at Params.zbase,
// ok bit 32 / 64 on the face's west / north cell). mf_zfind, mf_crest and mf_crest_cap are
// byte-for-byte copies of FV1's (test_metalflood guards it). A crest face standing above both
// cells' beds is reconstructed on the crest (Audusse 2004, mf_crest) from the two ELEMENT-AVERAGE
// depths, not from the modal edge depths: a crest is a step, not a resolved slope, so the surface
// reconstruction (mf_srm) and the cells' slopes do not apply across it. k_faces_dg2 takes the HLLC
// flux with the crest face depths and the element-average velocities, then FV1's broad-crest cap
// (mf_crest_cap). The crest's Audusse bed terms replace the srm bed terms for BOTH the
// element-average equation and the slope equation (fs runs [0]-[3]), so the slope equation sees
// the same step as the average one. A lake below the crest meets a wall; a lake above it stays at
// rest. A face is a crest only where breakline.kernel_pack put a crest above both beds.
#define MF_OK_CX 32u
#define MF_OK_CY 64u
#define MF_OK_BREACH 128u   // p-adaptivity: a terrain-breach cell (engine marks it); always on + p1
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

// the crest's free-overflow cap (Boann 11.1.0): a face on a crest above both cells passes at
// most critical flow over a broad crest; FV1's mf_crest_cap, byte for byte.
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


// -- bridges (DG2, Boann 14.1.0; FV1's bridge rules of 10.11.0 / 11.0.0 carried to the modal state) --
//
// The same bridge file, block and rules as kernels_fv.metal (bridge.kernel_pack at Params.bbase,
// ok bit 8 / 16 on the face's west / north cell). k_faces_dg2 runs FV1's cap (mf_bridge_cap, a
// byte-for-byte copy) on an interior bridge face's HLLC flux, with the two cells' element-average
// levels (the upstream energy level adds the upstream cell's velocity head), the reconstruction's
// face depths and the edge velocities. A capped face carries the capped mass flux and FV1's
// momentum split; the hydrostatic push each side keeps at a capped face (the deck takes the rest)
// is added to that side's bed terms for BOTH the element-average equation and the slope equation
// (fs runs [0]-[3]), so the slope equation sees the same face momentum as the average one, as it
// does at every other face. k_cont_dg2 puts the pier drag Cd beta' |u| hu / (4 dx) on the face's
// two cells exactly as FV1 (an implicit loss, solved exactly), on every discharge mode of the
// stage state (the average and both slopes keep their ratio, as the friction does).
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

// -- weirs, roads and gates (DG2, Boann 14.9.0; FV1's structure faces of 13.4.0 carried to the
// modal state) ------------------------------------------------------------------------------------
//
// The same structure file, crest block and law rows as kernels_fv.metal (structure.crest_pack at
// Params.zbase: a crest entry whose word 3 is 1 + its law row, ok bit 32 / 64 on the face's west /
// north cell; a gate's opening is a series). MF_SBLK to the end of mf_structure is a byte-for-byte
// copy of FV1's (test_boann_structure guards it). As a DG2 crest face, a structure face is a step,
// not a resolved slope: k_faces_dg2 reconstructs it on its crest / sill from the two ELEMENT-AVERAGE
// depths and velocities (the law's read cells one further out also by their element averages),
// the law's flux replaces the HLLC flux, and each side's kept hydrostatic push (the BF bed terms)
// enters BOTH the element-average and the slope equation's bed terms, as the crest's and the
// bridge cap's do. At rest the law passes nothing and the push is 1/2 g h0^2 on each side, so a
// still pool behind (or over) a weir stays still. A closed gate is a wall.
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
kernel void k_stage_p_dg2(MF_ARGS_DG2) { st[S_STAGE] = 0u; }
kernel void k_stage_c_dg2(MF_ARGS_DG2) { st[S_STAGE] = 1u; }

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
                float he = Uh[3u * e];
                dt = mf_src_dt(dt, src[e], he, fmax(fabs(mf_vel(Uhu[3u * e], he)), fabs(mf_vel(Uhv[3u * e], he))),
                               cfl, p.dx, p.g);
            }
        }
        if (p.clip_end != 0u && dt >= rem) {
            dt = rem;
        }
        sf[S_DT] = dt;
        sf[S_QIN] = qin;
        sf[S_VIN] += qin * dt;
        // rainfall (Boann 14.8.0, FV1's rule): one rate (m/s) over the whole grid, sampled at the
        // step start and held through both stages, like the point sources; booked once a step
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

// One thread, once a step after the predictor's k_begin_dg2: the culverts and pumps are planned from
// U^n and held through both stages (see mf_culverts_dg2). In a kernel of its own, as FV1's and FV2's
// are: with this in k_begin_dg2 an OpenCL driver (PoCL 7.2) ran that kernel's sums twice, on decks
// with no culvert too, and rain and inflows were booked double.
kernel void k_culv_plan_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (gid.x != 0u || gid.y != 0u || p.n_culv == 0u || dt <= 0.0f) {
        return;
    }
    sf[S_VIN] += mf_culverts_dg2(z, Uh, src, s_cell, ser_q, dt, p) * dt;
}

// every cell of the window: at the predictor (stage 0) save U^n (all three modal coefficients of
// each variable) for the RK2 blend, before k_cont_dg2 overwrites the state. A no-op at the corrector,
// so a step calls it at the predictor only (Boann 17.1.2); the stage test stays as a guard.
kernel void k_save_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    // The three tests are read into locals first (Boann 17.0.9). With the tile test inside the
    // `if`, PoCL 7.2 (the CPU OpenCL device of CI) built a kernel that saved nothing where the
    // window's first tile was off: the corrector then blended against a stale U^n and the water
    // went, with no clip booked. Intel's CPU OpenCL, the C++ build and Metal read either form the
    // same way.
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    const uint stage = st[S_STAGE];
    const float dt = sf[S_DT];
    if (dt <= 0.0f || stage != 0u || !on) {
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
    if (sf[S_DT] <= 0.0f || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * nx + c;
    if (ok[i] == 0) { return; }
    if (p.maxhflow > 0.0f && !mf_p1(st, ton, gid.x, gid.y, p)) {
        // p-adaptive p0 cell: hold the six slope modes at 0 (a flat, well-balanced reconstruction,
        // as for a dry cell). This runs ahead of the limiter gate so a tile that just dropped from
        // p1 to p0 is flattened before the face sweep reads its edge depths. When p.maxhflow <= 0
        // (not p-adaptive) this branch is never taken and the kernel behaves exactly as before.
        Uh[3u * i + 1u] = 0.0f; Uh[3u * i + 2u] = 0.0f;
        Uhu[3u * i + 1u] = 0.0f; Uhu[3u * i + 2u] = 0.0f;
        Uhv[3u * i + 1u] = 0.0f; Uhv[3u * i + 2u] = 0.0f;
        return;
    }
    if (p.limiter == 0u) { return; }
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

// FREE-edge outflow floor: the Manning normal-depth velocity of the edge cell's depth, on the
// smaller of the water-surface fall and the bed fall to the edge cell from the cell one step
// inward, so a flooded basin that decelerates into a FREE boundary still drains instead of
// ponding. 0 when either does not fall outward, and at an established outflow the cell's own
// velocity already exceeds it, so the transmissive outflow is only ever raised, never cut.
// Boann 14.0.0: the bed fall caps it. On the surface fall alone the floor fed itself: it drained
// the edge cell, which steepened the surface into it, which raised the floor, until the edge cell
// held a few cm moving at 20 m/s and the momentum it carried out backed the river up behind it
// (a 200 m channel at normal depth 1.42 m stood at 2.6 m at 2 m cells, 4.6 m at 1 m).
// Boann 17.0.5: mf_edge_face and mf_dg2_free_edge hold it at the wave speed sqrt(g h), as FV2's does since 16.1.9. Faster
// water needs no help to leave, and lifted to the normal-depth speed while it still speeds up (a dam
// break that reaches the edge of a steep or smooth slope) it carried out more momentum than came in,
// until the edge cell stood still and a false spike stood behind it.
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
        un = mf_free_un(un, fmin(und, sqrt(g * hi)), sgn);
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

// -- depth-varying Manning n (Boann 14.6.0, roughness.py; Params.ndep > 0) ----------------------
// Five grids follow in n2 from n2[ndep]: y1, n1, y2, n2 (the curve: n1 at depth y1 or less, n2 at y2 or
// more, straight between) and the ice underside n (0: no cover); y1 < 0: the cell has no curve and
// keeps the n the host wrote. k_ndep_* writes each curve cell's n^2 at its depth at the step's start,
// under a cover the Belokon-Sabaneev composite of the curve's n and the ice's, times 2^(2/3) for the
// hydraulic radius h / 2 (ice.py). One step's lag: friction inside the step uses the step-start depth.
// The kernels declare n2 read-only; this kernel alone writes it (its own cell, before any reader).
inline float mf_ndep_n(device const float* g, uint i, uint cells, float hh) {
    float y1 = g[i], n1 = g[cells + i], y2 = g[2u * cells + i], nn = g[3u * cells + i];
    float ni = g[4u * cells + i];
    float f = fmin(fmax((hh - y1) / (y2 - y1), 0.0f), 1.0f);
    float n = n1 + (nn - n1) * f;
    if (ni > 0.0f) {
        n = 1.5874011f * pow(0.5f * (pow(n, 1.5f) + pow(ni, 1.5f)), 2.0f / 3.0f);
    }
    return n;
}

kernel void k_ndep_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    if (p.ndep == 0u || sf[S_DT] <= 0.0f || st[S_STAGE] != 0u || gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint i = (p.r0 + gid.y) * p.nx + p.c0 + gid.x;
    device const float* g = n2 + p.ndep;
    if (g[i] < 0.0f) {
        return;
    }
    float n = mf_ndep_n(g, i, p.nx * p.ny, Uh[3u * i]);
    ((device float*)n2)[i] = n * n;
}

// a FREE domain-edge face that no water level drives (Boann 14.0.0; FV1's rule, mf_edge_face in
// kernels_fv.metal, on DG2's modal edge state). The ground and the water go on past the edge: a
// ghost one cell out stands on a bed that keeps the fall from the inward cell to the edge cell (none
// where it rises), its surface falling by that much or by the surface's own fall into the edge cell,
// whichever is more, with the edge cell's velocity (outward part raised to the floor, an inward part
// cut to 0). The face is solved like an interior face: the surface reconstruction (mf_srm) of the
// edge cell's modal edge depth against the ghost, its bed terms stored in fs for k_cont_dg2 as an
// interior face's are, so in uniform flow the edge passes what an interior face does (a river once
// backed up about 5 % over the last cells, and a pool against an edge whose ground falls away
// stayed put). h0 / he: the edge cell's average and modal edge depth; un, ut its velocity at the
// edge; etain, zin the inward cell's surface and bed; sgn the outward sign. A face that would draw
// water in is a wall (no bed term; the caller still adds the wall's flux to fs).
inline F3 mf_dg2_free_edge(device float* fs, uint base, uint n, uint f, bool has_in, float etain,
                           float zin, float zi, float h0, float he, float un, float ut, float n2i,
                           float sgn, float dx, float g, thread float* qout) {
    float und = has_in ? mf_free_und(zi + h0, etain, h0, n2i, dx, zi, zin) : 0.0f;
    un = mf_free_un(un, fmin(und, sqrt(g * h0)), sgn);
    float dzo = has_in ? fmin(zi - zin, 0.0f) : 0.0f;
    float deo = has_in ? fmin(zi + h0 - etain, 0.0f) : 0.0f;
    float zg = zi + dzo;
    float hg = fmax(he + fmin(deo - dzo, 0.0f), 0.0f);
    float mg = sgn * dzo;
    float fq = mf_froude(un, ut, he, un, ut, hg, g);
    DS q;
    if (sgn > 0.0f) {
        q.hL = he; q.hR = hg; q.s = mf_srm(zi, he, zg, hg, mg, mg, fq, g);
    } else {
        q.hL = hg; q.hR = he; q.s = mf_srm(zg, hg, zi, he, mg, mg, fq, g);
    }
    F3 fl = mf_hllc(q.s.sL, un, ut, q.s.sR, un, ut, g);
    float qo = sgn > 0.0f ? fl.h : -fl.h;
    if (qo >= 0.0f) {
        mf_fs(fs, base, n, f, q, g);
        *qout += qo;
        return fl;
    }
    return sgn > 0.0f ? mf_hllc(he, un, ut, he, -un, ut, g) : mf_hllc(he, -un, ut, he, un, ut, g);
}

// every face of the window: HLLC flux of the DG2 modal edge states at the surface reconstruction's
// face depths. Same face ownership and domain-edge ghosting as kernels_fv2.metal; each side's edge
// value is w0 +/- sqrt(3) w1 (the modal value at the shared edge). The mass and tangential-momentum
// fluxes are stored raw (fxh/fxhv, fyh/fyhu); the normal-momentum flux is folded into the four fs
// bed-term runs of its face so k_cont_dg2 reads bed + flux from fs directly (see fs layout above).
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
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    bool xon = mf_face_x(on, st, ton, gid.x, gid.y, p);
    bool yon = mf_face_y(on, st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!xon && !yon)

    if (xon) {                        // x-face at (row r, face column c), 0..nx
        uint f = r * (nx + 1u) + c;
        uint fm = mf_free_x(ok, r, p);       // this row's FREE sides
        uint xfn = mf_fs_x(p);
        mf_fs_zero(fs, 0u, xfn, f);
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (c > 0u && c < nx) {       // interior face between l (+x edge) and rr (-x edge)
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            // between two dry cells nothing passes and the bed terms are 0 (Boann 17.1.2, as FV1):
            // mf_fs_zero above and the zero flux are all the face needs. A crest, structure or
            // bridge face still runs in full
            if (ok[l] != 0 && ok[rr] != 0 &&
                !MF_DRY_EXIT(Uh[3u * l] <= 0.0f && Uh[3u * rr] <= 0.0f && (ok[l] & (MF_OK_CX | MF_OK_BX)) == 0u)) {
                float h0l = Uh[3u * l], h0r = Uh[3u * rr];
                float sel = mf_sx(Uh, l, h0l), ser = mf_sx(Uh, rr, h0r);
                float zl = z[l], zr = z[rr];
                // a breakline crest above both beds: a step, not a resolved slope (mf_zfind)
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[l], f, 0u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zl, zr);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                float hLs, hRs, uL, vL, uR, vR;
                if (sface) {
                    // a weir, road or gate face: on its crest / sill from the element averages,
                    // the law's flux (mf_structure); both equations take its bed terms
                    float zs = fmax(zc, fmax(zl, zr));
                    SRM sc = mf_crest(zl, h0l, zr, h0r, zs, g);
                    hLs = sc.sL; hRs = sc.sR;
                    uL = mf_vel(Uhu[3u * l], h0l);  vL = mf_vel(Uhv[3u * l], h0l);
                    uR = mf_vel(Uhu[3u * rr], h0r); vR = mf_vel(Uhv[3u * rr], h0r);
                    uint l2 = (c >= 2u && ok[l - 1u] != 0) ? l - 1u : l;
                    uint r2 = (c + 1u < nx && ok[rr + 1u] != 0) ? rr + 1u : rr;
                    float h2l = Uh[3u * l2], h2r = Uh[3u * r2];
                    BF sw = mf_structure(ser_q, zo, zs, sc.sL, sc.sR, sc.bL, sc.bR, h0l, h0r, vL,
                                         vR, z[l2] + h2l, z[r2] + h2r, mf_vel(Uhu[3u * l2], h2l),
                                         mf_vel(Uhu[3u * r2], h2r), mf_vel(Uhv[3u * l2], h2l),
                                         mf_vel(Uhv[3u * r2], h2r), h2l, h2r, g, p.t0 + sf[S_T],
                                         ser_off, ser_t, p);
                    fl.h = sw.h; fl.mn = sw.mn; fl.mt = sw.mt;
                    fs[f] = sw.bL;          fs[xfn + f] = sw.bR;
                    fs[2u * xfn + f] = sw.bL; fs[3u * xfn + f] = sw.bR;
                } else if (crest) {
                    // reconstruct on the crest (Audusse) from the element averages, with the
                    // element-average velocities; both equations take the step's bed terms
                    SRM sc = mf_crest(zl, h0l, zr, h0r, zc, g);
                    hLs = sc.sL; hRs = sc.sR;
                    uL = mf_vel(Uhu[3u * l], h0l);  vL = mf_vel(Uhv[3u * l], h0l);
                    uR = mf_vel(Uhu[3u * rr], h0r); vR = mf_vel(Uhv[3u * rr], h0r);
                    fl = mf_hllc(hLs, uL, vL, hRs, uR, vR, g);
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zl + h0l, zr + h0r, zc, ser_q[zo + 3u]);
                    float pu = mf_crest_push(q0, fl.h, zl + h0l, zr + h0r, zc, ser_q[zo + 3u], g);
                    if (fl.h > 0.0f) { sc.bL += pu; pL = pu; } else { sc.bR += pu; pR = pu; }
                    fs[f] = sc.bL;          fs[xfn + f] = sc.bR;
                    fs[2u * xfn + f] = sc.bL; fs[3u * xfn + f] = sc.bR;
                } else {
                    // face depths from the surface reconstruction of the two modal edge depths
                    DS q = mf_dg2_srm_x(z, Uh, Uhu, Uhv, ok, l, c - 1u, nx, fm, g);
                    mf_fs(fs, 0u, xfn, f, q, g);
                    hLs = q.s.sL;
                    hRs = q.s.sR;
                    uL = mf_pvel(Uhu[3u * l], h0l, mf_sx(Uhu, l, h0l), sel,  MF_SQ3);
                    vL = mf_pvel(Uhv[3u * l], h0l, mf_sx(Uhv, l, h0l), sel,  MF_SQ3);
                    uR = mf_pvel(Uhu[3u * rr], h0r, mf_sx(Uhu, rr, h0r), ser, -MF_SQ3);
                    vR = mf_pvel(Uhv[3u * rr], h0r, mf_sx(Uhv, rr, h0r), ser, -MF_SQ3);
                    fl = mf_hllc(hLs, uL, vL, hRs, uR, vR, g);
                }
                if (p.n_bface != 0u && (ok[l] & MF_OK_BX) != 0u) {
                    uint bo = mf_bface(ser_q, f, 0u, p);
                    if (bo != MF_NOFACE) {
                        // FV1's cap; called with zero bed terms, it returns the push each side
                        // adds at a capped face, which both equations' bed terms take
                        BF bf = mf_bridge_cap(ser_q, bo, zl + h0l, zr + h0r,
                                              crest ? zc : fmax(zl, zr), hLs,
                                              hRs, vL, vR, g, fl, 0.0f, 0.0f, h0l, h0r, uL, uR);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt;
                        fs[f] += bf.bL;
                        fs[xfn + f] += bf.bR;
                        fs[2u * xfn + f] += bf.bL;
                        fs[3u * xfn + f] += bf.bR;
                    }
                }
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
                bool fr = (fm & (west ? MF_W : MF_E)) != 0u;
                if (fr && !(lev > MF_WL_CUT) && hi > MF_HVEL) {
                    float fac = west ? -MF_SQ3 : MF_SQ3;
                    float se = mf_sx(Uh, ii, hi);
                    fl = mf_dg2_free_edge(fs, 0u, xfn, f, nx > 1u && ok[jn] != 0,
                                          z[jn] + Uh[3u * jn], z[jn], z[ii], hi,
                                          fmax(0.0f, hi + fac * se),
                                          mf_pvel(Uhu[3u * ii], hi, mf_sx(Uhu, ii, hi), se, fac),
                                          mf_pvel(Uhv[3u * ii], hi, mf_sx(Uhv, ii, hi), se, fac),
                                          n2[ii], west ? -1.0f : 1.0f, p.dx, g, &outflow);
                } else {
                    fl = mf_edge_face(lev, fr, nx > 1u, z[jn] + Uh[3u * jn], z[jn], z[ii], hi,
                                      mf_vel(Uhu[3u * ii], hi), mf_vel(Uhv[3u * ii], hi), n2[ii],
                                      west ? -1.0f : 1.0f, p.dx, g, &outflow, &wlin);
                }
            }
        }
        fxh[f] = fl.h;
        // Fold the x normal-momentum flux (was fxhu[f]) into the face's four bed-term runs, so
        // k_cont_dg2 reads bed+flux straight from fs and fxhu no longer round-trips through memory.
        // IEEE add is commutative, so `bed + fl.mn` here equals k_cont's old `fl.mn + bed` bit for
        // bit. fxhu stays allocated and is still written fresh by the viscosity kernels when they run.
        fs[f]            += fl.mn;
        fs[xfn + f]      += fl.mn;
        fs[2u * xfn + f] += fl.mn;
        fs[3u * xfn + f] += fl.mn;
        fxhv[f] = fl.mt;
    }

    if (yon) {                        // y-face at (face row r, col c), 0..ny. Normal = y (south +).
        uint f = r * nx + c;
        uint fm = mf_free_y(ok, c, p);       // this column's FREE sides
        uint yb = 4u * mf_fs_x(p), yfn = mf_fs_y(p);
        mf_fs_zero(fs, yb, yfn, f);
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (r > 0u && r < ny) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0 &&
                !MF_DRY_EXIT(Uh[3u * u] <= 0.0f && Uh[3u * d] <= 0.0f && (ok[u] & (MF_OK_CY | MF_OK_BY)) == 0u)) {
                float h0u = Uh[3u * u], h0d = Uh[3u * d];
                float seu = mf_sy(Uh, u, h0u), sed = mf_sy(Uh, d, h0d);
                float zu = z[u], zd = z[d];
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[u], f, 1u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zu, zd);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                float hUs, hDs, nU, tU, nD, tD;
                if (sface) {
                    // a weir, road or gate face (mf_structure), as on the x faces
                    float zs = fmax(zc, fmax(zu, zd));
                    SRM sc = mf_crest(zu, h0u, zd, h0d, zs, g);
                    hUs = sc.sL; hDs = sc.sR;
                    nU = mf_vel(Uhv[3u * u], h0u); tU = mf_vel(Uhu[3u * u], h0u);
                    nD = mf_vel(Uhv[3u * d], h0d); tD = mf_vel(Uhu[3u * d], h0d);
                    uint u2 = (r >= 2u && ok[u - nx] != 0) ? u - nx : u;
                    uint d2 = (r + 1u < ny && ok[d + nx] != 0) ? d + nx : d;
                    float h2u = Uh[3u * u2], h2d = Uh[3u * d2];
                    BF sw = mf_structure(ser_q, zo, zs, sc.sL, sc.sR, sc.bL, sc.bR, h0u, h0d, tU,
                                         tD, z[u2] + h2u, z[d2] + h2d, mf_vel(Uhv[3u * u2], h2u),
                                         mf_vel(Uhv[3u * d2], h2d), mf_vel(Uhu[3u * u2], h2u),
                                         mf_vel(Uhu[3u * d2], h2d), h2u, h2d, g, p.t0 + sf[S_T],
                                         ser_off, ser_t, p);
                    fl.h = sw.h; fl.mn = sw.mn; fl.mt = sw.mt;
                    fs[yb + f] = sw.bL;          fs[yb + yfn + f] = sw.bR;
                    fs[yb + 2u * yfn + f] = sw.bL; fs[yb + 3u * yfn + f] = sw.bR;
                } else if (crest) {
                    // reconstruct on the crest (a step) from the element averages and velocities
                    SRM sc = mf_crest(zu, h0u, zd, h0d, zc, g);
                    hUs = sc.sL; hDs = sc.sR;
                    nU = mf_vel(Uhv[3u * u], h0u); tU = mf_vel(Uhu[3u * u], h0u);
                    nD = mf_vel(Uhv[3u * d], h0d); tD = mf_vel(Uhu[3u * d], h0d);
                    fl = mf_hllc(hUs, nU, tU, hDs, nD, tD, g);
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zu + h0u, zd + h0d, zc, ser_q[zo + 3u]);
                    float pu = mf_crest_push(q0, fl.h, zu + h0u, zd + h0d, zc, ser_q[zo + 3u], g);
                    if (fl.h > 0.0f) { sc.bL += pu; pL = pu; } else { sc.bR += pu; pR = pu; }
                    fs[yb + f] = sc.bL;          fs[yb + yfn + f] = sc.bR;
                    fs[yb + 2u * yfn + f] = sc.bL; fs[yb + 3u * yfn + f] = sc.bR;
                } else {
                    DS q = mf_dg2_srm_y(z, Uh, Uhu, Uhv, ok, u, r - 1u, nx, ny, fm, g);
                    mf_fs(fs, yb, yfn, f, q, g);
                    hUs = q.s.sL;
                    hDs = q.s.sR;
                    nU = mf_pvel(Uhv[3u * u], h0u, mf_sy(Uhv, u, h0u), seu,  MF_SQ3);
                    tU = mf_pvel(Uhu[3u * u], h0u, mf_sy(Uhu, u, h0u), seu,  MF_SQ3);
                    nD = mf_pvel(Uhv[3u * d], h0d, mf_sy(Uhv, d, h0d), sed, -MF_SQ3);
                    tD = mf_pvel(Uhu[3u * d], h0d, mf_sy(Uhu, d, h0d), sed, -MF_SQ3);
                    fl = mf_hllc(hUs, nU, tU, hDs, nD, tD, g);
                }
                if (p.n_bface != 0u && (ok[u] & MF_OK_BY) != 0u) {
                    uint bo = mf_bface(ser_q, f, 1u, p);
                    if (bo != MF_NOFACE) {
                        BF bf = mf_bridge_cap(ser_q, bo, zu + h0u, zd + h0d,
                                              crest ? zc : fmax(zu, zd), hUs,
                                              hDs, tU, tD, g, fl, 0.0f, 0.0f, h0u, h0d, nU, nD);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt;
                        fs[yb + f] += bf.bL;
                        fs[yb + yfn + f] += bf.bR;
                        fs[yb + 2u * yfn + f] += bf.bL;
                        fs[yb + 3u * yfn + f] += bf.bR;
                    }
                }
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
                bool fr = (fm & (north ? MF_N : MF_S)) != 0u;
                if (fr && !(lev > MF_WL_CUT) && hi > MF_HVEL) {
                    float fac = north ? -MF_SQ3 : MF_SQ3;
                    float se = mf_sy(Uh, ii, hi);
                    fl = mf_dg2_free_edge(fs, yb, yfn, f, ny > 1u && ok[jn] != 0,
                                          z[jn] + Uh[3u * jn], z[jn], z[ii], hi,
                                          fmax(0.0f, hi + fac * se),
                                          mf_pvel(Uhv[3u * ii], hi, mf_sy(Uhv, ii, hi), se, fac),
                                          mf_pvel(Uhu[3u * ii], hi, mf_sy(Uhu, ii, hi), se, fac),
                                          n2[ii], north ? -1.0f : 1.0f, p.dx, g, &outflow);
                } else {
                    fl = mf_edge_face(lev, fr, ny > 1u, z[jn] + Uh[3u * jn], z[jn], z[ii], hi,
                                      mf_vel(Uhv[3u * ii], hi), mf_vel(Uhu[3u * ii], hi), n2[ii],
                                      north ? -1.0f : 1.0f, p.dx, g, &outflow, &wlin);
                }
            }
        }
        fyh[f] = fl.h;
        fyhu[f] = fl.mt;
        // Fold the y normal-momentum flux (was fyhv[f]) into the face's four bed-term runs (base yb),
        // as on the x faces; fyhv no longer round-trips and stays written fresh by the viscosity kernels.
        fs[yb + f]            += fl.mn;
        fs[yb + yfn + f]      += fl.mn;
        fs[yb + 2u * yfn + f] += fl.mn;
        fs[yb + 3u * yfn + f] += fl.mn;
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

// One thread per shared cell (of links, or of one that may take more than half of it), after the
// faces: what the cell has for its links once its faces have taken and brought theirs (its second
// words, as m3/s). At the predictor that is what leaves none below empty, which the depth clip
// would fill with water, and at the corrector what leaves the whole step none below empty. Marks
// in S_LACK that they ask for more.
kernel void k_culv_room_dg2(MF_ARGS_DG2) {
    if (p.n_culv == 0u || gid.y != 0u) {
        return;
    }
    device float* sf = (device float*)st;
    const float dt = sf[S_DT];
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    if (dt <= 0.0f || !mf_culvert_shared(blk, p)) {
        return;
    }
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    device const float* sh = blk + p.n_culv * MF_CBLK;
    const uint i = gid.x, nc = (uint)(sh[0] + 0.5f), room = (uint)(sh[3] + 0.5f);
    if (i >= nc) {
        return;
    }
    const uint C = s_cell[(uint)(sh[(uint)(sh[5u + i] + 0.5f)] + 0.5f)];
    const uint r = C / p.nx, c = C % p.nx, fx = r * (p.nx + 1u) + c;
    const bool on = r >= p.r0 && r < p.r0 + p.wr && c >= p.c0 && c < p.c0 + p.wc &&
                    mf_on(st, ton, c - p.c0, r - p.r0, p);
    float w = st[S_STAGE] == 0u ? fmax(Uh[3u * C], 0.0f) : Uh0[3u * C] + Uh[3u * C];
    float net = 0.0f, by = w;
    if (on) {                              // else dry, and its faces were not computed
        net = -(dt / p.dx) * ((fxh[fx + 1u] - fxh[fx]) + (fyh[C + p.nx] - fyh[C]));
        by += dt / p.dx * (fabs(fxh[fx + 1u]) + fabs(fxh[fx]) +
                          fabs(fyh[C + p.nx]) + fabs(fyh[C]));
    }
    if (p.rain != 0u) {
        net += p.rain == 2u ? sf[S_RAIN] * dt * n2[mf_cells(p) + C] : sf[S_RAIN] * dt;
    }
    // less the rounding of the sum
    cw[room + i] = ((w + net) - 3.0e-7f * by) * (p.dx * p.dx) / dt + cw[room + nc + i];
    if (mf_culvert_share_lacks(cw, sh, i)) {
        atomic_fetch_max_explicit((device atomic_uint*)(st + S_LACK), 1u, memory_order_relaxed);
    }
}

// One thread, after those: where a cell lacks water for what is asked of it, settles the draws.
kernel void k_culv_draw_dg2(MF_ARGS_DG2) {
    if (gid.x != 0u || gid.y != 0u || st[S_LACK] == 0u) {
        return;
    }
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    mf_culvert_settle(src, cw, s_cell, blk, p);
    // the step moves half of what each stage does: that is the link's flow. S_LACK 2: the
    // predictor's was cut, so what it moved is kept, and the corrector starts from what was asked
    const uint off = mf_share_off(blk, p);
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * MF_CBLK + 15u] < 0.0f) {
            const uint s_st = (uint)(blk[k * MF_CBLK + 13u] + 0.5f);
            if (st[S_STAGE] == 0u) {
                cw[s_st + off + 4u] = cw[s_st];
            } else {
                const float q0 = cw[s_st + off + (st[S_LACK] == 2u ? 4u : 0u)];
                cw[s_st] = 0.5f * (q0 + cw[s_st]);
            }
        }
    }
    st[S_LACK] = st[S_STAGE] == 0u ? 2u : 0u;
}

// One thread per link, once its draw is settled: its peak, what it asked for and what it was cut.
kernel void k_culv_book_dg2(MF_ARGS_DG2) {
    if (gid.x >= p.n_culv || gid.y != 0u) {
        return;
    }
    device float* sf = (device float*)st;
    const float dt = sf[S_DT];
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    if (dt <= 0.0f || !mf_culvert_shared(blk, p)) {
        return;
    }
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    if (blk[gid.x * MF_CBLK + 15u] < 0.0f) {
        mf_culvert_share_book(cw, blk, gid.x, dt, p);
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
    // a skipped cell stays at nine zeros: it returns here when its whole group is idle, and
    // otherwise joins the stage-1 reductions with zeros (see MF_TILE). Stage 0 has no reduction:
    // every thread returns together, on or off.
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!on)
    float nh0 = 0.0f;
    float clip = 0.0f;
    float wcell = 0.0f;
    if (on) {
    uint fx = r * (nx + 1u) + c;
    float dx = p.dx;
    float g = p.g;
    float half_g = 0.5f * g;

    // A dry cell that no face brings water to, with no source and no rain, stays dry: nine zeros
    // (Boann 17.1.2). At the corrector only where U^n was dry too, as the blend takes half of it.
    // The update below ends there as well (a stage state with no water carries no momentum, and
    // an empty element average is first order), after work that is thrown away.
    if (MF_DRY_EXIT(p.rain == 0u && Uh[j] == 0.0f && src[i] == 0.0f && fxh[fx] == 0.0f &&
                    fxh[fx + 1u] == 0.0f && fyh[i] == 0.0f && fyh[i + nx] == 0.0f &&
                    (stage == 0u || Uh0[j] == 0.0f))) {
        Uh[j] = 0.0f;  Uh[j + 1u] = 0.0f;  Uh[j + 2u] = 0.0f;
        Uhu[j] = 0.0f; Uhu[j + 1u] = 0.0f; Uhu[j + 2u] = 0.0f;
        Uhv[j] = 0.0f; Uhv[j + 1u] = 0.0f; Uhv[j + 2u] = 0.0f;
    } else {
    // current-stage modal coefficients (slopes zeroed when the cell is dry / near-dry). On a
    // p-adaptive p0 tile the six slopes are held at 0 (k_limit_dg2 has already cleared them, so
    // k_faces_dg2 reconstructed flat edges): the cell runs as a well-balanced first-order volume.
    bool p1 = mf_p1(st, ton, gid.x, gid.y, p);
    float h0 = Uh[j], hu0 = Uhu[j], hv0 = Uhv[j];
    float hx = p1 ? mf_sx(Uh, i, h0) : 0.0f, hy = p1 ? mf_sy(Uh, i, h0) : 0.0f;
    float ux = p1 ? mf_sx(Uhu, i, h0) : 0.0f, uy = p1 ? mf_sy(Uhu, i, h0) : 0.0f;
    float vx = p1 ? mf_sx(Uhv, i, h0) : 0.0f, vy = p1 ? mf_sy(Uhv, i, h0) : 0.0f;

    // -- normal-momentum face terms (bed + flux), as k_faces_dg2 stored them in fs (Boann 12):
    // each run is the surface reconstruction's bed term (rule a the element average, rule b the
    // Audusse form 1/2 g (h_edge^2 - s^2)) with the HLLC normal-momentum flux folded in, so the
    // combined term is read straight from fs and fxhu / fyhv never round-trip through global memory.
    // This cell is the east face's L side, the west face's R side, the south face's L (north) side
    // and the north face's R (south) side. On a domain-edge or NoData face the run holds the ghost's or wall's
    // flux: it is not 0 and must not be skipped. The tangential fxhv / fyhu and the mass fxh / fyh are still read raw below.
    uint xfn = mf_fs_x(p), yb = 4u * xfn, yfn = mf_fs_y(p);
    float ChuE = fs[fx + 1u],                ChuW = fs[xfn + fx];           // x normal momentum
    float ShuE = fs[2u * xfn + fx + 1u],     ShuW = fs[3u * xfn + fx];
    float ChvS = fs[yb + i + nx],            ChvN = fs[yb + yfn + i];       // y normal momentum
    float ShvS = fs[yb + 2u * yfn + i + nx], ShvN = fs[yb + 3u * yfn + i];

    float invdx = dt / dx;
    float s3 = MF_SQ3 * invdx;

    // -- residuals L(U) for the three modal coefficients of each variable --------------------
    // element average (coefficient 0): interface-flux divergence + source (as FV2). Always run:
    // a p0 cell is a first-order finite volume updated from its (flat) interface fluxes.
    float dh0  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu0 = -invdx * ((ChuE - ChuW) + (fyhu[i + nx] - fyhu[i]));
    float dhv0 = -invdx * ((fxhv[fx + 1u] - fxhv[fx]) + (ChvS - ChvN));
    // the slope residuals (coefficients 1, 2) only on a p1 cell; a p0 cell keeps zero slopes and
    // skips the internal Gauss-point work (the p-adaptive saving). p1 is uniform when not adaptive.
    float dhx = 0.0f, dhux = 0.0f, dhvx = 0.0f, dhy = 0.0f, dhuy = 0.0f, dhvy = 0.0f;
    if (p1) {
        // -- internal Gauss-point physical fluxes (cell's own bed; xi,eta = +/- 1/sqrt(3)) -----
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
        // x-slope (coefficient 1): sqrt(3) (interface sum) - sqrt(3) (internal Gauss sum), x only
        dhx  = -s3 * ((fxh[fx + 1u] + fxh[fx]) - (Fh_xp + Fh_xm));
        dhux = -s3 * ((ShuE + ShuW) - (Fhu_xp + Fhu_xm));
        dhvx = -s3 * ((fxhv[fx + 1u] + fxhv[fx]) - (Fhv_xp + Fhv_xm));
        // y-slope (coefficient 2): y only
        dhy  = -s3 * ((fyh[i + nx] + fyh[i]) - (Gh_yp + Gh_ym));
        dhuy = -s3 * ((fyhu[i + nx] + fyhu[i]) - (Ghu_yp + Ghu_ym));
        dhvy = -s3 * ((ShvS + ShvN) - (Ghv_yp + Ghv_ym));
    }

    float srcterm = src[i] * dt / (dx * dx);     // point source into the element average

    // -- this stage's state, its friction, then the SSP-RK2 blend ------------------------------
    // F(S): the stage's forward-Euler state S = U + dt L(U) + source, retarded by the implicit Manning
    // friction (mf_dg2_fric, piecewise planar). Predictor U* = F(U^n + dt L(U^n)); corrector
    // U^{n+1} = 1/2 U^n + 1/2 F(U* + dt L(U*)) (Boann 12, as FV2 since 8.11.0). With friction only on
    // the blended U^{n+1}, the predictor ran a whole step frictionless; on a thin sheet down a slope the
    // corrector then moved water at many times the steady speed and the sheet settled 35-90 % too
    // shallow. A steady uniform sheet is a fixed point of each stage.
    float sh0 = h0 + dh0 + srcterm, shu0 = hu0 + dhu0, shv0 = hv0 + dhv0;
    float hR = 0.0f;                 // with rain: this stage's average depth, its rounding kept (mf_add_rk)
    if (p.rain != 0u) {
        // rainfall (Boann 14.8.0): a rate constant over the cell, so it projects onto the element
        // average only (its slope moments are 0), like a point source or a culvert outlet; added at
        // both stages, the Heun blend puts rate x dt in once. Rain 2 (losses): x the cell's share.
        // Without rain sh0 stays the expression above, so a deck without rain runs as before.
        float rd = p.rain == 2u ? sf[S_RAIN] * dt * n2[nx * ny + i] : sf[S_RAIN] * dt;
        sh0 = h0 + dh0 + srcterm + rd;
        hR = mf_add_rk(vmax + 2u * mf_cells(p) + i, mf_cells(p), stage, Uh0[j], h0, dh0 + srcterm + rd);
    }
    float shx = hx + dhx, shux = ux + dhux, shvx = vx + dhvx;
    float shy = hy + dhy, shuy = uy + dhuy, shvy = vy + dhvy;
    if (p.n_culv != 0u && src[i] < 0.0f && sh0 > 0.0f) {
        // a culvert inlet cell: the draw is in proportion to the depth at each point of the cell,
        // so the depth slopes and every discharge mode keep the share f the average keeps (the
        // water drawn takes its momentum; see mf_culverts_dg2)
        float f = sh0 / (sh0 - srcterm);
        shx *= f; shy *= f;
        shu0 *= f; shux *= f; shuy *= f;
        shv0 *= f; shvx *= f; shvy *= f;
    }
    if (sh0 > MF_HVEL) {
        mf_dg2_fric(sh0, shx, shy, &shu0, &shux, &shuy, &shv0, &shvx, &shvy, n2[i], dt, g);
        if (p.n_bface != 0u) {
            // pier drag of the cell's bridge faces (mf_bdrag), each component solved exactly as
            // on FV1, q = q* / ((1 + sqrt(1 + 4a)) / 2), a = dt k |u*|, on every discharge mode
            float e = z[i] + sh0;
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
                float a = dt * kx * fabs(shu0 / sh0);
                float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
                shu0 /= cf; shux /= cf; shuy /= cf;
            }
            if (ky > 0.0f) {
                float a = dt * ky * fabs(shv0 / sh0);
                float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
                shv0 /= cf; shvx /= cf; shvy /= cf;
            }
        }
    } else {                         // a stage state with no water carries no momentum
        shu0 = 0.0f; shux = 0.0f; shuy = 0.0f;
        shv0 = 0.0f; shvx = 0.0f; shvy = 0.0f;
    }
    float nhu0, nhv0, nhx, nhux, nhvx, nhy, nhuy, nhvy;
    if (stage == 0u) {
        nh0 = p.rain != 0u ? hR : sh0;  nhu0 = shu0;  nhv0 = shv0;
        nhx = shx;  nhux = shux;  nhvx = shvx;
        nhy = shy;  nhuy = shuy;  nhvy = shvy;
    } else {
        nh0  = p.rain != 0u ? hR : 0.5f * (Uh0[j] + sh0);
        nhu0 = 0.5f * (Uhu0[j]      + shu0);
        nhv0 = 0.5f * (Uhv0[j]      + shv0);
        nhx  = 0.5f * (Uh0[j + 1u]  + shx);
        nhux = 0.5f * (Uhu0[j + 1u] + shux);
        nhvx = 0.5f * (Uhv0[j + 1u] + shvx);
        nhy  = 0.5f * (Uh0[j + 2u]  + shy);
        nhuy = 0.5f * (Uhu0[j + 2u] + shuy);
        nhvy = 0.5f * (Uhv0[j + 2u] + shvy);
        if (!p1) {    // p-adaptive p0 cell holds zero slopes. The corrector blends against the
            nhx = 0.0f; nhux = 0.0f; nhvx = 0.0f;   // saved U^n (Uh0): when a tile has just dropped
            nhy = 0.0f; nhuy = 0.0f; nhvy = 0.0f;   // from p1 to p0, U^n still carries slopes, so the
        }                                           // blend would revive half of them -- zero them
        if (sh0 <= MF_HVEL && nh0 > MF_HVEL) {   // ahead of the overdrawn-stage friction below.
            mf_dg2_fric(nh0, nhx, nhy, &nhu0, &nhux, &nhuy, &nhv0, &nhvx, &nhvy, n2[i], dt, g);
        }
    }
    // (a predictor-stage p0 cell already has zero slopes: shx..shvy are 0 when p1 is false)

    if (nh0 <= 0.0f) {               // positivity: a dry element average is first order and still
        clip = -nh0 * dx * dx;
        if (p.rain != 0u) {
            vmax[2u * mf_cells(p) + i] = 0.0f;     // an empty cell has nothing left over
        }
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
    }   // not a dry cell left alone
    }

    // the predictor's clip is a half-step transient; every thread returns before any
    // reduction (stage 0 has none). Maxima are the corrector's, and only in an on tile.
    if (stage == 0u) {
        return;
    }
    if (on) {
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

// -- eddy viscosity (Boann 14.6.0; Params.visc3d / visc2d > 0, deck word "visc wu") ----------------
// The Wu turbulence closure as Collecutt, Gao & Syme (2020, River Flow 2020, Eq. 9) trialled it for
// the depth-averaged equations: nu_t = sqrt(nu_2D^2 + nu_3D^2), nu_3D = C3D lm U*, nu_2D = C2D lm^2
// |S_2D|, U* = sqrt(g) n |U| / h^(1/6) (the bed friction velocity from Manning), |S_2D| =
// sqrt((du/dx)^2 + (dv/dy)^2 + 1/2 (du/dy + dv/dx)^2), the mixing length lm the depth, or half a
// cell where a neighbour is dry or NoData (the paper: the depth or the distance to the nearest dry
// boundary, whichever is less; Boann looks one cell out). The momentum equations gain
// d/dx (h nu_t du/dx) + d/dy (h nu_t du/dy) for hu (and the same with v for hv), the isotropic form
// of the paper's Eq. 2-3 with the Boussinesq stresses of Eq. 4-6 (the cross-gradient and k terms
// left out). Boann runs it on DG2 only, after each SSP-RK2 step, on the element averages (the
// mixing between elements; the modal slopes are left to the Galerkin update): a second-order
// central viscous flux at each face between two wet cells, h nu_t taken as the two cells' mean.
// A face next to a dry cell, NoData or the domain edge passes no viscous flux (free slip). One that
// a crest or a gate closes in part passes the share of it that is open (mf_visc_open), and none when
// it stands between two waters (a crest above both levels, a closed gate): the gradients and lm then
// go from the open face's to the ones beside a dry cell as the share goes from 1 to 0. The
// face's h nu_t is held at or below dx^2 / (8 dt) times the shallower side's depth, so the
// explicit update of each cell's velocity is a convex blend of its neighbours' (no new extremes,
// stable at the DG2 step). Momentum is conserved (each face's flux leaves one cell and enters the
// other); mass is not touched. fs (the surface reconstruction's bed terms) is free between the
// corrector's k_cont_dg2 and the next step's k_faces_dg2: k_viscn_dg2 keeps h nu_t per cell in it.
// The momentum flux buffers are free there too: k_viscf_dg2 writes the viscous fluxes into them
// (fxhu / fxhv: the x faces' flux of hu / hv; fyhu / fyhv: the y faces'), k_visca_dg2 applies them.
// Without visc the plan does not dispatch these three kernels (no result moves).
#define MF_VISC_H MF_DRYSLOPE    // at or below this element-average depth a cell takes no mixing

inline bool mf_visc_wet(device const float* Uh, device const uchar* ok, uint i) {
    return ok[i] != 0 && Uh[3u * i] > MF_VISC_H;
}

// The share of the depth at face (f, axis) that is open between its two wet cells, a west / north and
// b east / south: 1 where nothing stands above the beds; over a breakline, weir, road or sill crest
// the higher level's depth on it, through a gate no more than its opening at tm, over the shallower
// cell's depth. 0 under a crest at or above both levels and at a shut gate (a wall, whatever the
// levels; mf_structure).
inline float mf_visc_open(device const float* z, device const float* Uh, device const uchar* ok,
                          device const float* ser_q, device const uint* ser_off,
                          device const float* ser_t, uint a, uint b, uint f, uint axis, float tm,
                          constant Params& p) {
    uint zo = mf_zfind(ser_q, ok[a], f, axis, p);
    if (zo == 0xFFFFFFFFu) {
        return 1.0f;
    }
    float ha = Uh[3u * a], hb = Uh[3u * b];
    float eta = fmax(z[a] + ha, z[b] + hb), bed = fmax(z[a], z[b]), zc = ser_q[zo + 2u];
    if (eta <= zc) {
        return 0.0f;
    }
    float hs = fmin(ha, hb);
    float open = zc > bed ? eta - zc : hs;
    if (ser_q[zo + 3u] > 0.5f) {
        device const float* w = ser_q + (p.zbase + p.n_zface * MF_ZBLK
                                         + ((uint)(ser_q[zo + 3u] + 0.5f) - 1u) * MF_SBLK);
        if (w[0] > 1.5f) {
            float ga = mf_series_ro((uint)(w[5] + 0.5f), tm, ser_off, ser_t, ser_q);
            if (!(ga > 0.0f)) {
                return 0.0f;
            }
            open = fmin(open, ga);
        }
    }
    return open < hs ? open / hs : 1.0f;
}

kernel void k_viscn_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * nx + c;
    float nuh = 0.0f;
    if (mf_visc_wet(Uh, ok, i)) {
        float h = Uh[3u * i];
        float u = Uhu[3u * i] / h;
        float v = Uhv[3u * i] / h;
        bool hw = c > 0u, he = c + 1u < nx, hn = r > 0u, hs = r + 1u < ny;
        bool ww = hw && mf_visc_wet(Uh, ok, i - 1u);
        bool we = he && mf_visc_wet(Uh, ok, i + 1u);
        bool wn = hn && mf_visc_wet(Uh, ok, i - nx);
        bool ws = hs && mf_visc_wet(Uh, ok, i + nx);
        // how much of a neighbour each side has: 1 wet, 0 dry or NoData
        float aw = ww ? 1.0f : 0.0f, ae = we ? 1.0f : 0.0f;
        float an = wn ? 1.0f : 0.0f, as = ws ? 1.0f : 0.0f;
        if (p.n_zface != 0u) {
            // less over a crest or through a gate, none behind a shut one
            float tm = p.t0 + sf[S_T];
            uint fw = r * (nx + 1u) + c;
            if (ww) { aw = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, i - 1u, i, fw, 0u, tm, p); }
            if (we) { ae = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, i, i + 1u, fw + 1u, 0u, tm, p); }
            if (wn) { an = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, i - nx, i, i, 1u, tm, p); }
            if (ws) { as = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, i, i + nx, i + nx, 1u, tm, p); }
        }
        float lm = h;
        float sm = fmin(fmin(hw ? aw : 1.0f, he ? ae : 1.0f), fmin(hn ? an : 1.0f, hs ? as : 1.0f));
        if (sm < 1.0f) {
            float lw = fmin(h, 0.5f * p.dx);     // a dry or NoData cell, or a shut face, next door
            lm = lw + sm * (h - lw);
        }
        float ustar = sqrt(p.g * n2[i] * (u * u + v * v)) / pow(h, 1.0f / 6.0f);
        float nu3 = p.visc3d * lm * ustar;
        float nu2 = 0.0f;
        if (p.visc2d > 0.0f) {
            // velocity gradients from the neighbours' element averages: central where both are
            // wet, one-sided where one is, 0 where neither is, and between those by the open
            // shares of the two faces
            float uW = ww ? Uhu[3u * (i - 1u)] / Uh[3u * (i - 1u)] : u;
            float vW = ww ? Uhv[3u * (i - 1u)] / Uh[3u * (i - 1u)] : v;
            float uE = we ? Uhu[3u * (i + 1u)] / Uh[3u * (i + 1u)] : u;
            float vE = we ? Uhv[3u * (i + 1u)] / Uh[3u * (i + 1u)] : v;
            float uN = wn ? Uhu[3u * (i - nx)] / Uh[3u * (i - nx)] : u;
            float vN = wn ? Uhv[3u * (i - nx)] / Uh[3u * (i - nx)] : v;
            float uS = ws ? Uhu[3u * (i + nx)] / Uh[3u * (i + nx)] : u;
            float vS = ws ? Uhv[3u * (i + nx)] / Uh[3u * (i + nx)] : v;
            if (aw < 1.0f) { uW = u + aw * (uW - u); vW = v + aw * (vW - v); }
            if (ae < 1.0f) { uE = u + ae * (uE - u); vE = v + ae * (vE - v); }
            if (an < 1.0f) { uN = u + an * (uN - u); vN = v + an * (vN - v); }
            if (as < 1.0f) { uS = u + as * (uS - u); vS = v + as * (vS - v); }
            float sx = (aw + ae) * p.dx, sy = (an + as) * p.dx;
            float mx = fmax(aw, ae), my = fmax(an, as);
            float dudx = sx > 0.0f ? mx * ((uE - uW) / sx) : 0.0f;
            float dvdx = sx > 0.0f ? mx * ((vE - vW) / sx) : 0.0f;
            float dudy = sy > 0.0f ? my * ((uS - uN) / sy) : 0.0f;  // rows run south; a sign common to
            float dvdy = sy > 0.0f ? my * ((vS - vN) / sy) : 0.0f;  // y and v leaves |S| unchanged
            float sh = dudy + dvdx;
            float smag = sqrt(dudx * dudx + dvdy * dvdy + 0.5f * sh * sh);
            nu2 = p.visc2d * lm * lm * smag;
        }
        nuh = h * sqrt(nu2 * nu2 + nu3 * nu3);
    }
    fs[i] = nuh;
}

// h nu_t at a face between cells a and b (both wet and both run this step), capped for stability
inline float mf_visc_face(device const float* Uh, device const float* fs, uint a, uint b,
                          float dt, float dx) {
    float ha = Uh[3u * a], hb = Uh[3u * b];
    return fmin(0.5f * (fs[a] + fs[b]), 0.125f * dx * dx / dt * fmin(ha, hb));
}

kernel void k_viscf_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    float dx = p.dx;
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    if (mf_face_x(on, st, ton, gid.x, gid.y, p)) {
        uint f = r * (nx + 1u) + c;
        float fu = 0.0f, fv = 0.0f;
        // both cells in the window and running (their h nu_t is this step's)
        if (gid.x > 0u && gid.x < p.wc && mf_on(st, ton, gid.x - 1u, gid.y, p) && on) {
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            bool wet = mf_visc_wet(Uh, ok, l) && mf_visc_wet(Uh, ok, rr);
            float open = wet ? 1.0f : 0.0f;
            if (wet && p.n_zface != 0u) {
                open = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, l, rr, f, 0u, p.t0 + sf[S_T], p);
            }
            if (open > 0.0f) {
                float k = open * (mf_visc_face(Uh, fs, l, rr, dt, dx) / dx);
                fu = -k * (Uhu[3u * rr] / Uh[3u * rr] - Uhu[3u * l] / Uh[3u * l]);
                fv = -k * (Uhv[3u * rr] / Uh[3u * rr] - Uhv[3u * l] / Uh[3u * l]);
            }
        }
        fxhu[f] = fu;
        fxhv[f] = fv;
    }
    if (mf_face_y(on, st, ton, gid.x, gid.y, p)) {
        uint f = r * nx + c;
        float fu = 0.0f, fv = 0.0f;
        if (gid.y > 0u && gid.y < p.wr && mf_on(st, ton, gid.x, gid.y - 1u, p) && on) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            bool wet = mf_visc_wet(Uh, ok, u) && mf_visc_wet(Uh, ok, d);
            float open = wet ? 1.0f : 0.0f;
            if (wet && p.n_zface != 0u) {
                open = mf_visc_open(z, Uh, ok, ser_q, ser_off, ser_t, u, d, f, 1u, p.t0 + sf[S_T], p);
            }
            if (open > 0.0f) {
                float k = open * (mf_visc_face(Uh, fs, u, d, dt, dx) / dx);
                fu = -k * (Uhu[3u * d] / Uh[3u * d] - Uhu[3u * u] / Uh[3u * u]);
                fv = -k * (Uhv[3u * d] / Uh[3u * d] - Uhv[3u * u] / Uh[3u * u]);
            }
        }
        fyhu[f] = fu;
        fyhv[f] = fv;
    }
    (void)ny;
}

kernel void k_visca_dg2(MF_ARGS_DG2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f || !mf_on(st, ton, gid.x, gid.y, p)) {
        return;
    }
    uint nx = p.nx;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * nx + c;
    if (!mf_visc_wet(Uh, ok, i)) {
        return;
    }
    uint fw = r * (nx + 1u) + c;
    uint fn = r * nx + c;
    float k = dt / p.dx;
    Uhu[3u * i] -= k * ((fxhu[fw + 1u] - fxhu[fw]) + (fyhu[fn + nx] - fyhu[fn]));
    Uhv[3u * i] -= k * ((fxhv[fw + 1u] - fxhv[fw]) + (fyhv[fn + nx] - fyhv[fn]));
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

// -- dry-tile skip (see MF_TILE) ---------------------------------------------------------------

// a cell wants p1 (full DG2) when it is a wave front -- a Froude number over p.velmin, a free
// surface jump over p.maxhflow across a wet neighbour, or a wet/dry edge -- or when it is an
// active inflow or structure cell: a point source or breach (src != 0), a culvert / bridge
// face (ok bits) or a weir / road / gate / breakline crest face (ok bits). A calm inflow or a
// matched-level structure would otherwise read first order exactly where water is added or routed.
inline bool mf_dg2_front(uint gx, uint gy, constant Params& p, device const float* z,
                         device const float* Uh, device const float* Uhu, device const float* Uhv,
                         device const float* src, device const uchar* ok) {
    uint nx = p.nx, ny = p.ny;
    uint r = p.r0 + gy, c = p.c0 + gx;
    uint i = r * nx + c;
    if (ok[i] == 0) {
        return false;
    }
    if (p.velmin <= 0.0f) {
        return true;                                  // force-all-p1 sentinel: every on cell is p1
                                                      // (uniform DG2), sub-dry included, so
                                                      // padaptive_all is bit-for-bit uniform DG2
    }
    float h0 = Uh[3u * i];
    if (h0 <= p.dry) {
        return false;                                 // a dry cell is p0 anyway
    }
    if (src[i] != 0.0f) {
        return true;                                  // point source / breach injection / culvert draw
    }
    if ((ok[i] & (MF_OK_BX | MF_OK_BY | MF_OK_CX | MF_OK_CY)) != 0u) {
        return true;                                  // this cell is a bridge / crest face's west/north side
    }
    if (c > 0u && (ok[i - 1u] & (MF_OK_BX | MF_OK_CX)) != 0u) {
        return true;                                  // the x face to the west is a bridge / crest face
    }
    if (r > 0u && (ok[i - nx] & (MF_OK_BY | MF_OK_CY)) != 0u) {
        return true;                                  // the y face to the north is a bridge / crest face
    }
    float u = Uhu[3u * i] / h0, v = Uhv[3u * i] / h0;
    if (u * u + v * v > p.velmin * p.velmin * p.g * h0) {
        return true;                                  // Froude number over p.velmin
    }
    float etaC = z[i] + h0;
    for (uint k = 0u; k < 4u; ++k) {
        bool has = (k == 0u) ? (c > 0u) : (k == 1u) ? (c + 1u < nx)
                 : (k == 2u) ? (r > 0u) : (r + 1u < ny);
        uint nb = (k == 0u) ? i - 1u : (k == 1u) ? i + 1u : (k == 2u) ? i - nx : i + nx;
        if (!has || ok[nb] == 0) {
            continue;
        }
        float hn = Uh[3u * nb];
        if (hn <= p.dry) {
            return true;                              // a wet/dry edge
        }
        if (fabs(etaC - (z[nb] + hn)) > p.maxhflow) {
            return true;                              // a free-surface jump over the threshold
        }
    }
    return false;
}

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
            atomic_fetch_or_explicit((device atomic_uint*)(tseed + tile),
                                     1u, memory_order_relaxed);
        }
        // p-adaptivity: bit 1 flags the tile p1 where a wave front or an active inflow / structure
        // cell lives (mf_dg2_front). Off (bit 1 never set) when p.maxhflow <= 0.
        if (p.maxhflow > 0.0f && seed
                && mf_dg2_front(gid.x, gid.y, p, z, Uh, Uhu, Uhv, src, ok)) {
            atomic_fetch_or_explicit((device atomic_uint*)(tseed + tile),
                                     2u, memory_order_relaxed);
        }
    }
    // a terrain-breach cell is forced on AND p1 every redraw, outside the guard above and whatever
    // its depth: a breach lowers the bed between batches, so the notch must run full order from the
    // first step it carries flow even if it was dry (and below the front threshold) at the redraw.
    if (p.maxhflow > 0.0f && (ok[(p.r0 + gid.y) * nx + (p.c0 + gid.x)] & MF_OK_BREACH) != 0u) {
        atomic_fetch_or_explicit((device atomic_uint*)(tseed + tile), 3u, memory_order_relaxed);
    }
    uint ibit = p.maxhflow > 0.0f ? 3u : 1u;   // inflow cells are p1 too when p-adaptive
    if (gid.x == 0u && gid.y == 0u) {
        for (uint k = 0; k < p.n_src; ++k) {
            uint sr = s_cell[k] / nx;
            uint sc = s_cell[k] % nx;
            if (sr >= p.r0 && sr < p.r0 + p.wr && sc >= p.c0 && sc < p.c0 + p.wc) {
                atomic_fetch_or_explicit((device atomic_uint*)(tseed + ((sr - p.r0) / MF_TILE)
                                                               * ntx + (sc - p.c0) / MF_TILE),
                                         ibit, memory_order_relaxed);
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
                            atomic_fetch_or_explicit((device atomic_uint*)(tseed + ((sr - p.r0) /
                                                     MF_TILE) * ntx + (sc - p.c0) / MF_TILE),
                                                     ibit, memory_order_relaxed);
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
                atomic_fetch_or_explicit((device atomic_uint*)(tseed + ((sr - p.r0) / MF_TILE)
                                                               * ntx + (sc - p.c0) / MF_TILE),
                                         ibit, memory_order_relaxed);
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
    uint on = p.rain != 0u ? 1u : 0u;   // rain wets every cell (the host leaves the skip off then)
    uint p1 = 0u;                        // bit 1: this tile is p1 (full DG2) under p-adaptivity
    uint y0 = gid.y > MF_TILE_RING ? gid.y - MF_TILE_RING : 0u;
    uint y1 = gid.y + MF_TILE_RING < nty ? gid.y + MF_TILE_RING : nty - 1u;
    uint x0 = gid.x > MF_TILE_RING ? gid.x - MF_TILE_RING : 0u;
    uint x1 = gid.x + MF_TILE_RING < ntx ? gid.x + MF_TILE_RING : ntx - 1u;
    for (uint y = y0; y <= y1; ++y) {
        for (uint x = x0; x <= x1; ++x) {
            uint sv = tseed[y * ntx + x];   // a front's p1 grows by the same one-tile ring as the
            if ((sv & 1u) != 0u) { on = 1u; }   // wet skip, so a front that moves up to a chunk of
            if ((sv & 2u) != 0u) { p1 = 1u; }   // steps into a neighbour tile is already p1 there
        }
    }
    ton[gid.y * ntx + gid.x] = on | (p1 != 0u ? 2u : 0u);
    if (gid.x == 0u && gid.y == 0u) {
        st[S_TILES] = 2u;
    }
}
