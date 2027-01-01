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
// A shared word that the threads of a dispatch only raise (the next step's wave speed, a side of the
// wet box, a tile's mark) or only lower is read first, and the atomic is done only when this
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
#define atomic_fetch_max_explicit(a, v, o) mf_fetch_max((a), (v))
#define atomic_fetch_min_explicit(a, v, o) mf_fetch_min((a), (v))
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
#define MF_PART 16u     // some cells of a FREE side are not FREE (mf_free_x / mf_free_y)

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
#define S_LACK 23      // uint, atomic: 1: a shared cell lacks water for its links; 2: one did
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define S_QOUT2 21     // uint, atomic: where it rains, what S_QOUT's coarser unit leaves over (mf_book)
#define S_QBIN2 22     // uint, atomic: the same of S_QBIN
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f

// Dry-tile skip. Same tiles as FV1 (MF_TILE 8, state word 18), with a wider reach.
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
//    R = 2. The slope reads one more neighbour (stencil 2). A chunk of 3 with a 1-tile ring
//    covers 3 * 2 + 2 = 8 cells, and an off cell is at least MF_TILE * MF_TILE_RING + 1 = 9
//    cells from a seed. The one-stage step (fv2h) moves one cell a step and reads one more:
//    a chunk of 7 covers 7 + 1 = 8 cells.
// 3. h0, hu0, hv0 and hs are written by k_save_fv2 at the start of a stage, and the face fluxes
//    by k_faces_fv2, before k_cont_fv2 reads them. A face runs when either cell beside it is on,
//    so an on cell never reads a flux the skip left stale. An off cell is dry, so the hs a
//    neighbour would read is 0, the same as its depth.
// Reductions still include every lane of a group that works, with a dry cell's values (a group
// that is all idle returns ahead of them: MF_IDLE_RETURN, 17.1.2). The host sets S_TILES to 1
// once per batch so the first redraw reads every cell; k_tgrow_fv2 then sets it to 2.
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

// The FREE sides as row r's W / E edge cell and column c's N / S edge cell see them. A .bci line may
// make only part of a side FREE; then free_mask has MF_PART and ok goes on past the cells with one
// byte per row, then one per column: the bits of the sides not FREE there (fvdeck.shut_bytes).
inline uint mf_free_x(device const uchar* ok, uint r, constant Params& p) {
    return (p.free_mask & MF_PART) != 0u ? p.free_mask & ~(uint)ok[mf_cells(p) + r] : p.free_mask;
}
inline uint mf_free_y(device const uchar* ok, uint c, constant Params& p) {
    return (p.free_mask & MF_PART) != 0u ? p.free_mask & ~(uint)ok[mf_cells(p) + p.ny + c] : p.free_mask;
}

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

#define MF_WL_NONE (-1.0e30f)
#define MF_WL_CUT (-1.0e29f)        // a slot above this holds a level

// Is the edge face of slot j on `side` FREE, with no water level driving it? A side can be FREE in one
// reach (mf_free_x, mf_free_y), a wall in another and under a water level in a third; a cell under a
// level keeps slope 0 (given a FREE edge's slope its bed terms no longer matched the level's ghost,
// and it blew up: hundreds of metres of water). j: the edge's slot in src (row r, ny + r, 2 ny + c,
// 2 ny + nx + c).
inline bool mf_open(device const float* src, device const uchar* ok, uint side, uint j,
                    constant Params& p) {
    uint rows = 2u * p.ny;                 // the slots of W, then E; ok has one byte per row, then column
    uint fm = j < rows ? mf_free_x(ok, j % p.ny, p) : mf_free_y(ok, (j - rows) % p.nx, p);
    return (fm & side) != 0u && !(p.n_wl != 0u && src[mf_cells(p) + j] > MF_WL_CUT);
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
// (u_out >= sqrt(g hi)) takes no condition from outside, and the ghost copies the cell, as long as the
// level is no deeper than the depth a hydraulic jump would throw that flow up to (its conjugate depth,
// 2 hi u_out^2 = g hg (hg + hi)). Above it a bore runs in against the flow and the level rules. A dry
// ghost, or a ghost next to a dry cell, is at rest (the HLLC dry-bed solution then fills the cell).
// At rest with the level equal to the surface the ghost equals the cell: a lake stays at rest.
// Boann 16.1.9: water comes in no faster than the ghost's own wave speed, its speed along the edge
// counted in: a body of water held at a level feeds critical flow at most. The ghost takes the cell's
// velocity, so where the water ran off fast inside the grid (down to an open edge near by) each step's
// inflow was faster than the last, without end: over 8000 m of water within 1 s from a level 1 m deep
// along a 10 % slope. The price: the stage of a supercritical wave (HVAR) lets in critical flow only.
// Boann 17.0.1: a level above the conjugate depth. Before, a level that rose against water already
// running out faster than its own waves was ignored however high it stood: a tide 1.7 m deep never came
// in against a river 0.12 m deep.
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

// where a link that shares a cell keeps what it asks for (culvert.share_table; mf_culvert_share)
inline uint mf_share_off(device const float* blk, constant Params& p) {
    return (uint)(blk[p.n_culv * MF_CBLK + 1u] + 0.5f);
}

// a marked link's plan, kept as what it asks for
inline void mf_culvert_share_ask(device float* cw, device const float* blk, uint k,
                                 constant Params& p) {
    device const float* hd = blk + k * MF_CBLK;
    const uint off = (uint)(blk[p.n_culv * MF_CBLK + 1u] + 0.5f), s_st = (uint)(hd[13] + 0.5f);
    for (uint w = 9u; w < 12u; w += 2u) {
        const uint s0 = (uint)(hd[w] + 0.5f), n = (uint)(hd[w + 1u] + 0.5f);
        for (uint s = s0; s < s0 + n; ++s) {
            cw[s + off] = cw[s];
        }
    }
    cw[s_st + off] = cw[s_st];
    cw[s_st + off + 1u] = 0.0f;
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
    if (hd[15] >= 0.0f) {              // else mf_culvert_share_book, once the draw is settled
        cw[s_st + 3u] = fmax(cw[s_st + 3u], fabs(q));
    }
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
    if (hd[15] < 0.0f) {
        mf_culvert_share_ask(cw, blk, k, p);
    }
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
    if (mf_culvert_shared(blk, p)) {   // booked as asked for; mf_culvert_settle holds them
        mf_culvert_share_keep(src, cw, s_cell, blk, p);
    }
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
// Boann 16.1.9: mf_edge_face holds it at the wave speed sqrt(g h). Faster water needs no help to
// leave, and lifted to the normal-depth speed while it still speeds up (a dam break down a steep
// slope) it carried out more momentum than came in, until the edge cell stood still and a false
// spike stood behind it. An inflow into the edge cell of a steep slope is kept by the same cap: at the
// uncapped speed the cell drained below 0 in one step and the depth clip made water. (Two open sides
// at a corner cell can still drain it below 0 in a long step.)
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
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    bool xon = mf_face_x(on, st, ton, gid.x, gid.y, p);
    bool yon = mf_face_y(on, st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!xon && !yon)

    if (xon) {                        // x-face at (row r, face column c), 0..nx
        uint f = r * (nx + 1u) + c;
        uint fm = mf_free_x(ok, r, p);       // this row's FREE sides
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (c > 0u && c < nx) {       // interior face between l and rr
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            // between two dry cells nothing passes (Boann 17.1.2, as FV1 and fv2h): both
            // reconstructed face depths are 0 whatever the cells one step further out hold, so the
            // flux below would come out 0 too. A crest, structure or bridge face still runs in full
            if (ok[l] != 0 && ok[rr] != 0 &&
                !MF_DRY_EXIT(h[l] <= 0.0f && h[rr] <= 0.0f && (ok[l] & (MF_OK_CX | MF_OK_BX)) == 0u)) {
                // x-slopes of L and R, computed inline from their own x-neighbours
                bool hlL = (c > 1u) && ok[l - 1u] != 0;          // L's left neighbour
                Slp sL = mf_slopes(z, h, hu, hv, l, (c > 1u) ? l - 1u : l, rr, hlL, true,
                                   c == 1u && mf_open(src, ok, MF_W, r, p));
                bool hhR = (c + 1u < nx) && ok[rr + 1u] != 0;    // R's right neighbour
                Slp sR = mf_slopes(z, h, hu, hv, rr, l, (c + 1u < nx) ? rr + 1u : rr, true, hhR,
                                   c + 1u == nx && mf_open(src, ok, MF_E, ny + r, p));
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
                bool fr = (fm & (west ? MF_W : MF_E)) != 0u;
                bool open = fr && !(lev > MF_WL_CUT);    // no water level drives this face
                // the edge cell's state at the edge (its slope is 0 but at a FREE edge, so
                // elsewhere this is the cell's own state, bit for bit)
                bool hin = nx > 1u && ok[jn] != 0;
                Slp se = west ? mf_slopes(z, h, hu, hv, ii, ii, jn, false, hin, open)
                              : mf_slopes(z, h, hu, hv, ii, jn, ii, hin, false, open);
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
        uint fm = mf_free_y(ok, c, p);       // this column's FREE sides
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        if (r > 0u && r < ny) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0 &&
                !MF_DRY_EXIT(h[u] <= 0.0f && h[d] <= 0.0f && (ok[u] & (MF_OK_CY | MF_OK_BY)) == 0u)) {
                // y-slopes of U and D, computed inline from their own y-neighbours (stride nx)
                bool hlU = (r > 1u) && ok[u - nx] != 0;          // U's up neighbour
                Slp sU = mf_slopes(z, h, hu, hv, u, (r > 1u) ? u - nx : u, d, hlU, true,
                                   r == 1u && mf_open(src, ok, MF_N, 2u * ny + c, p));
                bool hhD = (r + 1u < ny) && ok[d + nx] != 0;     // D's down neighbour
                Slp sD = mf_slopes(z, h, hu, hv, d, u, (r + 1u < ny) ? d + nx : d, true, hhD,
                                   r + 1u == ny && mf_open(src, ok, MF_S, 2u * ny + nx + c, p));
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
                bool fr = (fm & (north ? MF_N : MF_S)) != 0u;
                bool open = fr && !(lev > MF_WL_CUT);    // no water level drives this face
                bool hin = ny > 1u && ok[jn] != 0;
                Slp se = north ? mf_slopes(z, h, hu, hv, ii, ii, jn, false, hin, open)
                               : mf_slopes(z, h, hu, hv, ii, jn, ii, hin, false, open);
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
    // a skipped cell stays exactly dry: it returns here when its whole group is idle, and otherwise
    // joins the stage-1 reductions with zeros (see MF_TILE). Stage 0 has no reduction: every thread
    // returns together, on or off.
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!on)
    float hL = 0.0f;
    float clip = 0.0f;
    float wcell = 0.0f;
    uint i = r * nx + c;
    if (on) {
    uint fx = r * (nx + 1u) + c;
    float dx = p.dx;
    float g = p.g;

    // stage-start depths (hs, saved by k_save_fv2): this kernel writes h in place, so a neighbour's h
    // may already hold its new value here; hs never does, whatever order the cells run in
    float h0c = hs[i];
    float hSt = 0.0f, huSt = 0.0f, hvSt = 0.0f;   // this stage's state, before the blend
    float hR = 0.0f;                 // with rain: this stage's depth, its rounding kept (mf_add_rk)
    // A dry cell that no face brings water to, with no source and no rain, ends the stage with no
    // water and so with no momentum (Boann 17.1.2): its slopes, bed terms and momentum fluxes are
    // not worked out, as they were only to be thrown away. Most cells of a marked tile are such.
    if (!MF_DRY_EXIT(p.rain == 0u && h0c == 0.0f && src[i] == 0.0f && fxh[fx] == 0.0f &&
                     fxh[fx + 1u] == 0.0f && fyh[i] == 0.0f && fyh[i + nx] == 0.0f)) {
    float etaI = z[i] + h0c;
    // the cell's own eta-slopes, recomputed inline (consistent with k_faces_fv2's reconstruction)
    bool hlx = (c > 0u) && ok[i - 1u] != 0;
    bool hhx = (c + 1u < nx) && ok[i + 1u] != 0;
    float hW = (c > 0u) ? mf_hstart(h, hs, r, c - 1u, nx, p) : h0c;
    float hE = (c + 1u < nx) ? mf_hstart(h, hs, r, c + 1u, nx, p) : h0c;
    // a FREE edge cell extends its inward slope outward (mf_minmod_e)
    bool exx = (c == 0u && mf_open(src, ok, MF_W, r, p)) || (c + 1u == nx && mf_open(src, ok, MF_E, ny + r, p));
    bool exy = (r == 0u && mf_open(src, ok, MF_N, 2u * ny + c, p)) ||
               (r + 1u == ny && mf_open(src, ok, MF_S, 2u * ny + nx + c, p));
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
        bool e2 = c + 2u == nx && mf_open(src, ok, MF_E, ny + r, p);
        float se = mf_sle_d(z, i + 1u, i, (c + 2u < nx) ? i + 2u : i + 1u, hE, h0c, hEE, true, h2, e2);
        float sh = mf_slh_d(hE, h0c, hEE, true, h2, e2);
        zxR = fmax(zexR, ((z[i + 1u] + hE) - 0.5f * se) - (hE - 0.5f * sh));
    }
    if (hlx) {                          // west neighbour i-1: its east edge bed
        bool h2 = (c > 1u) && ok[i - 2u] != 0;
        float hWW = (c > 1u) ? mf_hstart(h, hs, r, c - 2u, nx, p) : hW;
        bool e2 = c == 1u && mf_open(src, ok, MF_W, r, p);
        float se = mf_sle_d(z, i - 1u, (c > 1u) ? i - 2u : i - 1u, i, hW, hWW, h0c, h2, true, e2);
        float sh = mf_slh_d(hW, hWW, h0c, h2, true, e2);
        zxL = fmax(((z[i - 1u] + hW) + 0.5f * se) - (hW + 0.5f * sh), zexL);
    }
    if (hhy) {                          // south neighbour i+nx: its north edge bed
        bool h2 = (r + 2u < ny) && ok[i + 2u * nx] != 0;
        float hSS = (r + 2u < ny) ? mf_hstart(h, hs, r + 2u, c, nx, p) : hS;
        bool e2 = r + 2u == ny && mf_open(src, ok, MF_S, 2u * ny + nx + c, p);
        float se = mf_sle_d(z, i + nx, i, (r + 2u < ny) ? i + 2u * nx : i + nx, hS, h0c, hSS, true, h2, e2);
        float sh = mf_slh_d(hS, h0c, hSS, true, h2, e2);
        zyD = fmax(zeyD, ((z[i + nx] + hS) - 0.5f * se) - (hS - 0.5f * sh));
    }
    if (hly) {                          // north neighbour i-nx: its south edge bed
        bool h2 = (r > 1u) && ok[i - 2u * nx] != 0;
        float hNN = (r > 1u) ? mf_hstart(h, hs, r - 2u, c, nx, p) : hN;
        bool e2 = r == 1u && mf_open(src, ok, MF_N, 2u * ny + c, p);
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
    hSt = h0c + dh + srcterm;
    huSt = hu[i] + dhu;
    hvSt = hv[i] + dhv;
    if (p.n_culv != 0u && src[i] < 0.0f && hSt > 0.0f) {
        // a culvert inlet cell: the water drawn takes its share of the stage's momentum (FV1)
        float f = hSt / (hSt - srcterm);
        huSt *= f;
        hvSt *= f;
    }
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
    }   // not a dry cell left alone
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
    if (on) {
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

// -- the one-stage step (order 2 in one pass; solver fv2h) -------------------------------------
//
// MUSCL-Hancock (van Leer 1984; Toro 2001): instead of a second whole sweep, each cell's own state is
// taken half a step ahead with its limited slopes, the bed and the friction, and one set of fluxes
// between those half-time states makes the whole step. The slopes are those of U^n: taken again from
// the half-time state the scheme is unstable above a Courant number of 0.35.
//
// Two passes over the grid, k_faces_fv2h and k_cont_fv2h. A face thread owns its cell's west and north
// face, so it predicts three cells (mf_half); nothing is stored between. The bed terms go into the
// normal momentum flux per side, as FV1's: fxhu / fyhv carry the - side's, hu0 / hv0 (an x and a y
// face grid in this scheme's layout) the + side's. k_cont_fv2h then reads its own cell only.
#define MF_HPRED 1.0e-5f          // m: a film this thin takes no half step

struct H1 { float h, u, v; Slp x, y; };                // half-time state and the slopes of U^n
struct E1 { float z, h, un, ut, se, sh, sn, st; };     // the same along one axis (normal, tangent)
struct F1 { float h, mt, mL, mR; };                    // a face: mass, tangential, each side's normal

// a cell as the slopes see it. on: it is in the grid and holds data
struct C1 { float e, h, u, v; bool on; };

inline C1 mf_cell(device const float* z, device const float* h, device const float* hu,
                  device const float* hv, device const uchar* ok, uint i, bool in) {
    C1 q;
    q.on = in && ok[i] != 0;
    q.e = 0.0f; q.h = 0.0f; q.u = 0.0f; q.v = 0.0f;
    if (q.on) {
        q.h = h[i];
        q.e = z[i] + q.h;
        q.u = mf_vel(hu[i], q.h);
        q.v = mf_vel(hv[i], q.h);
    }
    return q;
}

// mf_slopes on loaded cells
inline Slp mf_slopes1(C1 c, C1 lo, C1 hi, bool ext) {
    Slp s;
    s.e = mf_minmod_e(lo.on ? c.e - lo.e : 0.0f, hi.on ? hi.e - c.e : 0.0f, lo.on, hi.on, ext);
    s.u = mf_minmod_e(lo.on ? c.u - lo.u : 0.0f, hi.on ? hi.u - c.u : 0.0f, lo.on, hi.on, ext);
    s.v = mf_minmod_e(lo.on ? c.v - lo.v : 0.0f, hi.on ? hi.v - c.v : 0.0f, lo.on, hi.on, ext);
    s.h = mf_minmod_e(lo.on ? c.h - lo.h : 0.0f, hi.on ? hi.h - c.h : 0.0f, lo.on, hi.on, ext);
    if (ext) {
        s.h = fmin(fmax(s.h, -2.0f * fmax(c.h, 0.0f)), 2.0f * fmax(c.h, 0.0f));
    }
    return s;
}

// cell q at (r, c) half a step ahead, from its west, east, north and south neighbours. plain: mf_plain
inline H1 mf_half(C1 q, C1 w, C1 e, C1 n, C1 s, uint r, uint c, float n2c, bool plain, float dt,
                  device const float* src, device const uchar* ok, constant Params& p) {
    bool exx = (c == 0u && mf_open(src, ok, MF_W, r, p)) ||
               (c + 1u == p.nx && mf_open(src, ok, MF_E, p.ny + r, p));
    bool exy = (r == 0u && mf_open(src, ok, MF_N, 2u * p.ny + c, p)) ||
               (r + 1u == p.ny && mf_open(src, ok, MF_S, 2u * p.ny + p.nx + c, p));
    float hc = q.h;
    H1 o;
    o.h = hc;
    o.u = q.u;
    o.v = q.v;
    o.x = mf_slopes1(q, w, e, exx);
    o.y = mf_slopes1(q, n, s, exy);
    // no half step in a film, nor where mf_plain says so: the slopes across a crest are no flow
    if (plain || !(hc > MF_HPRED)) {
        return o;
    }
    float k = 0.5f * dt / p.dx, u = q.u, v = q.v;
    float hh = hc - k * (u * o.x.h + hc * o.x.u + v * o.y.h + hc * o.y.v);
    hh = fmin(fmax(hh, 0.5f * hc), 1.5f * hc);         // half a step neither empties nor doubles a cell
    float uh = u - k * (u * o.x.u + v * o.y.u + p.g * o.x.e);
    float vh = v - k * (u * o.x.v + v * o.y.v + p.g * o.y.e);
    float spd = sqrt(uh * uh + vh * vh);
    if (spd > 0.0f) {                                  // implicit Manning over the half step
        float a = p.g * n2c * 0.5f * dt * spd / pow(hh, 4.0f / 3.0f);
        float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
        uh /= cf;
        vh /= cf;
    }
    o.h = hh;
    o.u = uh;
    o.v = vh;
    return o;
}

// true where a cell takes no half step: a crest, structure or bridge stands on one of its faces, or it or
// a neighbour takes in water (ok bit 2, set by engine_fv.py at the point sources and culvert ends). The
// half step knows nothing of an inflow, and stood the source cell a third too deep, by the step's length
#define MF_OK_NEAR 2u
inline bool mf_plain(device const uchar* ok, uint i, bool w, bool n, constant Params& p) {
    if ((ok[i] & MF_OK_NEAR) != 0u) {
        return true;
    }
    if (p.n_zface == 0u && p.n_bface == 0u) {
        return false;
    }
    const uint bx = MF_OK_CX | MF_OK_BX, by = MF_OK_CY | MF_OK_BY;
    return (ok[i] & (bx | by)) != 0u || (w && (ok[i - 1u] & bx) != 0u) || (n && (ok[i - p.nx] & by) != 0u);
}

inline E1 mf_along(H1 a, float zc, uint axis) {
    E1 e;
    bool x = axis == 0u;
    e.z = zc;
    e.h = a.h;
    e.un = x ? a.u : a.v;
    e.ut = x ? a.v : a.u;
    e.se = x ? a.x.e : a.y.e;
    e.sh = x ? a.x.h : a.y.h;
    e.sn = x ? a.x.u : a.y.v;
    e.st = x ? a.x.v : a.y.u;
    return e;
}

// each side's normal momentum: the flux with the side's pressure at the face taken back out, and its
// half of the centred bed term g h s_eta (k_cont_fv2's SxR, SxL and Scx)
inline float mf_side(float mn, float hs, float h, float se, float sgn, float g) {
    return mn - 0.5f * g * (hs * hs) + sgn * (0.5f * g * h * se);
}

// the face between cell l (a, the - side) and cell m (b); l2, m2: one cell further out on each side
// where there is one, for the structures. qn, qt: hu, hv on an x face, hv, hu on a y face
inline F1 mf_face_in(E1 a, E1 b, uint l, uint m, uint l2, uint m2, uint f, uint axis, uchar okL,
                     device const float* z, device const float* h, device const float* qn,
                     device const float* qt, device const uint* ser_off, device const float* ser_t,
                     device const float* ser_q, float tm, constant Params& p) {
    float g = p.g;
    float etaL = (a.z + a.h) + 0.5f * a.se, etaR = (b.z + b.h) - 0.5f * b.se;
    float hLe = a.h + 0.5f * a.sh, hRe = b.h - 0.5f * b.sh;
    float zf = fmax(etaL - hLe, etaR - hRe);
    float hLs = fmax(0.0f, etaL - zf), hRs = fmax(0.0f, etaR - zf);
    bool wl = hLe > MF_HVEL, wr = hRe > MF_HVEL;
    float nL = wl ? a.un + 0.5f * a.sn : 0.0f, tL = wl ? a.ut + 0.5f * a.st : 0.0f;
    float nR = wr ? b.un - 0.5f * b.sn : 0.0f, tR = wr ? b.ut - 0.5f * b.st : 0.0f;
    float bL = 0.0f, bR = 0.0f;
    F3 fl;
    if (p.n_zface == 0u && p.n_bface == 0u) {
        fl = mf_hllc(hLs, nL, tL, hRs, nR, tR, g);
    } else {                                           // k_faces_fv2's crest, structure and bridge rules
        float pL = 0.0f, pR = 0.0f;
        uint zo = mf_zfind(ser_q, okL, f, axis, p);
        float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
        float zb = fmax(a.z, b.z);
        bool crest = zc > zb;
        bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
        float zs = fmax(zc, zb);
        if (crest || sface) {
            SRM sc = mf_crest(a.z, a.h, b.z, b.h, zs, g);
            hLs = sc.sL; hRs = sc.sR;
            nL = a.un; tL = a.ut;
            nR = b.un; tR = b.ut;
        }
        fl = mf_hllc(hLs, nL, tL, hRs, nR, tR, g);
        if (sface) {
            BF s = mf_structure(ser_q, zo, zs, hLs, hRs, 0.0f, 0.0f, a.h, b.h, tL, tR,
                                z[l2] + h[l2], z[m2] + h[m2], mf_vel(qn[l2], h[l2]),
                                mf_vel(qn[m2], h[m2]), mf_vel(qt[l2], h[l2]), mf_vel(qt[m2], h[m2]),
                                h[l2], h[m2], g, tm, ser_off, ser_t, p);
            fl.h = s.h; fl.mn = s.mn; fl.mt = s.mt; bL = s.bL; bR = s.bR;
        } else if (crest) {
            float q0 = fl.h;
            fl = mf_crest_cap(fl, a.z + a.h, b.z + b.h, zc, ser_q[zo + 3u]);
            if (ser_q[zo + 3u] < 0.0f) {
                float pu = mf_crest_push(q0, fl.h, a.z + a.h, b.z + b.h, zc, ser_q[zo + 3u], g);
                if (fl.h > 0.0f) { bL += pu; pL = pu; } else { bR += pu; pR = pu; }
            }
        }
        if (p.n_bface != 0u && (okL & (axis == 0u ? MF_OK_BX : MF_OK_BY)) != 0u) {
            uint bo = mf_bface(ser_q, f, axis, p);
            if (bo != MF_NOFACE) {
                BF s = mf_bridge_cap(ser_q, bo, a.z + a.h, b.z + b.h, crest ? zc : zb, hLs, hRs,
                                     tL, tR, g, fl, bL, bR, a.h, b.h, nL, nR);
                if (s.h != fl.h) { s.bL -= pL; s.bR -= pR; }
                fl.h = s.h; fl.mn = s.mn; fl.mt = s.mt; bL = s.bL; bR = s.bR;
            }
        }
    }
    F1 o;
    o.h = fl.h;
    o.mt = fl.mt;
    o.mL = mf_side(fl.mn + bL, hLs, a.h, a.se, 1.0f, g);
    o.mR = mf_side(fl.mn + bR, hRs, b.h, b.se, -1.0f, g);
    return o;
}

// a wall on the + side (sgn 1) or - side (-1) of cell e, against NoData. The cell's slope towards it is 0
inline F1 mf_face_wall(E1 e, float sgn, float g) {
    F3 fl = sgn > 0.0f ? mf_hllc(e.h, e.un, e.ut, e.h, -e.un, e.ut, g)
                       : mf_hllc(e.h, -e.un, e.ut, e.h, e.un, e.ut, g);
    F1 o;
    o.h = fl.h;
    o.mt = fl.mt;
    o.mL = o.mR = mf_side(fl.mn, e.h, e.h, e.se, sgn, g);
    return o;
}

// a face on the grid's edge; e its cell, whose slope is 0 there but at a FREE edge. The slope is that of
// U^n, so on a depth the half step lowered it can reach below 0: cut there. The outflow floor of a FREE
// edge (mf_free_und) is held at the wave speed: faster water needs no help to leave, and lifted to the
// normal-depth speed while it still speeds up it carried out more momentum than came in, until the edge
// cell stood still and a false spike stood behind it (3 m of water down a slope of 0.4: 10.7 m)
inline F1 mf_face_out(E1 e, float lev, bool fr, bool has_in, float etain, float zin, float n2i,
                      float sgn, constant Params& p, thread float* qout, thread float* qin) {
    float hi = fmax(e.h + sgn * 0.5f * e.sh, 0.0f);
    bool w = hi > MF_HVEL;
    float un = w ? e.un + sgn * 0.5f * e.sn : 0.0f;
    if (w && fr && has_in && !(lev > MF_WL_CUT)) {
        float und = mf_free_und(e.z + hi, etain, hi, n2i, p.dx, e.z, zin);
        un = mf_free_un(un, fmin(und, sqrt(p.g * hi)), sgn);
    }
    // the floor is in un by now: has_in false adds none
    F3 fl = mf_edge_face(lev, fr, false, etain, zin, e.z, hi, un, w ? e.ut + sgn * 0.5f * e.st : 0.0f,
                         n2i, sgn, p.dx, p.g, qout, qin);
    F1 o;
    o.h = fl.h;
    o.mt = fl.mt;
    o.mL = o.mR = mf_side(fl.mn, hi, e.h, e.se, sgn, p.g);
    return o;
}

// The largest bed fall (m) into cell e from its inward neighbour across the grid's FREE edges, 0 where
// it has none: water leaves such a cell at the floor speed (mf_free_und), which on steep ground is
// several times its wave speed. A source there whose step did not count it filled the cell in one
// step and drained it below 0 in the next, over and over, and the depth clip made water: up to as
// much as went in.
inline float mf_src_fall(device const float* z, device const uchar* ok, uint e,
                         constant Params& p) {
    uint r = e / p.nx, c = e % p.nx;
    uint fx = mf_free_x(ok, r, p), fy = mf_free_y(ok, c, p);   // of this cell, as its faces have it
    float f = 0.0f;
    if (p.nx > 1u) {
        if (c == 0u && (fx & MF_W) != 0u) f = fmax(f, z[e + 1u] - z[e]);
        if (c == p.nx - 1u && (fx & MF_E) != 0u) f = fmax(f, z[e - 1u] - z[e]);
    }
    if (p.ny > 1u) {
        if (r == 0u && (fy & MF_N) != 0u) f = fmax(f, z[e + p.nx] - z[e]);
        if (r == p.ny - 1u && (fy & MF_S) != 0u) f = fmax(f, z[e - p.nx] - z[e]);
    }
    return f;
}

// one thread: FV1's k_begin_fv, but the step that a point source cuts short (mf_src_dt) is cut to half
// the Courant number: with one stage the cell takes the whole step's inflow before any of it leaves,
// and a sudden inflow on dry ground stood 20 % too deep in its first steps (FV2: two stages)
kernel void k_begin_fv2h(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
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
    st[S_WNEXT] = 0u;
    st[S_QOUT] = 0u;
    st[S_QOUT2] = 0u;
    st[S_QBIN] = 0u;
    st[S_QBIN2] = 0u;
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
    // the inflow's own wave speed counts in the CFL (mf_src_dt); sources sharing a cell are summed
    // by now
    for (uint i = 0; i < p.n_src; ++i) {
        uint e = s_cell[i];
        float he = h[e];
        float un = fmax(fabs(mf_vel(hu[e], he)), fabs(mf_vel(hv[e], he)));
        if (src[e] > 0.0f) {
            dt = mf_src_dt(dt, src[e], he, un, 0.5f * cfl, p.dx, p.g);
        }
        // on a steep FREE edge the outflow speed counts too: at the most depth the step can reach,
        // and at the depth already there, which an inflow that falls or stops leaves behind. Without
        // friction there is no such speed (its floor of n^2 would stop the run)
        float fall = mf_src_fall(z, ok, e, p);
        if (fall > 0.0f && n2[e] > 1.0e-8f) {
            if (src[e] > 0.0f) {
                float hr = he + src[e] * dt / (p.dx * p.dx);
                un = fmax(un, mf_free_und(0.0f, fall, hr, n2[e], p.dx, 0.0f, fall));
                dt = mf_src_dt(dt, src[e], he, un, 0.5f * cfl, p.dx, p.g);
            }
            float uo = mf_free_und(0.0f, fall, he, n2[e], p.dx, 0.0f, fall);
            if (uo > 0.0f) {
                dt = fmin(dt, cfl * p.dx / uo);
            }
        }
    }
    if (p.clip_end != 0u && dt >= rem) {
        dt = rem;
    }
    sf[S_DT] = dt;
    sf[S_QIN] = qin;
    sf[S_VIN] += qin * dt;
    // the culverts are planned by k_culv_rate (one thread each, parallel) and booked by
    // k_culv_apply, dispatched after this kernel when p.n_culv != 0 (backends._fv_plan, the CPU
    // mf_run_batch): both read the dt and the cleared patch src this kernel just set.
    // rainfall (FV1 only): one rate (m/s) over the whole grid, sampled at the step start like the
    // other series; k_cont_fv adds rate * dt of depth to every valid cell, wet or dry.
    float rr = 0.0f;
    if (p.rain != 0u) {
        rr = fmax(mf_series(p.n_series, tm, ser_off, ser_t, ser_q, cursor), 0.0f);
    }
    sf[S_RAIN] = rr;
    sf[S_RAIND] += rr * dt;
}

kernel void k_faces_fv2h(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint nx = p.nx, ny = p.ny;
    uint r = p.r0 + gid.y, c = p.c0 + gid.x;
    float outflow = 0.0f, wlin = 0.0f;
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    bool xon = mf_face_x(on, st, ton, gid.x, gid.y, p);
    bool yon = mf_face_y(on, st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!xon && !yon)
    float tm = p.t0 + sf[S_T];
    uint i = r * nx + c;                       // the thread's cell, the + side of both its faces
    bool gr = r < ny, gc = c < nx;
    C1 qC = mf_cell(z, h, hu, hv, ok, i, gr && gc);
    C1 qW = mf_cell(z, h, hu, hv, ok, i - 1u, gr && c > 0u);
    C1 qN = mf_cell(z, h, hu, hv, ok, i - nx, gc && r > 0u);
    bool inC = qC.on, inW = xon && qW.on, inN = yon && qN.on;
    // between two dry cells nothing passes and the bed terms are 0 (MF_TILE's rule 1)
    bool xgo = xon && !MF_DRY_EXIT(!(c == 0u || c == nx || qC.h > 0.0f || (inW && qW.h > 0.0f)));
    bool ygo = yon && !MF_DRY_EXIT(!(r == 0u || r == ny || qC.h > 0.0f || (inN && qN.h > 0.0f)));
    H1 C;
    if (inC && (xgo || ygo)) {
        C1 qE = mf_cell(z, h, hu, hv, ok, i + 1u, c + 1u < nx);
        C1 qS = mf_cell(z, h, hu, hv, ok, i + nx, r + 1u < ny);
        C = mf_half(qC, qW, qE, qN, qS, r, c, n2[i], mf_plain(ok, i, qW.on, qN.on, p), dt, src, ok, p);
    }
    F1 o;
    if (xon) {
        uint f = r * (nx + 1u) + c;
        o.h = 0.0f; o.mt = 0.0f; o.mL = 0.0f; o.mR = 0.0f;
        if (xgo) {
            E1 a, b;
            if (inW) {
                uint l = i - 1u;
                C1 q2 = mf_cell(z, h, hu, hv, ok, l - 1u, c > 1u);
                C1 qn = mf_cell(z, h, hu, hv, ok, l - nx, r > 0u);
                C1 qs = mf_cell(z, h, hu, hv, ok, l + nx, r + 1u < ny);
                a = mf_along(mf_half(qW, q2, qC, qn, qs, r, c - 1u, n2[l],
                                     mf_plain(ok, l, q2.on, qn.on, p), dt, src, ok, p), z[l], 0u);
            }
            if (inC) b = mf_along(C, z[i], 0u);
            if (c > 0u && c < nx) {
                if (inW && inC) {
                    uint l2 = (c >= 2u && ok[i - 2u] != 0) ? i - 2u : i - 1u;
                    uint m2 = (c + 1u < nx && ok[i + 1u] != 0) ? i + 1u : i;
                    o = mf_face_in(a, b, i - 1u, i, l2, m2, f, 0u, ok[i - 1u], z, h, hu, hv, ser_off,
                                   ser_t, ser_q, tm, p);
                } else if (inW && a.h > MF_HVEL) {
                    o = mf_face_wall(a, 1.0f, p.g);
                } else if (inC && b.h > MF_HVEL) {
                    o = mf_face_wall(b, -1.0f, p.g);
                }
            } else if (c == 0u ? inC : inW) {
                bool west = c == 0u;
                uint ii = west ? i : i - 1u;
                uint jn = nx > 1u ? (west ? ii + 1u : ii - 1u) : ii;
                float lev = p.n_wl != 0u ? src[mf_cells(p) + (west ? r : ny + r)] : MF_WL_NONE;
                o = mf_face_out(west ? b : a, lev, (mf_free_x(ok, r, p) & (west ? MF_W : MF_E)) != 0u, nx > 1u,
                                z[jn] + h[jn], z[jn], n2[ii], west ? -1.0f : 1.0f, p, &outflow, &wlin);
            }
        }
        fxh[f] = o.h;
        fxhu[f] = o.mL;
        fxhv[f] = o.mt;
        hu0[f] = o.mR;
    }
    if (yon) {
        o.h = 0.0f; o.mt = 0.0f; o.mL = 0.0f; o.mR = 0.0f;
        if (ygo) {
            E1 a, b;
            if (inN) {
                uint l = i - nx;
                C1 q2 = mf_cell(z, h, hu, hv, ok, l - nx, r > 1u);
                C1 qw = mf_cell(z, h, hu, hv, ok, l - 1u, c > 0u);
                C1 qe = mf_cell(z, h, hu, hv, ok, l + 1u, c + 1u < nx);
                a = mf_along(mf_half(qN, qw, qe, q2, qC, r - 1u, c, n2[l],
                                     mf_plain(ok, l, qw.on, q2.on, p), dt, src, ok, p), z[l], 1u);
            }
            if (inC) b = mf_along(C, z[i], 1u);
            if (r > 0u && r < ny) {
                if (inN && inC) {
                    uint l2 = (r >= 2u && ok[i - 2u * nx] != 0) ? i - 2u * nx : i - nx;
                    uint m2 = (r + 1u < ny && ok[i + nx] != 0) ? i + nx : i;
                    o = mf_face_in(a, b, i - nx, i, l2, m2, i, 1u, ok[i - nx], z, h, hv, hu, ser_off,
                                   ser_t, ser_q, tm, p);
                } else if (inN && a.h > MF_HVEL) {
                    o = mf_face_wall(a, 1.0f, p.g);
                } else if (inC && b.h > MF_HVEL) {
                    o = mf_face_wall(b, -1.0f, p.g);
                }
            } else if (r == 0u ? inC : inN) {
                bool north = r == 0u;
                uint ii = north ? i : i - nx;
                uint jn = ny > 1u ? (north ? ii + nx : ii - nx) : ii;
                float lev = p.n_wl != 0u ? src[mf_cells(p) + 2u * ny + (north ? c : nx + c)] : MF_WL_NONE;
                o = mf_face_out(north ? b : a, lev, (mf_free_y(ok, c, p) & (north ? MF_N : MF_S)) != 0u, ny > 1u,
                                z[jn] + h[jn], z[jn], n2[ii], north ? -1.0f : 1.0f, p, &outflow, &wlin);
            }
        }
        fyh[i] = o.h;
        fyhv[i] = o.mL;
        fyhu[i] = o.mt;
        hv0[i] = o.mR;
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

// every cell of the window: FV1's update (k_cont_fv) on those fluxes
kernel void k_cont_fv2h(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint nx = p.nx;
    uint ny = p.ny;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    // a skipped cell is far from water: it stays exactly dry (depth 0, nothing clipped, no
    // maximum). It returns here when its whole group is idle (MF_IDLE_RETURN), and otherwise takes
    // part in the SIMD-group reductions below with those zeros (see MF_TILE)
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!on)
    float hn = 0.0f;
    float clip = 0.0f;
    float wcell = 0.0f;
    if (on) {
    uint i = r * nx + c;
    uint fx = r * (nx + 1u) + c;      // left x-face of the cell; right is fx+1
    float dx = p.dx;
    float g = p.g;

    float h0 = h[i];
    float hun = 0.0f;
    float hvn = 0.0f;
    // A dry cell that no face brings water to, with no source and no rain, stays dry (Boann 17.1.2):
    // the update below ends at the same three zeros, after work that is thrown away.
    if (!MF_DRY_EXIT(p.rain == 0u && h0 == 0.0f && src[i] == 0.0f && fxh[fx] == 0.0f &&
                     fxh[fx + 1u] == 0.0f && fyh[i] == 0.0f && fyh[i + nx] == 0.0f)) {
    // the bed source is already in the normal momentum fluxes, per side (k_faces_fv2h, mf_side): the
    // cell is the - side of its right / south face (fxhu, fyhv) and the + side of its left / north
    // face (hu0, hv0)
    float invdx = dt / dx;
    float dh  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu = -invdx * ((fxhu[fx + 1u] - hu0[fx]) + (fyhu[i + nx] - fyhu[i]));
    float dhv = -invdx * ((fxhv[fx + 1u] - fxhv[fx]) + (fyhv[i + nx] - hv0[i]));

    if (p.rain != 0u) {
        // the rain, with losses (losses.py) the cell's share of it, n2[nx*ny + i]; the plain
        // expression below is kept as it was so a run without rain is computed exactly as before
        float rd = sf[S_RAIN] * dt;
        rd = p.rain == 2u ? rd * n2[p.nx * p.ny + i] : rd;
        hn = mf_add(vmax + 2u * mf_cells(p) + i, h0, dh + src[i] * dt / (dx * dx) + rd);
    } else {
        hn = h0 + dh + src[i] * dt / (dx * dx) + sf[S_RAIN] * dt;
    }
    hun = hu[i] + dhu;
    hvn = hv[i] + dhv;
    if (p.n_culv != 0u && src[i] < 0.0f && hn > 0.0f) {
        // a culvert inlet cell: the water drawn takes its share of the cell's momentum
        float hpre = hn - src[i] * dt / (dx * dx);
        float f = hn / hpre;
        hun *= f;
        hvn *= f;
    }

    if (hn <= 0.0f) {
        clip = -hn * dx * dx;
        if (p.rain != 0u) {
            vmax[2u * mf_cells(p) + i] = 0.0f;     // an empty cell has nothing left over
        }
        hn = 0.0f;
        hun = 0.0f;
        hvn = 0.0f;
    } else {
        // implicit Manning friction on the updated momentum (Boann 8.9.0): q solves
        // q = q* - dt g n^2 |q| q / h^(7/3) exactly, i.e. q = q* / cf with cf = (1 + sqrt(1 + 4a)) / 2,
        // a = g n^2 dt |u*| / h^(4/3). The old semi-implicit cf = 1 + a took the friction speed from
        // the predicted momentum q*, which over-damps whenever a is not small (thin films, long
        // steps): at steady state the friction came out 1 / (1 - a u / u*) times too strong.
        // Unconditionally stable as before. The momentum is kept down to a desingularisation floor
        // so the wet/dry front is not stalled
        float un = mf_vel(hun, hn);
        float vn = mf_vel(hvn, hn);
        float spd = sqrt(un * un + vn * vn);
        if (spd > 0.0f && hn > MF_HVEL) {
            float a = g * n2[i] * dt * spd / pow(hn, 4.0f / 3.0f);
            float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));   // = (1 + sqrt(1 + 4a)) / 2, no cancellation near 1
            hun /= cf;
            hvn /= cf;
        }
        if (p.n_bface != 0u && hn > MF_HVEL) {
            // pier drag of the cell's bridge faces (mf_bdrag), each component solved exactly as
            // the friction above: q = q* / ((1 + sqrt(1 + 4a)) / 2), a = dt k |u*|
            float e = z[i] + hn;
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
                float a = dt * kx * fabs(hun / hn);
                hun /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
            }
            if (ky > 0.0f) {
                float a = dt * ky * fabs(hvn / hn);
                hvn /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
            }
        }
    }
    }   // not a dry cell left alone
    if (ok[i] == 0) {
        hn = 0.0f; hun = 0.0f; hvn = 0.0f;
    }
    h[i] = hn;
    hu[i] = hun;
    hv[i] = hvn;

    float th = (p.t0 + sf[S_T] + dt) / 3600.0f;
    float vmagn = 0.0f;
    if (hn > MF_HVEL) {
        float un = mf_vel(hun, hn);
        float vn = mf_vel(hvn, hn);
        float cc = sqrt(g * hn);
        wcell = fmax(fabs(un) + cc, fabs(vn) + cc);
        vmagn = sqrt(un * un + vn * vn);
    }
    if (hn > p.dry) {                 // maxima and arrival on wet cells only (h > H_DRY = 1 mm, spec)
        if (hn > hmax[i]) {
            hmax[i] = hn;
            tmax[i] = th;
        }
        if (hn > p.arr_depth && arr[i] == MF_NODATA) {
            arr[i] = th;
        }
    }
    if (vmagn > vmax[i]) {
        vmax[i] = vmagn;
    }
    if (hn > p.dry) {
        float dv = hn * vmagn;
        uint j = mf_cells(p) + i;
        if (dv > vmax[j]) {
            vmax[j] = dv;
        }
    }
    }   // mf_on

    bool wet = hn > 0.0f;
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
            atomic_fetch_min_explicit((device atomic_uint*)(st + S_RMIN), rmin,
                                      memory_order_relaxed);
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_RMAX), rmax,
                                      memory_order_relaxed);
            atomic_fetch_min_explicit((device atomic_uint*)(st + S_CMIN), cmin,
                                      memory_order_relaxed);
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_CMAX), cmax,
                                      memory_order_relaxed);
        }
        if (cl > 0.0f) {
            atomic_fetch_add_explicit((device atomic_uint*)(st + S_CLIP),
                                      uint(cl / MF_FIX + 0.5f), memory_order_relaxed);
        }
    }
}

// one thread: close the one-stage step, as FV1's k_end_fv
kernel void k_end_fv2h(MF_ARGS_FV2) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    sf[S_T] = sf[S_T] + dt;
    st[S_STEPS] = st[S_STEPS] + 1u;
    sf[S_MINDT] = fmin(sf[S_MINDT], dt);
    sf[S_LASTDT] = dt;
    sf[S_VOUT] += mf_booked(st, S_QOUT, S_QOUT2, p.rain != 0u) * dt;
    if (st[S_QBIN] != 0u || st[S_QBIN2] != 0u) {
        // water-level inflow: booked as inflow (Qin, injected volume)
        float qb = mf_booked(st, S_QBIN, S_QBIN2, p.rain != 0u);
        sf[S_QIN] += qb;
        sf[S_VIN] += qb * dt;
    }
    st[S_WMAX] = st[S_WNEXT];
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

// One thread per shared cell (of links, or of one that may take more than half of it), after the
// faces: what the cell has for its links once its faces have taken and brought theirs (its second
// words, as m3/s). At the predictor that is what leaves none below empty, which the depth clip
// would fill with water, and at the corrector what leaves the whole step none below empty. Marks
// in S_LACK that they ask for more.
kernel void k_culv_room_fv2(MF_ARGS_FV2) {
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
    float w = st[S_STAGE] == 0u ? fmax(h[C], 0.0f) : h0[C] + h[C];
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
kernel void k_culv_draw_fv2(MF_ARGS_FV2) {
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

// The same for the one-stage step (solver fv2h; S_STAGE stays 0, so k_culv_room_fv2 looks at the whole
// step): what is settled is the step's flow.
kernel void k_culv_draw_fv2h(MF_ARGS_FV2) {
    if (gid.x != 0u || gid.y != 0u || st[S_LACK] == 0u) {
        return;
    }
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    mf_culvert_settle(src, cw, s_cell, blk, p);
    st[S_LACK] = 0u;
}

// One thread per link, once its draw is settled: its peak, what it asked for and what it was cut.
kernel void k_culv_book_fv2(MF_ARGS_FV2) {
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
