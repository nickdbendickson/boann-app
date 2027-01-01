// DamSafety shock-capturing flood kernels: a well-balanced, positivity-preserving finite-volume
// solver for the 2-D shallow-water equations, one GPU thread per cell or face. It is the
// companion of kernels_acc9.metal (the local-inertial / "acceleration" scheme): same buffers-as-numpy
// design, same fixed-point atomic reductions, same CPU build path, but it resolves hydraulic
// jumps and dam-break fronts instead of smoothing them.
//
// Numerics:
//   - conserved cell variables U = (h, hu, hv); bed z (relative to the lowest cell, float32 care);
//   - Audusse et al. (2004) hydrostatic reconstruction at each face: h*_L = max(0, eta_L - z_face),
//     h*_R = max(0, eta_R - z_face), z_face = max(z_L, z_R); velocities from the cell depth. This
//     is what keeps a lake at rest and keeps depths non-negative over a wet/dry front;
//   - HLLC approximate Riemann flux (Toro) with Einfeldt-style wave speeds; the tangential
//     momentum rides the contact (passive advection), which HLL would smear;
//   - the Audusse bed source (0.5 g (h^2 - h*^2)) added per face so still water stays still;
//   - forward Euler in time; dt = min(initial_tstep, cfl dx / max_cell(|u|+c, |v|+c)), cfl capped
//     at 0.45 for the 2-D explicit stability limit, computed on the GPU every step, at a point
//     source also from the depth its inflow reaches in the step (mf_src_dt, 16.0.2);
//   - domain edges use ghost cells (Boann 9 spec, "FV1, FV2 and DG2 edge rules"; see
//     mf_edge_face): closed = reflective wall; FREE = transmissive for OUTFLOW only (an inward
//     velocity is cut to 0, so no water enters from outside the model); HFIX / HVAR = a water-level
//     ghost from the outgoing Riemann invariant [Toro 2001];
//
// Compiled two ways, like the other Boann kernels: by Metal at run time on a Mac, and as C++ with
// mf_shim.h (cpu_kernels_fv.cpp) everywhere else. So: plain functions, B(i)/GID for the Metal
// attributes, metal:: math names <cmath> also has, simd_*/atomic_* the shim maps to serial code.
// Every kernel shares one argument list (MF_ARGS_FV) so one dispatcher serves all.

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
#define MF_CFL_CAP 0.45f         // 2-D explicit Godunov stability ceiling (per the sum of the
                                 // two directional CFLs staying under 1)
#define MF_HVEL 1.0e-6f          // depth below which a cell carries no velocity: a
#define MF_SLOPE_EPS 1.0e-6f     // FREE-edge normal-depth floor deadband: a surface flat to
//                                 within this slope has no drainage drive (sqrt(slope) ill-
//                                 conditioned as slope -> 0); below it the transmissive flux stands.
                                 // desingularisation floor, far finer than the 1 mm output "dry",
                                 // so a dam-break film's momentum is not thrown away at the front

// edges in Params.free_mask (FV1, FV2 and DG2 use the same bits)
#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u
#define MF_PART 16u     // some cells of a FREE side are not FREE (mf_free_x / mf_free_y)

// words of the state buffer (uint; the float ones are read through a float pointer). S_WMAX/S_WNEXT
// carry the max wave speed, not the max depth: the FV dt comes from |u|+c, not from sqrt(g h)
// alone.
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
#define S_RAIN 16      // float: rainfall rate this step (m/s), added to every valid cell (FV1)
#define S_RAIND 17     // float: rainfall depth added in this batch (m; x valid cells x dx^2 = m3)
#define S_TILES 18     // uint: 0 = every cell runs; 1 = the host turned the skip on (this batch's first redraw scans every cell); 2 = k_tgrow_fv has written ton (a later redraw may leave out a tile that was off)
#define S_LACK 23      // uint, atomic: 1: a shared cell lacks water for its links; 2: one did
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define S_QOUT2 21     // uint, atomic: where it rains, what S_QOUT's coarser unit leaves over (mf_book)
#define S_QBIN2 22     // uint, atomic: the same of S_QBIN
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f

// Dry-tile skip. The window is cut into MF_TILE x MF_TILE cell tiles. Every SKIP_CHUNK_FV steps
// (8, engine_fv.py) k_tclear_fv / k_tseed_fv / k_tgrow_fv mark the tiles that hold a seed and the
// MF_TILE_RING tiles around each. A seed is a cell whose (h, hu, hv) is not exactly 0, or a
// source cell. The skip is exact when all three of these hold, which is what
// tests/test_boann_fv_tiles.py checks bit for bit:
// 1. A cell that is exactly dry (h = hu = hv = 0) between dry cells stays exactly dry. A face
//    between two dry cells has HLLC states of zero depth and zero velocity, so its flux is 0,
//    and the bed source and friction are 0 at zero depth. The depth >= 0 clip stores +0, not
//    -0, so a cell the skip never writes (it stays +0) matches a cell the full window writes.
// 2. Water and numerical influence move at most one cell per step (one faces-and-cont sweep,
//    and a face reads only its two cells): R = 1. An unmarked tile is at least
//    MF_TILE * MF_TILE_RING + 1 = 9 cells from every seed, and 9 > 8 * 1.
// 3. Face fluxes are scratch. A face is computed when either cell beside it is on, so an on
//    cell's fluxes are rewritten by k_faces_fv before k_cont_fv reads them. An off cell is not
//    read.
// k_faces_fv and k_cont_fv still take part in every SIMD-group reduction with the value a dry
// cell gives (0 outflow, 0 wave speed, not wet, 0 clip), so the groups and the sums do not move.
// Only a group all of whose threads are idle returns ahead of them (MF_IDLE_RETURN, 17.1.2).
// Rain wets every cell: the host does not turn the skip on, and k_tgrow_fv would mark every tile.
// The host sets S_TILES to 1 once per batch, so the first redraw reads every cell (the window
// may have moved, and ton is not cleared between batches). k_tgrow_fv then sets S_TILES to 2,
// and a later redraw of the same batch does not re-read a cell whose tile was off. Thread
// (0, 0) still marks every source. k_tclear_fv still runs.
// Tiles of 8 cells since Boann 17.0.9 (16 before): the ring of dry cells that runs around a flood
// is half as wide. The result is the same bit for bit with any tile size the chunk fits.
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
// between two dry cells):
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
    uint n_culv;          // culverts (FV1; 0: none), see mf_culverts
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
    uint rain;            // 1: series n_series is a rainfall rate (m/s), added to every valid cell;
                          // 2: the same, times each cell's share n2[nx*ny + i] (rainfall losses)
                          // each step (FV1 only; matches the ACC engine). Was pad4.
    uint n_wl;            // water-level (HFIX / HVAR) edge faces, s_cell / s_series [n_src ..)
    uint n_bface;         // bridge faces (FV1, 10.11.0; 0: none), see mf_bface. Was src_cfl,
                          // never read by this family
    uint bbase;           // their block's offset in ser_q. Was advect, never read here
    uint n_zface;         // breakline crest faces (FV1, 11.1.0; 0: none), see mf_zface
    uint zbase;           // their block's offset in ser_q
    float visc3d;         // DG2's eddy viscosity (Boann 14.6.0); 0 here, keeps the layout
    float visc2d;
    uint ndep;            // Boann 14.6.0: where the depth-varying n grids start in n2 (0 = off; FV1, DG2)
};

// Buffer layout for the FV scheme (its own order, 0..27; Params at 28). fxs / fys hold each face's
// normal momentum flux + bed term for its + side cell (fxhu / fyhv hold the - side's; Boann 8.9.0).
// tseed and ton are the dry-tile skip (see MF_TILE): one uint per tile of the whole grid.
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

#define MF_ARGS_FV \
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
    device float* fxs B(24), \
    device float* fys B(25), \
    device uint* tseed B(26), \
    device uint* ton B(27), \
    constant Params& p B(28), \
    uint2 gid GID

struct F3 { float h, mn, mt; };   // flux: mass, normal momentum, tangential momentum

// -- helpers ------------------------------------------------------------------------------

// velocity from a discharge, desingularised so a near-dry film stays bounded (no 0/0)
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

inline float mf_mm(float a, float b) {          // minmod
    return (a * b <= 0.0f) ? 0.0f : ((fabs(a) < fabs(b)) ? a : b);
}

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

// -- breaklines (Boann quadtree design, phase Q1, 2026-12-07; breakline.py) ---------------------
//
// A breakline face carries a crest elevation (on the run's bed datum, like z). Where the crest
// stands above both cells, the face is reconstructed on the crest instead of on max(zL, zR):
// Audusse et al. (2004) with z_face = crest, h*_L = max(0, eta_L - crest), h*_R likewise, and the
// bed terms 1/2 g (h^2 - h*^2) on each side. A lake below the crest meets a wall (h* = 0); a lake
// above it stays at rest (equal h* on both sides). The surface reconstruction (mf_srm) is not used
// on a crest face: a crest is a step, not a resolved slope. Block of MF_ZBLK floats per crest face
// at ser_q[p.zbase], sorted by key = 2 f + axis (hi, lo, base 4096), then the crest and 0
// (below 0: minus the line's own weir coefficient, mf_crest_cap; above 0: a structure). The
// face's west / north cell carries ok bit 32 (x face) or 64 (y face).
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

// HLLC flux across a face, in the face-normal frame: the + side moves in +normal. hn is the
// normal velocity, ht the tangential one. Returns (mass, normal-momentum, tangential-momentum).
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
    if (dryL) {                       // dry left: the front runs into the dry bed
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
    // physical fluxes (normal frame)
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
    // contact speed sets which side's tangential velocity the mass carries
    float num = SL * hR * (hnR - SR) - SR * hL * (hnL - SL);
    float den = hR * (hnR - SR) - hL * (hnL - SL);
    float Sstar = (fabs(den) > 1.0e-12f) ? num / den : 0.5f * (SL + SR);
    f.h = Fh;
    f.mn = Fm;
    f.mt = Fh * (Sstar >= 0.0f ? htL : htR);
    return f;
}

// the crest's free-overflow cap (Boann 11.1.0, the ACC's a9_crest_cap on the HLLC flux): a face
// on a crest above both cells passes at most critical flow over a broad crest, q = C H^1.5 with H
// the upstream level over the crest (C = sqrt(g) (2/3)^1.5 = 1.705 m^0.5/s), drowned once the
// downstream head passes M H as q C H^1.5 min(1, s sqrt(1 - s) / (M sqrt(1 - M))), s = H_down / H.
// Where the HLLC mass flux runs downhill faster than that, the mass flux and both momentum fluxes
// are scaled by one ratio. It never raises a flux or turns one round; a lake at rest has no mass
// flux, so it stays at rest.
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
// counted in: a body of water held at a level feeds critical flow at most. The ghost takes the cell's
// velocity, so where the water ran off fast inside the grid (down to an open edge near by) each
// step's inflow was faster than the last, without end: 900 m of water after 20 s under a level along
// a 10 % slope (1 m deep at its top, 4 m at its foot), 23 m along a 0.2 % one. Onto flat dry ground a
// level fed 1.35 times the critical flow at first with n 0.03, twice with n 0.001. The price: the
// stage of a supercritical wave (HVAR) lets in critical flow only, and a dry basin fills later.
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

// whether the grid kernels' thread (gx, gy) of the window runs: always unless the host turned the
// dry-tile skip on; then only in a marked tile. A coordinate past the window (the closing face)
// belongs to the window's last cell.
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

// -- culverts (FV1; Boann culvert design, 2026-12-05, the ACC link of kernels_acc9.metal) --------
//
// A culvert takes water from an inlet patch of cells and gives it to an outlet patch, as a source
// rate (m3/s) in src that k_cont_fv adds with the face fluxes. Each step k_begin_fv reads the mean
// level of each end's level cells (wet cells only; the lowest bed when none is wet), looks Q up in
// the culvert's rating table (HDS-5, solved by culvert.py at load) and limits it as the ACC link
// does: equalisation when m > 0, relaxation over tau seconds, a draw of at most kcap of the giving
// patch's water. The giving cells give in proportion to their water and lose the momentum that
// water carried (k_cont_fv); the outlet cells get equal shares with no momentum (mass only, design
// candidate C2). Inputs, after the n_src point sources and n_wl water-level faces in s_cell:
// s_cell[n_src + n_wl] = the offset of the culvert block in ser_q, then one entry per culvert
// source (inlet / outlet / level cell, state word; culvert.kernel_pack) holding its cell. Each
// entry s has a float at src[mf_ctail(p) + s - (n_src + n_wl + 1)]: a patch cell's planned rate, a
// state word's value. Block of MF_CBLK floats per culvert: inv_up, inv_dn (relative to the bed
// datum), hwmax, dhmax forward, dhmax reverse, nh, nt, forward and reverse table offsets (from the
// block start), first inlet entry, inlet count, first outlet entry, outlet count, first state
// word, tau, kcap, m, first inlet level entry, count, first outlet level entry, count. State
// words: Q, eta_in, eta_out, |Q| max, eta_in max, eta_out max.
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

// one culvert's planned rate and state for this step. Split out of the old mf_culverts loop
// so the culverts run in parallel: this reads only the settled h / z and the culvert's own
// header, and writes only culvert k's own state words cw[s_st..s_st+6] and its patch entries' rates
// cw[s] (each entry belongs to one culvert). It never touches a patch cell's src or the inflow sum,
// which mf_culvert_apply books serially so two culverts sharing a cell settle the same every run.
// k_begin_fv (CPU) calls this for k = 0..n_culv in order, then mf_culvert_apply; on the GPU it is
// the n_culv-thread k_culv_rate kernel and mf_culvert_apply the one-thread k_culv_apply kernel.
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

// -- kernels --------------------------------------------------------------------------------

// one thread: the step's dt from the CFL condition (max wave speed over the window) and the
// source rates at the start of the step
// -- bridges (FV1; Boann culvert and bridge design, 2026-12-05; bridge.py; 10.11.0, the ACC rules
// of kernels_acc9.metal in finite-volume form) -----------------------------------------------------
//
// A bridge face is an interior face the bridge's upstream deck edge crosses. It keeps its HLLC flux
// and takes
//   - pier drag below the low chord: each of the face's two cells loses normal momentum at the rate
//     Cd beta' |u| hu / (4 dx) (implicit, k_cont_fv), so the two together lose the head
//     Cd beta' V^2 / 2g across the face (beta': the piers' share of the opening times the share of
//     the cell's depth below the chord);
//   - rules 2 only: once the upstream energy level (level + the upstream cell's velocity head)
//     passes the low chord, the face's mass flux running from the higher level to the lower is
//     capped at flow through the opening under the deck less the piers (free sluice, or submerged
//     orifice once the tailwater is above the low chord) plus weir flow over the deck (drowned
//     past the modular limit M), all on the energy level (11.0.0). A capped face carries the capped mass flux, its momentum
//     at the upstream face velocity, and each side's own hydrostatic push, as at a wall: the deck
//     takes the difference. The cap never raises a flux or turns one round.
// Block of MF_BBLK floats per bridge face at ser_q[p.bbase], as bridge.kernel_pack (levels on the
// run's bed datum): key hi, key lo (key = 2 f + axis, base 4096), low chord, deck top, beta, pier
// Cd, Cd free, Cd submerged, weir C, M, rules, bridge index. The face's west / north cell carries ok
// bit 8 (x face) or 16 (y face).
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

// -- weirs, roads and gates (FV1; Boann 13.4.0; structure.py, the ACC's a9_structure in finite-
// volume form) ----------------------------------------------------------------------------------
//
// A structure face is a crest face (mf_zface) whose word 3 is 1 + its structure's row in the law
// block after the crest entries (MF_SBLK floats: kind 1 weir / 2 gate, C, Cc, Cs, Villemonte n,
// the gate's opening series, w = the structure's share of the face, pad). The face is
// reconstructed on its crest or sill (the face bed when that is higher; Audusse as breaklines)
// and its mass flux is the law, from the higher level to the lower (weir: C H^1.5 drowned by
// Villemonte, linear from Hd / H = 0.95; gate: the sill weir while the lip is clear of the water,
// else the smaller of it and the free sluice / submerged gate law; H on the upstream energy
// level). The face carries that mass flux, its momentum at the giving cell's face
// velocity on the giving side and on the other at the jet's (over the crest or through the
// opening, but no slower than the receiving cell's depth carries it: a drowned jet spreads into
// the pool), and each side's own hydrostatic push, as at a wall: the structure takes the
// difference.
// A closed gate is a wall.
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

// FREE-edge outflow floor: the Manning normal-depth velocity of the edge cell's depth, on the
// smaller of the water-surface fall and the bed fall to the edge cell from the cell one step
// inward, so a flooded basin that decelerates into a FREE boundary still drains instead of
// ponding. 0 when either does not fall outward, and at an established outflow the cell's own
// velocity already exceeds it, so the transmissive outflow is only ever raised, never cut.
// Boann 14.0.0: the bed fall caps it. On the surface fall alone the floor fed itself: it drained
// the edge cell, which steepened the surface into it, which raised the floor, until the edge cell
// held a few cm moving at 20 m/s and the momentum it carried out backed the river up behind it
// (a 200 m channel at normal depth 1.42 m stood at 2.6 m at 2 m cells, 4.6 m at 1 m).
// Boann 17.0.5: mf_edge_face holds it at the wave speed sqrt(g h), as FV2's does since 16.1.9. Faster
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

// The step for a cell that a point source fills (kernels_fv2.metal's mf_src_dt, word for word; here
// since 16.0.2). S_WMAX knows only the water already there, so on dry ground a step used to be
// initial_tstep long whatever the inflow, and the whole step's inflow stood up in the source cell:
// the cell's peak, and the wave that ran off it, were too high, and the cell could drain below 0
// in the next step, where the depth clip made water. Where the step would more than double the
// cell's depth, the wave speed of the depth it ends at counts too:
// dt (un + sqrt(g (hc + r dt))) <= cfl dx, r = q / dx^2, un the cell's larger |velocity component|.
// A source in water it does not double (an established flow) leaves the step alone.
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

kernel void k_begin_fv(MF_ARGS_FV) {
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
            dt = mf_src_dt(dt, src[e], he, un, cfl, p.dx, p.g);
        }
        // on a steep FREE edge the outflow speed counts too: at the most depth the step can reach,
        // and at the depth already there, which an inflow that falls or stops leaves behind. Without
        // friction there is no such speed (its floor of n^2 would stop the run)
        float fall = mf_src_fall(z, ok, e, p);
        if (fall > 0.0f && n2[e] > 1.0e-8f) {
            if (src[e] > 0.0f) {
                float hr = he + src[e] * dt / (p.dx * p.dx);
                un = fmax(un, mf_free_und(0.0f, fall, hr, n2[e], p.dx, 0.0f, fall));
                dt = mf_src_dt(dt, src[e], he, un, cfl, p.dx, p.g);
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

// one domain-edge face, built from the spec's ghost table and solved with the interior HLLC flux,
// the ghost on the outward side. lev: the face's water level (> MF_WL_CUT on an HFIX / HVAR face);
// fr: the edge is FREE (else closed); hi, un, ut, zi, n2i: the edge cell (grid-axis velocities);
// etain, zin: the surface and bed of the cell one step inward, has_in false on a one-cell-wide
// grid; sgn: the outward sign; dx: centre to centre to the inward cell; cs: the edge cell's size.
// The flux is in grid axes. qout / qin collect the volume rate per unit width that leaves / enters
// through the face (FREE and water-level faces; a closed face passes none).
// FREE (Boann 14.0.0): the ground and the water go on past the edge. The ghost stands one cell
// out on a bed that keeps the fall from the inward cell to the edge cell (no fall where the bed
// rises outward, so a high last cell never builds a sill); its surface falls by that much or by
// the surface's own fall into the edge cell, whichever is more (so a pool against an edge whose
// ground falls away drains, and so does water running off a flat or rising edge); it carries the
// edge cell's velocity, the outward part raised to the floor (mf_free_und). The face is then
// solved like an interior face (mf_srm, its bed term to the edge cell), so in uniform flow the
// edge passes exactly what an interior face does and a river leaves the grid at normal depth. It once copied the edge cell onto its own
// bed: each interior face of a sloping reach left a little more than that edge passed (the
// interior face's surface-step bed term), so the river backed up about 5 % over the last cells.
// An inward flux is never taken: a face that would draw water in is a wall.
inline F3 mf_edge_face(float lev, bool fr, bool has_in, float etain, float zin, float zi,
                       float hi, float un, float ut, float n2i, float sgn, float dx, float cs,
                       float g, thread float* qout, thread float* qin) {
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
        // the bed and the surface fall outward over one cell (<= 0): the ghost's bed keeps the
        // bed's fall, its surface the larger of the two falls
        float dzo = has_in ? fmin(zi - zin, 0.0f) * (cs / dx) : 0.0f;
        float deo = has_in ? fmin(zi + hi - etain, 0.0f) * (cs / dx) : 0.0f;
        float zg = zi + dzo;
        float hg = fmax(hi + fmin(deo - dzo, 0.0f), 0.0f);
        float mg = sgn * dzo;              // the edge cell's and the ghost's bed slope, + axis
        float fq = mf_froude(un, ut, hi, un, ut, hg, g);
        SRM s = sgn > 0.0f ? mf_srm(zi, hi, zg, hg, mg, mg, fq, g)
                           : mf_srm(zg, hg, zi, hi, mg, mg, fq, g);
        fl = mf_hllc(s.sL, un, ut, s.sR, un, ut, g);
        float qo = sgn > 0.0f ? fl.h : -fl.h;
        if (qo >= 0.0f) {
            fl.mn += sgn > 0.0f ? s.bL : s.bR;    // the edge cell's bed term rides the flux
            *qout += qo;
            return fl;
        }
        gq = mf_ghost_wall(hi, un, ut);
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

kernel void k_ndep_fv(MF_ARGS_FV) {
    device float* sf = (device float*)st;
    if (p.ndep == 0u || sf[S_DT] <= 0.0f || gid.x >= p.wc || gid.y >= p.wr) {
        return;
    }
    uint i = (p.r0 + gid.y) * p.nx + p.c0 + gid.x;
    device const float* g = n2 + p.ndep;
    if (g[i] < 0.0f) {
        return;
    }
    float n = mf_ndep_n(g, i, p.nx * p.ny, h[i]);
    ((device float*)n2)[i] = n * n;
}

// every face of the window: HLLC flux of the hydrostatically reconstructed states. Thread (x, y)
// owns the x-face (row r0+y, face col c0+x) when y < wr, and the y-face (face row r0+y, col c0+x)
// when x < wc. Domain-edge faces use a ghost cell (transmissive if FREE, else a reflecting wall)
// and add their outward mass flux to the batch's edge outflow.
kernel void k_faces_fv(MF_ARGS_FV) {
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
    float dry = p.dry;
    float outflow = 0.0f;
    float wlin = 0.0f;               // water in through a water-level edge
    // an off face writes nothing: it is far from water, so the flux it would write is 0, which
    // is what the buffers already hold (see MF_TILE). The reduction below still sees 0, unless
    // the thread's whole group is idle and returns here.
    const bool on = mf_on(st, ton, gid.x, gid.y, p);
    bool xon = mf_face_x(on, st, ton, gid.x, gid.y, p);
    bool yon = mf_face_y(on, st, ton, gid.x, gid.y, p);
    MF_IDLE_RETURN(!xon && !yon)

    if (xon) {                        // x-face at (row r, face column c), 0..nx
        uint f = r * (nx + 1u) + c;
        uint fm = mf_free_x(ok, r, p);       // this row's FREE sides
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        float bxL = 0.0f, bxR = 0.0f;        // bed terms (interior faces only; 0 at walls and edges)
        if (c > 0u && c < nx) {       // interior face between l and rr
            uint l = r * nx + c - 1u;
            uint rr = l + 1u;
            if (ok[l] != 0 && ok[rr] != 0 && !MF_DRY_EXIT(h[l] <= 0.0f && h[rr] <= 0.0f && (ok[l] & (MF_OK_CX | MF_OK_BX)) == 0u)) {
                float zl = z[l], zr = z[rr];
                // each cell's minmod bed slope along x (0 next to the edge or NoData)
                float mL = (c >= 2u && ok[l - 1u] != 0) ? mf_mm(zl - z[l - 1u], zr - zl)
                          : (c == 1u && (fm & MF_W) != 0u) ? fmax(zr - zl, 0.0f) : 0.0f;
                float mR = (c + 1u < nx && ok[rr + 1u] != 0) ? mf_mm(zr - zl, z[rr + 1u] - zr)
                          : (c + 1u == nx && (fm & MF_E) != 0u) ? fmin(zr - zl, 0.0f) : 0.0f;
                float uL = mf_vel(hu[l], h[l]);
                float vL = mf_vel(hv[l], h[l]);
                float uR = mf_vel(hu[rr], h[rr]);
                float vR = mf_vel(hv[rr], h[rr]);
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[l], f, 0u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zl, zr);
                SRM s = crest ? mf_crest(zl, h[l], zr, h[rr], zc, g)
                              : mf_srm(zl, h[l], zr, h[rr], mL, mR,
                                       mf_froude(uL, vL, h[l], uR, vR, h[rr], g), g);
                fl = mf_hllc(s.sL, uL, vL, s.sR, uR, vR, g);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                if (sface) {
                    // a weir, road or gate face (13.4.0): on its crest / sill, the law's flux
                    float zs = fmax(zc, fmax(zl, zr));
                    s = mf_crest(zl, h[l], zr, h[rr], zs, g);
                    uint l2 = (c >= 2u && ok[l - 1u] != 0) ? l - 1u : l;
                    uint r2 = (c + 1u < nx && ok[rr + 1u] != 0) ? rr + 1u : rr;
                    BF sf2 = mf_structure(ser_q, zo, zs, s.sL, s.sR, s.bL, s.bR, h[l], h[rr], vL,
                                          vR, z[l2] + h[l2], z[r2] + h[r2],
                                          mf_vel(hu[l2], h[l2]), mf_vel(hu[r2], h[r2]),
                                          mf_vel(hv[l2], h[l2]), mf_vel(hv[r2], h[r2]), h[l2],
                                          h[r2], g, p.t0 + ((device float*)st)[S_T], ser_off,
                                          ser_t, p);
                    fl.h = sf2.h; fl.mn = sf2.mn; fl.mt = sf2.mt; s.bL = sf2.bL; s.bR = sf2.bR;
                } else if (crest) {
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zl + h[l], zr + h[rr], zc, ser_q[zo + 3u]);
                    float pu = mf_crest_push(q0, fl.h, zl + h[l], zr + h[rr], zc, ser_q[zo + 3u], g);
                    if (fl.h > 0.0f) { s.bL += pu; pL = pu; } else { s.bR += pu; pR = pu; }
                }
                bxL = s.bL;
                bxR = s.bR;
                if (p.n_bface != 0u && (ok[l] & MF_OK_BX) != 0u) {
                    uint bo = mf_bface(ser_q, f, 0u, p);
                    if (bo != MF_NOFACE) {
                        BF bf = mf_bridge_cap(ser_q, bo, zl + h[l], zr + h[rr],
                                              crest ? zc : fmax(zl, zr), s.sL,
                                              s.sR, vL, vR, g, fl, bxL, bxR, h[l], h[rr], uL, uR);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt; bxL = bf.bL; bxR = bf.bR;
                    }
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
            uint i = west ? r * nx : r * nx + nx - 1u;
            if (ok[i] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + (west ? r : ny + r)] : MF_WL_NONE;
                float hi = h[i];
                uint jn = nx > 1u ? (west ? i + 1u : i - 1u) : i;   // one step inward
                fl = mf_edge_face(lev, (fm & (west ? MF_W : MF_E)) != 0u, nx > 1u,
                                  z[jn] + h[jn], z[jn], z[i], hi, mf_vel(hu[i], hi),
                                  mf_vel(hv[i], hi), n2[i], west ? -1.0f : 1.0f, p.dx, p.dx, g,
                                  &outflow, &wlin);
            }
        }
        fxh[f] = fl.h;
        fxhu[f] = fl.mn + bxL;       // normal = x-momentum, as the - side (left) cell sees it
        fxs[f] = fl.mn + bxR;        // ... and as the + side (right) cell sees it
        fxhv[f] = fl.mt;             // tangential = y-momentum
    }

    if (yon) {                        // y-face at (face row r, col c), 0..ny. Normal = y (south +).
        uint f = r * nx + c;
        uint fm = mf_free_y(ok, c, p);       // this column's FREE sides
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        float byU = 0.0f, byD = 0.0f;        // bed terms (interior faces only; 0 at walls and edges)
        if (r > 0u && r < ny) {
            uint u = (r - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0 && !MF_DRY_EXIT(h[u] <= 0.0f && h[d] <= 0.0f && (ok[u] & (MF_OK_CY | MF_OK_BY)) == 0u)) {
                float zu = z[u], zd = z[d];
                // each cell's minmod bed slope along +y (south; 0 next to the edge or NoData)
                float mU = (r >= 2u && ok[u - nx] != 0) ? mf_mm(zu - z[u - nx], zd - zu)
                          : (r == 1u && (fm & MF_N) != 0u) ? fmax(zd - zu, 0.0f) : 0.0f;
                float mD = (r + 1u < ny && ok[d + nx] != 0) ? mf_mm(zd - zu, z[d + nx] - zd)
                          : (r + 1u == ny && (fm & MF_S) != 0u) ? fmin(zd - zu, 0.0f) : 0.0f;
                // normal velocity is +y (toward larger row index = south); tangential is +x
                float nU = mf_vel(hv[u], h[u]);
                float tU = mf_vel(hu[u], h[u]);
                float nD = mf_vel(hv[d], h[d]);
                float tD = mf_vel(hu[d], h[d]);
                float pL = 0.0f, pR = 0.0f;   // an own-C crest's push in the bed terms
                uint zo = mf_zfind(ser_q, ok[u], f, 1u, p);
                float zc = zo != 0xFFFFFFFFu ? ser_q[zo + 2u] : MF_NOCREST;
                bool crest = zc > fmax(zu, zd);
                SRM s = crest ? mf_crest(zu, h[u], zd, h[d], zc, g)
                              : mf_srm(zu, h[u], zd, h[d], mU, mD,
                                       mf_froude(nU, tU, h[u], nD, tD, h[d], g), g);
                fl = mf_hllc(s.sL, nU, tU, s.sR, nD, tD, g);
                bool sface = zo != 0xFFFFFFFFu && ser_q[zo + 3u] > 0.5f;
                if (sface) {
                    // a weir, road or gate face (13.4.0): on its crest / sill, the law's flux
                    float zs = fmax(zc, fmax(zu, zd));
                    s = mf_crest(zu, h[u], zd, h[d], zs, g);
                    uint u2 = (r >= 2u && ok[u - nx] != 0) ? u - nx : u;
                    uint d2 = (r + 1u < ny && ok[d + nx] != 0) ? d + nx : d;
                    BF sf2 = mf_structure(ser_q, zo, zs, s.sL, s.sR, s.bL, s.bR, h[u], h[d], tU,
                                          tD, z[u2] + h[u2], z[d2] + h[d2],
                                          mf_vel(hv[u2], h[u2]), mf_vel(hv[d2], h[d2]),
                                          mf_vel(hu[u2], h[u2]), mf_vel(hu[d2], h[d2]), h[u2],
                                          h[d2], g, p.t0 + ((device float*)st)[S_T], ser_off,
                                          ser_t, p);
                    fl.h = sf2.h; fl.mn = sf2.mn; fl.mt = sf2.mt; s.bL = sf2.bL; s.bR = sf2.bR;
                } else if (crest) {
                    float q0 = fl.h;
                    fl = mf_crest_cap(fl, zu + h[u], zd + h[d], zc, ser_q[zo + 3u]);
                    float pu = mf_crest_push(q0, fl.h, zu + h[u], zd + h[d], zc, ser_q[zo + 3u], g);
                    if (fl.h > 0.0f) { s.bL += pu; pL = pu; } else { s.bR += pu; pR = pu; }
                }
                byU = s.bL;
                byD = s.bR;
                if (p.n_bface != 0u && (ok[u] & MF_OK_BY) != 0u) {
                    uint bo = mf_bface(ser_q, f, 1u, p);
                    if (bo != MF_NOFACE) {
                        BF bf = mf_bridge_cap(ser_q, bo, zu + h[u], zd + h[d],
                                              crest ? zc : fmax(zu, zd), s.sL,
                                              s.sR, tU, tD, g, fl, byU, byD, h[u], h[d], nU, nD);
                        if (bf.h != fl.h) { bf.bL -= pL; bf.bR -= pR; }   // the cap has the push
                        fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt; byU = bf.bL; byD = bf.bR;
                    }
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
            uint i = north ? c : (ny - 1u) * nx + c;
            if (ok[i] != 0) {
                float lev = p.n_wl != 0u ? src[mf_cells(p) + 2u * ny + (north ? c : nx + c)] : MF_WL_NONE;
                float hi = h[i];
                uint jn = ny > 1u ? (north ? i + nx : i - nx) : i;   // one step inward
                fl = mf_edge_face(lev, (fm & (north ? MF_N : MF_S)) != 0u, ny > 1u,
                                  z[jn] + h[jn], z[jn], z[i], hi, mf_vel(hv[i], hi),
                                  mf_vel(hu[i], hi), n2[i], north ? -1.0f : 1.0f, p.dx, p.dx, g,
                                  &outflow, &wlin);
            }
        }
        fyh[f] = fl.h;
        fyhu[f] = fl.mt;             // tangential = x-momentum
        fyhv[f] = fl.mn + byU;       // normal = y-momentum, as the - side (north) cell sees it
        fys[f] = fl.mn + byD;        // ... and as the + side (south) cell sees it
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

// every cell of the window: finite-volume update with the Audusse bed source, friction, the
// depth >= 0 clip, the running maxima, and the next step's max wave speed.
kernel void k_cont_fv(MF_ARGS_FV) {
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
    // the bed source is already in the normal momentum fluxes, per side (k_faces_fv, mf_srm): the
    // cell is the - side of its right / south face (fxhu, fyhv) and the + side of its left / north
    // face (fxs, fys)
    float invdx = dt / dx;
    float dh  = -invdx * ((fxh[fx + 1u] - fxh[fx]) + (fyh[i + nx] - fyh[i]));
    float dhu = -invdx * ((fxhu[fx + 1u] - fxs[fx]) + (fyhu[i + nx] - fyhu[i]));
    float dhv = -invdx * ((fxhv[fx + 1u] - fxhv[fx]) + (fyhv[i + nx] - fys[i]));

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

// one thread: close the step
kernel void k_end_fv(MF_ARGS_FV) {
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

// one thread per culvert: plan its rate and state for this step (mf_culvert_rate). Runs after
// k_begin_fv has published dt and cleared the patch src, and before k_culv_apply books the
// sources. The culverts read only the settled h / z, so they are independent and parallel.
kernel void k_culv_rate(MF_ARGS_FV) {
    if (gid.x >= p.n_culv) {
        return;
    }
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    mf_culvert_rate(z, h, src, s_cell, ser_q, dt, p, gid.x);
}

// one thread: book every culvert's planned patch sources into src in deck order and add their
// inflow to Vin (mf_culvert_apply), after k_culv_rate. Serial so a cell two culverts share and
// the booked inflow stay bit-for-bit, matching the old in-k_begin_fv loop.
kernel void k_culv_apply(MF_ARGS_FV) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    sf[S_VIN] += mf_culvert_apply(src, s_cell, ser_q, p) * dt;
}

// One thread per shared cell (of links, or of one that may take more than half of it), after the
// faces: what the cell has for its links once its faces have taken and brought theirs (its second
// words, as m3/s). Marks in S_LACK that they ask for more.
kernel void k_culv_room(MF_ARGS_FV) {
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
    float w = fmax(h[C], 0.0f);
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
kernel void k_culv_draw(MF_ARGS_FV) {
    if (gid.x != 0u || gid.y != 0u || st[S_LACK] == 0u) {
        return;
    }
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    mf_culvert_settle(src, cw, s_cell, blk, p);
    st[S_LACK] = 0u;
}

// One thread per link, once its draw is settled: its peak, what it asked for and what it was cut.
kernel void k_culv_book(MF_ARGS_FV) {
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
// The host runs these three, in this order, before the first step of every chunk when it turns
// the skip on (st[S_TILES] = 1). Grid: k_tclear_fv / k_tgrow_fv one thread per tile of the window,
// k_tseed_fv one per window cell.

kernel void k_tclear_fv(MF_ARGS_FV) {
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    if (gid.x < ntx && gid.y < nty) {
        tseed[gid.y * ntx + gid.x] = 0u;
    }
}

// a window cell is a seed when h, hu or hv is not exactly 0; thread (0, 0) also marks the sources.
// S_TILES == 1 (the host, once per batch) reads every cell. S_TILES == 2 reads a cell only when
// its tile was on. ton still holds that map here, because only k_tgrow_fv writes it and that
// kernel runs after this one.
kernel void k_tseed_fv(MF_ARGS_FV) {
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

// a tile runs when it, or a tile within MF_TILE_RING of it, holds a seed (or it rains)
kernel void k_tgrow_fv(MF_ARGS_FV) {
    uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE;
    uint nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    if (gid.x >= ntx || gid.y >= nty) {
        return;
    }
    uint on = p.rain != 0u ? 1u : 0u;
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
        st[S_TILES] = 2u;   // after ton is written; the next redraw of this batch may trust it
    }
}
