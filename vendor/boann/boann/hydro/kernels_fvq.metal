// Boann quadtree FV1 kernels (quadtree design, phase Q2, 2026-12-07): the HLLC finite-volume
// scheme of kernels_fv.metal on the leaf cells of a static block quadtree (qtmesh.py), one thread
// per face and one per cell. The face's flux, its surface reconstruction / Audusse bed terms, the
// breakline crest, the edge ghosts and the cell's friction are the uniform FV1's own functions,
// copied below word for word (test_boann_fvq.py checks the copies against kernels_fv.metal), so a
// mesh whose leaves are all fine cells gives the uniform FV1's answer.
//
// What the quadtree adds:
//   - cells of 1, 2, 4 or 8 fine cells a side, faces listed once with their two cells (L west /
//     north, R east / south) and their length; a cell sums each side's faces weighted by
//     face length / cell side. Each face's flux leaves one cell and enters the other, so the mass
//     is conserved to rounding (the refluxing of Berger & Colella 1989 is built in);
//   - the surface reconstruction's bed slopes only where L, R and the cells behind and ahead
//     have one size; at a level jump the face is Audusse et al. (2004) alone;
//   - one global step: dt = cfl * dx / max over cells of (wave speed / cell side in fine cells),
//     so a coarse cell's CFL is its own (local time stepping comes later, phase Q7); at a point
//     source also from the depth its inflow reaches in the step (mf_src_dt, 16.0.2).
// Culverts (Boann 12.4.0): kernels_fv.metal's culvert link, its patch and level cells kept fine.
// Not on the quadtree yet (engine_fvq.py refuses them): bridges, water-level edges, in-terrain
// breach.
//
// Compiled like the other Boann kernels: by Metal at run time, as OpenCL C through ocl_shim.h,
// and as C++ with mf_shim.h (cpu_kernels_fvq.cpp). One argument list (MF_ARGS_FVQ) for every
// kernel; 1-D lists run on a 2-D grid of p.gw threads a row (index = row * gw + column).

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#define MF_CFL_CAP 0.45f
#define S_T 0          // float: time since the batch started (s)
#define S_DT 1         // float: this step's dt (0 = the batch already reached its end time)
#define S_WMAX 2       // uint (float bits): max of wave speed / cell side (fine cells) now
#define S_WNEXT 3      // uint (float bits), atomic: the same after this step
#define S_VIN 4        // float: volume injected by the sources in this batch (m3)
#define S_VOUT 5       // float: volume out through the free edges in this batch (m3)
#define S_CLIP 6       // uint, atomic: volume the depth >= 0 clip added in this batch (MF_FIX m3)
#define S_STEPS 7      // uint: steps taken in this batch
#define S_MINDT 8      // float: shortest dt in this batch
#define S_QIN 13       // float: inflow of the sources this step (m3/s)
#define S_QOUT 14      // uint, atomic: outflow through the free edges this step (MF_FIX m3/s)
#define S_LASTDT 15    // float: dt of the last step taken
#define S_RAIN 16      // float: rainfall rate this step (m/s)
#define S_RAIND 17     // float: rainfall depth added in this batch (m)
#define S_LACK 23      // uint, atomic: 1: a shared cell lacks water for its links; 2: one did
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define S_QOUT2 21     // uint, atomic: where it rains, what S_QOUT's coarser unit leaves over (mf_book)
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f

#define QT_NONE 0xFFFFFFFFu
#define QT_PAST 0xFFFFFFFEu   // fnb of an interior face: the cell behind L / ahead of R is past the grid's edge (engine_fvq)
#define QT_IN 0u       // face kinds (qtmesh.K_*)
#define QT_WALL_L 1u   // NoData on the R side
#define QT_WALL_R 2u   // NoData on the L side
#define QT_EDGE_L 3u   // grid edge east / south of its cell (the cell is L)
#define QT_EDGE_R 4u   // grid edge west / north of its cell (the cell is R)

struct Params {
    uint nc;              // leaf cells
    uint nf;              // faces
    uint gw;              // threads a row of the dispatch grid
    uint free_mask;       // FREE edges (MF_N / MF_S / MF_E / MF_W)
    uint n_src;
    uint n_series;
    uint clip_end;
    uint rain;            // 1: series n_series is a rainfall rate (m/s); 2: and rainfall losses
                          // (losses.py; Boann 13.7.0): n2[nc + i] is leaf i's share of the rain
    uint n_culv;          // culverts (Boann 12.4.0; 0: none), see mf_culverts
    uint skip;            // 1: dry-tile skip (Boann 13.7.0): only faces and cells of tiles with
                          // tsk[tile] != 0 run; k_cont marks tsk[nt + tile] where a cell holds
                          // water; tsk[2 nt + cell] is the cell's tile
    uint nt;              // tiles (the quadtree's 16 x 16-fine-cell blocks)
    uint n_bface;         // bridge faces (Boann 13.9.0; 0: none), see mf_bface; keys on the
                          // quadtree face index, both cells of a bridge face fine
    uint bbase;           // where the bridge block starts in ser_q
    float dx;             // fine cell size (m)
    float dt0;
    float alpha;          // CFL factor (capped at MF_CFL_CAP)
    float g;
    float dry;
    float arr_depth;
    float t0;
    float t_end;
};

#define MF_ARGS_FVQ \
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
    device const float* cs B(10), \
    device const uint* s_cell B(11), \
    device const uint* s_series B(12), \
    device const uint* ser_off B(13), \
    device const float* ser_t B(14), \
    device const float* ser_q B(15), \
    device uint* cursor B(16), \
    device uint* st B(17), \
    device float* fh B(18), \
    device float* fml B(19), \
    device float* fmr B(20), \
    device float* ft B(21), \
    device const uint* fcell B(22), \
    device const uint* fnb B(23), \
    device const uint* finfo B(24), \
    device const float* flen B(25), \
    device const float* fzc B(26), \
    device const uint* coff B(27), \
    device const uint* cface B(28), \
    device uint* tsk B(29), \
    constant Params& p B(30), \
    uint2 gid GID

// -- copied word for word from kernels_fv.metal (test_boann_fvq.py checks it) -----------------
#define MF_NODATA (-9999.0f)
#define MF_TEPS 1.0e-3f
#define MF_HVEL 1.0e-6f          // depth below which a cell carries no velocity: a
#define MF_SLOPE_EPS 1.0e-6f     // FREE-edge normal-depth floor deadband: a surface flat to
#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u
#define MF_SRM_D0 3.0f
#define MF_SRM_D1 6.0f
#define MF_SRM_F0 0.05f
#define MF_SRM_F1 0.1f
#define MF_WL_NONE (-1.0e30f)
#define MF_WL_CUT (-1.0e29f)        // a slot above this holds a level

struct F3 { float h, mn, mt; };   // flux: mass, normal momentum, tangential momentum
struct SRM { float sL, sR, bL, bR; };
struct Gh { float h, un, ut; };   // ghost depth, normal velocity, tangential velocity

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
// counted in (mf_ghost_level in kernels_fv.metal tells why). This solver takes no levels yet.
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

// -- end of the copy ----------------------------------------------------------------------------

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
//
// On the quadtree (Boann 12.4.0) every culvert patch and level cell is a fine leaf
// (engine_fvq.py keeps them fine), so the culvert functions below are kernels_fv.metal's word for
// word; only where the culvert entries start in s_cell and their floats in src differ: s_cell =
// [point sources, the culvert block's offset in ser_q, culvert entries], src = [one rate per leaf,
// one float per culvert entry].
inline uint mf_cbase(constant Params& p) { return p.n_src + 1u; }
inline uint mf_ctail(constant Params& p) { return p.nc; }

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

inline float mf_patch_depth(device const float* h, device const uint* s_cell, uint s0, uint n) {
    float w = 0.0f;
    for (uint s = s0; s < s0 + n; ++s) {
        w += fmax(h[s_cell[s]], 0.0f);
    }
    return w;
}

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

// -- end of the culvert copy ----------------------------------------------------------------------

// one side of a cell: the sum over its faces of a[face] x face length / cell side
inline float qt_side(device const float* a, device const uint* cface, device const float* flen,
                     uint s0, uint s1, float len) {
    uint f = cface[s0];
    float acc = a[f] * (flen[f] / len);
    for (uint j = s0 + 1u; j < s1; ++j) {
        f = cface[j];
        acc += a[f] * (flen[f] / len);
    }
    return acc;
}

// -- copied word for word from kernels_fv.metal (test_boann_fvq.py checks it): bridges ----------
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

// the dry-tile skip (Boann 13.7.0): whether a cell's tile runs this chunk. A tile off holds no
// water and none can reach it before the host redraws the tiles (engine_fvq.Engine.redraw), so
// its cells and the faces between two of them would change nothing.
inline bool qt_on(device const uint* tsk, uint c, constant Params& p) {
    return c != QT_NONE && tsk[tsk[2u * p.nt + c]] != 0u;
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

// The steepest bed slope into cell e from its inward neighbour across the grid's FREE edges, 0 where
// it has none: water leaves such a cell at the floor speed (mf_free_und), which on steep ground is
// several times its wave speed. A source there whose step did not count it filled the cell in one
// step and drained it below 0 in the next, over and over, and the depth clip made water: up to as
// much as went in.
inline float mf_src_slope(device const float* z, device const float* cs, device const uint* fcell,
                          device const uint* fnb, device const uint* finfo, device const uint* coff,
                          device const uint* cface, uint e, constant Params& p) {
    float s = 0.0f;
    for (uint j = coff[4u * e]; j < coff[4u * e + 4u]; ++j) {
        uint k = cface[j];
        uint info = finfo[k];
        bool xa = (info & 1u) == 0u;
        uint kind = info >> 1;
        if (kind != QT_EDGE_L && kind != QT_EDGE_R) continue;
        bool cl = kind == QT_EDGE_L;
        uint side = xa ? (cl ? MF_E : MF_W) : (cl ? MF_S : MF_N);
        uint jn = fnb[2u * k + (cl ? 0u : 1u)];
        if ((p.free_mask & side) != 0u && jn != QT_NONE) {
            s = fmax(s, (z[jn] - z[e]) / (0.5f * (cs[e] + cs[jn])));
        }
    }
    return s;
}

kernel void k_begin_fvq(MF_ARGS_FVQ) {
    device float* sf = (device float*)st;
    float t = sf[S_T];
    float rem = p.t_end - t;
    if (!(rem > MF_TEPS)) {
        sf[S_DT] = 0.0f;
        return;
    }
    float wm = as_type<float>(st[S_WMAX]);
    float cfl = fmin(p.alpha, MF_CFL_CAP);
    float dt = p.dt0;
    if (wm > 1.0e-6f) {
        dt = fmin(dt, cfl * p.dx / wm);
    }
    st[S_WNEXT] = 0u;
    st[S_QOUT] = 0u;
    st[S_QOUT2] = 0u;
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
    // the inflow's own wave speed counts in the CFL (mf_src_dt), on the side of its own leaf;
    // sources sharing a cell are summed by now
    for (uint i = 0; i < p.n_src; ++i) {
        uint e = s_cell[i];
        float he = h[e];
        float un = fmax(fabs(mf_vel(hu[e], he)), fabs(mf_vel(hv[e], he)));
        if (src[e] > 0.0f) {
            dt = mf_src_dt(dt, src[e], he, un, cfl, cs[e], p.g);
        }
        // on a steep FREE edge the outflow speed counts too: at the most depth the step can reach,
        // and at the depth already there, which an inflow that falls or stops leaves behind. Without
        // friction there is no such speed (its floor of n^2 would stop the run)
        float slope = mf_src_slope(z, cs, fcell, fnb, finfo, coff, cface, e, p);
        if (slope > 0.0f && n2[e] > 1.0e-8f) {
            if (src[e] > 0.0f) {
                float hr = he + src[e] * dt / (cs[e] * cs[e]);
                un = fmax(un, mf_free_und(0.0f, slope, hr, n2[e], 1.0f, 0.0f, slope));
                dt = mf_src_dt(dt, src[e], he, un, cfl, cs[e], p.g);
            }
            float uo = mf_free_und(0.0f, slope, he, n2[e], 1.0f, 0.0f, slope);
            if (uo > 0.0f) {
                dt = fmin(dt, cfl * cs[e] / uo);
            }
        }
    }
    if (p.clip_end != 0u && dt >= rem) {
        dt = rem;
    }
    sf[S_DT] = dt;
    sf[S_QIN] = qin;
    sf[S_VIN] += qin * dt;
    float rr = 0.0f;
    if (p.rain != 0u) {
        rr = fmax(mf_series(p.n_series, tm, ser_off, ser_t, ser_q, cursor), 0.0f);
    }
    sf[S_RAIN] = rr;
    sf[S_RAIND] += rr * dt;
}

// One thread, after k_begin_fvq: rates each culvert and pump, then books them in deck order (the
// uniform FV1 runs these as the parallel k_culv_rate / k_culv_apply). In a kernel of its own, as
// DG2's k_culv_plan_dg2: with this in k_begin_fvq an OpenCL driver (PoCL 7.2, on processors with
// AVX-512) ran that kernel's sums twice, on decks with no culvert too, and rain and inflows were
// booked double.
kernel void k_culv_plan_fvq(MF_ARGS_FVQ) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (gid.x != 0u || gid.y != 0u || p.n_culv == 0u || dt <= 0.0f) {
        return;
    }
    for (uint k = 0u; k < p.n_culv; ++k) {
        mf_culvert_rate(z, h, src, s_cell, ser_q, dt, p, k);
    }
    sf[S_VIN] += mf_culvert_apply(src, s_cell, ser_q, p) * dt;
}

// every face: HLLC flux of the reconstructed states, as k_faces_fv on the uniform grid. The flux
// is per unit width; fml / fmr are the normal momentum flux plus the bed term as the L / R cell
// sees it, ft the tangential momentum flux.
kernel void k_faces_fvq(MF_ARGS_FVQ) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint k = gid.y * p.gw + gid.x;
    float g = p.g;
    float outflow = 0.0f;
    float wlin = 0.0f;
    if (k < p.nf && (p.skip == 0u || qt_on(tsk, fcell[2u * k], p)
                     || qt_on(tsk, fcell[2u * k + 1u], p))) {
        uint info = finfo[k];
        bool xa = (info & 1u) == 0u;          // x face: normal = x
        uint kind = info >> 1;
        uint l = fcell[2u * k];
        uint rr = fcell[2u * k + 1u];
        F3 fl;
        fl.h = 0.0f; fl.mn = 0.0f; fl.mt = 0.0f;
        float bL = 0.0f, bR = 0.0f;
        if (kind == QT_IN) {
            float zl = z[l], zr = z[rr];
            uint ll = fnb[2u * k];
            uint r2 = fnb[2u * k + 1u];
            // next to a FREE grid edge the edge cell's slope is its inward one (uniform FV1)
            float mL = ll < QT_PAST ? mf_mm(zl - z[ll], zr - zl)
                     : (ll == QT_PAST && (p.free_mask & (xa ? MF_W : MF_N)) != 0u)
                       ? fmax(zr - zl, 0.0f) : 0.0f;
            float mR = r2 < QT_PAST ? mf_mm(zr - zl, z[r2] - zr)
                     : (r2 == QT_PAST && (p.free_mask & (xa ? MF_E : MF_S)) != 0u)
                       ? fmin(zr - zl, 0.0f) : 0.0f;
            float hl = h[l], hr = h[rr];
            float nL = mf_vel(xa ? hu[l] : hv[l], hl);
            float tL = mf_vel(xa ? hv[l] : hu[l], hl);
            float nR = mf_vel(xa ? hu[rr] : hv[rr], hr);
            float tR = mf_vel(xa ? hv[rr] : hu[rr], hr);
            float zc = fzc[k];
            bool crest = zc > fmax(zl, zr);
            SRM s = crest ? mf_crest(zl, hl, zr, hr, zc, g)
                          : mf_srm(zl, hl, zr, hr, mL, mR,
                                   mf_froude(nL, tL, hl, nR, tR, hr, g), g);
            fl = mf_hllc(s.sL, nL, tL, s.sR, nR, tR, g);
            if (crest) {
                fl = mf_crest_cap(fl, zl + hl, zr + hr, zc, 0.0f);   // no per-line C on the quadtree
            }
            bL = s.bL;
            bR = s.bR;
            if (p.n_bface != 0u) {
                // a bridge face (Boann 13.9.0): both cells are fine leaves, so this is the uniform
                // FV1's bridge cap word for word, the face found by its quadtree face index
                uint bo = mf_bface(ser_q, k, xa ? 0u : 1u, p);
                if (bo != MF_NOFACE) {
                    BF bf = mf_bridge_cap(ser_q, bo, zl + hl, zr + hr, crest ? zc : fmax(zl, zr),
                                          s.sL, s.sR, tL, tR, g, fl, bL, bR, hl, hr, nL, nR);
                    fl.h = bf.h; fl.mn = bf.mn; fl.mt = bf.mt; bL = bf.bL; bR = bf.bR;
                }
            }
        } else if (kind == QT_WALL_L) {       // NoData on the R side: a wall
            if (h[l] > MF_HVEL) {
                float wn = mf_vel(xa ? hu[l] : hv[l], h[l]);
                float wt = mf_vel(xa ? hv[l] : hu[l], h[l]);
                fl = mf_hllc(h[l], wn, wt, h[l], -wn, wt, g);
            }
        } else if (kind == QT_WALL_R) {       // NoData on the L side: a wall
            if (h[rr] > MF_HVEL) {
                float wn = mf_vel(xa ? hu[rr] : hv[rr], h[rr]);
                float wt = mf_vel(xa ? hv[rr] : hu[rr], h[rr]);
                fl = mf_hllc(h[rr], -wn, wt, h[rr], wn, wt, g);
            }
        } else {                              // the grid's edge
            bool cl = kind == QT_EDGE_L;
            uint i = cl ? l : rr;
            uint jn = fnb[2u * k + (cl ? 0u : 1u)];
            uint side = xa ? (cl ? MF_E : MF_W) : (cl ? MF_S : MF_N);
            float hi = h[i];
            bool has_in = jn != QT_NONE;
            float etain = has_in ? z[jn] + h[jn] : 0.0f;
            float zin = has_in ? z[jn] : z[i];
            float dist = has_in ? 0.5f * (cs[i] + cs[jn]) : cs[i];
            fl = mf_edge_face(MF_WL_NONE, (p.free_mask & side) != 0u, has_in, etain, zin, z[i],
                              hi, mf_vel(xa ? hu[i] : hv[i], hi),
                              mf_vel(xa ? hv[i] : hu[i], hi), n2[i], cl ? 1.0f : -1.0f,
                              dist, cs[i], g, &outflow, &wlin);
            outflow *= flen[k];
        }
        fh[k] = fl.h;
        fml[k] = fl.mn + bL;
        fmr[k] = fl.mn + bR;
        ft[k] = fl.mt;
    }
    float tot = simd_sum(outflow);
    if (simd_is_first() && tot != 0.0f) {
        mf_book(st, S_QOUT, S_QOUT2, tot, p.rain != 0u);
    }
}

// One thread per shared cell (of links, or of one that may take more than half of it), after the
// faces: what the cell has for its links once its faces have taken and brought theirs (its second
// words, as m3/s); patch cells are fine leaves. Marks in S_LACK that they ask for more.
kernel void k_culv_room_fvq(MF_ARGS_FVQ) {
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
    const uint e0 = coff[4u * C], w0 = coff[4u * C + 1u], s0 = coff[4u * C + 2u];
    const uint n0 = coff[4u * C + 3u], n1 = coff[4u * C + 4u];
    const bool on = p.skip == 0u || qt_on(tsk, C, p);
    float w = fmax(h[C], 0.0f);
    float net = 0.0f, by = w;
    if (on) {                              // else dry, and its faces were not computed
        const float qe = qt_side(fh, cface, flen, e0, w0, p.dx);
        const float qw = qt_side(fh, cface, flen, w0, s0, p.dx);
        const float qs = qt_side(fh, cface, flen, s0, n0, p.dx);
        const float qn = qt_side(fh, cface, flen, n0, n1, p.dx);
        net = -(dt / p.dx) * ((qe - qw) + (qs - qn));
        by += dt / p.dx * (fabs(qe) + fabs(qw) + fabs(qs) + fabs(qn));
    }
    if (p.rain != 0u) {
        net += p.rain == 2u ? sf[S_RAIN] * dt * n2[p.nc + C] : sf[S_RAIN] * dt;
    }
    // less the rounding of the sum
    cw[room + i] = ((w + net) - 3.0e-7f * by) * (p.dx * p.dx) / dt + cw[room + nc + i];
    if (mf_culvert_share_lacks(cw, sh, i)) {
        atomic_fetch_max_explicit((device atomic_uint*)(st + S_LACK), 1u, memory_order_relaxed);
    }
}

// One thread, after those: where a cell lacks water for what is asked of it, settles the draws.
kernel void k_culv_draw_fvq(MF_ARGS_FVQ) {
    if (gid.x != 0u || gid.y != 0u || st[S_LACK] == 0u) {
        return;
    }
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    device float* cw = src + mf_ctail(p) - mf_cbase(p);
    mf_culvert_settle(src, cw, s_cell, blk, p);
    st[S_LACK] = 0u;
}

// One thread per link, once its draw is settled: its peak, what it asked for and what it was cut.
kernel void k_culv_book_fvq(MF_ARGS_FVQ) {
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

// every leaf cell: the finite-volume update from its faces, the sources, the depth >= 0 clip,
// implicit Manning friction, the running maxima and the next step's wave speed
kernel void k_cont_fvq(MF_ARGS_FVQ) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    uint i = gid.y * p.gw + gid.x;
    float clip = 0.0f;
    float wcell = 0.0f;
    if (i < p.nc && (p.skip == 0u || qt_on(tsk, i, p))) {
        float len = cs[i];
        float g = p.g;
        uint o = 4u * i;
        uint e0 = coff[o], w0 = coff[o + 1u], s0 = coff[o + 2u], n0 = coff[o + 3u],
             n1 = coff[o + 4u];
        // E: the cell is L of x faces; W: R of x faces; S: L of y faces; N: R of y faces
        float invdx = dt / len;
        float dh = -invdx * ((qt_side(fh, cface, flen, e0, w0, len)
                              - qt_side(fh, cface, flen, w0, s0, len))
                             + (qt_side(fh, cface, flen, s0, n0, len)
                                - qt_side(fh, cface, flen, n0, n1, len)));
        float dhu = -invdx * ((qt_side(fml, cface, flen, e0, w0, len)
                               - qt_side(fmr, cface, flen, w0, s0, len))
                              + (qt_side(ft, cface, flen, s0, n0, len)
                                 - qt_side(ft, cface, flen, n0, n1, len)));
        float dhv = -invdx * ((qt_side(ft, cface, flen, e0, w0, len)
                               - qt_side(ft, cface, flen, w0, s0, len))
                              + (qt_side(fml, cface, flen, s0, n0, len)
                                 - qt_side(fmr, cface, flen, n0, n1, len)));
        float h0 = h[i];
        float hn;
        if (p.rain != 0u) {
            // the rain, with losses the leaf's share of it; the plain expression below is kept as
            // it was so a run without rain is computed exactly as before
            float rd = sf[S_RAIN] * dt;
            rd = p.rain == 2u ? rd * n2[p.nc + i] : rd;
            hn = mf_add(vmax + 2u * p.nc + i, h0, dh + src[i] * dt / (len * len) + rd);
        } else {
            hn = h0 + dh + src[i] * dt / (len * len) + sf[S_RAIN] * dt;
        }
        float hun = hu[i] + dhu;
        float hvn = hv[i] + dhv;
        if (p.n_culv != 0u && src[i] < 0.0f && hn > 0.0f) {
            // a culvert inlet cell: the water drawn takes its share of the cell's momentum
            float hpre = hn - src[i] * dt / (len * len);
            float f = hn / hpre;
            hun *= f;
            hvn *= f;
        }
        if (hn <= 0.0f) {
            clip = -hn * len * len;
            if (p.rain != 0u) {
                vmax[2u * p.nc + i] = 0.0f;        // an empty cell has nothing left over
            }
            hn = 0.0f;
            hun = 0.0f;
            hvn = 0.0f;
        } else {
            // implicit Manning friction, as k_cont_fv
            float un = mf_vel(hun, hn);
            float vn = mf_vel(hvn, hn);
            float spd = sqrt(un * un + vn * vn);
            if (spd > 0.0f && hn > MF_HVEL) {
                float a = g * n2[i] * dt * spd / pow(hn, 4.0f / 3.0f);
                float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
                hun /= cf;
                hvn /= cf;
            }
            if (p.n_bface != 0u && hn > MF_HVEL && len == p.dx) {
                // pier drag of the cell's bridge faces (mf_bdrag), as k_cont_fv: each component
                // solved exactly, q = q* / ((1 + sqrt(1 + 4a)) / 2), a = dt k |u*|. Bridge cells
                // are fine leaves; their x faces are the E and W lists, y faces S and N
                float e = z[i] + hn;
                float kx = 0.0f, ky = 0.0f;
                for (uint j = e0; j < s0; ++j) {
                    uint f = cface[j];
                    if ((finfo[f] >> 1) == QT_IN) {
                        kx += mf_bdrag(ser_q, f, 0u, z[fcell[2u * f]], z[fcell[2u * f + 1u]], e, p);
                    }
                }
                for (uint j = s0; j < n1; ++j) {
                    uint f = cface[j];
                    if ((finfo[f] >> 1) == QT_IN) {
                        ky += mf_bdrag(ser_q, f, 1u, z[fcell[2u * f]], z[fcell[2u * f + 1u]], e, p);
                    }
                }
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
        h[i] = hn;
        hu[i] = hun;
        hv[i] = hvn;
        if (p.skip != 0u && hn > 0.0f) {
            tsk[p.nt + tsk[2u * p.nt + i]] = 1u;      // the tile held water this chunk
        }
        float th = (p.t0 + sf[S_T] + dt) / 3600.0f;
        float vmagn = 0.0f;
        if (hn > MF_HVEL) {
            float un = mf_vel(hun, hn);
            float vn = mf_vel(hvn, hn);
            float cc = sqrt(g * hn);
            // per fine cell of side: a cell twice as wide allows twice the step
            wcell = fmax(fabs(un) + cc, fabs(vn) + cc) / (len / p.dx);
            vmagn = sqrt(un * un + vn * vn);
        }
        if (hn > p.dry) {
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
            uint j = p.nc + i;
            if (dv > vmax[j]) {
                vmax[j] = dv;
            }
        }
    }
    float wm = simd_max(wcell);
    float cl = simd_sum(clip);
    if (simd_is_first()) {
        if (wm > 0.0f) {
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_WNEXT), as_type<uint>(wm),
                                      memory_order_relaxed);
        }
        if (cl > 0.0f) {
            atomic_fetch_add_explicit((device atomic_uint*)(st + S_CLIP),
                                      uint(cl / MF_FIX + 0.5f), memory_order_relaxed);
        }
    }
}

// one thread: close the step
kernel void k_end_fvq(MF_ARGS_FVQ) {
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
    st[S_WMAX] = st[S_WNEXT];
}
