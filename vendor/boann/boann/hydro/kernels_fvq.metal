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
//     so a coarse cell's CFL is its own (local time stepping comes later, phase Q7).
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
#define S_WORDS 32
#define MF_FIX 1.0e-4f

#define QT_NONE 0xFFFFFFFFu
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
    uint rain;            // 1: series n_series is a rainfall rate (m/s)
    uint n_culv;          // culverts (Boann 12.4.0; 0: none), see mf_culverts
    uint pad;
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
    constant Params& p B(29), \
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
inline F3 mf_crest_cap(F3 fl, float etaL, float etaR, float zc) {
    float eu = fmax(etaL, etaR), ed = fmin(etaL, etaR);
    float sg = etaL > etaR ? 1.0f : -1.0f;
    if (!(eu > zc) || fl.h * sg <= 0.0f) {
        return fl;
    }
    float H = eu - zc, Hd = ed - zc;
    float w = MF_CREST_C * H * sqrt(H);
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

inline float mf_culverts(device const float* z, device const float* h, device float* src,
                         device const uint* s_cell, device const float* ser_q, float dt,
                         constant Params& p) {
    uint cb = mf_cbase(p);
    uint ct = mf_ctail(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + ct - cb;          // cw[s]: the float of culvert entry s
    float a = p.dx * p.dx;
    float net = 0.0f;
    for (uint k = 0u; k < p.n_culv; ++k) {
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
        if (de > 0.0f) {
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
            src[c] -= r;
            net -= r;
        }
        float give = aq / (float)rn;
        for (uint s = r0; s < r0 + rn; ++s) {
            cw[s] = give;
            src[s_cell[s]] += give;
            net += give;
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
    if (p.clip_end != 0u && dt >= rem) {
        dt = rem;
    }
    sf[S_DT] = dt;
    st[S_WNEXT] = 0u;
    st[S_QOUT] = 0u;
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
    sf[S_QIN] = qin;
    sf[S_VIN] += qin * dt;
    if (p.n_culv != 0u) {
        sf[S_VIN] += mf_culverts(z, h, src, s_cell, ser_q, dt, p) * dt;
    }
    float rr = 0.0f;
    if (p.rain != 0u) {
        rr = fmax(mf_series(p.n_series, tm, ser_off, ser_t, ser_q, cursor), 0.0f);
    }
    sf[S_RAIN] = rr;
    sf[S_RAIND] += rr * dt;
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
    if (k < p.nf) {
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
            float mL = ll != QT_NONE ? mf_mm(zl - z[ll], zr - zl) : 0.0f;
            float mR = r2 != QT_NONE ? mf_mm(zr - zl, z[r2] - zr) : 0.0f;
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
                fl = mf_crest_cap(fl, zl + hl, zr + hr, zc);
            }
            bL = s.bL;
            bR = s.bR;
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
            float dist = has_in ? 0.5f * (cs[i] + cs[jn]) : cs[i];
            fl = mf_edge_face(MF_WL_NONE, (p.free_mask & side) != 0u, has_in, etain, z[i], hi,
                              mf_vel(xa ? hu[i] : hv[i], hi), mf_vel(xa ? hv[i] : hu[i], hi),
                              n2[i], cl ? 1.0f : -1.0f, dist, g, &outflow, &wlin);
            outflow *= flen[k];
        }
        fh[k] = fl.h;
        fml[k] = fl.mn + bL;
        fmr[k] = fl.mn + bR;
        ft[k] = fl.mt;
    }
    float tot = simd_sum(outflow);
    if (simd_is_first() && tot != 0.0f) {
        atomic_fetch_add_explicit((device atomic_uint*)(st + S_QOUT),
                                  uint(tot / MF_FIX + 0.5f), memory_order_relaxed);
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
    if (i < p.nc) {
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
        float hn = h0 + dh + src[i] * dt / (len * len) + sf[S_RAIN] * dt;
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
    sf[S_VOUT] += float(st[S_QOUT]) * MF_FIX * dt;
    st[S_WMAX] = st[S_WNEXT];
}
