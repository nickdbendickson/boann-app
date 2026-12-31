// DamSafety sub-grid finite-volume kernels: the shock-capturing HLLC scheme of kernels_fv.metal,
// but each coarse cell keeps its r x r fine (LiDAR) sub-cells as stage tables, so a channel the
// flat cell loses is retained in the cell storage and the face conveyance. The GPU/CPU mirror of
// subfv_hllc_ref.py (the float64 oracle); it reduces to kernels_fv.metal exactly on a flat fine DEM.
//
// Numerics (see subfv_hllc_ref.py for the derivation):
//   - conserved per cell: water VOLUME V and the two total momenta Px, Py (so u = Px / V). The
//     water-surface elevation eta is V inverted through the cell hypsometric curve (the sorted
//     sub-elevations s, m = r*r per cell), recomputed each step into the eta buffer;
//   - per face: Audusse reconstruction on the shared sub-bed sill gives each side's wet area A,
//     wet top width W and first moment I1; the HLLC Riemann flux is in cross-sectional (A, Q)
//     space, hydraulic depth A/W for the wave speeds and g*I1 for pressure, so a flux is the whole
//     face discharge / momentum;
//   - well-balanced Audusse bed source g*(I1 at the +face - I1 at the -face), recomputed in k_cont
//     from the cell's own eta; keeps a lake at rest over any sub-grid topography;
//   - implicit Manning friction on the updated momentum (Boann 8.9.0: the exact pointwise solve), cell hydraulic depth V/P and the
//     per-cell composite roughness nc2;
//   - positivity (Runner 3.59.0): a cell's outgoing face fluxes may not move more water in one step
//     than it holds. k_limit_subfv sets lim = min(1, V / (dt * outflow)) per cell and every face
//     flux (mass and momenta) is scaled by its DONOR cell's lim, the same number on both sides, so
//     volume stays conserved and V never goes below 0. Before, the update overdrew thin partly-wet
//     coarse cells and a V >= 0 clip put the missing water back from nowhere (Lake Delhi at r = 8:
//     1.7 % of the inflow). lim is exactly 1 wherever no cell is overdrawn, so those runs are
//     unchanged bit for bit.
//
// Compiled two ways, exactly like kernels_fv.metal: by Metal at run time on a Mac, and as C++ with
// mf_shim.h (cpu_kernels_subfv.cpp) everywhere else. Buffers: the all-x-faces profiles (0..nx)
// carry the FREE-edge sub-bed in their boundary slots, so no separate edge buffers; csum, zbed and
// the face first moments are recomputed inline. 30 buffers + Params at 30 = 31 slots (Metal's 31),
// so the structures of Boann 14.11.0 ride in the existing buffers (as FV1's do): their blocks after
// the series values in ser_q, the culvert entries after the point sources in s_cell, the culverts'
// floats after the cells in src, the face flags in ok's high bits, and the + side's momentum flux
// of a structure / bridge face in a second half of fxN / fyN.

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#define MF_NODATA (-9999.0f)
#define MF_CFL_CAP 0.45f
#define MF_HVEL 1.0e-6f          // depth floor for velocity desingularisation
#define MF_SLOPE_EPS 1.0e-6f     // FREE-edge normal-depth floor deadband: a surface flat to
//                                 within this slope has no drainage drive (sqrt(slope) ill-
//                                 conditioned as slope -> 0); below it the transmissive flux stands.
#define MF_DRY 1.0e-3f
#define MF_MSUB 64               // max r*r supported (r <= 8); local scratch for the curve loops

#define MF_N 1u
#define MF_S 2u
#define MF_E 4u
#define MF_W 8u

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
#define S_QOUT2 21
#define S_WORDS 32
#define MF_FIX 1.0e-4f
#define MF_FIXR 1.0e-3f
#define MF_FIXN 16384.0f
#define MF_FINE false

struct Params {
    uint nx, ny;
    uint r0, c0;
    uint wr, wc;
    uint free_mask;
    uint n_src;
    uint n_series;
    uint r;               // fine sub-cells per coarse cell per axis
    uint m;               // r*r, the stride of the cell curve buffer s
    uint clip_end;
    float dx;
    float dt0;
    float alpha;          // CFL factor (capped at MF_CFL_CAP)
    float g;
    float dry;            // 1e-3 m
    float arr_depth;
    float t0;
    float t_end;
    float wsub;           // dx / r
    float pad;
    // Boann 14.11.0 (structures on the coarse faces; 0 everywhere on a deck without them)
    uint n_culv;          // culverts and pumps (0: none), see mf_culvert_rate
    uint n_bface;         // bridge faces (0: none); MF_BBLK floats each at ser_q[bbase]
    uint bbase;
    uint n_zface;         // crest / structure faces (0: none); MF_ZBLK floats each at ser_q[zbase],
    uint zbase;           // then MF_SBLK per structure row
    uint side;            // 1: fxN / fyN hold a second slot per face (the + side's view), see
                          // mf_face_entry
};

// The FV family's booking of the flow through the grid's edge (kernels_fv.metal): MF_FINE is false here, and
// true in the double-precision text (precision.to_double), which books what a coarse unit leaves over too.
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

// Buffer layout (0..29; Params at 30):
inline uint mf_cells(constant Params& p) { return p.nx * p.ny; }

#define MF_ARGS_SUBFV \
    device const float* s B(0), \
    device const float* nc2 B(1), \
    device float* V B(2), \
    device float* Px B(3), \
    device float* Py B(4), \
    device float* eta B(5), \
    device float* src B(6), \
    device float* hmax B(7), \
    device float* tmax B(8), \
    device float* arr B(9), \
    device float* vmax B(10), \
    device const uchar* ok B(11), \
    device const uint* s_cell B(12), \
    device const uint* s_series B(13), \
    device const uint* ser_off B(14), \
    device const float* ser_t B(15), \
    device const float* ser_q B(16), \
    device uint* cursor B(17), \
    device uint* st B(18), \
    device float* fxA B(19), \
    device float* fxN B(20), \
    device float* fxT B(21), \
    device float* fyA B(22), \
    device float* fyN B(23), \
    device float* fyT B(24), \
    device const float* zfx B(25), \
    device const float* nf2x B(26), \
    device const float* zfy B(27), \
    device const float* nf2y B(28), \
    device float* lim B(29), \
    constant Params& p B(30), \
    uint2 gid GID

// -- cell stage curves (sorted sub-elevations s[0..m-1] for one cell) ------------------------------

// volume V(eta) = asub * sum_j max(eta - s[j], 0); asub = wsub*wsub
inline float mf_cell_volume(device const float* sc, uint m, float asub, float eta) {
    float acc = 0.0f;
    for (uint j = 0; j < m; ++j) {
        float d = eta - sc[j];
        if (d > 0.0f) acc += d;
    }
    return asub * acc;
}

// eta from V: V is piecewise linear, increasing, breakpoints at s[k]. On the segment above s[k],
// k+1 sub-cells wet and V = asub*((k+1) eta - sum_{j<=k} s[j]) -> eta = (V/asub + csum_k)/(k+1).
inline float mf_invert_eta(device const float* sc, uint m, float asub, float Vcell) {
    float V0 = fmax(Vcell, 0.0f);
    float csum = 0.0f;       // sum_{j<=k} s[j]
    float pref = 0.0f;       // sum_{j<k}  s[j]
    uint k = 0;
    // find the largest k with V at breakpoint eta=s[k] (= asub*(k*s[k] - pref)) <= V0
    for (uint j = 0; j < m; ++j) {
        float Vb = asub * (float(j) * sc[j] - pref);
        if (Vb <= V0) { k = j; csum = pref + sc[j]; }
        else break;
        pref += sc[j];
    }
    return (V0 / asub + csum) / float(k + 1);
}

inline float mf_cell_area(device const float* sc, uint m, float asub, float eta) {
    float c = 0.0f;
    for (uint j = 0; j < m; ++j) if (sc[j] < eta) c += 1.0f;
    return asub * c;
}

// face reconstruction at level eta over a sub-bed profile zf[0..r-1]: wet area A, top width W,
// first moment I1 = sum wsub * 0.5 * h^2.
inline void mf_face_recon(device const float* zf, uint r, float wsub, float eta,
                          thread float* A, thread float* W, thread float* I1) {
    float a = 0.0f, w = 0.0f, i1 = 0.0f;
    for (uint k = 0; k < r; ++k) {
        float h = eta - zf[k];
        if (h > 0.0f) { a += h; w += 1.0f; i1 += 0.5f * h * h; }
    }
    *A = wsub * a; *W = wsub * w; *I1 = wsub * i1;
}

struct F3 { float A, Fn, Ft, smax; };   // whole-face fluxes: mass, normal mom, tang mom, |wave|

// cross-sectional HLLC in (A, Q) space (mirrors mf_hllc of kernels_fv.metal, scaled by width)
inline F3 mf_hllc_sub(float AL, float WL, float I1L, float uL, float vL,
                      float AR, float WR, float I1R, float uR, float vR, float g) {
    F3 f; f.A = 0.0f; f.Fn = 0.0f; f.Ft = 0.0f; f.smax = 0.0f;
    bool dryL = AL <= 0.0f;
    bool dryR = AR <= 0.0f;
    if (dryL && dryR) return f;
    float hcL = AL / fmax(WL, 1.0e-12f);
    float hcR = AR / fmax(WR, 1.0e-12f);
    float cL = sqrt(g * fmax(hcL, 0.0f));
    float cR = sqrt(g * fmax(hcR, 0.0f));
    float SL, SR;
    if (dryL) { SL = uR - 2.0f * cR; SR = uR + cR; }
    else if (dryR) { SL = uL - cL; SR = uL + 2.0f * cL; }
    else {
        float ustar = 0.5f * (uL + uR) + cL - cR;
        float cstar = 0.5f * (cL + cR) + 0.25f * (uL - uR);
        SL = fmin(uL - cL, ustar - cstar);
        SR = fmax(uR + cR, ustar + cstar);
    }
    float FAL = AL * uL;
    float FAR = AR * uR;
    float FNL = AL * uL * uL + g * I1L;
    float FNR = AR * uR * uR + g * I1R;
    if (SL >= 0.0f) { f.A = FAL; f.Fn = FNL; f.Ft = FAL * vL; }
    else if (SR <= 0.0f) { f.A = FAR; f.Fn = FNR; f.Ft = FAR * vR; }
    else {
        float inv = 1.0f / (SR - SL);
        float FA = (SR * FAL - SL * FAR + SL * SR * (AR - AL)) * inv;
        float FN = (SR * FNL - SL * FNR + SL * SR * (AR * uR - AL * uL)) * inv;
        float num = SL * AR * (uR - SR) - SR * AL * (uL - SL);
        float den = AR * (uR - SR) - AL * (uL - SL);
        float Sstar = (fabs(den) > 1.0e-12f) ? num / den : 0.5f * (SL + SR);
        f.A = FA; f.Fn = FN; f.Ft = FA * (Sstar >= 0.0f ? vL : vR);
    }
    f.smax = fmax(fabs(SL), fabs(SR));
    return f;
}

inline float mf_vel(float mom, float Vol, float vfloor) {
    return (Vol > vfloor) ? mom / Vol : 0.0f;
}

inline float mf_series(uint k, float tm, device const uint* ser_off,
                       device const float* ser_t, device const float* ser_q, device uint* cursor) {
    uint a = ser_off[k];
    uint b = ser_off[k + 1];
    if (b <= a) return 0.0f;
    if (tm >= ser_t[b - 1]) return ser_q[b - 1];
    if (tm <= ser_t[a]) return ser_q[a];
    uint j = cursor[k];
    if (j < a || j + 1 >= b || ser_t[j] > tm) j = a;
    while (j + 2 < b && ser_t[j + 1] < tm) j += 1u;
    cursor[k] = j;
    float span = ser_t[j + 1] - ser_t[j];
    float ff = span > 0.0f ? (tm - ser_t[j]) / span : 1.0f;
    return ser_q[j] + ff * (ser_q[j + 1] - ser_q[j]);
}

// -- structures on the coarse faces (Boann 14.11.0; FV1's rules of kernels_fv.metal, summed over
// each coarse face's r sub-edges as NIT does) ------------------------------------------------------
//
// A coarse face is a compound section: r sub-edges of width wsub, each on its own sill zf[k]. The
// FV1 rules are per metre of a face on one sill; here each sub-edge takes FV1's rule on its own sill
// and the face passes the sum times wsub, so at r = 1 a coarse face is FV1's face. Areas replace
// FV1's depths (a whole-face momentum flux is Q^2 / A where FV1 has q^2 / h).
//   - breaklines: the face's sub-sills are raised to the crest on the host (engine_subfv.py), so the
//     face is reconstructed on the crest (FV1's Audusse crest reconstruction, sub-edge by sub-edge)
//     and the cell's bed source sees the same step: a lake below the crest meets a wall, one above
//     it stays at rest. FV1's broad-crest cap (mf_crest_cap) is then summed over the raised
//     sub-edges (mf_crest_cap_sub).
//   - weirs, roads, gates (structure.py): the law replaces the face's mass flux (FV1's
//     mf_structure), on crest zs_k = max(structure crest or sill, zf[k]) per sub-edge; a gate's lip
//     is its sill (or the face's lowest sub-edge sill) + the opening, a_k = lip - zs_k (NIT's rule).
//   - bridges (bridge.py): FV1's rules-2 cap (mf_bridge_cap) with the opening and the deck weir
//     summed over the sub-edges, and FV1's pier drag on the face's two cells (k_cont_subfv).
// A capped structure / bridge face carries its mass flux, the jet's momentum on each side and each
// side's own hydrostatic push g I1 (as at a wall), so each side sees its own normal momentum flux:
// the - side's in fxN[fi], the + side's in fxN[faces + fi] (fyN likewise). The face's west / north
// cell carries ok bit 8 (bridge x face) / 16 (bridge y) / 32 (crest x) / 64 (crest y).
#define MF_OK_BX 8u
#define MF_OK_BY 16u
#define MF_OK_CX 32u
#define MF_OK_CY 64u
#define MF_OK_SIDEX 40u          // MF_OK_BX | MF_OK_CX
#define MF_OK_SIDEY 80u          // MF_OK_BY | MF_OK_CY
#define MF_ZBLK 4u
#define MF_BBLK 12u
#define MF_SBLK 8u
#define MF_NOFACE 0xFFFFFFFFu
#define MF_CREST_C 1.7046f
#define MF_CREST_M 0.67f
#define MF_SLIN 0.95f
#define MF_SSWITCH 0.05f
#define MF_BSWITCH 0.05f         // bridge.SWITCH_BAND

// ser_q offset of face (f, axis)'s entry in the n-entry block of blk floats at ser_q[base] (sorted
// by key = 2 f + axis, stored hi, lo base 4096); MF_NOFACE when it has none
inline uint mf_findkey(device const float* ser_q, uint base, uint n, uint blk, uint f, uint axis) {
    uint key = 2u * f + axis;
    float hi = (float)(key >> 12), lo = (float)(key & 4095u);
    uint a = 0u, b = n;
    while (a < b) {
        uint m = (a + b) >> 1;
        uint o = base + m * blk;
        if (ser_q[o] < hi || (ser_q[o] == hi && ser_q[o + 1u] < lo)) a = m + 1u; else b = m;
    }
    if (a < n) {
        uint o = base + a * blk;
        if (ser_q[o] == hi && ser_q[o + 1u] == lo) return o;
    }
    return MF_NOFACE;
}

// kernels_fv.metal's mf_villemonte and mf_series_ro, byte for byte
inline float mf_villemonte(float s, float n) {
    if (s <= 0.0f) return 1.0f;
    if (s >= 1.0f) return 0.0f;
    if (s < MF_SLIN) return pow(1.0f - pow(s, n), 0.385f);
    return pow(1.0f - pow(MF_SLIN, n), 0.385f) * (1.0f - s) / (1.0f - MF_SLIN);
}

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

// FV1's crest cap (mf_crest_cap) on a crest face whose sub-sills zf are already raised to the
// crest: at most critical broad-crested flow C H_k^1.5 over each sub-edge, drowned past M H_k,
// summed; mass and both momentum fluxes scaled by one ratio. Never raises or turns a flux.
inline F3 mf_crest_cap_sub(F3 fl, float etaL, float etaR, device const float* zf, uint R,
                           float wsub, float wc) {
    float eu = fmax(etaL, etaR), ed = fmin(etaL, etaR);
    float sg = etaL > etaR ? 1.0f : -1.0f;
    if (fl.A * sg <= 0.0f) {
        return fl;
    }
    float w = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float zc = zf[k];
        if (!(eu > zc)) continue;
        float H = eu - zc, Hd = ed - zc;
        float wk = (wc < 0.0f ? -wc : MF_CREST_C) * H * sqrt(H);   // wc < 0: the line's own C
        if (Hd > MF_CREST_M * H) {
            float s = Hd / H;
            wk = wk * fmin(1.0f, s * sqrt(1.0f - s) / (MF_CREST_M * sqrt(1.0f - MF_CREST_M)));
        }
        w += wk;
    }
    w *= wsub;
    float a = fabs(fl.A);
    if (a > w) {
        float r = w / a;
        fl.A *= r;
        fl.Fn *= r;
        fl.Ft *= r;
    }
    return fl;
}

// FV1's mf_crest_push over the sub-edges: 0 unless the line has its own C (wc < 0) and the cap bound
inline float mf_crest_push_sub(float q0, float q, float eu, device const float* zf, uint R,
                               float wsub, float wc, float g) {
    if (!(wc < 0.0f) || !(fabs(q0) > fabs(q))) {
        return 0.0f;
    }
    float s = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float H = fmax(eu - zf[k], 0.0f);
        s += 0.5f * g * H * H;
    }
    return (1.0f - fabs(q) / fabs(q0)) * s * wsub;
}

// a capped face: its mass flux, the - and + sides' jet momentum (no pressure) and the tangential
// momentum flux
struct FS { float A, mL, mR, Ft; };

// a weir / road / gate face's flux (FV1's mf_structure per sub-edge). w: the structure's law row;
// zc: its crest or sill (< -1e37: none); a: the gate's opening (3e38 for a weir); etaL / etaR, AL /
// AR, vL / vR: the face's own cells' levels, wet areas on the face and tangential velocities; eL /
// eR, nL / nR, tL / tR, hL / hR: the level, normal and tangential velocity and depth of the cells
// the law reads, one further out on each side (as FV1: the cell next to a crest sits in its
// drawdown; the face's own cell at the grid's edge)
inline FS mf_structure_sub(device const float* w, float zc, float a, device const float* zf,
                           uint R, float wsub, float etaL, float etaR, float AL, float AR,
                           float vL, float vR, float eL, float eR, float nL, float nR, float tL,
                           float tR, float hL, float hR, float g, float dry) {
    FS out;
    float eu = fmax(eL, eR), ed = fmin(eL, eR);
    bool gate = w[0] > 1.5f;
    float lip = 3.0e38f;
    if (gate) {
        float base = zc;
        if (base < -1.0e37f) {
            base = zf[0];
            for (uint k = 1; k < R; ++k) base = fmin(base, zf[k]);
        }
        lip = base + a;
    }
    bool fromL = eL > eR;
    // upstream energy level: + the read cell's velocity head (moving toward the face only, at most
    // critical: h / 2), as FV1
    float E = eu;
    if (eL != eR) {
        float sg = fromL ? 1.0f : -1.0f;
        float hu = fromL ? hL : hR;
        float nu = (fromL ? nL : nR) * sg, tu = fromL ? tL : tR;
        if (nu > 0.0f && hu > MF_HVEL) {
            E = eu + fmin((nu * nu + tu * tu) / (2.0f * g), 0.5f * hu);
        }
    }
    float eg = fromL ? etaL : etaR;
    float Q = 0.0f, Ag = 0.0f, Aj = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float zs = fmax(zc, zf[k]);
        float sk = fmax(eg - zs, 0.0f);          // the giving cell's depth over this crest
        float ak = gate ? lip - zs : 3.0e38f;
        float q = 0.0f;
        if (eu - zs > dry && eL != eR && ak > 0.0f) {
            float H = E - zs, Hd = fmax(ed - zs, 0.0f);
            q = w[1] * H * sqrt(H) * mf_villemonte(Hd / H, w[4]);
            if (gate && H > ak) {
                float qf = w[2] * ak * sqrt(2.0f * g * H) / sqrt(1.0f + w[2] * ak / H);
                float qg = qf;
                if (Hd > ak) {
                    float qs = w[3] * ak * sqrt(2.0f * g * fmax(H - Hd, 0.0f));
                    float wb = fmin(fmax((Hd - ak) / (MF_SSWITCH * ak), 0.0f), 1.0f);
                    qg = qf + wb * (fmin(qs, qf) - qf);
                }
                q = fmin(q, qg);
            }
            q = q * w[6];
        }
        // no more than the giving cell's own depth over the crest passes at critical flow
        q = fmin(q, sk * sqrt(g * sk));
        Q += q;
        Ag += sk;
        Aj += fmin(sk, ak);
    }
    Q *= wsub;
    Ag *= wsub;
    Aj *= wsub;
    float qc = fromL ? Q : -Q;
    // the jet: at most as fast as over the crest / through the opening, no slower than the
    // receiving cell's own wet section carries it (a drowned jet spreads into the pool)
    float ao = fmax(fromL ? AR : AL, Aj);
    float amin = MF_HVEL * wsub;
    float mg = Ag > amin ? qc * qc / Ag : 0.0f;
    float mj = ao > amin ? qc * qc / ao : mg;
    out.A = qc;
    out.mL = fromL ? mg : mj;
    out.mR = fromL ? mj : mg;
    out.Ft = qc * (fromL ? vL : vR);
    return out;
}

// FV1's rules-2 bridge cap (mf_bridge_cap), the opening and the deck weir summed over the face's
// sub-edges (NIT's rule): e the face's bridge entry; fA the face's mass flux; etaL / etaR, vL / vR,
// nL / nR, hL / hR the face cells' levels, tangential and normal velocities and depths. Returns 1
// and fills *o when the cap binds.
inline uint mf_bridge_sub(device const float* e, float fA, device const float* zf, uint R,
                          float wsub, float etaL, float etaR, float vL, float vR, float nL,
                          float nR, float hL, float hR, float g, thread FS* o) {
    if (e[10] < 1.5f || etaL == etaR) {
        return 0u;
    }
    float zlow = e[2], ztop = e[3], beta = e[4], M = e[9];
    float eu = fmax(etaL, etaR), ed = fmin(etaL, etaR);
    float sg = etaL > etaR ? 1.0f : -1.0f;
    float hu = sg > 0.0f ? hL : hR;
    float nu = (sg > 0.0f ? nL : nR) * sg, tu = sg > 0.0f ? vL : vR;
    float E = eu;
    if (nu > 0.0f && hu > MF_HVEL) {
        E = eu + fmin((nu * nu + tu * tu) / (2.0f * g), 0.5f * hu);
    }
    if (E <= zlow || fA * sg <= 0.0f) {
        return 0u;
    }
    float eg = sg > 0.0f ? etaL : etaR;
    float cap = 0.0f, Ag = 0.0f, Ao = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float zk = zf[k];
        float Z = fmax(zlow - zk, 0.0f);
        float a = Z * (1.0f - beta);
        float qf = e[6] * a * sqrt(2.0f * g * fmax(E - zk - 0.5f * Z, 0.0f));
        float qs = e[7] * a * sqrt(2.0f * g * (E - ed));
        float wb = Z > 0.0f ? fmin(fmax((ed - zlow) / (MF_BSWITCH * Z), 0.0f), 1.0f) : 1.0f;
        float ck = qf + wb * (qs - qf);
        float crest = fmax(ztop, zk);
        if (E > crest) {
            float H = E - crest, Hd = ed - crest;
            float w = e[8] * H * sqrt(H);
            if (Hd > M * H) {
                float sr = Hd / H;
                w = w * fmin(1.0f, sr * sqrt(1.0f - sr) / (M * sqrt(1.0f - M)));
            }
            ck = ck + w;
        }
        cap += ck;
        float su = fmax(eg - zk, 0.0f);
        Ag += su;
        Ao += fmin(su, Z) * (1.0f - beta) + (eu > crest ? fmin(eu - crest, su) : 0.0f);
    }
    cap *= wsub;
    if (fabs(fA) <= cap) {
        return 0u;
    }
    Ag *= wsub;
    Ao *= wsub;
    float q = sg * cap;
    // the upstream cell gives the water at its own face velocity; it leaves through the opening
    // (and over the deck) at the opening's; the deck takes the difference
    float amin = MF_HVEL * wsub;
    float mu = Ag > amin ? q * q / Ag : 0.0f;
    float md = Ao > amin ? q * q / Ao : mu;
    o->A = q;
    o->mL = sg > 0.0f ? mu : md;
    o->mR = sg > 0.0f ? md : mu;
    o->Ft = q * (sg > 0.0f ? vL : vR);
    return 1u;
}

// a bridge face's pier drag rate on one of its cells, per unit speed: Cd beta' / (4 dx), beta' the
// piers' share of the opening times the share of the face's wet section (at the cell's level eta)
// below the low chord (FV1's mf_bdrag on the compound section; 0 without an entry)
inline float mf_bdrag_sub(device const float* ser_q, uint f, uint axis, device const float* zf,
                          uint R, float wsub, float eta, constant Params& p) {
    uint o = mf_findkey(ser_q, p.bbase, p.n_bface, MF_BBLK, f, axis);
    if (o == MF_NOFACE) {
        return 0.0f;
    }
    float A, W, I1, Ab, Wb, I1b;
    mf_face_recon(zf, R, wsub, eta, &A, &W, &I1);
    if (A <= 0.0f) {
        return 0.0f;
    }
    mf_face_recon(zf, R, wsub, fmin(eta, ser_q[o + 2u]), &Ab, &Wb, &I1b);
    float below = fmin(fmax(Ab / A, 0.0f), 1.0f);
    return ser_q[o + 5u] * ser_q[o + 4u] * below / (4.0f * p.dx);
}

// an interior face whose west / north cell L carries a crest or bridge bit (p.side != 0): applies
// its crest cap, structure law and bridge cap to *fp (the face's HLLC flux, - side's view) and
// returns the + side's normal momentum flux. L / Rc: the face's cells; L2 / R2: the cells one
// further out; Pn / Pt: the normal / tangential momentum buffers of this face's axis; AL / AR,
// I1L / I1R: the face's wet area and first moment at each cell's level; tL / tR, nL / nR: the
// face cells' tangential and normal velocities.
inline float mf_face_entry(thread F3* fp, uint fi, uint axis, uint L, uint Rc, uint L2, uint R2,
                           device const float* zf, uint R, float wsub, float AL, float AR,
                           float I1L, float I1R, float nL, float tL, float nR, float tR,
                           device const float* s, device const float* V, device const float* Pn,
                           device const float* Pt, device const float* eta,
                           device const uchar* ok, device const float* ser_q,
                           device const uint* ser_off, device const float* ser_t, float tm,
                           float vfloor, constant Params& p) {
    F3 f = *fp;
    float g = p.g;
    float etaL = eta[L], etaR = eta[Rc];
    float fnR = f.Fn;
    uchar bits = ok[L];
    uint zo = MF_NOFACE;
    if (p.n_zface != 0u && (bits & (axis == 0u ? MF_OK_CX : MF_OK_CY)) != 0u) {
        zo = mf_findkey(ser_q, p.zbase, p.n_zface, MF_ZBLK, fi, axis);
    }
    if (zo != MF_NOFACE) {
        if (ser_q[zo + 3u] > 0.5f) {           // a weir, road or gate: the law's flux
            device const float* w = ser_q + p.zbase + p.n_zface * MF_ZBLK
                                    + ((uint)(ser_q[zo + 3u] + 0.5f) - 1u) * MF_SBLK;
            float a = 3.0e38f;
            if (w[0] > 1.5f) {
                a = fmax(mf_series_ro((uint)(w[5] + 0.5f), tm, ser_off, ser_t, ser_q), 0.0f);
            }
            FS o = mf_structure_sub(w, ser_q[zo + 2u], a, zf, R, wsub, etaL, etaR, AL, AR, tL, tR,
                                    eta[L2], eta[R2], mf_vel(Pn[L2], V[L2], vfloor),
                                    mf_vel(Pn[R2], V[R2], vfloor), mf_vel(Pt[L2], V[L2], vfloor),
                                    mf_vel(Pt[R2], V[R2], vfloor),
                                    eta[L2] - s[(size_t)L2 * p.m], eta[R2] - s[(size_t)R2 * p.m],
                                    g, p.dry);
            f.A = o.A;
            f.Fn = o.mL + g * I1L;
            fnR = o.mR + g * I1R;
            f.Ft = o.Ft;
        } else {                               // a breakline crest: the broad-crest cap
            float q0 = f.A;
            f = mf_crest_cap_sub(f, etaL, etaR, zf, R, wsub, ser_q[zo + 3u]);
            fnR = f.Fn;
            float pu = mf_crest_push_sub(q0, f.A, fmax(etaL, etaR), zf, R, wsub, ser_q[zo + 3u], g);
            if (f.A > 0.0f) f.Fn += pu; else fnR += pu;
        }
    }
    if (p.n_bface != 0u && (bits & (axis == 0u ? MF_OK_BX : MF_OK_BY)) != 0u) {
        uint bo = mf_findkey(ser_q, p.bbase, p.n_bface, MF_BBLK, fi, axis);
        if (bo != MF_NOFACE) {
            FS o;
            if (mf_bridge_sub(ser_q + bo, f.A, zf, R, wsub, etaL, etaR, tL, tR, nL, nR,
                              etaL - s[(size_t)L * p.m], etaR - s[(size_t)Rc * p.m], g, &o) != 0u) {
                f.A = o.A;
                f.Fn = o.mL + g * I1L;
                fnR = o.mR + g * I1R;
                f.Ft = o.Ft;
            }
        }
    }
    *fp = f;
    return fnR;
}

// -- culverts and pumps (Boann 14.11.0; FV1's link of kernels_fv.metal on the coarse cells) -------
//
// As FV1 (mf_culvert_rate / mf_culvert_apply, byte for byte but for the cell state): each step the
// culvert reads the mean level of each end's level cells (wet cells only, wet = the level above the
// cell's lowest sub-cell; the lowest of those beds when none is wet), looks Q up in its rating
// table, limits it (equalisation, relaxation, a draw of at most kcap of the giving patch's VOLUME)
// and plans a rate (m3/s) per patch cell: the giving cells in proportion to their volume, the
// receiving cells equal shares. k_cont_subfv adds src[i] dt to the cell's volume like a point
// source, so the link is mass exact; the drawn water takes its share of the cell's momentum, the
// given water brings none. s_cell[n_src] = the culvert block's offset in ser_q, then one entry per
// culvert source (culvert.kernel_pack); entry s has its float at src[cells + s - (n_src + 1)]. Block
// of MF_CBLK floats per culvert as kernels_fv.metal's. A pump rides the link (eqcap < 0).
#define MF_CBLK 24u

inline uint mf_cbase(constant Params& p) { return p.n_src + 1u; }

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

// mean level over a patch's wet cells (the lowest sub-cell bed of the patch when none is wet)
inline float mf_patch_eta_sub(device const float* s, device const float* eta,
                              device const uint* s_cell, uint s0, uint n, uint m, float dry) {
    float es = 0.0f, ws = 0.0f, zmin = 0.0f;
    for (uint k = s0; k < s0 + n; ++k) {
        uint c = s_cell[k];
        float zc = s[(size_t)c * m];
        zmin = k == s0 ? zc : fmin(zmin, zc);
        if (eta[c] - zc > dry) {
            es += eta[c];
            ws += 1.0f;
        }
    }
    return ws > 0.0f ? es / ws : zmin;
}

// water volume over a patch (m3)
inline float mf_patch_water(device const float* V, device const uint* s_cell, uint s0, uint n) {
    float w = 0.0f;
    for (uint k = s0; k < s0 + n; ++k) {
        w += fmax(V[s_cell[k]], 0.0f);
    }
    return w;
}

inline void mf_culvert_clear(device float* src, device const uint* s_cell,
                             device const float* ser_q, constant Params& p) {
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const float* hd = blk + k * MF_CBLK;
        uint s0 = (uint)(hd[9] + 0.5f), n = (uint)(hd[10] + 0.5f);
        for (uint e = s0; e < s0 + n; ++e) {
            src[s_cell[e]] = 0.0f;
        }
        s0 = (uint)(hd[11] + 0.5f);
        n = (uint)(hd[12] + 0.5f);
        for (uint e = s0; e < s0 + n; ++e) {
            src[s_cell[e]] = 0.0f;
        }
    }
}

// culvert k's planned rate, state words and patch entries' rates for this step (k_culv_rate_subfv)
inline void mf_culvert_rate(device const float* s, device const float* V, device const float* eta,
                            device float* src, device const uint* s_cell,
                            device const float* ser_q, float dt, constant Params& p, uint k) {
    uint cb = mf_cbase(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + mf_cells(p) - cb;     // cw[e]: the float of culvert entry e
    float a = p.dx * p.dx;
    device const float* hd = blk + k * MF_CBLK;
    uint nh = (uint)(hd[5] + 0.5f), nt = (uint)(hd[6] + 0.5f);
    uint s_in = (uint)(hd[9] + 0.5f), n_in = (uint)(hd[10] + 0.5f);
    uint s_out = (uint)(hd[11] + 0.5f), n_out = (uint)(hd[12] + 0.5f);
    uint s_st = (uint)(hd[13] + 0.5f);
    uint l_in = (uint)(hd[17] + 0.5f), m_in = (uint)(hd[18] + 0.5f);
    uint l_out = (uint)(hd[19] + 0.5f), m_out = (uint)(hd[20] + 0.5f);
    float e_in = mf_patch_eta_sub(s, eta, s_cell, l_in, m_in, p.m, p.dry);
    float e_out = mf_patch_eta_sub(s, eta, s_cell, l_out, m_out, p.m, p.dry);
    float w_in = mf_patch_water(V, s_cell, s_in, n_in);
    float w_out = mf_patch_water(V, s_cell, s_out, n_out);
    float de = e_in - e_out;
    // blockage scenario (10.12.0): sticky once the inlet headwater reaches the trigger
    if (cw[s_st + 6u] == 0.0f && e_in - hd[0] >= hd[23]) {
        cw[s_st + 6u] = 1.0f;
    }
    bool bl = cw[s_st + 6u] != 0.0f;
    float q = 0.0f;
    if (hd[16] < 0.0f) {       // a pump on the link: state word 6 is its run flag
        q = mf_pump(blk + (uint)(hd[7] + 0.5f), nt, e_in, e_out, hd[2], hd[3], cw + s_st);
    } else if (de > 0.0f) {
        q = mf_ctab(blk + (uint)(hd[bl ? 21 : 7] + 0.5f), e_in - hd[0], de, hd[2], hd[3], nh, nt);
    } else if (de < 0.0f) {
        q = -mf_ctab(blk + (uint)(hd[bl ? 22 : 8] + 0.5f), e_out - hd[1], -de, hd[2], hd[4], nh,
                     nt);
    }
    float ain = (float)n_in * a, aout = (float)n_out * a;
    float mq = hd[16];
    float qeq = mq > 0.0f ? mq * fabs(de) * (ain * aout / (ain + aout)) / dt : 3.0e38f;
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
    float wsrc = q > 0.0f ? w_in : w_out;
    if (fabs(q) * dt > fabs(hd[15]) * wsrc) {
        q = (q > 0.0f ? 1.0f : -1.0f) * fabs(hd[15]) * wsrc / dt;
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
    for (uint e = g0; e < g0 + gn; ++e) {
        uint c = s_cell[e];
        float r = (aq > 0.0f && wsrc > 0.0f) ? aq * (fmax(V[c], 0.0f) / wsrc) : 0.0f;
        cw[e] = -r;
    }
    float give = aq / (float)rn;
    for (uint e = r0; e < r0 + rn; ++e) {
        cw[e] = give;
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

// books every culvert's planned patch rates into src, serially in deck order (k_culv_apply_subfv)
inline float mf_culvert_apply(device const float* V, device float* src, device const uint* s_cell,
                              device const float* ser_q, float dt, constant Params& p) {
    uint cb = mf_cbase(p);
    device const float* blk = ser_q + s_cell[cb - 1u];
    device float* cw = src + mf_cells(p) - cb;
    if (mf_culvert_shared(blk, p)) {
        // what the limiter (k_limit_subfv) may leave the links to take: the cell's water
        device const float* sh = blk + p.n_culv * MF_CBLK;
        const uint nc = (uint)(sh[0] + 0.5f), room = (uint)(sh[3] + 0.5f);
        mf_culvert_share_keep(src, cw, s_cell, blk, p);
        for (uint i = 0u; i < nc; ++i) {
            const uint c = s_cell[(uint)(sh[(uint)(sh[5u + i] + 0.5f)] + 0.5f)];
            cw[room + i] = fmax(V[c], 0.0f) / dt + cw[room + nc + i];
        }
        mf_culvert_share(cw, blk, 1.0f, p);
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
        for (uint e = g0; e < g0 + gn; ++e) {
            src[s_cell[e]] += cw[e];
            net += cw[e];
        }
        for (uint e = r0; e < r0 + rn; ++e) {
            src[s_cell[e]] += cw[e];
            net += cw[e];
        }
    }
    return net;
}

// -- kernels ---------------------------------------------------------------------------------------

// The step for a cell that a point source fills (16.0.2; mf_src_dt of kernels_fv.metal, by volume).
// S_WMAX knows only the water already there, so on dry ground a step used to be initial_tstep long
// whatever the inflow, and the whole step's inflow stood up in the source cell. Where the step would
// more than double the cell's volume Vc, the wave speed of the volume it ends at counts too:
// dt (un + sqrt(g hR)) <= cfl P / dx, P = the wet area and hR = V / P of V = Vc + q dt (k_cont_subfv's),
// un the cell's larger |velocity component|. P / dx, not dx: on a steep bed the water stands on a few
// low sub-cells and leaves through a side dx long, so it is gone in the time a wave takes to cross
// P / dx (at r = 1 or a cell wet all over, dx). hR drops where the water spreads onto the next
// sub-cell, so this is not monotone in dt: bisection, which keeps to the side where the step fits.
// The step is never cut below Vc / q, which doubles the volume and would be left alone: without that
// floor an established stream on a few low sub-cells kept its source cell all but empty, so the rule
// held for the whole run and took 5 to 20 times the steps at r = 8.
inline float mf_src_dt_sub(float dt, float q, float Vc, float un, float cfl, float dx, float g,
                           device const float* sc, uint m, float asub) {
    float V0 = fmax(Vc, 0.0f);
    if (!(q * dt > V0)) {
        return dt;
    }
    float lo = 0.0f, hi = dt, t = dt;
    for (uint k = 0u; k < 20u; ++k) {
        float Vn = V0 + q * t;
        float P = mf_cell_area(sc, m, asub, mf_invert_eta(sc, m, asub, Vn));
        if (t * (un + sqrt(g * Vn / fmax(P, asub))) <= cfl * fmax(P, asub) / dx) {
            lo = t;
            if (k == 0u) {
                break;                                 // the step already fits
            }
        } else {
            hi = t;
        }
        t = 0.5f * (lo + hi);
    }
    return fmax(lo > 0.0f ? lo : hi, V0 / q);
}

// the largest rate series k has anywhere in ta..tb; leaves the cursor at ta, so the later look-up of
// a time in ta..tb only moves it forward
inline float mf_series_max(uint k, float ta, float tb, device const uint* ser_off,
                           device const float* ser_t, device const float* ser_q,
                           device uint* cursor) {
    uint a = ser_off[k], b = ser_off[k + 1];
    float q = mf_series(k, ta, ser_off, ser_t, ser_q, cursor);
    if (b <= a || !(tb > ta) || ta >= ser_t[b - 1]) return q;
    uint j = (ta <= ser_t[a]) ? a : cursor[k];
    for (; j < b && ser_t[j] < tb; ++j) {
        if (ser_t[j] >= ta) q = fmax(q, ser_q[j]);
    }
    if (j < b && j > a) {                              // tb is between two points: the rate there
        float span = ser_t[j] - ser_t[j - 1];
        q = fmax(q, ser_q[j - 1] + (tb - ser_t[j - 1]) / span * (ser_q[j] - ser_q[j - 1]));
    }
    return q;
}

// one thread: this step's dt from the max wave speed, and the source rates
kernel void k_begin_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    float wmax = as_type<float>(st[S_WMAX]);
    float cfl = fmin(p.alpha, MF_CFL_CAP);
    float dt = (wmax > 0.0f) ? cfl * p.dx / wmax : p.dt0;
    if (p.dt0 > 0.0f) dt = fmin(dt, p.dt0);
    float remain = p.t_end - sf[S_T];
    if (dt > remain) dt = remain;
    st[S_WNEXT] = 0u;
    float qin = 0.0f;
    if (p.n_culv != 0u) {
        mf_culvert_clear(src, s_cell, ser_q, p);   // before the point sources, which a cell may share
    }
    // the inflow's own wave speed counts in the CFL (mf_src_dt_sub); sources sharing a cell are
    // summed first. The step takes the rate at its end, which a shorter step moves, so the cut is
    // made for the largest rate in the step: once, not again for each new end. A peak that falls at
    // once is then jumped only where it falls within the cut step (coarse cells). (A loop that cleared and summed src for every new end was miscompiled by
    // an OpenCL driver, PoCL 7.2: each source's water went in twice.)
    float ts = p.t0 + sf[S_T];
    for (uint i = 0; i < p.n_src; ++i) src[s_cell[i]] = 0.0f;
    for (uint i = 0; i < p.n_src; ++i) {
        src[s_cell[i]] += mf_series_max(s_series[i], ts, ts + dt, ser_off, ser_t, ser_q, cursor);
    }
    for (uint i = 0; i < p.n_src; ++i) {
        uint e = s_cell[i];
        if (src[e] > 0.0f) {
            float vf = MF_HVEL * p.dx * p.dx;
            dt = mf_src_dt_sub(dt, src[e], V[e],
                               fmax(fabs(mf_vel(Px[e], V[e], vf)), fabs(mf_vel(Py[e], V[e], vf))),
                               cfl, p.dx, p.g, s + (size_t)e * p.m, p.m, p.wsub * p.wsub);
        }
    }
    // the rates of the step
    for (uint i = 0; i < p.n_src; ++i) src[s_cell[i]] = 0.0f;
    for (uint i = 0; i < p.n_src; ++i) {
        float q = mf_series(s_series[i], ts + dt, ser_off, ser_t, ser_q, cursor);
        src[s_cell[i]] += q;
        qin += q;
    }
    sf[S_DT] = (remain > 0.0f) ? dt : 0.0f;
    sf[S_QIN] = qin;
    st[S_QOUT] = 0u;
    st[S_QOUT2] = 0u;
}

// every cell: water-surface elevation from the current volume
kernel void k_eta_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f) return;
    uint nx = p.nx;
    uint r = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = r * nx + c;
    float asub = p.wsub * p.wsub;
    device const float* sc = s + (size_t)i * p.m;
    eta[i] = (ok[i] != 0) ? mf_invert_eta(sc, p.m, asub, V[i]) : sc[0];
}

// FREE-edge outflow floor: the Manning normal-depth velocity that the water-surface slope to the
// inner cell drives through this face's sub-grid conveyance (area A, top width W, roughness nc2).
// At a coarse cell a narrow sub-grid outlet carries the flow at a far higher velocity than the
// cell's bulk u, so the pure transmissive flux (A * bulk u) under-drains and the valley ponds; this
// floor restores the drainage. It is 0 when the surface does not slope outward (slope <= 0), so a
// lake at rest at a FREE edge stays at rest, and at native resolution the bulk u already exceeds it.
// Boann 14.0.0: the slope is the smaller of the surface fall and the fall of the cells' lowest
// sub-cell (zc, zin) to the edge. On the surface fall alone it fed itself (it drained the edge
// cell, which steepened the surface into it, which raised it), and the momentum it carried out
// backed a river up 2.5 m over a 1.42 m normal depth at r = 1.
inline float mf_subfv_und(float etac, float etain, float A, float W, float nc2c, float dx, float zc,
                          float zin) {
    if (A <= 0.0f) return 0.0f;
    float slope = fmin(etain - etac, zin - zc) / dx;
    if (slope <= MF_SLOPE_EPS) return 0.0f;   // deadband: no drainage drive below this surface slope
    float Rh = A / fmax(W, 1e-9f);
    return sqrt(slope) * pow(Rh, 2.0f / 3.0f) / sqrt(fmax(nc2c, 1e-12f));
}

// one FREE domain-edge face (Boann 14.0.0). The ground and the water go on past the edge: a ghost
// cell beyond it holds the edge cell's surface lowered by dzo (<= 0: the fall of the lowest sub-cell
// from the inward cell to the edge cell, none where it rises, or the surface's own fall into the
// edge cell if that is more), read on the same edge sub-bed profile zf, with
// the edge cell's velocity, its outward part raised to the floor und and an inward part cut to 0.
// The face takes the interior HLLC flux between the two, so in uniform flow the edge passes what an
// interior face does and a river leaves the grid at its normal depth (it once passed A u^2 + g I1 of
// the edge cell alone, a little less than each sloping interior face, and the river backed up about
// 15 % over the last cells). A, W, I1: the edge cell's own reconstruction on zf; sgn: the outward
// sign. A face that would draw water in is a wall (pressure only).
inline F3 mf_subfv_edge(device const float* zf, uint R, float wsub, float etac, float A, float W,
                        float I1, float un, float ut, float dzo, float und, float sgn, float g) {
    F3 f; f.A = 0.0f; f.Fn = g * I1; f.Ft = 0.0f; f.smax = 0.0f;
    if (A <= 0.0f) return f;
    // Boann 17.0.5: the floor stops at the wave speed of the face's own section. Water that still speeds
    // up, lifted past it, took out more momentum than came in and left a false spike behind the edge
    und = fmin(und, sqrt(g * A / fmax(W, 1.0e-12f)));
    if (und > 0.0f) un = sgn > 0.0f ? fmax(un, und) : fmin(un, -und);
    un = sgn > 0.0f ? fmax(un, 0.0f) : fmin(un, 0.0f);   // outflow only: nothing enters from outside
    float Ag, Wg, I1g;
    mf_face_recon(zf, R, wsub, etac + dzo, &Ag, &Wg, &I1g);
    F3 h = sgn > 0.0f ? mf_hllc_sub(A, W, I1, un, ut, Ag, Wg, I1g, un, ut, g)
                      : mf_hllc_sub(Ag, Wg, I1g, un, ut, A, W, I1, un, ut, g);
    if (h.A * sgn >= 0.0f) return h;
    return f;
}

// every face: HLLC flux of the Audusse-reconstructed sub-grid states
kernel void k_faces_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    if (sf[S_DT] <= 0.0f) return;
    uint nx = p.nx, ny = p.ny, r = p.r, R = r;
    uint row = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    float g = p.g, wsub = p.wsub, dx = p.dx;
    float vfloor = MF_HVEL * dx * dx;
    uint fm = p.free_mask;

    if (gid.y < p.wr) {               // x-face at (row, face col c), 0..nx
        uint fcol = c;
        device const float* zf = zfx + ((size_t)row * (nx + 1) + fcol) * R;
        F3 f; f.A = 0.0f; f.Fn = 0.0f; f.Ft = 0.0f; f.smax = 0.0f;
        if (fcol > 0u && fcol < nx) {
            uint l = row * nx + fcol - 1u;
            uint rr = l + 1u;
            if (ok[l] != 0 && ok[rr] != 0) {
                float AL, WL, I1L, AR, WR, I1R;
                mf_face_recon(zf, R, wsub, eta[l], &AL, &WL, &I1L);
                mf_face_recon(zf, R, wsub, eta[rr], &AR, &WR, &I1R);
                float uL = mf_vel(Px[l], V[l], vfloor), vL = mf_vel(Py[l], V[l], vfloor);
                float uR = mf_vel(Px[rr], V[rr], vfloor), vR = mf_vel(Py[rr], V[rr], vfloor);
                f = mf_hllc_sub(AL, WL, I1L, uL, vL, AR, WR, I1R, uR, vR, g);
                if (p.side != 0u && (ok[l] & MF_OK_SIDEX) != 0u) {
                    uint l2 = (fcol >= 2u && ok[l - 1u] != 0) ? l - 1u : l;
                    uint r2 = (fcol + 1u < nx && ok[rr + 1u] != 0) ? rr + 1u : rr;
                    uint fe = row * (nx + 1u) + fcol;
                    fxN[(size_t)ny * (nx + 1u) + fe] =
                        mf_face_entry(&f, fe, 0u, l, rr, l2, r2, zf, R, wsub, AL, AR, I1L, I1R, uL,
                                      vL, uR, vR, s, V, Px, Py, eta, ok, ser_q, ser_off, ser_t,
                                      p.t0 + sf[S_T], vfloor, p);
                }
            }
        } else if (fcol == 0u) {      // west edge, cell is the + side
            uint i = row * nx;
            if (ok[i] != 0) {
                float A, W, I1; mf_face_recon(zf, R, wsub, eta[i], &A, &W, &I1);
                float u = mf_vel(Px[i], V[i], vfloor), v = mf_vel(Py[i], V[i], vfloor);
                if (fm & MF_W) {
                    bool hin = nx > 1u && ok[i + 1u] != 0;
                    float zc = s[(size_t)i * p.m];                       // lowest sub-cells
                    float zin = hin ? s[(size_t)(i + 1u) * p.m] : zc;
                    float deo = hin ? fmin(eta[i] - eta[i + 1u], 0.0f) : 0.0f;          // surface fall
                    float und = hin ? mf_subfv_und(eta[i], eta[i + 1u], A, W, nc2[i], dx, zc, zin) : 0.0f;
                    f = mf_subfv_edge(zf, R, wsub, eta[i], A, W, I1, u, v, fmin(fmin(zc - zin, 0.0f), deo), und,
                                      -1.0f, g);
                }
                else { f.Fn = g * I1; }
            }
        } else {                      // east edge, cell is the - side
            uint i = row * nx + nx - 1u;
            if (ok[i] != 0) {
                float A, W, I1; mf_face_recon(zf, R, wsub, eta[i], &A, &W, &I1);
                float u = mf_vel(Px[i], V[i], vfloor), v = mf_vel(Py[i], V[i], vfloor);
                if (fm & MF_E) {
                    bool hin = nx > 1u && ok[i - 1u] != 0;
                    float zc = s[(size_t)i * p.m];                       // lowest sub-cells
                    float zin = hin ? s[(size_t)(i - 1u) * p.m] : zc;
                    float deo = hin ? fmin(eta[i] - eta[i - 1u], 0.0f) : 0.0f;          // surface fall
                    float und = hin ? mf_subfv_und(eta[i], eta[i - 1u], A, W, nc2[i], dx, zc, zin) : 0.0f;
                    f = mf_subfv_edge(zf, R, wsub, eta[i], A, W, I1, u, v, fmin(fmin(zc - zin, 0.0f), deo), und,
                                      1.0f, g);
                }
                else { f.Fn = g * I1; }
            }
        }
        uint fi = row * (nx + 1u) + fcol;
        fxA[fi] = f.A; fxN[fi] = f.Fn; fxT[fi] = f.Ft;
        if (f.smax > as_type<float>(st[S_WNEXT]))
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_WNEXT), as_type<uint>(f.smax),
                                      memory_order_relaxed);
    }

    if (gid.x < p.wc) {               // y-face at (face row, col c), 0..ny. Normal +y = south.
        uint frow = row;
        device const float* zf = zfy + ((size_t)frow * nx + c) * R;
        F3 f; f.A = 0.0f; f.Fn = 0.0f; f.Ft = 0.0f; f.smax = 0.0f;
        if (frow > 0u && frow < ny) {
            uint u = (frow - 1u) * nx + c;
            uint d = u + nx;
            if (ok[u] != 0 && ok[d] != 0) {
                float AU, WU, I1U, AD, WD, I1D;
                mf_face_recon(zf, R, wsub, eta[u], &AU, &WU, &I1U);
                mf_face_recon(zf, R, wsub, eta[d], &AD, &WD, &I1D);
                // normal is +y (v-component rides normal), tangential is +x (u)
                float nU = mf_vel(Py[u], V[u], vfloor), tU = mf_vel(Px[u], V[u], vfloor);
                float nD = mf_vel(Py[d], V[d], vfloor), tD = mf_vel(Px[d], V[d], vfloor);
                f = mf_hllc_sub(AU, WU, I1U, nU, tU, AD, WD, I1D, nD, tD, g);
                if (p.side != 0u && (ok[u] & MF_OK_SIDEY) != 0u) {
                    uint u2 = (frow >= 2u && ok[u - nx] != 0) ? u - nx : u;
                    uint d2 = (frow + 1u < ny && ok[d + nx] != 0) ? d + nx : d;
                    uint fe = frow * nx + c;
                    fyN[(size_t)(ny + 1u) * nx + fe] =
                        mf_face_entry(&f, fe, 1u, u, d, u2, d2, zf, R, wsub, AU, AD, I1U, I1D, nU,
                                      tU, nD, tD, s, V, Py, Px, eta, ok, ser_q, ser_off, ser_t,
                                      p.t0 + sf[S_T], vfloor, p);
                }
            }
        } else if (frow == 0u) {      // north edge, cell is the + (south) side
            uint i = c;
            if (ok[i] != 0) {
                float A, W, I1; mf_face_recon(zf, R, wsub, eta[i], &A, &W, &I1);
                float nv = mf_vel(Py[i], V[i], vfloor), tu = mf_vel(Px[i], V[i], vfloor);
                if (fm & MF_N) {
                    bool hin = ny > 1u && ok[i + nx] != 0;
                    float zc = s[(size_t)i * p.m];                       // lowest sub-cells
                    float zin = hin ? s[(size_t)(i + nx) * p.m] : zc;
                    float deo = hin ? fmin(eta[i] - eta[i + nx], 0.0f) : 0.0f;          // surface fall
                    float und = hin ? mf_subfv_und(eta[i], eta[i + nx], A, W, nc2[i], dx, zc, zin) : 0.0f;
                    f = mf_subfv_edge(zf, R, wsub, eta[i], A, W, I1, nv, tu, fmin(fmin(zc - zin, 0.0f), deo), und,
                                      -1.0f, g);
                }
                else { f.Fn = g * I1; }
            }
        } else {                      // south edge, cell is the - side
            uint i = (ny - 1u) * nx + c;
            if (ok[i] != 0) {
                float A, W, I1; mf_face_recon(zf, R, wsub, eta[i], &A, &W, &I1);
                float nv = mf_vel(Py[i], V[i], vfloor), tu = mf_vel(Px[i], V[i], vfloor);
                if (fm & MF_S) {
                    bool hin = ny > 1u && ok[i - nx] != 0;
                    float zc = s[(size_t)i * p.m];                       // lowest sub-cells
                    float zin = hin ? s[(size_t)(i - nx) * p.m] : zc;
                    float deo = hin ? fmin(eta[i] - eta[i - nx], 0.0f) : 0.0f;          // surface fall
                    float und = hin ? mf_subfv_und(eta[i], eta[i - nx], A, W, nc2[i], dx, zc, zin) : 0.0f;
                    f = mf_subfv_edge(zf, R, wsub, eta[i], A, W, I1, nv, tu, fmin(fmin(zc - zin, 0.0f), deo), und,
                                      1.0f, g);
                }
                else { f.Fn = g * I1; }
            }
        }
        uint fi = frow * nx + c;
        fyA[fi] = f.A; fyN[fi] = f.Fn; fyT[fi] = f.Ft;
        if (f.smax > as_type<float>(st[S_WNEXT]))
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_WNEXT), as_type<uint>(f.smax),
                                      memory_order_relaxed);
    }
}

// every cell: the positivity limiter. lim = the share of this cell's outgoing face fluxes it can
// pay for from its volume this step (1 = all of it, the usual case). The edge outflow is booked in
// k_cont, after the limit.
kernel void k_limit_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) return;
    uint nx = p.nx;
    uint row = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = row * nx + c;
    uint fx = row * (nx + 1u) + c;
    float out = fmax(fxA[fx + 1u], 0.0f) + fmax(-fxA[fx], 0.0f)
              + fmax(fyA[i + nx], 0.0f) + fmax(-fyA[i], 0.0f);
    float need = out * dt;
    float have = fmax(V[i], 0.0f);
    if (p.n_culv != 0u) {
        // what a culvert / pump draws this step is spoken for (at most kcap of the cell's volume)
        have = fmax(V[i] + fmin(src[i], 0.0f) * dt, 0.0f);
    }
    lim[i] = (ok[i] != 0 && need > have) ? have / need : 1.0f;
}

// the scale of one face's flux: its donor cell's lim (the cell the water leaves); 1 when no water
// crosses, so a pressure-only flux (still water against a wall or a dry neighbour) is never scaled
inline float mf_face_lim(float fa, device const float* lim, uint minus, uint plus) {
    return (fa > 0.0f) ? lim[minus] : ((fa < 0.0f) ? lim[plus] : 1.0f);
}

// every cell: finite-volume update with the well-balanced bed source, friction, V>=0 clip, maxima
kernel void k_cont_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) return;
    uint nx = p.nx, ny = p.ny, R = p.r;
    uint row = p.r0 + gid.y;
    uint c = p.c0 + gid.x;
    uint i = row * nx + c;
    float g = p.g, wsub = p.wsub, dx = p.dx;
    float asub = wsub * wsub;
    uint fx = row * (nx + 1u) + c;       // left x-face; right is fx+1
    device const float* sc = s + (size_t)i * p.m;

    // bed source: this cell's first moment at its four faces, from its own eta
    float etaI = eta[i];
    device const float* zfxR = zfx + ((size_t)row * (nx + 1) + c + 1) * R;
    device const float* zfxL = zfx + ((size_t)row * (nx + 1) + c) * R;
    device const float* zfyD = zfy + ((size_t)(row + 1) * nx + c) * R;
    device const float* zfyU = zfy + ((size_t)row * nx + c) * R;
    float A_, W_, I1xR, I1xL, I1yD, I1yU;
    mf_face_recon(zfxR, R, wsub, etaI, &A_, &W_, &I1xR);
    mf_face_recon(zfxL, R, wsub, etaI, &A_, &W_, &I1xL);
    mf_face_recon(zfyD, R, wsub, etaI, &A_, &W_, &I1yD);
    mf_face_recon(zfyU, R, wsub, etaI, &A_, &W_, &I1yU);
    float bedx = g * (I1xR - I1xL);
    float bedy = g * (I1yD - I1yU);

    // each face's flux scaled by its donor cell's lim (k_limit_subfv); a domain-edge face has this
    // cell on both sides (the edge only lets water out, so this cell is its donor)
    uint iW = (c > 0u) ? i - 1u : i, iE = (c + 1u < nx) ? i + 1u : i;
    uint iN = (row > 0u) ? i - nx : i, iS = (row + 1u < ny) ? i + nx : i;
    float sW = mf_face_lim(fxA[fx], lim, iW, i), sE = mf_face_lim(fxA[fx + 1u], lim, i, iE);
    float sN = mf_face_lim(fyA[i], lim, iN, i), sS = mf_face_lim(fyA[i + nx], lim, i, iS);
    float aW = sW * fxA[fx], aE = sE * fxA[fx + 1u], aN = sN * fyA[i], aS = sS * fyA[i + nx];
    float dV = -dt * ((aE - aW) + (aS - aN)) + src[i] * dt;
    // the cell is the + side of its west / north face: a structure or bridge face keeps that side's
    // own normal momentum flux in the second half of fxN / fyN (mf_face_entry)
    float nW = fxN[fx], nN = fyN[i];
    if (p.side != 0u) {
        if (c > 0u && (ok[i - 1u] & MF_OK_SIDEX) != 0u) nW = fxN[(size_t)ny * (nx + 1u) + fx];
        if (row > 0u && (ok[i - nx] & MF_OK_SIDEY) != 0u) nN = fyN[(size_t)(ny + 1u) * nx + i];
    }
    float dPx = -dt * ((sE * fxN[fx + 1u] - sW * nW) + (sS * fyT[i + nx] - sN * fyT[i])) + dt * bedx;
    float dPy = -dt * ((sE * fxT[fx + 1u] - sW * fxT[fx]) + (sS * fyN[i + nx] - sN * nN)) + dt * bedy;
    // the domain-edge outflow, after the limit (an edge face only lets water out; a closed edge
    // carries no water)
    float outflow = 0.0f;
    if (c == 0u) outflow += fmax(-aW, 0.0f);
    if (c + 1u == nx) outflow += fmax(aE, 0.0f);
    if (row == 0u) outflow += fmax(-aN, 0.0f);
    if (row + 1u == ny) outflow += fmax(aS, 0.0f);

    float Vn = V[i] + dV;
    float Pxn = Px[i] + dPx;
    float Pyn = Py[i] + dPy;
    if (p.n_culv != 0u && src[i] < 0.0f && Vn > 0.0f) {
        // a culvert / pump intake cell: the water drawn takes its share of the cell's momentum
        float Vpre = Vn - src[i] * dt;
        float fk = Vn / Vpre;
        Pxn *= fk;
        Pyn *= fk;
    }

    float clip = 0.0f;
    if (Vn < 0.0f) { clip = -Vn; Vn = 0.0f; Pxn = 0.0f; Pyn = 0.0f; }

    // invert to the new eta, friction with the cell hydraulic depth V/P and composite roughness
    float etaN = mf_invert_eta(sc, p.m, asub, Vn);
    float P = mf_cell_area(sc, p.m, asub, etaN);
    float vfloor = MF_HVEL * dx * dx;
    float un = mf_vel(Pxn, Vn, vfloor), vn = mf_vel(Pyn, Vn, vfloor);
    float hR = (P > 0.0f) ? Vn / fmax(P, 1.0e-12f) : 0.0f;
    float spd = sqrt(un * un + vn * vn);
    if (spd > 0.0f && hR > MF_HVEL) {
        float a = g * nc2[i] * dt * spd / pow(fmax(hR, MF_HVEL), 4.0f / 3.0f);
        float cf = 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));   // = (1 + sqrt(1 + 4a)) / 2, no cancellation near 1
        Pxn /= cf; Pyn /= cf;
    }
    if (p.n_bface != 0u && Vn > vfloor) {
        // pier drag of the cell's bridge faces (mf_bdrag_sub), each component solved exactly as
        // the friction above: P = P* / ((1 + sqrt(1 + 4a)) / 2), a = dt k |u*|
        float kx = 0.0f, ky = 0.0f;
        if (c + 1u < nx && (ok[i] & MF_OK_BX) != 0u)
            kx += mf_bdrag_sub(ser_q, fx + 1u, 0u, zfxR, R, wsub, etaN, p);
        if (c > 0u && (ok[i - 1u] & MF_OK_BX) != 0u)
            kx += mf_bdrag_sub(ser_q, fx, 0u, zfxL, R, wsub, etaN, p);
        if (row + 1u < ny && (ok[i] & MF_OK_BY) != 0u)
            ky += mf_bdrag_sub(ser_q, i + nx, 1u, zfyD, R, wsub, etaN, p);
        if (row > 0u && (ok[i - nx] & MF_OK_BY) != 0u)
            ky += mf_bdrag_sub(ser_q, i, 1u, zfyU, R, wsub, etaN, p);
        if (kx > 0.0f) {
            float a = dt * kx * fabs(Pxn / Vn);
            Pxn /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
        }
        if (ky > 0.0f) {
            float a = dt * ky * fabs(Pyn / Vn);
            Pyn /= 1.0f + 2.0f * a / (1.0f + sqrt(1.0f + 4.0f * a));
        }
    }
    if (Vn <= vfloor) { Pxn = 0.0f; Pyn = 0.0f; }   // near-dry cell carries no momentum (matches ref)
    if (ok[i] == 0) { Vn = 0.0f; Pxn = 0.0f; Pyn = 0.0f; }
    V[i] = Vn; Px[i] = Pxn; Py[i] = Pyn;
    etaN = (ok[i] != 0) ? mf_invert_eta(sc, p.m, asub, Vn) : sc[0];
    eta[i] = etaN;

    float zbed = sc[0];
    float h = etaN - zbed;
    float th = (p.t0 + sf[S_T] + dt) / 3600.0f;
    float wcell = 0.0f, vmagn = 0.0f;
    if (h > MF_HVEL) {
        // the CFL limit keeps the speed BEFORE friction (un, vn): it is the larger of the two, and
        // the shorter step it gives is what holds the V >= 0 clip down on coarse cells (Lake Delhi
        // at r = 8: 1.7 % of the water is clip with it, 6.8 % with the speed after friction).
        float cc = sqrt(g * fmax(hR, 0.0f));
        wcell = fmax(fabs(un), fabs(vn)) + cc;
        // the peak-velocity grid takes the speed the cell CARRIES into the next step, after
        // friction and the near-dry reset (as kernels_fv.metal). The speed before friction is an
        // intermediate: in a film of water it is momentum over almost no volume, thousands of m/s
        // for one step.
        float uc = mf_vel(Pxn, Vn, vfloor), vc = mf_vel(Pyn, Vn, vfloor);
        vmagn = sqrt(uc * uc + vc * vc);
    }
    if (h > p.dry) {
        if (h > hmax[i]) { hmax[i] = h; tmax[i] = th; }
        // arrival per sub-cell (Boann 7.0.0): arr holds m slots per coarse
        // cell, one per sorted sub-elevation (sc ascending, absolute); slot k is stamped when the
        // level stands arr_depth over sub-cell k. Slots fill in order; a stamped top slot = done.
        device float* ac = arr + (size_t)i * p.m;
        for (uint k = 0; k < p.m && ac[p.m - 1u] == MF_NODATA; ++k) {
            if (ac[k] != MF_NODATA) {
                continue;
            }
            if (etaN - sc[k] > p.arr_depth) {
                ac[k] = th;
            } else {
                break;
            }
        }
    }
    if (vmagn > vmax[i]) vmax[i] = vmagn;
    if (h > p.dry) {
        float dv = h * vmagn;
        uint j = mf_cells(p) + i;
        if (dv > vmax[j]) {
            vmax[j] = dv;
        }
    }

    float cl = simd_sum(clip);
    float wm = simd_max(wcell);
    float tot = simd_sum(outflow);
    if (simd_is_first()) {
        if (tot != 0.0f)
            mf_book(st, S_QOUT, S_QOUT2, tot, MF_FINE);
        if (wm > 0.0f)
            atomic_fetch_max_explicit((device atomic_uint*)(st + S_WNEXT), as_type<uint>(wm),
                                      memory_order_relaxed);
        if (cl > 0.0f)
            atomic_fetch_add_explicit((device atomic_uint*)(st + S_CLIP),
                                      uint(cl / MF_FIX + 0.5f), memory_order_relaxed);
    }
}

// one thread: close the step
kernel void k_end_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) return;
    sf[S_T] = sf[S_T] + dt;
    st[S_STEPS] = st[S_STEPS] + 1u;
    sf[S_MINDT] = fmin(sf[S_MINDT], dt);
    sf[S_LASTDT] = dt;
    sf[S_VOUT] += mf_booked(st, S_QOUT, S_QOUT2, MF_FINE) * dt;
    sf[S_VIN] += sf[S_QIN] * dt;
    st[S_WMAX] = st[S_WNEXT];
}

// one thread per culvert / pump: plan its rate for this step (mf_culvert_rate), after k_eta_subfv
// has the step's levels and k_begin_subfv has cleared the patch src. Dispatched only when
// p.n_culv != 0 (subfv_backend._subfv_plan, the CPU mf_run_batch).
kernel void k_culv_rate_subfv(MF_ARGS_SUBFV) {
    if (gid.x >= p.n_culv) {
        return;
    }
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    mf_culvert_rate(s, V, eta, src, s_cell, ser_q, dt, p, gid.x);
}

// one thread: book every culvert's planned rates into src in deck order and their net (zero but
// for rounding) into Vin, after k_culv_rate_subfv
kernel void k_culv_apply_subfv(MF_ARGS_SUBFV) {
    device float* sf = (device float*)st;
    float dt = sf[S_DT];
    if (dt <= 0.0f) {
        return;
    }
    sf[S_VIN] += mf_culvert_apply(V, src, s_cell, ser_q, dt, p) * dt;
}

// One thread, after the limiter, on a deck whose links share cells only: the draws on them again,
// now that the faces are settled (kernels_acc9.metal's k_draw). k_culv_apply_subfv could count on
// the water in the cell alone, and the limiter kept that much; what more the links asked for and
// the cell has after all is moved too.
kernel void k_culv_draw_subfv(MF_ARGS_SUBFV) {
    if (gid.x != 0u || gid.y != 0u || p.n_culv == 0u) {
        return;
    }
    device float* sf = (device float*)st;
    const float dt = sf[S_DT];
    device const float* blk = ser_q + s_cell[mf_cbase(p) - 1u];
    if (dt <= 0.0f || !mf_culvert_shared(blk, p)) {
        return;
    }
    device float* cw = src + mf_cells(p) - mf_cbase(p);
    if (mf_culvert_share_was_cut(cw, blk, p)) {
        device const float* sh = blk + p.n_culv * MF_CBLK;
        const uint nc = (uint)(sh[0] + 0.5f), room = (uint)(sh[3] + 0.5f);
        for (uint i = 0u; i < nc; ++i) {
            const uint C = s_cell[(uint)(sh[(uint)(sh[5u + i] + 0.5f)] + 0.5f)];
            const uint r = C / p.nx, c = C % p.nx, fx = r * (p.nx + 1u) + c;
            const bool on = r >= p.r0 && r < p.r0 + p.wr && c >= p.c0 && c < p.c0 + p.wc;
            float w = fmax(V[C], 0.0f);
            float net = 0.0f, by = w;
            if (on) {                              // else dry, and its faces were not computed
                // as k_cont_subfv moves them: each scaled by the cell the water leaves
                const uint iW = c > 0u ? C - 1u : C, iE = c + 1u < p.nx ? C + 1u : C;
                const uint iN = r > 0u ? C - p.nx : C, iS = r + 1u < p.ny ? C + p.nx : C;
                const float aW = mf_face_lim(fxA[fx], lim, iW, C) * fxA[fx];
                const float aE = mf_face_lim(fxA[fx + 1u], lim, C, iE) * fxA[fx + 1u];
                const float aN = mf_face_lim(fyA[C], lim, iN, C) * fyA[C];
                const float aS = mf_face_lim(fyA[C + p.nx], lim, C, iS) * fyA[C + p.nx];
                net = -dt * ((aE - aW) + (aS - aN));
                by += dt * (fabs(aE) + fabs(aW) + fabs(aS) + fabs(aN));
            }
            // less the rounding of the sum
            cw[room + i] = ((w + net) - 3.0e-7f * by) / dt + cw[room + nc + i];
        }
        mf_culvert_settle(src, cw, s_cell, blk, p);
    }
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * MF_CBLK + 15u] < 0.0f) {
            mf_culvert_share_book(cw, blk, k, dt, p);
        }
    }
}
