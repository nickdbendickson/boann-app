// Boann 9.0.0 NIT sub-grid local-inertial kernels (replaces the sub-grid local-inertial solver of
// Boann 3.79-8.x). Written from the Boann 9.0 clean-engine spec (sections "NIT sub-grid solver",
// "Dry cells, positivity and continuity", "Boundaries", "Time series, sources and step order",
// "Reductions", "Outputs and maxima") and Segais's clean-room NIT, after Nithila Devi & Kuiry
// (2024) [N24] with the compound conveyance of van Ormondt et al. (2025) [vO25] and the local-
// inertial update of Bates et al. (2010) [B10]. nit_ref.py is the float64 NumPy statement of the
// same step; every formula here is written in the same order of operations, so the float64 CPU
// build agrees with it to rounding.
//
// One source, two precisions: `nreal` is float on the GPU (Metal) and double in the CPU build
// (cpu_kernels_nit.cpp; cpu_kernels_nit_f32.cpp builds the float version on the CPU, to test the GPU
// arithmetic where there is no Mac). No atomics: every total is reduced row by row in a fixed order
// (k_rows_nit, then k_end_nit over the rows), so a CPU run is the same bit for bit on any number
// of cores (spec "Reductions").
//
// Step (spec "One step, in order"): k_begin (dt, landing on the next event or knot; series sampled at
// the step's midpoint) -> k_faces (inner + edge faces from the old state) -> k_limit (positivity
// factor per cell; available water = held + this step's inflow and rain) -> k_scale (each face by
// its donor's factor) -> k_cont (continuity on volume, clamp at 0) -> k_point (point inflows in deck
// order) -> k_eta (rain, point levels, level from volume) -> k_track (maxima, arrival, next step's
// speeds) -> k_rows / k_end (totals, clock).

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
typedef float nreal;
#else
#ifndef NIT_REAL
#if defined(MF_OCL)
// the OpenCL build (ocl_shim.h defines MF_CPU and MF_OCL) runs float32 as Metal does: the host
// gives it float32 buffers (nit_backend.real_dtype)
#define NIT_REAL float
#else
#define NIT_REAL double
#endif
#endif
typedef NIT_REAL nreal;
#endif

#define NIT_G 9.81
#define NIT_H_DRY 1.0e-3
#define NIT_H_VEL 0.01
#define NIT_FILL 1.25     // a level edge's water outside counts in the step where it is this much deeper
#define NIT_A_DRY 1.0e-9
#define NIT_K_MIN 1.0e-10
#define NIT_BIG 1.0e30

// edge kinds
#define E_CLOSED 0u
#define E_FREE 1u
#define E_HFIX 2u
#define E_HVAR 3u
// point kinds
#define P_QVAR 0u
#define P_HFIX 1u
#define P_HVAR 2u
#define P_CULV 3u     // a culvert's inlet or outlet cell: pval holds this step's planned volume
#define P_CSTATE 4u   // a culvert's level cell or state word (pval); no cell update reads it

// cst slots (nreal)
#define C_T 0
#define C_TEND 1
#define C_DT 2
#define C_DTMAX 3
#define C_ALPHA 4
#define C_DX 5
#define C_DXF 6
#define C_ASUB 7
#define C_ARR 8
#define C_WSIG 9
#define C_RATE 10
#define C_STEPS 11
#define C_MINDT 12
#define C_LASTDT 13
#define C_VIN 14
#define C_VOUT 15
#define C_VRAIN 16
#define C_VCLIP 17
#define C_RAIN 18
#define C_QIN 19
#define C_HMAX 20
#define C_VMAX 21
#define C_TNEXT 22
#define C_EPS 23
#define C_THMIN 24        // theta blend floor (Params.theta = 1)
#define C_GLO 25          // bed-slope gate: drop weight 0 at or below this bed slope
#define C_GHI 26          // ... and 1 at or above this one (Params.gate = 1)
#define C_RAIND 27        // rainfall losses (Params.loss = 1): gross rain depth this batch (m)
#define C_FLOOR 28        // 1: the slope rule's depth floor (nitfloor 1, 13.2.0); 0: off
#define C_HOLD 29         // the full step the run holds (15.0.0); 0: chosen anew at the next one
#define C_FULL 30         // the full step in hand: the faces are updated over it, once
#define C_PART 31         // the time of it still to go after this step (it may end half way)
#define C_W 32            // how far the discharges go in this step, as a share of the way still to go
#define C_REST 33         // 1: this step is the rest of a full step, whose faces stand
#define C_LEFT 34         // the time from the end of this step to the end of the whole full step
#define C_GRAIN 35        // float32: the smallest parcel the rain falls in (m3), a power of two (nit_rain)
#define C_OWED 36         // float32: what the clock (C_T) is behind the steps taken, by rounding (s)
#define C_SOFT 37         // no step of the batch starts at or after this: a .mass row is due
#define C_WALL 38          // the bed of the pixels outside the grid (no-data, padding); NIT_BIG: none
#define C_WORDS 40

// per-cell reduction slots (red), summed / maxed row by row
#define R_CLIP 0
#define R_EIN 1
#define R_EOUT 2
#define R_RAIN 3
#define R_LVL 4
#define R_WSIG 5
#define R_RATE 6
#define R_HMAX 7
#define R_VMAX 8
#define NIT_NR 9

// per-cell maxima (mx)
#define M_ETA 0
#define M_TMAX 1
#define M_VMAX 2
#define M_DV 3
#define M_H 4
#define NIT_NM 5

struct Params {
    uint nx, ny;
    uint r, m;            // sub-edges per face, sub-cells per cell (r * r)
    uint n_p;             // point lines (QVAR inflows and HFIX / HVAR levels), deck order
    uint n_series;
    uint rain1;           // rainfall series index + 1, 0 = no rain
    uint rule;            // face rule: 0 slope, 1 subedge
    uint gate;            // 1: the slope rule's drop is weighted by the bed-slope gate (10.5.0)
    uint theta;           // 1: adaptive theta blend of the upstream face's old discharge (10.5.0)
    uint n_culv;          // culverts (0: none); their block is ser_v[cblk ..)
    uint cblk;
    uint n_bface;         // bridge faces (0: none, 10.11.0); their block is ser_v[bbase ..)
    uint bbase;
    uint loss;      // 1: nf[nx*ny + c] is coarse cell c's share of the rain: what the losses leave
                    // (losses.py), times the share of the cell that lies inside the grid
    uint nlev;            // conveyance-ladder levels per face (0: off, sums over the sills; 13.1.0)
    uint sw;              // words per face in sx / sy: r sills, then 2 nlev + 2 ladder words
    uint n_sface;         // weir / road / gate faces (structure.py; 0: none); their block is
    uint sbase;           // ser_v[sbase ..): NIT_ZBLK per face, then NIT_SBLK per structure
};

#define MF_ARGS_NIT \
    device const nreal* s B(0), \
    device const nreal* sx B(1), \
    device const nreal* sy B(2), \
    device const nreal* zb B(3), \
    device const nreal* nf B(4), \
    device nreal* V B(5), \
    device nreal* eta B(6), \
    device nreal* qx B(7), \
    device nreal* qy B(8), \
    device nreal* lim B(9), \
    device const uchar* ok B(10), \
    device nreal* src B(11), \
    device const uint* ekind B(12), \
    device const nreal* elev B(13), \
    device const uint* eser B(14), \
    device const uint* pcell B(15), \
    device const uint* pkind B(16), \
    device const uint* pser B(17), \
    device nreal* pval B(18), \
    device const uint* ser_off B(19), \
    device const nreal* ser_t B(20), \
    device const nreal* ser_v B(21), \
    device const uint* lvl B(22), \
    device nreal* cst B(23), \
    device nreal* red B(24), \
    device nreal* rowr B(25), \
    device nreal* mx B(26), \
    device nreal* arr B(27), \
    device nreal* ssamp B(28), \
    device nreal* qo B(29), \
    constant Params& p B(30), \
    uint2 gid GID

// -- tables --------------------------------------------------------------------------------------

// V(eta) [N24 Eq. 10]: a_f * sum_k max(eta - s_k, 0), summed in sorted order
inline nreal nit_volume(device const nreal* sc, uint m, nreal asub, nreal e) {
    nreal acc = 0;
    for (uint k = 0; k < m; ++k) {
        nreal d = e - sc[k];
        acc += (d > 0) ? d : (nreal)0;
    }
    return acc * asub;
}

// eta from V exactly: m sub-cells below the surface, eta = (V / a_f + sum_{k<m} s_k) / m, m the
// number of knots whose own volume a_f (k s_k - sum_{j<k} s_j) is below V (at least 1); V <= 0 is
// the lowest sub-cell
inline nreal nit_invert(device const nreal* sc, uint m, nreal asub, nreal Vc) {
    if (Vc <= 0) return sc[0];
    nreal csum = 0;
    uint cnt = 0;
    for (uint k = 0; k < m; ++k) {
        csum += sc[k];
        nreal below = csum - sc[k];
        if (asub * ((nreal)k * sc[k] - below) < Vc) cnt += 1u;
    }
    if (cnt == 0u) cnt = 1u;
    nreal cm = 0;
    for (uint k = 0; k < cnt; ++k) cm += sc[k];
    return (Vc / asub + cm) / (nreal)cnt;
}

// plan area under a level
inline nreal nit_area(device const nreal* sc, uint m, nreal asub, nreal e) {
    uint c = 0;
    for (uint k = 0; k < m; ++k) if (sc[k] < e) c += 1u;
    return (nreal)c * asub;
}

// the "slope" rule's drop: half the fall of the mean bed from the upstream (higher-surface, L on a
// tie) cell to the downstream one, limited to [0, |eL - eR| / 2]
inline nreal nit_drop(uint rule, nreal eL, nreal eR, nreal zL, nreal zR) {
    if (rule != 0u) return 0;
    nreal d = (eL >= eR) ? (nreal)0.5 * (zL - zR) : (nreal)0.5 * (zR - zL);
    nreal cap = (nreal)0.5 * fabs(eL - eR);
    if (d > cap) d = cap;
    return (d > 0) ? d : (nreal)0;
}

// bed-slope gate (10.5.0, ported from Segais's clean-room NIT): the weight of the slope rule's drop,
// 0 at or below bed slope lo, 1 at or above hi, linear between (a step at lo when hi <= lo)
inline nreal nit_gate(nreal s0, nreal lo, nreal hi) {
    if (hi <= lo) return (s0 >= lo) ? (nreal)1 : (nreal)0;
    nreal w = (s0 - lo) / (hi - lo);
    return (w < 0) ? (nreal)0 : ((w > 1) ? (nreal)1 : w);
}

// the face's drop under the run's options: the slope rule's drop, times the gate weight of the
// two cells' mean-bed slope when the gate is on (off: nit_drop itself, bit for bit)
inline nreal nit_drop_p(constant Params& p, device const nreal* cst, nreal eL, nreal eR, nreal zL,
                        nreal zR) {
    nreal d = nit_drop(p.rule, eL, eR, zL, zR);
    if (p.gate != 0u && d > 0)
        d = d * nit_gate(fabs(zL - zR) / cst[C_DX], cst[C_GLO], cst[C_GHI]);
    return d;
}

// the face level under the run's face rule. With the depth floor on (`nitfloor 1`, 13.2.0, off by
// default) the slope rule's drop is held so the face's depth over its mean sill stays at least the
// upstream (higher-surface, L on a tie) cell's mean depth V / dx^2. The sills sit at the higher pixel
// across the face, not at the face's own bed, so on a smooth slope the full drop takes about
// dx_f S / 2 more off the face depth than the sheet is deep, and a thinner sheet never moves (5 % of
// the rain left a 1 % plane at r 1). At r 1 the floor makes the slope rule the subedge rule exactly;
// at r > 1 the drop still trims the depth a level pool concentrates at the face of a coarse cell.
// Neither mean counts what lies outside the grid: its walls (C_WALL) are no sill, nor area.
inline nreal nit_face_level(constant Params& p, device const nreal* cst, device const nreal* s,
                            device const nreal* V,
                            nreal eL, nreal eR, uint L, uint R, device const nreal* zb,
                            device const nreal* sill, uint r, nreal dx) {
    nreal top = (eL > eR) ? eL : eR;
    nreal d = nit_drop_p(p, cst, eL, eR, zb[2u * L + 1u], zb[2u * R + 1u]);
    if (d > 0 && cst[C_FLOOR] > 0) {
        const nreal wall = cst[C_WALL];
        nreal sm = 0;
        uint n = 0;
        for (uint k = 0; k < r; ++k) if (sill[k] < wall) { sm += sill[k]; ++n; }
        sm = sm / (nreal)((n > 0u) ? n : 1u);
        const uint up = (eL >= eR) ? L : R;
        nreal area = dx * dx;
        device const nreal* sc = s + (size_t)up * p.m;
        if (sc[p.m - 1u] >= wall)               // the beds are sorted: only a cell partly outside
            area = area * (nit_area(sc, p.m, (nreal)1, wall) / (nreal)p.m);
        nreal hu = V[up] / area;
        nreal dm = top - (sm + hu);
        if (dm < 0) dm = 0;
        if (d > dm) d = dm;
    }
    return top - d;
}

struct NitFace { nreal A, h, K; };

// wet area, mean depth and conveyance depth [vO25] of a face at level ef over its sills
inline NitFace nit_face(device const nreal* sill, uint r, nreal ef, nreal dxf, nreal dx) {
    nreal sd = 0, sk = 0;
    for (uint k = 0; k < r; ++k) {
        nreal d = ef - sill[k];
        if (d < 0) d = 0;
        sd += d;
        sk += pow(d, (nreal)(5.0 / 3.0));
    }
    NitFace f;
    f.A = sd * dxf;
    f.h = f.A / dx;
    f.K = sk * dxf / dx;
    if (f.K < (nreal)NIT_K_MIN) f.K = (nreal)NIT_K_MIN;
    return f;
}

// the face under the run's options (13.1.0): the sums from the face's conveyance ladder when the
// run has them (nit_tables.conv_ladders / conv_lookup; after Segais's clean-room conveyance tables),
// else nit_face over the sills, bit for bit. The ladder follows the r sills: [z0, span, Sh_0..L-1,
// T_0..L-1], node k at z0 + span (k / (L - 1))^2; Sh and T = (sum d^(5/3))^(3/5) are interpolated
// linearly in level between the two nodes around ef, then T is raised back to 5/3.
inline NitFace nit_face_p(constant Params& p, device const nreal* sill, nreal ef, nreal dxf,
                          nreal dx) {
    if (p.nlev == 0u) return nit_face(sill, p.r, ef, dxf, dx);
    device const nreal* lad = sill + p.r;
    uint L = p.nlev;
    NitFace f;
    nreal z0 = lad[0];
    if (ef <= z0) {
        f.A = 0;
        f.h = 0;
        f.K = (nreal)NIT_K_MIN;
        return f;
    }
    nreal m2 = (nreal)(L - 1u) * (nreal)(L - 1u);
    nreal tt = (ef - z0) / lad[1];
    nreal x = (nreal)(L - 1u) * sqrt(tt);
    uint k = (x >= (nreal)(L - 2u)) ? L - 2u : (uint)x;
    nreal kf = (nreal)k;
    nreal a = kf * kf / m2;
    nreal b = (kf + (nreal)1.0) * (kf + (nreal)1.0) / m2;
    nreal w = (tt - a) / (b - a);
    device const nreal* sh = lad + 2u + k;
    device const nreal* tk = lad + 2u + L + k;
    nreal sd = sh[0] + w * (sh[1] - sh[0]);
    nreal tv = tk[0] + w * (tk[1] - tk[0]);
    nreal sk = (tv > 0) ? pow(tv, (nreal)(5.0 / 3.0)) : (nreal)0;
    f.A = sd * dxf;
    f.h = f.A / dx;
    f.K = sk * dxf / dx;
    if (f.K < (nreal)NIT_K_MIN) f.K = (nreal)NIT_K_MIN;
    return f;
}

// q from q (1 + c |q|) = num, solved exactly on the NEW discharge (13.0.0): 2 num / (1 + sqrt(1 +
// 4 c |num|)). The old form put the OLD |q| in the denominator, which on a thin sheet (c |q| >> 1)
// maps q_new = Q^2 / q_old, a 2-cycle that never decays (outflow pulses on a rain plane).
inline nreal nit_imp(nreal num, nreal c) {
    return (nreal)2.0 * num / ((nreal)1.0 + sqrt((nreal)1.0 + (nreal)4.0 * c * fabs(num)));
}

// q_new = (q - g h dt S) / (1 + g dt n^2 |q_new| h / K^2)  [B10 with the NIT conveyance]
inline nreal nit_q(NitFace f, nreal q, nreal S, nreal n, nreal dt) {
    if (f.A <= (nreal)NIT_A_DRY) return 0;
    nreal g = (nreal)NIT_G;
    nreal num = q - g * f.h * dt * S;
    return nit_imp(num, g * dt * n * n * f.h / (f.K * f.K));
}

// nit_q with the adaptive theta blend (10.5.0; de Almeida et al. 2012 weighting, theta after
// Sridharan et al. 2020 as in Nithila Devi & Kuiry 2024 Eq. 7-8, ported from Segais): the old
// discharge in the numerator is theta q + (1 - theta) qnb, qnb the old discharge of the parallel
// face one cell upstream (by the sign of q), theta = 1 - (dt / dx) min(|q| / h, sqrt(g h)) held
// at or above thmin. The friction keeps |q|.
inline nreal nit_q_theta(NitFace f, nreal q, nreal qnb, nreal S, nreal n, nreal dt, nreal dx,
                         nreal thmin) {
    if (f.A <= (nreal)NIT_A_DRY) return 0;
    nreal g = (nreal)NIT_G;
    nreal c = fabs(q) / f.h;
    nreal cg = sqrt(g * f.h);
    if (cg < c) c = cg;
    nreal th = (nreal)1.0 - dt / dx * c;
    if (th < thmin) th = thmin;
    nreal qb = th * q + ((nreal)1.0 - th) * qnb;
    nreal num = qb - g * f.h * dt * S;
    return nit_imp(num, g * dt * n * n * f.h / (f.K * f.K));
}

// -- bridges (Boann culvert and bridge design, 2026-12-05; bridge.py; 10.11.0, the ACC rules of
// kernels_acc9.metal on NIT's sub-grid faces) ----------------------------------------------------
//
// A bridge face is an inner coarse face the bridge's upstream deck edge crosses. Its update is the
// face's own (nit_q, or the theta blend) with
//   - pier drag below the low chord in the implicit denominator, Cd beta' |q| / (2 h dx), beta'
//     the piers' share of the opening times the share of the face's wet area below the chord;
//   - rules 2 only: once the upstream energy level (level + the approach velocity head, 11.0.0)
//     passes the low chord, a cap on discharge running from the higher level to the lower: flow
//     through the opening under the deck less the piers (free sluice, or submerged orifice once
//     the tailwater is above the low chord, each summed over the face's sub-edges, opening
//     Z_k = low chord - sill_k), plus weir flow over the deck (crest = the higher of the deck top
//     and the sub-edge's sill), drowned past the modular limit M, all on the energy level. The cap never raises a
//     discharge or turns one round, so a pool at rest stays at rest.
// Block of NIT_BBLK reals per bridge face at ser_v[p.bbase], as bridge.kernel_pack: key hi, key lo
// (key = 2 f + axis, base 4096), low chord, deck top, beta, pier Cd, Cd free, Cd submerged, weir C,
// M, rules, bridge index. The face's west / north cell carries ok bit 8 (x face) or 16 (y face).
#define NIT_OK_BX 8u
#define NIT_OK_BY 16u
#define NIT_BBLK 12u
#define NIT_NOFACE 0xFFFFFFFFu

// ser_v offset of bridge face (f, axis)'s entry; NIT_NOFACE when it has none
inline uint nit_bface(device const nreal* ser_v, uint f, uint axis, constant Params& p) {
    uint key = 2u * f + axis;
    nreal hi = (nreal)(key >> 12), lo = (nreal)(key & 4095u);
    device const nreal* blk = ser_v + p.bbase;
    uint a = 0u, b = p.n_bface;              // binary search over the sorted keys
    while (a < b) {
        uint m = (a + b) >> 1;
        device const nreal* e = blk + m * NIT_BBLK;
        if (e[0] < hi || (e[0] == hi && e[1] < lo)) a = m + 1u; else b = m;
    }
    if (a < p.n_bface) {
        device const nreal* e = blk + a * NIT_BBLK;
        if (e[0] == hi && e[1] == lo) return p.bbase + a * NIT_BBLK;
    }
    return NIT_NOFACE;
}

// the old discharge the theta blend puts in the numerator (nit_q_theta's qb)
inline nreal nit_theta_q0(NitFace f, nreal q, nreal qnb, nreal dt, nreal dx, nreal thmin) {
    nreal c = fabs(q) / f.h;
    nreal cg = sqrt((nreal)NIT_G * f.h);
    if (cg < c) c = cg;
    nreal th = (nreal)1.0 - dt / dx * c;
    if (th < thmin) th = thmin;
    return th * q + ((nreal)1.0 - th) * qnb;
}

// a bridge face's discharge per metre: e its block entry, sill its r sub-edge sills, ef the face
// level, f the face at ef, q the old discharge (friction), qb the numerator's old discharge
#define NIT_BSWITCH 0.05   // bridge.SWITCH_BAND

inline nreal nit_bridge(device const nreal* e, device const nreal* sill, uint r, nreal ef,
                        NitFace f, nreal eL, nreal eR, nreal q, nreal qb, nreal S, nreal n,
                        nreal dt, nreal dxf, nreal dx) {
    if (f.A <= (nreal)NIT_A_DRY) return 0;
    nreal g = (nreal)NIT_G;
    nreal zlow = e[2], ztop = e[3], beta = e[4];
    nreal top = (ef < zlow) ? ef : zlow;
    nreal ab = 0;
    for (uint k = 0; k < r; ++k) {
        nreal d = top - sill[k];
        ab += (d > 0) ? d : (nreal)0;
    }
    nreal below = ab * dxf / f.A;
    if (below > (nreal)1.0) below = 1.0;
    nreal num = qb - g * f.h * dt * S;
    nreal qn = nit_imp(num, g * dt * n * n * f.h / (f.K * f.K)
                            + dt * e[5] * beta * below / ((nreal)2.0 * f.h * dx));
    if (e[10] > (nreal)1.5 && eL != eR) {
        nreal eu = (eL > eR) ? eL : eR, ed = (eL > eR) ? eR : eL;
        nreal sg = (eL > eR) ? (nreal)1.0 : (nreal)-1.0;
        // upstream energy level: + the approach velocity head (the face's discharge over its
        // mean depth, toward the bridge only, at most critical: h / 2) [11.0.0]
        nreal qa = q * sg, E = eu;
        if (qa > 0 && f.h > (nreal)NIT_A_DRY) {
            nreal hv = qa * qa / ((nreal)2.0 * g * f.h * f.h);
            E = eu + ((hv < (nreal)0.5 * f.h) ? hv : (nreal)0.5 * f.h);
        }
        if (E > zlow && qn * sg > 0) {
            nreal qf = 0, w = 0, M = e[9];
            for (uint k = 0; k < r; ++k) {
                nreal s = sill[k];
                nreal Z = zlow - s;
                if (Z > 0) {
                    nreal a = Z * ((nreal)1.0 - beta);
                    nreal hd = E - s - (nreal)0.5 * Z;
                    nreal sf = e[6] * a * sqrt((nreal)2.0 * g * ((hd > 0) ? hd : (nreal)0));
                    nreal so = e[7] * a * sqrt((nreal)2.0 * g * (E - ed));
                    // outlet free: sluice; tailwater above the low chord: orifice (blend over
                    // the first NIT_BSWITCH of this sub-edge's opening height)
                    nreal wb = (ed - zlow) / ((nreal)NIT_BSWITCH * Z);
                    wb = (wb < 0) ? (nreal)0 : ((wb > (nreal)1.0) ? (nreal)1.0 : wb);
                    qf += sf + wb * (so - sf);
                }
                nreal crest = (ztop > s) ? ztop : s;
                if (E > crest) {
                    nreal H = E - crest, Hd = ed - crest;
                    nreal wk = e[8] * H * sqrt(H);
                    if (Hd > M * H) {
                        nreal sr = Hd / H;
                        nreal fr = sr * sqrt((nreal)1.0 - sr) / (M * sqrt((nreal)1.0 - M));
                        wk = wk * ((fr < (nreal)1.0) ? fr : (nreal)1.0);
                    }
                    w += wk;
                }
            }
            nreal cap = (qf + w) * dxf / dx;
            if (fabs(qn) > cap) qn = sg * cap;
        }
    }
    return qn;
}

// linear in time, held at the end values (spec "Time series"); the knots of series k are
// ser_t[ser_off[k] .. ser_off[k+1])
inline nreal nit_sample(uint k, nreal tm, device const uint* ser_off, device const nreal* ser_t,
                        device const nreal* ser_v) {
    uint a = ser_off[k], b = ser_off[k + 1u];
    if (b <= a) return 0;
    if (tm <= ser_t[a]) return ser_v[a];
    if (tm >= ser_t[b - 1u]) return ser_v[b - 1u];
    uint lo = a, hi = b - 1u;               // ser_t[lo] < tm < ser_t[hi]
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (ser_t[mid] <= tm) lo = mid; else hi = mid;
    }
    nreal slope = (ser_v[hi] - ser_v[lo]) / (ser_t[hi] - ser_t[lo]);
    return slope * (tm - ser_t[lo]) + ser_v[lo];
}

// the mean of series k about time c under a hat 2 w wide (why: kernels_acc9.metal a9_hat); now: its
// value where no event splits the full step
inline nreal nit_hat(uint k, nreal c, nreal w, nreal now, device const uint* ser_off,
                     device const nreal* ser_t, device const nreal* ser_v) {
    const uint first = ser_off[k], end = ser_off[k + 1u];
    if (end <= first + 1u) return now;
    uint lo = first, hi = end;              // hi: the first knot after the hat's start
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        if (ser_t[mid] <= c - w) lo = mid + 1u; else hi = mid;
    }
    nreal sum = 0, x0 = -w;                 // times from c
    bool on = true;
    for (; on; ++hi) {
        const bool in = hi < end && ser_t[hi] - c < w;
        const nreal x1 = in ? ser_t[hi] - c : w;
        const bool held = hi == first || hi >= end;
        const nreal v0 = ser_v[(hi == first) ? first : hi - 1u];
        const nreal xk = held ? x0 : ser_t[hi - 1u] - c;
        const nreal g = held ? (nreal)0 : (ser_v[hi] - v0) / ((ser_t[hi] - c) - xk);
        for (uint up = 0; up < 2u && x1 > x0; ++up) {       // up the hat, then down it
            nreal a = x0, b = x1;
            if (up == 0u && b > 0) b = 0;
            if (up == 1u && a < 0) a = 0;
            if (b > a) {                    // Simpson: exact on a parabola
                const nreal m = (nreal)0.5 * (a + b);
                const nreal fa = (w - fabs(a)) * ((v0 - now) + g * (a - xk));
                const nreal fm = (w - fabs(m)) * ((v0 - now) + g * (m - xk));
                const nreal fb = (w - fabs(b)) * ((v0 - now) + g * (b - xk));
                sum += (b - a) * (fa + (nreal)4.0 * fm + fb);
            }
        }
        x0 = x1;
        on = in;
    }
    return now + sum / ((nreal)6.0 * w * w);
}

// -- weirs, roads and gates (Boann 13.4.0; structure.py, the ACC's a9_structure on NIT's sub-grid
// faces) ------------------------------------------------------------------------------------------
//
// A structure face is an inner coarse face a weir, road or gate line runs along. Its update is the
// face's own (nit_q, or the theta blend), capped in either direction at the law summed over its r
// sub-edges, each on its own crest zs_k = max(structure crest or sill, sill_k):
//   weir  C H^1.5 F(Hd / H), F = (1 - s^n)^0.385 (Villemonte), linear from s = 0.95 to 0 at 1;
//   gate  the lip at the gate's sill (or the face's lowest sub-edge sill) + the opening, a_k =
//         lip - zs_k; the sill weir while the lip is clear of the water, else the smaller of it
//         and the free sluice Cc a sqrt(2 g H) / sqrt(1 + Cc a / H), blended into the submerged
//         Cs a sqrt(2 g (H - Hd)) over the first 5 % of a_k once the tailwater is above the lip;
// H on the upstream energy level (+ the face's approach velocity head, at most h / 2, as bridges),
// Hd on the downstream level, times dxf / dx and the structure's share of the face w. The cap
// never raises a discharge; a closed gate passes nothing. Block at ser_v[p.sbase]: NIT_ZBLK reals
// per face sorted by key = 2 f + axis (hi, lo, base 4096), crest (or -3e38: none), 1 + row; then
// NIT_SBLK per structure row (kind 1 weir / 2 gate, C, Cc, Cs, n, opening series, w, pad). The
// face's west / north cell carries ok bit 32 (x face) or 64 (y face).
#define NIT_OK_SX 32u
#define NIT_OK_SY 64u
#define NIT_ZBLK 4u
#define NIT_SBLK 8u
#define NIT_SLIN 0.95
#define NIT_SSWITCH 0.05

inline uint nit_sface(device const nreal* ser_v, uint f, uint axis, constant Params& p) {
    uint key = 2u * f + axis;
    nreal hi = (nreal)(key >> 12), lo = (nreal)(key & 4095u);
    device const nreal* blk = ser_v + p.sbase;
    uint a = 0u, b = p.n_sface;
    while (a < b) {
        uint m = (a + b) >> 1;
        device const nreal* e = blk + m * NIT_ZBLK;
        if (e[0] < hi || (e[0] == hi && e[1] < lo)) a = m + 1u; else b = m;
    }
    if (a < p.n_sface) {
        device const nreal* e = blk + a * NIT_ZBLK;
        if (e[0] == hi && e[1] == lo) return p.sbase + a * NIT_ZBLK;
    }
    return NIT_NOFACE;
}

inline nreal nit_villemonte(nreal s, nreal n) {
    if (s <= 0) return 1;
    if (s >= (nreal)1.0) return 0;
    if (s < (nreal)NIT_SLIN) return pow((nreal)1.0 - pow(s, n), (nreal)0.385);
    return pow((nreal)1.0 - pow((nreal)NIT_SLIN, n), (nreal)0.385) * ((nreal)1.0 - s)
           / ((nreal)1.0 - (nreal)NIT_SLIN);
}

inline nreal nit_structure(device const nreal* ser_v, uint so, device const nreal* sill, uint r,
                           nreal hu, nreal qn, nreal q, nreal eL, nreal eR, nreal tm, nreal dxf,
                           nreal dx, device const uint* ser_off, device const nreal* ser_t,
                           constant Params& p) {
    device const nreal* e = ser_v + so;
    device const nreal* w = ser_v + p.sbase + p.n_sface * NIT_ZBLK
                            + ((uint)(e[3] + (nreal)0.5) - 1u) * NIT_SBLK;
    nreal g = (nreal)NIT_G;
    nreal eu = (eL > eR) ? eL : eR, ed = (eL > eR) ? eR : eL;
    nreal sg = (eL > eR) ? (nreal)1.0 : (nreal)-1.0;
    nreal qa = q * sg, E = eu;
    if (qa > 0 && hu > (nreal)NIT_A_DRY) {     // approach velocity head in the upstream cell
        nreal hv = qa * qa / ((nreal)2.0 * g * hu * hu);
        E = eu + ((hv < (nreal)0.5 * hu) ? hv : (nreal)0.5 * hu);
    }
    bool gate = w[0] > (nreal)1.5;
    nreal lip = 0;
    if (gate) {
        nreal a = nit_sample((uint)(w[5] + (nreal)0.5), tm, ser_off, ser_t, ser_v);
        nreal base = e[2];
        if (base < (nreal)-1.0e37) {
            base = sill[0];
            for (uint k = 1; k < r; ++k) base = (sill[k] < base) ? sill[k] : base;
        }
        lip = base + ((a > 0) ? a : (nreal)0);
    }
    nreal cap = 0;
    if (eL != eR) {
        for (uint k = 0; k < r; ++k) {
            nreal zs = (e[2] > sill[k]) ? e[2] : sill[k];
            nreal H = E - zs;
            if (H <= 0) continue;
            nreal Hd = ed - zs;
            Hd = (Hd > 0) ? Hd : (nreal)0;
            nreal qk = w[1] * H * sqrt(H) * nit_villemonte(Hd / H, w[4]);
            if (gate) {
                nreal a = lip - zs;
                if (a <= 0) continue;
                if (H > a) {
                    nreal qf = w[2] * a * sqrt((nreal)2.0 * g * H) / sqrt((nreal)1.0 + w[2] * a / H);
                    nreal qg = qf;
                    if (Hd > a) {
                        nreal dd = H - Hd;
                        nreal qs = w[3] * a * sqrt((nreal)2.0 * g * ((dd > 0) ? dd : (nreal)0));
                        nreal wb = (Hd - a) / ((nreal)NIT_SSWITCH * a);
                        wb = (wb < 0) ? (nreal)0 : ((wb > (nreal)1.0) ? (nreal)1.0 : wb);
                        qg = qf + wb * (((qs < qf) ? qs : qf) - qf);
                    }
                    qk = (qk < qg) ? qk : qg;
                }
            }
            cap += qk;
        }
    }
    cap = cap * dxf / dx * w[6];
    return (fabs(qn) > cap) ? ((qn > 0) ? cap : -cap) : qn;
}

// the first knot after t (NIT_BIG if none)
inline nreal nit_next_knot(uint k, nreal t, nreal eps, device const uint* ser_off,
                           device const nreal* ser_t) {
    uint a = ser_off[k], b = ser_off[k + 1u];
    if (b <= a || ser_t[b - 1u] <= t + eps) return (nreal)NIT_BIG;
    uint lo = a, hi = b - 1u;
    if (ser_t[a] > t + eps) return ser_t[a];
    while (hi - lo > 1u) {                  // ser_t[lo] <= t + eps < ser_t[hi]
        uint mid = (lo + hi) / 2u;
        if (ser_t[mid] <= t + eps) lo = mid; else hi = mid;
    }
    return ser_t[hi];
}

// -- culverts (Boann culvert design, 2026-12-05; the ACC link of kernels_acc9.metal on NIT's
// coarse cells) ----------------------------------------------------------------------------------
//
// A culvert links an inlet patch of coarse cells to an outlet patch. Each step k_begin_nit reads
// the mean level of each end's level cells (wet cells only; the lowest bed when none is wet),
// looks Q up in the culvert's rating table (HDS-5, solved by culvert.py at load), limits it as the
// ACC link does (equalisation when m > 0, relaxation over tau seconds, a draw of at most kcap of
// the giving patch's water) and plans the volume each patch cell gives (in proportion to its
// water) or gets (equal shares) in pval. The plan goes into src, so the positivity limiter keeps
// the drawn water in the cell and lets a receiving cell pass on what it gets; k_point_nit applies
// it with continuity, before the clamp (a patch cell is marked by bit 2 of ok, and its plan is
// kept in its R_LVL reduction slot until k_eta_nit writes that slot), so the link is mass-exact:
// k_point_nit books the planned volumes, which sum to zero but for rounding. Block of NIT_CBLK reals per culvert at ser_v[cblk], as culvert.kernel_pack
// writes it: inv_up, inv_dn, hwmax, dhmax forward, dhmax reverse, nh, nt, forward table offset,
// reverse table offset (from the block start), first inlet point, inlet count, first outlet point,
// outlet count, first state word, tau, kcap, m, first inlet level point, inlet level count, first
// outlet level point, outlet level count. State words (pval): Q, eta_in, eta_out, |Q| max,
// eta_in max, eta_out max.
#define NIT_CBLK 24u

// Q at headwater depth hw and head difference dh: the table's nodes are square-root spaced and
// Q^2 is interpolated; above hwmax Q grows as sqrt(hw)
inline nreal nit_ctab(device const nreal* tb, nreal hw, nreal dh, nreal hwmax, nreal dhmax,
                      uint nh, uint nt) {
    if (hw <= 0 || dh <= 0) return 0;
    nreal scale = 1;
    if (hw > hwmax) { scale = sqrt(hw / hwmax); hw = hwmax; }
    if (dh > dhmax) dh = dhmax;
    nreal sh = sqrt(hw / hwmax) * (nreal)(nh - 1u);
    uint i = (uint)sh;
    if (i > nh - 2u) i = nh - 2u;
    nreal fh = sh - (nreal)i;
    nreal sd = sqrt(dh / dhmax) * (nreal)(nt - 1u);
    uint j = (uint)sd;
    if (j > nt - 2u) j = nt - 2u;
    nreal fd = sd - (nreal)j;
    nreal q00 = tb[i * nt + j], q01 = tb[i * nt + j + 1u];
    nreal q10 = tb[(i + 1u) * nt + j], q11 = tb[(i + 1u) * nt + j + 1u];
    nreal q2 = ((nreal)1 - fh) * (((nreal)1 - fd) * q00 * q00 + fd * q01 * q01)
               + fh * (((nreal)1 - fd) * q10 * q10 + fd * q11 * q11);
    return scale * sqrt((q2 > 0) ? q2 : (nreal)0);
}

// where a link that shares a cell keeps what it asks for (culvert.share_table; nit_share)
inline uint nit_share_off(device const nreal* blk, constant Params& p) {
    return (uint)(blk[p.n_culv * NIT_CBLK + 1u] + (nreal)0.5);
}

// a pump (structure.py): on at hd[2], off at hd[3] (inlet level), Q from the lift table
inline nreal nit_pump(device const nreal* tb, uint nt, nreal e_in, nreal e_out, nreal on,
                      nreal off, device nreal* stw) {
    nreal run = stw[6];
    if (run == 0 && e_in >= on) run = (nreal)1;
    else if (run != 0 && e_in <= off) run = 0;
    stw[6] = run;
    if (run == 0) return 0;
    nreal lift = e_out - e_in;
    if (lift <= tb[0]) return tb[nt];
    for (uint j = 1u; j < nt; ++j) {
        if (lift <= tb[j]) {
            nreal f = (lift - tb[j - 1u]) / (tb[j] - tb[j - 1u]);
            return tb[nt + j - 1u] + f * (tb[nt + j] - tb[nt + j - 1u]);
        }
    }
    return tb[2u * nt - 1u];
}

// mean level of a patch's wet cells (its lowest bed when none is wet)
inline nreal nit_patch_eta(device const nreal* eta, device const nreal* zb,
                           device const uint* pcell, uint s0, uint n) {
    nreal es = 0, ws = 0, zmin = 0;
    for (uint s = s0; s < s0 + n; ++s) {
        uint c = pcell[s];
        nreal zc = zb[2u * c];
        zmin = (s == s0 || zc < zmin) ? zc : zmin;
        if (eta[c] - zc > (nreal)NIT_H_DRY) { es += eta[c]; ws += (nreal)1; }
    }
    return (ws > 0) ? es / ws : zmin;
}

inline nreal nit_patch_water(device const nreal* V, device const uint* pcell, uint s0, uint n) {
    nreal w = 0;
    for (uint s = s0; s < s0 + n; ++s) { nreal v = V[pcell[s]]; w += (v > 0) ? v : (nreal)0; }
    return w;
}

inline nreal nit_max(nreal a, nreal b) { return a > b ? a : b; }

// Links that share a cell they may draw from (culvert.kernel_pack marks them: hd[15], the draw
// cap, is negative). Each is capped on its own, so together they can ask a cell for more than it
// has: water would be delivered that nothing gave. Only where they do, the draws on that cell are
// all scaled by the one factor that takes just what it has, and a link so cut gives, and reports,
// what it draws. Who shares what is worked out once (culvert.share_table): its table follows the
// links' heads and lists the entries on each shared cell, so a step costs one look at each of
// them. A source has a second word off words on: a patch entry's holds the draw asked for; a
// link's state words' hold the Q asked for, whether it was cut, the volumes asked for and cut so
// far, and room for one more. The cells have a word each after those, what they can give without
// the links (m3 this step), which the kernels write before they call nit_share, and one more to
// keep a value in.
#define NIT_CPASS 8u       // the most passes of nit_share

inline bool nit_shared(device const nreal* blk, constant Params& p) {
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * NIT_CBLK + 15u] < (nreal)0.0) {
            return true;
        }
    }
    return false;
}

// a marked link's plan, kept as what it asks for
inline void nit_share_ask(device nreal* cw, device const nreal* blk, uint k, constant Params& p) {
    device const nreal* hd = blk + k * NIT_CBLK;
    const uint off = (uint)(blk[p.n_culv * NIT_CBLK + 1u] + (nreal)0.5),
               s_st = (uint)(hd[13] + (nreal)0.5);
    for (uint w = 9u; w < 12u; w += 2u) {
        const uint s0 = (uint)(hd[w] + (nreal)0.5), n = (uint)(hd[w + 1u] + (nreal)0.5);
        for (uint s = s0; s < s0 + n; ++s) {
            cw[s + off] = cw[s];
        }
    }
    cw[s_st + off] = cw[s_st];
    cw[s_st + off + 1u] = (nreal)0.0;
}

// whether the last nit_share cut a link
inline bool nit_share_was_cut(device const nreal* cw, device const nreal* blk,
                              constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * NIT_CBLK + 1u] + (nreal)0.5);
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const nreal* hd = blk + k * NIT_CBLK;
        if (hd[15] < (nreal)0.0 && cw[(uint)(hd[13] + (nreal)0.5) + off + 1u] != (nreal)0.0) {
            return true;
        }
    }
    return false;
}

// whether the plans in cw ask shared cell i for more than it has
inline bool nit_share_lacks(device const nreal* cw, device const nreal* sh, uint i) {
    const uint e1 = (uint)(sh[6u + i] + (nreal)0.5);
    nreal ask = (nreal)0.0, got = (nreal)0.0;
    for (uint e = (uint)(sh[5u + i] + (nreal)0.5); e < e1; e += 2u) {
        if (sh[e + 1u] > (nreal)0.5) {                       // not a point source
            const nreal v = cw[(uint)(sh[e] + (nreal)0.5)];
            ask -= v < (nreal)0.0 ? v : (nreal)0.0;
            got += v > (nreal)0.0 ? v : (nreal)0.0;
        }
    }
    return ask > nit_max(cw[(uint)(sh[3] + (nreal)0.5) + i] + got, (nreal)0.0);
}

inline bool nit_share_short(device const nreal* cw, device const nreal* sh) {
    const uint nc = (uint)(sh[0] + (nreal)0.5);
    for (uint i = 0u; i < nc; ++i) {
        if (nit_share_lacks(cw, sh, i)) {
            return true;
        }
    }
    return false;
}

// Holds the marked links' draws to what the shared cells have. unit: the step, a link's volume
// over its Q. What a cell gets from other links counts as its own once they are sure to deliver
// it: the draws are built up from none, each pass counting what the pass before it moved, so no
// cell gives water it has not, whichever pass is the last.
inline void nit_share(device nreal* cw, device const nreal* blk, nreal unit, constant Params& p) {
    device const nreal* sh = blk + p.n_culv * NIT_CBLK;
    const uint nc = (uint)(sh[0] + (nreal)0.5), off = (uint)(sh[1] + (nreal)0.5),
               room = (uint)(sh[3] + (nreal)0.5);
    for (uint k = 0u; k < p.n_culv; ++k) {       // the plans as asked for, if they were cut
        device const nreal* hd = blk + k * NIT_CBLK;
        const uint s_st = (uint)(hd[13] + (nreal)0.5);
        if (hd[15] >= (nreal)0.0 || cw[s_st + off + 1u] == (nreal)0.0) {
            continue;
        }
        for (uint w = 9u; w < 12u; w += 2u) {
            const uint s0 = (uint)(hd[w] + (nreal)0.5), n = (uint)(hd[w + 1u] + (nreal)0.5);
            for (uint s = s0; s < s0 + n; ++s) {
                cw[s] = cw[s + off];
            }
        }
        cw[s_st] = cw[s_st + off];
        cw[s_st + off + 1u] = (nreal)0.0;
    }
    if (!nit_share_short(cw, sh)) {
        return;
    }
    bool more = true;
    for (uint pass = 0u; pass <= NIT_CPASS && more; ++pass) {
        for (uint k = 0u; k < p.n_culv && pass != 0u; ++k) {
            if (blk[k * NIT_CBLK + 15u] < (nreal)0.0) {
                cw[(uint)(blk[k * NIT_CBLK + 13u] + (nreal)0.5) + off + 1u] = (nreal)0.0;
            }
        }
        // the cells: pass 0 leaves them out, so that nothing is delivered yet
        for (uint i = 0u; i < nc && pass != 0u; ++i) {
            const uint e0 = (uint)(sh[5u + i] + (nreal)0.5), e1 = (uint)(sh[6u + i] + (nreal)0.5);
            nreal ask = (nreal)0.0, got = (nreal)0.0, f = (nreal)1.0;
            for (uint turn = 0u; turn < 2u; ++turn) {      // adds up, then sets
                for (uint e = e0; e < e1; e += 2u) {
                    const uint s = (uint)(sh[e] + (nreal)0.5), l = (uint)(sh[e + 1u] + (nreal)0.5);
                    if (l == 0u) {
                        continue;                          // a point source
                    }
                    device const nreal* hd = blk + (l - 1u) * NIT_CBLK;
                    const uint s_st = (uint)(hd[13] + (nreal)0.5);
                    const nreal q = hd[15] < (nreal)0.0 ? cw[s_st + off] : (nreal)0.0;
                    if (q == (nreal)0.0 || (s < (uint)(hd[11] + (nreal)0.5)) != (q > (nreal)0.0)) {
                        got += turn == 0u ? cw[s] : (nreal)0.0;
                    } else if (turn == 0u) {
                        ask -= cw[s + off];
                    } else if (f < (nreal)1.0) {
                        cw[s] = cw[s + off] * f;
                        cw[s_st + off + 1u] = (nreal)1.0;
                    } else {
                        cw[s] = cw[s + off];
                    }
                }
                if (turn == 0u) {
                    const nreal has = nit_max(cw[room + i] + got, (nreal)0.0);
                    f = ask > has ? has / ask : (nreal)1.0;
                }
            }
        }
        // the links: what each one draws in all is what it delivers
        more = pass == 0u;
        for (uint k = 0u; k < p.n_culv; ++k) {
            device const nreal* hd = blk + k * NIT_CBLK;
            const uint s_st = (uint)(hd[13] + (nreal)0.5);
            if (hd[15] >= (nreal)0.0 || cw[s_st + off] == (nreal)0.0) {
                continue;
            }
            const bool fw = cw[s_st + off] > (nreal)0.0;
            const uint g0 = (uint)(hd[fw ? 9 : 11] + (nreal)0.5),
                       gn = (uint)(hd[fw ? 10 : 12] + (nreal)0.5);
            const uint r0 = (uint)(hd[fw ? 11 : 9] + (nreal)0.5),
                       rn = (uint)(hd[fw ? 12 : 10] + (nreal)0.5);
            nreal give = pass == 0u ? (nreal)0.0 : cw[r0 + off];
            cw[s_st] = cw[s_st + off];
            if (cw[s_st + off + 1u] != (nreal)0.0) {
                nreal v = (nreal)0.0;
                for (uint s = g0; s < g0 + gn; ++s) {
                    v -= cw[s];
                }
                cw[s_st] = (fw ? v : (nreal)0.0 - v) / unit;
                give = v / (nreal)rn;
            }
            more = more || give > cw[r0];
            for (uint s = r0; s < r0 + rn; ++s) {
                cw[s] = give;
            }
        }
    }
}

// what marked link k moved this step of dt, and what it asked for, once it is settled
inline void nit_share_book(device nreal* cw, device const nreal* blk, uint k, nreal dt,
                           constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * NIT_CBLK + 1u] + (nreal)0.5);
    const uint s_st = (uint)(blk[k * NIT_CBLK + 13u] + (nreal)0.5);
    const nreal q = fabs(cw[s_st]), ask = fabs(cw[s_st + off]);
    cw[s_st + 3u] = nit_max(cw[s_st + 3u], q);
    if (ask > (nreal)0.0) {
        cw[s_st + off + 2u] += ask * dt;
        cw[s_st + off + 3u] += (ask - q) * dt;
    }
}

// the links' planned volumes into the cells' sums (red) and what the limiter counts on (src)
inline void nit_book(device nreal* src, device const uint* pcell, device const nreal* pval,
                     device nreal* red, device const nreal* blk, constant Params& p) {
    for (uint k = 0; k < p.n_culv; ++k) {                // giving, then receiving
        device const nreal* hd = blk + k * NIT_CBLK;
        bool fw = pval[(uint)(hd[13] + (nreal)0.5)] > 0;
        for (uint e = 0; e < 2u; ++e) {
            uint w = (fw == (e == 0u)) ? 9u : 11u;
            uint s0 = (uint)(hd[w] + (nreal)0.5), n = (uint)(hd[w + 1u] + (nreal)0.5);
            for (uint s = s0; s < s0 + n; ++s) {
                src[pcell[s]] += pval[s];
                red[(size_t)pcell[s] * NIT_NR + R_LVL] += pval[s];
            }
        }
    }
}

inline void nit_culverts(device const nreal* zb, device const nreal* V, device const nreal* eta,
                         device nreal* src, device const uint* pkind, device const uint* pcell,
                         device nreal* pval, device nreal* red, device const nreal* ser_v,
                         nreal dt, nreal dx, constant Params& p) {
    device const nreal* blk = ser_v + p.cblk;
    for (uint i = 0; i < p.n_p; ++i) if (pkind[i] == P_CULV) red[(size_t)pcell[i] * NIT_NR + R_LVL] = 0;
    const bool shared = nit_shared(blk, p);      // links that share a cell: plan all, then book
    for (uint k = 0; k < p.n_culv; ++k) {
        device const nreal* hd = blk + k * NIT_CBLK;
        uint nh = (uint)(hd[5] + (nreal)0.5), nt = (uint)(hd[6] + (nreal)0.5);
        uint s_in = (uint)(hd[9] + (nreal)0.5), n_in = (uint)(hd[10] + (nreal)0.5);
        uint s_out = (uint)(hd[11] + (nreal)0.5), n_out = (uint)(hd[12] + (nreal)0.5);
        uint s_st = (uint)(hd[13] + (nreal)0.5);
        uint l_in = (uint)(hd[17] + (nreal)0.5), m_in = (uint)(hd[18] + (nreal)0.5);
        uint l_out = (uint)(hd[19] + (nreal)0.5), m_out = (uint)(hd[20] + (nreal)0.5);
        nreal e_in = nit_patch_eta(eta, zb, pcell, l_in, m_in);
        nreal e_out = nit_patch_eta(eta, zb, pcell, l_out, m_out);
        nreal w_in = nit_patch_water(V, pcell, s_in, n_in);
        nreal w_out = nit_patch_water(V, pcell, s_out, n_out);
        nreal de = e_in - e_out;
        nreal q = 0;
        bool pump = hd[16] < 0;             // a pump (structure.py): state word 6 = running
        bool bl = false;
        if (!pump) {
            // blockage scenario (10.12.0): sticky once the inlet headwater reaches the trigger
            if (pval[s_st + 6u] == 0 && e_in - hd[0] >= hd[23]) pval[s_st + 6u] = 1;
            bl = pval[s_st + 6u] != 0;
        }
        if (pump) {
            q = nit_pump(blk + (uint)(hd[7] + (nreal)0.5), nt, e_in, e_out, hd[2], hd[3],
                         pval + s_st);
        } else if (de > 0) {
            q = nit_ctab(blk + (uint)(hd[bl ? 21 : 7] + (nreal)0.5), e_in - hd[0], de, hd[2], hd[3],
                         nh, nt);
        } else if (de < 0) {
            q = -nit_ctab(blk + (uint)(hd[bl ? 22 : 8] + (nreal)0.5), e_out - hd[1], -de, hd[2],
                          hd[4], nh, nt);
        }
        // equalisation (off unless m > 0): on the patches' plan areas
        nreal ain = (nreal)n_in * dx * dx, aout = (nreal)n_out * dx * dx;
        nreal m = hd[16];
        nreal qeq = (m > 0) ? m * fabs(de) * (ain * aout / (ain + aout)) / dt : (nreal)NIT_BIG;
        if (fabs(q) > qeq) q = (q > 0) ? qeq : -qeq;
        nreal tau = hd[14];
        if (tau > 0) {
            nreal qp = (hd[15] < 0) ? pval[s_st + nit_share_off(blk, p)] : pval[s_st];
            nreal f = dt / tau;
            q = qp + (q - qp) * ((f < (nreal)1) ? f : (nreal)1);
            if (fabs(q) > qeq) q = (q > 0) ? qeq : -qeq;
        }
        nreal wsrc = (q > 0) ? w_in : w_out;
        nreal kcap = fabs(hd[15]);
        if (fabs(q) * dt > kcap * wsrc) q = ((q > 0) ? (nreal)1 : (nreal)-1) * kcap * wsrc / dt;
        pval[s_st] = q;
        pval[s_st + 1u] = e_in;
        pval[s_st + 2u] = e_out;
        // the peak; a marked link's is booked once its draw is settled
        if (hd[15] >= 0 && fabs(q) > pval[s_st + 3u]) pval[s_st + 3u] = fabs(q);
        if (e_in > pval[s_st + 4u]) pval[s_st + 4u] = e_in;
        if (e_out > pval[s_st + 5u]) pval[s_st + 5u] = e_out;
        nreal v = fabs(q) * dt;
        uint g0 = (q > 0) ? s_in : s_out, gn = (q > 0) ? n_in : n_out;
        uint r0 = (q > 0) ? s_out : s_in, rn = (q > 0) ? n_out : n_in;
        for (uint s = g0; s < g0 + gn; ++s) {
            uint c = pcell[s];
            nreal vc = (V[c] > 0) ? V[c] : (nreal)0;
            nreal d = (v > 0 && wsrc > 0) ? v * (vc / wsrc) : (nreal)0;
            pval[s] = -d;
            if (shared) continue;
            src[c] -= d;
            red[(size_t)c * NIT_NR + R_LVL] -= d;
        }
        nreal give = v / (nreal)rn;
        for (uint s = r0; s < r0 + rn; ++s) {
            pval[s] = give;
            if (shared) continue;
            src[pcell[s]] += give;
            red[(size_t)pcell[s] * NIT_NR + R_LVL] += give;
        }
        if (hd[15] < 0) nit_share_ask(pval, blk, k, p);
    }
    if (!shared) return;
    device const nreal* sh = blk + p.n_culv * NIT_CBLK;
    const uint nc = (uint)(sh[0] + (nreal)0.5), room = (uint)(sh[3] + (nreal)0.5);
    for (uint i = 0; i < nc; ++i) {              // the water in the cell of the first entry on it
        const uint C = pcell[(uint)(sh[(uint)(sh[5u + i] + (nreal)0.5)] + (nreal)0.5)];
        pval[room + i] = nit_max(V[C], (nreal)0);
    }
    nit_share(pval, blk, dt, p);
    nit_book(src, pcell, pval, red, blk, p);
}

// -- kernels -------------------------------------------------------------------------------------

// The step (Boann 15.0.0; why: kernels_acc9.metal a9_step). The faces are always updated over the full
// step held, and the state goes in a straight line to its end; an event only stops it on the way, and the
// step before a change of the held one ends half way.
#define NIT_SLACK (nreal)0.98
#define NIT_CFLMAX (nreal)0.7
#define NIT_RISE (nreal)1.05
#define NIT_UP (nreal)1.2
#define NIT_EPS (nreal)1.0e-4

// this step's length; dt: the full step to hold, lim: the longest the wave limit allows, to: the time
// to the next event
inline nreal nit_step(device nreal* cst, nreal dt, nreal lim, nreal to) {
    nreal part = cst[C_PART], full = cst[C_FULL], left = cst[C_LEFT];
    const bool rest = part > 0 && part <= NIT_RISE * lim;   // else the full step ended with the last one
    cst[C_REST] = rest ? (nreal)1.0 : (nreal)0;
    if (!rest) {
        nreal hd = cst[C_HOLD];
        if (!(hd > 0)) {
            nreal n = ceil(to / dt - NIT_EPS);
            hd = to / ((n > (nreal)1.0) ? n : (nreal)1.0);
            if (hd * NIT_RISE < dt) hd = dt;
        }
        bool change = hd > lim * ((nreal)1.0 + (nreal)2.0 * NIT_EPS) || dt > NIT_UP * hd;
        full = (hd < NIT_RISE * lim) ? hd : NIT_RISE * lim;
        left = full;
        part = change ? (nreal)0.5 * full : full;           // half way before a change
        cst[C_FULL] = full;
        cst[C_HOLD] = change ? (nreal)0 : hd;
    }
    const nreal step = (to <= part + NIT_EPS * full) ? to : part;
    part = (part - step > NIT_EPS * full) ? part - step : (nreal)0;
    const bool whole = !(part > 0) && left - step < (nreal)0.25 * full;
    cst[C_W] = whole ? (nreal)1.0 : step / left;
    cst[C_LEFT] = left - step;
    cst[C_PART] = part;
    return step;
}

// one thread: dt (spec ACC "Time step" + the NIT storage limit; nit_step), landing on the next knot
// and event; every series sampled at the step's midpoint; this step's point inflow per cell for the
// limiter
kernel void k_begin_nit(MF_ARGS_NIT) {
    nreal t = cst[C_T];
    nreal tend = cst[C_TEND];
    if (t >= tend || t >= cst[C_SOFT]) { cst[C_DT] = 0; return; }
    nreal dt = cst[C_DTMAX], top = cst[C_DTMAX];
    nreal wsig = cst[C_WSIG], rate = cst[C_RATE], al = cst[C_ALPHA];
    nreal ad = (al < NIT_SLACK * NIT_CFLMAX) ? al : NIT_SLACK * NIT_CFLMAX;
    nreal am = (al < NIT_SLACK * NIT_CFLMAX) ? al / NIT_SLACK : NIT_CFLMAX;
    if (wsig > 0) {
        nreal a = cst[C_DX] / wsig;
        if (ad * a < dt) dt = ad * a;
        if (am * a < top) top = am * a;
    }
    if (rate > 0) {
        if (ad / rate < dt) dt = ad / rate;
        if (am / rate < top) top = am / rate;
    }
    nreal tstop = tend;                         // the next event: a series knot or the batch's end
    nreal eps = cst[C_EPS];
    for (uint k = 0; k < p.n_series; ++k) {
        nreal kn = nit_next_knot(k, t, eps, ser_off, ser_t);
        if (kn < tstop) tstop = kn;
    }
    // float32 rounds the clock by up to 8 ms a step after 36 h, and at a held step the same way every
    // time: the clock ran 1 % off the steps, and the hydrographs with it. So what a step's end is off
    // is owed to the next one.
    const nreal to = (tstop - t) - cst[C_OWED];
    dt = nit_step(cst, dt, top, to);
    const bool lands = dt >= to;
    nreal tnext = tstop;
    if (!lands) {
        const nreal go = dt + cst[C_OWED];
        tnext = t + go;
        if (sizeof(nreal) == 4u) cst[C_OWED] = go - (tnext - t);
    } else {
        cst[C_OWED] = 0;
    }
    cst[C_DT] = dt;
    cst[C_TNEXT] = tnext;
    nreal tm = t + (nreal)0.5 * dt;
    for (uint k = 0; k < p.n_series; ++k) ssamp[k] = nit_sample(k, tm, ser_off, ser_t, ser_v);
    // The levels a full step that events split sees once (kernels_acc9.metal a9_hat): the level edges',
    // for the faces of the step it starts with, and the point levels', which it ends at.
    const nreal still = cst[C_PART], full = (cst[C_FULL] - cst[C_LEFT]) + still;
    for (uint k = 0; k < p.n_series; ++k) {
        nreal edge = ssamp[k], point = ssamp[k];
        if (cst[C_REST] == 0 && still > 0)
            edge = nit_hat(k, t + (nreal)0.5 * (dt + still), dt + still, edge, ser_off, ser_t, ser_v);
        if (cst[C_REST] != 0 || still > 0)
            point = nit_hat(k, (tnext + still) - (nreal)0.5 * full, full, point, ser_off, ser_t, ser_v);
        ssamp[p.n_series + k] = edge;
        ssamp[2u * p.n_series + k] = point;
    }
    cst[C_RAIN] = (p.rain1 > 0u) ? ssamp[p.rain1 - 1u] : (nreal)0;
    nreal dx = cst[C_DX];
    nreal qin = 0;
    for (uint i = 0; i < p.n_p; ++i) if (pkind[i] == P_QVAR || pkind[i] == P_CULV) src[pcell[i]] = 0;
    for (uint i = 0; i < p.n_p; ++i) {
        if (pkind[i] != P_QVAR) continue;
        nreal q = ssamp[pser[i]];
        src[pcell[i]] += ((q > 0) ? q : (nreal)0) * dx * dt;
        qin += q * dx;
    }
    cst[C_QIN] = qin;
    if (p.n_culv != 0u) nit_culverts(zb, V, eta, src, pkind, pcell, pval, red, ser_v, dt, dx, p);
}

// the edge face of edge position e (cell c, inner neighbour c2 / none, sills, outward sign)
inline nreal nit_edge(device const uint* ekind, device const nreal* elev, device const uint* eser,
                      device const nreal* ssamp, device const uchar* ok, device const nreal* zb,
                      device const nreal* eta, device const nreal* nf, constant Params& p, nreal dx,
                      nreal dxf,
                      uint e, uint c, bool inner_ok, uint c2, device const nreal* sill, nreal sgn,
                      nreal qprev, nreal dt) {
    uint kind = ekind[e];
    if (kind == E_CLOSED || ok[c] == 0) return 0;
    nreal zbed = zb[2u * c];
    nreal ec = eta[c];
    nreal ein = inner_ok ? eta[c2] : zbed;
    nreal lev = (kind == E_HVAR) ? ssamp[p.n_series + eser[e]] : elev[e];
    nreal eg = (kind == E_FREE) ? ec - fabs(ec - ein) : lev;
    nreal ef = (ec > eg) ? ec : eg;
    NitFace f = nit_face_p(p, sill, ef, dxf, dx);
    nreal qo_prev = sgn * qprev;
    nreal q0 = (kind == E_FREE) ? fabs(qo_prev) : qo_prev;
    nreal S = (eg - ec) / dx;
    nreal qo = nit_q(f, q0, S, nf[c], dt);
    bool out_only = (kind == E_FREE) || (lev < zbed);
    if (out_only && qo < 0) qo = 0;
    return sgn * qo;
}

// every face (grid nx + 1 by ny + 1): the inner faces from the old state (Jacobi) and the open edges
kernel void k_faces_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny, r = p.r;
    uint i = gid.x, j = gid.y;
    if (i > nx || j > ny) return;
    const uint yo = ny * (nx + 1u);         // qo: x faces, then y faces (k_scale_nit)
    if (cst[C_REST] != 0) {                 // a rest: the full step's discharges again
        const uint raw = yo + (ny + 1u) * nx;
        if (j < ny) qx[j * (nx + 1u) + i] = qo[raw + j * (nx + 1u) + i];
        if (i < nx) qy[j * nx + i] = qo[raw + yo + j * nx + i];
        return;
    }
    dt = cst[C_FULL];
    nreal dx = cst[C_DX], dxf = cst[C_DXF];
    if (j < ny) {                           // x face (j, i): west of cell (j, i)
        uint fi = j * (nx + 1u) + i;
        device const nreal* sill = sx + (size_t)fi * p.sw;
        nreal q = 0;
        if (i > 0u && i < nx) {
            uint L = j * nx + i - 1u, R = L + 1u;
            if (ok[L] != 0 && ok[R] != 0) {
                nreal eL = eta[L], eR = eta[R];
                nreal top = (eL > eR) ? eL : eR;
                nreal ef = nit_face_level(p, cst, s, V, eL, eR, L, R, zb, sill, r, dx);
                NitFace f = nit_face_p(p, sill, ef, dxf, dx);
                nreal S = (eR - eL) / dx;
                nreal n = (nreal)0.5 * (nf[L] + nf[R]);
                uint be = ((ok[L] & NIT_OK_BX) != 0u) ? nit_bface(ser_v, fi, 0u, p) : NIT_NOFACE;
                if (be != NIT_NOFACE) {
                    nreal q0 = qo[fi], qb = q0;
                    if (p.theta != 0u && f.A > (nreal)NIT_A_DRY)
                        qb = nit_theta_q0(f, q0, qo[(q0 >= 0) ? fi - 1u : fi + 1u], dt, dx,
                                          cst[C_THMIN]);
                    q = nit_bridge(ser_v + be, sill, r, ef, f, eL, eR, q0, qb, S, n, dt, dxf, dx);
                } else if (p.theta != 0u) {
                    nreal q0 = qo[fi];
                    q = nit_q_theta(f, q0, qo[(q0 >= 0) ? fi - 1u : fi + 1u], S, n, dt, dx,
                                    cst[C_THMIN]);
                } else {
                    q = nit_q(f, qo[fi], S, n, dt);
                }
                if (p.n_sface != 0u && (ok[L] & NIT_OK_SX) != 0u) {
                    uint so = nit_sface(ser_v, fi, 0u, p);
                    if (so != NIT_NOFACE)
                        q = nit_structure(ser_v, so, sill, r, V[(eL >= eR) ? L : R] / (dx * dx), q,
                                          qo[fi], eL, eR, cst[C_T],
                                          dxf, dx, ser_off, ser_t, p);
                }
            }
        } else if (i == 0u) {
            uint c = j * nx;
            q = nit_edge(ekind, elev, eser, ssamp, ok, zb, eta, nf, p, dx, dxf,
                         2u * nx + j, c, nx > 1u && ok[c + 1u] != 0, c + 1u, sill,
                         (nreal)-1.0, qo[fi], dt);
        } else {
            uint c = j * nx + nx - 1u;
            q = nit_edge(ekind, elev, eser, ssamp, ok, zb, eta, nf, p, dx, dxf,
                         2u * nx + ny + j, c, nx > 1u && ok[c - 1u] != 0, c - 1u,
                         sill, (nreal)1.0, qo[fi], dt);
        }
        qx[fi] = q;
    }
    if (i < nx) {                           // y face (j, i): north of cell (j, i)
        uint fi = j * nx + i;
        device const nreal* sill = sy + (size_t)fi * p.sw;
        nreal q = 0;
        if (j > 0u && j < ny) {
            uint L = (j - 1u) * nx + i, R = L + nx;
            if (ok[L] != 0 && ok[R] != 0) {
                nreal eL = eta[L], eR = eta[R];
                nreal top = (eL > eR) ? eL : eR;
                nreal ef = nit_face_level(p, cst, s, V, eL, eR, L, R, zb, sill, r, dx);
                NitFace f = nit_face_p(p, sill, ef, dxf, dx);
                nreal S = (eR - eL) / dx;
                nreal n = (nreal)0.5 * (nf[L] + nf[R]);
                uint be = ((ok[L] & NIT_OK_BY) != 0u) ? nit_bface(ser_v, fi, 1u, p) : NIT_NOFACE;
                if (be != NIT_NOFACE) {
                    nreal q0 = qo[yo + fi], qb = q0;
                    if (p.theta != 0u && f.A > (nreal)NIT_A_DRY)
                        qb = nit_theta_q0(f, q0, qo[yo + ((q0 >= 0) ? fi - nx : fi + nx)], dt, dx,
                                          cst[C_THMIN]);
                    q = nit_bridge(ser_v + be, sill, r, ef, f, eL, eR, q0, qb, S, n, dt, dxf, dx);
                } else if (p.theta != 0u) {
                    nreal q0 = qo[yo + fi];
                    q = nit_q_theta(f, q0, qo[yo + ((q0 >= 0) ? fi - nx : fi + nx)], S, n, dt, dx,
                                    cst[C_THMIN]);
                } else {
                    q = nit_q(f, qo[yo + fi], S, n, dt);
                }
                if (p.n_sface != 0u && (ok[L] & NIT_OK_SY) != 0u) {
                    uint so = nit_sface(ser_v, fi, 1u, p);
                    if (so != NIT_NOFACE)
                        q = nit_structure(ser_v, so, sill, r, V[(eL >= eR) ? L : R] / (dx * dx), q,
                                          qo[yo + fi], eL, eR, cst[C_T],
                                          dxf, dx, ser_off, ser_t, p);
                }
            }
        } else if (j == 0u) {
            uint c = i;
            q = nit_edge(ekind, elev, eser, ssamp, ok, zb, eta, nf, p, dx, dxf,
                         i, c, ny > 1u && ok[c + nx] != 0, c + nx, sill,
                         (nreal)-1.0, qo[yo + fi], dt);
        } else {
            uint c = (ny - 1u) * nx + i;
            q = nit_edge(ekind, elev, eser, ssamp, ok, zb, eta, nf, p, dx, dxf,
                         nx + i, c, ny > 1u && ok[c - nx] != 0, c - nx, sill,
                         (nreal)1.0, qo[yo + fi], dt);
        }
        qy[fi] = q;
    }
}

// every cell: the positivity factor (spec "Dry cells, positivity and continuity" 1, NIT form)
kernel void k_limit_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny;
    uint i = gid.x, j = gid.y;
    if (i >= nx || j >= ny) return;
    uint c = j * nx + i;
    uint fx = j * (nx + 1u) + i;
    nreal dx = cst[C_DX];
    nreal a = qx[fx + 1u], b = -qx[fx], cc = qy[c + nx], d = -qy[c];
    nreal out = ((((a > 0) ? a : (nreal)0) + ((b > 0) ? b : (nreal)0)) + ((cc > 0) ? cc : (nreal)0)
                 + ((d > 0) ? d : (nreal)0)) * dt * dx;
    nreal avail;
    if (p.loss != 0u) {
        // rainfall losses (losses.py), or a cell partly outside the grid: the cell's share of the
        // rain; the plain expression below is kept as it was so a run without is as before
        avail = ((ok[c] != 0) ? V[c] : (nreal)0) + src[c]
                + ((ok[c] != 0) ? cst[C_RAIN] * dt * dx * dx * nf[p.nx * p.ny + c] : (nreal)0);
    } else {
        avail = ((ok[c] != 0) ? V[c] : (nreal)0) + src[c]
                + ((ok[c] != 0) ? cst[C_RAIN] * dt * dx * dx : (nreal)0);
    }
    if (avail < 0) avail = 0;            // by rounding, where links draw all the cell holds
    lim[c] = (out > avail) ? avail / out : (nreal)1.0;
}

// the discharge a face keeps, qo's first half (kernels_acc9.metal a9_keep). q0: before the step, q: the
// discharge moved, raw: before the limiter (qo's second half, for the rest of the full step), w = C_W
inline nreal nit_keep(nreal q0, nreal q, nreal raw, nreal w) {
    return (w < (nreal)1.0 && raw != 0) ? q0 + w * (q - q0) : q;
}

// every face: scaled by its donor's factor; an inbound edge face has no donor in the grid
kernel void k_scale_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny;
    uint i = gid.x, j = gid.y;
    if (i > nx || j > ny) return;
    const uint raw = ny * (nx + 1u) + (ny + 1u) * nx;       // qo's second half
    if (j < ny) {
        uint fi = j * (nx + 1u) + i;
        nreal f = qx[fi];
        if (i > 0u && i < nx) qx[fi] = f * ((f > 0) ? lim[j * nx + i - 1u] : lim[j * nx + i]);
        else if (i == 0u) { if (f < 0) qx[fi] = f * lim[j * nx]; }
        else { if (f > 0) qx[fi] = f * lim[j * nx + nx - 1u]; }
        qo[fi] = nit_keep(qo[fi], qx[fi], f, cst[C_W]);
        if (cst[C_PART] > 0) qo[raw + fi] = f;
    }
    if (i < nx) {
        uint fi = j * nx + i;
        nreal f = qy[fi];
        if (j > 0u && j < ny) qy[fi] = f * ((f > 0) ? lim[(j - 1u) * nx + i] : lim[j * nx + i]);
        else if (j == 0u) { if (f < 0) qy[fi] = f * lim[i]; }
        else { if (f > 0) qy[fi] = f * lim[(ny - 1u) * nx + i]; }
        const uint o = ny * (nx + 1u) + fi;
        qo[o] = nit_keep(qo[o], qy[fi], f, cst[C_W]);
        if (cst[C_PART] > 0) qo[raw + o] = f;
    }
}

// one thread, on a deck whose links share cells only: the draws on them again (nit_share), now that
// the discharges are settled (kernels_acc9.metal's k_draw). k_point_nit's inflows count, and the
// rain; an outflow there takes what the links leave.
kernel void k_draw_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0 || p.n_culv == 0u || gid.x != 0u || gid.y != 0u) return;
    device const nreal* blk = ser_v + p.cblk;
    if (!nit_shared(blk, p)) return;
    if (nit_share_was_cut(pval, blk, p)) {
        device const nreal* sh = blk + p.n_culv * NIT_CBLK;
        const uint nc = (uint)(sh[0] + (nreal)0.5), room = (uint)(sh[3] + (nreal)0.5);
        const nreal dx = cst[C_DX];
        for (uint i = 0; i < nc; ++i) {
            const uint e0 = (uint)(sh[5u + i] + (nreal)0.5), e1 = (uint)(sh[6u + i] + (nreal)0.5);
            const uint c = pcell[(uint)(sh[e0] + (nreal)0.5)];
            const uint fx = (c / p.nx) * (p.nx + 1u) + c % p.nx;
            const nreal dV = dt * dx * ((qx[fx] - qx[fx + 1u]) + (qy[c] - qy[c + p.nx]));
            nreal w = V[c] + dV;
            for (uint e = e0; e < e1; e += 2u) {
                const uint s = (uint)(sh[e] + (nreal)0.5);
                if (sh[e + 1u] < (nreal)0.5 && pkind[s] == P_QVAR)
                    w += nit_max(ssamp[pser[s]], (nreal)0) * dx * dt;
            }
            w += cst[C_RAIN] * dt * dx * dx * ((p.loss != 0u) ? nf[p.nx * p.ny + c] : (nreal)1.0);
            if (sizeof(nreal) == 4u) w -= (nreal)3.0e-7 * (V[c] + fabs(dV));   // rounding
            pval[room + i] = w;
        }
        nit_share(pval, blk, dt, p);
        for (uint i = 0; i < p.n_p; ++i)
            if (pkind[i] == P_CULV) red[(size_t)pcell[i] * NIT_NR + R_LVL] = 0;
        nit_book(src, pcell, pval, red, blk, p);         // src: the limiter is done with it
    }
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * NIT_CBLK + 15u] < (nreal)0) {
            nit_share_book(pval, blk, k, dt, p);
        }
    }
}

// every cell: continuity on volume, clamp at 0, edge in / out; the old volume is kept in lim
kernel void k_cont_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny;
    uint i = gid.x, j = gid.y;
    if (i >= nx || j >= ny) return;
    uint c = j * nx + i;
    uint fx = j * (nx + 1u) + i;
    nreal dx = cst[C_DX];
    nreal qw = qx[fx], qe = qx[fx + 1u], qn = qy[c], qs = qy[c + nx];
    nreal dV = dt * dx * ((qw - qe) + (qn - qs));
    nreal Vo = V[c];
    nreal Vn = (ok[c] != 0) ? Vo + dV : (nreal)0;
    if ((ok[c] & 2u) != 0u) Vn = Vn + red[(size_t)c * NIT_NR + R_LVL];   // culvert plan
    // no clamp here (13.0.0): the limiter counts this step's rain and point inflow as available, so
    // the volume may dip below 0 until k_point / k_eta add them; k_eta clamps after the rain
    nreal ein = 0, eout = 0;
    if (i == 0u) { ein += (qw > 0) ? qw : (nreal)0; eout += (qw < 0) ? -qw : (nreal)0; }
    if (i + 1u == nx) { ein += (qe < 0) ? -qe : (nreal)0; eout += (qe > 0) ? qe : (nreal)0; }
    if (j == 0u) { ein += (qn > 0) ? qn : (nreal)0; eout += (qn < 0) ? -qn : (nreal)0; }
    if (j + 1u == ny) { ein += (qs < 0) ? -qs : (nreal)0; eout += (qs > 0) ? qs : (nreal)0; }
    device nreal* rc = red + (size_t)c * NIT_NR;
    rc[R_EIN] = ein;
    rc[R_EOUT] = eout;
    lim[c] = Vo;
    V[c] = Vn;
}

// one thread: point inflows in deck order; a negative one takes no more than the cell holds
kernel void k_point_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    nreal dx = cst[C_DX];
    nreal vin = 0;
    for (uint i = 0; i < p.n_p; ++i) {
        nreal add;
        if (pkind[i] == P_CULV) { vin += pval[i]; continue; }   // applied by k_cont_nit
        if (pkind[i] == P_QVAR) add = ssamp[pser[i]] * dx * dt;
        else continue;
        uint c = pcell[i];
        if (add < 0 && V[c] + add < 0) add = (V[c] > 0) ? -V[c] : (nreal)0;
        V[c] = V[c] + add;
        vin += add;
    }
    cst[C_VIN] = cst[C_VIN] + vin;
}

// The rain in float32 (Boann 15.0.0). A step's rain is a few litres on a cell that holds thousands of
// cubic metres, and at a constant step the cell rounds the same sum the same way step after step: light
// rain on deep water was lost whole, or made. So each cell takes its rain in whole parcels its volume
// adds without rounding, and keeps what is left over, less than one parcel, for its next step (left:
// src's second half). The parcel is a power of two, once or twice the spacing of float32 numbers at the
// volume held, whatever the depth. float64 needs none of this.
inline nreal nit_rain(device nreal* left, nreal rain, nreal held, nreal parcel) {
    const nreal due = left[0] + rain;
    const nreal top = fabs(held) + due;
    while (parcel * (nreal)16777216.0 < top) parcel = parcel * (nreal)4.0;      // 2^24
    const nreal falls = floor(due / parcel) * parcel;
    left[0] = due - falls;
    return falls;
}

// every cell: rainfall, the point level (the last level line on the cell), and the level from the
// volume (a cell whose volume did not change keeps its level bit for bit)
kernel void k_eta_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny;
    uint i = gid.x, j = gid.y;
    if (i >= nx || j >= ny) return;
    uint c = j * nx + i;
    device nreal* rc = red + (size_t)c * NIT_NR;
    device const nreal* sc = s + (size_t)c * p.m;
    nreal asub = cst[C_ASUB];
    if (ok[c] == 0) {
        V[c] = 0; eta[c] = sc[0]; rc[R_RAIN] = 0; rc[R_LVL] = 0; rc[R_CLIP] = 0;
        return;
    }
    nreal dx = cst[C_DX];
    nreal Vn = V[c];
    nreal rain = 0;
    if (cst[C_RAIN] > 0) {
        if (p.loss != 0u) {
            rain = cst[C_RAIN] * dt * dx * dx * nf[p.nx * p.ny + c];   // the cell's share
        } else {
            rain = cst[C_RAIN] * dt * dx * dx;
        }
        if (sizeof(nreal) == 4u) rain = nit_rain(src + p.nx * p.ny + c, rain, Vn, cst[C_GRAIN]);
        Vn = Vn + rain;
    }
    nreal clip = (Vn < 0) ? -Vn : (nreal)0;      // clamp at 0 after the step's inflow and rain
    if (Vn < 0) Vn = 0;
    rc[R_CLIP] = clip;
    nreal dl = 0;
    if (lvl[c] != 0u) {
        uint k = lvl[c] - 1u;
        nreal lev = pval[k];
        if (pkind[k] == P_HVAR) lev = ssamp[2u * p.n_series + pser[k]];
        nreal zbed = zb[2u * c];
        nreal tgt = (lev > zbed) ? lev : zbed;
        nreal vt = nit_volume(sc, p.m, asub, tgt);
        if (cst[C_PART] > 0) vt = lim[c] + (vt - lim[c]) * (dt / (dt + cst[C_PART]));   // on the way
        dl = vt - Vn;
        Vn = vt;
    }
    rc[R_RAIN] = rain;
    rc[R_LVL] = dl;
    if (Vn != lim[c]) eta[c] = nit_invert(sc, p.m, asub, Vn);
    V[c] = Vn;
}

// the face speed |q| / h_f of a face (0 when h_f <= H_VEL)
inline nreal nit_speed(nreal q, NitFace f) {
    return (f.h > (nreal)NIT_H_VEL) ? fabs(q) / f.h : (nreal)0;
}

// the speed v of a face as the maps show it (Boann 17.0.7; why: kernels_acc9.metal a9_shown): no more
// than NIT_FR_SHOWN times the wave speed, or the Manning speed of the face where the surface falls
// by S (> 0) down the flow on both sides of the cell. n <= 0: no friction, no bound. The wave speed is
// that of the water over the face's lowest sill, d (nit_deep), as at the gauges: a channel narrower
// than the cell runs faster than the face's mean depth would let it (17.0.10).
#define NIT_FR_SHOWN 2.0
inline nreal nit_deep(constant Params& p, device const nreal* sill, nreal ef) {
    nreal z = sill[0];
    for (uint k = 1; k < p.r; ++k) {
        if (sill[k] < z) z = sill[k];
    }
    return (ef > z) ? ef - z : (nreal)0;
}
inline nreal nit_shown(nreal v, NitFace f, nreal d, nreal S, nreal n) {
    nreal w2 = (nreal)(NIT_FR_SHOWN * NIT_FR_SHOWN) * (nreal)NIT_G * d;
    if (v * v <= w2 || n <= 0) return v;
    nreal m = (S > 0) ? f.K * sqrt(S) / (n * f.h) : (nreal)0;
    nreal w = sqrt(w2);
    if (m > w) w = m;
    return (v < w) ? v : w;
}

// every cell, on the state at the end of the step: maxima and arrival (spec "Outputs and maxima"),
// and the next step's signal speed and storage rate
kernel void k_track_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx, ny = p.ny, r = p.r;
    uint i = gid.x, j = gid.y;
    if (i >= nx || j >= ny) return;
    uint c = j * nx + i;
    device nreal* rc = red + (size_t)c * NIT_NR;
    device nreal* mc = mx + (size_t)c * NIT_NM;
    device const nreal* sc = s + (size_t)c * p.m;
    nreal dx = cst[C_DX], dxf = cst[C_DXF], asub = cst[C_ASUB];
    nreal tn = cst[C_TNEXT];
    if (ok[c] == 0) {
        rc[R_WSIG] = 0; rc[R_RATE] = 0; rc[R_HMAX] = 0; rc[R_VMAX] = 0;
        return;
    }
    nreal ec = eta[c];
    nreal zbed = zb[2u * c];
    nreal h = ec - zbed;
    if (h < 0) h = 0;
    uint fx = j * (nx + 1u) + i;
    // speeds: the larger of each axis's two faces
    nreal ux = 0, uy = 0;
    nreal vx = 0, vy = 0;                    // as shown (nit_shown)
    nreal fl[4];                             // the surface's fall to the W, E, N, S neighbour
    for (uint side = 0; side < 4u; ++side) {
        bool xa = side < 2u;
        bool hi = (side & 1u) != 0u;
        bool edge = xa ? (hi ? i + 1u == nx : i == 0u) : (hi ? j + 1u == ny : j == 0u);
        fl[side] = 0;
        if (edge) continue;
        uint o = xa ? (hi ? c + 1u : c - 1u) : (hi ? c + nx : c - nx);
        if (ok[o] != 0) fl[side] = (ec - eta[o]) / dx;
    }
    for (uint side = 0; side < 4u; ++side) {
        bool xa = side < 2u;
        bool hi = (side & 1u) != 0u;        // east / south
        uint fi = xa ? fx + (hi ? 1u : 0u) : c + (hi ? nx : 0u);
        device const nreal* sill = (xa ? sx : sy) + (size_t)fi * p.sw;
        nreal q = xa ? qx[fi] : qy[fi];
        if (cst[C_W] < (nreal)1.0) q = qo[xa ? fi : ny * (nx + 1u) + fi];     // the state
        bool edge = xa ? (hi ? i + 1u == nx : i == 0u) : (hi ? j + 1u == ny : j == 0u);
        nreal v = 0, w = 0;
        uint lo = (xa ? 0u : 2u) + (q > 0 ? 0u : 1u), to = (xa ? 0u : 2u) + (q > 0 ? 1u : 0u);
        nreal S = (-fl[lo] < fl[to]) ? -fl[lo] : fl[to];     // the smaller fall down the flow
        if (edge) {
            NitFace f = nit_face_p(p, sill, ec, dxf, dx);
            v = nit_speed(q, f);
            w = nit_shown(v, f, nit_deep(p, sill, ec), S, nf[c]);
        } else {
            uint o = xa ? (hi ? c + 1u : c - 1u) : (hi ? c + nx : c - nx);
            if (ok[o] != 0) {
                uint L = hi ? c : o, R = hi ? o : c;
                nreal eL = eta[L], eR = eta[R];
                nreal ef = nit_face_level(p, cst, s, V, eL, eR, L, R, zb, sill, r, dx);
                NitFace f = nit_face_p(p, sill, ef, dxf, dx);
                v = nit_speed(q, f);
                w = nit_shown(v, f, nit_deep(p, sill, ef), S, (nreal)0.5 * (nf[c] + nf[o]));
            }
        }
        if (xa) {
            if (v > ux) ux = v;
            if (w > vx) vx = w;
        } else {
            if (v > uy) uy = v;
            if (w > vy) vy = w;
        }
    }
    nreal u = (ux > uy) ? ux : uy;
    rc[R_WSIG] = (h > (nreal)NIT_H_DRY) ? sqrt((nreal)NIT_G * h) + u : (nreal)0;
    // storage rate of the east and south faces (inner faces only)
    nreal rate = 0;
    for (uint side = 0; side < 2u; ++side) {
        bool xa = side == 0u;
        if (xa ? i + 1u >= nx : j + 1u >= ny) continue;
        uint o = xa ? c + 1u : c + nx;
        if (ok[o] == 0) continue;
        uint fi = xa ? fx + 1u : c + nx;
        device const nreal* sill = (xa ? sx : sy) + (size_t)fi * p.sw;
        nreal eL = ec, eR = eta[o];
        nreal top = (eL > eR) ? eL : eR;
        nreal ef = nit_face_level(p, cst, s, V, eL, eR, c, o, zb, sill, r, dx);
        NitFace f = nit_face_p(p, sill, ef, dxf, dx);
        if (f.h > (nreal)NIT_H_DRY) {
            nreal aL = nit_area(sc, p.m, asub, top);
            nreal aR = nit_area(s + (size_t)o * p.m, p.m, asub, top);
            nreal a = (aL < aR) ? aL : aR;
            if (a < asub) a = asub;
            nreal rr = sqrt((nreal)NIT_G * f.h / a);
            if (rr > rate) rate = rr;
        }
    }
    // a level edge's water outside, where it is about to fill this cell (kernels_acc9.metal a9_outside):
    // its wave speed, and the storage rate of its face
    for (uint side = 0; side < 4u; ++side) {
        bool xa = side < 2u;
        bool hi = (side & 1u) != 0u;
        if (!(xa ? (hi ? i + 1u == nx : i == 0u) : (hi ? j + 1u == ny : j == 0u))) continue;
        uint e = xa ? 2u * nx + (hi ? ny : 0u) + j : (hi ? nx : 0u) + i;
        if (ekind[e] != E_HFIX && ekind[e] != E_HVAR) continue;
        nreal lev = elev[e];
        if (ekind[e] == E_HVAR) {
            lev = nit_sample(eser[e], tn, ser_off, ser_t, ser_v);
            nreal on = nit_sample(eser[e], tn + cst[C_DTMAX], ser_off, ser_t, ser_v);
            if (on > lev) lev = on;
        }
        nreal H = lev - zbed;
        if (!(H > (nreal)NIT_H_DRY && H > (nreal)NIT_FILL * h)) continue;
        nreal w = sqrt((nreal)NIT_G * H);
        if (w > rc[R_WSIG]) rc[R_WSIG] = w;
        device const nreal* sill = (xa ? sx : sy)
                                   + (size_t)(xa ? fx + (hi ? 1u : 0u) : c + (hi ? nx : 0u)) * p.sw;
        NitFace f = nit_face_p(p, sill, lev, dxf, dx);
        if (f.h > (nreal)NIT_H_DRY) {
            nreal a = nit_area(sc, p.m, asub, lev);
            if (a < asub) a = asub;
            nreal rr = sqrt((nreal)NIT_G * f.h / a);
            if (rr > rate) rate = rr;
        }
    }
    rc[R_RATE] = rate;
    // maxima and arrival
    nreal spd = sqrt(vx * vx + vy * vy);
    if (h > (nreal)NIT_H_DRY && ec > mc[M_ETA]) mc[M_ETA] = ec;
    if (h > mc[M_H]) { mc[M_H] = h; mc[M_TMAX] = tn; }
    if (spd > mc[M_VMAX]) mc[M_VMAX] = spd;
    nreal dv = h * spd;
    if (dv > mc[M_DV]) mc[M_DV] = dv;
    device nreal* ac = arr + (size_t)c * p.m;
    nreal ad = cst[C_ARR];
    if (ac[p.m - 1u] < 0) {
        for (uint k = 0; k < p.m; ++k) {
            if (ac[k] >= 0) continue;
            if (ec - sc[k] > ad) ac[k] = tn; else break;
        }
    }
    rc[R_HMAX] = h;
    rc[R_VMAX] = spd;
}

// one thread per row: the row's totals, left to right
kernel void k_rows_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    uint nx = p.nx;
    uint j = gid.y;
    if (gid.x != 0u || j >= p.ny) return;
    nreal t[NIT_NR];
    for (uint k = 0; k < NIT_NR; ++k) t[k] = 0;
    for (uint i = 0; i < nx; ++i) {
        device const nreal* rc = red + (size_t)(j * nx + i) * NIT_NR;
        for (uint k = 0; k < R_WSIG; ++k) t[k] += rc[k];
        for (uint k = R_WSIG; k < NIT_NR; ++k) if (rc[k] > t[k]) t[k] = rc[k];
    }
    device nreal* rr = rowr + (size_t)j * NIT_NR;
    for (uint k = 0; k < NIT_NR; ++k) rr[k] = t[k];
}

// one thread: the rows' totals in row order; close the step
kernel void k_end_nit(MF_ARGS_NIT) {
    nreal dt = cst[C_DT];
    if (dt <= 0) return;
    nreal t[NIT_NR];
    for (uint k = 0; k < NIT_NR; ++k) t[k] = 0;
    for (uint j = 0; j < p.ny; ++j) {
        device const nreal* rr = rowr + (size_t)j * NIT_NR;
        for (uint k = 0; k < R_WSIG; ++k) t[k] += rr[k];
        for (uint k = R_WSIG; k < NIT_NR; ++k) if (rr[k] > t[k]) t[k] = rr[k];
    }
    nreal dx = cst[C_DX];
    cst[C_VCLIP] = cst[C_VCLIP] + t[R_CLIP];
    nreal drn = 0;                               // drained at a point level: water out, not less in
    for (uint i = 0; i < p.n_p; ++i) {
        if ((pkind[i] == P_HFIX || pkind[i] == P_HVAR) && lvl[pcell[i]] == i + 1u) {
            nreal dl = red[(size_t)pcell[i] * NIT_NR + R_LVL];
            if (dl < 0) drn -= dl;
        }
    }
    cst[C_VIN] = cst[C_VIN] + t[R_EIN] * dt * dx + t[R_RAIN] + (t[R_LVL] + drn);
    cst[C_VOUT] = cst[C_VOUT] + t[R_EOUT] * dt * dx + drn;
    cst[C_VRAIN] = cst[C_VRAIN] + t[R_RAIN];
    if (p.loss != 0u) cst[C_RAIND] = cst[C_RAIND] + cst[C_RAIN] * dt;
    cst[C_WSIG] = t[R_WSIG];
    cst[C_RATE] = t[R_RATE];
    cst[C_HMAX] = t[R_HMAX];
    cst[C_VMAX] = t[R_VMAX];
    cst[C_T] = cst[C_TNEXT];
    cst[C_STEPS] = cst[C_STEPS] + (nreal)1.0;
    if (dt < cst[C_MINDT]) cst[C_MINDT] = dt;
    cst[C_LASTDT] = dt;
}
