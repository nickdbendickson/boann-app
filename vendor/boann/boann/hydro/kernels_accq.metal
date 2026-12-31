// Boann local-inertial (ACC) on a quadtree (Boann quadtree design, phase Q5, 2026-12-07).
//
// The uniform ACC (kernels_acc9.metal: Bates, Horritt & Fewtrell 2010 [B10], de Almeida, Bates,
// Freer & Souvignet 2012 [A12], semi-implicit Manning friction) on the leaf cells of a static
// block quadtree (qtmesh.py): cells of 1, 2, 4 or 8 fine cells a side, the 2:1 rule over the
// eight neighbours, one global time step. Written from the uniform kernels and the quadtree
// design note (finite-volume bookkeeping on non-uniform cells: Berger & Colella 1989; Popinet
// 2011); no other model's source.
//
// What the quadtree changes, and nothing else:
//   - a face joins two leaves, or a leaf and the grid's edge, along a length of 1, 2 or 4 ... fine
//     cells; its discharge q is per unit width, positive east / south, as on the grid;
//   - a face's surface slope is over its centre-to-centre distance, half the two cells' sides
//     (an edge face: the cell's side); the uniform ACC's p.dx;
//   - the discharges the face update reads around it (qa, qb behind / ahead along the flow, qp
//     the mean of the transverse faces) are each side's mean: its faces weighted by length / side
//     (a side of one face: that face's own q, so a mesh of fine cells only is the uniform ACC);
//   - continuity, the positivity limiter and the point sources use the cell's own side and area;
//   - the wave speed that sets dt is divided by the cell's side in fine cells.
// Functions copied word for word from kernels_acc9.metal are kept so by a test
// (test_boann_accq.py); a9q_face / a9q_edge are a9_face / a9_edge with the face distance dxf in
// place of p.dx. A mesh of fine cells only runs the uniform ACC's deck to the same bits (gate G0).
//
// One source, three builds, as kernels_acc9.metal: Metal and OpenCL (float), the CPU float64
// build (cpu_kernels_accq.cpp, the reference) and the CPU float32 build (cpu_kernels_accq_f32.cpp).
// Lists (faces, cells) run on a 2-D grid of p.gw threads a row: index = gid.y * p.gw + gid.x;
// on the CPU every total is summed per row of that grid and then in row order (bit-identical at
// any thread count), on a GPU with integer atomics, as on the grid.
//
// One step, six dispatches:
//   k_head   one thread: the end of the last step, the start of this one (a9_end / a9_begin)
//   k_faces  every face from the old state (Jacobi): interior (a9q_face, breakline crest cap),
//            open edge (a9q_edge), wall (0)
//   k_scale  each cell's positivity factor
//   k_fscale each face scaled by its donor cell's factor; edge inflow / outflow totals
//   k_cont   continuity, the cell's point inflows in deck order, rain, the clamp, point levels
//   k_obs    maxima, arrival, the wave speed that sets the next dt
// No dry-tile skip and no window (the quadtree itself is the saving here).

#ifndef MF_CPU
#include <metal_stdlib>
using namespace metal;
#define B(i) [[buffer(i)]]
#define GID [[thread_position_in_grid]]
#endif

#if defined(A9_F64)
typedef double real;
typedef unsigned long long a9_u64;
#define RL(x) x
#else
typedef float real;
#define RL(x) x##f
#endif

// CPU builds (not OpenCL, which also defines MF_CPU) sum per row; GPUs use atomics
#if defined(MF_CPU) && !defined(MF_OCL)
#define A9_ROWS 1
#endif

// edge kinds (spec: Edge kinds)
#define A9_CLOSED 0u
#define A9_FREE 1u
#define A9_LEVEL 2u
// point source kinds
#define A9_QVAR 0u
#define A9_PLEVEL 1u
#define A9_CULV 2u    // a culvert's inlet or outlet patch cell: sdh holds this step's planned volume
#define A9_CSTATE 3u  // a culvert's state word in sdh (k_head's own; no cell update reads it)
// bits of ok (per cell): a valid cell; a cell with a point inflow; a cell with a point level
#define A9_OK_VALID 1u
#define A9_OK_QVAR 2u
#define A9_OK_LEVEL 4u
#define A9_OK_BX 8u      // the x face east of this cell is a bridge face (bridge.py)
#define A9_OK_BY 16u     // the y face south of this cell is a bridge face
#define A9_OK_CX 32u     // the x face east of this cell has a breakline crest (breakline.py)
#define A9_OK_CY 64u     // the y face south of this cell has a breakline crest

// words of st (real)
#define S_T 0         // time since the batch started (s), at the end of the last step
#define S_DT 1        // this step's dt; 0 once the batch is done
#define S_TMID 2      // mid-step time since the batch started (s)
#define S_SMAX 3      // largest sqrt(g h) + |u| over wet cells in the last observed state (m/s)
#define S_DONE 4      // 1 once the batch reached its end (or soft stop) time
#define S_LAST 5      // 1 when this step lands on the end time
#define S_RDEPTH 6    // this step's rainfall depth (m)
#define S_VIN 7       // volume in during the batch: sources, point levels, edges (m3)
#define S_VOUT 8      // volume out through edges and at point levels during the batch (m3)
#define S_CLIP 9      // volume the clamp at 0 added during the batch (m3)
#define S_RAIN 10     // rainfall depth summed over the batch's steps (m)
#define S_STEPS 11    // steps taken in the batch
#define S_MINDT 12    // smallest dt in the batch
#define S_LASTDT 13   // the last step's dt
#define S_QIN 14      // the last step's inflow rate: sources, edges, point levels (m3/s)
#define S_QOUT 15     // the last step's outflow rate: edges, point levels (m3/s)
#define S_QSRC 16     // this step's point-inflow rate (m3/s), signed
#define S_HOLD 17     // the full step the run holds (a9_step); 0: chosen anew at the next one
#define S_FULL 18     // the full step in hand: the faces are updated over it, once
#define S_PART 19     // the time of it still to go after this step (it may end half way)
#define S_TO 20       // the time left to the event the batch lands on
#define S_W 21        // how far the discharges go in this step, as a share of the way still to go
#define S_REST 22     // 1: this step is the rest of a full step, whose faces stand
#define S_LEFT 23     // the time from the end of this step to the end of the whole full step
#define S_WORDS 24

// words of ust (uint, GPU atomics only)
#define U_SMAX 0      // float bits of the step's largest wave speed
#define U_EIN 1       // edge inflow rate, A9_FIXQ units
#define U_EOUT 2      // edge outflow rate, A9_FIXQ units
#define U_CLIP 3      // clamped volume, A9_FIXV units
#define U_NSTEP 4     // full steps taken since the run started, plus 2 (the host starts it at 2)
#define U_WORDS 8
#define A9_FIXQ 1.0e-4f   // m3/s per unit of the edge rate totals
#define A9_FIXV 1.0e-6f   // m3 per unit of the clamped total
#define A9_FIXMAX 4294967040.0f   // largest float32 <= UINT_MAX (0xFFFFFF00): saturate the fixed-point conversion here (M2)

// row accumulators (CPU): A9_RW words per row of a dispatch
#define R_EIN 0
#define R_EOUT 1
#define R_CLIP 2
#define R_SMAX 3
#define A9_RW 8       // a 64-byte line per row of doubles, so cores do not share lines

// -- the quadtree's own -------------------------------------------------------------------------
#define AQ_NONE 0xFFFFFFFFu
// face kinds (qtmesh.K_*): interior; wall (NoData) on the R / L side; grid edge on the R / L side
#define AQ_IN 0u
#define AQ_WALL_L 1u
#define AQ_WALL_R 2u
#define AQ_EDGE_L 3u
#define AQ_EDGE_R 4u
// cell sides (qtmesh.SIDE_*)
#define AQ_E 0u
#define AQ_W 1u
#define AQ_S 2u
#define AQ_N 3u

struct Params {
    uint nx, ny;          // the fine grid
    uint r0, c0, wr, wc;  // wr: the last row of the row accumulators (a9_end); the rest unused
    uint n_src;           // point sources (inflows and levels), deck order
    uint n_series;
    uint fric2d;          // 1: 2-D friction magnitude; 0: |q|
    uint rain;            // series index + 1 of the rainfall rate (m/s); 0: no rain
    uint mode;            // 0: steps; 1: observe only (the t = 0 sample); 2: end the last step; 3: the level edges' wave speed
    uint n_culv;          // 0 (no culverts on the quadtree yet)
    uint n_bface;         // 0 (no bridges on the quadtree yet)
    uint bbase;
    uint n_zface;         // unused: crests are per face (fzc)
    uint zbase;
    uint nc;              // leaf cells
    uint nf;              // faces
    uint gw;              // threads a row of the list dispatches
    uint skip;            // 1: dry-tile skip (Boann 13.7.0): only faces and cells of tiles with
                          // tsk[tile] != 0 run; k_cont marks tsk[nt + tile] where a cell holds
                          // water; tsk[2 nt + cell] is the cell's tile
    uint nt;              // tiles (the quadtree's 16 x 16-fine-cell blocks)
    uint loss;            // 1: rainfall losses (losses.py; Boann 13.7.0): nm[nc + C] is leaf C's
                          // share of the rain that reaches the grid (the mean of its fine cells')
    uint lbase;           // the level series about the batch (a9_hat): where they start in ser_ab
    uint lrow;            // ... and the reals of each; 0: none
    real dx;              // the fine cell (m)
    real dt_max;          // initial_tstep
    real alpha;           // min(cfl, CFL_MAX)
    real g;
    real h_dry;
    real h_vel;
    real h_max;
    real theta;
    real arr_depth;
    real t_end;
    real t_soft;
    real t_base;
};

// Buffers. Cells (nc): z, nm, ok, h, fac, inq, hmax, tmax, arr, vmax, dvmax, emax, sz (side in
// fine cells). Faces (nf): qf (the discharge, per unit width), qfn (this step's, before the
// limiter; then the discharge moved, where S_W < 1), fcn (4 per face: L, R, the leaf behind L, the leaf ahead of R; for an edge face the
// leaf inward of its cell, in L's or R's slot), finfo (axis | kind << 1 | edge kind << 4 |
// edge series << 6), flen (length in fine cells), fzc (breakline crest; -3e38 none).
// Sides: coff (4 nc + 1), cface: cell i's side s is cface[coff[4 i + s] .. coff[4 i + s + 1]).
#define AQ_ARGS \
    device const real* z B(0), \
    device const real* nm B(1), \
    device const uchar* ok B(2), \
    device real* h B(3), \
    device real* qf B(4), \
    device real* qfn B(5), \
    device real* fac B(6), \
    device real* inq B(7), \
    device real* hmax B(8), \
    device real* tmax B(9), \
    device real* arr B(10), \
    device real* vmax B(11), \
    device real* dvmax B(12), \
    device real* emax B(13), \
    device const uint* s_cell B(14), \
    device const uint* s_kind B(15), \
    device const uint* s_ser B(16), \
    device const real* ser_ab B(17), \
    device real* st B(18), \
    device uint* ust B(19), \
    device real* rows B(20), \
    device real* sdh B(21), \
    device const real* sz B(22), \
    device const uint* fcn B(23), \
    device const uint* finfo B(24), \
    device const real* flen B(25), \
    device const real* fzc B(26), \
    device const uint* coff B(27), \
    device const uint* cface B(28), \
    device uint* tsk B(29), \
    constant Params& p B(30), \
    uint2 gid GID

// -- copied from kernels_acc9.metal ---------------------------------------------------------------

inline real a9_max(real a, real b) { return a >= b ? a : b; }
inline real a9_min(real a, real b) { return a <= b ? a : b; }

inline real a9_inv73(real hh) {
#if defined(A9_F64)
    real y = as_type<double>(0x553EF0D844D013AAull - as_type<a9_u64>(hh) / 3ull);
    for (int k = 0; k < 4; ++k) {
        y = y * (RL(4.0) - hh * (y * y * y)) * RL(0.3333333333333333);
    }
#else
    real y = as_type<float>(0x54A22F00u - as_type<uint>(hh) / 3u);
    for (int k = 0; k < 3; ++k) {
        y = y * (RL(4.0) - hh * (y * y * y)) * RL(0.33333334);
    }
#endif
    real y2 = y * y;
    return y * (y2 * y2 * y2);
}

inline real a9_series(device const real* ser_ab, uint s, real t) {
    return ser_ab[2u * s] + ser_ab[2u * s + 1u] * t;
}

// Friction on the NEW discharge (13.0.0): solve q (1 + cf |q|) = num exactly,
// q = 2 num / (1 + sqrt(1 + 4 cf |num|)), then (2-D friction) one pass with the transverse mean qp
// held: q = num / (1 + cf sqrt(q1^2 + qp^2)). The old form put the OLD |q| in the denominator, which
// on a thin sheet (cf |q| >> 1) maps q_new = Q^2 / q_old: a 2-cycle that never decays.
inline real a9_fric(real num, real cf, real qp, constant Params& p) {
    real q1 = RL(2.0) * num / (RL(1.0) + sqrt(RL(1.0) + RL(4.0) * cf * fabs(num)));
    if (p.fric2d == 0u || qp == RL(0.0)) return q1;
    return num / (RL(1.0) + cf * sqrt(q1 * q1 + qp * qp));
}

// The weight of the [A12] blend (Boann 15.0.0). c2 = g h dt^2 / dx^2 of a face: at theta 1 the grid
// carries every wave while 2 c2 < 1, but the blend lowers that to 2 c2 < theta (at theta 0.7 and
// cfl 0.7 a deep pool at rest rang at a constant step), so a face's weight stays above 2.2 c2.
#define A9_TH_C2 RL(2.2)
inline real a9_theta(real c2, constant Params& p) {
    return p.theta < RL(1.0) ? a9_max(p.theta, a9_min(A9_TH_C2 * c2, RL(1.0))) : p.theta;
}

inline real a9q_face(real etaL, real etaR, real zf, real q, real qa, real qb, real qp,
                    real nf2, real dt, real dxf, constant Params& p) {
    real hf = a9_max(etaL, etaR) - zf;
    if (hf <= p.h_dry) {
        return RL(0.0);
    }
    real hc = a9_min(hf, p.h_max);
    real S = (etaR - etaL) / dxf;
    real cf = p.g * dt * nf2 * a9_inv73(hc);
    real press = p.g * hc * dt * S;
    real rc = dt / dxf;
    real c2 = p.g * hc * rc * rc;
    real th = a9_theta(c2, p);
    real qw = th * q + (RL(1.0) - th) * RL(0.5) * (qa + qb);
    real qn = a9_fric(qw - press, cf, qp, p);
    // no flow against the surface gradient: the weighting diffuses momentum [A12], it must not
    // push water uphill (spec: step 8)
    if (th < RL(1.0) && ((qn > RL(0.0) && S > RL(0.0)) || (qn < RL(0.0) && S < RL(0.0)))) {
        qn = a9_fric(q - press, cf, qp, p);
    }
    return qn;
}

#define A9_CREST_C RL(1.7046)
#define A9_CREST_M RL(0.67)
inline real a9_crest_cap(real qn, real etaL, real etaR, real zf, real wc) {
    const real eu = a9_max(etaL, etaR), ed = a9_min(etaL, etaR);
    const real sg = etaL > etaR ? RL(1.0) : RL(-1.0);
    if (!(eu > zf) || qn * sg <= RL(0.0)) {
        return qn;
    }
    const real H = eu - zf, Hd = ed - zf;
    real w = (wc < RL(0.0) ? -wc : A9_CREST_C) * H * sqrt(H);   // wc < 0: the line's own C is -wc
    if (Hd > A9_CREST_M * H) {
        const real s = Hd / H;
        w = w * a9_min(RL(1.0), s * sqrt(RL(1.0) - s) /
                                (A9_CREST_M * sqrt(RL(1.0) - A9_CREST_M)));
    }
    return fabs(qn) > w ? sg * w : qn;
}

#define A9_BBLK 12u
#define A9_BSWITCH RL(0.05)   // bridge.SWITCH_BAND

#define A9_NOFACE 0xFFFFFFFFu

inline uint a9_bface(device const real* ser_ab, uint f, uint axis, constant Params& p) {
    const uint key = 2u * f + axis;
    const real hi = (real)(key >> 12), lo = (real)(key & 4095u);
    device const real* blk = ser_ab + p.bbase;
    uint a = 0u, b = p.n_bface;          // binary search over the sorted keys
    while (a < b) {
        uint m = (a + b) >> 1;
        device const real* e = blk + m * A9_BBLK;
        if (e[0] < hi || (e[0] == hi && e[1] < lo)) {
            a = m + 1u;
        } else {
            b = m;
        }
    }
    if (a < p.n_bface) {
        device const real* e = blk + a * A9_BBLK;
        if (e[0] == hi && e[1] == lo) {
            return p.bbase + a * A9_BBLK;
        }
    }
    return A9_NOFACE;
}

inline real a9_bridge(device const real* ser_ab, uint eo, real etaL, real etaR, real zL, real zR,
                      real zf, real q,
                      real qa, real qb, real qp, real nf2, real dt, constant Params& p) {
    real hf = a9_max(etaL, etaR) - zf;
    if (hf <= p.h_dry) {
        return RL(0.0);
    }
    device const real* e = ser_ab + eo;
    const real zlow = e[2], ztop = e[3], beta = e[4];
    real hc = a9_min(hf, p.h_max);
    real S = (etaR - etaL) / p.dx;
    real below = a9_min(a9_max((zlow - zf) / hf, RL(0.0)), RL(1.0));
    // friction and pier drag on the new discharge (13.0.0, a9_fric)
    real cf = p.g * dt * nf2 * a9_inv73(hc) + dt * e[5] * beta * below / (RL(2.0) * hc * p.dx);
    real press = p.g * hc * dt * S;
    real rc = dt / p.dx;
    real c2 = p.g * hc * rc * rc;
    real th = a9_theta(c2, p);
    real qw = th * q + (RL(1.0) - th) * RL(0.5) * (qa + qb);
    real qn = a9_fric(qw - press, cf, qp, p);
    if (th < RL(1.0) && ((qn > RL(0.0) && S > RL(0.0)) || (qn < RL(0.0) && S < RL(0.0)))) {
        qn = a9_fric(q - press, cf, qp, p);
    }
    if (e[10] > RL(1.5) && etaL != etaR) {
        const real eu = a9_max(etaL, etaR), ed = a9_min(etaL, etaR);
        const real sg = etaL > etaR ? RL(1.0) : RL(-1.0);
        // upstream energy level: + the approach velocity head (the face's discharge over the
        // upstream depth, toward the bridge only, at most critical: h / 2)
        const real hu = eu - (etaL > etaR ? zL : zR), qa = q * sg;
        real E = eu;
        if (qa > RL(0.0) && hu > p.h_dry) {
            E = eu + a9_min(qa * qa / (RL(2.0) * p.g * hu * hu), RL(0.5) * hu);
        }
        if (E > zlow && qn * sg > RL(0.0)) {
            const real Z = a9_max(zlow - zf, RL(0.0));
            const real a = Z * (RL(1.0) - beta);
            const real qf = e[6] * a * sqrt(RL(2.0) * p.g * a9_max(E - zf - RL(0.5) * Z, RL(0.0)));
            const real qs = e[7] * a * sqrt(RL(2.0) * p.g * (E - ed));
            // outlet free: sluice; tailwater above the low chord: orifice (straight blend over
            // the first A9_BSWITCH of the opening height)
            const real wb = Z > RL(0.0) ? a9_min(a9_max((ed - zlow) / (A9_BSWITCH * Z), RL(0.0)),
                                                  RL(1.0)) : RL(1.0);
            real cap = qf + wb * (qs - qf);
            if (E > ztop) {
                const real H = E - ztop, Hd = ed - ztop, M = e[9];
                real w = e[8] * H * sqrt(H);
                if (Hd > M * H) {
                    const real s = Hd / H;
                    w = w * a9_min(RL(1.0), s * sqrt(RL(1.0) - s) / (M * sqrt(RL(1.0) - M)));
                }
                cap = cap + w;
            }
            if (fabs(qn) > cap) {
                qn = sg * cap;
            }
        }
    }
    return qn;
}

inline real a9q_edge(uint kind, real level, real hcell, real zc, real eta_in, real qo, real qp,
                    real n2c, real dt, real dxf, constant Params& p) {
    real etac = zc + hcell;
    real hf, eg, qprev;
    if (kind == A9_FREE) {
        hf = hcell;
        eg = etac - fabs(etac - eta_in);
        qprev = fabs(qo);
    } else {
        eg = level;
        hf = a9_max(eg, etac) - zc;
        qprev = qo;
    }
    if (hf <= p.h_dry) {
        return RL(0.0);
    }
    real hc = a9_min(hf, p.h_max);
    real So = (etac - eg) / dxf;       // outward surface fall over one cell
    real qn = a9_fric(qprev + p.g * hc * dt * So, p.g * dt * n2c * a9_inv73(hc), qp, p);
    if (qn < RL(0.0) && (kind == A9_FREE || level < zc)) {
        qn = RL(0.0);                   // FREE: out only; a level under the bed only drains
    }
    return qn;
}

inline bool a9_stepping(device real* st, constant Params& p) {
    return p.mode == 0u && st[S_DT] > RL(0.0);
}

// The step (Boann 15.0.0). At a constant dt the scheme only turns a wave round; near the wave limit
// (2 g h dt^2 / dx^2 < 1) every change of dt feeds the short waves, and steps cut to land on events,
// with a dt that followed a pool's own ripples, set deep pools ringing (a 5 m one swung +-9 m). So the
// faces are always updated once over a held full step, S_FULL, whatever the events. Between its start
// and its end the state goes in a straight line: the volumes move at the step's discharges, and the
// discharges go from the old to the new in the same proportion (a9_keep).
//   - An event inside a full step stops it there, and the rest of it (S_PART) follows: at its end the
//     state is the same as without the event, so events neither feed nor damp the waves.
//   - The held step (S_HOLD) changes only when the limit falls below it or rises A9_UP times above
//     it. A change from s1 to s2 (s = wave frequency x step, below 2) can add energy, at most by
//     (1 - s2/2) / (1 - s1/2) or (1 + s2/2) / (1 + s1/2). So the step before it ends half way, which
//     takes the share s1^2 / 4 of a wave's energy out, more than that wherever |1/s1 - 1/s2| <= 1/2.
//     That is once per change, however many events split it; and behind a shock, where the limit
//     flutters by a tenth or so, A9_UP keeps the step at the low side: a change at every other step
//     there damped the front well below the scheme's own small-step answer.
//   - The rest of a full step is dropped when the limit falls below it (a9_end). A full step that ends at
//     a share w takes w (1 - w) s^2 of a wave's energy out, so this feeds nothing either.
// A held step is a whole fraction of the time to the next event where one is near enough, so a
// regular series of events splits none. The time to the event is counted down here (S_TO): as the
// host sees it (rem) it carries the rounding of how the run was cut into batches, and only tells
// when the event moved.
#define A9_SLACK RL(0.98)
#define A9_CFLMAX RL(0.7)
#define A9_RISE RL(1.05)      // a step may pass the limit by this much
#define A9_UP RL(1.2)
#define A9_EPS RL(1.0e-4)     // rounding: a rest this small, as a share of the full step, is none

// h + d, in float32 with what the rounding leaves over kept for the cell's next sum (Boann 15.0.0; left:
// inq's second grid). A step adds a few micrometres of rain to metres of water, and the flow between
// cells moves as little; at a constant step a cell rounds the same sum the same way step after step. In
// pools 5 to 40 m deep up to 41 % of the rain was lost, or made, and on 64 m or more all of a light one,
// however long it fell: less than half the spacing of float32 numbers at the depth (7.6 micrometres
// on 64 to 128 m) is no change. What is left over is at most that half, and exact (the two-sum of Knuth
// 1969), at any depth, theta or step. float64 needs none of this.
inline real a9_add(device real* left, real h, real d) {
#if defined(A9_F64)
    return h + d;
#else
    const real y = left[0] + d, sum = h + y, b = sum - h;
    left[0] = (h - (sum - b)) + (y - b);
    return sum;
#endif
}

// The mean of series s about the time c (s since the batch start), under a hat 2 w wide, for a level
// that a full step sees once (Boann 15.0.0); now: its value where no event splits that step, which is
// the same on a straight line. One reading a full step folds a swell or a gauge's noise finer than the
// step into slow waves (a 0.5 m swell of 6.2 s read 1.4 m too high in a 10 m deep channel of 90 m
// cells), and updating the edge's faces at every event instead sets a deep pool ringing. The hats of
// equal steps add up to 1, so no part of the record is lost. The knots about the batch are the host's
// (engine_acc9.LevelRows: x, v pairs, x from the batch's end).
inline real a9_hat(device const real* ser_ab, uint s, real c, real w, real now, constant Params& p) {
    const uint k = p.lrow != 0u ? (uint)(ser_ab[p.lbase + s] + RL(0.5)) : 0u;
    if (k == 0u) {
        return now;                                               // a constant
    }
    device const real* e = ser_ab + p.lbase + p.n_series + (k - 1u) * p.lrow;
    c -= p.t_end;
    real sum = RL(0.0);
    for (uint j = 0u; j + 3u < p.lrow && e[j] < c + w; j += 2u) {
        const real x0 = e[j], v0 = e[j + 1u], x1 = e[j + 2u], v1 = e[j + 3u];
        for (uint up = 0u; up < 2u; ++up) {                 // up the hat, then down it
            const real a = a9_max(x0, up == 0u ? c - w : c), b = a9_min(x1, up == 0u ? c : c + w);
            if (b > a) {                                          // Simpson: exact on a parabola
                const real m = RL(0.5) * (a + b), g = (v1 - v0) / (x1 - x0);
                const real fa = (w - fabs(a - c)) * ((v0 - now) + g * (a - x0));
                const real fm = (w - fabs(m - c)) * ((v0 - now) + g * (m - x0));
                const real fb = (w - fabs(b - c)) * ((v0 - now) + g * (b - x0));
                sum += (b - a) * (fa + RL(4.0) * fm + fb);
            }
        }
    }
    return now + sum / (RL(6.0) * w * w);
}

// the level a level edge's faces see over the full step in hand, updated once over it
inline real a9_level(device const real* ser_ab, uint s, device const real* st, constant Params& p) {
    const real now = a9_series(ser_ab, s, st[S_TMID]), w = st[S_DT] + st[S_PART];
    return st[S_PART] > RL(0.0) ? a9_hat(ser_ab, s, st[S_T] + RL(0.5) * w, w, now, p) : now;
}

// The wave speed of the water outside a level edge, for a cell (bed zc, depth hc) it is about to fill; else 0
// (Boann 17.0.2). The step knew only the water in the grid: against a dry cell it was initial_tstep long,
// the edge's discharge grows with the step, and the cell took in g H dt^2 / dx^2 times the outside depth
// H (325 m of water from a 2 m level, 2 m cells and 10 s). It counts only where H is over A9_FILL times
// the cell's depth, which no slow rise or tide on standing water comes to: the steps there stay as they
// were. The level is the higher of now's and the one a longest step on, no later than the batch's end.
#define A9_FILL RL(1.25)
inline real a9_outside(device const real* ser_ab, uint s, real zc, real hc, device const real* st,
                       constant Params& p) {
    const real t = st[S_T] + st[S_DT];
    const real H = a9_max(a9_series(ser_ab, s, t),
                          a9_series(ser_ab, s, a9_min(t + p.dt_max, p.t_end))) - zc;
    return H > p.h_dry && H > A9_FILL * hc ? sqrt(p.g * H) : RL(0.0);
}

// the longest step the wave limit allows in a state whose largest wave speed is smax
inline real a9_limit(real smax, constant Params& p) {
    return smax > RL(0.0) ? a9_min(p.dt_max, a9_min(p.alpha / A9_SLACK, A9_CFLMAX) * p.dx / smax)
                          : p.dt_max;
}

// this step's length; dt: the full step to hold, lim: the longest the wave limit allows
inline real a9_step(device real* st, real dt, real lim, real rem) {
    real to = st[S_TO], part = st[S_PART], full = st[S_FULL], left = st[S_LEFT];
    if (!(to > RL(0.0)) || fabs(rem - to) > RL(0.01) * dt) {
        to = rem;
    }
    const bool rest = part > RL(0.0);
    st[S_REST] = rest ? RL(1.0) : RL(0.0);
    if (!rest) {
        real hd = st[S_HOLD];
        if (!(hd > RL(0.0))) {
            hd = to / a9_max(ceil(to / dt - A9_EPS), RL(1.0));
            hd = hd * A9_RISE < dt ? dt : hd;
        }
        bool change = hd > lim * (RL(1.0) + RL(2.0) * A9_EPS) || dt > A9_UP * hd;
        full = a9_min(hd, A9_RISE * lim);
        left = full;
        part = change ? RL(0.5) * full : full;               // half way before a change
        st[S_FULL] = full;
        st[S_HOLD] = change ? RL(0.0) : hd;
    }
    const real step = to <= part + A9_EPS * full ? to : part;   // the event comes first, or with it
    part = part - step > A9_EPS * full ? part - step : RL(0.0);
    const bool whole = !(part > RL(0.0)) && left - step < RL(0.25) * full;
    st[S_W] = whole ? RL(1.0) : step / left;
    st[S_LEFT] = left - step;
    st[S_PART] = part;
    st[S_TO] = to - step;
    return step;
}

// the discharge a face keeps: q0 before the step, q the discharge moved, raw that before the limiter
// (0 on a dry face, which keeps none), w = S_W
inline real a9_keep(real q0, real q, real raw, real w) {
    return w < RL(1.0) && raw != RL(0.0) ? q0 + w * (q - q0) : q;
}

inline void a9_begin(device real* st, device real* inq, device const uint* s_cell,
                     device const uint* s_kind, device const uint* s_ser,
                     device const real* ser_ab, device real* sdh, constant Params& p) {
    st[S_DT] = RL(0.0);
    if (st[S_DONE] != RL(0.0)) {
        return;                       // S_LAST keeps saying whether the batch landed on t_end
    }
    st[S_LAST] = RL(0.0);
    real t = st[S_T];
    real rem = p.t_end - t;
    if (t >= p.t_soft || rem <= RL(0.0)) {
        st[S_DONE] = RL(1.0);
        return;
    }
    real dt = p.dt_max;
    real smax = st[S_SMAX];
    if (smax > RL(0.0)) {                             // [B10]
        dt = a9_min(dt, a9_min(p.alpha, A9_SLACK * A9_CFLMAX) * p.dx / smax);
    }
    dt = a9_step(st, dt, a9_limit(smax, p), rem);
    if (st[S_TO] <= RL(0.0)) {
        st[S_LAST] = RL(1.0);
    }
    st[S_DT] = dt;
    real tm = t + RL(0.5) * dt;
    st[S_TMID] = tm;
    // this step's positive point inflow per cell: water the cell may pass on in this step
    // (spec: positivity limiter, available water)
    real qsrc = RL(0.0);
    for (uint s = 0u; s < p.n_src; ++s) {
        if (s_kind[s] != A9_QVAR) {
            continue;
        }
        real q = a9_series(ser_ab, s_ser[s], tm) * p.dx;          // m3/s
        qsrc += q;
        if (q > RL(0.0)) {
            inq[s_cell[s]] += q * dt;
        }
    }
    st[S_QSRC] = qsrc;
    // the level each point level has at the end of the full step: at its middle, or where events split it
    // the mean about that
    for (uint s = 0u; s < p.n_src; ++s) {
        if (s_kind[s] == A9_PLEVEL) {
            const real still = st[S_PART], w = (st[S_FULL] - st[S_LEFT]) + still;
            const real now = a9_series(ser_ab, s_ser[s], tm);
            sdh[p.n_src + s] = st[S_REST] != RL(0.0) || still > RL(0.0)
                    ? a9_hat(ser_ab, s_ser[s], (t + dt + still) - RL(0.5) * w, w, now, p) : now;
        }
    }
    real rd = RL(0.0);
    if (p.rain != 0u) {
        rd = a9_max(a9_series(ser_ab, p.rain - 1u, tm), RL(0.0)) * dt;
    }
    st[S_RDEPTH] = rd;
}

#if defined(A9_F64) && !defined(A9_ROWS)
// The GPU in double precision (Boann 16.1.0) books each total in two words, so the mass balance closes as
// far as the water does: whole units in word w, and what is left over in word w + U_REST, in units of
// 1 / A9_FIXN of one (1e-7 m3/s, 1e-9 m3; room for 4 million cells in a step).
#define U_REST 4
#define A9_FIXN 1024.0
inline void a9_book(device uint* ust, uint w, real q, real unit) {
    const real u = a9_min(q / unit, A9_FIXMAX);
    const uint k = uint(u);
    atomic_fetch_add_explicit((device atomic_uint*)&ust[w], k, memory_order_relaxed);
    atomic_fetch_add_explicit((device atomic_uint*)&ust[w + U_REST], uint((u - k) * A9_FIXN + 0.5),
                              memory_order_relaxed);
}

inline real a9_booked(device uint* ust, uint w, real unit) {
    const real v = (ust[w] + ust[w + U_REST] / A9_FIXN) * unit;
    ust[w + U_REST] = 0u;
    return v;
}
#endif

inline void a9_end(device real* st, device uint* ust, device real* rows, device const uint* s_kind,
                   device const real* sdh, constant Params& p) {
    real ein = RL(0.0), eout = RL(0.0), clip = RL(0.0), smax = RL(0.0);
#if defined(A9_ROWS)
    for (uint y = 0u; y <= p.wr; ++y) {
        device real* rw = rows + y * A9_RW;
        ein += rw[R_EIN];
        eout += rw[R_EOUT];
        clip += rw[R_CLIP];
        smax = a9_max(smax, rw[R_SMAX]);
        rw[R_EIN] = RL(0.0);
        rw[R_EOUT] = RL(0.0);
        rw[R_CLIP] = RL(0.0);
        rw[R_SMAX] = RL(0.0);
    }
#else
#if defined(A9_F64)
    ein = a9_booked(ust, U_EIN, A9_FIXQ);
    eout = a9_booked(ust, U_EOUT, A9_FIXQ);
    clip = a9_booked(ust, U_CLIP, A9_FIXV);
#else
    ein = (real)(ust[U_EIN]) * A9_FIXQ;
    eout = (real)(ust[U_EOUT]) * A9_FIXQ;
    clip = (real)(ust[U_CLIP]) * A9_FIXV;
#endif
    smax = as_type<float>(ust[U_SMAX]);
    ust[U_EIN] = 0u;
    ust[U_EOUT] = 0u;
    ust[U_CLIP] = 0u;
    ust[U_SMAX] = 0u;
#endif
    if (p.mode == 1u || p.mode == 3u) {  // the t = 0 sample; mode 3: the level edges' share alone
        st[S_SMAX] = p.mode == 3u ? a9_max(st[S_SMAX], smax) : smax;
        return;
    }
    real dt = st[S_DT];
    if (dt <= RL(0.0)) {
        return;                          // no step since the last end
    }
    real vsrc = RL(0.0), vlvl = RL(0.0), vdrn = RL(0.0);
    for (uint s = 0u; s < p.n_src; ++s) {
        if (s_kind[s] == A9_QVAR) {
            vsrc += sdh[s];
        }
    }
    for (uint s = 0u; s < p.n_src; ++s) {
        if (s_kind[s] == A9_PLEVEL) {
            if (sdh[s] < RL(0.0)) {
                vdrn -= sdh[s];          // drained at the point: water out, not less water in
            } else {
                vlvl += sdh[s];
            }
        }
    }
    st[S_VIN] += vsrc;
    st[S_VIN] += vlvl;
    if (p.n_culv != 0u) {
        // a culvert takes from one patch what it gives the other; what is left over is the
        // rounding of the clamp, booked so the mass check stays exact
        real vc = RL(0.0);
        for (uint s = 0u; s < p.n_src; ++s) {
            if (s_kind[s] == A9_CULV) {
                vc += sdh[s];
            }
        }
        st[S_VIN] += vc;
    }
    st[S_SMAX] = smax;
    if (st[S_PART] > A9_RISE * a9_limit(smax, p)) {
        st[S_PART] = RL(0.0);            // the limit fell below the rest: the full step ends here
    }
    if (!(st[S_PART] > RL(0.0))) {
        ust[U_NSTEP] = ust[U_NSTEP] + 1u;   // whole full steps
    }
    st[S_T] = st[S_T] + dt;
    st[S_STEPS] = st[S_STEPS] + RL(1.0);
    st[S_MINDT] = st[S_STEPS] > RL(1.0) ? a9_min(st[S_MINDT], dt) : dt;
    st[S_LASTDT] = dt;
    st[S_VIN] += ein * dt;
    st[S_VOUT] += eout * dt;
    st[S_VOUT] += vdrn;
    st[S_CLIP] += clip;
    st[S_RAIN] += st[S_RDEPTH];
    st[S_QIN] = st[S_QSRC] + ein + vlvl / dt;
    st[S_QOUT] = eout + vdrn / dt;
    if (st[S_LAST] != RL(0.0)) {
        st[S_DONE] = RL(1.0);
    }
    st[S_DT] = RL(0.0);                  // ended: a second end (mode 2 after a batch) does nothing
}

inline real a9_speed(real q, real hf, constant Params& p) {
    return hf > p.h_vel ? fabs(q) / hf : RL(0.0);
}

// The speed of a face as the maps show it (Boann 17.0.7). ACC carries a discharge, not a speed: where the
// water over a face falls away within a few steps the discharge follows late, and q / hf read
// hundreds of m/s for a moment in water a hand deep. No more is shown than A9_FR_SHOWN times the
// wave speed, or, where the surface falls down the flow on both sides of the cell (S: the smaller of
// the two slopes, as down a steep smooth chute; 0 at the grid's edge, where the surface draws down) and drives steady flow faster than that over the
// face's roughness, that Manning speed. The flow and the time step keep q / hf.
#define A9_FR_SHOWN RL(2.0)
inline real a9_shown(real v, real hf, real S, real nf2, constant Params& p) {
    const real w2 = A9_FR_SHOWN * A9_FR_SHOWN * p.g * hf;
    if (v * v <= w2 || nf2 <= RL(0.0)) {
        return v;                        // without friction nothing bounds the speed
    }
    const real m2 = a9_max(S, RL(0.0)) / (nf2 * a9_inv73(hf) * hf);      // S hf^(4/3) / n^2
    return a9_min(v, sqrt(a9_max(w2, m2)));
}

// -- culverts (Boann culvert design, 2026-12-05) ------------------------------------------------
//
// A culvert links an inlet patch of cells to an outlet patch. Each step k_head reads the
// mean water level (over wet cells) at each end, on the patch itself or on a layer of cells a
// set distance beyond it (culvert_sense), looks Q up in the culvert's rating table
// (HDS-5 inlet / outlet control, solved by culvert.py at load), limits it, and plans the volume
// each patch cell gives or gets this step in sdh; the limiter (k_scale) sees the draw as water
// the cell must keep, and k_update applies the plan. Limits, in order:
//   - the table: no flow against the head (Q has the sign of eta_in - eta_out);
//   - equalisation (when m > 0): Q dt at most m times what would level the two patches in one
//     step, the patches alone (m = 1) being far smaller than the pools they sit in;
//   - relaxation: Q moves toward the table value over tau seconds (0: at once), the water in
//     the barrel slowing down or turning round no faster than that even when a passing wave
//     flips the head for a moment (a hard stop there sets the pools ringing);
//   - draw: Q dt at most kcap times the water the giving patch holds, and the draws of all the
//     links on one cell together at most the water it has (a9_share; kcap < 0 marks such links):
//     what it holds and what other links bring it here, which is all the limiter may count on, and
//     once the faces are settled what they bring it too (k_draw).
// The giving patch's cells give in proportion to their water, the other patch's cells get equal
// shares. Block of BLK reals per culvert at ser_ab[2 n_series]: inv_up, inv_dn, hwmax, dhmax
// forward, dhmax reverse, nh, nt, forward table offset, reverse table offset, first inlet
// source, inlet count, first outlet source, outlet count, first state word, tau, kcap, equalisation factor m (0: off), first inlet level
// source, inlet level count, first outlet level source, outlet level count. Tables:
// Q at hw = hwmax (i / (nh-1))^2, dh = dhmax (j / (nt-1))^2, Q^2 interpolated.
#define A9_CBLK 24u

inline real a9_ctab(device const real* tb, real hw, real dh, real hwmax, real dhmax, uint nh,
                    uint nt) {
    if (hw <= RL(0.0) || dh <= RL(0.0)) {
        return RL(0.0);
    }
    real scale = RL(1.0);
    if (hw > hwmax) {
        scale = sqrt(hw / hwmax);       // above the table: flow grows as sqrt(head)
        hw = hwmax;
    }
    dh = a9_min(dh, dhmax);
    real sh = sqrt(hw / hwmax) * (real)(nh - 1u);
    uint i = (uint)sh;
    i = i > nh - 2u ? nh - 2u : i;
    real fh = sh - (real)i;
    real sd = sqrt(dh / dhmax) * (real)(nt - 1u);
    uint j = (uint)sd;
    j = j > nt - 2u ? nt - 2u : j;
    real fd = sd - (real)j;
    real q00 = tb[i * nt + j], q01 = tb[i * nt + j + 1u];
    real q10 = tb[(i + 1u) * nt + j], q11 = tb[(i + 1u) * nt + j + 1u];
    real q2 = (RL(1.0) - fh) * ((RL(1.0) - fd) * q00 * q00 + fd * q01 * q01) +
              fh * ((RL(1.0) - fd) * q10 * q10 + fd * q11 * q11);
    return scale * sqrt(a9_max(q2, RL(0.0)));
}

inline real a9_patch_eta(device const real* z, device const real* h, device const uint* s_cell,
                         uint s0, uint n, real h_dry) {
    real es = RL(0.0), ws = RL(0.0), zmin = RL(0.0);
    for (uint s = s0; s < s0 + n; ++s) {
        const uint C = s_cell[s];
        const real hh = h[C];
        zmin = s == s0 ? z[C] : a9_min(zmin, z[C]);
        if (hh > h_dry) {
            es += hh + z[C];
            ws += RL(1.0);
        }
    }
    return ws > RL(0.0) ? es / ws : zmin;
}

inline real a9_patch_water(device const real* h, device const uint* s_cell, uint s0, uint n,
                           real a) {
    real w = RL(0.0);
    for (uint s = s0; s < s0 + n; ++s) {
        w += a9_max(h[s_cell[s]], RL(0.0)) * a;
    }
    return w;
}

// where a link that shares a cell keeps what it asks for (culvert.share_table; a9_share)
inline uint a9_share_off(device const real* blk, constant Params& p) {
    return (uint)(blk[p.n_culv * A9_CBLK + 1u] + RL(0.5));
}

// a pump on the culvert link (Boann 13.4.0; structure.py): eqcap < 0 marks it, hd[2] / hd[3] are
// its on / off intake levels, its table (nt lifts, then nt flows) the pump curve. It starts when
// the intake level reaches on and stops when it falls to off (state word 6); Q from the curve at
// the static lift (outlet level - intake level), the first flow below the first lift and the
// last past the last; then the link's relaxation and draw cap as for a culvert.
inline real a9_pump(device const real* tb, uint nt, real e_in, real e_out, real on, real off,
                    device real* stw) {
    real run = stw[6];
    if (run == RL(0.0) && e_in >= on) {
        run = RL(1.0);
    } else if (run != RL(0.0) && e_in <= off) {
        run = RL(0.0);
    }
    stw[6] = run;
    if (run == RL(0.0)) {
        return RL(0.0);
    }
    const real lift = e_out - e_in;
    if (lift <= tb[0]) {
        return tb[nt];
    }
    for (uint j = 1u; j < nt; ++j) {
        if (lift <= tb[j]) {
            const real f = (lift - tb[j - 1u]) / (tb[j] - tb[j - 1u]);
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
// the links (m3 this step), which the kernels write before they call a9_share, and one more to
// keep a value in.
#define A9_CPASS 8u       // the most passes of a9_share

inline bool a9_shared(device const real* blk, constant Params& p) {
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * A9_CBLK + 15u] < RL(0.0)) {
            return true;
        }
    }
    return false;
}

// a marked link's plan, kept as what it asks for
inline void a9_share_ask(device real* cw, device const real* blk, uint k, constant Params& p) {
    device const real* hd = blk + k * A9_CBLK;
    const uint off = (uint)(blk[p.n_culv * A9_CBLK + 1u] + RL(0.5)),
               s_st = (uint)(hd[13] + RL(0.5));
    for (uint w = 9u; w < 12u; w += 2u) {
        const uint s0 = (uint)(hd[w] + RL(0.5)), n = (uint)(hd[w + 1u] + RL(0.5));
        for (uint s = s0; s < s0 + n; ++s) {
            cw[s + off] = cw[s];
        }
    }
    cw[s_st + off] = cw[s_st];
    cw[s_st + off + 1u] = RL(0.0);
}

// whether the last a9_share cut a link
inline bool a9_share_was_cut(device const real* cw, device const real* blk, constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * A9_CBLK + 1u] + RL(0.5));
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const real* hd = blk + k * A9_CBLK;
        if (hd[15] < RL(0.0) && cw[(uint)(hd[13] + RL(0.5)) + off + 1u] != RL(0.0)) {
            return true;
        }
    }
    return false;
}

// whether the plans in cw ask shared cell i for more than it has
inline bool a9_share_lacks(device const real* cw, device const real* sh, uint i) {
    const uint e1 = (uint)(sh[6u + i] + RL(0.5));
    real ask = RL(0.0), got = RL(0.0);
    for (uint e = (uint)(sh[5u + i] + RL(0.5)); e < e1; e += 2u) {
        if (sh[e + 1u] > RL(0.5)) {                       // not a point source
            const real v = cw[(uint)(sh[e] + RL(0.5))];
            ask -= v < RL(0.0) ? v : RL(0.0);
            got += v > RL(0.0) ? v : RL(0.0);
        }
    }
    return ask > a9_max(cw[(uint)(sh[3] + RL(0.5)) + i] + got, RL(0.0));
}

inline bool a9_share_short(device const real* cw, device const real* sh) {
    const uint nc = (uint)(sh[0] + RL(0.5));
    for (uint i = 0u; i < nc; ++i) {
        if (a9_share_lacks(cw, sh, i)) {
            return true;
        }
    }
    return false;
}

// Holds the marked links' draws to what the shared cells have. unit: the step, a link's volume
// over its Q. What a cell gets from other links counts as its own once they are sure to deliver
// it: the draws are built up from none, each pass counting what the pass before it moved, so no
// cell gives water it has not, whichever pass is the last.
inline void a9_share(device real* cw, device const real* blk, real unit, constant Params& p) {
    device const real* sh = blk + p.n_culv * A9_CBLK;
    const uint nc = (uint)(sh[0] + RL(0.5)), off = (uint)(sh[1] + RL(0.5)),
               room = (uint)(sh[3] + RL(0.5));
    for (uint k = 0u; k < p.n_culv; ++k) {       // the plans as asked for, if they were cut
        device const real* hd = blk + k * A9_CBLK;
        const uint s_st = (uint)(hd[13] + RL(0.5));
        if (hd[15] >= RL(0.0) || cw[s_st + off + 1u] == RL(0.0)) {
            continue;
        }
        for (uint w = 9u; w < 12u; w += 2u) {
            const uint s0 = (uint)(hd[w] + RL(0.5)), n = (uint)(hd[w + 1u] + RL(0.5));
            for (uint s = s0; s < s0 + n; ++s) {
                cw[s] = cw[s + off];
            }
        }
        cw[s_st] = cw[s_st + off];
        cw[s_st + off + 1u] = RL(0.0);
    }
    if (!a9_share_short(cw, sh)) {
        return;
    }
    bool more = true;
    for (uint pass = 0u; pass <= A9_CPASS && more; ++pass) {
        for (uint k = 0u; k < p.n_culv && pass != 0u; ++k) {
            if (blk[k * A9_CBLK + 15u] < RL(0.0)) {
                cw[(uint)(blk[k * A9_CBLK + 13u] + RL(0.5)) + off + 1u] = RL(0.0);
            }
        }
        // the cells: pass 0 leaves them out, so that nothing is delivered yet
        for (uint i = 0u; i < nc && pass != 0u; ++i) {
            const uint e0 = (uint)(sh[5u + i] + RL(0.5)), e1 = (uint)(sh[6u + i] + RL(0.5));
            real ask = RL(0.0), got = RL(0.0), f = RL(1.0);
            for (uint turn = 0u; turn < 2u; ++turn) {      // adds up, then sets
                for (uint e = e0; e < e1; e += 2u) {
                    const uint s = (uint)(sh[e] + RL(0.5)), l = (uint)(sh[e + 1u] + RL(0.5));
                    if (l == 0u) {
                        continue;                          // a point source
                    }
                    device const real* hd = blk + (l - 1u) * A9_CBLK;
                    const uint s_st = (uint)(hd[13] + RL(0.5));
                    const real q = hd[15] < RL(0.0) ? cw[s_st + off] : RL(0.0);
                    if (q == RL(0.0) || (s < (uint)(hd[11] + RL(0.5))) != (q > RL(0.0))) {
                        got += turn == 0u ? cw[s] : RL(0.0);
                    } else if (turn == 0u) {
                        ask -= cw[s + off];
                    } else if (f < RL(1.0)) {
                        cw[s] = cw[s + off] * f;
                        cw[s_st + off + 1u] = RL(1.0);
                    } else {
                        cw[s] = cw[s + off];
                    }
                }
                if (turn == 0u) {
                    const real has = a9_max(cw[room + i] + got, RL(0.0));
                    f = ask > has ? has / ask : RL(1.0);
                }
            }
        }
        // the links: what each one draws in all is what it delivers
        more = pass == 0u;
        for (uint k = 0u; k < p.n_culv; ++k) {
            device const real* hd = blk + k * A9_CBLK;
            const uint s_st = (uint)(hd[13] + RL(0.5));
            if (hd[15] >= RL(0.0) || cw[s_st + off] == RL(0.0)) {
                continue;
            }
            const bool fw = cw[s_st + off] > RL(0.0);
            const uint g0 = (uint)(hd[fw ? 9 : 11] + RL(0.5)),
                       gn = (uint)(hd[fw ? 10 : 12] + RL(0.5));
            const uint r0 = (uint)(hd[fw ? 11 : 9] + RL(0.5)),
                       rn = (uint)(hd[fw ? 12 : 10] + RL(0.5));
            real give = pass == 0u ? RL(0.0) : cw[r0 + off];
            cw[s_st] = cw[s_st + off];
            if (cw[s_st + off + 1u] != RL(0.0)) {
                real v = RL(0.0);
                for (uint s = g0; s < g0 + gn; ++s) {
                    v -= cw[s];
                }
                cw[s_st] = (fw ? v : RL(0.0) - v) / unit;
                give = v / (real)rn;
            }
            more = more || give > cw[r0];
            for (uint s = r0; s < r0 + rn; ++s) {
                cw[s] = give;
            }
        }
    }
}

// what marked link k moved this step of dt, and what it asked for, once it is settled
inline void a9_share_book(device real* cw, device const real* blk, uint k, real dt,
                          constant Params& p) {
    const uint off = (uint)(blk[p.n_culv * A9_CBLK + 1u] + RL(0.5));
    const uint s_st = (uint)(blk[k * A9_CBLK + 13u] + RL(0.5));
    const real q = fabs(cw[s_st]), ask = fabs(cw[s_st + off]);
    cw[s_st + 3u] = a9_max(cw[s_st + 3u], q);
    if (ask > RL(0.0)) {
        cw[s_st + off + 2u] += ask * dt;
        cw[s_st + off + 3u] += (ask - q) * dt;
    }
}

inline void a9_culverts(device const real* z, device const real* h, device real* inq,
                        device const uint* s_cell, device const real* ser_ab, device real* sdh,
                        device real* st, constant Params& p) {
    const real dt = st[S_DT];
    if (dt <= RL(0.0)) {
        return;
    }
    const real a = p.dx * p.dx;
    device const real* blk = ser_ab + 2u * p.n_series;
    const bool shared = a9_shared(blk, p);     // links that share a cell: plan all, then book
    for (uint k = 0u; k < p.n_culv; ++k) {
        device const real* hd = blk + k * A9_CBLK;
        const real kcap = fabs(hd[15]);
        const uint nh = (uint)(hd[5] + RL(0.5)), nt = (uint)(hd[6] + RL(0.5));
        const uint s_in = (uint)(hd[9] + RL(0.5)), n_in = (uint)(hd[10] + RL(0.5));
        const uint s_out = (uint)(hd[11] + RL(0.5)), n_out = (uint)(hd[12] + RL(0.5));
        const uint s_st = (uint)(hd[13] + RL(0.5));
        const uint l_in = (uint)(hd[17] + RL(0.5)), m_in = (uint)(hd[18] + RL(0.5));
        const uint l_out = (uint)(hd[19] + RL(0.5)), m_out = (uint)(hd[20] + RL(0.5));
        const real e_in = a9_patch_eta(z, h, s_cell, l_in, m_in, p.h_dry);
        const real e_out = a9_patch_eta(z, h, s_cell, l_out, m_out, p.h_dry);
        const real w_in = a9_patch_water(h, s_cell, s_in, n_in, a);
        const real w_out = a9_patch_water(h, s_cell, s_out, n_out, a);
        const real de = e_in - e_out;
        // blockage scenario (10.12.0): sticky once the inlet headwater reaches the trigger
        if (sdh[s_st + 6u] == RL(0.0) && e_in - hd[0] >= hd[23]) {
            sdh[s_st + 6u] = RL(1.0);
        }
        const bool bl = sdh[s_st + 6u] != RL(0.0);
        real q = RL(0.0);
        if (hd[16] < RL(0.0)) {
            q = a9_pump(blk + (uint)(hd[7] + RL(0.5)), nt, e_in, e_out, hd[2], hd[3], sdh + s_st);
        } else if (de > RL(0.0)) {
            q = a9_ctab(blk + (uint)(hd[bl ? 21 : 7] + RL(0.5)), e_in - hd[0], de, hd[2], hd[3],
                        nh, nt);
        } else if (de < RL(0.0)) {
            q = -a9_ctab(blk + (uint)(hd[bl ? 22 : 8] + RL(0.5)), e_out - hd[1], -de, hd[2], hd[4],
                         nh, nt);
        }
        const real ain = (real)n_in * a, aout = (real)n_out * a;
        const real m = hd[16];
        const real qeq = m > RL(0.0) ? m * fabs(de) * (ain * aout / (ain + aout)) / dt
                                     : RL(3.0e38);
        if (fabs(q) > qeq) {
            q = q > RL(0.0) ? qeq : -qeq;
        }
        const real tau = hd[14];
        if (tau > RL(0.0)) {
            const real qp = hd[15] < RL(0.0) ? sdh[s_st + a9_share_off(blk, p)] : sdh[s_st];
            q = qp + (q - qp) * a9_min(RL(1.0), dt / tau);
            if (fabs(q) > qeq) {
                q = q > RL(0.0) ? qeq : -qeq;
            }
        }
        const real wsrc = q > RL(0.0) ? w_in : w_out;
        if (fabs(q) * dt > kcap * wsrc) {
            q = (q > RL(0.0) ? RL(1.0) : RL(-1.0)) * kcap * wsrc / dt;
        }
        sdh[s_st] = q;
        sdh[s_st + 1u] = e_in;
        sdh[s_st + 2u] = e_out;
        if (hd[15] >= RL(0.0)) {         // else a9_share_book, once the draw is settled
            sdh[s_st + 3u] = a9_max(sdh[s_st + 3u], fabs(q));
        }
        sdh[s_st + 4u] = a9_max(sdh[s_st + 4u], e_in);
        sdh[s_st + 5u] = a9_max(sdh[s_st + 5u], e_out);
        const real v = fabs(q) * dt;
        const uint g0 = q > RL(0.0) ? s_in : s_out, gn = q > RL(0.0) ? n_in : n_out;
        const uint r0 = q > RL(0.0) ? s_out : s_in, rn = q > RL(0.0) ? n_out : n_in;
        const real hsum = wsrc / a;
        for (uint s = g0; s < g0 + gn; ++s) {
            const uint C = s_cell[s];
            const real d = (v > RL(0.0) && hsum > RL(0.0)) ? v * (a9_max(h[C], RL(0.0)) / hsum)
                                                             : RL(0.0);
            sdh[s] = -d;
            if (!shared) {
                inq[C] -= d;             // the limiter keeps this water in the cell
            }
        }
        const real give = v / (real)rn;
        for (uint s = r0; s < r0 + rn; ++s) {
            sdh[s] = give;
            if (!shared) {
                inq[s_cell[s]] += give;  // and lets the cell pass on what it gets
            }
        }
        if (hd[15] < RL(0.0)) {
            a9_share_ask(sdh, blk, k, p);
        }
    }
    if (shared) {
        device const real* sh = blk + p.n_culv * A9_CBLK;
        const uint nc = (uint)(sh[0] + RL(0.5)), room = (uint)(sh[3] + RL(0.5));
        for (uint i = 0u; i < nc; ++i) {         // the water in the cell of the first entry on it
            const uint C = s_cell[(uint)(sh[(uint)(sh[5u + i] + RL(0.5))] + RL(0.5))];
            sdh[room + i] = a9_max(h[C], RL(0.0)) * a;
        }
        a9_share(sdh, blk, dt, p);
        for (uint k = 0u; k < p.n_culv; ++k) {           // as above: giving, then receiving
            device const real* hd = blk + k * A9_CBLK;
            const bool fw = sdh[(uint)(hd[13] + RL(0.5))] > RL(0.0);
            for (uint e = 0u; e < 2u; ++e) {
                const uint w = fw == (e == 0u) ? 9u : 11u;
                const uint s0 = (uint)(hd[w] + RL(0.5)), n = (uint)(hd[w + 1u] + RL(0.5));
                for (uint s = s0; s < s0 + n; ++s) {
                    inq[s_cell[s]] += sdh[s];
                }
            }
        }
    }
}

// The water a shared cell has once the faces are settled (net: what they bring it this step, m3):
// what it holds, its point sources, taken in deck order as the update takes them, and the rain, rd
// deep. In float32 less the rounding of the sum. e0, e1: the cell's entries in the table.
inline real a9_room(device const real* h, device const uint* s_cell, device const uint* s_kind,
                    device const uint* s_ser, device const real* ser_ab, device const real* sh,
                    uint e0, uint e1, real net, real rd, real tm, real dt, constant Params& p) {
    const real a = p.dx * p.dx, held = h[s_cell[(uint)(sh[e0] + RL(0.5))]] * a;
    real w = held + net;
    for (uint e = e0; e < e1; e += 2u) {
        const uint s = (uint)(sh[e] + RL(0.5));
        if (sh[e + 1u] < RL(0.5) && s_kind[s] == A9_QVAR) {
            w += a9_max(a9_series(ser_ab, s_ser[s], tm) * p.dx * dt, -a9_max(w, RL(0.0)));
        }
    }
    w += rd * a;
#if !defined(A9_F64)
    w -= RL(3.0e-7) * (held + fabs(net));
#endif
    return w;
}

// -- the quadtree's own -------------------------------------------------------------------------

inline uint aq_index(uint2 g, constant Params& p) { return g.y * p.gw + g.x; }

// mean discharge per unit width over side sd of cell i: its faces weighted by length / side
inline real aq_side(device const real* q, device const real* flen, device const real* sz,
                    device const uint* coff, device const uint* cface, uint i, uint sd) {
    const uint a = coff[4u * i + sd], b = coff[4u * i + sd + 1u];
    const real s = sz[i];
    uint f = cface[a];
    real m = q[f] * (flen[f] / s);
    for (uint k = a + 1u; k < b; ++k) {
        f = cface[k];
        m += q[f] * (flen[f] / s);
    }
    return m;
}

// the same for the outflow only: sg q > 0 leaves the cell through this side
inline real aq_side_out(device const real* q, device const real* flen, device const real* sz,
                        device const uint* coff, device const uint* cface, uint i, uint sd,
                        real sg) {
    const uint a = coff[4u * i + sd], b = coff[4u * i + sd + 1u];
    const real s = sz[i];
    uint f = cface[a];
    real m = a9_max(sg * q[f], RL(0.0)) * (flen[f] / s);
    for (uint k = a + 1u; k < b; ++k) {
        f = cface[k];
        m += a9_max(sg * q[f], RL(0.0)) * (flen[f] / s);
    }
    return m;
}

// fastest face speed over side sd of cell i (a9_speed of each face, with the uniform k_obs's
// face depth: the higher level over the higher bed; an edge face: the cell's own depth; a wall: 0)
inline real aq_side_speed(device const real* z, device const real* h, device const real* qf,
                          device const uint* fcn, device const uint* finfo,
                          device const uint* coff, device const uint* cface, uint i, uint sd,
                          constant Params& p) {
    const uint a = coff[4u * i + sd], b = coff[4u * i + sd + 1u];
    const real hc = h[i], zc = z[i], etac = zc + hc;
    real u = RL(0.0);
    for (uint k = a; k < b; ++k) {
        const uint f = cface[k];
        const uint kind = (finfo[f] >> 1) & 7u;
        real sp = RL(0.0);
        if (kind == AQ_IN) {
            const uint o = fcn[4u * f] == i ? fcn[4u * f + 1u] : fcn[4u * f];
            const real hf = a9_max(z[o] + h[o], etac) - a9_max(z[o], zc);
            sp = a9_speed(qf[f], hf, p);
        } else if (kind == AQ_EDGE_L || kind == AQ_EDGE_R) {
            sp = a9_speed(qf[f], hc, p);
        }
        u = k == a ? sp : a9_max(u, sp);
    }
    return u;
}

// how far the surface falls from cell i to its neighbours on side sd, per metre between the centres:
// the mean over the side's faces; 0 past an edge or a wall
inline real aq_fall(device const real* z, device const real* h, device const real* sz,
                    device const uint* fcn, device const uint* finfo, device const uint* coff,
                    device const uint* cface, uint i, uint sd, constant Params& p) {
    const real etac = z[i] + h[i];
    real s = RL(0.0), m = RL(0.0);
    for (uint k = coff[4u * i + sd]; k < coff[4u * i + sd + 1u]; ++k) {
        const uint f = cface[k];
        if (((finfo[f] >> 1) & 7u) == AQ_IN) {
            const uint o = fcn[4u * f] == i ? fcn[4u * f + 1u] : fcn[4u * f];
            s += (etac - (z[o] + h[o])) / (RL(0.5) * (sz[i] + sz[o]) * p.dx);
            m += RL(1.0);
        }
    }
    return m > RL(0.0) ? s / m : RL(0.0);
}

// fastest face speed over side sd as the maps show it (a9_shown): as aq_side_speed, with the smaller
// slope of the surface over the cell toward side sd (to) or away from it (fro)
inline real aq_side_shown(device const real* z, device const real* h, device const real* nm,
                          device const real* qf, device const uint* fcn,
                          device const uint* finfo, device const uint* coff,
                          device const uint* cface, uint i, uint sd, real to, real fro,
                          constant Params& p) {
    const real hc = h[i], zc = z[i], etac = zc + hc;
    const bool up = sd == AQ_E || sd == AQ_S;            // the side a positive discharge runs to
    real u = RL(0.0);
    for (uint k = coff[4u * i + sd]; k < coff[4u * i + sd + 1u]; ++k) {
        const uint f = cface[k];
        const uint kind = (finfo[f] >> 1) & 7u;
        real hf = hc, n = nm[i];
        if (kind == AQ_IN) {
            const uint o = fcn[4u * f] == i ? fcn[4u * f + 1u] : fcn[4u * f];
            hf = a9_max(z[o] + h[o], etac) - a9_max(z[o], zc);
            n = RL(0.5) * (nm[o] + nm[i]);
        } else if (kind != AQ_EDGE_L && kind != AQ_EDGE_R) {
            continue;
        }
        const real S = (qf[f] > RL(0.0)) == up ? to : fro;
        u = a9_max(u, a9_shown(a9_speed(qf[f], hf, p), hf, S, n * n, p));
    }
    return u;
}

// the dry-tile skip (Boann 13.7.0): whether a cell's tile runs this chunk. A tile off holds no
// water and none can reach it before the host redraws the tiles (engine_accq.Engine.redraw), so
// its cells and the faces between two of them would change nothing (two dry cells carry no flow).
inline bool aq_on(device const uint* tsk, uint c, constant Params& p) {
    return c != AQ_NONE && tsk[tsk[2u * p.nt + c]] != 0u;
}

inline bool aq_face_on(device const uint* fcn, device const uint* tsk, uint f,
                       constant Params& p) {
    return p.skip == 0u || aq_on(tsk, fcn[4u * f], p) || aq_on(tsk, fcn[4u * f + 1u], p);
}

kernel void k_head(AQ_ARGS) {
    if (gid.x != 0u || gid.y != 0u) {
        return;
    }
    a9_end(st, ust, rows, s_kind, sdh, p);
    if (p.mode == 0u) {
        a9_begin(st, inq, s_cell, s_kind, s_ser, ser_ab, sdh, p);
        if (p.n_culv != 0u) {
            // culvert patches and level cells are fine leaves (engine_accq.mesh_levels), so
            // the uniform ACC's culvert step reads and plans them unchanged
            a9_culverts(z, h, inq, s_cell, ser_ab, sdh, st, p);
        }
    }
}

kernel void k_faces(AQ_ARGS) {
    if (!a9_stepping(st, p) || st[S_REST] != RL(0.0)) {
        return;                          // a rest: the faces keep the full step's discharges
    }
    const uint f = aq_index(gid, p);
    if (f >= p.nf || !aq_face_on(fcn, tsk, f, p)) {
        return;
    }
    const uint info = finfo[f];
    const uint axis = info & 1u, kind = (info >> 1) & 7u;
    // the transverse sides (N, S of an x face; W, E of a y face)
    const uint ta = axis == 0u ? AQ_N : AQ_W, tb = axis == 0u ? AQ_S : AQ_E;
    const real dt = st[S_FULL];
    real qn = RL(0.0);
    if (kind == AQ_IN) {
        const uint L = fcn[4u * f], R = fcn[4u * f + 1u];
        const real qp = (((aq_side(qf, flen, sz, coff, cface, L, ta) +
                           aq_side(qf, flen, sz, coff, cface, L, tb)) +
                          aq_side(qf, flen, sz, coff, cface, R, ta)) +
                         aq_side(qf, flen, sz, coff, cface, R, tb)) * RL(0.25);
        const real qa = aq_side(qf, flen, sz, coff, cface, L, axis == 0u ? AQ_W : AQ_N);
        const real qb = aq_side(qf, flen, sz, coff, cface, R, axis == 0u ? AQ_E : AQ_S);
        const real nf = RL(0.5) * (nm[L] + nm[R]);
        const real zb = a9_max(z[L], z[R]);
        const real zf = a9_max(zb, fzc[f]);
        const real dxf = RL(0.5) * (sz[L] + sz[R]) * p.dx;
        // a bridge face (Boann 12.4.0): its two cells are fine leaves (dxf = p.dx), so it is the
        // uniform ACC's bridge update word for word; the face key is this face's index
        const uint be = (ok[L] & (axis == 0u ? A9_OK_BX : A9_OK_BY)) != 0
                            ? a9_bface(ser_ab, f, axis, p) : A9_NOFACE;
        if (be != A9_NOFACE) {
            qn = a9_bridge(ser_ab, be, z[L] + h[L], z[R] + h[R], z[L], z[R], zf, qf[f], qa, qb,
                           qp, nf * nf, dt, p);
        } else {
            qn = a9q_face(z[L] + h[L], z[R] + h[R], zf, qf[f], qa, qb, qp, nf * nf, dt, dxf, p);
        }
        if (zf > zb) {
            qn = a9_crest_cap(qn, z[L] + h[L], z[R] + h[R], zf, RL(0.0));   // no per-line C here
        }
    } else if (kind == AQ_EDGE_L || kind == AQ_EDGE_R) {
        const bool lo = kind == AQ_EDGE_R;        // the edge is west / north of its cell
        const uint C = lo ? fcn[4u * f + 1u] : fcn[4u * f];
        const uint I = lo ? fcn[4u * f + 3u] : fcn[4u * f + 2u];
        const uint ek = (info >> 4) & 3u;
        if (ek != A9_CLOSED) {
            real eta_in = z[C];
            if (I != AQ_NONE) {
                eta_in = z[I] + h[I];
            }
            const real level = ek == A9_LEVEL ? a9_level(ser_ab, info >> 6, st, p)
                                              : RL(0.0);
            const real qo = lo ? -qf[f] : qf[f];
            const real qp = (aq_side(qf, flen, sz, coff, cface, C, ta) +
                             aq_side(qf, flen, sz, coff, cface, C, tb)) * RL(0.5);
            const real out = a9q_edge(ek, level, h[C], z[C], eta_in, qo, qp, nm[C] * nm[C], dt,
                                      sz[C] * p.dx, p);
            qn = lo ? -out : out;
        }
    }
    qfn[f] = qn;
}

kernel void k_scale(AQ_ARGS) {
    if (!a9_stepping(st, p)) {
        return;
    }
    const uint C = aq_index(gid, p);
    if (C >= p.nc || (p.skip != 0u && !aq_on(tsk, C, p))) {
        return;
    }
    const real out = ((aq_side_out(qfn, flen, sz, coff, cface, C, AQ_W, RL(-1.0)) +
                       aq_side_out(qfn, flen, sz, coff, cface, C, AQ_E, RL(1.0))) +
                      aq_side_out(qfn, flen, sz, coff, cface, C, AQ_N, RL(-1.0))) +
                     aq_side_out(qfn, flen, sz, coff, cface, C, AQ_S, RL(1.0));
    const real dt = st[S_DT];
    const real cs = sz[C] * p.dx;
    const real vout = dt * cs * out;
    real avail;
    if (p.loss != 0u) {
        // rainfall losses: the leaf's share of the rain; the plain expression below is kept as
        // it was so a run without losses is computed exactly as before
        avail = h[C] * cs * cs + inq[C] + (st[S_RDEPTH] * nm[p.nc + C]) * cs * cs;
    } else {
        avail = h[C] * cs * cs + inq[C] + st[S_RDEPTH] * cs * cs;
    }
    real f = RL(1.0);
    if (vout > avail && vout > RL(0.0)) {        // 0 / 0 where nothing flows out
        f = a9_max(avail, RL(0.0)) / vout;
    }
    fac[C] = f;
}

// every face scaled by its donor cell's factor (an edge face by its cell's, outflow only); the
// edge inflow and outflow rates
kernel void k_fscale(AQ_ARGS) {
    if (!a9_stepping(st, p)) {
        return;
    }
    real ein = RL(0.0), eout = RL(0.0);
    const uint f = aq_index(gid, p);
    if (f < p.nf && aq_face_on(fcn, tsk, f, p)) {
        const uint kind = (finfo[f] >> 1) & 7u;
        real v = qfn[f];
        if (kind == AQ_IN) {
            v *= v > RL(0.0) ? fac[fcn[4u * f]] : fac[fcn[4u * f + 1u]];
        } else if (kind == AQ_EDGE_R) {          // west / north edge: out is v < 0
            const real w = flen[f] * p.dx;
            if (v < RL(0.0)) {
                v *= fac[fcn[4u * f + 1u]];
                eout += -v * w;
            } else {
                ein += v * w;
            }
        } else if (kind == AQ_EDGE_L) {          // east / south edge: out is v > 0
            const real w = flen[f] * p.dx;
            if (v > RL(0.0)) {
                v *= fac[fcn[4u * f]];
                eout += v * w;
            } else {
                ein += -v * w;
            }
        } else {
            v = RL(0.0);
        }
        const real w = st[S_W];
        qf[f] = a9_keep(qf[f], v, qfn[f], w);
        if (w < RL(1.0)) {
            qfn[p.nf + f] = v;                   // k_cont moves this one
        }
    }
#if defined(A9_ROWS)
    if (ein != RL(0.0)) {
        rows[gid.y * A9_RW + R_EIN] += ein;
    }
    if (eout != RL(0.0)) {
        rows[gid.y * A9_RW + R_EOUT] += eout;
    }
#elif defined(A9_F64)
    if (ein != RL(0.0)) {
        a9_book(ust, U_EIN, ein, A9_FIXQ);
    }
    if (eout != RL(0.0)) {
        a9_book(ust, U_EOUT, eout, A9_FIXQ);
    }
#elif defined(MF_OCL)
    // saturate the fixed-point conversion below UINT_MAX (M2): uint(x) for x > UINT_MAX is
    // undefined in OpenCL C and wraps small, understating the edge-flow diagnostic
    const uint ui = uint(a9_min(ein / A9_FIXQ + 0.5f, A9_FIXMAX)),
               uo = uint(a9_min(eout / A9_FIXQ + 0.5f, A9_FIXMAX));
    if (ui != 0u) {
        atomic_fetch_add_explicit((device atomic_uint*)&ust[U_EIN], ui, memory_order_relaxed);
    }
    if (uo != 0u) {
        atomic_fetch_add_explicit((device atomic_uint*)&ust[U_EOUT], uo, memory_order_relaxed);
    }
#else
    uint ui = uint(a9_min(ein / A9_FIXQ + 0.5f, A9_FIXMAX)),        // saturate below UINT_MAX (M2)
         uo = uint(a9_min(eout / A9_FIXQ + 0.5f, A9_FIXMAX));
    ui = simd_sum(ui);
    uo = simd_sum(uo);
    if (simd_is_first()) {
        if (ui != 0u) {
            atomic_fetch_add_explicit((device atomic_uint*)&ust[U_EIN], ui, memory_order_relaxed);
        }
        if (uo != 0u) {
            atomic_fetch_add_explicit((device atomic_uint*)&ust[U_EOUT], uo, memory_order_relaxed);
        }
    }
#endif
}

// One thread, on a deck whose links share cells only: the draws on them again, now that the faces
// are settled (kernels_acc9.metal's k_draw). Shared cells are fine leaves.
kernel void k_draw(AQ_ARGS) {
    if (gid.x != 0u || gid.y != 0u || !a9_stepping(st, p) || p.n_culv == 0u) {
        return;
    }
    device const real* blk = ser_ab + 2u * p.n_series;
    if (!a9_shared(blk, p)) {
        return;
    }
    const real dt = st[S_DT];
    if (a9_share_was_cut(sdh, blk, p)) {
        device const real* sh = blk + p.n_culv * A9_CBLK;
        const uint nc = (uint)(sh[0] + RL(0.5)), room = (uint)(sh[3] + RL(0.5));
        device const real* qm = st[S_W] < RL(1.0) ? qfn + p.nf : qf;       // as k_cont
        for (uint i = 0u; i < nc; ++i) {
            const uint e0 = (uint)(sh[5u + i] + RL(0.5)), e1 = (uint)(sh[6u + i] + RL(0.5));
            const uint C = s_cell[(uint)(sh[e0] + RL(0.5))];
            const bool on = p.skip == 0u || aq_on(tsk, C, p);   // else dry, its faces not computed
            const real net = !on ? RL(0.0) :
                             -(dt * p.dx) * (((aq_side(qm, flen, sz, coff, cface, C, AQ_E) -
                                               aq_side(qm, flen, sz, coff, cface, C, AQ_W)) +
                                              aq_side(qm, flen, sz, coff, cface, C, AQ_S)) -
                                             aq_side(qm, flen, sz, coff, cface, C, AQ_N));
            const real rd = p.loss != 0u ? st[S_RDEPTH] * nm[p.nc + C] : st[S_RDEPTH];
            sdh[room + i] = a9_room(h, s_cell, s_kind, s_ser, ser_ab, sh, e0, e1, net, rd,
                                    st[S_TMID], dt, p);
        }
        a9_share(sdh, blk, dt, p);
    }
    for (uint k = 0u; k < p.n_culv; ++k) {
        if (blk[k * A9_CBLK + 15u] < RL(0.0)) {
            a9_share_book(sdh, blk, k, dt, p);
        }
    }
}

// continuity, the cell's point inflows in deck order, rain, the clamp at 0, point levels (the
// uniform k_update after its face scaling, on the cell's own side and area)
kernel void k_cont(AQ_ARGS) {
    if (!a9_stepping(st, p)) {
        return;
    }
    real clip = RL(0.0);
    const uint C = aq_index(gid, p);
    if (C < p.nc && (p.skip == 0u || aq_on(tsk, C, p))) {
        device const real* qm = st[S_W] < RL(1.0) ? qfn + p.nf : qf;   // the discharge moved
        const real qe = aq_side(qm, flen, sz, coff, cface, C, AQ_E);
        const real qw = aq_side(qm, flen, sz, coff, cface, C, AQ_W);
        const real qs = aq_side(qm, flen, sz, coff, cface, C, AQ_S);
        const real qn = aq_side(qm, flen, sz, coff, cface, C, AQ_N);
        const uchar okc = ok[C];
        const real dt = st[S_DT];
        const real cs = sz[C] * p.dx;
        const real a = cs * cs;
        real hc = h[C];
        device real* left = inq + p.nc + C;       // float32 only (a9_add)
        if ((okc & A9_OK_VALID) != 0) {
            real div = ((qe - qw) + qs) - qn;
            hc = a9_add(left, hc, -((dt / cs) * div));
        }
        if ((okc & A9_OK_QVAR) != 0) {
            const real tm = st[S_TMID];
            for (uint s = 0u; s < p.n_src; ++s) {
                if (s_cell[s] != C) {
                    continue;
                }
                real dh;
                if (s_kind[s] == A9_QVAR) {
                    dh = a9_series(ser_ab, s_ser[s], tm) * p.dx * dt / a;
                } else if (s_kind[s] == A9_CULV) {
                    dh = sdh[s] / a;         // k_head's plan for this culvert patch cell
                } else {
                    continue;
                }
                real held = a9_max(hc, RL(0.0));
                if (s_kind[s] == A9_CULV && dh < -held) {
                    // the limiter let this cell pass on what links later in the list bring it, and
                    // the rain
                    real more = p.loss != 0u ? st[S_RDEPTH] * nm[p.nc + C] : st[S_RDEPTH];
                    for (uint t = s + 1u; t < p.n_src; ++t) {
                        if (s_cell[t] == C && s_kind[t] == A9_CULV && sdh[t] > RL(0.0)) {
                            more += sdh[t] / a;
                        }
                    }
                    held = a9_max(hc + more, RL(0.0));
                }
                if (dh < -held) {
                    dh = -held;
                }
                hc = a9_add(left, hc, dh);
                sdh[s] = dh * a;
            }
            inq[C] = RL(0.0);
        }
        if ((okc & A9_OK_VALID) != 0) {
            // the rain; with losses the leaf's share of it
            real hn = a9_add(left, hc, p.loss != 0u ? st[S_RDEPTH] * nm[p.nc + C] : st[S_RDEPTH]);
            if (hn < RL(0.0)) {
                clip = -hn * a;
                hn = RL(0.0);
            }
            hc = hn;
        }
        if ((okc & A9_OK_LEVEL) != 0) {
            const real h0 = hc;
            uint last = p.n_src;
            for (uint s = 0u; s < p.n_src; ++s) {
                if (s_cell[s] != C || s_kind[s] != A9_PLEVEL) {
                    continue;
                }
                hc = a9_max(sdh[p.n_src + s] - z[C], RL(0.0));
                if (st[S_PART] > RL(0.0)) {     // an event stops the step on the way there
                    hc = h[C] + (hc - h[C]) * (st[S_DT] / (st[S_DT] + st[S_PART]));
                }
                sdh[s] = RL(0.0);
                last = s;
            }
            if (last < p.n_src) {
                sdh[last] = (hc - h0) * a;      // of several lines on a cell the last one holds
            }
        }
        h[C] = hc;
        if (p.skip != 0u && hc > RL(0.0)) {
            tsk[p.nt + tsk[2u * p.nt + C]] = 1u;      // the tile held water this chunk
        }
    }
#if defined(A9_ROWS)
    if (clip != RL(0.0)) {
        rows[gid.y * A9_RW + R_CLIP] += clip;
    }
#elif defined(A9_F64)
    if (clip != RL(0.0)) {
        a9_book(ust, U_CLIP, clip, A9_FIXV);
    }
#elif defined(MF_OCL)
    const uint uc = uint(a9_min(clip / A9_FIXV + 0.5f, A9_FIXMAX));   // saturate below UINT_MAX (M2)
    if (uc != 0u) {
        atomic_fetch_add_explicit((device atomic_uint*)&ust[U_CLIP], uc, memory_order_relaxed);
    }
#else
    uint uc = uint(a9_min(clip / A9_FIXV + 0.5f, A9_FIXMAX));         // saturate below UINT_MAX (M2)
    uc = simd_sum(uc);
    if (simd_is_first() && uc != 0u) {
        atomic_fetch_add_explicit((device atomic_uint*)&ust[U_CLIP], uc, memory_order_relaxed);
    }
#endif
}

// maxima, arrival and the wave speed of the new state; the speed per fine cell of side sets dt
// a9_outside over the level edges of leaf i
inline real aq_edges_outside(device const real* z, device const real* h, device const real* ser_ab,
                             device const uint* finfo, device const uint* coff,
                             device const uint* cface, uint i, device const real* st,
                             constant Params& p) {
    real s = RL(0.0);
    for (uint k = coff[4u * i]; k < coff[4u * i + 4u]; ++k) {
        const uint info = finfo[cface[k]], kind = (info >> 1) & 7u;
        if ((kind == AQ_EDGE_L || kind == AQ_EDGE_R) && ((info >> 4) & 3u) == A9_LEVEL) {
            s = a9_max(s, a9_outside(ser_ab, info >> 6, z[i], h[i], st, p));
        }
    }
    return s;
}

// mode 3 (a batch that starts with a level risen at once): the wave speed at the level edges alone
kernel void k_obs(AQ_ARGS) {
    if (p.mode == 0u && st[S_DT] <= RL(0.0)) {
        return;
    }
    real s = RL(0.0);
    const uint C = aq_index(gid, p);
    if (C < p.nc && p.mode == 3u) {
        s = aq_edges_outside(z, h, ser_ab, finfo, coff, cface, C, st, p) / sz[C];
    } else if (C < p.nc && (p.skip == 0u || p.mode != 0u || aq_on(tsk, C, p))) {
        const real hc = h[C], zc = z[C], etac = zc + hc;
        const real ux = a9_max(aq_side_speed(z, h, qf, fcn, finfo, coff, cface, C, AQ_W, p),
                               aq_side_speed(z, h, qf, fcn, finfo, coff, cface, C, AQ_E, p));
        const real uy = a9_max(aq_side_speed(z, h, qf, fcn, finfo, coff, cface, C, AQ_N, p),
                               aq_side_speed(z, h, qf, fcn, finfo, coff, cface, C, AQ_S, p));
        const real fw = aq_fall(z, h, sz, fcn, finfo, coff, cface, C, AQ_W, p);
        const real fe = aq_fall(z, h, sz, fcn, finfo, coff, cface, C, AQ_E, p);
        const real fn = aq_fall(z, h, sz, fcn, finfo, coff, cface, C, AQ_N, p);
        const real fs = aq_fall(z, h, sz, fcn, finfo, coff, cface, C, AQ_S, p);
        const real s_e = a9_min(-fw, fe), s_w = a9_min(-fe, fw);
        const real s_s = a9_min(-fn, fs), s_n = a9_min(-fs, fn);
        const real vx = a9_max(
            aq_side_shown(z, h, nm, qf, fcn, finfo, coff, cface, C, AQ_W, s_w, s_e, p),
            aq_side_shown(z, h, nm, qf, fcn, finfo, coff, cface, C, AQ_E, s_e, s_w, p));
        const real vy = a9_max(
            aq_side_shown(z, h, nm, qf, fcn, finfo, coff, cface, C, AQ_N, s_n, s_s, p),
            aq_side_shown(z, h, nm, qf, fcn, finfo, coff, cface, C, AQ_S, s_s, s_n, p));
        const real vel = sqrt(vx * vx + vy * vy);
        const real t = p.t_base + st[S_T] + st[S_DT];
        if (hc > hmax[C]) {
            hmax[C] = hc;
            tmax[C] = t;
        }
        if (arr[C] < RL(0.0) && hc > p.arr_depth) {
            arr[C] = t;
        }
        if (vel > vmax[C]) {
            vmax[C] = vel;
        }
        const real dv = hc * vel;
        if (dv > dvmax[C]) {
            dvmax[C] = dv;
        }
        if (hc > p.h_dry) {
            if (etac > emax[C]) {
                emax[C] = etac;
            }
            s = (sqrt(p.g * hc) + a9_max(ux, uy)) / sz[C];
        }
        if (p.mode == 0u) {
            s = a9_max(s, aq_edges_outside(z, h, ser_ab, finfo, coff, cface, C, st, p) / sz[C]);
        }
    }
#if defined(A9_ROWS)
    if (C < p.nc && s > rows[gid.y * A9_RW + R_SMAX]) {
        rows[gid.y * A9_RW + R_SMAX] = s;
    }
#else
    real sm = simd_max(s);
    if (simd_is_first() && sm > RL(0.0)) {
        atomic_fetch_max_explicit((device atomic_uint*)&ust[U_SMAX], as_type<uint>((float)sm),
                                  memory_order_relaxed);
    }
#endif
}
