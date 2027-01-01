// CPU build of kernels_acc9.metal (float64: the reference and the CPU engine).
// Each kernel is called once per "thread" in the order a GPU runs the dispatches of one step;
// rows of a dispatch are spread over the cores with OpenMP (mf_shim.h). Every total the kernels
// make is summed per row and then in row order (kernels_acc9.metal, k_end), so the result is the
// same bit for bit on any number of cores. backends.CpuBackend compiles this file at first use.
#include <algorithm>
#include "mf_shim.h"
// The rows of one dispatch go over the cores by mf_rows (mf_shim.h, Boann 17.1.3): each core has
// its own block of rows, of about the same number of called cells, and takes rows from the others
// when it is through. Until then the rows were handed out two at a time (schedule(dynamic, 2)),
// which kept the cores busy but moved a row from core to core. Row order of the totals is fixed
// by the row accumulators, not by which core ran a row.
#define A9_F64 1
#include "kernels_acc9.metal"

// mf_rows builds a kernel and everything it calls into one loop (mf_span, mf_shim.h). Three
// helpers stay calls: the face under a bridge, and the culverts' two passes over their table,
// which few faces and few steps meet. Built into k_faces the bridge's code cost every face of
// every flood a little (4 % more instructions a face on a valley flood with no bridge in it); as
// a call it costs the other faces nothing. GCC is told so here, after the kernel source, so that
// the source stays as the GPU builds read it. (It warns that an inline function is marked
// noinline, which is what is meant.)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((noinline)) extern decltype(a9_bridge) a9_bridge;
__attribute__((noinline)) extern decltype(a9_culverts) a9_culverts;
__attribute__((noinline)) extern decltype(a9_share) a9_share;
#pragma GCC diagnostic pop
#endif

// -- cells with nothing to do (Boann 17.1.4; speed only, the CPU build only) ----------------------
// Most cells of a tile that runs are dry ground beside the water: on a valley flood two of three.
// Each of the four cell kernels went through every one of them, every step, to write what was
// there already. a9_idle_cells finds, before the kernels of a step run, the cells at which all
// four would do so, and the dispatches leave those out. A cell is idle when, as the step starts,
//   - it is not in the grid's outer ring (no edge face, no level outside), has no point source,
//     culvert end or point level (ok), and the step brings no rain;
//   - it and its four neighbours hold +0: then every face of the cell comes out +0 (a9_face,
//     a9_bridge and a9_structure give 0 once the higher level is not above the face's bed, and
//     with h = 0 a level is the bed itself, with no rounding; a depth under H_DRY would not do,
//     since z + h is rounded);
//   - its own two faces (west, north) hold +0 already, in qxn, qyn and in qx, qy, and the east and
//     south ones in qxn, qyn (their cells write the +0 above again, or are idle and keep it; on a
//     rest step k_faces writes nothing): k_faces and k_update have nothing new to store, and as
//     nothing leaves the cell k_scale would write the factor 1, which fac holds already;
//   - float32: nothing is left over from an earlier sum (a9_add), so its depth stays +0.
// k_obs then sees a cell at 0 whose four faces carry nothing (the east and south ones were written
// as 0 by their own cells in this step, or lie over a cell that was not called and is at 0 still,
// where a9_speed gives 0 whatever the face holds): no speed, and 0 passes no maximum (they start
// at 0 and only rise), no arrival depth of 0 or more, and is not wet, so it records nothing, gives
// no wave speed and stamps no tile. Every test is on the bits (+0 itself: -0 plus +0 is +0, a
// change). What a kernel writes at a cell does not depend on which other cells are called, so
// leaving these out changes the time only, not a bit of any array. A build with MF_DRY_FULL
// defined leaves none out: tests/test_boann_acc9_idle.py builds both and compares every result
// file byte for byte, and checks the rule itself cell by cell (a9_idle_selftest).
#if defined(A9_F64)
typedef a9_u64 a9_bits;
#else
typedef uint a9_bits;
#endif
static inline a9_bits a9_b(real x) { return as_type<a9_bits>(x); }

// A batch asks for the idle cells at each step until a step has fewer than one in A9_IDLE_SHARE of
// the cells called (a flood that fills its tiles): the pass over the cells then costs about what
// the calls it saves do, and the rest of the batch runs without it.
#define A9_IDLE_SHARE 6u

// cells called in steps that asked, and cells left out of them, since the library was loaded
static long long a9_n_asked, a9_n_idle;

// One step's marks: idle[y * wc + x] of every cell the plan calls, 1 where the step has nothing to
// do there, and *n of them in all; busy: wr counters to work with (a row's cells left to call).
// Returns idle, for the step's dispatches (a9_threads), or nullptr where no cell may be left out at
// this step (idle is then not written).
static const uchar* a9_idle_cells(void** b, const Params& p, const mf_plan& plan, uchar* idle,
                                  uint* busy, size_t* n) {
    const real* st = (const real*)b[22];
    *n = 0;
    if (p.mode != 0u || !(st[S_DT] > RL(0.0)) || st[S_RDEPTH] != RL(0.0) ||
        !(p.arr_depth >= RL(0.0)) || !(p.h_dry >= RL(0.0)) || !(p.h_vel >= RL(0.0))) {
        return nullptr;                  // no step, rain, or a depth of 0 that counts as water
    }
    const uchar* ok = (const uchar*)b[2];
    const real* h = (const real*)b[3];
    const real* qx = (const real*)b[4];
    const real* qy = (const real*)b[5];
    const real* qxn = (const real*)b[6];
    const real* qyn = (const real*)b[7];
    const real* fac = (const real*)b[8];
#if !defined(A9_F64)
    const real* left = (const real*)b[9] + (size_t)p.nx * p.ny;      // a9_add's rest of each cell
#endif
    const size_t nx = p.nx;
    std::fill(busy, busy + p.wr, 0u);
    mf_rows(&plan, p.wc, p.wr, [&](uint y, uint x0, uint x1) {
        const uint r = p.r0 + y;
        uchar* row = idle + (size_t)y * p.wc;
        uint xa = x0, xb = x1;           // the run's cells inside the outer ring: [xa, xb)
        if (r == 0u || r + 1u >= p.ny) {
            xb = xa;
        } else {
            if (p.c0 + xa == 0u) {
                xa = 1u;
            }
            if (p.c0 + xb >= p.nx) {
                xb = p.nx - 1u - p.c0;
            }
            if (xb < xa) {
                xb = xa;
            }
        }
        for (uint x = x0; x < xa && x < x1; ++x) {
            row[x] = 0;
        }
        for (uint x = xb; x < x1; ++x) {
            row[x] = 0;
        }
        uint m = 0;
        const size_t C0 = (size_t)r * nx + p.c0, W0 = (size_t)r * (nx + 1u) + p.c0;
        for (uint x = xa; x < xb; ++x) {
            const size_t C = C0 + x, xw = W0 + x;
            a9_bits any = a9_b(h[C]) | a9_b(h[C - 1u]) | a9_b(h[C + 1u]) | a9_b(h[C - nx]) |
                          a9_b(h[C + nx]) | a9_b(qxn[xw]) | a9_b(qxn[xw + 1u]) | a9_b(qyn[C]) |
                          a9_b(qyn[C + nx]) | a9_b(qx[xw]) | a9_b(qy[C]);
#if !defined(A9_F64)
            any |= a9_b(left[C]);
#endif
            const uchar v = (uchar)(any == 0 && fac[C] == RL(1.0) &&
                                    (ok[C] & (A9_OK_QVAR | A9_OK_LEVEL)) == 0);
            row[x] = v;
            m += v;
        }
        busy[y] += (x1 - x0) - m;
    });
    size_t todo = 0;
    for (uint y = 0; y < p.wr; ++y) {
        todo += busy[y];
    }
    *n = plan.called - todo;
    return idle;
}

// The threads of one dispatch, w x hgt: those of the plan's rows (every one without a plan), less
// the cells marked idle. The marks are of cells only: the faces past the window's last row and
// column are always called. (The argument is call, not thread: mf_shim.h defines that word of the
// kernel language away, and a name spelled so would vanish without an error.)
template <typename F>
static inline void a9_threads(const Params& p, uint w, uint hgt, const mf_plan* pl, const uchar* idle,
                              F&& call) {
    mf_rows(pl, w, hgt, [&](uint y, uint x0, uint x1) {
        const uchar* skip = idle != nullptr && y < p.wr ? idle + (size_t)y * p.wc : nullptr;
        for (uint x = x0; x < x1; ++x) {
            if (skip != nullptr && x < p.wc && skip[x] != 0) {
                continue;                // nothing to do at this cell (a9_idle_cells)
            }
            call(x, y);
        }
    });
}

// pl: the plan of the rows for the tiles k_tiles marked for this step (mf_plan, mf_shim.h), for
// a kernel that returns at once outside them (the dry-tile skip): the threads of the other tiles
// are then not called at all, which changes the time only, not a bit of the result. nullptr:
// every thread, as the GPU dispatches them. idle: the marks of a9_idle_cells for this step, or nullptr
// (a9_threads).
template <void (*K)(const double*, const double*, const uchar*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, const uint*, const uint*, const uint*, const double*, const uint*, const uint*, double*, uint*, double*, uint*, double*, const Params&, uint2)>
static void a9_dispatch(void** b, const Params& p, uint w, uint hgt, const mf_plan* pl = nullptr,
                        const uchar* idle = nullptr) {
    a9_threads(p, w, hgt, pl, idle, [&](uint x, uint y) {
        uint2 g = {x, y};
        K((const double*)b[0], (const double*)b[1], (const uchar*)b[2], (double*)b[3], (double*)b[4], (double*)b[5], (double*)b[6], (double*)b[7], (double*)b[8], (double*)b[9], (double*)b[10], (double*)b[11], (double*)b[12], (double*)b[13], (double*)b[14], (double*)b[15], (const uint*)b[16], (const uint*)b[17], (const uint*)b[18], (const double*)b[19], (const uint*)b[20], (const uint*)b[21], (double*)b[22], (uint*)b[23], (double*)b[24], (uint*)b[25], (double*)b[26], p, g);
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

// what = 0: the cells called in the steps that asked for their idle cells; 1: the cells left out
// of them (tests; both since the library was loaded, 0 in a build with MF_DRY_FULL)
long long a9_idle_stat(int what) {
    return __atomic_load_n(what == 0 ? &a9_n_asked : &a9_n_idle, __ATOMIC_RELAXED);
}

// Tests: one step's idle marks as mf_run_batch takes them, for the grids, st and tile marks the
// host set up (no kernel runs). idle: wc * wr bytes, 0 or 1 at the cells the plan calls, 2 at the
// others. calls: (wc + 1) * (wr + 1) counts, each raised by one for a thread that a dispatch of the
// face grid then calls. Returns the cells left out, or -1 where the step may leave none out.
long long a9_idle_selftest(void** b, const Params* pp, uchar* idle, uint* calls) {
    const Params& p = *pp;
    const uint tnc = a9_tcols(p);
    mf_plan plan;
    plan.build_grid((const uint*)b[25] + a9_trows(p) * tnc, tnc, A9_TSH, p.c0, p.r0, p.wc, p.wr,
                    mf_threads(0));
    std::vector<uint> busy(p.wr);
    std::fill(idle, idle + (size_t)p.wc * p.wr, (uchar)2);
    size_t n = 0;
    const uchar* skip = a9_idle_cells(b, p, plan, idle, busy.data(), &n);
    a9_threads(p, p.wc + 1u, p.wr + 1u, &plan, skip, [&](uint x, uint y) {
        __atomic_fetch_add(&calls[(size_t)y * (p.wc + 1u) + x], 1u, __ATOMIC_RELAXED);
    });
    return skip != nullptr ? (long long)n : -1;
}

int mf_params_size(void) { return (int)sizeof(Params); }

int a9_real_size(void) { return (int)sizeof(real); }

// n steps of the plan in acc9_backend._plan (mode 0), the t = 0 sample (mode 1), or the end of
// the last step (mode 2)
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    if (p.mode == 1u || p.mode == 3u) {      // 3: the level edges' wave speed before a batch
        a9_dispatch<k_obs>(b, p, p.wc, p.wr);
        a9_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    if (p.mode == 2u) {
        a9_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    const uint tnc = a9_tcols(p);
    const uint* trun = (const uint*)b[25] + a9_trows(p) * tnc;   // the tiles' marks for the step
    mf_plan plan;
#if !defined(MF_DRY_FULL)
    std::vector<uchar> idle;
    std::vector<uint> busy;
    bool ask = true;                     // work out the idle cells at the next step
#endif
    mf_batch(nsteps, [&](int) {      // one team of threads for the batch (mf_shim.h)
        a9_dispatch<k_head>(b, p, 1, 1);
        a9_dispatch<k_tiles>(b, p, ((p.c0 + p.wc) >> A9_TSH) - (p.c0 >> A9_TSH) + 1,
                             ((p.r0 + p.wr) >> A9_TSH) - (p.r0 >> A9_TSH) + 1);
        plan.build_grid(trun, tnc, A9_TSH, p.c0, p.r0, p.wc, p.wr, mf_threads(0));
        const uchar* skip = nullptr;
#if !defined(MF_DRY_FULL)
        if (ask && plan.called != 0u) {
            if (idle.empty()) {
                idle.resize((size_t)p.wc * p.wr);
                busy.resize(p.wr);
            }
            size_t n = 0;
            skip = a9_idle_cells(b, p, plan, idle.data(), busy.data(), &n);
            if (skip != nullptr) {
                ask = n * A9_IDLE_SHARE >= plan.called;
                __atomic_fetch_add(&a9_n_asked, (long long)plan.called, __ATOMIC_RELAXED);
                __atomic_fetch_add(&a9_n_idle, (long long)n, __ATOMIC_RELAXED);
            }
        }
#endif
        if (p.ndep != 0u) a9_dispatch<k_ndep>(b, p, p.wc, p.wr);   // Boann 14.6.0 (_plan)
        a9_dispatch<k_faces>(b, p, p.wc + 1, p.wr + 1, &plan, skip);
        a9_dispatch<k_scale>(b, p, p.wc, p.wr, &plan, skip);
        if (p.n_culv != 0u) a9_dispatch<k_draw>(b, p, 1, 1);
        a9_dispatch<k_update>(b, p, p.wc, p.wr, &plan, skip);
        a9_dispatch<k_obs>(b, p, p.wc, p.wr, &plan, skip);
    });
    return 0;
}
}
