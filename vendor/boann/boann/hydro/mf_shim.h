// The few Metal Shading Language names the Boann kernels use, for their CPU builds (cpu_kernels_*.cpp).
// One "GPU thread" is one call of the kernel function, so a SIMD group is a single thread:
// simd_sum / simd_max / simd_min return their argument and simd_is_first() is true.
// Built with OpenMP (-fopenmp, backends.build_cpu_library), the rows of one dispatch are spread
// over the cores (mf_rows below for FV1, FV2, fv2h, DG2 and ACC; MF_PAR_FOR for the others) and
// the atomics are real relaxed atomics. Every reduction the kernels
// make is an integer add / max / min (fixed-point or float bits, see each kernel file's S_* words), which
// gives the same bits in any order, so a multi-core run equals the one-core run bit for bit
// (test_metalflood.py metalflood_cpu_openmp_matches_one_core). Without OpenMP the dispatcher is
// the plain serial loop and the atomics are plain read-modify-writes, as before.
#ifndef MF_SHIM_H
#define MF_SHIM_H
#define MF_CPU 1
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

typedef uint32_t uint;
typedef unsigned char uchar;
struct uint2 {
    uint x, y;
};

// A kernel is a function of this file alone, always built into the loop that calls it
// (cpu_kernels_*.cpp hand it to their dispatcher as a template argument). Left as an ordinary
// function the compiler kept the larger kernels out of line, and every cell of every dispatch paid
// for a call that passes some thirty buffers. The arithmetic is the same, so no bit moves.
#if defined(__GNUC__)
#define kernel static inline __attribute__((always_inline))
#else
#define kernel static inline
#endif
#define device
#define constant const
#define thread
#define B(i)
#define GID

using std::fabs;
// std::fmax / std::fmin are libm calls under -O3 (GCC will not turn them into maxss / minss without
// -ffinite-math-only, which stays off). These inline forms return the same bits as glibc's for
// every input, NaN and signed-zero ties included: a NaN argument gives the other one, a +0 / -0
// tie gives the second argument, as glibc's do (test_boann_cpu_math.py compares them over the
// special values). They have their own names, and the kernels' fmax( / fmin( calls are macros onto
// them: libc++'s <math.h> already declares fmax(float, float) in the global namespace, so an
// inline function of that name does not compile there.
inline float mf_fmax(float a, float b) { return (a > b || b != b) ? a : b; }
inline float mf_fmin(float a, float b) { return (a < b || b != b) ? a : b; }
inline double mf_fmax(double a, double b) { return (a > b || b != b) ? a : b; }
inline double mf_fmin(double a, double b) { return (a < b || b != b) ? a : b; }
#define fmax(a, b) mf_fmax(a, b)
#define fmin(a, b) mf_fmin(a, b)
using std::pow;
using std::sqrt;

typedef uint atomic_uint;
enum mf_memory_order { memory_order_relaxed };

#if defined(_OPENMP)
// the OpenMP runtime calls used, declared here instead of #include <omp.h>: a newer omp.h
// (Homebrew's libomp) uses OpenMP 5.1 pragmas that Apple clang cannot parse, so with
// -Xpreprocessor -fopenmp the header itself failed to compile (Runner 3.61.0)
extern "C" {
void omp_set_num_threads(int);
int omp_get_max_threads(void);
int omp_get_thread_num(void);
}
#define MF_PRAGMA(x) _Pragma(#x)
// rows of one dispatch across the cores; small dispatches (k_begin / k_end, tiny windows) stay serial
#define MF_PAR_FOR_IF(cond) \
    MF_PRAGMA(omp parallel for schedule(guided) if ((cond) && hgt > 1 && (size_t)w * hgt >= 4096))
#define MF_PAR_FOR MF_PAR_FOR_IF(true)
inline uint atomic_fetch_max_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(a, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return o;
}
inline uint atomic_fetch_min_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v < o && !__atomic_compare_exchange_n(a, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return o;
}
inline uint atomic_fetch_add_explicit(atomic_uint* a, uint v, mf_memory_order) {
    return __atomic_fetch_add(a, v, __ATOMIC_RELAXED);
}
inline uint atomic_fetch_or_explicit(atomic_uint* a, uint v, mf_memory_order) {
    return __atomic_fetch_or(a, v, __ATOMIC_RELAXED);
}
// how many cores a dispatch uses; n > 0 sets it (DAMSAFETY_MF_THREADS), 0 only asks
extern "C" int mf_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
}
#else
#define MF_PAR_FOR_IF(cond)
#define MF_PAR_FOR
inline uint atomic_fetch_max_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    if (v > o) *a = v;
    return o;
}
inline uint atomic_fetch_min_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    if (v < o) *a = v;
    return o;
}
inline uint atomic_fetch_add_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    *a = o + v;
    return o;
}
inline uint atomic_fetch_or_explicit(atomic_uint* a, uint v, mf_memory_order) {
    uint o = *a;
    *a = o | v;
    return o;
}
extern "C" int mf_threads(int) { return 1; }
#endif
// The dry-tile skip of the finite-volume kernels on the CPU build (mf_dispatch in cpu_kernels_fv.cpp,
// _fv2, _fv2h, _dg2): whether a thread of tile column tx in row y of a grid dispatch can do anything.
// ton holds one mark per tile of ts x ts cells, ntx by nty of them. A cell thread works in a marked
// tile; a face thread works when a cell beside its face is on, that is its own cell or the one to
// the west (x-face) or north (y-face) of it. So the threads of a tile are called when it or the
// tile west, north or north-west of it is marked. The closing row and column of the face grid
// (y = wr, x = wc) belong to the last tile, as in mf_on.
inline bool mf_tile_runs(const uint* ton, uint ntx, uint nty, uint ts, uint tx, uint y) {
    uint ty = y / ts < nty ? y / ts : nty - 1u;
    uint tn = y > 0u ? ((y - 1u) / ts < nty ? (y - 1u) / ts : nty - 1u) : ty;
    uint tw = tx > 0u ? tx - 1u : tx;
    return (ton[ty * ntx + tx] | ton[ty * ntx + tw] | ton[tn * ntx + tx] | ton[tn * ntx + tw]) != 0u;
}
// The rows of a grid dispatch on the CPU build of FV1, FV2, fv2h, DG2 and ACC (Boann 17.1.3):
// which cells of each row are called (mf_plan), and which core takes which rows (mf_rows).
//
// Until 17.1.3 a dispatch was one OpenMP loop over the rows of the run window, and each row
// looked up the tile marks of every tile it crosses. How the loop handed out the rows cost time
// either way:
//   - schedule(guided), FV1, FV2, fv2h and DG2: the first core gets a quarter of the rows (on four
//     cores), the next a quarter of what is left, and so on. A flood that fills a band of rows of
//     a large window then lies in one or two of those pieces, and the other cores find nothing to
//     do: on the 150,000-cell valley four cores ran FV1's kernels 2.2 times faster than one.
//   - schedule(dynamic, 2), ACC: the rows are shared evenly, but which core gets a row changes
//     from dispatch to dispatch, so a row's data moves from one core's cache to another's. The
//     cores are busy and the work itself takes about 30 % longer than on one core.
//
// mf_plan is made once for each drawing of the tile marks (every few steps in the finite-volume
// solvers, every step in ACC) and serves every dispatch until the next. It holds the runs of
// cells that are called in each row: rows that call the same cells share one list (a class of
// rows). And it cuts the rows into one block a core, of about the same number of called cells.
//
// mf_rows gives each core its own block, and a core that is through takes rows from the blocks
// that are not (one atomic add a row). So the cores share a thin flood evenly, a core keeps the
// same rows from one dispatch to the next with their data in its own cache, and what a wet row
// costs more than a dry one is made up by the rows taken over.
//
// Which core runs a row does not change a bit of the result (the top of this file; ACC sums a
// row's totals in the row and the rows in row order): the same threads are called as before, each
// once, a row's from west to east on one core (tests/test_boann_cpu_rows.py).
struct mf_plan {
    uint wc = 0, wr = 0;          // the run window's columns and rows of cells
    std::vector<uint> cls;        // wr + 1: each row's class
    std::vector<uint> off;        // classes + 1: where the runs of each class begin in sp
    std::vector<uint> sp;         // runs of cells: the first, the one after the last. In columns
                                  // of the face grid (wc + 1); a dispatch of cells stops at wc.
    std::vector<uint> cut;        // blocks + 1 rows: block k is rows cut[k] to cut[k + 1] - 1
    std::vector<size_t> cells;    // classes: the cells a row of the class calls (cell grid)
    size_t called = 0;            // cells called by one dispatch over the cell grid

    // FV1, FV2, fv2h, DG2. ton: nty rows of ntx tile marks, tiles of ts x ts cells counted from
    // the window's corner, over a window of wc_ x wr_ cells; blocks: the cores. Calls what
    // mf_tile_runs allows. The rows of a tile row share their runs, but for its first row, which
    // also looks at the tile row above (a face on a tile's north edge): two classes a tile row,
    // 2 * ty and 2 * ty + 1. The face grid's closing row goes with the last tile row and its
    // closing column with the last tile, as in mf_tile_runs.
    void build(const uint* ton, uint ntx, uint nty, uint ts, uint wc_, uint wr_, int blocks) {
        wc = wc_;
        wr = wr_;
        const uint ncls = nty > 0u ? 2u * nty : 1u;
        off.assign((size_t)ncls + 1u, 0u);
        sp.clear();
        for (uint ty = 0; ty < nty; ++ty) {
            for (uint first = 0; first < 2u; ++first) {
                off[2u * ty + first] = (uint)sp.size();
                const uint tn = (first != 0u && ty > 0u) ? ty - 1u : ty;
                bool open = false;
                for (uint tx = 0; tx < ntx; ++tx) {
                    const uint tw = tx > 0u ? tx - 1u : tx;
                    const bool runs = (ton[ty * ntx + tx] | ton[ty * ntx + tw] | ton[tn * ntx + tx] |
                                       ton[tn * ntx + tw]) != 0u;
                    if (runs != open) {
                        sp.push_back(tx * ts);
                        open = runs;
                    }
                }
                if (open) sp.push_back(wc + 1u);
            }
        }
        off[ncls] = (uint)sp.size();
        cls.resize((size_t)wr + 1u);
        for (uint y = 0; y <= wr; ++y) {
            const uint ty = y / ts;
            cls[y] = nty == 0u ? 0u
                   : ty >= nty ? 2u * (nty - 1u)
                   : 2u * ty + ((y > 0u && y % ts == 0u) ? 1u : 0u);
        }
        finish(blocks);
    }
    // ACC. run: one mark a tile of the whole grid, nc tiles to a row; the tiles have 1 << tsh
    // cells a side and are aligned to the grid, in which the window's corner is cell (c0, r0).
    // A thread of the cell grid or the face grid is called when the tile it lies in is marked
    // (a face of the window's closing row or column lies in the tile of the cell beyond it).
    // One class a tile row.
    void build_grid(const uint* run, uint nc, uint tsh, uint c0, uint r0, uint wc_, uint wr_,
                    int blocks) {
        wc = wc_;
        wr = wr_;
        const uint tr0 = r0 >> tsh, tr1 = (r0 + wr) >> tsh;
        const uint tc0 = c0 >> tsh, tc1 = (c0 + wc) >> tsh;
        off.assign((size_t)(tr1 - tr0) + 2u, 0u);
        sp.clear();
        for (uint tr = tr0; tr <= tr1; ++tr) {
            off[tr - tr0] = (uint)sp.size();
            const uint* rr = run + (size_t)tr * nc;
            bool open = false;
            for (uint tc = tc0; tc <= tc1; ++tc) {
                const bool runs = rr[tc] != 0u;
                if (runs != open) {
                    sp.push_back(tc > tc0 ? (tc << tsh) - c0 : 0u);
                    open = runs;
                }
            }
            if (open) sp.push_back(wc + 1u);
        }
        off[(size_t)(tr1 - tr0) + 1u] = (uint)sp.size();
        cls.resize((size_t)wr + 1u);
        for (uint y = 0; y <= wr; ++y) cls[y] = ((r0 + y) >> tsh) - tr0;
        finish(blocks);
    }
    // the blocks, from cls / off / sp: rows 0 to wr (the face grid's closing row with them) in
    // pieces of about equal called cells
    void finish(int blocks) {
        const size_t ncls = off.size() - 1u;
        cells.assign(ncls, 0u);
        for (size_t c = 0; c < ncls; ++c) {
            for (uint i = off[c]; i < off[c + 1u]; i += 2u) {
                const uint x1 = sp[i + 1u] < wc ? sp[i + 1u] : wc;
                if (sp[i] < x1) cells[c] += x1 - sp[i];
            }
        }
        size_t total = 0;
        called = 0;
        for (uint y = 0; y <= wr; ++y) {
            total += cells[cls[y]];
            if (y < wr) called += cells[cls[y]];
        }
        if (blocks < 1) blocks = 1;
        cut.assign((size_t)blocks + 1u, wr + 1u);
        cut[0] = 0u;
        size_t sum = 0;
        uint y = 0;
        for (int k = 1; k < blocks; ++k) {
            if (total == 0) {
                cut[k] = (uint)((size_t)(wr + 1u) * k / blocks);
                continue;
            }
            const size_t want = (size_t)((double)total * k / blocks);
            while (y <= wr && sum < want) {
                sum += cells[cls[y]];
                ++y;
            }
            cut[k] = y;
        }
    }
};

// A dispatch goes over the cores when it calls at least this many cells (a plan), or has this
// many threads in all (no plan). Measured on four cores (FV1, the first tenth of the 150,000-cell
// valley flood, kernel time): 64 or 1024 called cells 0.05 s, 4096 0.07 s, 16384 0.14 s.
#ifndef MF_PAR_CELLS
#define MF_PAR_CELLS 1024
#endif
#define MF_PAR_CELLS_ALL 4096
#define MF_MAX_BLOCKS 256
// span(y, x0, x1) runs the kernel on threads x0 to x1 - 1 of row y. pl: the plan for the marks
// now drawn, for a dispatch over the window's cell grid or its face grid; nullptr: every thread
// of every row, the rows in blocks of equal height.
template <typename F> static inline void mf_rows(const mf_plan* pl, uint w, uint hgt, F&& span) {
    if (pl != nullptr && ((size_t)hgt > pl->cls.size() || w > pl->wc + 1u)) {
        pl = nullptr;    // a grid larger than the plan's: every thread (the kernels return where off)
    }
    auto row = [&](uint y) {
        if (pl == nullptr) {
            span(y, 0u, w);
            return;
        }
        const uint c = pl->cls[y];
        for (uint i = pl->off[c]; i < pl->off[c + 1u]; i += 2u) {
            const uint x1 = pl->sp[i + 1u] < w ? pl->sp[i + 1u] : w;
            if (pl->sp[i] < x1) span(y, pl->sp[i], x1);
        }
    };
#if defined(_OPENMP)
    int nb = omp_get_max_threads();
    const bool par = pl != nullptr ? pl->called >= (size_t)MF_PAR_CELLS
                                   : (size_t)w * hgt >= (size_t)MF_PAR_CELLS_ALL;
    if (nb > 1 && hgt > 1 && par) {
        if (nb > MF_MAX_BLOCKS) nb = MF_MAX_BLOCKS;
        struct cur_t {    // a block's next row and the row after its last; 64 bytes, so that two
            uint next, end, pad[14];    // blocks' rows are never counted on one cache line
        } cur[MF_MAX_BLOCKS];
        const bool cuts = pl != nullptr && pl->cut.size() == (size_t)nb + 1u;
        for (int k = 0; k < nb; ++k) {
            const uint a = cuts ? pl->cut[k] : (uint)((size_t)hgt * k / nb);
            const uint e = cuts ? pl->cut[k + 1] : (uint)((size_t)hgt * (k + 1) / nb);
            cur[k].next = a < hgt ? a : hgt;
            cur[k].end = e < hgt ? e : hgt;
        }
        MF_PRAGMA(omp parallel num_threads(nb))
        {
            const int t = omp_get_thread_num();
            for (int k = 0; k < nb; ++k) {    // its own block, then what is left of the others
                cur_t& c = cur[t + k < nb ? t + k : t + k - nb];
                // (a block that is through is only read, so its line stays in every core's cache)
                while (__atomic_load_n(&c.next, __ATOMIC_RELAXED) < c.end) {
                    const uint y = __atomic_fetch_add(&c.next, 1u, __ATOMIC_RELAXED);
                    if (y >= c.end) break;
                    row(y);
                }
            }
        }
        return;
    }
#endif
    for (uint y = 0; y < hgt; ++y) row(y);
}
// Test hook (tests/test_boann_cpu_rows.py): counts into calls[y * w + x] every thread that a
// dispatch of w x hgt threads calls for these marks, on the cores now set (mf_threads).
// kind 0: marks is ton, the finite-volume solvers' tile marks of a wc x wr window (build);
// kind 1: marks is ACC's run marks of the whole grid, nc tiles to a row, the window's corner at
// cell (c0, r0) (build_grid). ts: the tile's side, a power of two for kind 1. plan 0: the
// dispatch that calls every thread. cuts, when given, takes the plan's blocks (ncuts numbers at
// most). Returns how many threads were called that the marks do not allow, or the other way
// round, each worked out here thread by thread (0 when they agree); -1 for a window with no cells.
extern "C" long long mf_rows_selftest(int kind, const uint* marks, uint wc, uint wr, uint ts, uint c0,
                                      uint r0, uint nc, uint w, uint hgt, int plan, uint* calls,
                                      uint* cuts, int ncuts) {
    if (wc == 0u || wr == 0u || ts == 0u) return -1;
    const uint ntx = (wc + ts - 1u) / ts, nty = (wr + ts - 1u) / ts;
    uint tsh = 0;
    while ((1u << tsh) < ts) ++tsh;
    mf_plan pl;
    if (kind == 0) {
        pl.build(marks, ntx, nty, ts, wc, wr, mf_threads(0));
    } else {
        pl.build_grid(marks, nc, tsh, c0, r0, wc, wr, mf_threads(0));
    }
    for (int k = 0; cuts != nullptr && k < ncuts && k < (int)pl.cut.size(); ++k) cuts[k] = pl.cut[k];
    mf_rows(plan != 0 ? &pl : nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
        for (uint x = x0; x < x1; ++x) {
            __atomic_fetch_add(&calls[(size_t)y * w + x], 1u, __ATOMIC_RELAXED);
        }
    });
    long long bad = 0;
    for (uint y = 0; plan != 0 && y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            const bool on = kind == 0
                ? mf_tile_runs(marks, ntx, nty, ts, x / ts < ntx ? x / ts : ntx - 1u, y)
                : marks[(size_t)((r0 + y) >> tsh) * nc + ((c0 + x) >> tsh)] != 0u;
            if (on != (calls[(size_t)y * w + x] != 0u)) ++bad;
        }
    }
    return bad;
}
template <typename T> inline T simd_sum(T v) { return v; }
template <typename T> inline T simd_max(T v) { return v; }
template <typename T> inline T simd_min(T v) { return v; }
inline bool simd_is_first() { return true; }
template <typename T, typename U> inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "as_type: sizes differ");
    T t;
    std::memcpy(&t, &u, sizeof t);
    return t;
}
#endif
