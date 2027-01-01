// The few Metal Shading Language names the Boann kernels use, for their CPU builds (cpu_kernels_*.cpp).
// One "GPU thread" is one call of the kernel function, so a SIMD group is a single thread:
// simd_sum / simd_max / simd_min return their argument and simd_is_first() is true.
// Built with OpenMP (-fopenmp, backends.build_cpu_library), MF_PAR_FOR spreads the rows of one
// dispatch over the cores and the atomics are real relaxed atomics. Every reduction the kernels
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
// the two OpenMP runtime calls used, declared here instead of #include <omp.h>: a newer omp.h
// (Homebrew's libomp) uses OpenMP 5.1 pragmas that Apple clang cannot parse, so with
// -Xpreprocessor -fopenmp the header itself failed to compile (Runner 3.61.0)
extern "C" {
void omp_set_num_threads(int);
int omp_get_max_threads(void);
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
