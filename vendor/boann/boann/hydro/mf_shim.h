// The few Metal Shading Language names the Boann kernels use, for their CPU builds (cpu_kernels_*.cpp).
// One "GPU thread" is one call of the kernel function, so a SIMD group is a single thread:
// simd_sum / simd_max / simd_min return their argument and simd_is_first() is true.
// Built with OpenMP (-fopenmp, backends.build_cpu_library), the rows of one dispatch are spread
// over the cores (mf_rows below for FV1, FV2, fv2h, DG2 and ACC, in one team of threads for a
// batch of steps: mf_batch; MF_PAR_FOR for the others) and the atomics are real relaxed atomics.
// Every reduction the kernels make is an integer add / max / min (fixed-point or float bits, see
// each kernel file's S_* words), which gives the same bits in any order, so a multi-core run
// equals the one-core run bit for bit (test_metalflood.py metalflood_cpu_openmp_matches_one_core).
// Without OpenMP the dispatcher is the plain serial loop and the atomics are plain
// read-modify-writes, as before.
#ifndef MF_SHIM_H
#define MF_SHIM_H
#define MF_CPU 1
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(_OPENMP)
// the batch team below (mf_team); these come before the kernel words are defined away
#include <chrono>
#include <pthread.h>
#include <sched.h>
#endif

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
using std::sqrt;

// ---- pow(x, 4.0f / 3.0f) without the C library's powf, where that one is slow (Boann 17.1.6) ----
// The friction of FV1, FV2, fv2h, DG2, the quadtree FV and sub-grid FV divides by the depth to the
// 4/3 for every wet cell of every step, so their loops call powf millions of times a second.
// glibc's powf takes under ten nanoseconds. MinGW-w64's own pow works on the x87 unit as
// exp2l(y * log2l(x)), many times slower, and its powf is that pow in doubles. A MinGW-w64 made
// for the older MSVCRT runtime links those two (MSYS2's MINGW64 is one); a MinGW-w64 made for the
// UCRT links Microsoft's powf, which is as fast as glibc's and, like it, now and then a last bit
// off the rounded true value.
//
// MF_POW43 builds a quick way beside it that gives the same float, bit for bit. For a float x of
// ordinary size (2^-64 <= x < 2^64) and y = 4.0f / 3.0f exactly, mf_pow43_est works x^y out in
// doubles from three table look-ups and five terms of a series, within 2^-50 of the true value
// (tools/gen_pow43_tables.py says how). If that estimate made smaller and larger by one part in
// 2^35 rounds to one and the same float, then every number that near the estimate rounds to that
// float: it is the float any powf returns that works finer than that margin before it rounds, and
// the quick way returns it. Otherwise (about one call in 1,400, and any other x or y) the C
// library's powf is called as before. Its own answer is never replaced by a better one: an
// estimate that close to the middle between two floats is left to the library.
//
// Which C library is underneath is not taken on trust: mf_pow43_on(1) first tries 65,536 depths
// with the narrower margin of one part in 2^37, and leaves the quick way off for the life of the
// library if powf differs for any of them. A powf that is not that fine fails it (glibc's is a
// last bit away from the rounded true value about once in 2,000 calls, Microsoft's far more
// seldom, and both fail); one that passes has shown itself finer than the wider margin a call
// uses. So the quick way comes on over MinGW-w64's own pow and stays off over Microsoft's, whose
// floats it would not always give, and it changes the
// time and no bit of any result (tests/test_boann_cpu_pow43.py; tools/pow43_check.py tries every
// float of the tables' range against the C library). Built only for MinGW-w64 on x86-64
// (-DMF_POW43=1 builds it anywhere, for the tests; -DMF_NO_POW43=1 leaves it out), and a library
// built without it has no mf_pow43_on; DAMSAFETY_MF_POW43=0 keeps powf at run time. The kernel
// sources, the GPU builds and the double-precision builds are not touched.
#if !defined(MF_POW43)
#if defined(__MINGW32__) && defined(__x86_64__) && !defined(MF_NO_POW43)
#define MF_POW43 1
#else
#define MF_POW43 0
#endif
#endif
#if MF_POW43
// MF_POW43 tables: written by tools/gen_pow43_tables.py, do not edit
static const double MF_P43_1 = 1.3333333730697632;
static const double MF_P43_2 = 0.22222225533591455;
static const double MF_P43_3 = -0.049382720464541327;
static const double MF_P43_4 = 0.020576133036318969;
static const double MF_P43_5 = -0.010973937455845703;
static const double MF_P43_E[128] = {
    2.0516641561061652e-26, 5.1698698575806448e-26, 1.302725607637797e-25, 3.2826629210149208e-25,
    8.271792455623764e-25, 2.08436114445036e-24, 5.2522611076160004e-24, 1.3234869022589685e-23,
    3.3349781066884147e-23, 8.4036184665730616e-23, 2.1175792185890301e-22, 5.3359654116100422e-22,
    1.3445790657536927e-21, 3.3881270297019601e-21, 8.5375453640298519e-21, 2.1513266829691275e-20,
    5.421003695458392e-20, 1.366007371117391e-19, 3.4421229771717783e-19, 8.6736066294298962e-19,
    2.185611974384024e-18, 5.5073972185487619e-18, 1.3877771753802279e-17, 3.49697944796838e-17,
    8.8118362777963449e-17, 2.220443664082691e-16, 5.595167579075752e-16, 1.4098939209463572e-15,
    3.5527101560912519e-15, 8.9522688662434152e-15, 2.2558304599124938e-14, 5.6843367194403562e-14,
    1.4323631369545102e-13, 3.6093290340973306e-13, 9.0949395026155967e-13, 2.2917812084961341e-12,
    5.7749269317355134e-12, 1.4551904406602698e-11, 3.6668502365841075e-11, 9.2398838542645384e-11,
    2.3283048974432863e-10, 5.8669608633190811e-10, 1.4783815388403712e-09, 3.7252881437282511e-09,
    9.3871381569658089e-09, 2.3654106575974819e-08, 5.9604615224756311e-08, 1.5019422292193844e-07,
    3.7846573648806178e-07, 9.5367392239777623e-07, 2.4031077653187991e-06, 6.0554522841684647e-06,
    1.5258784019191327e-05, 3.8449727422185601e-05, 9.6887244552447719e-05, 0.00024414056448029343,
    0.00061519568958833069, 0.0015501960409312105, 0.0039062493544564365, 0.0098431318467471374,
    0.024803138704372292, 0.062499994835651281, 0.1574901225612968, 0.39685025206152613,
    1.0, 2.5198421691942481, 6.349604557649573, 16.000001322073381,
    40.317478038524222, 101.59368131703633, 256.00004230634994, 645.07970191905213,
    1625.4990353868832, 4096.0010153524408, 10321.276083547536, 26007.986715219136,
    65536.021660852974, 165140.43098224496, 416127.82182797312, 1048576.4332170773,
    2642247.1140436875, 6658045.6993990866, 16777224.317768227, 42275957.31794358,
    106528739.99281038, 268435611.26501334, 676415372.97901511, 1704459980.7237778,
    4294970135.1317902, 10822646861.935001, 27271361945.001614, 68719527840.374329,
    173162364099.29337, 436341827174.76752, 1099512536298.2478, 2770598054522.0459,
    6981469811672.1953, 17592202034408.223, 44329572535286.68, 111703526216770.53,
    281475255808713.62, 709273219171534.75, 1787256567148587.2, 4503604465070361.0,
    11348372444455798.0, 28596107437261728.0, 72057677395221360.0, 1.8157397411467392e+17,
    4.5753775680234016e+17, 1.152922933589079e+18, 2.9051838258889006e+18, 7.3206047137359319e+18,
    1.8446768461673988e+19, 4.6482945055088615e+19, 1.1712968509815154e+20, 2.9514831977476535e+20,
    7.4372718233528225e+20, 1.8740751164244634e+21, 4.7223735066039828e+21, 1.1899635900626426e+22,
    2.9985204340456243e+22, 7.5557982348988039e+22, 1.9039419014221469e+23, 4.7976330908994037e+23,
    1.2089278174770057e+24, 3.0463072939905259e+24, 7.6762135797213463e+24, 1.9342846677923382e+25,
};
static const double MF_P43_C[128][2] = {
    {1.1874544017509728e-07, 1.0052117213924141}, {1.1782848696911197e-07, 1.0156554389611099},
    {1.1692558668582375e-07, 1.0261260735392082}, {1.1603641872623574e-07, 1.0366234874411706},
    {1.1516067216981132e-07, 1.047147544728791}, {1.1429804541198502e-07, 1.0576981111759816},
    {1.1344824581784386e-07, 1.0682750542345296}, {1.1261098939114391e-07, 1.0788782430007895},
    {1.1178600045787546e-07, 1.0895075481832748}, {1.1097301136363636e-07, 1.100162842071124},
    {1.1017176218411553e-07, 1.1108439985034075}, {1.0938200044802867e-07, 1.1215508928392486},
    {1.0860348087188612e-07, 1.1322834019287298}, {1.0783596510600707e-07, 1.1430414040845607},
    {1.0707922149122807e-07, 1.15382477905448}, {1.0633302482578397e-07, 1.1646334079943681},
    {1.0559715614186852e-07, 1.1754671734420499}, {1.0487140249140893e-07, 1.1863259592917592},
    {1.0415555674061434e-07, 1.1972096507692518}, {1.0344941737288135e-07, 1.2081181344075385},
    {1.027527882996633e-07, 1.2190512980232242}, {1.0206547867892976e-07, 1.2300090306934315},
    {1.0138730274086379e-07, 1.2409912227332898}, {1.0071807962046205e-07, 1.251997765673976},
    {1.0005763319672131e-07, 1.2630285522412839}, {9.9405791938110754e-08, 1.2740834763347124},
    {9.8762388754045312e-08, 1.2851624330070524}, {9.8127260852090031e-08, 1.2962653184444584},
    {9.7500249600638974e-08, 1.3073920299469919}, {9.6881200396825397e-08, 1.3185424659096192},
    {9.6269962539432174e-08, 1.3297165258036543}, {9.5666389106583068e-08, 1.3409141101586295},
    {9.5070336838006228e-08, 1.3521351205445848}, {9.4481666021671832e-08, 1.363379459554761},
    {9.3900240384615385e-08, 1.3746470307886878}, {9.3325926987767585e-08, 1.3859377388356515},
    {9.275859612462006e-08, 1.3972514892585368}, {9.2198121223564955e-08, 1.4085881885780267},
    {9.1644378753753753e-08, 1.4199477442571542}, {9.1097248134328359e-08, 1.4313300646861933},
    {9.0556611646884276e-08, 1.4427350591678829}, {9.0022354351032447e-08, 1.4541626379029711},
    {8.9494364002932551e-08, 1.4656127119760725}, {8.8972530976676383e-08, 1.4770851933418312},
    {8.8456748188405798e-08, 1.4885799948113791}, {8.7946911023054749e-08, 1.5000970300390817},
    {8.7442917263610312e-08, 1.5116362135095651}, {8.6944667022792027e-08, 1.5231974605250165},
    {8.6452062677053828e-08, 1.534780687192749}, {8.5965008802816906e-08, 1.5463858104130253},
    {8.5483412114845939e-08, 1.5580127478671337}, {8.5007181406685237e-08, 1.5696614180057085},
    {8.4536227493074792e-08, 1.5813317400372906}, {8.4070463154269975e-08, 1.5930236339171189},
    {8.3609803082191781e-08, 1.6047370203361491}, {8.3154163828337872e-08, 1.6164718207102942},
    {8.2703463753387534e-08, 1.628227957169879}, {8.2257622978436662e-08, 1.640005352549305},
    {8.181656333780161e-08, 1.651803930376919}, {8.1380208333333331e-08, 1.6636236148650825},
    {8.0948483090185672e-08, 1.6754643309004338}, {8.0521314313984166e-08, 1.6873260040343416},
    {8.0098630249343831e-08, 1.6992085604735414}, {7.9680360639686685e-08, 1.7111119270709536},
    {7.9266436688311688e-08, 1.7230360313166773}, {7.8856791020671838e-08, 1.7349808013291561},
    {7.8451357647814904e-08, 1.7469461658465106}, {7.8050071930946298e-08, 1.7589320542180353},
    {7.7652870547073797e-08, 1.7709383963958545}, {7.7259691455696204e-08, 1.782965122926734},
    {7.6870473866498738e-08, 1.7950121649440469}, {7.6485158208020046e-08, 1.8070794541598838},
    {7.6103686097256856e-08, 1.8191669228573129}, {7.5726000310173697e-08, 1.8312745038827776},
    {7.5352044753086418e-08, 1.8434021306386361}, {7.4981764434889433e-08, 1.8555497370758336},
    {7.4615105440097799e-08, 1.8677172576867076}, {7.4252014902676401e-08, 1.8799046274979228},
    {7.3892440980629543e-08, 1.8921117820635309}, {7.3536332831325308e-08, 1.9043386574581558},
    {7.3183640587529971e-08, 1.9165851902702962}, {7.2834315334128882e-08, 1.9288513175957493},
    {7.2488309085510692e-08, 1.9411369770311484}, {7.2145574763593379e-08, 1.9534421066676118},
    {7.1806066176470582e-08, 1.9657666450845039}, {7.146973799765808e-08, 1.9781105313433041},
    {7.1136545745920746e-08, 1.9904737049815782}, {7.080644576566125e-08, 2.0028561060070569},
    {7.0479395207852193e-08, 2.0152576748918127}, {7.0155352011494252e-08, 2.0276783525665358},
    {6.9834274885583524e-08, 2.0401180804149068}, {6.9516123291571751e-08, 2.0525768002680631},
    {6.9200857426303857e-08, 2.0650544543991614}, {6.8888438205417601e-08, 2.0775509855180245},
    {6.8578827247191017e-08, 2.090066336765882}, {6.8271986856823265e-08, 2.1026004517101962},
    {6.7967880011135854e-08, 2.1151532743395718}, {6.7666470343680709e-08, 2.1277247490587494},
    {6.7367722130242826e-08, 2.1403148206836828}, {6.7071600274725275e-08, 2.152923434436691},
    {6.6778070295404812e-08, 2.1655505359416933}, {6.6487098311546847e-08, 2.1781960712195199},
    {6.6198651030368766e-08, 2.1908599866832938}, {6.5912695734341257e-08, 2.2035422291338911},
    {6.5629200268817204e-08, 2.216242745755471}, {6.534813302997859e-08, 2.2289614841110756},
    {6.5069462953091683e-08, 2.2416983921383005}, {6.479315950106157e-08, 2.2544534181450318},
    {6.4519192653276958e-08, 2.2672265108052514}, {6.4247532894736841e-08, 2.2800176191549038},
    {6.3978151205450737e-08, 2.2928266925878322}, {6.3711019050104378e-08, 2.3056536808517705},
    {6.3446108367983372e-08, 2.3184985340444029}, {6.3183391563147002e-08, 2.3313612026094801},
    {6.2922841494845362e-08, 2.3442416373329942}, {6.2664431468172487e-08, 2.3571397893394148},
    {6.2408135224948881e-08, 2.3700556100879768}, {6.2153926934826878e-08, 2.3829890513690297},
    {6.1901781186612575e-08, 2.3959400653004361}, {6.165167297979798e-08, 2.408908604324028},
    {6.1403577716297792e-08, 2.4218946212021115}, {6.1157471192384764e-08, 2.4348980690140283},
    {6.0913329590818358e-08, 2.4479189011527627}, {6.0671129473161028e-08, 2.4609570713216016},
    {6.0430847772277228e-08, 2.4740125335308418}, {6.0192461785009865e-08, 2.4870852420945457},
    {5.9955949165029465e-08, 2.5001751516273423}, {5.9721287915851269e-08, 2.5132822170412785},
};
// MF_POW43 tables end
#define MF_P43_Y (4.0f / 3.0f)
#define MF_P43_RUN (1.0 / 34359738368.0)    // 2^-35: the margin of a call
#define MF_P43_TRY (1.0 / 137438953472.0)   // 2^-37: the margin of the first try (mf_pow43_ok)
static int mf_pow43_live = 0;               // mf_pow43_on
// x^Y for the float whose bits are u, e = (u >> 23) - 63 being 0 .. 127 (x from 2^-64 up to 2^64)
static inline double mf_pow43_est(uint32_t u, uint32_t e) {
    const double* const c = MF_P43_C[(u >> 16) & 127u];
    const double r = (double)((int)(u & 0xffffu) - 32768) * c[0];
    const double r2 = r * r;
    const double s = r * (MF_P43_1 + r * MF_P43_2)
                     + (r2 * r) * ((MF_P43_3 + r * MF_P43_4) + r2 * MF_P43_5);
    return (c[1] * (1.0 + s)) * MF_P43_E[e];
}
// pow as the kernels call it with two floats
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline float mf_pow(float x, float y) {
    if (y == MF_P43_Y && mf_pow43_live) {
        uint32_t u;
        std::memcpy(&u, &x, sizeof u);
        const uint32_t e = (u >> 23) - 63u;
        if (e < 128u) {
            const double v = mf_pow43_est(u, e);
            const float lo = (float)(v * (1.0 - MF_P43_RUN)), hi = (float)(v * (1.0 + MF_P43_RUN));
            if (lo == hi) return lo;
        }
    }
    return std::pow(x, y);
}
// and with anything else (doubles in ACC and the double-precision builds): std::pow, as before
template <class A, class B>
static inline auto mf_pow(A a, B b) -> decltype(std::pow(a, b)) {
    return std::pow(a, b);
}
#define pow(a, b) mf_pow(a, b)
// 1 if this C library's powf gave the quick way's float for every one of n depths the narrower
// margin is sure of (exponents and mantissas drawn over the whole of the tables' range)
static int mf_pow43_try(uint32_t n, uint32_t seed) {
    float (*volatile lib)(float, float) = static_cast<float (*)(float, float)>(std::pow);
    uint32_t s = seed;
    for (uint32_t k = 0; k < n; k++) {
        s = s * 1664525u + 1013904223u;
        const uint32_t e = s >> 25;
        s = s * 1664525u + 1013904223u;
        const uint32_t u = ((e + 63u) << 23) | (s >> 9);
        const double v = mf_pow43_est(u, e);
        const float lo = (float)(v * (1.0 - MF_P43_TRY)), hi = (float)(v * (1.0 + MF_P43_TRY));
        if (lo != hi) continue;
        float x;
        std::memcpy(&x, &u, sizeof x);
        if (lib(x, MF_P43_Y) != lo) return 0;
    }
    return 1;
}
static int mf_pow43_ok() {
    static int ok = -1;
    if (ok < 0) ok = mf_pow43_try(65536u, 2463534242u);
    return ok;
}
extern "C" {
// v 1: the quick way on, if this C library's powf agrees with it (above); v 0: off; v < 0 only
// asks. Returns whether it is on. Off until it is called (backends.CpuBackend calls it). v 2 turns
// it on without the try: for the tests and the timing only, as the floats may then differ from
// this C library's.
int mf_pow43_on(int v) {
    if (v >= 0) mf_pow43_live = (v == 2 || (v == 1 && mf_pow43_ok() != 0)) ? 1 : 0;
    return mf_pow43_live;
}
}
#else
using std::pow;
#endif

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
struct mf_team;
// the team of the batch this thread is running (mf_batch below), or nullptr; and whether a
// dispatch of this thread has gone over the cores since the flag was last cleared
static thread_local mf_team* mf_team_cur = nullptr;
static thread_local bool mf_par_seen = false;
static inline int mf_team_cores(const mf_team* t);
// how many cores a dispatch uses; n > 0 sets it (DAMSAFETY_MF_THREADS), 0 only asks
extern "C" int mf_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
    return mf_team_cur != nullptr ? mf_team_cores(mf_team_cur) : omp_get_max_threads();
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
#if defined(_OPENMP)
// -- one team of threads for a batch of steps (Boann 17.1.5; speed only) -------------------------
// Until 17.1.5 every dispatch that went over the cores was an OpenMP parallel region of its own:
// the team of threads was started and joined two times a step in FV1, five in ACC, seven in DG2,
// 13,000 to 66,000 times in the first hour of a 150,000-cell valley flood. What that costs is the
// OpenMP runtime's affair:
//   - GCC's on Linux keeps its threads awake for a while between regions, and on a machine with
//     nothing else to do the cost is small. But every region waits for every thread of the team
//     at its start and at its end, so when something else wants the cores too (another program,
//     a second flood, more threads asked for than there are cores) each dispatch waits for a
//     thread the system has put aside: with two other programs busy on four cores ACC's kernels
//     took 18 to 46 s for a flood that takes 1.2 s.
//   - GCC's on Windows (MinGW-w64, which builds the Windows libraries) puts every thread to
//     sleep on a semaphore at the end of each region and wakes each one for the next. Made to
//     sleep likewise on Linux (OMP_WAIT_POLICY=passive), four cores ran ACC's kernels in 1.8 s
//     against 0.85 s, not much faster than one core (2.4 s); a PC with 16 cores ran the small
//     floods no faster than four cores did.
//
// mf_batch runs the steps of one batch inside ONE parallel region. The thread that was called
// (the master) runs the steps. The others wait in mf_team::work for a dispatch to be made known:
// they look at the job number in a short loop, give the core away between looks once that has
// lasted a while, and go to sleep when no job has come for MF_AWAKE_US (so a stretch of steps that
// needs one core does not keep the others hot, and a core is free for a thread of the team that
// the system put aside in the middle of a row). A dispatch over the cores is then: the master
// writes the job down (the row function, and each block's rows as mf_rows has them), raises the
// job number, wakes whoever sleeps, takes rows itself, and goes on when every row has been run.
// It waits for no thread to answer: a thread that comes late finds rows left to take or none.
//
// A row is taken by compare-and-swap on its block's counter, which holds the job number above the
// row number, so a thread that still believes in an earlier job cannot take a row of this one.
// The master makes a job known in this order: every counter to the new job number with no row to
// take, then the job's fields, then the counters' rows, then the job number itself. A thread runs
// a row only after its compare-and-swap found the counter as it had read it, and that can be only
// while the job whose fields it read is still open (tests/test_boann_cpu_team.py; the same code
// runs under the thread sanitizer in tests/cpu_team_tsan.cpp).
//
// A batch whose dispatches all stay on one core makes no team: the steps run as before until a
// dispatch has gone over the cores (or the batch before ended with its team at work), and the rest
// of the batch runs in the team. Which core runs a row changes no bit of any result, as before.
// mf_team_on(0) (DAMSAFETY_MF_TEAM=0) and a build with MF_NO_TEAM defined give every dispatch its
// own region again.
static inline void mf_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
static inline long long mf_now_us() {
    return (long long)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// how long a thread of the team stays awake with no job to do (microseconds): for the first
// quarter it only pauses the core, then it offers the core to whatever else is ready between looks
#ifndef MF_AWAKE_US
#define MF_AWAKE_US 200
#endif
// One wait: mf_waiter w; while (not there yet) { if (!w.spin()) break; }. spin() is false once
// the wait has lasted MF_AWAKE_US. The clock is read every 32nd look only, and not in the first 64.
struct mf_waiter {
    unsigned i = 0;
    long long t0 = 0;
    bool offer = false;
    bool spin() {
        ++i;
        if (i >= 64u && (i & 31u) == 0u) {
            const long long t = mf_now_us();
            if (t0 == 0) {
                t0 = t;
            } else if (t - t0 >= (long long)(MF_AWAKE_US)) {
                return false;
            } else if (4 * (t - t0) >= (long long)(MF_AWAKE_US)) {
                offer = true;
            }
        }
        if (offer) {
            sched_yield();
        } else {
            mf_pause();
        }
        return true;
    }
};
template <typename R> static void mf_row_call(void* c, uint y) { (*(R*)c)(y); }
// MF_JITTER() stands between the steps of the team's threads that must not get in each other's
// way. It is nothing, but for a test build with MF_TEAM_JITTER defined, in which a thread gives
// its core away there every few times or holds it a little longer, so that the orders of events
// that a real run meets once in a long while come up all the time (tests/test_boann_cpu_team.py).
#if defined(MF_TEAM_JITTER)
static inline void mf_jitter() {
    static thread_local uint x = 0;
    if (x == 0u) {
        x = (uint)(uintptr_t)&x | 1u;    // another sequence for every thread
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if ((x & 7u) == 0u) {
        sched_yield();
    } else if ((x & 255u) == 1u) {
        for (int i = 0; i < 3000; ++i) mf_pause();
    }
}
#define MF_JITTER() mf_jitter()
#else
#define MF_JITTER()
#endif

// what the teams of this library have done since it was loaded (mf_team_stat): teams made,
// dispatches a team ran, dispatches that made a region of their own, times a thread went to
// sleep, and of the teams that have ended: the rows of their dispatches, and how many of those a
// thread other than the master ran
static long long mf_team_n[6];
static int mf_team_want = 1;             // mf_team_on
// the sleepers of every team of this library wait here (a wake-up meant for another team's is
// harmless: each looks at its own team's job number again)
static pthread_mutex_t mf_team_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mf_team_cv = PTHREAD_COND_INITIALIZER;

struct mf_team {
    struct alignas(64) cur_t {   // one block of rows, a cache line of its own (two blocks' rows
        uint64_t state;          // are never counted on one). state: (job << 32) | the next row
        uint end;                // the row after the block's last
    };
    cur_t cur[MF_MAX_BLOCKS];
    void (*row)(void*, uint) = nullptr;   // the job: row(ctx, y) runs row y of the dispatch
    void* ctx = nullptr;
    int cores = 1;           // the team's threads as asked for: the blocks of every job, and of a
                             // plan made while the team lasts (mf_threads). Set before it starts.
    // the master's notes, on a line that no other thread reads: a dispatch went over this team,
    // the rows of its dispatches in all, and those of them that the other threads ran
    alignas(64) bool worked = false;
    long long nrows = 0;
    long long others = 0;
    alignas(64) uint job = 0;            // the number of the job last made known; 0: none yet
    alignas(64) long long left = 0;      // rows of that job not yet run
    alignas(64) int quit = 0;            // the batch is over
    alignas(64) int asleep = 0;          // threads of the team that sleep, or are about to
    alignas(64) char last = 0;

    // rows of job j for the thread that begins at block t, until it finds none to take; returns
    // how many it ran
    long long sweep(uint j, int t) {
        void (*const f)(void*, uint) = __atomic_load_n(&row, __ATOMIC_RELAXED);
        void* const c = __atomic_load_n(&ctx, __ATOMIC_RELAXED);
        const int n = cores;
        long long did = 0;
        bool open = true;
        MF_JITTER();
        for (int k = 0; open && k < n; ++k) {     // its own block, then what is left of the others
            cur_t& b = cur[(t + k) % n];
            for (;;) {
                uint64_t s = __atomic_load_n(&b.state, __ATOMIC_ACQUIRE);
                if ((uint)(s >> 32) != j) {
                    open = false;                 // the job is over: the counters are a later one's
                    break;
                }
                MF_JITTER();
                // (the end is read in the order that shows a thread the counter closed before it
                // can show it a later job's end: so the compare-and-swap below fails for a thread
                // that read the end of a job after its own)
                if ((uint)s >= __atomic_load_n(&b.end, __ATOMIC_ACQUIRE)) {
                    break;                        // (a block that is through is only read)
                }
                MF_JITTER();
                if (__atomic_compare_exchange_n(&b.state, &s, s + 1u, false, __ATOMIC_ACQ_REL,
                                                __ATOMIC_RELAXED)) {
                    f(c, (uint)s);
                    ++did;
                }
            }
        }
        if (did != 0) {
            __atomic_fetch_sub(&left, did, __ATOMIC_ACQ_REL);
        }
        return did;
    }
    // wakes the threads of the team that sleep, after job or quit has changed. They raise asleep
    // before they look at job and quit for the last time, and the master looks at asleep after it
    // has changed one of them, all four in the strictest order: one side always sees the other.
    void wake() {
        if (__atomic_load_n(&asleep, __ATOMIC_SEQ_CST) != 0) {
            pthread_mutex_lock(&mf_team_mu);
            pthread_cond_broadcast(&mf_team_cv);
            pthread_mutex_unlock(&mf_team_mu);
        }
    }
    // The master: one dispatch of hgt rows over the team; f(c, y) runs row y. Block k is rows
    // cut[k] to cut[k + 1] - 1 of the plan when cuts (a plan of `cores` blocks), else the k-th of
    // `cores` pieces of equal height. (One copy of this a library, not one for every kernel.)
    __attribute__((noinline)) void run(const mf_plan* pl, bool cuts, uint hgt,
                                       void (*f)(void*, uint), void* c) {
        const uint j = job + 1u;                  // (only the master writes job)
        const int n = cores;
        for (int k = 0; k < n; ++k) {
            __atomic_store_n(&cur[k].state, ((uint64_t)j << 32) | 0xffffffffull, __ATOMIC_RELEASE);
        }
        // no thread can take a row now, whatever job it believes in: the job's fields may change
        MF_JITTER();
        __atomic_store_n(&row, f, __ATOMIC_RELAXED);
        __atomic_store_n(&ctx, c, __ATOMIC_RELAXED);
        long long total = 0;
        for (int k = 0; k < n; ++k) {
            uint a = cuts ? pl->cut[k] : (uint)((size_t)hgt * k / n);
            uint e = cuts ? pl->cut[k + 1] : (uint)((size_t)hgt * (k + 1) / n);
            a = a < hgt ? a : hgt;
            e = e < hgt ? e : hgt;
            if (e < a) e = a;
            total += e - a;
            __atomic_store_n(&cur[k].end, e, __ATOMIC_RELEASE);
            MF_JITTER();
            __atomic_store_n(&cur[k].state, ((uint64_t)j << 32) | a, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&left, total, __ATOMIC_RELEASE);
        MF_JITTER();
        __atomic_store_n(&job, j, __ATOMIC_SEQ_CST);          // the job is known from here
        MF_JITTER();
        wake();
        worked = true;
        __atomic_fetch_add(&mf_team_n[1], 1, __ATOMIC_RELAXED);
        nrows += total;
        others += total - sweep(j, 0);
        mf_waiter w;
        while (__atomic_load_n(&left, __ATOMIC_ACQUIRE) != 0) {
            if (!w.spin()) {
                sched_yield();                    // rows that other threads are still in: the
            }                                     // master never sleeps, it only offers its core
        }
        MF_JITTER();
    }
    // a thread of the team other than the master, until the batch is over
    void work(int t) {
        uint seen = 0;
        mf_waiter w;
        for (;;) {
            const uint j = __atomic_load_n(&job, __ATOMIC_ACQUIRE);
            if (j != seen) {
                seen = j;
                MF_JITTER();
                sweep(j, t);
                w = mf_waiter();
                continue;
            }
            if (__atomic_load_n(&quit, __ATOMIC_ACQUIRE) != 0) {
                return;
            }
            if (w.spin()) {
                continue;
            }
            // no job for a while: sleep until the master makes one known or ends the batch
            pthread_mutex_lock(&mf_team_mu);
            MF_JITTER();
            __atomic_fetch_add(&asleep, 1, __ATOMIC_SEQ_CST);
            __atomic_fetch_add(&mf_team_n[3], 1, __ATOMIC_RELAXED);
            MF_JITTER();
            while (__atomic_load_n(&job, __ATOMIC_SEQ_CST) == seen &&
                   __atomic_load_n(&quit, __ATOMIC_SEQ_CST) == 0) {
                MF_JITTER();
                pthread_cond_wait(&mf_team_cv, &mf_team_mu);
            }
            __atomic_fetch_sub(&asleep, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&mf_team_mu);
            w = mf_waiter();
        }
    }
    void stop() {
        MF_JITTER();
        __atomic_store_n(&quit, 1, __ATOMIC_SEQ_CST);
        MF_JITTER();
        wake();
        __atomic_fetch_add(&mf_team_n[4], nrows, __ATOMIC_RELAXED);
        __atomic_fetch_add(&mf_team_n[5], others, __ATOMIC_RELAXED);
    }
};
static inline int mf_team_cores(const mf_team* t) { return t->cores; }
// the batch before this one, on this thread, ended with its team at work
static thread_local bool mf_team_hint = false;

extern "C" {
// v = 0: every dispatch makes its own region, as before 17.1.5; 1: the batch team (the default);
// a negative v only asks. Returns what holds.
int mf_team_on(int v) {
    if (v >= 0) {
        __atomic_store_n(&mf_team_want, v != 0 ? 1 : 0, __ATOMIC_RELAXED);
    }
    return __atomic_load_n(&mf_team_want, __ATOMIC_RELAXED);
}
// tests: 0 teams made, 1 dispatches a team ran, 2 dispatches that made a region of their own,
// 3 times a thread of a team went to sleep, 4 rows of the dispatches of the teams that have ended,
// 5 those of them that a thread other than the master ran; all since the library was loaded
long long mf_team_stat(int what) {
    return what >= 0 && what < 6 ? __atomic_load_n(&mf_team_n[what], __ATOMIC_RELAXED) : -1;
}
}
#else
extern "C" {
int mf_team_on(int) { return 0; }
long long mf_team_stat(int) { return 0; }
}
#endif

// step(s) for s = 0 to nsteps - 1: the steps of one batch, in one team of threads once a dispatch
// wants the cores (above). Without OpenMP, on one core, with the team switched off (mf_team_on) or
// in a build with MF_NO_TEAM defined: the plain loop.
template <typename S> static inline void mf_batch(int nsteps, S&& step) {
    int s = 0;
#if defined(_OPENMP) && !defined(MF_NO_TEAM)
    int n = mf_team_cur == nullptr && mf_team_on(-1) != 0 ? omp_get_max_threads() : 1;
    if (n > MF_MAX_BLOCKS) n = MF_MAX_BLOCKS;
    if (n > 1) {
        mf_par_seen = mf_team_hint;
        for (; s < nsteps && !mf_par_seen; ++s) {
            step(s);                     // no dispatch has wanted the cores yet
        }
        mf_team_hint = mf_par_seen;      // (for a batch that ends here: the next one begins in a team)
        if (s < nsteps) {
            mf_team team;
            team.cores = n;
            __atomic_fetch_add(&mf_team_n[0], 1, __ATOMIC_RELAXED);
            MF_PRAGMA(omp parallel num_threads(n))
            {
                const int t = omp_get_thread_num();
                if (t == 0) {
                    mf_team_cur = &team;
                    for (; s < nsteps; ++s) {
                        step(s);
                    }
                    mf_team_cur = nullptr;
                    team.stop();
                } else {
                    team.work(t);
                }
            }
            mf_team_hint = team.worked;
        }
    }
#endif
    for (; s < nsteps; ++s) {
        step(s);
    }
}

// One run of a row's threads: the drivers' loop over them, with its kernel and everything the
// kernel calls built into this one function, which begins on a cache line of its own.
// The compiler built the helpers in of its own accord, but only while its allowance for the growth
// of a file lasted (GCC: 40 % over the file's size, handed out call by call). With the batch team
// in the file, four of ACC's helpers (the friction among them) stayed behind as calls and ACC
// lost 3 to 4 % on one core; and FV1, FV2 and DG2 had been calling their Riemann solver, their
// slopes and their surface reconstruction that way all along. `flatten` takes the allowance out
// of it: a helper is built in however large the file grows. A driver keeps a helper of rare cells
// a call by marking it noinline after the kernel source (cpu_kernels_acc9.cpp). The line of its
// own does the same for where the loop lands in memory: a loop that moved by a few bytes when
// code was added elsewhere ran up to 1 % slower or faster. Which instructions run is the
// compiler's matter alone: no bit of any result moves. (GCC; another compiler sees a plain inline
// call, as before.)
#if defined(__GNUC__) && !defined(__clang__)
#define MF_SPAN __attribute__((noinline, flatten, aligned(64)))
#else
#define MF_SPAN inline
#endif
template <typename F> static MF_SPAN void mf_span(F& span, uint y, uint x0, uint x1) {
    span(y, x0, x1);
}

// span(y, x0, x1) runs the kernel on threads x0 to x1 - 1 of row y. pl: the plan for the marks
// now drawn, for a dispatch over the window's cell grid or its face grid; nullptr: every thread
// of every row, the rows in blocks of equal height.
template <typename F> static inline void mf_rows(const mf_plan* pl, uint w, uint hgt, F&& span) {
    if (pl != nullptr && ((size_t)hgt > pl->cls.size() || w > pl->wc + 1u)) {
        pl = nullptr;    // a grid larger than the plan's: every thread (the kernels return where off)
    }
    auto row = [&](uint y) {
        if (pl == nullptr) {
            mf_span(span, y, 0u, w);
            return;
        }
        const uint c = pl->cls[y];
        for (uint i = pl->off[c]; i < pl->off[c + 1u]; i += 2u) {
            const uint x1 = pl->sp[i + 1u] < w ? pl->sp[i + 1u] : w;
            if (pl->sp[i] < x1) mf_span(span, y, pl->sp[i], x1);
        }
    };
#if defined(_OPENMP)
    mf_team* const team = mf_team_cur;
    int nb = team != nullptr ? team->cores : omp_get_max_threads();
    const bool par = pl != nullptr ? pl->called >= (size_t)MF_PAR_CELLS
                                   : (size_t)w * hgt >= (size_t)MF_PAR_CELLS_ALL;
    if (nb > 1 && hgt > 1 && par) {
        if (nb > MF_MAX_BLOCKS) nb = MF_MAX_BLOCKS;
        mf_par_seen = true;
        if (team != nullptr) {           // the batch's team (mf_batch): no region of its own
            team->run(pl, pl != nullptr && pl->cut.size() == (size_t)nb + 1u, hgt,
                      &mf_row_call<decltype(row)>, (void*)&row);
            return;
        }
        __atomic_fetch_add(&mf_team_n[2], 1, __ATOMIC_RELAXED);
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
// Test hook (tests/test_boann_cpu_team.py): `rounds` batches of `steps` steps, each step one
// dispatch of w x hgt threads as mf_rows_selftest makes it (kind, marks, wc, wr, ts, c0, r0, nc,
// plan: see there; plan 2 and 3: a plan cut for one core more and for one core fewer than the team
// has, whose blocks a team must not take), all through mf_batch, so in a team where one is made.
// The dispatches are of two kinds, taken in turn, as a step's kernels are: a thread of the first,
// third, ... dispatch of a batch adds 1 to its count in calls, a thread of the others adds 3 (a
// row of one kind run as the other would show). Then the thread keeps its core busy for a while
// that differs from thread to thread (work: the longest, in pauses of the core; every 61st thread
// gives its core away first), so the rows end in a different order every time. With work 0 there
// is no such while: a dispatch is over in a moment, and a thread that came late to it is still
// looking through its counters when the next is made known. After each dispatch the master checks
// that every thread the marks allow has had exactly that dispatch's number added and no other
// thread anything; between steps it idles for `idle` microseconds, in which the team's other
// threads may go to sleep. Returns the counts found wrong (0 when every dispatch called what it
// had to), or -1 for a window with no cells.
static inline void mf_team_selftest_busy(uint y, uint x, uint salt, int work) {
    uint v = (y * 2654435761u + x * 40503u + salt) * 2246822519u;
    v ^= v >> 15;
#if defined(_OPENMP)
    if (work > 0 && v % 61u == 0u) sched_yield();
    for (uint i = work > 0 ? v % (uint)work : 0u; i != 0u; --i) mf_pause();
#else
    (void)v;
#endif
}
extern "C" long long mf_team_selftest(int kind, const uint* marks, uint wc, uint wr, uint ts, uint c0,
                                      uint r0, uint nc, uint w, uint hgt, int plan, uint* calls,
                                      int rounds, int steps, int work, int idle) {
    if (wc == 0u || wr == 0u || ts == 0u) return -1;
    const uint ntx = (wc + ts - 1u) / ts, nty = (wr + ts - 1u) / ts;
    uint tsh = 0;
    while ((1u << tsh) < ts) ++tsh;
    long long bad = 0;
    uint done = 0;
    for (int r = 0; r < rounds; ++r) {
        mf_plan pl;
        mf_batch(steps, [&](int s) {
            if (s == 0) {                // (the plan is made in the batch, with the team's cores)
                int blocks = mf_threads(0) + (plan == 2 ? 1 : plan == 3 ? -1 : 0);
                if (blocks < 1) blocks = 1;
                if (kind == 0) {
                    pl.build(marks, ntx, nty, ts, wc, wr, blocks);
                } else {
                    pl.build_grid(marks, nc, tsh, c0, r0, wc, wr, blocks);
                }
            }
            const uint salt = (uint)r * 7919u + (uint)s * 104729u;
            if ((s & 1) == 0) {
                mf_rows(plan != 0 ? &pl : nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
                    for (uint x = x0; x < x1; ++x) {
                        __atomic_fetch_add(&calls[(size_t)y * w + x], 1u, __ATOMIC_RELAXED);
                        mf_team_selftest_busy(y, x, salt, work);
                    }
                });
                done += 1u;
            } else {
                mf_rows(plan != 0 ? &pl : nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
                    for (uint x = x0; x < x1; ++x) {
                        mf_team_selftest_busy(y, x, salt, work);
                        __atomic_fetch_add(&calls[(size_t)y * w + x], 3u, __ATOMIC_RELAXED);
                    }
                });
                done += 3u;
            }
            for (uint y = 0; y < hgt; ++y) {
                for (uint x = 0; x < w; ++x) {
                    const bool on = plan == 0 ? true : kind == 0
                        ? mf_tile_runs(marks, ntx, nty, ts, x / ts < ntx ? x / ts : ntx - 1u, y)
                        : marks[(size_t)((r0 + y) >> tsh) * nc + ((c0 + x) >> tsh)] != 0u;
                    if (__atomic_load_n(&calls[(size_t)y * w + x], __ATOMIC_RELAXED) != (on ? done : 0u)) {
                        ++bad;
                    }
                }
            }
#if defined(_OPENMP)
            if (idle > 0) {
                const long long t0 = mf_now_us();
                while (mf_now_us() - t0 < (long long)idle) mf_pause();
            }
#endif
        });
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
