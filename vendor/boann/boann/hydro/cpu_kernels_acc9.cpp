// CPU build of kernels_acc9.metal (float64: the reference and the CPU engine).
// Each kernel is called once per "thread" in the order a GPU runs the dispatches of one step;
// rows of a dispatch are spread over the cores with OpenMP (mf_shim.h). Every total the kernels
// make is summed per row and then in row order (kernels_acc9.metal, k_end), so the result is the
// same bit for bit on any number of cores. backends.CpuBackend compiles this file at first use.
#include <algorithm>
#include "mf_shim.h"
// rows of one dispatch across the cores, handed out a few at a time: the wet rows (the work) sit
// together, so equal static blocks would leave most cores idle. Row order of the totals is fixed
// by the row accumulators, not by which core ran a row.
#if defined(_OPENMP)
#define A9_PAR_FOR MF_PRAGMA(omp parallel for schedule(dynamic, 2) if (hgt > 1 && (size_t)w * hgt >= 4096))
#else
#define A9_PAR_FOR
#endif
#define A9_F64 1
#include "kernels_acc9.metal"

template <void (*K)(const double*, const double*, const uchar*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, const uint*, const uint*, const uint*, const double*, const uint*, const uint*, double*, uint*, double*, uint*, double*, const Params&, uint2)>
static void a9_dispatch(void** b, const Params& p, uint w, uint hgt) {
    A9_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            uint2 g = {x, y};
            K((const double*)b[0], (const double*)b[1], (const uchar*)b[2], (double*)b[3], (double*)b[4], (double*)b[5], (double*)b[6], (double*)b[7], (double*)b[8], (double*)b[9], (double*)b[10], (double*)b[11], (double*)b[12], (double*)b[13], (double*)b[14], (double*)b[15], (const uint*)b[16], (const uint*)b[17], (const uint*)b[18], (const double*)b[19], (const uint*)b[20], (const uint*)b[21], (double*)b[22], (uint*)b[23], (double*)b[24], (uint*)b[25], (double*)b[26], p, g);
        }
    }
}

// the same, leaving out the tiles k_tiles did not mark for this step (the dry-tile skip): the
// kernels would return at once there, so this changes the time only, not a bit of the result
template <void (*K)(const double*, const double*, const uchar*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, const uint*, const uint*, const uint*, const double*, const uint*, const uint*, double*, uint*, double*, uint*, double*, const Params&, uint2)>
static void a9_dispatch_run(void** b, const Params& p, uint w, uint hgt) {
    const uint* tile = (const uint*)b[25];
    const uint nc = a9_tcols(p);
    const uint* run = tile + a9_trows(p) * nc;
    A9_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        const uint* rr = run + ((p.r0 + y) >> A9_TSH) * nc;
        uint x = 0;
        while (x < w) {
            uint c = p.c0 + x;
            uint xe = std::min(w, x + (A9_TS - (c & (A9_TS - 1u))));   // end of this tile
            if (rr[c >> A9_TSH] != 0u) {
                for (; x < xe; ++x) {
                    uint2 g = {x, y};
                    K((const double*)b[0], (const double*)b[1], (const uchar*)b[2], (double*)b[3], (double*)b[4], (double*)b[5], (double*)b[6], (double*)b[7], (double*)b[8], (double*)b[9], (double*)b[10], (double*)b[11], (double*)b[12], (double*)b[13], (double*)b[14], (double*)b[15], (const uint*)b[16], (const uint*)b[17], (const uint*)b[18], (const double*)b[19], (const uint*)b[20], (const uint*)b[21], (double*)b[22], (uint*)b[23], (double*)b[24], (uint*)b[25], (double*)b[26], p, g);
                }
            }
            x = xe;
        }
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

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
    for (int s = 0; s < nsteps; ++s) {
        a9_dispatch<k_head>(b, p, 1, 1);
        a9_dispatch<k_tiles>(b, p, ((p.c0 + p.wc) >> A9_TSH) - (p.c0 >> A9_TSH) + 1,
                             ((p.r0 + p.wr) >> A9_TSH) - (p.r0 >> A9_TSH) + 1);
        if (p.ndep != 0u) a9_dispatch<k_ndep>(b, p, p.wc, p.wr);   // Boann 14.6.0 (_plan)
        a9_dispatch_run<k_faces>(b, p, p.wc + 1, p.wr + 1);
        a9_dispatch_run<k_scale>(b, p, p.wc, p.wr);
        if (p.n_culv != 0u) a9_dispatch<k_draw>(b, p, 1, 1);
        a9_dispatch_run<k_update>(b, p, p.wc, p.wr);
        a9_dispatch_run<k_obs>(b, p, p.wc, p.wr);
    }
    return 0;
}
}
