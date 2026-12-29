// CPU build of kernels_accq.metal (the quadtree ACC, Boann quadtree phase Q5), float64: the
// reference and the CPU engine. Each kernel runs once per "thread" in the order a GPU runs one
// step's dispatches; every total is summed per row, then in row order, so a run is the same bit
// for bit on any number of cores. backends.CpuBackend compiles it at first use.
#include <algorithm>
#include "mf_shim.h"
// rows of one dispatch across the cores, a few at a time (as cpu_kernels_acc9.cpp); the totals'
// order is fixed by the row accumulators, not by which core ran a row
#if defined(_OPENMP)
#define AQ_PAR_FOR MF_PRAGMA(omp parallel for schedule(dynamic, 2) if (hgt > 1 && (size_t)w * hgt >= 4096))
#else
#define AQ_PAR_FOR
#endif
#define A9_F64 1
#include "kernels_accq.metal"

typedef void (*AqKernel)(const real*, const real*, const uchar*, real*, real*, real*, real*,
                         real*, real*, real*, real*, real*, real*, real*, const uint*,
                         const uint*, const uint*, const real*, real*, uint*, real*, real*,
                         const real*, const uint*, const uint*, const real*, const real*,
                         const uint*, const uint*, uint*, const Params&, uint2);

template <AqKernel K>
static void aq_dispatch(void** b, const Params& p, uint w, uint hgt) {
    AQ_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            uint2 g = {x, y};
            K((const real*)b[0], (const real*)b[1], (const uchar*)b[2], (real*)b[3], (real*)b[4],
              (real*)b[5], (real*)b[6], (real*)b[7], (real*)b[8], (real*)b[9], (real*)b[10],
              (real*)b[11], (real*)b[12], (real*)b[13], (const uint*)b[14], (const uint*)b[15],
              (const uint*)b[16], (const real*)b[17], (real*)b[18], (uint*)b[19], (real*)b[20],
              (real*)b[21], (const real*)b[22], (const uint*)b[23], (const uint*)b[24],
              (const real*)b[25], (const real*)b[26], (const uint*)b[27], (const uint*)b[28], (uint*)b[29], p,
              g);
        }
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int a9_real_size(void) { return (int)sizeof(real); }

// n steps of the plan in acc9_backend._accq_plan (mode 0), the t = 0 sample (mode 1), or the end
// of the last step (mode 2)
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const uint gw = p.gw > 0u ? p.gw : 1u;
    const uint hf = (p.nf + gw - 1u) / gw, hc = (p.nc + gw - 1u) / gw;
    if (p.mode == 1u || p.mode == 3u) {      // 3: the level edges' wave speed before a batch
        aq_dispatch<k_obs>(b, p, gw, hc);
        aq_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    if (p.mode == 2u) {
        aq_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    for (int s = 0; s < nsteps; ++s) {
        aq_dispatch<k_head>(b, p, 1, 1);
        aq_dispatch<k_faces>(b, p, gw, hf);
        aq_dispatch<k_scale>(b, p, gw, hc);
        aq_dispatch<k_fscale>(b, p, gw, hf);
        if (p.n_culv != 0u) aq_dispatch<k_draw>(b, p, 1, 1);
        aq_dispatch<k_cont>(b, p, gw, hc);
        aq_dispatch<k_obs>(b, p, gw, hc);
    }
    return 0;
}
}
