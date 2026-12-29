// CPU build of kernels_fvq.metal (the quadtree FV1, Boann quadtree phase Q2): the same kernel
// source, called once per "thread" in the order the GPU runs the dispatches of one step.
// backends.CpuBackend compiles it with the system C++ compiler and calls mf_run_batch.
#include <algorithm>
#include "mf_shim.h"
#include "kernels_fvq.metal"

typedef void (*FvqKernel)(const float*, const float*, float*, float*, float*, float*, float*,
                          float*, float*, float*, const float*, const uint*, const uint*,
                          const uint*, const float*, const float*, uint*, uint*, float*, float*,
                          float*, float*, const uint*, const uint*, const uint*, const float*,
                          const float*, const uint*, const uint*, uint*,
                          const Params&, uint2);

template <FvqKernel K>
static void mf_dispatch(void** b, const Params& p, uint w, uint hgt) {
    MF_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            uint2 g = {x, y};
            K((const float*)b[0], (const float*)b[1], (float*)b[2], (float*)b[3], (float*)b[4],
              (float*)b[5], (float*)b[6], (float*)b[7], (float*)b[8], (float*)b[9],
              (const float*)b[10], (const uint*)b[11], (const uint*)b[12], (const uint*)b[13],
              (const float*)b[14], (const float*)b[15], (uint*)b[16], (uint*)b[17],
              (float*)b[18], (float*)b[19], (float*)b[20], (float*)b[21], (const uint*)b[22],
              (const uint*)b[23], (const uint*)b[24], (const float*)b[25], (const float*)b[26],
              (const uint*)b[27], (const uint*)b[28], (uint*)b[29], p, g);
        }
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

// n steps; the same dispatch order as backends._fvq_plan
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const uint nsh = mf_share_cells((const uint*)b[11], (const float*)b[15], p);
    const uint gw = p.gw > 0u ? p.gw : 1u;
    const uint hf = (p.nf + gw - 1u) / gw, hc = (p.nc + gw - 1u) / gw;
    for (int s = 0; s < nsteps; ++s) {
        mf_dispatch<k_begin_fvq>(b, p, 1, 1);
        if (p.n_culv != 0u) mf_dispatch<k_culv_plan_fvq>(b, p, 1, 1);
        mf_dispatch<k_faces_fvq>(b, p, gw, hf);
        if (nsh != 0u) {                       // links that share cells
            mf_dispatch<k_culv_room_fvq>(b, p, nsh, 1);
            mf_dispatch<k_culv_draw_fvq>(b, p, 1, 1);
            mf_dispatch<k_culv_book_fvq>(b, p, p.n_culv, 1);
        }
        mf_dispatch<k_cont_fvq>(b, p, gw, hc);
        mf_dispatch<k_end_fvq>(b, p, 1, 1);
    }
    return 0;
}
}
