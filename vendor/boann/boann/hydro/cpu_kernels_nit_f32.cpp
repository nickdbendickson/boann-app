// CPU build of kernels_nit.metal in single precision (nreal = float), the arithmetic the Metal GPU
// runs: used to test the GPU path's precision where there is no Mac. The same text as
// cpu_kernels_nit.cpp but for this one define (a copy, not an #include, so the build cache, which
// hashes the kernel, shim and this file, sees every change).
#define NIT_REAL float
#include "mf_shim.h"
#ifndef NIT_REAL
#define NIT_REAL double
#endif
#include "kernels_nit.metal"

typedef void (*nit_kernel)(const nreal*, const nreal*, const nreal*, const nreal*, const nreal*,
                           nreal*, nreal*, nreal*, nreal*, nreal*, const uchar*, nreal*,
                           const uint*, const nreal*, const uint*, const uint*, const uint*,
                           const uint*, nreal*, const uint*, const nreal*, const nreal*,
                           const uint*, nreal*, nreal*, nreal*, nreal*, nreal*, nreal*,
                           nreal*, const Params&, uint2);

template <nit_kernel K>
static void nit_dispatch(void** b, const Params& p, uint w, uint hgt) {
    MF_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        for (uint x = 0; x < w; ++x) {
            uint2 g = {x, y};
            K((const nreal*)b[0], (const nreal*)b[1], (const nreal*)b[2], (const nreal*)b[3],
              (const nreal*)b[4], (nreal*)b[5], (nreal*)b[6], (nreal*)b[7], (nreal*)b[8],
              (nreal*)b[9], (const uchar*)b[10], (nreal*)b[11], (const uint*)b[12],
              (const nreal*)b[13], (const uint*)b[14], (const uint*)b[15], (const uint*)b[16],
              (const uint*)b[17], (nreal*)b[18], (const uint*)b[19], (const nreal*)b[20],
              (const nreal*)b[21], (const uint*)b[22], (nreal*)b[23], (nreal*)b[24],
              (nreal*)b[25], (nreal*)b[26], (nreal*)b[27], (nreal*)b[28], (nreal*)b[29], p, g);
        }
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int nit_real_size(void) { return (int)sizeof(nreal); }

int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    uint fw = p.nx + 1u, fh = p.ny + 1u;
    for (int s = 0; s < nsteps; ++s) {
        nit_dispatch<k_begin_nit>(b, p, 1, 1);
        if (((nreal*)b[23])[C_DT] <= 0) break;
        nit_dispatch<k_faces_nit>(b, p, fw, fh);
        nit_dispatch<k_limit_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_scale_nit>(b, p, fw, fh);
        if (p.n_culv != 0u) nit_dispatch<k_draw_nit>(b, p, 1, 1);
        nit_dispatch<k_cont_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_point_nit>(b, p, 1, 1);
        nit_dispatch<k_eta_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_track_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_rows_nit>(b, p, 1, p.ny);
        nit_dispatch<k_end_nit>(b, p, 1, 1);
    }
    return 0;
}
}
