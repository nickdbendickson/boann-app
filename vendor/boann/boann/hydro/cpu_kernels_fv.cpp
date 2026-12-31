// CPU build of kernels_fv.metal: the same shock-capturing kernel source, called once per "thread"
// in the order the GPU would run the dispatches of one step. backends.CpuBackend compiles this
// file with the system C++ compiler at first use and calls mf_run_batch through ctypes.
// the standard headers come before the shim: it defines kernel / device as empty macros
#include <algorithm>
#include "mf_shim.h"
#include "kernels_fv.metal"

// the kernel is a template argument, so the compiler inlines it into the loop.
// fxs / fys (the thin-film face bed terms, Boann 9.0.0) are buffers 24 and 25; tseed / ton (uint)
// are the dry-tile skip, buffers 26 and 27; Params is bound at 28.
// ton: the dry-tile skip's marks (mf_run_batch_tiles), for a kernel that does nothing outside the
// marked tiles and the faces beside them (mf_on, mf_face_x, mf_face_y). The threads of every other
// tile are then not called at all (mf_tile_runs, mf_shim.h): they would return at once, and take
// part in the totals with zeros only, so this changes the time and not a bit of the result.
// nullptr: every thread, as the GPU dispatches them.
template <void (*K)(const float*, const float*, float*, float*, float*, float*, float*, float*,
                    float*, float*, const uchar*, const uint*, const uint*, const uint*,
                    const float*, const float*, uint*, uint*, float*, float*, float*, float*,
                    float*, float*, float*, float*, uint*, uint*, const Params&, uint2)>
static void mf_dispatch(void** b, const Params& p, uint w, uint hgt, const uint* ton = nullptr) {
    const uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE, nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    MF_PAR_FOR
    for (uint y = 0; y < hgt; ++y) {
        for (uint x0 = 0, x1 = w; x0 < w; x0 = x1) {
            x1 = w;
            if (ton != nullptr) {                  // one tile's columns of this row
                uint tx = x0 / MF_TILE;
                x1 = tx + 1u < ntx ? (tx + 1u) * MF_TILE : w;
                if (!mf_tile_runs(ton, ntx, nty, MF_TILE, tx, y)) {
                    continue;
                }
            }
            for (uint x = x0; x < x1; ++x) {
                uint2 g = {x, y};
                K((const float*)b[0], (const float*)b[1], (float*)b[2], (float*)b[3],
                  (float*)b[4], (float*)b[5], (float*)b[6], (float*)b[7], (float*)b[8],
                  (float*)b[9], (const uchar*)b[10], (const uint*)b[11], (const uint*)b[12],
                  (const uint*)b[13], (const float*)b[14], (const float*)b[15], (uint*)b[16],
                  (uint*)b[17], (float*)b[18], (float*)b[19], (float*)b[20], (float*)b[21],
                  (float*)b[22], (float*)b[23], (float*)b[24], (float*)b[25], (uint*)b[26],
                  (uint*)b[27], p, g);
            }
        }
    }
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

// n steps on the window in p; the same dispatch order as the Metal backend's FV plan
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const uint nsh = mf_share_cells((const uint*)b[11], (const float*)b[15], p);
    for (int s = 0; s < nsteps; ++s) {
        mf_dispatch<k_begin_fv>(b, p, 1, 1);
        if (p.n_culv != 0u) {
            mf_dispatch<k_culv_rate>(b, p, p.n_culv, 1);
            mf_dispatch<k_culv_apply>(b, p, 1, 1);
        }
        if (p.ndep != 0u) mf_dispatch<k_ndep_fv>(b, p, p.wc, p.wr);   // Boann 14.6.0 (_fv_plan)
        mf_dispatch<k_faces_fv>(b, p, p.wc + 1, p.wr + 1);
        if (nsh != 0u) {                       // links that share cells
            mf_dispatch<k_culv_room>(b, p, nsh, 1);
            mf_dispatch<k_culv_draw>(b, p, 1, 1);
            mf_dispatch<k_culv_book>(b, p, p.n_culv, 1);
        }
        mf_dispatch<k_cont_fv>(b, p, p.wc, p.wr);
        mf_dispatch<k_end_fv>(b, p, 1, 1);
    }
    return 0;
}

// mf_run_batch with the GPU's dry-tile skip (kernels_fv.metal MF_TILE). The host sets st[S_TILES].
// ton is buffer 27. Returns the window cells the marked tiles held, summed over the steps.
long long mf_run_batch_tiles(void** b, const Params* pp, int nsteps, int chunk) {
    const Params& p = *pp;
    const uint nsh = mf_share_cells((const uint*)b[11], (const float*)b[15], p);
    const uint ntx = (p.wc + MF_TILE - 1u) / MF_TILE, nty = (p.wr + MF_TILE - 1u) / MF_TILE;
    const uint* ton = (const uint*)b[27];
    long long run = 0;
    size_t cells = (size_t)p.wr * p.wc;
    if (chunk < 1) chunk = nsteps > 0 ? nsteps : 1;
    for (int s = 0; s < nsteps; ++s) {
        if (s % chunk == 0) {
            mf_dispatch<k_tclear_fv>(b, p, ntx, nty);
            mf_dispatch<k_tseed_fv>(b, p, p.wc, p.wr);
            mf_dispatch<k_tgrow_fv>(b, p, ntx, nty);
            cells = 0;
            for (uint ty = 0; ty < nty; ++ty) {
                for (uint tx = 0; tx < ntx; ++tx) {
                    if (ton[ty * ntx + tx] != 0u) {
                        uint w = std::min(MF_TILE, p.wc - tx * MF_TILE);
                        uint hh = std::min(MF_TILE, p.wr - ty * MF_TILE);
                        cells += (size_t)w * hh;
                    }
                }
            }
        }
        mf_dispatch<k_begin_fv>(b, p, 1, 1);
        if (p.n_culv != 0u) {
            mf_dispatch<k_culv_rate>(b, p, p.n_culv, 1);
            mf_dispatch<k_culv_apply>(b, p, 1, 1);
        }
        if (p.ndep != 0u) mf_dispatch<k_ndep_fv>(b, p, p.wc, p.wr);   // Boann 14.6.0 (_fv_plan)
        mf_dispatch<k_faces_fv>(b, p, p.wc + 1, p.wr + 1, ton);
        if (nsh != 0u) {                       // links that share cells
            mf_dispatch<k_culv_room>(b, p, nsh, 1);
            mf_dispatch<k_culv_draw>(b, p, 1, 1);
            mf_dispatch<k_culv_book>(b, p, p.n_culv, 1);
        }
        mf_dispatch<k_cont_fv>(b, p, p.wc, p.wr, ton);
        mf_dispatch<k_end_fv>(b, p, 1, 1);
        run += (long long)cells;
    }
    return run;
}
}

// -- fast text writer for the result grids (deckio._write_asc_fast) -------------------------
// mf_format_rows writes rows x nx doubles as np.savetxt(fmt="%.<prec>f") does: values separated
// by one space, each row ended by '\n'. Each value is the exactly rounded decimal of its binary
// value (round half to even, as Python's float formatting), with a '-' whenever the sign bit is
// set (-0.0 and -0.0004 print as -0.000 at prec 3). Returns the bytes written, or -1 when it cannot
// write the block (NaN or infinity, |v| * 10^prec >= 2^62, prec outside 0..6, buffer too small),
// so the caller falls back to np.savetxt.
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" long long mf_format_rows(const double* a, int rows, int nx, int prec, char* buf,
                                    long long cap) {
    if (prec < 0 || prec > 6 || rows < 0 || nx < 1) {
        return -1;
    }
    static const uint64_t P10[7] = {1ull, 10ull, 100ull, 1000ull, 10000ull, 100000ull, 1000000ull};
    const uint64_t scale = P10[prec];
    const double limit = 4611686018427387904.0;          // 2^62
    long long n = 0;
    char digits[32];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < nx; ++c) {
            double v = a[(long long)r * nx + c];
            if (!std::isfinite(v)) {
                return -1;
            }
            bool neg = std::signbit(v);
            double av = std::fabs(v);
            if (av * (double)scale >= limit) {
                return -1;
            }
            uint64_t q = 0;
            if (av != 0.0) {
                int e2;
                double m = std::frexp(av, &e2);             // av = m * 2^e2, 0.5 <= m < 1
                uint64_t mant = (uint64_t)std::ldexp(m, 53); // exact: av = mant * 2^(e2 - 53)
                int e = e2 - 53;
                unsigned __int128 prod = (unsigned __int128)mant * scale;
                if (e >= 0) {
                    q = (uint64_t)(prod << e);
                } else {
                    int s = -e;
                    if (s >= 127) {
                        q = 0;                              // far below half a unit: rounds to 0
                    } else {
                        unsigned __int128 whole = prod >> s;
                        unsigned __int128 rem = prod - (whole << s);
                        unsigned __int128 half = (unsigned __int128)1 << (s - 1);
                        if (rem > half || (rem == half && (whole & 1))) {
                            whole += 1;
                        }
                        q = (uint64_t)whole;
                    }
                }
            }
            uint64_t ip = q / scale, fp = q % scale;
            int k = 0;
            do {
                digits[k++] = (char)('0' + ip % 10);
                ip /= 10;
            } while (ip);
            long long need = (long long)k + (neg ? 1 : 0) + (prec ? prec + 1 : 0) + 1;
            if (n + need > cap) {
                return -1;
            }
            if (c > 0) {
                buf[n - 0] = ' ';
                n += 1;
            }
            if (neg) {
                buf[n++] = '-';
            }
            while (k) {
                buf[n++] = digits[--k];
            }
            if (prec) {
                buf[n++] = '.';
                for (int d = prec - 1; d >= 0; --d) {
                    buf[n + d] = (char)('0' + fp % 10);
                    fp /= 10;
                }
                n += prec;
            }
        }
        if (n + 1 > cap) {
            return -1;
        }
        buf[n++] = '\n';
    }
    return n;
}
