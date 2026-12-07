// Flow tree and channel sinuosity for nit_terrain.cell_sinuosity (Boann 9.0.0), ported unchanged from
// SegaisGrid (segais/grid/cpu_flow.cpp, written clean-room). Same results as the Python reference in
// nit_terrain.py. 8-connected Priority-Flood from the raster edge: each pixel drains to the
// neighbour that opened it, which is the lowest neighbour on sloping ground and leads toward the
// edge across flats and pits. Ties are broken by pixel index, as in Python.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

extern "C" {

void flow_tree8(const double* z, int ny, int nx, int64_t* rec, double* acc) {
    const int64_t n = static_cast<int64_t>(ny) * nx;
    typedef std::pair<double, int64_t> E;
    std::priority_queue<E, std::vector<E>, std::greater<E>> heap;
    std::vector<uint8_t> closed(n, 0);
    std::vector<int64_t> order;
    order.reserve(n);
    for (int64_t k = 0; k < n; ++k) rec[k] = -1;
    auto seed = [&](int j, int i) {
        int64_t k = static_cast<int64_t>(j) * nx + i;
        if (!closed[k]) { closed[k] = 1; heap.push(E(z[k], k)); }
    };
    for (int j = 0; j < ny; ++j) { seed(j, 0); seed(j, nx - 1); }
    for (int i = 0; i < nx; ++i) { seed(0, i); seed(ny - 1, i); }
    static const int dj[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int di[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    while (!heap.empty()) {
        E top = heap.top(); heap.pop();
        int64_t k = top.second;
        order.push_back(k);
        int j = static_cast<int>(k / nx), i = static_cast<int>(k % nx);
        for (int d = 0; d < 8; ++d) {
            int a = j + dj[d], b = i + di[d];
            if (a < 0 || b < 0 || a >= ny || b >= nx) continue;
            int64_t m = static_cast<int64_t>(a) * nx + b;
            if (closed[m]) continue;
            closed[m] = 1;
            rec[m] = k;
            heap.push(E(z[m] > top.first ? z[m] : top.first, m));
        }
    }
    for (int64_t k = 0; k < n; ++k) acc[k] = 1.0;
    for (int64_t q = static_cast<int64_t>(order.size()) - 1; q >= 0; --q) {
        int64_t k = order[q];
        if (rec[k] >= 0) acc[rec[k]] += acc[k];
    }
}

// For each pixel with chan[k] != 0: walk downstream until the straight distance from the
// start reaches chord; sig[k] = path length / shortest 8-connected path between the two
// ends (NaN if the walk leaves the raster first).
void chord_sinuosity(const int64_t* rec, const uint8_t* chan, int ny, int nx, double dx,
                     double chord, double* sig) {
    const int64_t n = static_cast<int64_t>(ny) * nx;
    for (int64_t k = 0; k < n; ++k) {
        sig[k] = NAN;
        if (!chan[k]) continue;
        int j0 = static_cast<int>(k / nx), i0 = static_cast<int>(k % nx);
        double path = 0.0;
        int64_t m = k;
        while (rec[m] >= 0) {
            int64_t r = rec[m];
            int ja = static_cast<int>(m / nx), ia = static_cast<int>(m % nx);
            int jb = static_cast<int>(r / nx), ib = static_cast<int>(r % nx);
            path += dx * ((ja != jb && ia != ib) ? std::sqrt(2.0) : 1.0);
            m = r;
            double d = dx * std::sqrt(static_cast<double>((jb - j0) * (jb - j0) + (ib - i0) * (ib - i0)));
            if (d >= chord) {
                // against the shortest 8-connected path between the same two pixels, so a
                // straight channel at any angle reads 1 (an 8-connected line at 22.5 deg is
                // 8 % longer than its chord)
                int aj = std::abs(jb - j0), ai = std::abs(ib - i0);
                double oct = dx * (std::max(aj, ai) + (std::sqrt(2.0) - 1.0) * std::min(aj, ai));
                sig[k] = path / oct;
                break;
            }
        }
    }
}

}

// Barrier scan (nit_terrain.barrier_scan): for each r x r block of the fine DEM z (nyf x nxf, both a
// multiple of r), the lowest level at which the block's first column connects to its last column
// through 4-connected pixels (a minimax path), t_we, and likewise first row to last row, t_ns. The
// relaxation cost = min(cost, max(z, lowest neighbouring cost)) is repeated until nothing changes.
static double nit_through_block(const double* z, int nxf, int j0, int i0, int r, bool we,
                                double* cost) {
    const double INF = HUGE_VAL;
    for (int a = 0; a < r; ++a)
        for (int b = 0; b < r; ++b) {
            // (a, b) in the block's own frame: b runs from the start side to the end side
            int jj = we ? a : b, ii = we ? b : a;
            cost[a * r + b] = (b == 0) ? z[(int64_t)(j0 + jj) * nxf + i0 + ii] : INF;
        }
    for (int it = 0; it < r * r; ++it) {
        bool changed = false;
        for (int a = 0; a < r; ++a)
            for (int b = 0; b < r; ++b) {
                int jj = we ? a : b, ii = we ? b : a;
                double zz = z[(int64_t)(j0 + jj) * nxf + i0 + ii];
                double nb = INF;
                if (a > 0) nb = std::min(nb, cost[(a - 1) * r + b]);
                if (a + 1 < r) nb = std::min(nb, cost[(a + 1) * r + b]);
                if (b > 0) nb = std::min(nb, cost[a * r + b - 1]);
                if (b + 1 < r) nb = std::min(nb, cost[a * r + b + 1]);
                double v = std::min(cost[a * r + b], std::max(zz, nb));
                if (v != cost[a * r + b]) { cost[a * r + b] = v; changed = true; }
            }
        if (!changed) break;
    }
    double out = INF;
    for (int a = 0; a < r; ++a) out = std::min(out, cost[a * r + r - 1]);
    return out;
}

extern "C" void nit_barrier_through(const double* z, int nyf, int nxf, int r, double* t_we,
                                    double* t_ns) {
    int nyc = nyf / r, nxc = nxf / r;
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<double> cost((size_t)r * r);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int j = 0; j < nyc; ++j)
            for (int i = 0; i < nxc; ++i) {
                t_we[(int64_t)j * nxc + i] = nit_through_block(z, nxf, j * r, i * r, r, true, cost.data());
                t_ns[(int64_t)j * nxc + i] = nit_through_block(z, nxf, j * r, i * r, r, false, cost.data());
            }
    }
}
