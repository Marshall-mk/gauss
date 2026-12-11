#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// Enumerate lattice points in an ellipsoid one row at a time. Counts and
// weights use identical bounds. The triangular factor acts on x, then y, z.
extern "C" void gaussian_rows(
    const double* points, int rows, const int32_t* shape, const double* factor,
    double cutoff, double scale, int32_t* offsets, int32_t* columns, float* weights
) {
    const bool count = columns == nullptr;
    const double radius2 = cutoff * cutoff;
    for (int row = 0; row < rows; ++row) {
        const double* p = points + 3 * row;
        int pos = count ? 0 : offsets[row];
        const auto bounds = [&](double centre, double radius, int axis, int& lo, int& hi) {
            lo = std::max(0.0, std::min(double(shape[axis]), std::ceil(centre - radius)));
            hi = std::min(double(shape[axis] - 1), std::max(-1.0, std::floor(centre + radius)));
        };
        int lx = 0, hx = shape[0] - 1;
        if (std::isfinite(cutoff))
            bounds(p[0], cutoff / factor[0], 0, lx, hx);
        for (int x = lx; x <= hx; ++x) {
            const double dx = x - p[0];
            const double u = factor[0] * dx;
            const double ry2 = radius2 - u * u;
            if (ry2 < 0) continue;
            const double sy = factor[3] * dx;
            int ly = 0, hy = shape[1] - 1;
            if (std::isfinite(cutoff))
                bounds(p[1] - sy / factor[4], std::sqrt(ry2) / factor[4], 1, ly, hy);
            for (int y = ly; y <= hy; ++y) {
                const double dy = y - p[1];
                const double v = sy + factor[4] * dy;
                const double rz2 = ry2 - v * v;
                if (rz2 < 0) continue;
                const double sz = factor[6] * dx + factor[7] * dy;
                int lz = 0, hz = shape[2] - 1;
                if (std::isfinite(cutoff))
                    bounds(p[2] - sz / factor[8], std::sqrt(rz2) / factor[8], 2, lz, hz);
                if (count) {
                    pos += std::max(0, hz - lz + 1);
                    continue;
                }
                const int base = (x * shape[1] + y) * shape[2];
                const double transverse = u * u + v * v;
                for (int z = lz; z <= hz; ++z) {
                    const double w = sz + factor[8] * (z - p[2]);
                    columns[pos] = base + z;
                    weights[pos++] = scale * std::exp(-0.5 * (transverse + w * w));
                }
            }
        }
        if (count) offsets[row + 1] = pos;
    }
}

extern "C" void gaussian_adjoint(
    const int32_t* offsets, const int32_t* columns, const float* weights,
    const float* observations, int rows, float* result
) {
    for (int r = 0; r < rows; ++r)
        for (int p = offsets[r]; p < offsets[r + 1]; ++p)
            result[columns[p]] += weights[p] * observations[r];
}
