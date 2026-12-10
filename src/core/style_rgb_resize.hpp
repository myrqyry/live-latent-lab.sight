#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>

namespace lll {
// Bilinear packed RGB to planar floats. Clamp both taps at the border,
// including degenerate one-pixel source axes.
inline void resize_bilinear_rgb(const uint8_t* src, int sys_w, int sys_h,
                                float* dst_r, float* dst_g, float* dst_b,
                                int dst_w, int dst_h) {
    if (!src || !dst_r || !dst_g || !dst_b ||
        sys_w <= 0 || sys_h <= 0 || dst_w <= 0 || dst_h <= 0)
        return;
    const double x_ratio = double(sys_w - 1) / std::max(1, dst_w - 1);
    const double y_ratio = double(sys_h - 1) / std::max(1, dst_h - 1);
    float* dst[3] = {dst_r, dst_g, dst_b};
    for (int y = 0; y < dst_h; ++y) {
        for (int x = 0; x < dst_w; ++x) {
            const double gx = std::min(double(sys_w - 1), x * x_ratio);
            const double gy = std::min(double(sys_h - 1), y * y_ratio);
            const int x0 = static_cast<int>(gx), y0 = static_cast<int>(gy);
            const int x1 = std::min(x0 + 1, sys_w - 1);
            const int y1 = std::min(y0 + 1, sys_h - 1);
            const float tx = float(gx - x0), ty = float(gy - y0);
            const auto i00 = (size_t(y0) * sys_w + x0) * 3;
            const auto i10 = (size_t(y0) * sys_w + x1) * 3;
            const auto i01 = (size_t(y1) * sys_w + x0) * 3;
            const auto i11 = (size_t(y1) * sys_w + x1) * 3;
            const auto idx = size_t(y) * dst_w + x;
            for (int c = 0; c < 3; ++c) {
                dst[c][idx] = (1-tx)*(1-ty)*src[i00+c] +
                              tx*(1-ty)*src[i10+c] +
                              (1-tx)*ty*src[i01+c] + tx*ty*src[i11+c];
            }
        }
    }
}
} // namespace lll
