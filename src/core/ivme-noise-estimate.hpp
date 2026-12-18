#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace lll {
// Approximate 8-bit per-channel sigma on the pixels actually passed to Ivme.
// The orthonormal 2x2 diagonal Haar coefficient has variance sigma^2 for
// independent noise; median absolute normal deviation is 0.67449 sigma.
// Limit work to 192 sampled tiles and reject non-flat or clipped patches.
// Downsampling, compression, and colored noise can change the estimate.
inline std::optional<double> estimate_ivme_sigma(const uint8_t* rgba, uint32_t width,
        uint32_t height, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    if (!rgba || x > width || y > height || w > width - x || h > height - y ||
        w < 32 || h < 32)
        return std::nullopt;
    constexpr uint32_t size = 16;
    constexpr double normal_mad = .6744897501960817;
    struct Patch { double texture, sigma; };
    std::vector<Patch> patches;
    const auto nx = std::min(16u, w / size);
    const auto ny = std::min(12u, h / size);
    auto median = [](auto& a) {
        auto m = a.begin() + a.size() / 2;
        std::nth_element(a.begin(), m, a.end());
        return (double(*m) + *std::max_element(a.begin(), m)) * .5;
    };
    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            const auto ox = x + uint32_t(uint64_t(i) * (w - size) / (nx - 1));
            const auto oy = y + uint32_t(uint64_t(j) * (h - size) / (ny - 1));
            std::array<double, 64> diagonal{}, horizontal{}, vertical{}, signed_diagonal{};
            std::array<double, 56> shifted_x{}, shifted_y{};
            std::array<int, 4> means{};
            unsigned rejected = 0, clipped = 0;
            for (uint32_t py = 0; py < size; py += 2) {
                for (uint32_t px = 0; px < size; px += 2) {
                    const auto* a = rgba + (size_t(oy + py) * width + ox + px) * 4;
                    const auto* b = a + 4;
                    const auto* c = a + size_t(width) * 4;
                    const auto* d = c + 4;
                    if (std::min({a[3], b[3], c[3], d[3]}) < 250)
                        ++rejected;
                    for (const auto* p : {a, b, c, d})
                        clipped += p[1] < 4 || p[1] > 251;
                    const auto k = (py / 2) * 8 + px / 2;
                    means[(py / 8) * 2 + px / 8] += int(a[1]) + b[1] + c[1] + d[1];
                    signed_diagonal[k] = (int(a[1]) - b[1] - c[1] + d[1]) * .5;
                    diagonal[k] = std::abs(signed_diagonal[k]);
                    horizontal[k] = std::abs((int(a[1]) - b[1] + c[1] - d[1]) * .5);
                    vertical[k] = std::abs((int(a[1]) + b[1] - c[1] - d[1]) * .5);
                    if (px + 2 < size)
                        shifted_x[(py / 2) * 7 + px / 2] =
                            std::abs((int(b[1]) - b[5] + d[1] - d[5]) * .5);
                    if (py + 2 < size)
                        shifted_y[k] = std::abs((int(c[1]) + d[1] -
                            c[size_t(width) * 4 + 1] - d[size_t(width) * 4 + 1]) * .5);
                }
            }
            if (rejected || clipped > 16)
                continue;
            const double sigma = median(diagonal) / normal_mad;
            const auto [lo, hi] = std::minmax_element(means.begin(), means.end());
            const double texture = double(*hi - *lo) / 64;
            const double lo_band = std::min(median(horizontal), median(vertical));
            const double hi_band = std::max(median(horizontal), median(vertical));
            if (texture > std::max(4., sigma * .75) ||
                std::abs(median(signed_diagonal)) > std::max(1., sigma * .6) ||
                std::max({hi_band, median(shifted_x), median(shifted_y)}) > std::max(2., sigma * 1.4) ||
                lo_band < sigma * .23)
                continue;
            patches.push_back({texture, sigma});
        }
    }
    if (patches.size() < 4)
        return std::nullopt;
    std::sort(patches.begin(), patches.end(), [](const auto& a, const auto& b) {
        return a.texture < b.texture;
    });
    std::vector<double> estimates;
    const size_t count = std::max(size_t(4), patches.size() / 3);
    for (size_t i = 0; i < count; ++i)
        estimates.push_back(patches[i].sigma);
    return median(estimates);
}
} // namespace lll
