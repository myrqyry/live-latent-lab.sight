#pragma once
#include "vrm_asset.hpp"
#include <cstddef>
#include <type_traits>

namespace sight::vrm {
struct RawMorph {
  const Vec3 *deltas;
  float weight;
};
static_assert(std::is_standard_layout_v<Vertex> && sizeof(Vertex) == 64 &&
              alignof(Vertex) == 4 && offsetof(Vertex, position) == 0 &&
              offsetof(Vertex, normal) == 12 && offsetof(Vertex, u) == 24 &&
              offsetof(Vertex, v) == 28 && offsetof(Vertex, joints) == 32 &&
              offsetof(Vertex, weights) == 48 && sizeof(int) == 4);
static_assert(sizeof(Vec3) == 12 && alignof(Vec3) == 4 &&
              offsetof(Vec3, x) == 0 && offsetof(Vec3, y) == 4 &&
              offsetof(Vec3, z) == 8 && sizeof(Mat4) == 64);
extern "C" int sight_vrm_deform_surface_v1(
    const Vertex *, size_t, const RawMorph *, size_t, const Mat4 *, size_t,
    const Mat4 *, Vec3 *, size_t);
} // namespace sight::vrm
