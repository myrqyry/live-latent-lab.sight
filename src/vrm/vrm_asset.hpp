#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sight::vrm {
struct Vec3 {
  float x = 0, y = 0, z = 0;
};
struct Quat {
  float x = 0, y = 0, z = 0, w = 1;
};
using Mat4 = std::array<float, 16>;
struct Node {
  int parent = -1;
  std::vector<int> children;
  Vec3 translation{};
  Quat rotation{};
  Vec3 scale{1, 1, 1};
  Mat4 matrix{};
  bool use_matrix = false;
};
struct Vertex {
  Vec3 position{}, normal{};
  float u = 0, v = 0;
  std::array<int, 4> joints{};
  std::array<float, 4> weights{};
};
struct Surface {
  int node = -1, skin = -1, mesh = -1, material = -1;
  std::vector<Vertex> vertices;
  std::vector<uint32_t> triangles;
  std::vector<std::vector<Vec3>> morph_positions;
  std::vector<float> default_morph_weights;
};
struct Skin {
  std::vector<int> joints;
  std::vector<Mat4> inverse_bind;
};
struct Image {
  int width = 0, height = 0;
  std::vector<uint8_t> rgba;
};
struct Material {
  int image = -1;
  std::array<float, 4> color{1, 1, 1, 1};
  bool blend = false, mask = false, double_sided = false;
  float alpha_cutoff = .5f;
  bool unlit = false;
};
struct Bind {
  int mesh = -1, node = -1, target = -1;
  float weight = 0;
};
enum class TrackPath { Translation, Rotation, Scale, Weights };
enum class Interpolation { Linear, Step, CubicSpline };
struct AnimationTrack {
  int node = -1;
  TrackPath path = TrackPath::Translation;
  Interpolation interpolation = Interpolation::Linear;
  size_t width = 0;
  std::vector<float> times, values;
};
struct AnimationClip {
  std::string name;
  float duration = 0;
  std::vector<AnimationTrack> tracks;
};
struct Asset {
  // -1: ordinary glTF/GLB, without humanoid semantics.
  int vrm_version = 0;
  std::vector<Node> nodes;
  std::vector<Skin> skins;
  std::vector<Surface> surfaces;
  std::vector<Image> images;
  std::vector<Material> materials;
  std::map<std::string, int> bones;
  std::map<std::string, std::vector<Bind>> expressions;
  std::vector<AnimationClip> clips;
};
struct FrameSurface {
  std::vector<Vec3> positions;
};
struct NodePose {
  std::optional<Vec3> translation, scale;
  std::optional<Quat> rotation;
  std::vector<float> morph_weights;
};
struct Pose {
  std::map<std::string, Quat> bone_rotation;
  std::map<std::string, float> expressions;
  std::vector<NodePose> nodes;
};
Mat4 identity();
Mat4 multiply(const Mat4 &a, const Mat4 &b);
Vec3 transform_point(const Mat4 &m, Vec3 p);
Quat from_euler(float x, float y, float z);
Mat4 trs(Vec3 t, Quat q, Vec3 s);
bool load(const std::string &filename, Asset &out, std::string &error);
Pose sample_clip(const Asset &asset, size_t clip, double seconds, bool loop);
struct DeformStats {
  uint64_t joint_matrix_products = 0;
  uint64_t skin_influences = 0;
  uint64_t workspace_growths = 0;
  uint64_t morph_vertex_visits = 0;
  uint64_t rust_palette_stages = 0;
  uint64_t rust_palette_matrices = 0;
};
// Caller-owned scratch and output; no retained references to the Asset.
enum class DeformBackend { Cpp, Auto };
struct DeformWorkspace {
  std::vector<Mat4> global;
  std::vector<uint8_t> visited;
  std::vector<std::vector<std::optional<Mat4>>> palettes;
  std::vector<float> weights;
  std::vector<size_t> active_morphs;
  std::vector<FrameSurface> frame;
  struct RustPalette {
    std::vector<Mat4> matrices;
    bool ready = false;
  };
  std::vector<RustPalette> rust_palettes;
  uint64_t rust_surfaces = 0, cpp_surfaces = 0;
};
void deform_into(const Asset &asset, const Pose &pose,
                 DeformWorkspace &workspace, DeformStats *stats = nullptr,
                 DeformBackend backend = DeformBackend::Cpp);
std::vector<FrameSurface> deform(const Asset &asset, const Pose &pose,
                                 DeformStats *stats);
std::vector<FrameSurface> deform(const Asset &asset, const Pose &pose);
} // namespace sight::vrm
