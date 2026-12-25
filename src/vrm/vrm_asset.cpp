#include "vrm_asset.hpp"
#ifdef SIGHT_HAVE_RUST_VRM_CORE
#include "vrm_rust_abi.hpp"
#endif
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_NO_INCLUDE_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "vendor/stb_image.h"
#include <nlohmann/json.hpp>
#define TINYGLTF_IMPLEMENTATION
#include "vendor/tiny_gltf.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

namespace sight::vrm {
namespace {
using Value = tinygltf::Value;
const Value &field(const Value &v, const char *key) {
  static const Value missing;
  return v.IsObject() ? v.Get(key) : missing;
}
float number(const Value &v, float fallback = 0) {
  return v.IsNumber() ? float(v.GetNumberAsDouble()) : fallback;
}
int integer(const Value &v, int fallback = -1) {
  return v.IsNumber() ? v.GetNumberAsInt() : fallback;
}
std::string string(const Value &v, const std::string &fallback = "") {
  return v.IsString() ? v.Get<std::string>() : fallback;
}
bool valid(int i, size_t n) { return i >= 0 && size_t(i) < n; }
Vec3 vec(const std::vector<double> &x, Vec3 fallback = {}) {
  if (x.size() != 3)
    return fallback;
  return {float(x[0]), float(x[1]), float(x[2])};
}
Quat quat(const std::vector<double> &x) {
  if (x.size() != 4)
    return {};
  return {float(x[0]), float(x[1]), float(x[2]), float(x[3])};
}
float component(const uint8_t *ptr, int type, bool normalized) {
  switch (type) {
  case TINYGLTF_COMPONENT_TYPE_FLOAT: {
    float v;
    std::memcpy(&v, ptr, 4);
    return std::isfinite(v) ? v : 0;
  }
  case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
    return normalized ? float(*ptr) / 255.f : float(*ptr);
  case TINYGLTF_COMPONENT_TYPE_BYTE: {
    int8_t v;
    std::memcpy(&v, ptr, 1);
    return normalized ? std::max(-1.f, float(v) / 127.f) : float(v);
  }
  case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
    uint16_t v;
    std::memcpy(&v, ptr, 2);
    return normalized ? float(v) / 65535.f : float(v);
  }
  case TINYGLTF_COMPONENT_TYPE_SHORT: {
    int16_t v;
    std::memcpy(&v, ptr, 2);
    return normalized ? std::max(-1.f, float(v) / 32767.f) : float(v);
  }
  case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
    uint32_t v;
    std::memcpy(&v, ptr, 4);
    return float(v);
  }
  default:
    throw std::runtime_error("Unsupported vertex accessor component type");
  }
}
struct Reader {
  const tinygltf::Accessor *a = nullptr;
  const uint8_t *ptr = nullptr;
  size_t stride = 0, components = 0, component_bytes = 0;
  Reader(const tinygltf::Model &model, int index) {
    if (!valid(index, model.accessors.size()))
      throw std::runtime_error("Bad glTF accessor index");
    a = &model.accessors[index];
    if (a->sparse.isSparse || !valid(a->bufferView, model.bufferViews.size()))
      throw std::runtime_error("Sparse or missing glTF accessor unsupported");
    const auto &view = model.bufferViews[a->bufferView];
    if (!valid(view.buffer, model.buffers.size()))
      throw std::runtime_error("Bad glTF buffer");
    const auto &bytes = model.buffers[view.buffer].data;
    components = tinygltf::GetNumComponentsInType(a->type);
    component_bytes = tinygltf::GetComponentSizeInBytes(a->componentType);
    if (!components || !component_bytes)
      throw std::runtime_error("Bad glTF accessor type");
    const size_t packed = components * component_bytes;
    stride = view.byteStride ? view.byteStride : packed;
    if (stride < packed || a->byteOffset > view.byteLength ||
        view.byteOffset > bytes.size() ||
        view.byteLength > bytes.size() - view.byteOffset)
      throw std::runtime_error("Invalid glTF buffer bounds");
    const size_t start = view.byteOffset + a->byteOffset;
    const size_t end = view.byteOffset + view.byteLength;
    if (a->count && (start > end || packed > end - start ||
                     (a->count - 1) > (end - start - packed) / stride))
      throw std::runtime_error("glTF accessor exceeds buffer");
    ptr = bytes.data() + start;
  }
  float get(size_t i, size_t c = 0) const {
    if (i >= a->count || c >= components)
      throw std::runtime_error("glTF vertex index out of range");
    return component(ptr + i * stride + c * component_bytes, a->componentType,
                     a->normalized);
  }
  float finite_float(size_t i, size_t c = 0) const {
    if (i >= a->count || c >= components ||
        a->componentType != TINYGLTF_COMPONENT_TYPE_FLOAT || a->normalized)
      throw std::runtime_error("Animation requires finite float accessors");
    float v;
    std::memcpy(&v, ptr + i * stride + c * component_bytes, sizeof(v));
    if (!std::isfinite(v))
      throw std::runtime_error("Nonfinite animation value");
    return v;
  }
  Vec3 position(size_t i) const {
    if (components != 3)
      throw std::runtime_error("Expected vec3 glTF attribute");
    return {get(i), get(i, 1), get(i, 2)};
  }
};
} // namespace

Mat4 identity() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }
Mat4 multiply(const Mat4 &a, const Mat4 &b) {
  Mat4 m{};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < 4; ++k)
        m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return m;
}
Vec3 transform_point(const Mat4 &m, Vec3 p) {
  return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
          m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
          m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
Quat from_euler(float x, float y, float z) {
  const auto cx = std::cos(x / 2), sx = std::sin(x / 2);
  const auto cy = std::cos(y / 2), sy = std::sin(y / 2);
  const auto cz = std::cos(z / 2), sz = std::sin(z / 2);
  return {sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz,
          cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz};
}
Mat4 trs(Vec3 t, Quat q, Vec3 s) {
  const float norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  const float k = norm > 1e-9f ? 2.f / norm : 0.f;
  const float xx = q.x * q.x * k, yy = q.y * q.y * k, zz = q.z * q.z * k;
  const float xy = q.x * q.y * k, xz = q.x * q.z * k, yz = q.y * q.z * k;
  const float wx = q.w * q.x * k, wy = q.w * q.y * k, wz = q.w * q.z * k;
  return {(1 - yy - zz) * s.x,
          (xy + wz) * s.x,
          (xz - wy) * s.x,
          0,
          (xy - wz) * s.y,
          (1 - xx - zz) * s.y,
          (yz + wx) * s.y,
          0,
          (xz + wy) * s.z,
          (yz - wx) * s.z,
          (1 - xx - yy) * s.z,
          0,
          t.x,
          t.y,
          t.z,
          1};
}
bool load(const std::string &filename, Asset &out, std::string &error) {
  error.clear();
  out = {};
  try {
    tinygltf::TinyGLTF parser;
    tinygltf::Model model;
    std::string warning;
    const auto path =
        std::filesystem::canonical(std::filesystem::u8path(filename));
    const auto root = path.parent_path();
    // Restrict all external glTF resources to the selected model directory.
    // Permit sibling/subdirectory bin and image files, never path traversal.
    size_t read_bytes = 0;
    const auto allowed = [&root](const std::string &name) {
      std::error_code ec;
      auto candidate =
          std::filesystem::canonical(std::filesystem::u8path(name), ec);
      if (ec || !std::filesystem::is_regular_file(candidate, ec))
        return false;
      auto rel = candidate.lexically_relative(root);
      return !rel.empty() && !rel.is_absolute() && *rel.begin() != "..";
    };
    constexpr size_t max_resource = 128ULL * 1024 * 1024;
    tinygltf::FsCallbacks fs;
    fs.FileExists = [allowed](const std::string &name, void *) {
      return allowed(name);
    };
    fs.ExpandFilePath = [](const std::string &name, void *) { return name; };
    fs.GetFileSizeInBytes = [allowed](size_t *size, std::string *err,
                                      const std::string &name, void *) {
      if (!allowed(name) ||
          !tinygltf::GetFileSizeInBytes(size, err, name, nullptr) ||
          *size > max_resource) {
        if (err)
          *err = "Model resource outside directory or over 128 MiB";
        return false;
      }
      return true;
    };
    fs.ReadWholeFile = [allowed, &read_bytes](std::vector<unsigned char> *bytes,
                                              std::string *err,
                                              const std::string &name, void *) {
      size_t size = 0;
      if (!allowed(name) ||
          !tinygltf::GetFileSizeInBytes(&size, err, name, nullptr) ||
          size > max_resource || size > 2 * max_resource - read_bytes) {
        if (err)
          *err = "Model resource outside directory or exceeds read budget";
        return false;
      }
      if (!tinygltf::ReadWholeFile(bytes, err, name, nullptr))
        return false;
      read_bytes += size;
      return true;
    };
    fs.WriteWholeFile = [](std::string *, const std::string &,
                           const std::vector<unsigned char> &,
                           void *) { return false; };
    fs.user_data = nullptr;
    if (!parser.SetFsCallbacks(fs, &error))
      throw std::runtime_error(error);
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    const auto u8 = path.u8string();
    const std::string input(u8.begin(), u8.end());
    const bool loaded =
        ext == ".gltf"
            ? parser.LoadASCIIFromFile(&model, &error, &warning, input)
            : parser.LoadBinaryFromFile(&model, &error, &warning, input);
    if (!loaded)
      throw std::runtime_error(error.empty() ? "Failed parsing glTF model"
                                             : error);
    if (model.nodes.size() > 8192 || model.animations.size() > 256)
      throw std::runtime_error("Model node/animation budget exceeded");
    const auto v0 = model.extensions.find("VRM");
    const auto v1 = model.extensions.find("VRMC_vrm");
    const bool is_vrm =
        v0 != model.extensions.end() || v1 != model.extensions.end();
    if (!is_vrm) {
      for (const auto &required : model.extensionsRequired)
        if (required != "KHR_materials_unlit")
          throw std::runtime_error("Unsupported required glTF extension: " +
                                   required);
    }
    if (!is_vrm && ext == ".vrm")
      throw std::runtime_error("VRM extension missing");
    out.vrm_version = v1 != model.extensions.end() ? 1 : (is_vrm ? 0 : -1);
    const Value empty_vrm;
    const auto &vrm =
        out.vrm_version == 1 ? v1->second : (is_vrm ? v0->second : empty_vrm);
    const auto &bones = field(field(vrm, "humanoid"), "humanBones");
    if (out.vrm_version == 1 && bones.IsObject()) {
      for (const auto &[bone, info] : bones.Get<Value::Object>()) {
        const int index = integer(field(info, "node"));
        if (valid(index, model.nodes.size()))
          out.bones[bone] = index;
      }
    } else if (bones.IsArray()) {
      for (const auto &item : bones.Get<Value::Array>()) {
        const int index = integer(field(item, "node"));
        if (valid(index, model.nodes.size()))
          out.bones[string(field(item, "bone"))] = index;
      }
    }
    if (is_vrm && out.bones.empty())
      throw std::runtime_error("VRM humanoid mapping missing");
    out.nodes.resize(model.nodes.size());
    for (size_t i = 0; i < model.nodes.size(); ++i) {
      const auto &in = model.nodes[i];
      auto &node = out.nodes[i];
      node.children = in.children;
      node.translation = vec(in.translation);
      node.scale = vec(in.scale, {1, 1, 1});
      node.rotation = quat(in.rotation);
      if (in.matrix.size() == 16) {
        node.use_matrix = true;
        for (int k = 0; k < 16; ++k)
          node.matrix[k] = float(in.matrix[k]);
      }
      for (const int child : node.children) {
        if (!valid(child, out.nodes.size()) || child == int(i))
          throw std::runtime_error("Invalid VRM scene graph");
        if (out.nodes[child].parent >= 0 && out.nodes[child].parent != int(i))
          throw std::runtime_error("VRM node has multiple parents");
        out.nodes[child].parent = int(i);
      }
    }
    for (size_t i = 0; i < out.nodes.size(); ++i) {
      int node = int(i);
      for (size_t depth = 0; node >= 0 && depth < out.nodes.size(); ++depth)
        node = out.nodes[node].parent;
      if (node >= 0)
        throw std::runtime_error("Cyclic VRM hierarchy");
    }
    for (const auto &sk : model.skins) {
      Skin skin;
      skin.joints = sk.joints;
      skin.inverse_bind.resize(skin.joints.size(), identity());
      if (sk.inverseBindMatrices >= 0) {
        Reader ibm(model, sk.inverseBindMatrices);
        if (ibm.components != 16 || ibm.a->count < skin.joints.size())
          throw std::runtime_error("Invalid glTF inverse bind matrices");
        for (size_t j = 0; j < skin.joints.size(); ++j)
          for (int k = 0; k < 16; ++k)
            skin.inverse_bind[j][k] = ibm.get(j, k);
      }
      for (const int joint : skin.joints)
        if (!valid(joint, model.nodes.size()))
          throw std::runtime_error("Bad glTF skin joint");
      out.skins.push_back(std::move(skin));
    }
    for (const auto &raw : model.images) {
      Image img;
      img.width = raw.width;
      img.height = raw.height;
      if (raw.width > 0 && raw.height > 0 && raw.component >= 3 &&
          raw.bits == 8 &&
          uint64_t(raw.width) * uint64_t(raw.height) <= 4096ULL * 4096ULL) {
        if (raw.image.size() < size_t(img.width) * img.height * raw.component)
          throw std::runtime_error("Truncated VRM image data");
        img.rgba.resize(size_t(img.width) * img.height * 4);
        for (size_t i = 0; i < size_t(img.width) * img.height; ++i) {
          img.rgba[i * 4 + 0] = raw.image[i * raw.component];
          img.rgba[i * 4 + 1] = raw.image[i * raw.component + 1];
          img.rgba[i * 4 + 2] = raw.image[i * raw.component + 2];
          img.rgba[i * 4 + 3] =
              raw.component >= 4 ? raw.image[i * raw.component + 3] : 255;
        }
      }
      out.images.push_back(std::move(img));
    }
    for (const auto &raw : model.materials) {
      Material mat;
      mat.blend = raw.alphaMode == "BLEND";
      mat.mask = raw.alphaMode == "MASK";
      mat.alpha_cutoff = float(raw.alphaCutoff);
      mat.double_sided = raw.doubleSided;
      mat.unlit = raw.extensions.contains("KHR_materials_unlit");
      for (int i = 0; i < 4; ++i)
        mat.color[i] = float(raw.pbrMetallicRoughness.baseColorFactor[i]);
      const int texture = raw.pbrMetallicRoughness.baseColorTexture.index;
      if (valid(texture, model.textures.size())) {
        const int image = model.textures[texture].source;
        if (valid(image, out.images.size()))
          mat.image = image;
        if (!is_vrm && (mat.image < 0 || out.images[mat.image].rgba.empty()))
          throw std::runtime_error(
              "Missing or unsupported glTF base-color texture");
      }
      if (!is_vrm && texture >= 0 && !valid(texture, model.textures.size()))
        throw std::runtime_error("Invalid glTF base-color texture index");
      out.materials.push_back(mat);
    }
    // Generic glTF honors its selected scene; nodes in alternate scenes must
    // not be accidentally drawn. Keep all nodes for skin joint hierarchy
    // evaluation.
    std::vector<uint8_t> drawable(model.nodes.size(), 1);
    if (!is_vrm && !model.scenes.empty()) {
      std::fill(drawable.begin(), drawable.end(), uint8_t{0});
      const int scene = model.defaultScene < 0 ? 0 : model.defaultScene;
      if (!valid(scene, model.scenes.size()))
        throw std::runtime_error("Invalid glTF default scene");
      std::vector<int> todo = model.scenes[scene].nodes;
      while (!todo.empty()) {
        const int n = todo.back();
        todo.pop_back();
        if (!valid(n, model.nodes.size()))
          throw std::runtime_error("Invalid glTF scene root");
        if (drawable[n])
          continue;
        drawable[n] = 1;
        todo.insert(todo.end(), out.nodes[n].children.begin(),
                    out.nodes[n].children.end());
      }
    }
    for (size_t node_id = 0; node_id < model.nodes.size(); ++node_id) {
      if (!drawable[node_id])
        continue;
      const auto &n = model.nodes[node_id];
      if (!valid(n.mesh, model.meshes.size()))
        continue;
      const auto &mesh = model.meshes[n.mesh];
      for (const auto &prim : mesh.primitives) {
        if (prim.mode != -1 && prim.mode != TINYGLTF_MODE_TRIANGLES)
          continue;
        const auto positions = prim.attributes.find("POSITION");
        if (positions == prim.attributes.end())
          continue;
        Reader pos(model, positions->second);
        if (pos.components != 3 || pos.a->count > 1000000)
          throw std::runtime_error("Invalid VRM position vertex count");
        Surface surf;
        surf.mesh = n.mesh;
        surf.node = int(node_id);
        surf.skin = n.skin;
        surf.material = prim.material;
        surf.vertices.resize(pos.a->count);
        for (size_t i = 0; i < pos.a->count; ++i)
          surf.vertices[i].position = pos.position(i);
        if (auto it = prim.attributes.find("NORMAL");
            it != prim.attributes.end()) {
          Reader normal(model, it->second);
          if (normal.a->count != pos.a->count)
            throw std::runtime_error("VRM normal count mismatch");
          for (size_t i = 0; i < pos.a->count; ++i)
            surf.vertices[i].normal = normal.position(i);
        }
        if (auto it = prim.attributes.find("TEXCOORD_0");
            it != prim.attributes.end()) {
          Reader uv(model, it->second);
          if (uv.a->count != pos.a->count || uv.components != 2)
            throw std::runtime_error("VRM UV count mismatch");
          for (size_t i = 0; i < pos.a->count; ++i) {
            surf.vertices[i].u = uv.get(i);
            surf.vertices[i].v = uv.get(i, 1);
          }
        }
        const auto joint = prim.attributes.find("JOINTS_0");
        const auto weight = prim.attributes.find("WEIGHTS_0");
        if (joint != prim.attributes.end() && weight != prim.attributes.end()) {
          Reader j(model, joint->second), w(model, weight->second);
          if (j.components != 4 || w.components != 4 ||
              j.a->count != pos.a->count || w.a->count != pos.a->count)
            throw std::runtime_error("VRM skin attribute mismatch");
          for (size_t i = 0; i < pos.a->count; ++i)
            for (int k = 0; k < 4; ++k) {
              surf.vertices[i].joints[k] = int(j.get(i, k));
              surf.vertices[i].weights[k] = w.get(i, k);
            }
        }
        if (prim.indices >= 0) {
          Reader ix(model, prim.indices);
          if (ix.components != 1 || ix.a->count % 3)
            throw std::runtime_error("Invalid VRM triangle index count");
          for (size_t i = 0; i < ix.a->count; ++i) {
            const auto index = uint32_t(ix.get(i));
            if (index >= surf.vertices.size())
              throw std::runtime_error("VRM index out of range");
            surf.triangles.push_back(index);
          }
        } else {
          if (surf.vertices.size() % 3)
            throw std::runtime_error("Unindexed triangle size invalid");
          for (uint32_t i = 0; i < surf.vertices.size(); ++i)
            surf.triangles.push_back(i);
        }
        if (prim.targets.size() > 128)
          throw std::runtime_error("Too many VRM morph targets");
        for (const auto &target : prim.targets) {
          std::vector<Vec3> delta(pos.a->count);
          if (auto it = target.find("POSITION"); it != target.end()) {
            Reader m(model, it->second);
            if (m.a->count != pos.a->count)
              throw std::runtime_error("VRM morph count mismatch");
            for (size_t i = 0; i < pos.a->count; ++i)
              delta[i] = m.position(i);
          }
          surf.morph_positions.push_back(std::move(delta));
        }
        if (!is_vrm) {
          const auto &weights = n.weights.empty() ? mesh.weights : n.weights;
          if (!weights.empty() && weights.size() != surf.morph_positions.size())
            throw std::runtime_error("Invalid glTF default morph weights");
          for (double w : weights) {
            if (!std::isfinite(w))
              throw std::runtime_error("Nonfinite default morph weight");
            surf.default_morph_weights.push_back(float(w));
          }
        }
        out.surfaces.push_back(std::move(surf));
      }
    }
    if (out.surfaces.empty())
      throw std::runtime_error("No drawable VRM triangle meshes");
    const auto add_bind = [&](const std::string &name, const Value &item,
                              bool v1) {
      if (!item.IsObject())
        return;
      const auto &binds = field(item, v1 ? "morphTargetBinds" : "binds");
      if (!binds.IsArray())
        return;
      for (const auto &bind : binds.Get<Value::Array>()) {
        Bind b;
        b.mesh = v1 ? -1 : integer(field(bind, "mesh"));
        b.node = v1 ? integer(field(bind, "node")) : -1;
        b.target = integer(field(bind, "index"));
        b.weight =
            number(field(bind, "weight"), v1 ? 1 : 100) / (v1 ? 1.f : 100.f);
        if (b.target >= 0 && std::isfinite(b.weight))
          out.expressions[name].push_back(b);
      }
    };
    if (out.vrm_version < 0) {
      // Ordinary glTF animation channels are evaluated independently of VRM
      // tracking.
      size_t total_values = 0;
      for (const auto &animation : model.animations) {
        AnimationClip clip;
        clip.name = animation.name.empty()
                        ? "Animation " + std::to_string(out.clips.size() + 1)
                        : animation.name;
        std::set<std::pair<int, std::string>> targets;
        if (animation.channels.size() > 16384)
          throw std::runtime_error("Animation channel budget exceeded");
        for (const auto &channel : animation.channels) {
          if (!valid(channel.target_node, model.nodes.size()) ||
              !valid(channel.sampler, animation.samplers.size()) ||
              !targets.emplace(channel.target_node, channel.target_path).second)
            throw std::runtime_error("Invalid or duplicate animation channel");
          const auto &sampler = animation.samplers[channel.sampler];
          AnimationTrack track;
          track.node = channel.target_node;
          const auto &node = model.nodes[track.node];
          if (channel.target_path == "translation") {
            track.path = TrackPath::Translation;
            track.width = 3;
          } else if (channel.target_path == "rotation") {
            track.path = TrackPath::Rotation;
            track.width = 4;
          } else if (channel.target_path == "scale") {
            track.path = TrackPath::Scale;
            track.width = 3;
          } else if (channel.target_path == "weights") {
            track.path = TrackPath::Weights;
            if (!valid(node.mesh, model.meshes.size()) ||
                model.meshes[node.mesh].primitives.empty())
              throw std::runtime_error("Weights animation has no mesh");
            track.width = model.meshes[node.mesh].primitives[0].targets.size();
            if (!track.width || track.width > 128)
              throw std::runtime_error("Invalid animated morph target count");
            for (const auto &p : model.meshes[node.mesh].primitives)
              if (p.targets.size() != track.width)
                throw std::runtime_error("Inconsistent animated morph count");
          } else
            throw std::runtime_error("Unsupported glTF animation channel");
          if (track.path != TrackPath::Weights && !node.matrix.empty())
            throw std::runtime_error(
                "TRS animation requires TRS node, not matrix");
          if (sampler.interpolation == "STEP")
            track.interpolation = Interpolation::Step;
          else if (sampler.interpolation == "CUBICSPLINE")
            track.interpolation = Interpolation::CubicSpline;
          else if (sampler.interpolation != "LINEAR" &&
                   !sampler.interpolation.empty())
            throw std::runtime_error("Unsupported animation interpolation");
          Reader time(model, sampler.input), value(model, sampler.output);
          const size_t factor =
              track.interpolation == Interpolation::CubicSpline ? 3 : 1;
          if (time.components != 1 || !time.a->count ||
              time.a->count > 1000000 ||
              value.components !=
                  (track.path == TrackPath::Weights ? 1 : track.width) ||
              value.a->count !=
                  time.a->count * factor *
                      (track.path == TrackPath::Weights ? track.width : 1))
            throw std::runtime_error("Animation accessor count/type mismatch");
          const size_t elements = value.a->count * value.components;
          if (elements > 16 * 1024 * 1024 - total_values)
            throw std::runtime_error("Animation scalar budget exceeded");
          total_values += elements;
          track.times.reserve(time.a->count);
          track.values.reserve(elements);
          for (size_t i = 0; i < time.a->count; ++i) {
            float t = time.finite_float(i);
            if (t < 0 || (!track.times.empty() && t <= track.times.back()))
              throw std::runtime_error("Animation times must be nonnegative "
                                       "and strictly increasing");
            track.times.push_back(t);
          }
          for (size_t i = 0; i < value.a->count; ++i)
            for (size_t c = 0; c < value.components; ++c)
              track.values.push_back(value.finite_float(i, c));
          clip.duration = std::max(clip.duration, track.times.back());
          clip.tracks.push_back(std::move(track));
        }
        out.clips.push_back(std::move(clip));
      }
    } else if (out.vrm_version == 0) {
      const auto &groups =
          field(field(vrm, "blendShapeMaster"), "blendShapeGroups");
      if (groups.IsArray())
        for (const auto &group : groups.Get<Value::Array>())
          add_bind(string(field(group, "name")), group, false);
    } else {
      const auto &expr = field(vrm, "expressions");
      for (const char *type : {"preset", "custom"}) {
        const auto &list = field(expr, type);
        if (list.IsObject())
          for (const auto &[name, item] : list.Get<Value::Object>())
            add_bind(name, item, true);
      }
    }
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    out = {};
    return false;
  }
}
namespace {
Quat normalized_quat(Quat q) {
  const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (!std::isfinite(len) || len < 1e-8f)
    return {};
  return {q.x / len, q.y / len, q.z / len, q.w / len};
}
Quat slerp(Quat a, Quat b, float t) {
  a = normalized_quat(a);
  b = normalized_quat(b);
  float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (dot < 0) {
    b = {-b.x, -b.y, -b.z, -b.w};
    dot = -dot;
  }
  dot = std::clamp(dot, 0.f, 1.f);
  if (dot > .9995f)
    return normalized_quat({std::lerp(a.x, b.x, t), std::lerp(a.y, b.y, t),
                            std::lerp(a.z, b.z, t), std::lerp(a.w, b.w, t)});
  const float angle = std::acos(dot), sin_angle = std::sin(angle);
  const float x = std::sin((1 - t) * angle) / sin_angle,
              y = std::sin(t * angle) / sin_angle;
  return normalized_quat({x * a.x + y * b.x, x * a.y + y * b.y,
                          x * a.z + y * b.z, x * a.w + y * b.w});
}
} // namespace
Pose sample_clip(const Asset &asset, size_t index, double seconds, bool loop) {
  Pose pose;
  if (index >= asset.clips.size() || !std::isfinite(seconds))
    return pose;
  const auto &clip = asset.clips[index];
  double t = std::max(0.0, seconds);
  if (clip.duration > 0)
    t = loop ? std::fmod(t, clip.duration) : std::min(t, double(clip.duration));
  else
    t = 0;
  pose.nodes.resize(asset.nodes.size());
  for (const auto &track : clip.tracks) {
    const auto upper =
        std::upper_bound(track.times.begin(), track.times.end(), float(t));
    size_t a = upper == track.times.begin()
                   ? 0
                   : size_t(upper - track.times.begin() - 1);
    size_t b = std::min(a + 1, track.times.size() - 1);
    if (t <= track.times.front() || track.interpolation == Interpolation::Step)
      b = a;
    const bool cubic = track.interpolation == Interpolation::CubicSpline;
    const auto at = [&](size_t frame, size_t part, size_t component) {
      return track
          .values[(frame * (cubic ? 3 : 1) + part) * track.width + component];
    };
    const size_t value_part = cubic ? 1 : 0;
    const float dt = track.times[b] - track.times[a];
    const float u =
        dt > 0 ? std::clamp(float((t - track.times[a]) / dt), 0.f, 1.f) : 0.f;
    auto &node = pose.nodes[track.node];
    if (track.path == TrackPath::Rotation && !cubic) {
      const auto q = [&](size_t f) {
        return Quat{at(f, 0, 0), at(f, 0, 1), at(f, 0, 2), at(f, 0, 3)};
      };
      node.rotation = slerp(q(a), q(b), u);
      continue;
    }
    const auto get = [&](size_t c) {
      const float v0 = at(a, value_part, c), v1 = at(b, value_part, c);
      if (a == b)
        return v0;
      if (!cubic)
        return std::lerp(v0, v1, u);
      const float u2 = u * u, u3 = u2 * u;
      return (2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * dt * at(a, 2, c) +
             (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * dt * at(b, 0, c);
    };
    switch (track.path) {
    case TrackPath::Translation:
      node.translation = Vec3{get(0), get(1), get(2)};
      break;
    case TrackPath::Scale:
      node.scale = Vec3{get(0), get(1), get(2)};
      break;
    case TrackPath::Rotation:
      node.rotation = normalized_quat({get(0), get(1), get(2), get(3)});
      break;
    case TrackPath::Weights:
      node.morph_weights.resize(track.width);
      for (size_t i = 0; i < track.width; ++i)
        node.morph_weights[i] = get(i);
      break;
    }
  }
  return pose;
}
std::vector<FrameSurface> deform(const Asset &asset, const Pose &pose) {
  return deform(asset, pose, nullptr);
}
std::vector<FrameSurface> deform(const Asset &asset, const Pose &pose,
                                 DeformStats *stats) {
  DeformWorkspace workspace;
  deform_into(asset, pose, workspace, stats);
  return std::move(workspace.frame);
}
void deform_into(const Asset &asset, const Pose &pose,
                 DeformWorkspace &workspace, DeformStats *stats,
                 DeformBackend backend) {
  workspace.rust_surfaces = workspace.cpp_surfaces = 0;
#ifndef SIGHT_HAVE_RUST_VRM_CORE
  (void)backend;
#endif
  if (stats)
    *stats = {};
  auto resize = [&](auto &buffer, size_t count) {
    if (stats && count > buffer.capacity())
      ++stats->workspace_growths;
    buffer.resize(count);
  };
  auto &global = workspace.global;
  auto &visited = workspace.visited;
  resize(global, asset.nodes.size());
  resize(visited, asset.nodes.size());
  std::fill(visited.begin(), visited.end(), uint8_t{0});
  auto visit = [&](auto &&self, int n, int depth) -> void {
    if (depth > int(asset.nodes.size()) || visited[n] == 2)
      return;
    if (visited[n] == 1)
      throw std::runtime_error("Cycle in VRM nodes");
    visited[n] = 1;
    const auto &node = asset.nodes[n];
    const auto *direct =
        size_t(n) < pose.nodes.size() ? &pose.nodes[n] : nullptr;
    auto local =
        node.use_matrix
            ? node.matrix
            : trs(direct && direct->translation ? *direct->translation
                                                : node.translation,
                  direct && direct->rotation ? *direct->rotation
                                             : node.rotation,
                  direct && direct->scale ? *direct->scale : node.scale);
    for (const auto &[bone, index] : asset.bones)
      if (index == n) {
        if (auto it = pose.bone_rotation.find(bone);
            it != pose.bone_rotation.end())
          local = multiply(local, trs({}, it->second, {1, 1, 1}));
        break;
      }
    if (node.parent >= 0) {
      self(self, node.parent, depth + 1);
      global[n] = multiply(global[node.parent], local);
    } else
      global[n] = local;
    visited[n] = 2;
  };
  for (size_t i = 0; i < asset.nodes.size(); ++i)
    visit(visit, int(i), 0);
  // Products are pose-local and skin-local (inverse binds can differ
  // even for the same node). Share them across all surfaces using a skin.
  // Lazily compute only joints referenced by a positive vertex weight.
  auto &palettes = workspace.palettes;
  resize(palettes, asset.skins.size());
  for (auto &palette : palettes)
    std::fill(palette.begin(), palette.end(), std::nullopt);
#ifdef SIGHT_HAVE_RUST_VRM_CORE
  // The contiguous FFI palette belongs to a skin and this evaluation,
  // not a surface. Reuse capacity but invalidate all prior pose data.
  if (backend == DeformBackend::Auto) {
    resize(workspace.rust_palettes, asset.skins.size());
    for (auto &staged : workspace.rust_palettes)
      staged.ready = false;
  }
#endif
  auto &out = workspace.frame;
  resize(out, asset.surfaces.size());
  for (size_t s = 0; s < asset.surfaces.size(); ++s) {
    const auto &surface = asset.surfaces[s];
    const bool skinned_surface = valid(surface.skin, asset.skins.size());
    const Skin *skin = skinned_surface ? &asset.skins[surface.skin] : nullptr;
    auto *palette = skinned_surface ? &palettes[surface.skin] : nullptr;
    if (palette)
      resize(*palette, skin->joints.size());
    auto &dst = out[s].positions;
    resize(dst, surface.vertices.size());
    auto &weights = workspace.weights;
    resize(weights, surface.morph_positions.size());
    std::fill(weights.begin(), weights.end(), 0.f);
    if (asset.vrm_version < 0) {
      const auto *direct = valid(surface.node, pose.nodes.size())
                               ? &pose.nodes[surface.node]
                               : nullptr;
      const auto &source = direct && !direct->morph_weights.empty()
                               ? direct->morph_weights
                               : surface.default_morph_weights;
      if (source.size() == weights.size())
        std::copy(source.begin(), source.end(), weights.begin());
    }
    for (const auto &[name, value] : pose.expressions) {
      const auto it = asset.expressions.find(name);
      if (it == asset.expressions.end() || value <= 0)
        continue;
      for (const auto &bind : it->second) {
        if (bind.target < 0 || size_t(bind.target) >= weights.size())
          continue;
        if (bind.node >= 0 && bind.node != surface.node)
          continue;
        if (bind.mesh >= 0 && bind.mesh != surface.mesh)
          continue;
        weights[bind.target] =
            std::clamp(weights[bind.target] + bind.weight * value, 0.f, 1.f);
      }
    }
    // Compact only after all binds have accumulated and clamped.
    // Preserve target order and the original skip predicate (including
    // its behavior for nonfinite weights), without a perceptual cutoff.
    auto &active = workspace.active_morphs;
    if (weights.size() > active.capacity()) {
      active.reserve(weights.size());
      if (stats)
        ++stats->workspace_growths;
    }
    active.clear();
    for (size_t m = 0; m < weights.size(); ++m)
      if (asset.vrm_version < 0 ? weights[m] != 0 : !(weights[m] <= 0))
        active.push_back(m);
    if (stats)
      stats->morph_vertex_visits += uint64_t(dst.size()) * active.size();
#ifdef SIGHT_HAVE_RUST_VRM_CORE
    // Local real-avatar sweep favored 2048 over 4096 and 1024.
    // This is a conservative opt-in policy, not a universal crossover.
    constexpr size_t min_rust_surface_vertices = 2048;
    if (backend == DeformBackend::Auto &&
        dst.size() >= min_rust_surface_vertices && active.size() <= 128 &&
        (skin || !surface.morph_positions.empty()) &&
        std::none_of(weights.begin(), weights.end(),
                     [](float w) { return w < 0; })) {
      const Mat4 *matrix_data = nullptr;
      size_t matrix_count = 0;
      if (skin) {
        auto &staged = workspace.rust_palettes[surface.skin];
        auto &matrices = staged.matrices;
        if (!staged.ready) {
          resize(matrices, skin->joints.size());
          for (size_t j = 0; j < matrices.size(); ++j) {
            auto &matrix = (*palette)[j];
            if (!matrix) {
              matrix.emplace(multiply(global[skin->joints[j]],
                                      skin->inverse_bind[j]));
              if (stats)
                ++stats->joint_matrix_products;
            }
            matrices[j] = *matrix;
          }
          staged.ready = true;
          if (stats) {
            ++stats->rust_palette_stages;
            stats->rust_palette_matrices += matrices.size();
          }
        }
        matrix_data = matrices.data();
        matrix_count = matrices.size();
      }
      std::array<RawMorph, 128> morphs{};
      for (size_t j = 0; j < active.size(); ++j) {
        const auto m = active[j];
        morphs[j] = {surface.morph_positions[m].data(), weights[m]};
      }
      if (sight_vrm_deform_surface_v1(
              surface.vertices.data(), dst.size(), morphs.data(), active.size(),
              matrix_data, matrix_count, &global[surface.node],
              dst.data(), dst.size())) {
        ++workspace.rust_surfaces;
        if (stats && skin)
          for (const auto &vertex : surface.vertices)
            for (int k = 0; k < 4; ++k)
              if (!(vertex.weights[k] <= 0) &&
                  valid(vertex.joints[k], skin->joints.size()))
                ++stats->skin_influences;
        continue;
      }
      // Rejected foreign contracts leave the destination unchanged.
      // Recompute the complete surface through the ordinary C++ path.
    }
#endif
    ++workspace.cpp_surfaces;
    for (size_t i = 0; i < dst.size(); ++i) {
      auto p = surface.vertices[i].position;
      for (const size_t m : active) {
        const auto w = weights[m];
        const auto &d = surface.morph_positions[m][i];
        p.x += d.x * w;
        p.y += d.y * w;
        p.z += d.z * w;
      }
      const auto &v = surface.vertices[i];
      if (skin) {
        Vec3 mixed{};
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
          const float w = v.weights[k];
          if (w <= 0 || !valid(v.joints[k], skin->joints.size()))
            continue;
          const auto index = v.joints[k];
          auto &matrix = (*palette)[index];
          if (!matrix) {
            matrix.emplace(multiply(global[skin->joints[index]],
                                    skin->inverse_bind[index]));
            if (stats)
              ++stats->joint_matrix_products;
          }
          if (stats)
            ++stats->skin_influences;
          const auto skinned = transform_point(*matrix, p);
          mixed.x += skinned.x * w;
          mixed.y += skinned.y * w;
          mixed.z += skinned.z * w;
          sum += w;
        }
        dst[i] = sum > 0 ? Vec3{mixed.x / sum, mixed.y / sum, mixed.z / sum}
                         : transform_point(global[surface.node], p);
      } else
        dst[i] = transform_point(global[surface.node], p);
    }
  }
}
} // namespace sight::vrm
