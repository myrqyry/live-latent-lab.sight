#include "common/preferences.hpp"
// Native OBS avatar source: glTF/VRM geometry, morphs and skinning are
// drawn through libobs, not Chromium/OBS Browser Source.
#include "core/tracking_signal_bus.hpp"
#include "core/tracking_discovery.hpp"
#include "vrm/vrm_asset.hpp"
#include "vrm/vrm_coverage.hpp"
#include "vrm/vrm_tracking.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <graphics/graphics.h>
#include <memory>
#include <mutex>
#include <optional>
#include <obs-module.h>
#include <string>
#include <thread>
#include <util/platform.h>
#include <vector>

namespace {
constexpr const char *Shader = R"EFFECT(
uniform float4x4 ViewProj;
uniform texture2d avatar_image;
uniform float4 avatar_tint;
uniform float alpha_cutoff;
uniform float model_light;
sampler_state linear_clamp {
    Filter=Linear;
    AddressU=Clamp;
    AddressV=Clamp;
};
struct VIn { float4 position:POSITION; float2 uv:TEXCOORD0; float3 normal:NORMAL; };
struct VOut { float4 position:POSITION; float2 uv:TEXCOORD0; float3 normal:TEXCOORD1; };
VOut VSMain(VIn v_in) {
    VOut o;
    o.position=mul(float4(v_in.position.xyz,1.0),ViewProj);
    o.uv=v_in.uv;
    o.normal=v_in.normal;
    return o;
}
float4 PSMain(VOut v_in):TARGET {
    float4 color=avatar_image.Sample(linear_clamp,v_in.uv)*avatar_tint;
    if(color.a<alpha_cutoff)discard;
    float3 n=v_in.normal*rsqrt(max(dot(v_in.normal,v_in.normal),0.000001));
    float diffuse=0.65+0.35*max(0.0,dot(n,float3(0.2,0.4,0.894427)));
    color.rgb*=lerp(1.0,diffuse,model_light);
    return color;
}
technique Draw {
    pass {vertex_shader=VSMain(v_in);pixel_shader=PSMain(v_in);}
}
)EFFECT";
struct Settings {
  std::string model_path;
  std::string face_channel = "face";
  std::string body_channel = "body";
  std::string hand_channel = "hand";
  bool hands_drive_arms = false;
  bool animate_fingers = true;
  bool rotate_wrists = true;
  bool flip_hand_labels = false;
  float hand_easing_ms = 150.f;
  float face_easing_ms = 150.f;
  float lost_return_ms = 0.f;
  float lost_hold_ms = 700.f;
  uint32_t width = 720, height = 1280;
  bool portrait = false;
  float zoom = 1.f;
  unsigned tracking_ms = 750;
  float body_easing_ms = 220.f;
  float torso_strength = 1.f;
  float resting_arm_degrees = 65.f;
  int clip_index = 0;
  bool clip_play = true, clip_loop = true;
  float clip_speed = 1.f;
  float model_yaw = 0.f, model_pitch = 0.f, model_light = .2f;
};
struct GPU {
  struct Mesh {
    gs_vertbuffer_t *vertices = nullptr;
    gs_indexbuffer_t *indices = nullptr;
    // Source vertex IDs in compact first-reference order.
    std::vector<uint32_t> source_vertices;
    bool uploaded = false;
    bool normals_ready = false;
    std::vector<sight::vrm::Vec3> normal_scratch;
  };
  std::vector<Mesh> streams;
  std::vector<gs_texture_t *> images;
  gs_texture_t *white = nullptr;
  gs_effect_t *shader = nullptr;
  gs_texrender_t *render_target = nullptr;
  sight::vrm::Vec3 min{}, max{};
  bool has_bounds = false;
  // Both the retained pose and its world-space geometry belong to this
  // loaded asset. destroy_gpu resets them on model replacement.
  std::optional<sight::vrm::Pose> last_pose;
  sight::vrm::DeformWorkspace deformation;
};
struct Source {
  obs_source_t *context = nullptr;
  std::mutex mutex;
  std::condition_variable cv;
  bool stop = false;
  uint64_t desired_generation = 0, staged_generation = 0;
  Settings config{};
  std::unique_ptr<sight::vrm::Asset> staged;
  std::string staged_error;
  bool has_update = false;
  std::thread worker;
  sight::vrm::Asset model;
  GPU gpu;
  bool model_ready = false;
  // Playback time is owned only by the render thread; UI controls are copied
  // from config.
  double clip_seconds = 0.;
  int last_clip = -2;
  uint64_t last_restart = 0;
  std::chrono::steady_clock::time_point last_draw{};
  std::atomic<uint64_t> restart_generation{0};
  std::atomic<double> playback_seconds{0.};
  std::atomic<int64_t> playback_clip{-1}, playback_count{0};
  std::vector<std::string> clip_names;
  bool generic_loaded = false, asset_loaded = false;
  bool warned = false;
  std::atomic<int64_t> mesh_vertices{0}, mesh_indices{0};
  std::atomic<int64_t> mesh_uploads{0}, mesh_reuses{0};
  std::atomic<int64_t> deform_computed{0}, deform_reused{0};
  std::atomic<int64_t> rust_surfaces{0}, cpp_surfaces{0};
  // Touched only on the OBS render thread. Reset whenever a new model loads.
  sight::vrm::FacePoseState face_state{};
  sight::vrm::BodyPoseState body_state{};
  sight::vrm::HandPoseState hand_state{};
  // Produced on the render thread at most once per second; read by the UI
  // Properties callback under the pre-existing mutex, never touching live
  // render-thread pose state from the OBS UI thread.
  std::chrono::steady_clock::time_point next_coverage_update{};
  std::string latest_coverage = "Waiting for first rendered avatar frame.";
};
void destroy_gpu(GPU &gpu) {
  for (auto &stream : gpu.streams) {
    if (stream.indices)
      gs_indexbuffer_destroy(stream.indices);
    if (stream.vertices)
      gs_vertexbuffer_destroy(stream.vertices);
  }
  for (auto *image : gpu.images)
    if (image)
      gs_texture_destroy(image);
  if (gpu.white)
    gs_texture_destroy(gpu.white);
  if (gpu.shader)
    gs_effect_destroy(gpu.shader);
  if (gpu.render_target)
    gs_texrender_destroy(gpu.render_target);
  gpu = {};
}
void worker(Source *s) {
  uint64_t handled = 0;
  while (true) {
    uint64_t generation;
    std::string path;
    {
      std::unique_lock lock(s->mutex);
      s->cv.wait(lock,
                 [&] { return s->stop || s->desired_generation != handled; });
      if (s->stop)
        return;
      generation = s->desired_generation;
      path = s->config.model_path;
    }
    std::unique_ptr<sight::vrm::Asset> model;
    std::string error;
    if (!path.empty()) {
      std::error_code ec;
      const auto size = std::filesystem::file_size(path, ec);
      if (ec || size > 128 * 1024 * 1024ull) {
        error = "3D model unreadable or exceeds 128 MiB";
      } else {
        model = std::make_unique<sight::vrm::Asset>();
        if (!sight::vrm::load(path, *model, error))
          model.reset();
      }
    }
    {
      std::lock_guard lock(s->mutex);
      handled = generation;
      if (s->stop)
        return;
      if (generation != s->desired_generation)
        continue;
      s->staged_generation = generation;
      s->staged = std::move(model);
      s->staged_error = std::move(error);
      s->has_update = true;
    }
  }
}
bool create_gpu(Source *s) {
  auto &g = s->gpu;
  const auto &model = s->model;
  char *diagnostic = nullptr;
  g.shader = gs_effect_create(Shader, "sight-vrm-avatar.effect", &diagnostic);
  if (diagnostic) {
    blog(LOG_WARNING, "[Sight/VRM] Shader: %s", diagnostic);
    bfree(diagnostic);
  }
  if (!g.shader)
    return false;
  const uint8_t white[4] = {255, 255, 255, 255};
  const uint8_t *white_pixels = white;
  g.white = gs_texture_create(1, 1, GS_RGBA, 1, &white_pixels, 0);
  if (!g.white)
    return false;
  for (const auto &image : model.images) {
    gs_texture_t *texture = nullptr;
    if (image.width > 0 && image.height > 0 && !image.rgba.empty()) {
      const uint8_t *pixels = image.rgba.data();
      texture =
          gs_texture_create(image.width, image.height, GS_RGBA, 1, &pixels, 0);
    }
    g.images.push_back(texture);
  }
  g.render_target = gs_texrender_create(GS_RGBA, GS_Z24_S8);
  if (!g.render_target)
    return false;
  const auto neutral = sight::vrm::deform(model, {});
  for (size_t index = 0; index < model.surfaces.size(); ++index) {
    const auto &surface = model.surfaces[index];
    auto &mesh = g.streams.emplace_back();
    const auto count = surface.triangles.size();
    if (count) {
      // Preserve triangle order and seams: share only identical source
      // vertex IDs, never merge vertices by approximate position.
      std::vector<uint32_t> remap(surface.vertices.size(), UINT32_MAX);
      std::vector<uint32_t> indices;
      indices.reserve(count);
      for (uint32_t v : surface.triangles) {
        if (remap[v] == UINT32_MAX) {
          remap[v] = uint32_t(mesh.source_vertices.size());
          mesh.source_vertices.push_back(v);
        }
        indices.push_back(remap[v]);
      }
      auto *data = gs_vbdata_create();
      data->num = mesh.source_vertices.size();
      data->points = (vec3 *)bzalloc(data->num * sizeof(vec3));
      data->normals = (vec3 *)bzalloc(data->num * sizeof(vec3));
      data->num_tex = 1;
      data->tvarray = (gs_tvertarray *)bzalloc(sizeof(gs_tvertarray));
      data->tvarray[0].width = 2;
      data->tvarray[0].array = bzalloc(data->num * sizeof(vec2));
      auto *uv = (vec2 *)data->tvarray[0].array;
      for (size_t j = 0; j < data->num; ++j) {
        const auto &vertex = surface.vertices[mesh.source_vertices[j]];
        vec2_set(&uv[j], vertex.u, vertex.v);
        vec3_set(&data->normals[j], 0, 0, 1);
      }
      mesh.vertices = gs_vertexbuffer_create(data, GS_DYNAMIC);
      if (!mesh.vertices)
        return false;
      auto *owned = bmemdup(indices.data(), count * sizeof(uint32_t));
      mesh.indices = gs_indexbuffer_create(GS_UNSIGNED_LONG, owned, count, 0);
      if (!mesh.indices)
        return false;
    }
    for (const auto pos : neutral[index].positions) {
      if (!g.has_bounds) {
        g.min = g.max = pos;
        g.has_bounds = true;
      } else {
        g.min.x = std::min(g.min.x, pos.x);
        g.max.x = std::max(g.max.x, pos.x);
        g.min.y = std::min(g.min.y, pos.y);
        g.max.y = std::max(g.max.y, pos.y);
        g.min.z = std::min(g.min.z, pos.z);
        g.max.z = std::max(g.max.z, pos.z);
      }
    }
  }
  int64_t vertices = 0, indices = 0;
  for (const auto &mesh : g.streams) {
    vertices += mesh.source_vertices.size();
    if (mesh.indices) indices += gs_indexbuffer_get_num_indices(mesh.indices);
  }
  s->mesh_vertices = vertices;
  s->mesh_indices = indices;
  return g.has_bounds;
}
void collect_loaded(Source *s) {
  std::unique_ptr<sight::vrm::Asset> next;
  std::string error;
  {
    std::lock_guard lock(s->mutex);
    if (!s->has_update)
      return;
    s->has_update = false;
    if (s->staged_generation != s->desired_generation) {
      s->staged.reset();
      return;
    }
    next = std::move(s->staged);
    error = std::move(s->staged_error);
  }
  destroy_gpu(s->gpu);
  s->mesh_vertices = 0;
  s->mesh_indices = 0;
  s->model = {};
  s->model_ready = false;
  s->face_state = {};
  s->body_state = {};
  s->hand_state = {};
  s->next_coverage_update = {};
  s->last_draw = {};
  s->clip_seconds = 0;
  s->last_clip = -2;
  s->playback_count = 0;
  s->playback_clip = -1;
  s->playback_seconds = 0;
  {
    std::lock_guard lock(s->mutex);
    s->latest_coverage =
        error.empty() ? "Loading model; waiting for first rendered frame."
                      : error;
    s->clip_names.clear();
    s->generic_loaded = false;
    s->asset_loaded = false;
  }
  if (!next) {
    if (!error.empty())
      blog(LOG_ERROR, "[Sight/VRM] Model load failed: %s", error.c_str());
    obs_source_update_properties(s->context);
    return;
  }
  s->model = std::move(*next);
  if (!create_gpu(s)) {
    blog(LOG_ERROR, "[Sight/VRM] GPU model resources failed");
    {
      std::lock_guard lock(s->mutex);
      s->latest_coverage = "GPU model resources failed";
    }
    destroy_gpu(s->gpu);
    s->model = {};
    obs_source_update_properties(s->context);
    return;
  }
  s->model_ready = true;
  {
    std::lock_guard lock(s->mutex);
    s->asset_loaded = true;
    if (s->model.vrm_version < 0) {
      s->generic_loaded = true;
      for (const auto &clip : s->model.clips)
        s->clip_names.push_back(clip.name);
      s->playback_count = s->clip_names.size();
      s->latest_coverage =
          "Native glTF model; " + std::to_string(s->model.surfaces.size()) +
          " surfaces, " + std::to_string(s->clip_names.size()) +
          " animation clips.";
    }
  }
  // One property refresh per completed asset load, after releasing our lock.
  // OBS's frontend queues this signal to its UI thread. Unlike the tracking
  // coverage snapshot, clip names and source controls must update on file
  // change.
  obs_source_update_properties(s->context);
  if (s->model.vrm_version < 0) {
    blog(LOG_INFO,
         "[Sight/3D] NATIVE_GLTF_SOURCE_READY (%zu surfaces, %zu clips)",
         s->model.surfaces.size(), s->model.clips.size());
    return;
  }
  // Installation probe: distinguish this corrected runtime from an older
  // Sight binary that might still be found on the OBS plugin search path.
  blog(LOG_INFO, "[Sight/VRM] PITCH_FIX_ACTIVE_20261104_B714");
  blog(LOG_INFO, "[Sight/VRM] HEAD_YAW_HAND_ALIGNMENT_20261104_K421");
  blog(LOG_INFO, "[Sight/VRM] BODY_FUSION_ACTIVE_20261104_R631");
  blog(LOG_INFO, "[Sight/VRM] RELAXED_HOLD_EASE_ACTIVE_20261104_N638");
  blog(LOG_INFO, "[Sight/VRM] HAND_WRIST_IK_ACTIVE_20261104_W913");
  blog(LOG_INFO, "[Sight/VRM] PALM_WRIST_ROTATION_ACTIVE_20261104_C519");
  blog(LOG_INFO, "[Sight/VRM] FINGER_BIND_PALM_FLEX_ACTIVE_20261104_S916");
  blog(LOG_INFO, "[Sight/VRM] FACE_CONTINUITY_ACTIVE_20261104_F284");
  blog(LOG_INFO, "[Sight/VRM] WORLD_LANDMARK_DATA_ACTIVE_20261104_M438");
  blog(LOG_INFO, "[Sight/VRM] RIG_COVERAGE_PROPERTIES_ACTIVE_20261104_D726");
  blog(LOG_INFO, "[Sight/VRM] MATRIX_TRS_RIG_INTEROP_ACTIVE_20261104_B903");
  blog(LOG_INFO, "[Sight/VRM] SPINE_RETARGET_ACTIVE_20261104_T762");
  blog(LOG_INFO,
       "[Sight/VRM] NATIVE_VRM_SOURCE_READY_20261104 (%zu surfaces, VRM %s)",
       s->model.surfaces.size(), s->model.vrm_version ? "1.0" : "0.x");
}
// Compare all effective pose inputs exactly, including floating-point
// representation. No motion threshold, hash collision, or time shortcut.
bool same_pose(const sight::vrm::Pose &a, const sight::vrm::Pose &b) {
  const auto exact = [](const float &x, const float &y) {
    return std::isfinite(x) && std::isfinite(y) &&
           std::memcmp(&x, &y, sizeof(float)) == 0;
  };
  const auto eq3 = [&](const sight::vrm::Vec3 &l, const sight::vrm::Vec3 &r) {
    return exact(l.x, r.x) && exact(l.y, r.y) && exact(l.z, r.z);
  };
  const auto eq4 = [&](const sight::vrm::Quat &l, const sight::vrm::Quat &r) {
    return exact(l.x, r.x) && exact(l.y, r.y) && exact(l.z, r.z) &&
           exact(l.w, r.w);
  };
  const auto opt = [](const auto &l, const auto &r, const auto &eq) {
    return bool(l) == bool(r) && (!l || eq(*l, *r));
  };
  if (a.nodes.size() != b.nodes.size())
    return false;
  for (size_t i = 0; i < a.nodes.size(); ++i) {
    const auto &l = a.nodes[i], &r = b.nodes[i];
    if (!opt(l.translation, r.translation, eq3) ||
        !opt(l.rotation, r.rotation, eq4) || !opt(l.scale, r.scale, eq3) ||
        l.morph_weights.size() != r.morph_weights.size() ||
        !std::equal(l.morph_weights.begin(), l.morph_weights.end(),
                    r.morph_weights.begin(), exact))
      return false;
  }
  return a.bone_rotation.size() == b.bone_rotation.size() &&
      a.expressions.size() == b.expressions.size() &&
      std::equal(a.bone_rotation.begin(), a.bone_rotation.end(),
                 b.bone_rotation.begin(), [&](const auto &l, const auto &r) {
        return l.first == r.first && exact(l.second.x,r.second.x) &&
            exact(l.second.y,r.second.y) && exact(l.second.z,r.second.z) &&
            exact(l.second.w,r.second.w);
      }) &&
      std::equal(a.expressions.begin(), a.expressions.end(),
                 b.expressions.begin(), [&](const auto &l, const auto &r) {
        return l.first == r.first && exact(l.second,r.second);
      });
}
void draw(Source *s, const Settings &config) {
  const auto &a = s->model;
  auto &g = s->gpu;
  const auto now = std::chrono::steady_clock::now();
  sight::vrm::Pose pose;
  const bool generic = a.vrm_version < 0;
  if (generic) {
    const int clip =
        config.clip_index < 0 || a.clips.empty()
            ? -1
            : (size_t(config.clip_index) < a.clips.size() ? config.clip_index
                                                          : 0);
    const auto restart = s->restart_generation.load();
    if (clip != s->last_clip || restart != s->last_restart) {
      s->clip_seconds = 0;
      s->last_clip = clip;
      s->last_restart = restart;
      s->last_draw = now;
    }
    const auto delta =
        s->last_draw.time_since_epoch().count()
            ? std::chrono::duration<double>(now - s->last_draw).count()
            : 0.;
    s->last_draw = now;
    if (clip >= 0) {
      const double duration = a.clips[clip].duration;
      if (config.clip_play && delta >= 0 && delta < .25)
        s->clip_seconds += delta * config.clip_speed;
      if (duration > 0)
        s->clip_seconds = config.clip_loop
                              ? std::fmod(s->clip_seconds, duration)
                              : std::min(s->clip_seconds, duration);
      else
        s->clip_seconds = 0;
      pose = sight::vrm::sample_clip(a, size_t(clip), s->clip_seconds, false);
    }
    s->playback_seconds = s->clip_seconds;
    s->playback_clip = clip;
  } else {
    sight::TrackingSignal face;
    const auto age = std::chrono::milliseconds(config.tracking_ms);
    const auto *f =
        sight::TrackingSignalBus::read(config.face_channel, age, face)
            ? &face
            : nullptr;
    sight::TrackingSignal body;
    const auto *b =
        sight::TrackingSignalBus::read(config.body_channel, age, body)
            ? &body
            : nullptr;
    sight::TrackingSignal hands;
    const auto *h =
        (config.hands_drive_arms || config.animate_fingers ||
         config.rotate_wrists) &&
                sight::TrackingSignalBus::read(config.hand_channel, age, hands)
            ? &hands
            : nullptr;
    // The face owns head and expressions. Body owns chest and arm pose;
    // optional hands override arms on their own side when in frame.
    // Finger articulation is orthogonal and can be disabled independently.
    pose = sight::vrm::ease_face_pose(
        a, f, s->face_state, now, config.face_easing_ms, config.lost_return_ms,
        config.lost_hold_ms);
    const auto body_pose = sight::vrm::ease_body_pose(
        a, b, s->body_state, now, config.body_easing_ms,
        config.resting_arm_degrees, h, config.hands_drive_arms,
        config.flip_hand_labels, f, config.lost_return_ms, config.lost_hold_ms,
        config.torso_strength);
    for (const auto &[name, rotation] : body_pose.bone_rotation)
      pose.bone_rotation[name] = rotation;
    if (config.animate_fingers || config.rotate_wrists) {
      const auto hand_pose = sight::vrm::ease_hand_pose(
          a, h, s->hand_state, now, config.hand_easing_ms,
          config.flip_hand_labels, config.lost_return_ms, config.lost_hold_ms,
          config.rotate_wrists, &body_pose, config.animate_fingers);
      for (const auto &[name, rotation] : hand_pose.bone_rotation)
        pose.bone_rotation[name] = rotation;
    } else {
      s->hand_state = {};
    }
    if (now >= s->next_coverage_update) {
      const sight::vrm::CoverageInput coverage{a,
                                               s->face_state,
                                               s->body_state,
                                               s->hand_state,
                                               config.lost_return_ms,
                                               config.lost_hold_ms,
                                               config.rotate_wrists,
                                               config.animate_fingers,
                                               config.hands_drive_arms,
                                               f,
                                               b,
                                               h};
      auto summary = sight::vrm::format_coverage(coverage, now);
      {
        std::lock_guard lock(s->mutex);
        s->latest_coverage = std::move(summary);
      }
      s->next_coverage_update = now + std::chrono::seconds(1);
    }
  }
  // Easing and tracking loss are evaluated above on every render. Only
  // pure world-space deformation is memoized; framing stays independent.
  if (!g.last_pose || !same_pose(*g.last_pose, pose)) {
    sight::vrm::deform_into(a, pose, g.deformation, nullptr,
                           sight::vrm::DeformBackend::Auto);
    s->rust_surfaces += g.deformation.rust_surfaces;
    s->cpp_surfaces += g.deformation.cpp_surfaces;
    g.last_pose = std::move(pose);
    ++s->deform_computed;
  } else {
    ++s->deform_reused;
  }
  const auto &frame = g.deformation.frame;
  const float width = float(config.width), height = float(config.height);
  const auto center =
      sight::vrm::Vec3{(g.min.x + g.max.x) * .5f, (g.min.y + g.max.y) * .5f,
                       (g.min.z + g.max.z) * .5f};
  const float yaw = config.model_yaw * .01745329252f,
              pitch = config.model_pitch * .01745329252f;
  const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch),
              sp = std::sin(pitch);
  const auto rotated = [&](sight::vrm::Vec3 p) {
    const float x = cy * p.x + sy * p.z, z = -sy * p.x + cy * p.z;
    return sight::vrm::Vec3{x, cp * p.y - sp * z, sp * p.y + cp * z};
  };
  float body_height = std::max(.1f, g.max.y - g.min.y);
  float body_width = std::max(.1f, g.max.x - g.min.x);
  float depth_scale = 1.f;
  if (generic) {
    float max_x = 0, max_y = 0, max_z = 0;
    for (float x : {g.min.x, g.max.x})
      for (float y : {g.min.y, g.max.y})
        for (float z : {g.min.z, g.max.z}) {
          const auto v = rotated({x - center.x, y - center.y, z - center.z});
          max_x = std::max(max_x, std::abs(v.x));
          max_y = std::max(max_y, std::abs(v.y));
          max_z = std::max(max_z, std::abs(v.z));
        }
    body_width = std::max(.001f, 2 * max_x);
    body_height = std::max(.001f, 2 * max_y);
    depth_scale = 1.f / std::max(.001f, 2 * max_z);
  }
  const float target_h = body_height * (config.portrait ? .68f : 1.22f);
  const float scale =
      std::min(height / target_h, width / (body_width * 1.14f)) * config.zoom;
  const float focus_y =
      generic ? 0.f : g.min.y + body_height * (config.portrait ? .74f : .53f);
  const float focus_x =
      generic ? 0.f
              : (g.min.x + g.max.x) * .5f * (a.vrm_version == 0 ? -1.f : 1.f);
  const float focus_z =
      generic ? 0.f
              : (g.min.z + g.max.z) * .5f * (a.vrm_version == 0 ? -1.f : 1.f);
  gs_texrender_reset(g.render_target);
  if (!gs_texrender_begin(g.render_target, config.width, config.height))
    return;
  const vec4 clear = {};
  gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &clear, 1, 0);
  gs_projection_push();
  gs_matrix_push();
  gs_matrix_identity();
  gs_ortho(0, width, 0, height, -100, 100);
  gs_blend_state_push();
  gs_enable_depth_test(true);
  gs_depth_function(GS_LESS);
  gs_enable_blending(true);
  gs_blend_function(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);
  const auto previous_cull = gs_get_cull_mode();
  gs_set_cull_mode(GS_NEITHER);
  for (size_t i = 0; i < a.surfaces.size(); ++i) {
    const auto &surface = a.surfaces[i];
    auto &mesh = g.streams[i];
    auto *vb = mesh.vertices;
    if (!vb || !mesh.indices)
      continue;
    auto *points = gs_vertexbuffer_get_data(vb)->points;
    bool changed = !mesh.uploaded;
    for (size_t j = 0; j < mesh.source_vertices.size(); ++j) {
      auto pos = frame[i].positions[mesh.source_vertices[j]];
      // VRM 0.x uses the opposite model-facing convention from 1.0.
      if (a.vrm_version == 0) {
        pos.x = -pos.x;
        pos.z = -pos.z;
      }
      if (generic)
        pos = rotated({pos.x - center.x, pos.y - center.y, pos.z - center.z});
      const float x = width * .5f + (pos.x - focus_x) * scale;
      const float y = height * .5f - (pos.y - focus_y) * scale;
      const float z = (pos.z - focus_z) * depth_scale;
      if (points[j].x != x || points[j].y != y || points[j].z != z) {
        vec3_set(&points[j], x, y, z);
        changed = true;
      }
    }
    if (generic && config.model_light > 0 && (changed || !mesh.normals_ready)) {
      auto &normals = mesh.normal_scratch;
      normals.assign(surface.vertices.size(), {});
      const auto &vertices = frame[i].positions;
      for (size_t t = 0; t + 2 < surface.triangles.size(); t += 3) {
        const auto ia = surface.triangles[t], ib = surface.triangles[t + 1],
                   ic = surface.triangles[t + 2];
        const auto aa = vertices[ia], bb = vertices[ib], cc = vertices[ic];
        const sight::vrm::Vec3 ab{bb.x - aa.x, bb.y - aa.y, bb.z - aa.z},
            ac{cc.x - aa.x, cc.y - aa.y, cc.z - aa.z};
        const sight::vrm::Vec3 n{ab.y * ac.z - ab.z * ac.y,
                                 ab.z * ac.x - ab.x * ac.z,
                                 ab.x * ac.y - ab.y * ac.x};
        for (auto v : {ia, ib, ic}) {
          normals[v].x += n.x;
          normals[v].y += n.y;
          normals[v].z += n.z;
        }
      }
      auto *data = gs_vertexbuffer_get_data(vb);
      for (size_t j = 0; j < mesh.source_vertices.size(); ++j) {
        const auto n = rotated(normals[mesh.source_vertices[j]]);
        vec3_set(&data->normals[j], n.x, n.y, n.z);
      }
      mesh.normals_ready = true;
      changed = true;
    } else if (generic && changed)
      mesh.normals_ready = false;
    // Compare the final projected positions, not the tracking sequence:
    // easing, morphs, framing and model transforms may continue changing.
    if (changed) {
      gs_vertexbuffer_flush(vb);
      mesh.uploaded = true;
      ++s->mesh_uploads;
    } else {
      ++s->mesh_reuses;
    }
    gs_load_vertexbuffer(vb);
    gs_load_indexbuffer(mesh.indices);
    const sight::vrm::Material *mat = nullptr;
    if (surface.material >= 0 && size_t(surface.material) < a.materials.size())
      mat = &a.materials[surface.material];
    auto *image = g.white;
    if (mat && mat->image >= 0 && size_t(mat->image) < g.images.size() &&
        g.images[mat->image])
      image = g.images[mat->image];
    auto *texture_param = gs_effect_get_param_by_name(g.shader, "avatar_image");
    if (texture_param)
      gs_effect_set_texture(texture_param, image);
    auto *color_param = gs_effect_get_param_by_name(g.shader, "avatar_tint");
    if (color_param) {
      vec4 color{};
      vec4_set(&color, mat ? mat->color[0] : 1.f, mat ? mat->color[1] : 1.f,
               mat ? mat->color[2] : 1.f, mat ? mat->color[3] : 1.f);
      gs_effect_set_vec4(color_param, &color);
    }
    auto *lighting = gs_effect_get_param_by_name(g.shader, "model_light");
    if (lighting)
      gs_effect_set_float(
          lighting, generic && !(mat && mat->unlit) ? config.model_light : 0.f);
    auto *cutoff = gs_effect_get_param_by_name(g.shader, "alpha_cutoff");
    if (cutoff)
      gs_effect_set_float(cutoff, mat && mat->mask ? mat->alpha_cutoff : .005f);
    while (gs_effect_loop(g.shader, "Draw"))
      gs_draw(GS_TRIS, 0, uint32_t(surface.triangles.size()));
  }
  gs_load_indexbuffer(nullptr);
  gs_load_vertexbuffer(nullptr);
  gs_set_cull_mode(previous_cull);
  gs_enable_depth_test(false);
  gs_blend_state_pop();
  gs_matrix_pop();
  gs_projection_pop();
  gs_texrender_end(g.render_target);
  auto *texture = gs_texrender_get_texture(g.render_target);
  if (!texture)
    return;
  auto *effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
  auto *param = gs_effect_get_param_by_name(effect, "image");
  if (param)
    gs_effect_set_texture(param, texture);
  while (gs_effect_loop(effect, "Draw"))
    gs_draw_sprite(texture, 0, config.width, config.height);
}
const char *name(void *) { return "lll.sight 3D Model (Native)"; }
void update(void *data, obs_data_t *settings);
void mesh_stats(void *data, calldata_t *params) {
  auto *s = static_cast<Source *>(data);
  calldata_set_int(params, "vertices", s->mesh_vertices.load());
  calldata_set_int(params, "indices", s->mesh_indices.load());
  calldata_set_int(params, "uploads", s->mesh_uploads.load());
  calldata_set_int(params, "reused", s->mesh_reuses.load());
}
void deform_stats(void *data, calldata_t *params) {
  auto *s = static_cast<Source *>(data);
  calldata_set_int(params, "computed", s->deform_computed.load());
  calldata_set_int(params, "reused", s->deform_reused.load());
}
void backend_stats(void *data, calldata_t *params) {
  auto *s = static_cast<Source *>(data);
  calldata_set_int(params, "rust", s->rust_surfaces.load());
  calldata_set_int(params, "cpp", s->cpp_surfaces.load());
}
void animation_stats(void *data, calldata_t *params) {
  auto *s = static_cast<Source *>(data);
  calldata_set_int(params, "clips", s->playback_count.load());
  calldata_set_int(params, "clip", s->playback_clip.load());
  calldata_set_float(params, "seconds", s->playback_seconds.load());
}
bool restart_animation(obs_properties_t *, obs_property_t *, void *data) {
  auto *s = static_cast<Source *>(data);
  if (s)
    ++s->restart_generation;
  return false;
}
void *create(obs_data_t *settings, obs_source_t *context) {
  auto *s = new Source;
  s->context = context;
  s->worker = std::thread(worker, s);
  const auto *path = obs_data_get_string(settings, "model_path");
  {
    std::lock_guard lock(s->mutex);
    s->config.model_path = path ? path : "";
    ++s->desired_generation;
  }
  s->cv.notify_one();
  // OBS doesn't guarantee a later update callback for initial source
  // settings. Apply the entire saved configuration at construction time.
  update(s, settings);
  auto *procedures = obs_source_get_proc_handler(context);
  if (procedures)
    proc_handler_add(procedures,
      "void sight_vrm_mesh_stats_v1(out int vertices, out int indices, out int uploads, out int reused)",
      mesh_stats, s);
  if (procedures)
    proc_handler_add(procedures,
      "void sight_vrm_deform_stats_v1(out int computed, out int reused)",
      deform_stats, s);
  if (procedures)
    proc_handler_add(procedures,
      "void sight_vrm_backend_stats_v1(out int rust, out int cpp)",
      backend_stats, s);
  if (procedures)
    proc_handler_add(procedures,
                     "void sight_model_animation_stats_v1(out int clips, out "
                     "int clip, out float seconds)",
                     animation_stats, s);
  return s;
}
void destroy(void *data) {
  auto *s = static_cast<Source *>(data);
  if (!s)
    return;
  {
    std::lock_guard lock(s->mutex);
    s->stop = true;
  }
  s->cv.notify_one();
  if (s->worker.joinable())
    s->worker.join();
  obs_enter_graphics();
  destroy_gpu(s->gpu);
  obs_leave_graphics();
  delete s;
}
void update(void *data, obs_data_t *settings) {
  auto *s = static_cast<Source *>(data);
  Settings next;
  const auto *path = obs_data_get_string(settings, "model_path");
  const auto *face = obs_data_get_string(settings, "face_channel");
  const auto *body = obs_data_get_string(settings, "body_channel");
  const auto *hand = obs_data_get_string(settings, "hand_channel");
  next.model_path = path ? path : "";
  next.face_channel = face ? face : "face";
  next.body_channel = body ? body : "body";
  next.hand_channel = hand ? hand : "hand";
  next.hands_drive_arms = obs_data_get_bool(settings, "hands_drive_arms");
  next.animate_fingers = obs_data_get_bool(settings, "animate_fingers");
  next.rotate_wrists = obs_data_get_bool(settings, "rotate_wrists");
  next.flip_hand_labels = obs_data_get_bool(settings, "flip_hand_labels");
  next.hand_easing_ms = std::clamp(
      float(obs_data_get_double(settings, "hand_easing_ms")), 40.f, 700.f);
  next.face_easing_ms = std::clamp(
      float(obs_data_get_double(settings, "face_easing_ms")), 40.f, 700.f);
  next.lost_return_ms = std::clamp(
      float(obs_data_get_double(settings, "lost_return_ms")), 0.f, 4000.f);
  next.lost_hold_ms = std::clamp(
      float(obs_data_get_double(settings, "lost_hold_ms")), 0.f, 5000.f);
  next.width = std::clamp(obs_data_get_int(settings, "width"), 128LL, 3840LL);
  next.height = std::clamp(obs_data_get_int(settings, "height"), 128LL, 3840LL);
  next.portrait = obs_data_get_bool(settings, "portrait");
  next.zoom =
      std::clamp(float(obs_data_get_double(settings, "zoom")), .35f, 3.f);
  next.tracking_ms =
      std::clamp(obs_data_get_int(settings, "tracking_ms"), 100LL, 2000LL);
  next.body_easing_ms = std::clamp(
      float(obs_data_get_double(settings, "body_easing_ms")), 40.f, 700.f);
  next.torso_strength = std::clamp(
      float(obs_data_get_double(settings, "torso_strength")), 0.f, 2.f);
  next.resting_arm_degrees = std::clamp(
      float(obs_data_get_double(settings, "resting_arm_degrees")), 0.f, 85.f);
  next.clip_index =
      int(std::clamp(obs_data_get_int(settings, "clip_index"), -1LL, 255LL));
  next.clip_play = obs_data_get_bool(settings, "clip_play");
  next.clip_loop = obs_data_get_bool(settings, "clip_loop");
  const auto finite_setting = [&](const char *key, float fallback, float lo,
                                  float hi) {
    const auto value = obs_data_get_double(settings, key);
    return std::isfinite(value)
               ? float(std::clamp(value, double(lo), double(hi)))
               : fallback;
  };
  next.clip_speed = finite_setting("clip_speed", 1.f, .05f, 4.f);
  next.model_yaw = finite_setting("model_yaw", 0.f, -180.f, 180.f);
  next.model_pitch = finite_setting("model_pitch", 0.f, -89.f, 89.f);
  next.model_light = finite_setting("model_light", .2f, 0.f, 1.f);
  bool changed;
  {
    std::lock_guard lock(s->mutex);
    changed = next.model_path != s->config.model_path;
    s->config = std::move(next);
    if (changed)
      ++s->desired_generation;
  }
  if (changed)
    s->cv.notify_one();
}
void defaults(obs_data_t *settings) {
  obs_data_set_default_string(settings, "model_path", "");
  obs_data_set_default_string(settings, "face_channel", "face");
  obs_data_set_default_string(settings, "body_channel", "body");
  obs_data_set_default_string(settings, "hand_channel", "hand");
  obs_data_set_default_bool(settings, "hands_drive_arms", false);
  obs_data_set_default_bool(settings, "animate_fingers", true);
  obs_data_set_default_bool(settings, "rotate_wrists", true);
  obs_data_set_default_bool(settings, "flip_hand_labels", false);
  obs_data_set_default_double(settings, "hand_easing_ms", 150);
  obs_data_set_default_double(settings, "face_easing_ms", 150);
  obs_data_set_default_double(settings, "lost_return_ms", 0);
  obs_data_set_default_double(settings, "lost_hold_ms", 700);
  obs_data_set_default_int(settings, "width", 720);
  obs_data_set_default_int(settings, "height", 1280);
  obs_data_set_default_bool(settings, "portrait", false);
  obs_data_set_default_double(settings, "zoom", 1);
  obs_data_set_default_int(settings, "tracking_ms", 750);
  obs_data_set_default_double(settings, "body_easing_ms", 220);
  obs_data_set_default_double(settings, "torso_strength", 1);
  obs_data_set_default_double(settings, "resting_arm_degrees", 65);
  obs_data_set_default_int(settings, "clip_index", 0);
  obs_data_set_default_bool(settings, "clip_play", true);
  obs_data_set_default_bool(settings, "clip_loop", true);
  obs_data_set_default_double(settings, "clip_speed", 1.);
  obs_data_set_default_double(settings, "model_yaw", 0.);
  obs_data_set_default_double(settings, "model_pitch", 0.);
  obs_data_set_default_double(settings, "model_light", .2);
}
obs_properties_t *properties(void *data) {
  auto *s = static_cast<Source *>(data);
  std::string status = "Waiting for a model render.";
  std::vector<std::string> clips;
  bool generic = false, loaded = false;
  if (s) {
    std::lock_guard lock(s->mutex);
    status = s->latest_coverage;
    clips = s->clip_names;
    generic = s->generic_loaded;
    loaded = s->asset_loaded;
  }
  auto *props = obs_properties_create();
  obs_properties_add_path(props, "model_path", "Local 3D Model", OBS_PATH_FILE,
                          "3D Model (*.glb *.gltf *.vrm)",
                          sight_preferences::directory().c_str());
  auto *clip =
      obs_properties_add_list(props, "clip_index", "Animation Clip",
                              OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
  obs_property_list_add_int(clip, "Rest pose / no animation", -1);
  if (clips.empty())
    obs_property_list_add_int(clip, "First embedded animation", 0);
  else
    for (size_t i = 0; i < clips.size(); ++i)
      obs_property_list_add_int(clip, clips[i].c_str(), i);
  obs_properties_add_bool(props, "clip_play", "Play Animation");
  obs_properties_add_bool(props, "clip_loop", "Loop Animation");
  obs_properties_add_float_slider(props, "clip_speed", "Playback Speed", .05, 4,
                                  .05);
  obs_properties_add_button2(props, "clip_restart", "Restart Animation",
                             restart_animation, s);
  obs_properties_add_float_slider(props, "model_yaw", "Model Yaw", -180, 180,
                                  1);
  obs_properties_add_float_slider(props, "model_pitch", "Model Pitch", -89, 89,
                                  1);
  obs_properties_add_float_slider(props, "model_light", "Surface Lighting", 0,
                                  1, .05);
  sight::discovery::add_picker(props,s?s->context:nullptr,"face_channel",
      "Sight Face Motion Channel","face",sight::TrackingKind::Face);
  sight::discovery::add_picker(props,s?s->context:nullptr,"body_channel",
      "Sight Body Motion Channel","body",sight::TrackingKind::Body);
  sight::discovery::add_picker(props,s?s->context:nullptr,"hand_channel",
      "Sight Hand Motion Channel","hand",sight::TrackingKind::Hand);
  obs_properties_add_bool(props, "hands_drive_arms",
                          "Hands Drive Arms (wrist position IK)");
  obs_properties_add_bool(props, "animate_fingers",
                          "Animate Fingers from Hand Landmarks");
  obs_properties_add_bool(props, "rotate_wrists",
                          "Rotate Wrists from Palm Landmarks");
  obs_properties_add_bool(props, "flip_hand_labels",
                          "Swap Tracked Left/Right Hands");
  obs_properties_add_float_slider(props, "hand_easing_ms",
                                  "Hand/Finger Ease (ms)", 40, 700, 10);
  obs_properties_add_float_slider(props, "face_easing_ms",
                                  "Head/Expression Ease (ms)", 40, 700, 10);
  obs_properties_add_float_slider(
      props, "lost_hold_ms", "Tracking Loss Hold Delay (ms)", 0, 5000, 100);
  obs_properties_add_float_slider(props, "lost_return_ms",
                                  "Lost Tracking Return Speed (ms; 0=hold)", 0,
                                  4000, 100);
  obs_properties_add_int(props, "width", "Output Width", 128, 3840, 1);
  obs_properties_add_int(props, "height", "Output Height", 128, 3840, 1);
  obs_properties_add_bool(props, "portrait", "Portrait Framing");
  obs_properties_add_float_slider(props, "zoom", "Zoom", .35, 3, .05);
  obs_properties_add_int(props, "tracking_ms", "Tracking Timeout (ms)", 100,
                         2000, 50);
  obs_properties_add_float_slider(props, "resting_arm_degrees",
                                  "Relaxed Arm Drop (degrees)", 0, 85, 5);
  obs_properties_add_float_slider(props, "body_easing_ms",
                                  "Body Motion Ease (ms)", 40, 700, 20);
  obs_properties_add_float_slider(props, "torso_strength",
                                  "Torso Lean Strength", 0, 2, .1);
  if (generic) {
    for (const char *key :
         {"face_channel", "body_channel", "hand_channel", "hands_drive_arms",
          "animate_fingers", "rotate_wrists", "flip_hand_labels",
          "hand_easing_ms", "face_easing_ms", "lost_hold_ms", "lost_return_ms",
          "tracking_ms", "resting_arm_degrees", "body_easing_ms",
          "torso_strength"})
      if (auto *property = obs_properties_get(props, key))
        obs_property_set_visible(property, false);
  }
  if (loaded && !generic) {
    for (const char *key :
         {"clip_index", "clip_play", "clip_loop", "clip_speed", "clip_restart",
          "model_yaw", "model_pitch", "model_light"})
      if (auto *property = obs_properties_get(props, key))
        obs_property_set_visible(property, false);
  } else if (loaded && clips.empty()) {
    for (const char *key :
         {"clip_index", "clip_play", "clip_loop", "clip_speed", "clip_restart"})
      if (auto *property = obs_properties_get(props, key))
        obs_property_set_enabled(property, false);
  }
  // Keep the long read-only snapshot AFTER the actual animation controls.
  // Coverage text is sampled on open and asset-load refresh. No per-frame
  // property refresh or direct render-thread Qt mutation.
  obs_properties_add_text(props, "rig_coverage_info", status.c_str(),
                          OBS_TEXT_INFO);
  return props;
}
uint32_t get_width(void *data) {
  auto *s = static_cast<Source *>(data);
  std::lock_guard lock(s->mutex);
  return s->config.width;
}
uint32_t get_height(void *data) {
  auto *s = static_cast<Source *>(data);
  std::lock_guard lock(s->mutex);
  return s->config.height;
}
void render(void *data, gs_effect_t *) {
  auto *s = static_cast<Source *>(data);
  Settings config;
  {
    std::lock_guard lock(s->mutex);
    config = s->config;
  }
  collect_loaded(s);
  if (!s->model_ready)
    return;
  draw(s, config);
}
} // namespace

struct obs_source_info sight_native_vrm_source_info = {
    .id = "lll.sight.native_vrm_source",
    .type = OBS_SOURCE_TYPE_INPUT,
    .output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name = name,
    .create = create,
    .destroy = destroy,
    .get_width = get_width,
    .get_height = get_height,
    .get_defaults = defaults,
    .get_properties = properties,
    .update = update,
    .video_render = render,
};
