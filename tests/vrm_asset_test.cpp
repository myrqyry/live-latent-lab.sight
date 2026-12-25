#include "vrm/vrm_asset.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>
using sight::vrm::Asset;
using sight::vrm::Pose;
using sight::vrm::Vec3;

static void word(std::vector<uint8_t> &bytes, uint32_t value) {
  for (int i = 0; i < 4; ++i)
    bytes.push_back(uint8_t(value >> (i * 8)));
}
static std::filesystem::path fixture(const std::filesystem::path &root, bool v1,
                                     bool cycle = false, bool large = false) {
  nlohmann::json ext =
      v1 ? nlohmann::json{{"VRMC_vrm",
                           {{"specVersion", "1.0"},
                            {"humanoid",
                             {{"humanBones", {{"head", {{"node", 0}}}}}}},
                            {"expressions",
                             {{"preset",
                               {{"aa",
                                 {{"morphTargetBinds",
                                   nlohmann::json::array(
                                       {{{"node", 0},
                                         {"index", 0},
                                         {"weight", 0.75}}})}}}}}}}}}}
         : nlohmann::json{
               {"VRM",
                {{"specVersion", "0.0"},
                 {"humanoid",
                  {{"humanBones",
                    nlohmann::json::array({{{"bone", "head"}, {"node", 0}}})}}},
                 {"blendShapeMaster",
                  {{"blendShapeGroups",
                    nlohmann::json::array(
                        {{{"name", "A"},
                          {"binds",
                           nlohmann::json::array({{{"mesh", 0},
                                                   {"index", 0},
                                                   {"weight", 75}}})}}})}}}}}};
  nlohmann::json j = {
      {"asset", {{"version", "2.0"}}},
      {"extensionsUsed", nlohmann::json::array({v1 ? "VRMC_vrm" : "VRM"})},
      {"extensions", ext},
      {"buffers", nlohmann::json::array({{{"byteLength", 92}}})},
      {"bufferViews",
       nlohmann::json::array(
           {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
            {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 12}},
            {{"buffer", 0}, {"byteOffset", 60}, {"byteLength", 32}}})},
      {"accessors",
       nlohmann::json::array({{{"bufferView", 0},
                               {"componentType", 5126},
                               {"count", 4},
                               {"type", "VEC3"},
                               {"min", nlohmann::json::array({0, 0, 0})},
                               {"max", nlohmann::json::array({1, 1, 0})}},
                              {{"bufferView", 1},
                               {"componentType", 5123},
                               {"count", 6},
                               {"type", "SCALAR"}},
                              {{"bufferView", 2},
                               {"componentType", 5126},
                               {"count", 4},
                               {"type", "VEC2"}}})},
      {"materials",
       nlohmann::json::array(
           {{{"pbrMetallicRoughness",
              {{"baseColorFactor", nlohmann::json::array({1.0, 1.0, 1.0, 1.0})},
               {"baseColorTexture", {{"index", 0}}}}}}})},
      {"images",
       nlohmann::json::array(
           {{{"uri",
              "data:image/"
              "png;base64,"
              "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAG0lEQVR4nGP4bxTw"
              "3+hDwH8Go4AP//9/sPkPAFiRCo2JnZK/AAAAAElFTkSuQmCC"}}})},
      {"textures", nlohmann::json::array({{{"source", 0}}})},
      {"meshes",
       nlohmann::json::array(
           {{{"primitives",
              nlohmann::json::array(
                  {{{"attributes", {{"POSITION", 0}, {"TEXCOORD_0", 2}}},
                    {"indices", 1},
                    {"material", 0},
                    {"mode", 4},
                    {"targets",
                     nlohmann::json::array({{{"POSITION", 0}}})}}})}}})},
      {"nodes", nlohmann::json::array({{{"mesh", 0}}})},
      {"scenes",
       nlohmann::json::array({{{"nodes", nlohmann::json::array({0})}}})},
      {"scene", 0}};
  if (cycle)
    j["nodes"] = nlohmann::json::array(
        {{{"mesh", 0}, {"children", nlohmann::json::array({1})}},
         {{"children", nlohmann::json::array({0})}}});
  std::vector<uint8_t> binary(92, 0);
  const float vertices[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, .5f, .5f, 0};
  std::memcpy(binary.data(), vertices, sizeof(vertices));
  const uint16_t indices[6] = {0, 1, 3, 0, 3, 2};
  std::memcpy(binary.data() + 48, indices, sizeof(indices));
  const float uvs[8] = {0, 0, 1, 0, 0, 1, .5f, .5f};
  std::memcpy(binary.data() + 60, uvs, sizeof(uvs));
  if (large) {
    // Same two drawn triangles and bounds, but a large deformation
    // domain. Extra unreferenced vertices deliberately isolate dispatch
    // and exact pixel parity without adding raster overdraw.
    constexpr size_t count=2048, pos_bytes=count*3*sizeof(float),
                     uv_bytes=count*2*sizeof(float);
    binary.assign(pos_bytes+sizeof(indices)+uv_bytes,0);
    std::memcpy(binary.data(),vertices,sizeof(vertices));
    std::memcpy(binary.data()+pos_bytes,indices,sizeof(indices));
    std::memcpy(binary.data()+pos_bytes+sizeof(indices),uvs,sizeof(uvs));
    j["buffers"][0]["byteLength"]=binary.size();
    j["bufferViews"][0]["byteLength"]=pos_bytes;
    j["bufferViews"][1]["byteOffset"]=pos_bytes;
    j["bufferViews"][2]["byteOffset"]=pos_bytes+sizeof(indices);
    j["bufferViews"][2]["byteLength"]=uv_bytes;
    j["accessors"][0]["count"]=count;
    j["accessors"][2]["count"]=count;
  }
  auto json = j.dump();
  while (json.size() % 4)
    json.push_back(' ');
  std::vector<uint8_t> bytes;
  word(bytes, 0x46546c67);
  word(bytes, 2);
  word(bytes, uint32_t(12 + 8 + json.size() + 8 + binary.size()));
  word(bytes, uint32_t(json.size()));
  word(bytes, 0x4e4f534a);
  bytes.insert(bytes.end(), json.begin(), json.end());
  word(bytes, uint32_t(binary.size()));
  word(bytes, 0x004e4942);
  bytes.insert(bytes.end(), binary.begin(), binary.end());
  const auto path = root / (cycle ? "cycle.vrm"
                            : v1  ? "avatar1.vrm"
                                  : "avatar0.vrm");
  std::ofstream file(path, std::ios::binary);
  file.write((const char *)bytes.data(), bytes.size());
  return path;
}
// Synthetic glTF fixture: one textured morphing triangle and one independently
// skinned triangle. No VRM metadata and no private/model-generated assets.
static std::filesystem::path animated_fixture(const std::filesystem::path &root,
                                              bool bad_times = false,
                                              bool external = false,
                                              bool traversal = false) {
  using J = nlohmann::json;
  J j = {{"asset", {{"version", "2.0"}}},
         {"bufferViews", J::array()},
         {"accessors", J::array()}};
  std::vector<uint8_t> binary;
  auto floats = [&](std::vector<float> values, const char *type, size_t width) {
    const int bv = int(j["bufferViews"].size()),
              id = int(j["accessors"].size());
    const size_t bytes = values.size() * sizeof(float), offset = binary.size();
    j["bufferViews"].push_back(
        {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", bytes}});
    j["accessors"].push_back({{"bufferView", bv},
                              {"componentType", 5126},
                              {"count", values.size() / width},
                              {"type", type}});
    binary.resize(offset + bytes);
    std::memcpy(binary.data() + offset, values.data(), bytes);
    return id;
  };
  const auto pos = floats({-.6f, 0, 0, .6f, 0, 0, 0, 1, 0}, "VEC3", 3);
  j["accessors"][pos]["min"] = J::array({-.6, 0, 0});
  j["accessors"][pos]["max"] = J::array({.6, 1, 0});
  const auto morph = floats({1, 0, 0, 1, 0, 0, 1, 0, 0}, "VEC3", 3);
  const auto uv = floats({0, 0, 1, 0, .5f, 1}, "VEC2", 2);
  const auto weights = floats({1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, "VEC4", 4);
  const int joints = int(j["accessors"].size()),
            view = int(j["bufferViews"].size());
  j["bufferViews"].push_back(
      {{"buffer", 0}, {"byteOffset", binary.size()}, {"byteLength", 12}});
  j["accessors"].push_back({{"bufferView", view},
                            {"componentType", 5121},
                            {"count", 3},
                            {"type", "VEC4"}});
  binary.resize(binary.size() + 12, 0);
  const auto times = floats({0, bad_times ? 0.f : 1.f}, "SCALAR", 1);
  j["accessors"][times]["min"] = J::array({0});
  j["accessors"][times]["max"] = J::array({1});
  const auto morph_anim = floats({0, 1}, "SCALAR", 1);
  const auto cubic =
      floats({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, "VEC3", 3);
  const auto rotate =
      floats({0, 0, 0, 1, 0, 0, .70710678f, .70710678f}, "VEC4", 4);
  const auto step = floats({1, 1, 1, 2, 2, 2}, "VEC3", 3);
  const auto move = floats({0, 0, 0, 1, 0, 0}, "VEC3", 3);
  j["images"] = J::array(
      {{{"uri", "data:image/"
                "png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAG0lEQVR4nGP4bx"
                "Tw3+hDwH8Go4AP//9/sPkPAFiRCo2JnZK/AAAAAElFTkSuQmCC"}}});
  j["textures"] = J::array({{{"source", 0}}});
  j["materials"] = J::array(
      {{{"pbrMetallicRoughness", {{"baseColorTexture", {{"index", 0}}}}}}});
  j["meshes"] = J::array(
      {{{"weights", J::array({.25})},
        {"primitives",
         J::array({{{"attributes", {{"POSITION", pos}, {"TEXCOORD_0", uv}}},
                    {"material", 0},
                    {"targets", J::array({{{"POSITION", morph}}})}}})}},
       {{"primitives", J::array({{{"attributes",
                                   {{"POSITION", pos},
                                    {"TEXCOORD_0", uv},
                                    {"JOINTS_0", joints},
                                    {"WEIGHTS_0", weights}}},
                                  {"material", 0}}})}}});
  j["nodes"] = J::array(
      {{{"mesh", 0}}, {{"mesh", 1}, {"skin", 0}}, J::object(), {{"mesh", 0}}});
  j["skins"] = J::array({{{"joints", J::array({2})}}});
  j["scenes"] =
      J::array({{{"nodes", J::array({0, 1, 2})}}, {{"nodes", J::array({3})}}});
  j["scene"] = 0;
  J anim = {{"name", "Test motion"},
            {"samplers", J::array()},
            {"channels", J::array()}};
  auto track = [&](int node, const char *path, int output,
                   const char *interpolation) {
    int i = int(anim["samplers"].size());
    anim["samplers"].push_back({{"input", times},
                                {"output", output},
                                {"interpolation", interpolation}});
    anim["channels"].push_back(
        {{"sampler", i}, {"target", {{"node", node}, {"path", path}}}});
  };
  track(0, "weights", morph_anim, "LINEAR");
  track(0, "translation", cubic, "CUBICSPLINE");
  track(0, "rotation", rotate, "LINEAR");
  track(0, "scale", step, "STEP");
  track(2, "translation", move, "LINEAR");
  J second = anim;
  second["name"] = "Alternate pose";
  second["channels"] = J::array({anim["channels"][4]});
  j["animations"] = J::array({anim, second});
  j["buffers"] = J::array({{{"byteLength", binary.size()}}});
  if (external) {
    const auto name = traversal ? "../outside.bin" : "model.bin";
    j["buffers"][0]["uri"] = name;
    std::ofstream out(root / name, std::ios::binary);
    out.write(reinterpret_cast<const char *>(binary.data()), binary.size());
    auto dest = root / (traversal ? "traversal.gltf" : "animated.gltf");
    std::ofstream(dest) << j.dump();
    return dest;
  }
  auto json = j.dump();
  while (json.size() % 4)
    json.push_back(' ');
  std::vector<uint8_t> bytes;
  word(bytes, 0x46546c67);
  word(bytes, 2);
  word(bytes, uint32_t(12 + 8 + json.size() + 8 + binary.size()));
  word(bytes, uint32_t(json.size()));
  word(bytes, 0x4e4f534a);
  bytes.insert(bytes.end(), json.begin(), json.end());
  word(bytes, uint32_t(binary.size()));
  word(bytes, 0x004e4942);
  bytes.insert(bytes.end(), binary.begin(), binary.end());
  auto dest = root / (bad_times ? "bad-times.glb" : "animated.glb");
  std::ofstream out(dest, std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  return dest;
}
static void verify_generic_animation(const std::filesystem::path &dir) {
  using namespace sight::vrm;
  std::string error;
  Asset asset;
  const auto file = animated_fixture(dir);
  assert(load(file.string(), asset, error) && error.empty());
  assert(asset.vrm_version == -1 && asset.bones.empty() &&
         asset.surfaces.size() == 2 && asset.clips.size() == 2 &&
         asset.clips[1].name == "Alternate pose" &&
         asset.clips[0].name == "Test motion" &&
         asset.clips[0].tracks.size() == 5);
  assert(asset.images[0].rgba.size() == 16);
  const auto rest = deform(asset, {});
  assert(std::abs(rest[0].positions[0].x - (-.35f)) < 1e-5f);
  Pose negative;
  negative.nodes.resize(asset.nodes.size());
  negative.nodes[0].morph_weights = {-.5f};
  const auto negative_frame = deform(asset, negative);
  assert(std::abs(negative_frame[0].positions[0].x + 1.1f) < 1e-5f);
  const auto pose = sample_clip(asset, 0, .5, false);
  assert(std::abs(pose.nodes[0].translation->y - .5f) < 1e-5f &&
         std::abs(pose.nodes[0].morph_weights[0] - .5f) < 1e-5f &&
         pose.nodes[0].scale->x == 1.f);
  const auto middle = deform(asset, pose);
  assert(std::abs(middle[0].positions[0].x - (-.1f * .70710678f)) < 1e-4f);
  assert(std::abs(middle[0].positions[0].y - (.5f - .1f * .70710678f)) < 1e-4f);
  assert(std::abs(middle[1].positions[0].x - (-.1f)) < 1e-5f);
  assert(sample_clip(asset, 0, 1, true).nodes[0].morph_weights[0] == 0.f);
  assert(sample_clip(asset, 0, 1, false).nodes[0].scale->x == 2.f);
  assert(sample_clip(asset, 0, 2, false).nodes[0].morph_weights[0] == 1.f);
  assert(!load(animated_fixture(dir, true).string(), asset, error));
  assert(error.find("strictly increasing") != std::string::npos);
  assert(load(animated_fixture(dir, false, true).string(), asset, error) &&
         asset.clips.size() == 2);
  auto sandbox = dir / "sandbox";
  std::filesystem::create_directory(sandbox);
  assert(!load(animated_fixture(sandbox, false, true, true).string(), asset,
               error));
  std::filesystem::remove(dir / "outside.bin");
  std::filesystem::remove(sandbox / "traversal.gltf");
  std::filesystem::remove(sandbox);
  for (const char *name :
       {"animated.glb", "bad-times.glb", "animated.gltf", "model.bin"})
    std::filesystem::remove(dir / name);
  std::cout << "GENERIC_GLTF_ANIMATION_PASS\n";
}
// Compare against the original per-influence matrix calculation, including
// two surfaces sharing one skin, another skin with different inverse binds,
// changing pose, morphs, non-unit weights and the zero-weight fallback.
static void verify_joint_palette() {
  using namespace sight::vrm;
  Asset a;
  a.nodes.resize(4);
  a.nodes[0].translation = {.2f,-.5f,.3f};
  a.nodes[1].parent = 0;
  a.nodes[1].translation = {.1f,.8f,0};
  a.nodes[2].parent = 1;
  a.nodes[2].translation = {.6f,0,.2f};
  a.nodes[3].translation = {1,2,3};
  a.bones = {{"upper",1},{"lower",2}};
  a.skins.resize(2);
  for (int n=0;n<2;++n) {
    a.skins[n].joints = {1,2,3};
    a.skins[n].inverse_bind = {
      trs({-.2f,-.1f,float(n)}, {}, {1,1,1}),
      trs({.1f,.2f,-.3f}, {}, {1,.8f,1}),
      identity()
    };
  }
  constexpr size_t vertex_count=4096;
  for(int n=0;n<3;++n){
    Surface surface;
    surface.node=0; surface.skin=n==2?1:0; surface.mesh=n;
    surface.vertices.resize(vertex_count);
    surface.morph_positions.resize(1,std::vector<Vec3>(vertex_count,{.07f,-.03f,.1f}));
    for(size_t i=0;i<vertex_count;++i){
      auto &v=surface.vertices[i];
      v.position={float(i%31)/30.f,float(i%17)/16.f,.4f};
      v.joints={0,1,2,-1};
      v.weights=i%8?std::array<float,4>{.3f,.5f,0.f,.2f}:std::array<float,4>{0,0,0,1};
    }
    a.surfaces.push_back(std::move(surface));
    a.expressions["test"].push_back({n,-1,0,.5f});
  }
  DeformWorkspace workspace;
#ifdef SIGHT_HAVE_RUST_VRM_CORE
  DeformWorkspace rust_workspace;
#endif
  const Vec3* first_storage=nullptr;
  for(int step=0;step<61;++step){
    Pose pose;
    pose.bone_rotation["upper"]=from_euler(.1f*step,.2f,-.3f);
    pose.bone_rotation["lower"]=from_euler(-.2f,.3f*step,.1f);
    pose.expressions["test"]=float(step%7)/6.f;
    const Mat4 root=trs(a.nodes[0].translation,{}, {1,1,1});
    const Mat4 upper=multiply(root,multiply(trs(a.nodes[1].translation,{}, {1,1,1}),
                                           trs({},pose.bone_rotation["upper"],{1,1,1})));
    const Mat4 lower=multiply(upper,multiply(trs(a.nodes[2].translation,{}, {1,1,1}),
                                             trs({},pose.bone_rotation["lower"],{1,1,1})));
    DeformStats stats;
    deform_into(a,pose,workspace,&stats);
    const auto &frame=workspace.frame;
#ifdef SIGHT_HAVE_RUST_VRM_CORE
    DeformStats rust_stats;
    deform_into(a,pose,rust_workspace,&rust_stats,DeformBackend::Auto);
    assert(rust_workspace.rust_surfaces==3 && rust_workspace.cpp_surfaces==0);
    assert(rust_stats.skin_influences==21504);
    // Three surfaces, two distinct skins with three joints each.
    // The two surfaces sharing a skin must share the staged palette.
    assert(rust_stats.rust_palette_stages==2);
    assert(rust_stats.rust_palette_matrices==6);
    if(step>0)assert(rust_stats.workspace_growths==0);
    for(size_t surface=0;surface<frame.size();++surface)
      for(size_t i=0;i<frame[surface].positions.size();++i){
        const auto &l=frame[surface].positions[i];
        const auto &r=rust_workspace.frame[surface].positions[i];
        assert(std::memcmp(&l.x,&r.x,sizeof(float))==0 &&
               std::memcmp(&l.y,&r.y,sizeof(float))==0 &&
               std::memcmp(&l.z,&r.z,sizeof(float))==0);
      }
#endif

    if(step==0){
      assert(stats.workspace_growths>0);
      first_storage=frame[0].positions.data();
    }else{
      assert(stats.workspace_growths==0);
      assert(frame[0].positions.data()==first_storage);
    }
    size_t expected_influences=0;
    for(size_t n=0;n<a.surfaces.size();++n){
      const auto &surface=a.surfaces[n];
      const auto &skin=a.skins[surface.skin];
      for(size_t i=0;i<vertex_count;++i){
        const auto &v=surface.vertices[i];
        auto p=v.position;
        const auto &delta=surface.morph_positions[0][i];
        const float w=.5f*pose.expressions["test"];
        p.x+=delta.x*w;p.y+=delta.y*w;p.z+=delta.z*w;
        Vec3 want{};
        float sum=0;
        for(int k=0;k<2;++k){
          const float weight=v.weights[k];
          if(weight<=0)continue;
          auto transformed=transform_point(multiply(k==0?upper:lower,skin.inverse_bind[k]),p);
          want.x+=transformed.x*weight;want.y+=transformed.y*weight;want.z+=transformed.z*weight;
          sum+=weight;++expected_influences;
        }
        want=sum>0?Vec3{want.x/sum,want.y/sum,want.z/sum}:transform_point(root,p);
        const auto &actual=frame[n].positions[i];
        assert(actual.x==want.x && actual.y==want.y && actual.z==want.z);
      }
    }
    assert(stats.joint_matrix_products==4);
    assert(stats.skin_influences==expected_influences);
    if(step==0||step==60)
      std::cout<<"VRM_JOINT_PALETTE products="<<stats.joint_matrix_products
             <<" influences="<<stats.skin_influences
             <<" growths="<<stats.workspace_growths<<" exact=1\n";
  }
  std::cout<<"VRM_WORKSPACE_STEADY_POSES=60 growths=0 exact=1\n";
  // Change the asset topology, bind transforms and expression set while
  // retaining the workspace. No prior pose or palette may survive.
  a.surfaces.resize(1);
  a.surfaces[0].vertices.resize(3);
  a.surfaces[0].morph_positions.clear();
  a.skins.resize(1);
  a.skins[0].inverse_bind[0]=trs({5,2,1},{},{1,1,1});
  a.expressions.clear();
  a.nodes[0].translation={3,4,5};
  DeformStats changed;
  deform_into(a,{},workspace,&changed);
  const auto fresh=deform(a,{});
  assert(workspace.frame.size()==1 && workspace.frame[0].positions.size()==3);
  for(size_t i=0;i<3;++i){
    const auto &p=workspace.frame[0].positions[i];
    const auto &q=fresh[0].positions[i];
    assert(p.x==q.x && p.y==q.y && p.z==q.z);
  }
  assert(changed.joint_matrix_products==2);
#ifdef SIGHT_HAVE_RUST_VRM_CORE
  deform_into(a,{},rust_workspace,nullptr,DeformBackend::Auto);
  assert(rust_workspace.rust_surfaces==0 && rust_workspace.cpp_surfaces==1);
  for(size_t i=0;i<3;++i){
    const auto &p=rust_workspace.frame[0].positions[i];
    const auto &q=fresh[0].positions[i];
    assert(p.x==q.x&&p.y==q.y&&p.z==q.z);
  }
  std::cout<<"VRM_RUST_PALETTE_STAGING surfaces=3 stages=2 matrices=6 baseline=9 PASS=1\n";
  std::cout<<"VRM_RUST_DISPATCH 61_poses=exact small_cpp=1 model_change=1 PASS=1\n";
#endif
  std::cout<<"VRM_WORKSPACE_MODEL_CHANGE exact=1\n";
}
// Sparse targets must retain the original bind-clamping and target order.
static void verify_sparse_morphs() {
  using namespace sight::vrm;
  Asset a;
  a.nodes.resize(1);
  constexpr size_t count=4096, targets=64;
  Surface surface;
  surface.node=0;surface.mesh=0;
  surface.vertices.resize(count);
  surface.morph_positions.resize(targets,std::vector<Vec3>(count));
  for(size_t i=0;i<count;++i){
    surface.vertices[i].position={float(i%17),.25f,-.5f};
    for(size_t m=0;m<targets;++m)
      surface.morph_positions[m][i]={float(m+1)*.125f,-float(i%5)*.0625f,.003f*float(m)};
  }
  a.surfaces.push_back(surface);
  a.expressions["a"]={{0,-1,57,.8f},{0,-1,2,.9f}};
  a.expressions["b"]={{0,-1,2,.8f},{0,-1,57,-1.f},{0,-1,31,.4f},{9,-1,5,1.f}};
  DeformWorkspace workspace;
  for(int step=0;step<61;++step){
    Pose pose;
    if(step%3!=1)pose.expressions["a"]=1.f;
    if(step%3==2)pose.expressions["b"]=1.f;
    std::array<float,targets> weights{};
    for(const auto &[name,value]:pose.expressions)
      for(const auto &bind:a.expressions.at(name))
        if(bind.mesh==0)
          weights[bind.target]=std::clamp(weights[bind.target]+bind.weight*value,0.f,1.f);
    size_t active=0;
    for(float w:weights)active+=w>0;
    DeformStats stats;
    deform_into(a,pose,workspace,&stats);
    for(size_t i=0;i<count;++i){
      Vec3 want=surface.vertices[i].position;
      for(size_t m=0;m<targets;++m){
        if(weights[m]<=0)continue;
        auto d=surface.morph_positions[m][i];
        want.x+=d.x*weights[m];want.y+=d.y*weights[m];want.z+=d.z*weights[m];
      }
      const auto &got=workspace.frame[0].positions[i];
      assert(want.x==got.x&&want.y==got.y&&want.z==got.z);
    }
    assert(stats.morph_vertex_visits==count*active);
    if(step>0)assert(stats.workspace_growths==0);
    if(step<3)
      std::cout<<"VRM_SPARSE_MORPH active="<<active<<" visits="<<stats.morph_vertex_visits
               <<" baseline="<<count*targets<<" exact=1\n";
  }
}
#ifdef SIGHT_HAVE_RUST_VRM_CORE
static void verify_rust_dispatch_boundary() {
  using namespace sight::vrm;
  Asset asset;
  asset.nodes.resize(1);
  const size_t sizes[] = {2047, 2048, 2048, 2048};
  const size_t targets[] = {1, 1, 129, 0};
  for (int mesh = 0; mesh < 4; ++mesh) {
    Surface surface;
    surface.node = 0;
    surface.mesh = mesh;
    surface.vertices.resize(sizes[mesh]);
    surface.morph_positions.resize(targets[mesh],
        std::vector<Vec3>(sizes[mesh], {.01f, -.02f, .03f}));
    for (size_t i = 0; i < sizes[mesh]; ++i)
      surface.vertices[i].position = {float(i % 11), .25f, -.75f};
    for (size_t target = 0; target < targets[mesh]; ++target)
      asset.expressions["test"].push_back({mesh, -1, int(target), .5f});
    asset.surfaces.push_back(std::move(surface));
  }
  DeformWorkspace cpp, hybrid;
  for (int i = 0; i < 3; ++i) {
    Pose pose;
    pose.expressions["test"] = .5f + .1f * i;
    deform_into(asset, pose, cpp);
    DeformStats stats;
    deform_into(asset, pose, hybrid, &stats, DeformBackend::Auto);
    // Only the exact-cutoff surface with a supported morph count qualifies.
    assert(hybrid.rust_surfaces == 1 && hybrid.cpp_surfaces == 3);
    if (i > 0)
      assert(stats.workspace_growths == 0);
    for (size_t s = 0; s < cpp.frame.size(); ++s)
      for (size_t v = 0; v < cpp.frame[s].positions.size(); ++v) {
        const auto &l = cpp.frame[s].positions[v];
        const auto &r = hybrid.frame[s].positions[v];
        assert(std::memcmp(&l.x, &r.x, sizeof(float)) == 0 &&
               std::memcmp(&l.y, &r.y, sizeof(float)) == 0 &&
               std::memcmp(&l.z, &r.z, sizeof(float)) == 0);
      }
  }
  std::cout << "VRM_RUST_CUTOFF 2047_cpp=1 2048_rust=1 excess_morphs_cpp=1 rigid_cpp=1 PASS=1\n";
}
#endif
int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--make-animated-fixture") == 0) {
    auto dest = std::filesystem::path(argv[2]);
    auto path = animated_fixture(dest.parent_path());
    if (path != dest)
      std::filesystem::rename(path, dest);
    return 0;
  }
  if (argc == 3 && std::strcmp(argv[1], "--check-animated") == 0) {
    using namespace sight::vrm;
    Asset asset;
    std::string error;
    if (!load(argv[2], asset, error)) {
      std::cerr << error << "\n";
      return 1;
    }
    assert(asset.vrm_version == -1 && !asset.clips.empty());
    auto a = deform(asset, sample_clip(asset, 0, 0, false));
    auto b = deform(asset,
                    sample_clip(asset, 0, asset.clips[0].duration * .4, false));
    double movement = 0;
    size_t vertices = 0;
    for (size_t s = 0; s < a.size(); ++s)
      for (size_t i = 0; i < a[s].positions.size(); ++i) {
        const auto &p = a[s].positions[i], &q = b[s].positions[i];
        assert(std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z));
        movement = std::max(
            movement, double(std::hypot(p.x - q.x, p.y - q.y, p.z - q.z)));
        ++vertices;
      }
    assert(movement > 1e-5);
    std::cout << "ANIMATED_GLTF_PASS vertices=" << vertices
              << " movement=" << movement
              << " duration=" << asset.clips[0].duration << "\n";
    return 0;
  }
  if (argc == 3 && (std::strcmp(argv[1], "--make-fixture") == 0 ||
                    std::strcmp(argv[1], "--make-large-fixture") == 0)) {
    const auto dest = std::filesystem::path(argv[2]);
    const auto path = fixture(dest.parent_path(), true, false,
                              std::strcmp(argv[1], "--make-large-fixture") == 0);
    std::filesystem::rename(path, dest);
    std::cout << "VRM_TEST_FIXTURE_READY\n";
    return 0;
  }
  if (argc == 4 && std::strcmp(argv[1], "--check-texture-budget") == 0) {
    Asset asset;
    std::string error;
    assert(sight::vrm::load(argv[2], asset, error));
    assert(asset.materials.size() == 1 && asset.materials[0].image == 0);
    assert(asset.images.size() == 1);
    const auto &image = asset.images[0];
    if (std::strcmp(argv[3], "retained") == 0) {
      assert(image.width == 4096 && image.height == 4096);
      assert(image.rgba.size() == size_t(4096) * 4096 * 4);
      assert(image.rgba[0] == 37 && image.rgba[1] == 111 &&
             image.rgba[2] == 203 && image.rgba[3] == 255);
      assert(image.rgba[image.rgba.size() - 4] == 37);
    } else {
      assert(std::strcmp(argv[3], "limited") == 0);
      assert(image.width == 4097 && image.height == 4096 && image.rgba.empty());
    }
    std::cout << "VRM_TEXTURE_BUDGET " << argv[3] << " PASS=1\n";
    return 0;
  }
  if (argc > 1) {
    Asset live;
    std::string error;
    if (!sight::vrm::load(argv[1], live, error)) {
      std::cerr << "Real VRM rejected: " << error << "\n";
      return 1;
    }
    const auto frame = sight::vrm::deform(live, {});
    size_t vertices = 0, triangles = 0;
    for (size_t i = 0; i < live.surfaces.size(); ++i) {
      assert(frame[i].positions.size() == live.surfaces[i].vertices.size());
      vertices += frame[i].positions.size();
      triangles += live.surfaces[i].triangles.size() / 3;
    }
    std::cout << "REAL_VRM_PARSED version=" << live.vrm_version
              << " surfaces=" << live.surfaces.size()
              << " vertices=" << vertices << " triangles=" << triangles
              << " humanoid=" << live.bones.size()
              << " expressions=" << live.expressions.size() << "\n";
    return vertices > 0 && triangles > 0 ? 0 : 1;
  }
  verify_joint_palette();
#ifdef SIGHT_HAVE_RUST_VRM_CORE
  verify_rust_dispatch_boundary();
#endif
  verify_sparse_morphs();
  const auto dir =
      std::filesystem::temp_directory_path() / "sight-vrm-asset-test";
  std::filesystem::create_directories(dir);
  verify_generic_animation(dir);
  for (bool v1 : {false, true}) {
    Asset model;
    std::string error;
    const auto path = fixture(dir, v1);
    assert(sight::vrm::load(path.string(), model, error) && error.empty());
    assert(model.vrm_version == (v1 ? 1 : 0));
    assert(model.bones.at("head") == 0);
    assert(model.surfaces.size() == 1 &&
           model.surfaces[0].triangles.size() == 6);
    assert(model.surfaces[0].vertices.size() == 4);
    assert(model.images.size() == 1 && model.images[0].rgba.size() == 16);
    assert(model.materials.size() == 1 && model.materials[0].image == 0);
    assert(model.surfaces[0].morph_positions.size() == 1);
    const auto key = v1 ? "aa" : "A";
    assert(model.expressions.contains(key));
    Pose pose;
    pose.expressions[key] = 1.f;
    const auto frame = sight::vrm::deform(model, pose);
    assert(frame.size() == 1 && frame[0].positions.size() == 4);
    assert(std::fabs(frame[0].positions[1].x - 1.75f) < 0.001f);
    std::filesystem::remove(path);
  }
  Asset invalid;
  std::string error;
  const auto cycle_path = fixture(dir, true, true);
  assert(!sight::vrm::load(cycle_path.string(), invalid, error));
  std::filesystem::remove(cycle_path);
  assert(!sight::vrm::load("/does/not/exist.vrm", invalid, error));
  assert(!error.empty());
  std::filesystem::remove(dir);
  std::cout << "PASS: VRM 0.x/1.0 native GLB parses, morphs, rejects missing "
               "asset\\n";
}
