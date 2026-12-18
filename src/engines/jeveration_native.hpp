#pragma once
#include "jeveration_tasks.hpp"
#include "jeveration_dense.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace lll::engines::jeveration {
// Internal, pretokenized ABI for the pinned T2I export. No implicit
// downloads or CPU-only retry. The caller owns prompt preprocessing.
struct Inputs {
    std::vector<int64_t> prompt_ids;
    std::vector<float> state;
    float t = 0;
    std::vector<float> noise;
    std::vector<int64_t> clip_ids;
};
// Explicit immutable, locally qualified roots. No fallback to ordinary decoder.
struct ConditionalAssets {
    std::filesystem::path backbone, vision, decoder;
};
struct EditRequest {
    ConditionalAssets assets;
    std::vector<uint8_t> source_rgb; // interleaved 512x512 RGB
    std::string instruction, decoder_text; // separate official texts
    EditTask task=EditTask::style;
};
enum class Status { success, cancelled, busy, error };
struct DensePublication;
struct Result {
    Status status = Status::error;
    std::vector<uint8_t> rgb;
    std::vector<int64_t> codes;
    std::string error;
    std::shared_ptr<const DensePublication> dense;
};
struct DenseAssets {std::filesystem::path backbone,vision,heads;};
struct ModelRoots {ConditionalAssets edit;DenseAssets dense;};
inline ModelRoots resolve_model_roots(const std::filesystem::path& base,const std::filesystem::path& edit,const std::filesystem::path& dense,bool bundle){
    if(bundle)return {{base/"conditional/backbone",base/"conditional/vision",base/"conditional/decoder"},
                      {base/"dense/backbone",base/"conditional/vision",base/"dense/heads"}};
    return {{edit/"backbone",edit/"vision",edit/"decoder"},{dense/"backbone",dense/"vision",dense/"heads"}};
}
enum class SetupMode { text, conditional, dense };
// Metadata-only preflight using the same manifests as the engine.
// Empty means files match the expected sizes, not digest/CUDA validation.
std::string model_files_issue(const std::filesystem::path& base,const ModelRoots& roots,SetupMode mode);
struct DenseRequest {
    DenseAssets assets;
    std::vector<uint8_t> rgb;
    int width=0,height=0;
    DenseTask task=DenseTask::seg;
};
struct DenseResult {
    Status status=Status::error;
    std::vector<float> values;
    int width=0,height=0,channels=0;
    std::string error;
};
struct DensePublication {
    DenseTask task;DenseResult map;
    // Exact input photo from the same inference, prepared off the graphics thread.
    std::vector<uint8_t> photo_rgba;
    // Scalar maps use map.values directly; normals use XYZ padded to RGBA32F.
    std::vector<float> normal_rgba;
};
bool validate(const Inputs& input);
using Cancelled = std::function<bool()>;
using Progress = std::function<void(int completed, int total)>;
class NativeEngine {
public:
    NativeEngine();
    ~NativeEngine();
    NativeEngine(const NativeEngine&) = delete;
    NativeEngine& operator=(const NativeEngine&) = delete;
    // Blocking operations: invoke on a worker, never the render thread.
    // Only trusted local, immutable asset directories may be supplied.
    bool initialize(const std::filesystem::path& directory, Cancelled = {});
    void shutdown();
    std::string last_error() const;
    // Callbacks run synchronously on the worker; do not reenter the engine.
    // Caller must keep inputs immutable until return and join work before destruction.
    Result generate(const Inputs&, Cancelled = {}, Progress = {});
    Result generate_prompt(const std::string&, uint32_t seed, Cancelled = {}, Progress = {});
    Result generate_edit(const EditRequest&, uint32_t seed, Cancelled = {}, Progress = {});
    DenseResult predict_dense(const DenseRequest&, Cancelled = {}, Progress = {});
private:
    Result run_job(const Inputs*, const std::string*, uint32_t, Cancelled, Progress, const EditRequest* = nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
