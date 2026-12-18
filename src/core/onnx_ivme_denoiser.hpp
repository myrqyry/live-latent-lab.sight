#pragma once
#include <onnxruntime_cxx_api.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace lll {
struct IvmeRegion {uint32_t x,y,width,height;};
class OnnxIvmeDenoiser {
public:
    bool load(const std::string& model,bool cuda=false);
    bool using_cuda() const {return ready()&&cuda_;}
    // Model-native RGB uint8 in/out at the same resolution.
    bool denoise(const uint8_t* rgb, uint32_t w, uint32_t h, float sigma,
                 std::vector<uint8_t>& cleaned);
    // Fixed 256-pixel model windows with 32-pixel context on each side.
    // A cancelled/failed frame never replaces the caller's last result.
    bool denoise_tiled(const uint8_t* rgb,uint32_t w,uint32_t h,float sigma,
                       std::vector<uint8_t>& cleaned,uint32_t tile=256,
                       const std::function<bool()>& cancelled={});
    bool denoise_region(const uint8_t* rgb,uint32_t w,uint32_t h,float sigma,
                       std::vector<uint8_t>& cleaned,IvmeRegion region,
                       const std::function<bool()>& cancelled={});
    bool ready() const {return static_cast<bool>(session_);}
    const std::string& last_error() const {return last_error_;}
private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"SightIvme"};
    Ort::MemoryInfo memory_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault)};
    std::unique_ptr<Ort::Session> session_;
    std::string last_error_;
    bool cuda_=false;
    std::vector<float> input_;
};
}
