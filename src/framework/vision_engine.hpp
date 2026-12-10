#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <functional>
#include <optional>
#include <utility>
#include "image_view.hpp"

namespace lll {
namespace framework {

// Synchronous, serialized worker API. Callbacks borrow previews only for
// their invocation. Capability defaults never claim unqualified support.
enum class EngineError {
    NONE, INVALID_CONFIG, INVALID_PARAMS, MISSING_FILE, OUT_OF_VRAM,
    DEVICE_ERROR, CANCELLED, UNSUPPORTED, INTERNAL_ERROR
};
struct EngineStatus {
    EngineError error=EngineError::NONE;
    std::string message;
    bool ok() const noexcept {return error==EngineError::NONE;}
};
template<class T> struct EngineResult {
    T value{};
    EngineError error=EngineError::NONE;
    std::string message;
    bool ok() const noexcept {return error==EngineError::NONE;}
};
struct LoRASpec { std::string path; float weight=1.f; };
struct EngineCapabilities {
    uint32_t max_width=0,max_height=0,resolution_multiple=0; // unknown
    uint32_t max_controlnets=0,max_loras=0;
    bool supports_taesd_preview=false,supports_decoded_preview=false,supports_cancellation=false;
    bool supports_transitions=false,supports_multi_lora=false;
    std::vector<std::string> samplers,schedulers;
};
struct ProgressInfo {
    int step=0,total_steps=0;
    float elapsed_sec=0;
    std::optional<ImageView> preview;
};
// Abstract base class for vision inference engines
class VisionEngine {
public:
    virtual ~VisionEngine() = default;
    
    struct ImageData {
        std::vector<uint8_t> data;  // RGB or RGBA, managed by vector
        uint32_t width=0;
        uint32_t height=0;
        uint32_t channels=0;  // 3=RGB, 4=RGBA
        ImageView view() const noexcept {
            if(channels!=3&&channels!=4&&channels!=1)return {};
            return {data.data(),data.size(),width,height,0,channels==4?PixelFormat::RGBA8:channels==1?PixelFormat::GRAY8:PixelFormat::RGB8};
        }
        MutableImageView mutable_view() noexcept {
            const auto v=view();
            return {v.data?data.data():nullptr,v.size_bytes,v.width,v.height,v.stride_bytes,v.format};
        }
    };
    
    struct LatentData {
        std::vector<float> data;
        uint32_t width=0;
        uint32_t height=0;
        uint32_t channels=0;
    };
    
    struct GenerationParams {
        std::string prompt;
        std::string negative_prompt;
        uint32_t width = 512;
        uint32_t height = 512;
        int steps = 20;
        float cfg_scale = 7.0f;
        float strength = 0.7f;
        int64_t seed = -1;
        
        // Optional init/control images
        const uint8_t* init_image = nullptr; // Raw buffer pointer
        const uint8_t* control_image = nullptr; // Raw buffer pointer
        float control_strength = 0.8f;
        // Preferred length-checked inputs; backing storage outlives generate.
        std::optional<ImageView> init_view,control_view;
        // Absent preserves configured default; explicit empty disables it.
        std::optional<std::vector<LoRASpec>> loras;
        int preview_interval=0; // zero disables decoded step previews
        
        // Backend specific (defaults to -1/default)
        int sample_method = -1; // Legacy OBS scene ID; -1 uses model defaults
        int scheduler = -1;
        // Modern upstream samplers (e.g. er_sde) are string-based. Nonempty
        // choices override the legacy IDs; empty leaves model/legacy selection.
        std::string sample_method_name;
        std::string scheduler_name;
        float distilled_guidance = -1.0f; // negative = upstream model default
        std::string cache_mode; // empty = upstream default
        bool continuous_denoise = false; // opt-in SD1.x img2img noise-level schedule
    };
    
    struct EngineConfig {
        std::string model_path;
        int num_threads = 4;
        bool use_gpu = true;
        size_t vram_limit_mb = 0;  // 0 = automatic backend policy
        
        // Extra backend-specific config
        std::string vae_path;
        std::string taesd_path;
        std::string controlnet_path;
        std::string lora_path;
        // Recent models may ship split diffusion/text-encoder components.
        // Leave each optional path empty unless a specific model needs it.
        std::string diffusion_model_path;
        std::string high_noise_diffusion_model_path;
        std::string clip_l_path;
        std::string clip_g_path;
        std::string t5xxl_path;
        std::string llm_path;
        bool flash_attn = false;
        std::string backend_device; // explicit native device, empty uses existing policy
        // Optional native experiments. Empty preserves upstream defaults.
        std::string weight_type;
        std::string conv_direct_mode;
    };
    
    // Lifecycle
    virtual bool initialize(const EngineConfig& config) = 0;
    virtual void shutdown() = 0;
    virtual bool is_ready() const = 0;
    
    // Inference
    // Returns a raw pointer that the caller might need to free? 
    // Or better, returns a helper struct or unique_ptr.
    // Assuming implementation returns ImageData or similar.
    // For compatibility with current codebase which expects sd_image_t*, we might need a bridge, 
    // but the abstraction should be clean.
    // Let's stick to the review's suggestion of ImageData.
    virtual ImageData generate(const GenerationParams& params) = 0;
    
    // VAE Interface
    virtual LatentData encode_latent(const ImageData& image) = 0;
    virtual ImageData decode_latent(const LatentData& latent) = 0;
    
    // Metadata
    virtual std::string backend_name() const = 0;
    virtual size_t get_vram_usage_mb() const = 0;
    
    // Optional progress callback
    using ProgressCallback = std::function<void(int step, int total_steps, float time_sec)>;
    virtual void set_progress_callback(ProgressCallback) {}

    // Additive migration: existing callers keep their virtual signatures.
    // New callers can distinguish unsupported/invalid/cancelled operations.
    virtual EngineCapabilities capabilities() const {return {};}
    virtual EngineStatus failure_status() const {
        return {EngineError::INTERNAL_ERROR,"Backend operation failed"};
    }
    EngineStatus initialize_result(const EngineConfig& config) {
        return initialize(config)?EngineStatus{}:failed_status();
    }
    EngineResult<ImageData> generate_result(const GenerationParams& params) {
        return result_of(generate(params));
    }
    EngineResult<LatentData> encode_latent_result(const ImageData& image) {
        return result_of(encode_latent(image));
    }
    EngineResult<ImageData> decode_latent_result(const LatentData& latent) {
        return result_of(decode_latent(latent));
    }
    using ProgressObserver=std::function<bool(const ProgressInfo&)>;
    virtual bool set_progress_observer(ProgressObserver) {return false;}
private:
    EngineStatus failed_status() const {
        auto status=failure_status();
        if(status.ok())status={EngineError::INTERNAL_ERROR,"Backend operation failed"};
        return status;
    }
    template<class T> EngineResult<T> result_of(T value) const {
        if(!value.data.empty())return {std::move(value),EngineError::NONE,{}};
        auto status=failed_status();
        return {T{},status.error,std::move(status.message)};
    }
};

} // namespace framework
} // namespace lll
