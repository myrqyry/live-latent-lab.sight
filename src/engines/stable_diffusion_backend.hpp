#pragma once
#include "framework/vision_engine.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <set>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
extern "C" {
#include "stable-diffusion.h"
}

namespace lll::engines {

// This adapter uses stable-diffusion.cpp's opaque C API (2026). It supports
// both prompt-only and image-conditioned generation. It never owns OBS
// textures; callers must run expensive work away from OBS's render thread.
class StableDiffusionBackend final : public framework::VisionEngine {
public:
    using EngineError=framework::EngineError;
    ~StableDiffusionBackend() override { shutdown(); }

    static constexpr size_t max_runtime_loras=2;
    bool initialize(const EngineConfig& config) override {
        shutdown();
        if (config.model_path.empty() && config.diffusion_model_path.empty())
            return fail("A model or diffusion component path is required",EngineError::INVALID_CONFIG);
        Options options(sd_ctx_opt_create(), &sd_opt_free);
        if (!options) return fail("Unable to allocate context options");
        if (!config.model_path.empty() && !set(options.get(), "model_path", config.model_path)) return false;
        if (!config.diffusion_model_path.empty() && !set(options.get(), "diffusion_model_path", config.diffusion_model_path)) return false;
        if (!config.high_noise_diffusion_model_path.empty() && !set(options.get(), "high_noise_diffusion_model_path", config.high_noise_diffusion_model_path)) return false;
        if (!config.clip_l_path.empty() && !set(options.get(), "clip_l_path", config.clip_l_path)) return false;
        if (!config.clip_g_path.empty() && !set(options.get(), "clip_g_path", config.clip_g_path)) return false;
        if (!config.t5xxl_path.empty() && !set(options.get(), "t5xxl_path", config.t5xxl_path)) return false;
        if (!config.llm_path.empty() && !set(options.get(), "llm_path", config.llm_path)) return false;
        if (!config.vae_path.empty() && !set(options.get(), "vae_path", config.vae_path)) return false;
        if (!config.taesd_path.empty() && !set(options.get(), "taesd_path", config.taesd_path)) return false;
        if (!config.controlnet_path.empty() && !set(options.get(), "control_net_path", config.controlnet_path)) return false;
        if (config.num_threads > 0 && !set(options.get(), "n_threads", config.num_threads)) return false;
        if (config.flash_attn && !set(options.get(), "diffusion_flash_attn", true)) return false;
        if (!config.backend_device.empty()) {
            if (!set(options.get(), "backend", config.backend_device)) return false;
        } else if (!config.use_gpu && !set(options.get(), "backend", std::string("cpu"))) return false;

        if(config.vram_limit_mb){
            if(!config.use_gpu||config.backend_device=="cpu"||config.backend_device=="CPU")
                return fail("VRAM budget requires a GPU",EngineError::INVALID_CONFIG);
            if(config.vram_limit_mb>1024*1024)
                return fail("Invalid VRAM budget",EngineError::INVALID_CONFIG);
            const auto whole=config.vram_limit_mb/1024;
            const auto fraction=(config.vram_limit_mb%1024)*1000000/1024;
            const auto budget=std::to_string(whole)+"."+std::to_string(1000000+fraction).substr(1);
            if(!set(options.get(),"max_vram",budget))return false;
        }

        if (!config.weight_type.empty() &&
            !set(options.get(),"wtype",config.weight_type)) return false;
        if (!config.conv_direct_mode.empty()) {
            if(config.conv_direct_mode!="auto" && config.conv_direct_mode!="on" &&
               config.conv_direct_mode!="off") return fail("Invalid conv_direct_mode");
            if(!set(options.get(),"conv_direct_mode",config.conv_direct_mode)) return false;
        }
        sd_ctx_t* created = nullptr;
        if (sd_ctx_create(options.get(), &created) != SD_STATUS_OK || !created) {
            return fail(upstream_error("Failed to load diffusion model"));
        }
        ctx_ = created;
        if (!config.controlnet_path.empty() && !sd_ctx_has_control_net(ctx_)) {
            shutdown();
            return fail("Requested ControlNet is not active");
        }
        lora_path_ = config.lora_path;
        if (progress_callback_||progress_observer_) register_progress();
        last_error_.clear();last_code_=EngineError::NONE;
        return true;
    }

    void shutdown() override {
        // The caller must serialize this with generate() and model reload.
        if (ctx_) {
            sd_set_generation_progress_callback(ctx_, nullptr, nullptr);
            sd_ctx_free(ctx_);
            ctx_ = nullptr;
        }
        lora_path_.clear();
    }

    bool is_ready() const override { return ctx_ != nullptr; }

    ImageData generate(const GenerationParams& params) override {
        ImageData output{};
        // The upstream preview callback is process-global. Even requests
        // without previews must exclude other generations in this adapter.
        std::unique_lock generation_lock(generation_slot_,std::try_to_lock);
        if(!generation_lock.owns_lock()){
            fail("Another diffusion generation is active",EngineError::DEVICE_ERROR);return output;
        }
        cancelled_=false;callback_failed_=false;
        if (!validate(params)) return output;
        if (!ctx_) {fail("Diffusion engine is not initialized",EngineError::INVALID_CONFIG);return output;}
        const bool has_init=params.init_image||params.init_view.has_value();
        const bool has_control=params.control_image||params.control_view.has_value();
        if(params.preview_interval<0||params.preview_interval>50||
           (params.preview_interval&&!progress_observer_)){
            fail("Decoded previews require a progress observer and interval 1–50",EngineError::INVALID_PARAMS);return output;
        }
        if(params.preview_interval&&!capabilities().supports_decoded_preview){
            fail("Decoded previews are not qualified for this context",EngineError::UNSUPPORTED);return output;
        }

        Options options(sd_img_gen_opt_create(), &sd_opt_free);
        if (!options) { fail("Unable to allocate image options"); return output; }
        if (!set(options.get(), "prompt", params.prompt) ||
            !set(options.get(), "negative_prompt", params.negative_prompt) ||
            !set(options.get(), "width", params.width) ||
            !set(options.get(), "height", params.height) ||
            !set(options.get(), "seed", params.seed) ||
            !set(options.get(), "sample.steps", params.steps) ||
            !set(options.get(), "sample.guidance.txt_cfg", params.cfg_scale)) return output;
        std::vector<uint8_t> packed_init,packed_control;
        if (has_init && !set_image_input(options.get(),"init_image",params.init_image,params.init_view,params.width,params.height,packed_init)) return output;
        if (has_init) {
            // CompVis maps noise level n to sigma=n/(1-n). Bound the
            // explicit noise level below 1 and near its trained range.
            const float strength=params.continuous_denoise?std::min(params.strength,.93f):params.strength;
            if (!set(options.get(),"strength",strength)) return output;
            if(params.continuous_denoise &&
                !set(options.get(),"sample.args",std::string("strength_as_noise_level=true,force_first_sigma=true"))) return output;
        }
        if (has_control) {
            if (!set_image_input(options.get(),"control_image",params.control_image,params.control_view,params.width,params.height,packed_control) ||
                !set(options.get(), "control_strength", params.control_strength)) return output;
        }
        if (!set_sampler(options.get(), params.sample_method, sampler_names(), "sample.method", params.sample_method_name) ||
            !set_sampler(options.get(), params.scheduler, scheduler_names(), "sample.scheduler", params.scheduler_name)) return output;
        if (params.distilled_guidance >= 0 && !set(options.get(), "sample.guidance.distilled_guidance", params.distilled_guidance)) return output;
        if (!params.cache_mode.empty() && !set(options.get(), "cache.mode", params.cache_mode)) return output;
        std::vector<sd_lora_t> native_loras;
        if(params.loras) {
            if(!capabilities().supports_multi_lora){
                fail("Runtime LoRA stacks are not qualified for this context",EngineError::UNSUPPORTED);return output;
            }
            if(params.loras->size()>max_runtime_loras){
                fail("Too many LoRA adapters",EngineError::INVALID_PARAMS);return output;
            }
            std::set<std::filesystem::path> seen;
            for(const auto& spec:*params.loras){
                if(spec.path.empty()||!std::isfinite(spec.weight)||std::abs(spec.weight)>2.f){
                    fail("Invalid LoRA path or weight",EngineError::INVALID_PARAMS);return output;
                }
                std::error_code ec;
                if(!std::filesystem::is_regular_file(spec.path,ec)){
                    fail("LoRA file unavailable: "+spec.path,EngineError::MISSING_FILE);return output;
                }
                auto canonical=std::filesystem::canonical(spec.path,ec);
                if(ec||!seen.insert(canonical).second){
                    fail("Duplicate or inaccessible LoRA path",EngineError::INVALID_PARAMS);return output;
                }
                if(spec.weight!=0.f)native_loras.push_back({false,spec.weight,spec.path.c_str()});
            }
        }else if(!lora_path_.empty()){
            native_loras.push_back({false,1.f,lora_path_.c_str()});
        }
        if(!native_loras.empty()&&sd_opt_set_loras(options.get(),"loras",native_loras.data(),native_loras.size())!=SD_STATUS_OK){
            fail(upstream_error("Invalid LoRA"));return output;
        }

        // Keep the borrowed callback target valid only during this request.
        struct PreviewRegistration {
            bool active=false;
            ~PreviewRegistration(){if(active)sd_set_preview_callback(nullptr,"none",0,false,false,nullptr);}
        } preview;
        if(params.preview_interval){
            if(sd_set_preview_callback(&preview_trampoline,"tae",params.preview_interval,true,false,this)!=SD_STATUS_OK){
                fail(upstream_error("Unable to register decoded preview"));return output;
            }
            preview.active=true;
        }
        sd_result_t* raw = nullptr;
        generation_started_=std::chrono::steady_clock::now();
        const auto status=sd_generate_image(ctx_, options.get(), &raw);
        if(cancelled_||callback_failed_){
            if(raw)sd_result_free(raw);
            if(callback_failed_)fail("Progress callback failed",EngineError::INTERNAL_ERROR);
            else fail("Generation cancelled",EngineError::CANCELLED);
            return output;
        }
        if (status != SD_STATUS_OK || !raw) {
            fail(upstream_error("Image generation failed"));
            if (raw) sd_result_free(raw);
            return output;
        }
        std::unique_ptr<sd_result_t, decltype(&sd_result_free)> result(raw, &sd_result_free);
        if (sd_result_get_kind(result.get()) != SD_RESULT_IMAGE || sd_result_get_image_count(result.get()) == 0) {
            fail("Generation returned no image"); return output;
        }
        const sd_tensor_t* tensor = sd_result_get_image(result.get(), 0);
        if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3) {
            fail("Generation returned an unsupported image tensor"); return output;
        }
        const auto channels = sd_tensor_dim(tensor, 0);
        const auto width = sd_tensor_dim(tensor, 1);
        const auto height = sd_tensor_dim(tensor, 2);
        size_t length = 0;
        if ((channels != 3 && channels != 4) || width <= 0 || height <= 0 ||
            width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max() ||
            !checked_size(static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                          static_cast<uint32_t>(channels), length) ||
            sd_tensor_byte_size(tensor) != length || !sd_tensor_data(tensor)) {
            fail("Generation returned invalid image dimensions or pixels"); return output;
        }
        output.width = static_cast<uint32_t>(width);
        output.height = static_cast<uint32_t>(height);
        output.channels = static_cast<uint32_t>(channels);
        output.data.resize(length);
        std::memcpy(output.data.data(), sd_tensor_data(tensor), length);
        last_error_.clear();last_code_=EngineError::NONE;
        return output;
    }

    // The current upstream C API does not expose standalone VAE encode/decode.
    // Explicitly unavailable; do not construct a pretend latent or image.
    LatentData encode_latent(const ImageData&) override {
        fail("Standalone VAE encoding is unavailable in the current stable-diffusion.cpp C API",EngineError::UNSUPPORTED);
        return {};
    }
    ImageData decode_latent(const LatentData&) override {
        fail("Standalone VAE decoding is unavailable in the current stable-diffusion.cpp C API",EngineError::UNSUPPORTED);
        return {};
    }
    std::string backend_name() const override { return "stable-diffusion.cpp"; }
    size_t get_vram_usage_mb() const override { return 0; } // no portable telemetry
    const std::string& last_error() const { return last_error_; }
    // Use only from the serialized owner/progress callback. The caller must
    // never race context teardown with this operation.
    void cancel_current_generation() { if(ctx_){cancelled_=true;sd_cancel_generation(ctx_,SD_CANCEL_ALL);} }
    std::string model_version() const { return ctx_?sd_get_model_version_name(ctx_):"Unknown"; }

    framework::EngineStatus failure_status() const override {return {last_code_,last_error_};}
    framework::EngineCapabilities capabilities() const override {
        framework::EngineCapabilities c;
        c.supports_cancellation=true;
        c.max_controlnets=ctx_&&sd_ctx_has_control_net(ctx_)?1u:0u;
        c.supports_decoded_preview=ctx_&&model_version()=="SD 1.x";
        c.supports_multi_lora=ctx_&&model_version()=="SD 1.x";
        c.max_loras=c.supports_multi_lora?max_runtime_loras:0;
        return c;
    }
    void set_progress_callback(ProgressCallback callback) override {
        progress_observer_={};
        progress_callback_=std::move(callback);
        if(ctx_)register_progress();
    }
    bool set_progress_observer(ProgressObserver observer) override {
        progress_callback_={};
        progress_observer_=std::move(observer);
        if(ctx_)register_progress();
        return true;
    }

private:
    void register_progress(){
        const bool active=bool(progress_callback_)||bool(progress_observer_);
        sd_set_generation_progress_callback(ctx_,active?&progress_trampoline:nullptr,active?this:nullptr);
    }
    using Options = std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)>;
    static constexpr std::array<const char*, 12> sampler_names() {
        return {"euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m",
                "dpm++2mv2", "ipndm", "ipndm_v", "lcm", "ddim_trailing", "tcd"};
    }
    static constexpr std::array<const char*, 10> scheduler_names() {
        return {"discrete", "karras", "exponential", "ays", "gits",
                "sgm_uniform", "simple", "smoothstep", "kl_optimal", "lcm"};
    }
    static bool checked_size(uint32_t w, uint32_t h, uint32_t c, size_t& size) {
        if (!w || !h || !c || w > std::numeric_limits<size_t>::max() / h) return false;
        const size_t pixels = static_cast<size_t>(w) * h;
        if (c > std::numeric_limits<size_t>::max() / pixels) return false;
        size = pixels * c;
        return true;
    }
    bool validate(const GenerationParams& p) {
        size_t length = 0;
        if (p.width > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            p.height > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            !checked_size(p.width, p.height, 3, length) || p.steps < 1 ||
            !std::isfinite(p.cfg_scale) || !std::isfinite(p.strength) ||
            !std::isfinite(p.control_strength) || !std::isfinite(p.distilled_guidance) ||
            ((p.init_image||p.init_view) && (p.strength < 0 || p.strength > 1))) {
            return fail("Invalid image generation parameters",EngineError::INVALID_PARAMS);
        }
        const auto valid_view=[&](const auto& view,const uint8_t* legacy){
            return !view || (!legacy && view->valid() && view->width==p.width && view->height==p.height);
        };
        if(!valid_view(p.init_view,p.init_image)||!valid_view(p.control_view,p.control_image))
            return fail("Invalid or ambiguous input image view",EngineError::INVALID_PARAMS);
        return true;
    }
    bool set_image_input(sd_opt_t* opt,const char* key,const uint8_t* legacy,
                         const std::optional<framework::ImageView>& view,uint32_t w,uint32_t h,
                         std::vector<uint8_t>& packed) {
        if(!view)return set_image(opt,key,legacy,w,h);
        using framework::PixelFormat;
        if(view->format==PixelFormat::RGB8&&view->stride()==view->row_bytes())
            return set_image(opt,key,view->data,w,h);
        size_t bytes=0;
        if(!checked_size(w,h,3,bytes))return fail("Invalid source image");
        packed.resize(bytes);
        for(uint32_t y=0;y<h;++y)for(uint32_t x=0;x<w;++x){
            const auto* src=view->pixel(x,y);
            auto* dst=packed.data()+(size_t(y)*w+x)*3;
            if(view->format==PixelFormat::GRAY8)dst[0]=dst[1]=dst[2]=src[0];
            else {
                const bool bgr=view->format==PixelFormat::BGR8||view->format==PixelFormat::BGRA8;
                dst[0]=src[bgr?2:0];dst[1]=src[1];dst[2]=src[bgr?0:2];
            }
        }
        return set_image(opt,key,packed.data(),w,h);
    }
    bool set_image(sd_opt_t* opt, const char* key, const uint8_t* rgb, uint32_t w, uint32_t h) {
        size_t bytes = 0;
        if (!rgb || !checked_size(w, h, 3, bytes)) return fail("Invalid source image");
        const int64_t shape[] = {3, static_cast<int64_t>(w), static_cast<int64_t>(h)};
        std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> tensor(
            sd_tensor_create(SD_TENSOR_U8, 3, shape, rgb, bytes), &sd_tensor_free);
        if (!tensor || sd_opt_set_tensor(opt, key, tensor.get()) != SD_STATUS_OK)
            return fail(upstream_error("Invalid input image"));
        return true;
    }
    template <typename T> bool set(sd_opt_t* opt, const char* key, T value) {
        sd_status_t status;
        if constexpr (std::is_same_v<T, std::string>) status = sd_opt_set_string(opt, key, value.c_str());
        else if constexpr (std::is_same_v<T, bool>) status = sd_opt_set_bool(opt, key, value);
        else if constexpr (std::is_floating_point_v<T>) status = sd_opt_set_float(opt, key, value);
        else status = sd_opt_set_int(opt, key, static_cast<int64_t>(value));
        return status == SD_STATUS_OK || fail(upstream_error(std::string("Invalid option ") + key));
    }
    template <size_t N> bool set_sampler(sd_opt_t* opt, int index,
                                          const std::array<const char*, N>& names, const char* key,
                                          const std::string& explicit_name) {
        if (!explicit_name.empty()) return set(opt, key, explicit_name);
        if (index == -1) return true; // current upstream model-selected default
        if (index < 0 || static_cast<size_t>(index) >= names.size()) return fail("Invalid legacy sampling choice");
        return sd_opt_set_string(opt, key, names[static_cast<size_t>(index)]) == SD_STATUS_OK ||
               fail(upstream_error(std::string("Invalid option ") + key));
    }
    static std::string upstream_error(const std::string& fallback) {
        const char* diagnostic = sd_get_last_error();
        return diagnostic && *diagnostic ? fallback + ": " + diagnostic : fallback;
    }
    bool fail(std::string message,EngineError code=EngineError::INTERNAL_ERROR) { last_code_=code;last_error_ = std::move(message); return false; }
    static void progress_trampoline(const sd_generation_progress_t* event, void* data) {
        auto* self = static_cast<StableDiffusionBackend*>(data);
        if (!self || !event || self->cancelled_ || self->callback_failed_) return;
        const auto clamp = [](int64_t n) -> int {
            return static_cast<int>(std::clamp<int64_t>(n, 0, std::numeric_limits<int>::max()));
        };
        // The context-local API reports work units, not guaranteed denoising steps.
        const float elapsed=std::chrono::duration<float>(std::chrono::steady_clock::now()-self->generation_started_).count();
        try {
            if(self->progress_observer_) {
                if(!self->progress_observer_({clamp(event->completed),clamp(event->total),elapsed,{}}))
                    self->cancel_current_generation();
            } else if(self->progress_callback_) {
                self->progress_callback_(clamp(event->completed),clamp(event->total),0.f);
            }
        } catch(...) {
            self->callback_failed_=true;
            self->cancel_current_generation();
        }
    }
    static void preview_trampoline(int step,int count,const sd_tensor_t* const* frames,bool noisy,void* data) noexcept {
        auto* self=static_cast<StableDiffusionBackend*>(data);
        if(!self||self->cancelled_||self->callback_failed_||!self->progress_observer_||noisy||count!=1||!frames)return;
        const auto* tensor=frames[0];
        if(!tensor||sd_tensor_type(tensor)!=SD_TENSOR_U8||sd_tensor_rank(tensor)!=3)return;
        const auto c=sd_tensor_dim(tensor,0),w=sd_tensor_dim(tensor,1),h=sd_tensor_dim(tensor,2);
        size_t bytes=0;
        if((c!=3&&c!=4)||w<=0||h<=0||w>16384||h>16384||
            !checked_size(uint32_t(w),uint32_t(h),uint32_t(c),bytes)||bytes!=sd_tensor_byte_size(tensor))return;
        framework::ImageView view{static_cast<const uint8_t*>(sd_tensor_data(tensor)),bytes,uint32_t(w),uint32_t(h),0,
            c==3?framework::PixelFormat::RGB8:framework::PixelFormat::RGBA8};
        if(!view.valid())return;
        const auto info=sd_get_preview_info();
        try {
            const float elapsed=std::chrono::duration<float>(std::chrono::steady_clock::now()-self->generation_started_).count();
            if(!self->progress_observer_({static_cast<int>(std::min<int64_t>(std::abs(int64_t(step)),std::numeric_limits<int>::max())),info.total_steps,elapsed,view}))
                self->cancel_current_generation();
        }catch(...){
            self->callback_failed_=true;self->cancel_current_generation();
        }
    }
    inline static std::mutex generation_slot_;
    sd_ctx_t* ctx_ = nullptr;
    std::string lora_path_;
    std::string last_error_;
    ProgressCallback progress_callback_;
    ProgressObserver progress_observer_;
    EngineError last_code_=EngineError::NONE;
    bool cancelled_=false,callback_failed_=false;
    std::chrono::steady_clock::time_point generation_started_{};
};

} // namespace lll::engines
