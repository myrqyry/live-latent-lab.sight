#include "engines/stable_diffusion_backend.hpp"

#include <cassert>

using Backend = lll::engines::StableDiffusionBackend;
using ImageData = lll::framework::VisionEngine::ImageData;
using LatentData = lll::framework::VisionEngine::LatentData;

int main() {
    Backend backend;
    using lll::framework::EngineError;
    lll::framework::VisionEngine& engine=backend;
    const auto initial=engine.initialize_result({});
    assert(!initial.ok() && initial.error==EngineError::INVALID_CONFIG && !initial.message.empty());
    Backend::GenerationParams invalid{};
    invalid.width=0;
    const auto rejected=engine.generate_result(invalid);
    assert(!rejected.ok()&&rejected.error==EngineError::INVALID_PARAMS);
    invalid.width=64;
    const auto not_ready=engine.generate_result(invalid);
    assert(not_ready.error==EngineError::INVALID_CONFIG);
    const uint8_t pixel[3]={};
    invalid.init_view=lll::framework::ImageView{pixel,sizeof(pixel),64,64,0,lll::framework::PixelFormat::RGB8};
    assert(engine.generate_result(invalid).error==EngineError::INVALID_PARAMS);
    const auto capabilities=engine.capabilities();
    assert(capabilities.supports_cancellation&&!capabilities.supports_taesd_preview&&
           !capabilities.supports_multi_lora&&capabilities.max_controlnets==0);
    const auto latent=engine.encode_latent_result({});
    assert(!latent.ok()&&latent.error==EngineError::UNSUPPORTED);


    ImageData invalid_image{};
    invalid_image.width = 64;
    invalid_image.height = 64;
    invalid_image.channels = 3;
    assert(backend.encode_latent(invalid_image).data.empty());

    LatentData invalid_latent{};
    invalid_latent.width = 8;
    invalid_latent.height = 8;
    invalid_latent.channels = 4;
    assert(backend.decode_latent(invalid_latent).data.empty());

    lll::framework::VisionEngine::GenerationParams invalid_generation{};
    invalid_generation.width = 0;
    assert(backend.generate(invalid_generation).data.empty());

    assert(!backend.initialize({}));
    assert(!backend.last_error().empty());

    // Missing weights must fail closed through the real upstream loader.
    Backend::EngineConfig missing_model{};
    missing_model.model_path = "/definitely-not-a-real-sight-checkpoint-20261121.safetensors";
    missing_model.use_gpu = false;
    assert(!backend.initialize(missing_model));
    assert(!backend.is_ready());
    assert(!backend.last_error().empty());

    // Invalid experimental execution options must fail before attempting
    // to load a model, and must not silently fall back to auto.
    missing_model.weight_type = "invalid";
    assert(!backend.initialize(missing_model));
    assert(backend.last_error().find("wtype") != std::string::npos);
    missing_model.weight_type.clear();
    missing_model.conv_direct_mode = "invalid";
    assert(!backend.initialize(missing_model));
    assert(backend.last_error().find("conv_direct_mode") != std::string::npos);
    missing_model.conv_direct_mode.clear();
    missing_model.vram_limit_mb=4096;
    assert(engine.initialize_result(missing_model).error==EngineError::INVALID_CONFIG);
    assert(backend.last_error().find("VRAM budget requires a GPU")!=std::string::npos);
    missing_model.use_gpu=true;missing_model.backend_device="CUDA0";
    missing_model.vram_limit_mb=1024*1024+1;
    assert(engine.initialize_result(missing_model).error==EngineError::INVALID_CONFIG);
    assert(backend.last_error().find("Invalid VRAM budget")!=std::string::npos);
    missing_model.vram_limit_mb=0;missing_model.use_gpu=false;missing_model.backend_device.clear();


    // Modern optional split-model configuration is forwarded to upstream.
    missing_model.model_path.clear();
    missing_model.diffusion_model_path = "/definitely-not-a-real-diffusion-component.gguf";
    assert(!backend.initialize(missing_model));
    assert(!backend.is_ready());

    assert(backend.encode_latent(invalid_image).data.empty());
    assert(backend.last_error().find("unavailable") != std::string::npos);
    backend.set_progress_callback([](int, int, float) {});
    assert(backend.get_vram_usage_mb() == 0);
    backend.shutdown();
    return 0;
}
