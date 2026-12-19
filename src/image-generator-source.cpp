#include "core/generative_presets.hpp"
#include "common/preferences.hpp"
#include <obs-module.h>
#include <graphics/graphics.h>
#include <util/dstr.h>
#include <util/platform.h>
#include <util/threading.h>
#include <media-io/video-io.h>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include <thread>
#include <condition_variable>
#include <fstream>
#include <iomanip>
#include <sstream>
#include "engines/stable_diffusion_backend.hpp"
#include "core/native_sd_feedback.hpp"
#include "core/native_sd_exposure.hpp"
#include "core/native_sd_schedule.hpp"
#include "core/native_sd_preview.hpp"
#include "core/native_sd_preview_flow.hpp"
#include <graphics/vec2.h>
#include <graphics/vec4.h>
#include <util/bmem.h>
#include "core/native_sd_session.hpp"
#ifdef __linux__
#include "core/gguf_diffusion_client.hpp"
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <chrono>
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
#include "core/onnx_depth_processor.hpp"
#include <opencv2/imgproc.hpp>
#endif
#ifdef SIGHT_SD_GENERATOR_CUDA_GUARD
#include <cuda_runtime_api.h>
#endif

// Keep the image loader private to this source: VRM already provides an
// independent stb_image implementation in the same OBS plugin module.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "common/stb_image.h"
#include "common/bounded-image-input.hpp"

#define S_MODEL_PATH "model_path"
#define S_DIFFUSION_PATH "diffusion_model_path"
#define S_HIGH_NOISE_PATH "high_noise_diffusion_model_path"
#define S_VAE_PATH "vae_path"
#define S_TAESD_PATH "taesd_path"
#define S_CLIP_L_PATH "clip_l_path"
#define S_CLIP_G_PATH "clip_g_path"
#define S_T5_PATH "t5xxl_path"
#define S_LLM_PATH "llm_path"
#define S_LORA_PATH "lora_path"
#define S_SAMPLER_NAME "sampler_name"
#define S_SCHEDULER_NAME "scheduler_name"
#define S_CACHE_MODE "cache_mode"
#define S_DISTILLED_GUIDANCE "distilled_guidance"
#define S_PROMPT "prompt"
#define S_NEGATIVE_PROMPT "negative_prompt"
#define S_INIT_IMAGE "init_image"
#define S_STEPS "steps"
#define S_CFG_SCALE "cfg_scale"
#define S_SEED "seed"
#define S_WIDTH "width"
#define S_HEIGHT "height"
#define S_BUTTON_GENERATE "generate_button"

#define S_ENDLESS_MODE "endless_mode"
#define S_ZOOM "zoom_factor"
#define S_PAN_X "pan_x"
#define S_PAN_Y "pan_y"
#define S_SAVE_EVERY "save_every_frame"
#define S_OUTPUT_DIR "output_dir"
#define S_STRENGTH "denoising_strength"

struct image_gen_data {
    obs_source_t *context;
    
    // Properties
    std::string model_path;
    std::string diffusion_model_path;
    std::string high_noise_diffusion_model_path;
    std::string vae_path;
    std::string taesd_path;
    std::string clip_l_path;
    std::string clip_g_path;
    std::string t5xxl_path;
    std::string llm_path;
    std::string lora_path;
    std::string sampler_name;
    std::string scheduler_name;
    std::string cache_mode;
    float distilled_guidance = -1.0f;
    std::string prompt;
    std::string negative_prompt;
    std::string init_image_path;
    int steps = 20;
    float cfg_scale = 7.0f;
    int64_t seed = -1;
    std::atomic<int> width{512},height{512};
    
    // Endless mode properties
    bool endless_mode = false;
    float zoom_factor = 1.0f;
    float pan_x = 0.0f;
    float pan_y = 0.0f;
    bool save_every_frame = false;
    std::string output_dir;
    float strength = 0.7f;

    // State
    gs_texture_t *texture = nullptr;
    gs_texture_t *previous_texture=nullptr;
    gs_effect_t *preview_effect=nullptr;
    gs_texture_t *preview_flow_texture=nullptr;
    // Intermediate images never replace the completed feedback texture.
    gs_texture_t *step_texture=nullptr;
    std::mutex step_mutex;
    std::vector<uint8_t> step_pixels;
    uint32_t step_width=0,step_height=0;
    uint64_t step_pending_request=0,step_uploaded_request=0,step_uploaded_epoch=0,step_pending_epoch=0;
    std::atomic<uint64_t> step_active_request{0},step_draws{0};
    std::atomic<int> step_preview_interval{0};
    sight::sd::PreviewFlowResult pending_flow{};
    float displayed_flow_coverage=0;
    std::atomic<bool> preview_flow{false};
    std::atomic<uint64_t> flow_draws{0};
    std::atomic<float> drawn_flow_coverage{0.f};
    sight::sd::PreviewKey pending_key{},displayed_key{};
    uint64_t blend_started=0,blend_duration=0;
    std::atomic<unsigned> preview_ms{0};
    std::atomic<uint64_t> preview_draws{0};
    std::atomic<float> preview_progress{1.f};
    std::vector<uint8_t> texture_data;
    uint32_t texture_width = 0;
    uint32_t texture_height = 0;
    bool new_texture_ready = false;
    
    std::atomic<uint64_t> epoch{0},published{0},feedback_frames{0},guided_frames{0};
    std::atomic<uint64_t> exposure_frames{0};
    std::atomic<bool> context_loaded{false};

    // Worker
    std::thread worker_thread;
    std::atomic<bool> stop_thread{false};
    std::atomic<bool> trigger_generation{false};
    std::mutex curr_mutex; // Protects data exchanged with worker (only path/prompt/etc copies)
    std::mutex param_mutex; // Protects worker_job parameters
    
    // Internal copies for the worker to avoid locking the main struct too long
    struct WorkerJob {
         std::string device,controlnet,guide,depth_model,runtime;
         size_t vram_limit_mb=0;
         std::string motion_schedule,prompt_schedule;
         int seed_stride=0,refresh_interval=0,frame_limit=0;
         float exposure_strength=0;
         float control_strength=.65f;
         sight::sd::EdgeGuideSettings edge_guide;
         bool continuous=false;
         std::string model_path;
         std::string diffusion_model_path;
         std::string high_noise_diffusion_model_path;
         std::string vae_path;
         std::string taesd_path;
         std::string clip_l_path;
         std::string clip_g_path;
         std::string t5xxl_path;
         std::string llm_path;
         std::string lora_path,lora_path_2;
         bool runtime_lora_stack=false;
         float lora_weight=1.f,lora_weight_2=1.f;
         std::string sampler_name;
         std::string scheduler_name;
         std::string cache_mode;
         float distilled_guidance;
         std::string prompt;
         std::string negative_prompt;
         std::string init_image_path;
         int steps;
         float cfg_scale;
         int64_t seed;
         int width;
         int height;

         bool endless_mode;
         TransformParams transform;
         bool save_every_frame;
         std::string output_dir;
         float strength;

         bool same_gguf_job(const WorkerJob& other) const {
             return std::tie(runtime,model_path,taesd_path,prompt,negative_prompt,init_image_path,
                 steps,cfg_scale,seed,width,height,strength,vram_limit_mb)==
                 std::tie(other.runtime,other.model_path,other.taesd_path,other.prompt,other.negative_prompt,
                 other.init_image_path,other.steps,other.cfg_scale,other.seed,other.width,other.height,
                 other.strength,other.vram_limit_mb);
         }
    } worker_job{};
    
    obs_hotkey_id hotkey_gen = OBS_INVALID_HOTKEY_ID;
    
    mutable std::mutex status_mutex;
    std::string status_buffer;
};

// -------------------------------------------------------------------------------------------------
// WORKER THREAD
// -------------------------------------------------------------------------------------------------

static void set_status(image_gen_data *data, const char *msg) {
    std::lock_guard<std::mutex> lock(data->status_mutex);
    data->status_buffer = msg ? msg : "";
}

// Simple PPM Writer (Uncompressed RGB)
static bool save_ppm(const std::string& path, int width, int height, const uint8_t* data) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    // P6 header
    ofs << "P6\n" << width << " " << height << "\n255\n";

    // Write pixel data (convert RGBA to RGB)
    std::vector<uint8_t> rgb(width * height * 3);
    for (int i = 0; i < width * height; ++i) {
        rgb[i*3+0] = data[i*4+0];
        rgb[i*3+1] = data[i*4+1];
        rgb[i*3+2] = data[i*4+2];
    }

    ofs.write((const char*)rgb.data(), rgb.size());
    ofs.flush();
    return bool(ofs);
}

using Backend=lll::engines::StableDiffusionBackend;
static void update(void *data, obs_data_t *settings);
static bool gguf_runtime(std::string_view name){
    return name=="gguf-resident"||name=="gguf-offload"||name=="gguf-stream";
}
#ifdef __linux__
static std::string gguf_path(){
    if(const char* path=std::getenv("SIGHT_GGUF_IMAGE_WORKER"))return path;
    std::string path;
    if(char* found=obs_module_file("sd-gguf/sight-gguf-image-worker")){path=found;bfree(found);}
    return path;
}
static bool gguf_worker_available(){
    const auto worker=gguf_path();
    std::error_code error;
    return sight::ggufwire::absolute(worker)&&std::filesystem::is_regular_file(worker,error)&&
        !error&&access(worker.c_str(),X_OK)==0;
}
static const char* gguf_preflight(const image_gen_data::WorkerJob& job){
    if(!gguf_runtime(job.runtime))return nullptr;
    if(job.model_path.empty())return "Choose a local SD1 LCM checkpoint for the GGUF runtime";
    if(job.taesd_path.empty())return "Choose the matching TAESD model for the GGUF runtime";
    if(!gguf_worker_available())return "This Sight install has no configured local GGUF worker";
    if(job.prompt.find_first_not_of(" \t\r\n")==std::string::npos||
       !sight::ggufwire::plain_prompt(job.prompt)||!sight::ggufwire::plain_prompt(job.negative_prompt))
        return "GGUF requires a nonempty plain-text prompt, up to 4096 bytes";
    // A filesystem check is left to the worker; scene updates, property
    // callbacks and hotkeys never hash or load a model.
    return nullptr;
}
#endif
static void command(image_gen_data*d,bool start){
    // OBS defers video-source update callbacks. Start must snapshot the
    // source's current settings even before the next video tick.
    if(start){
        if(auto*settings=obs_source_get_settings(d->context)){
            update(d,settings);
            obs_data_release(settings);
        }
    }
    std::lock_guard lock(d->param_mutex);
    ++d->epoch;
    if(start){d->published=0;d->feedback_frames=0;d->guided_frames=0;d->exposure_frames=0;}
#ifdef __linux__
    if(start)if(const auto* error=gguf_preflight(d->worker_job)){
        d->trigger_generation=false;
        set_status(d,error);
        return;
    }
#endif
    d->trigger_generation=start;
    set_status(d,start?"Queued":"Stopped");
}
static bool headroom(const std::string&device,bool cold,bool control){
    if(device=="cpu")return true;
#ifdef SIGHT_SD_GENERATOR_CUDA_GUARD
    size_t free=0,total=0;
    return device=="CUDA0"&&cudaSetDevice(0)==cudaSuccess&&cudaMemGetInfo(&free,&total)==cudaSuccess&&
        free>=(cold?(control?6000ull:4500ull):700ull)*1024*1024;
#else
    (void)cold;(void)control;return false;
#endif
}
static void worker_func(image_gen_data *d) {
    Backend backend;
    std::unique_lock<std::mutex> slot(sight::sd::session_slot,std::defer_lock);
    Backend::EngineConfig active{};
    sight::sd::Feedback feedback;
    sight::sd::ExposureAnchor exposure;
    std::string anchor_prompt;
    sight::sd::PreviewFlow preview_flow_estimator;
    uint64_t run=0,frame=0,step_request_sequence=0;
    int64_t base_seed=42;
    sight::sd::AnimationSchedule schedule;
    std::string parsed_motion,parsed_prompts;
    bool schedule_valid=false;
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
    std::unique_ptr<lll::OnnxDepthProcessor> depth;
    std::string depth_path;
    sight::sd::NativeEdgeGuide edge_guide;
#endif
    auto release=[&]{
        backend.shutdown();d->context_loaded=false;
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
        depth.reset();depth_path.clear();edge_guide.release_workspace();
#endif
        if(slot.owns_lock())slot.unlock();
    };
    auto stale=[&](uint64_t id){return d->stop_thread||!d->trigger_generation||d->epoch!=id;};
    while(!d->stop_thread){
        decltype(d->worker_job) job;
        uint64_t id;
        {
            std::lock_guard lock(d->param_mutex);
            id=d->epoch;job=d->worker_job;
        }
        if(!d->trigger_generation){
            if(slot.owns_lock())release();
            std::this_thread::sleep_for(std::chrono::milliseconds(30));continue;
        }
        try{
            if(stale(id))continue;
            if(id!=run){
                feedback.reset();exposure.reset();anchor_prompt.clear();frame=0;run=id;
                base_seed=job.seed>=0?job.seed:int64_t(uint64_t(std::chrono::system_clock::now().time_since_epoch().count())&uint64_t(INT64_MAX));
            }
            if(job.endless_mode&&job.frame_limit>0&&frame>=uint64_t(job.frame_limit)){
                std::lock_guard lock(d->param_mutex);
                if(!stale(id)){d->trigger_generation=false;set_status(d,"Sequence complete");}
                continue;
            }
            if(!sight::sd::valid_feedback_size(job.width,job.height)||job.steps<1||job.steps>50||
                !std::isfinite(job.cfg_scale)||job.cfg_scale<0||job.cfg_scale>20||!std::isfinite(job.strength)||job.strength<0||job.strength>1)
                throw std::runtime_error("Invalid generator dimensions or sampling settings");
            if(job.runtime!="pinned"&&!job.runtime.empty()){
#ifdef __linux__
                // Separate trusted local worker; never load the older struct
                // ABI into this process or select it as a silent fallback.
                const auto mode=job.runtime.starts_with("gguf-")?job.runtime.substr(5):"";
                const auto budget=job.vram_limit_mb?job.vram_limit_mb:2048;
                if(mode!="resident"&&mode!="offload"&&mode!="stream")
                    throw std::runtime_error("Unknown local diffusion runtime");
                if(job.endless_mode||job.continuous||job.save_every_frame||
                   job.runtime_lora_stack||!job.lora_path.empty()||!job.lora_path_2.empty()||
                   (!job.guide.empty()&&job.guide!="off")||!job.controlnet.empty()||
                   !job.diffusion_model_path.empty()||!job.high_noise_diffusion_model_path.empty()||
                   !job.vae_path.empty()||!job.clip_l_path.empty()||!job.clip_g_path.empty()||
                   !job.llm_path.empty()||!job.t5xxl_path.empty()||
                   (!job.cache_mode.empty()&&job.cache_mode!="disabled")||job.distilled_guidance!=-1.f||
                   (!job.sampler_name.empty()&&job.sampler_name!="lcm")||
                   (!job.scheduler_name.empty()&&job.scheduler_name!="lcm")||d->step_preview_interval)
                    throw std::runtime_error("GGUF runtime is one-shot SD1 LCM only; disable recursive, split-model, LoRA, guide, cache and step preview options");
                if(job.device!="CUDA0"||(budget!=2048&&budget!=3072&&budget!=4096))
                    throw std::runtime_error("GGUF runtime requires CUDA0 and a 2048/3072/4096 MiB budget (0 uses 2048)");
                sight::ggufwire::Request request;
                request.width=job.width;request.height=job.height;request.steps=job.steps;
                request.seed_lo=uint32_t(base_seed);request.seed_hi=uint32_t(uint64_t(base_seed)>>32);
                request.cfg=std::bit_cast<uint32_t>(job.cfg_scale);
                request.strength=std::bit_cast<uint32_t>(job.strength);
                if(!sight::ggufwire::plain_prompt(job.prompt)||!sight::ggufwire::plain_prompt(job.negative_prompt))
                    throw std::runtime_error("GGUF runtime requires bounded plain-text prompts");
                request.prompt=uint32_t(job.prompt.size());request.negative=uint32_t(job.negative_prompt.size());
                if(!sight::ggufwire::valid(request))
                    throw std::runtime_error("GGUF runtime requires 128–512 aligned dimensions, 2–8 steps, CFG 1–3 and positive denoise");
                const auto worker=gguf_path();
                if(!sight::ggufwire::absolute(worker)||!std::filesystem::is_regular_file(worker))
                    throw std::runtime_error("Local GGUF image worker unavailable; configure a qualified trusted local runtime");
                if(!sight::ggufwire::absolute(job.model_path)||!sight::ggufwire::absolute(job.taesd_path)||
                   !std::filesystem::is_regular_file(job.model_path)||!std::filesystem::is_regular_file(job.taesd_path))
                    throw std::runtime_error("GGUF runtime requires a local SD1 LCM checkpoint and TAESD");
                std::string journal;
                if(char*path=obs_module_config_path("gguf-image-guards")){journal=path;bfree(path);}
                if(!sight::ggufwire::absolute(journal))
                    throw std::runtime_error("GGUF worker journal unavailable");
                std::filesystem::create_directories(std::filesystem::path(journal).parent_path());
                if(mkdir(journal.c_str(),0700)&&errno!=EEXIST)
                    throw std::runtime_error("Cannot create private GGUF worker journal");
                std::vector<uint8_t> input,output;
                if(!job.init_image_path.empty()){
                    std::ifstream file(job.init_image_path,std::ios::binary|std::ios::ate);
                    const auto size=file.tellg();
                    if(size<=0||size>64*1024*1024)
                        throw std::runtime_error("Initial image unreadable or exceeds 64 MiB");
                    auto encoded=std::vector<uint8_t>(size_t(size));
                    if(!file.seekg(0)||!file.read(reinterpret_cast<char*>(encoded.data()),std::streamsize(size)))
                        throw std::runtime_error("Unable to read initial image bytes");
                    int iw=0,ih=0,ic=0;
                    constexpr int limit=4096;
                    if(!stbi_info_from_memory(encoded.data(),int(encoded.size()),&iw,&ih,&ic)||
                       iw<=0||ih<=0||iw>limit||ih>limit)
                        throw std::runtime_error("Initial image unreadable or exceeds 4096×4096");
                    std::unique_ptr<uint8_t,decltype(&stbi_image_free)> img(
                        stbi_load_from_memory(encoded.data(),int(encoded.size()),&iw,&ih,&ic,4),&stbi_image_free);
                    if(!img||iw<=0||ih<=0||iw>limit||ih>limit)
                        throw std::runtime_error("Initial image unreadable or exceeds 4096×4096");
                    std::vector<uint8_t> resized(size_t(job.width)*job.height*4);
                    if(!resize_bilinear(img.get(),size_t(iw)*ih*4,iw,ih,resized.data(),resized.size(),job.width,job.height))
                        throw std::runtime_error("Initial image resize failed");
                    input.resize(size_t(job.width)*job.height*3);
                    lll::convert_rgba_to_rgb(resized.data(),input.data(),size_t(job.width)*job.height);
                }
                if(stale(id))continue;
                release();
                if(!slot.try_lock())throw std::runtime_error("Another native diffusion context is active");
                set_status(d,"Generating local GGUF image");
                const bool generated=sight::ggufwire::generate(worker,job.model_path,job.taesd_path,
                    mode,std::to_string(budget/1024),journal,request,input,job.prompt,job.negative_prompt,output,120000,[&]{return stale(id);});
                release();
                if(stale(id))continue;
                if(!generated||!feedback.accept(output,job.width,job.height,3))
                    throw std::runtime_error("Local GGUF worker failed; inspect log and recovery status (no fallback)");
                {
                    std::lock_guard lock(d->param_mutex);
                    if(stale(id))continue;
                    {
                        std::lock_guard publish(d->curr_mutex);
                        d->texture_data=feedback.rgba();d->texture_width=job.width;d->texture_height=job.height;
                        d->pending_key={id,0,uint32_t(job.width),uint32_t(job.height),os_gettime_ns(),false,job.transform};
                        d->pending_flow={};d->new_texture_ready=true;
                    }
                    ++d->published;d->trigger_generation=false;
                    set_status(d,"Idle");
                }
                blog(LOG_INFO,"[Sight] SIGHT_GGUF_IMAGE_SOURCE_20261213 mode=%s",mode.c_str());
                continue;
#else
                throw std::runtime_error("Local GGUF image worker currently requires Linux");
#endif
            }
            sight::sd::AnimationValues animation{job.transform,job.strength,job.control_strength,job.prompt};
            if(job.endless_mode){
                if(!schedule_valid||job.motion_schedule!=parsed_motion||job.prompt_schedule!=parsed_prompts){
                    std::string error;
                    if(!schedule.parse(job.motion_schedule,job.prompt_schedule,error))
                        throw std::runtime_error(error);
                    parsed_motion=job.motion_schedule;parsed_prompts=job.prompt_schedule;schedule_valid=true;
                }
            }
            const bool guided=job.guide!="off";
            if(!std::isfinite(job.control_strength)||job.control_strength<0||job.control_strength>1)
                throw std::runtime_error("Invalid ControlNet strength");
            if(guided&&(!job.endless_mode||job.controlnet.empty()||
                !std::filesystem::is_regular_file(job.controlnet)||
                (job.guide!="canny"&&job.guide!="tile"&&job.guide!="depth"&&job.guide!="edge_mix")))
                throw std::runtime_error("Feedback guidance needs Endless Mode and a matching local ControlNet");
            if(job.guide=="edge_mix"&&!job.edge_guide.valid())
                throw std::runtime_error("Invalid edge mix settings: low threshold must not exceed high threshold");
            if(job.guide=="depth"&&!std::filesystem::is_regular_file(job.depth_model))
                throw std::runtime_error("Depth guidance requires a local Depth Anything V2 ONNX model");
            Backend::EngineConfig config{};
            config.model_path=job.model_path;config.diffusion_model_path=job.diffusion_model_path;
            config.high_noise_diffusion_model_path=job.high_noise_diffusion_model_path;
            config.vae_path=job.vae_path;config.taesd_path=job.taesd_path;
            config.clip_l_path=job.clip_l_path;config.clip_g_path=job.clip_g_path;
            config.t5xxl_path=job.t5xxl_path;config.llm_path=job.llm_path;config.lora_path=job.runtime_lora_stack?"":job.lora_path;
            config.controlnet_path=guided?job.controlnet:"";config.backend_device=job.device;
            config.use_gpu=job.device!="cpu";config.num_threads=2;
            config.vram_limit_mb=job.vram_limit_mb;
            const bool same=backend.is_ready()&&active.model_path==config.model_path&&
                active.diffusion_model_path==config.diffusion_model_path&&
                active.high_noise_diffusion_model_path==config.high_noise_diffusion_model_path&&
                active.vae_path==config.vae_path&&active.taesd_path==config.taesd_path&&
                active.clip_l_path==config.clip_l_path&&active.clip_g_path==config.clip_g_path&&
                active.t5xxl_path==config.t5xxl_path&&active.llm_path==config.llm_path&&
                active.lora_path==config.lora_path&&active.controlnet_path==config.controlnet_path&&
                active.backend_device==config.backend_device&&active.vram_limit_mb==config.vram_limit_mb;
            if(!same){
                release();feedback.reset();exposure.reset();anchor_prompt.clear();frame=0;
                if(!slot.try_lock())throw std::runtime_error("Another native diffusion context is active");
                if(config.model_path.empty()&&config.diffusion_model_path.empty())throw std::runtime_error("Select a local checkpoint");
                if(!headroom(job.device,true,guided))throw std::runtime_error("Insufficient CUDA headroom or CUDA backend unavailable; no CPU fallback");
                set_status(d,"Loading native diffusion model");
                if(!backend.initialize(config))throw std::runtime_error(backend.last_error());
                if((job.continuous||guided)&&backend.model_version()!="SD 1.x")
                    throw std::runtime_error("Continuous denoise and guided feedback currently require SD 1.x");
                active=config;d->context_loaded=true;
                blog(LOG_INFO,"[Sight] SIGHT_SD_GENERATOR_CONTEXT_READY");
                blog(LOG_INFO,"[Sight/SD] SIGHT_SD_VRAM_BUDGET_V1 generator_mib=%zu",job.vram_limit_mb);
            }
            if((job.continuous||guided)&&backend.model_version()!="SD 1.x")
                throw std::runtime_error("Continuous denoise and guided feedback currently require SD 1.x");
            if(stale(id))continue;
            if(!headroom(job.device,false,guided))throw std::runtime_error("Insufficient free CUDA memory");
            if(job.endless_mode)animation=schedule.evaluate(frame,std::move(animation),job.prompt);
            Backend::GenerationParams p{};
            p.prompt=animation.prompt;p.negative_prompt=job.negative_prompt;
            p.width=job.width;p.height=job.height;p.steps=job.steps;
            p.cfg_scale=job.cfg_scale;p.strength=animation.denoise;p.continuous_denoise=job.continuous;
            p.seed=job.endless_mode?sight::sd::feedback_seed(base_seed,frame,job.seed_stride):base_seed;
            p.sample_method_name=job.sampler_name;p.scheduler_name=job.scheduler_name;
            if(job.runtime_lora_stack){
                p.loras.emplace();
                if(!job.lora_path.empty())p.loras->push_back({job.lora_path,job.lora_weight});
                if(!job.lora_path_2.empty())p.loras->push_back({job.lora_path_2,job.lora_weight_2});
            }
            p.cache_mode=job.cache_mode;p.distilled_guidance=job.distilled_guidance;
            const bool refresh=frame>0&&job.refresh_interval>0&&frame%uint64_t(job.refresh_interval)==0;
            std::vector<uint8_t> init,guide;
            if(job.endless_mode&&!refresh&&!feedback.rgba().empty()){
                init=feedback.init_rgb(p.width,p.height,animation.transform);
                if(init.empty())throw std::runtime_error("Invalid feedback geometry or transform");
            }else if(frame==0&&!job.init_image_path.empty()){
                auto reference=sight::loadReferenceImage(std::filesystem::path(std::u8string(job.init_image_path.begin(),job.init_image_path.end())));
                if(stale(id))continue;
                if(!reference.pixels)throw std::runtime_error("Initial image unreadable or exceeds image limits");
                const int iw=reference.width,ih=reference.height;
                const auto &img=reference.pixels;
                std::vector<uint8_t> resized(size_t(p.width)*p.height*4);
                if(!resize_bilinear(img.get(),size_t(iw)*ih*4,iw,ih,resized.data(),resized.size(),p.width,p.height))
                    throw std::runtime_error("Initial image resize failed");
                init.resize(size_t(p.width)*p.height*3);
                lll::convert_rgba_to_rgb(resized.data(),init.data(),size_t(p.width)*p.height);
            }
            if(stale(id))continue;
            const bool recursive=job.endless_mode&&frame>0&&!refresh&&!init.empty();
            if(!init.empty())p.init_view=lll::framework::ImageView{init.data(),init.size(),p.width,p.height,0,lll::framework::PixelFormat::RGB8};
            if(guided&&!init.empty()){
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
                if(job.guide=="depth"){
                    if(!depth||depth_path!=job.depth_model){
                        depth=std::make_unique<lll::OnnxDepthProcessor>();
                        if(!depth->load(job.depth_model,false))throw std::runtime_error(depth->last_error());
                        depth_path=job.depth_model;
                    }
                    const double scale=std::min(1.,280./std::max(p.width,p.height));
                    const int dw=std::max(14,int(std::round(p.width*scale/14))*14);
                    const int dh=std::max(14,int(std::round(p.height*scale/14))*14);
                    cv::Mat small,large;
                    cv::resize(cv::Mat(int(p.height),int(p.width),CV_8UC3,init.data()),small,cv::Size(dw,dh),0,0,cv::INTER_AREA);
                    std::vector<uint8_t> gray;
                    if(!depth->estimate(small.data,dw,dh,gray)||gray.size()!=size_t(dw)*dh)
                        throw std::runtime_error("Depth preprocessor failed: "+depth->last_error());
                    cv::resize(cv::Mat(dh,dw,CV_8UC1,gray.data()),large,cv::Size(p.width,p.height),0,0,cv::INTER_LINEAR);
                    guide.resize(init.size());
                    for(size_t i=0;i<large.total();++i)for(unsigned c=0;c<3;++c)guide[i*3+c]=large.data[i];
                }else if(job.guide=="edge_mix"){
                    if(!edge_guide.make(init,p.width,p.height,job.edge_guide,guide))
                        throw std::runtime_error("Composite edge preprocessor failed");
                    if(frame<3||frame%60==0)
                        blog(LOG_INFO,"[Sight] SIGHT_SD_EDGE_MIX frame=%llu mix=%.2f radius=%d",
                             (unsigned long long)frame,job.edge_guide.mix,job.edge_guide.radius);
                }else if(!sight::sd::make_native_guide(init,p.width,p.height,job.guide,guide))
                    throw std::runtime_error("Native feedback preprocessor failed");
#else
                throw std::runtime_error("Feedback preprocessing unavailable in this build");
#endif
                p.control_view=lll::framework::ImageView{guide.data(),guide.size(),p.width,p.height,0,lll::framework::PixelFormat::RGB8};p.control_strength=animation.control_strength;
            }
            set_status(d,recursive?"Generating feedback frame":"Generating initial image");
            p.preview_interval=d->step_preview_interval.load();
            const auto request=++step_request_sequence;
            // RAII clears visibility even when generation throws or is cancelled.
            struct StepScope {
                std::atomic<uint64_t>& active;
                ~StepScope(){active=0;}
            } step_scope{d->step_active_request};
            if(p.preview_interval)d->step_active_request=request;
            if(!backend.set_progress_observer([&](const lll::framework::ProgressInfo& info){
                if(stale(id))return false;
                if(info.preview&&d->step_preview_interval.load()){
                    const auto& view=*info.preview;
                    if(view.valid()&&view.width==p.width&&view.height==p.height){
                        std::unique_lock lock(d->step_mutex,std::try_to_lock);
                        if(lock.owns_lock()){
                            d->step_pixels.resize(size_t(view.width)*view.height*4);
                            for(uint32_t y=0;y<view.height;++y)for(uint32_t x=0;x<view.width;++x){
                                auto*dst=d->step_pixels.data()+(size_t(y)*view.width+x)*4;
                                const auto*src=view.pixel(x,y);
                                dst[0]=src[0];dst[1]=src[1];dst[2]=src[2];dst[3]=255;
                            }
                            d->step_width=view.width;d->step_height=view.height;
                            d->step_pending_epoch=id;d->step_pending_request=request;
                        }
                    }
                }
                return !stale(id);
            }))throw std::runtime_error(backend.last_error());
            auto generated=backend.generate_result(p);d->step_active_request=0;backend.set_progress_observer({});
            if(stale(id))continue;
            if(!generated.ok())throw std::runtime_error(generated.message);
            auto output=std::move(generated.value);
            if(output.width!=p.width||output.height!=p.height||
               (output.channels!=3&&output.channels!=4)||output.data.size()!=size_t(p.width)*p.height*output.channels)
                throw std::runtime_error("Invalid native image output: "+backend.last_error());
            sight::sd::ExposureResult exposure_result;
            if(job.endless_mode){
                const bool new_anchor=!recursive||anchor_prompt!=p.prompt;
                exposure_result=exposure.apply(output.data,output.channels,new_anchor,job.exposure_strength);
                anchor_prompt=p.prompt;
            }
            if(job.runtime_lora_stack&&(frame<8||frame%60==0))
                blog(LOG_INFO,"[Sight] SIGHT_SD_RUNTIME_LORA frame=%llu count=%zu weight1=%.2f weight2=%.2f",
                     (unsigned long long)frame,p.loras->size(),job.lora_weight,job.lora_weight_2);
            if(!feedback.accept(output.data,output.width,output.height,output.channels))
                throw std::runtime_error("Invalid native image output: "+backend.last_error());
            // The init already contains the commanded camera transform.
            // Estimate only the remaining scene motion, once per keyframe.
            sight::sd::PreviewFlowResult flow;
            if(recursive&&d->preview_ms&&d->preview_flow)
                flow=preview_flow_estimator.estimate(init,feedback.rgba(),p.width,p.height);

            {
                std::lock_guard lock(d->param_mutex);
                if(stale(id))continue;
                {
                    std::lock_guard publish(d->curr_mutex);
                    d->texture_data=feedback.rgba();d->texture_width=p.width;d->texture_height=p.height;
                    d->pending_key={id,frame,uint32_t(p.width),uint32_t(p.height),os_gettime_ns(),recursive,animation.transform};
                    d->pending_flow=std::move(flow);
                    d->new_texture_ready=true;
                }
                ++d->published;if(recursive)++d->feedback_frames;if(!guide.empty())++d->guided_frames;
                if(exposure_result.applied)++d->exposure_frames;
                // Export the last completed frame before reporting completion.
                if(!job.endless_mode)d->trigger_generation=false;
            }
            if(exposure_result.applied&&(frame<3||frame%60==0))
                blog(LOG_INFO,"[Sight] SIGHT_SD_EXPOSURE_20261124_E61 frame=%llu before=%.3f after=%.3f",
                     (unsigned long long)frame,exposure_result.before_error,exposure_result.after_error);
            if(job.endless_mode&&(!job.motion_schedule.empty()||!job.prompt_schedule.empty())&&(frame<3||frame%60==0))
                blog(LOG_INFO,"[Sight] SIGHT_SD_SCHEDULE_20261124_K82 frame=%llu zoom=%.4f pan_x=%.3f denoise=%.3f prompt_changed=%d",
                     (unsigned long long)frame,animation.transform.zoom_factor,animation.transform.pan_x,
                     animation.denoise,int(p.prompt!=job.prompt));
            if(frame<3||frame%60==0)blog(LOG_INFO,"[Sight] SIGHT_SD_FEEDBACK_20261124_F13 frame=%llu feedback=%d guided=%d seed=%lld",
                (unsigned long long)frame,int(recursive),int(!guide.empty()),(long long)p.seed);
            if(job.endless_mode&&job.save_every_frame&&!job.output_dir.empty()){
                auto file=std::filesystem::path(job.output_dir)/("frame_"+std::to_string(base_seed)+"_"+std::to_string(id)+"_"+std::to_string(frame)+".ppm");
                if(std::filesystem::exists(file)||!save_ppm(file.string(),p.width,p.height,feedback.rgba().data()))
                    throw std::runtime_error("Frame export failed or filename already exists");
            }
            ++frame;
            {
                std::lock_guard lock(d->param_mutex);
                if(d->epoch==id){
                    if(!job.endless_mode)set_status(d,"Idle");
                    else if(d->trigger_generation&&d->worker_job.frame_limit>0&&frame>=uint64_t(d->worker_job.frame_limit)){
                        d->trigger_generation=false;set_status(d,"Sequence complete");
                    }
                }
            }
        }catch(const std::exception&e){
            backend.set_progress_callback({});
            release();feedback.reset();
            std::lock_guard lock(d->param_mutex);
            if(d->epoch==id){d->trigger_generation=false;set_status(d,e.what());blog(LOG_WARNING,"[Sight/Generator] %s",e.what());}
        }
    }
    release();
}

// -------------------------------------------------------------------------------------------------
// OBS CALLBACKS
// -------------------------------------------------------------------------------------------------

static const char *get_name(void *unused) { return "lll.sight Generator"; }

static void *create(obs_data_t *settings, obs_source_t *context) {
    image_gen_data *data = new image_gen_data();
    data->context = context;
    
    update(data,settings);
    obs_enter_graphics();
    if(char*path=obs_module_file("sight-generator-preview.effect")){
        char*errors=nullptr;
        data->preview_effect=gs_effect_create_from_file(path,&errors);
        if(errors){blog(LOG_WARNING,"[Sight/Generator] Preview effect: %s",errors);bfree(errors);}
        bfree(path);
    }
    obs_leave_graphics();
    data->worker_thread = std::thread(worker_func, data);
    
    // Hotkey
    auto hotkey_cb = [](void *data, obs_hotkey_id id, obs_hotkey_t *hotkey, bool pressed) {
        if (pressed) {
            auto *d = (image_gen_data*)data;
            command(d,true);
        }
    };
    data->hotkey_gen = obs_hotkey_register_source(context, "ai_image_gen.trigger", "Generate AI Image", hotkey_cb, data);
    
    auto*proc=obs_source_get_proc_handler(context);
    proc_handler_add(proc,"void sight_generator_start_v1()",[](void*ctx,calldata_t*){command(static_cast<image_gen_data*>(ctx),true);},data);
    proc_handler_add(proc,"void sight_generator_stop_v1()",[](void*ctx,calldata_t*){command(static_cast<image_gen_data*>(ctx),false);},data);
    proc_handler_add(proc,"void sight_generator_stats_v1(out int frames,out int feedback,out int guided,out bool running,out bool loaded,out string status)",[](void*ctx,calldata_t*args){
        auto*d=static_cast<image_gen_data*>(ctx);
        std::lock_guard state(d->param_mutex);
        calldata_set_int(args,"frames",d->published);calldata_set_int(args,"feedback",d->feedback_frames);
        calldata_set_int(args,"guided",d->guided_frames);calldata_set_bool(args,"running",d->trigger_generation);
        calldata_set_bool(args,"loaded",d->context_loaded);
        std::lock_guard lock(d->status_mutex);calldata_set_string(args,"status",d->status_buffer.c_str());
    },data);
    proc_handler_add(proc,"void sight_generator_exposure_stats_v1(out int frames)",[](void*ctx,calldata_t*args){
        auto*d=static_cast<image_gen_data*>(ctx);
        calldata_set_int(args,"frames",d->exposure_frames.load());
    },data);
    proc_handler_add(proc,"void sight_generator_preview_stats_v1(out int draws,out float phase,out bool available)",[](void*ctx,calldata_t*args){
        auto*d=static_cast<image_gen_data*>(ctx);
        calldata_set_int(args,"draws",d->preview_draws.load());
        calldata_set_float(args,"phase",d->preview_progress.load());
        calldata_set_bool(args,"available",d->preview_effect!=nullptr);
    },data);
    proc_handler_add(proc,"void sight_generator_step_preview_stats_v1(out int draws,out bool active)",[](void*ctx,calldata_t*args){
        auto*d=static_cast<image_gen_data*>(ctx);
        calldata_set_int(args,"draws",d->step_draws.load());
        calldata_set_bool(args,"active",d->step_active_request.load()!=0);
    },data);
    proc_handler_add(proc,"void sight_generator_preview_flow_stats_v1(out int draws,out float coverage)",[](void*ctx,calldata_t*args){
        auto*d=static_cast<image_gen_data*>(ctx);
        calldata_set_int(args,"draws",d->flow_draws.load());
        calldata_set_float(args,"coverage",d->drawn_flow_coverage.load());
    },data);
    return data;
}

static void destroy(void *data) {
    image_gen_data *d = (image_gen_data*)data;
    command(d,false);
    d->stop_thread = true;
    obs_hotkey_unregister(d->hotkey_gen);
    if (d->worker_thread.joinable()) d->worker_thread.join();
    // The native context belongs to the finished worker and has been freed.
    obs_enter_graphics();
    if (d->texture) gs_texture_destroy(d->texture);
    if(d->previous_texture)gs_texture_destroy(d->previous_texture);
    if(d->step_texture)gs_texture_destroy(d->step_texture);
    if(d->preview_effect)gs_effect_destroy(d->preview_effect);
    if(d->preview_flow_texture)gs_texture_destroy(d->preview_flow_texture);
    obs_leave_graphics();
    delete d;
}

#ifdef __linux__
static void gguf_defaults(obs_data_t* s){
    auto aligned=[&](const char* key){
        const auto v=obs_data_get_int(s,key);
        return v>=128&&v<=512&&v%64==0?v:512;
    };
    obs_data_set_default_int(s,"gguf_width",aligned(S_WIDTH));
    obs_data_set_default_int(s,"gguf_height",aligned(S_HEIGHT));
    const auto steps=obs_data_get_int(s,S_STEPS);
    obs_data_set_default_int(s,"gguf_steps",steps>=2&&steps<=8?steps:4);
    const auto cfg=obs_data_get_double(s,S_CFG_SCALE);
    obs_data_set_default_double(s,"gguf_cfg",std::isfinite(cfg)&&cfg>=1&&cfg<=3?cfg:1.2);
    const auto denoise=obs_data_get_double(s,S_STRENGTH);
    obs_data_set_default_double(s,"gguf_strength",std::isfinite(denoise)&&denoise>0&&denoise<=1?denoise:.7);
    const auto budget=obs_data_get_int(s,"vram_limit_mb");
    obs_data_set_default_int(s,"gguf_budget",budget==2048||budget==3072||budget==4096?budget:0);
}
#endif
static void update(void *data, obs_data_t *settings) {
    auto* d=static_cast<image_gen_data*>(data);
    std::lock_guard lock(d->param_mutex);
    const auto previous=d->worker_job;
    std::string model_path = obs_data_get_string(settings, S_MODEL_PATH);
    std::string init_image_path = obs_data_get_string(settings, S_INIT_IMAGE);
    std::string output_dir = obs_data_get_string(settings, S_OUTPUT_DIR);
    
    // These are explicit local file-picker paths. Absolute paths must remain
    // valid; the former blanket rejection made normal OBS file selections
    // unusable. Model loaders report missing or incompatible files.
    d->model_path = model_path;
    d->diffusion_model_path = obs_data_get_string(settings, S_DIFFUSION_PATH);
    d->high_noise_diffusion_model_path = obs_data_get_string(settings, S_HIGH_NOISE_PATH);
    d->taesd_path = obs_data_get_string(settings, S_TAESD_PATH);
    d->vae_path = obs_data_get_string(settings, S_VAE_PATH);
    d->clip_l_path = obs_data_get_string(settings, S_CLIP_L_PATH);
    d->clip_g_path = obs_data_get_string(settings, S_CLIP_G_PATH);
    d->t5xxl_path = obs_data_get_string(settings, S_T5_PATH);
    d->llm_path = obs_data_get_string(settings, S_LLM_PATH);
    d->lora_path = obs_data_get_string(settings, S_LORA_PATH);
    d->sampler_name = obs_data_get_string(settings, S_SAMPLER_NAME);
    d->scheduler_name = obs_data_get_string(settings, S_SCHEDULER_NAME);
    d->cache_mode = obs_data_get_string(settings, S_CACHE_MODE);
    d->distilled_guidance = (float)obs_data_get_double(settings, S_DISTILLED_GUIDANCE);
    d->prompt = obs_data_get_string(settings, S_PROMPT);
    d->negative_prompt = obs_data_get_string(settings, S_NEGATIVE_PROMPT);
    d->init_image_path = init_image_path;
    d->steps = obs_data_get_int(settings, S_STEPS);
    d->cfg_scale = (float)obs_data_get_double(settings, S_CFG_SCALE);
    d->seed = obs_data_get_int(settings, S_SEED);
    auto dimension=[&](const char*key){return int(std::clamp<int64_t>(obs_data_get_int(settings,key),128,1024)/64*64);};
    d->width=dimension(S_WIDTH);d->height=dimension(S_HEIGHT);
    
    // Endless properties
    d->endless_mode = obs_data_get_bool(settings, S_ENDLESS_MODE);
    d->zoom_factor = (float)obs_data_get_double(settings, S_ZOOM);
    d->pan_x = (float)obs_data_get_double(settings, S_PAN_X);
    d->pan_y = (float)obs_data_get_double(settings, S_PAN_Y);
    d->save_every_frame = obs_data_get_bool(settings, S_SAVE_EVERY);
    d->output_dir = output_dir;
    d->strength = (float)obs_data_get_double(settings, S_STRENGTH);

    // Update worker job
    d->worker_job.model_path = d->model_path;
    d->worker_job.diffusion_model_path = d->diffusion_model_path;
    d->worker_job.high_noise_diffusion_model_path = d->high_noise_diffusion_model_path;
    d->worker_job.vae_path = d->vae_path;
    d->worker_job.taesd_path = d->taesd_path;
    d->worker_job.cache_mode = d->cache_mode;
    d->worker_job.clip_l_path = d->clip_l_path;
    d->worker_job.clip_g_path = d->clip_g_path;
    d->worker_job.t5xxl_path = d->t5xxl_path;
    d->worker_job.llm_path = d->llm_path;
    d->worker_job.lora_path = d->lora_path;
    d->worker_job.runtime_lora_stack=obs_data_get_bool(settings,"runtime_lora_stack");
    d->worker_job.lora_path_2=obs_data_get_string(settings,"lora_path_2");
    d->worker_job.lora_weight=float(obs_data_get_double(settings,"lora_weight"));
    d->worker_job.lora_weight_2=float(obs_data_get_double(settings,"lora_weight_2"));
    d->worker_job.sampler_name = d->sampler_name;
    d->worker_job.scheduler_name = d->scheduler_name;
    d->worker_job.distilled_guidance = d->distilled_guidance;
    d->worker_job.prompt = d->prompt;
    d->worker_job.negative_prompt = d->negative_prompt;
    d->worker_job.init_image_path = d->init_image_path;
    d->worker_job.steps = d->steps;
    d->worker_job.cfg_scale = d->cfg_scale;
    d->worker_job.seed = d->seed;
    d->worker_job.width = d->width;
    d->worker_job.height = d->height;

    d->worker_job.endless_mode = d->endless_mode;
    d->worker_job.transform.zoom_factor = d->zoom_factor;
    d->worker_job.transform.pan_x = d->pan_x;
    d->worker_job.transform.pan_y = d->pan_y;
    d->worker_job.save_every_frame = d->save_every_frame;
    d->worker_job.output_dir = d->output_dir;
    d->worker_job.strength = d->strength;
    auto&j=d->worker_job;
    j.device=obs_data_get_string(settings,"device");
    j.runtime=obs_data_get_string(settings,"diffusion_runtime");if(j.runtime.empty())j.runtime="pinned";
    j.vram_limit_mb=size_t(std::clamp<int64_t>(obs_data_get_int(settings,"vram_limit_mb"),0,32768));
    j.controlnet=obs_data_get_string(settings,"controlnet_path");
    j.guide=obs_data_get_string(settings,"feedback_guide");
    j.depth_model=obs_data_get_string(settings,"guide_depth_model");
    j.motion_schedule=obs_data_get_string(settings,"motion_schedule");
    j.prompt_schedule=obs_data_get_string(settings,"prompt_schedule");
    d->step_preview_interval=int(std::clamp<int64_t>(obs_data_get_int(settings,"step_preview_interval"),0,50));
    d->preview_ms=unsigned(std::clamp<int64_t>(obs_data_get_int(settings,"preview_ms"),0,2000));
#ifdef SIGHT_HAVE_DENSE_FLOW
    d->preview_flow=obs_data_get_bool(settings,"preview_flow");
#endif
    j.control_strength=float(obs_data_get_double(settings,"control_strength"));
    j.edge_guide.mix=float(obs_data_get_double(settings,"edge_mix"));
    j.edge_guide.high=float(obs_data_get_double(settings,"edge_high"));
    j.edge_guide.low=float(obs_data_get_double(settings,"edge_low"));
    j.edge_guide.radius=int(std::clamp<int64_t>(obs_data_get_int(settings,"edge_radius"),0,16));
    j.continuous=obs_data_get_bool(settings,"continuous_denoise");
    j.seed_stride=int(std::clamp<int64_t>(obs_data_get_int(settings,"seed_stride"),0,1000));
    j.refresh_interval=int(std::clamp<int64_t>(obs_data_get_int(settings,"refresh_interval"),0,10000));
    j.frame_limit=int(std::clamp<int64_t>(obs_data_get_int(settings,"frame_limit"),0,1000000));
    const auto exposure_value=obs_data_get_double(settings,"exposure_strength");
    j.exposure_strength=std::isfinite(exposure_value)?float(std::clamp(exposure_value,0.,1.)):0.f;
    j.transform.rotation_deg=float(obs_data_get_double(settings,"rotation_deg"));
#ifdef __linux__
    if(gguf_runtime(j.runtime)){
        gguf_defaults(settings);
        j.width=d->width=int(std::clamp<int64_t>(obs_data_get_int(settings,"gguf_width"),128,512)/64*64);
        j.height=d->height=int(std::clamp<int64_t>(obs_data_get_int(settings,"gguf_height"),128,512)/64*64);
        j.steps=int(std::clamp<int64_t>(obs_data_get_int(settings,"gguf_steps"),2,8));
        const auto cfg=obs_data_get_double(settings,"gguf_cfg");
        const auto strength=obs_data_get_double(settings,"gguf_strength");
        j.cfg_scale=std::isfinite(cfg)?float(std::clamp(cfg,1.,3.)):1.2f;
        j.strength=std::isfinite(strength)?float(std::clamp(strength,.01,1.)):.7f;
        const auto budget=obs_data_get_int(settings,"gguf_budget");
        j.vram_limit_mb=budget==2048||budget==3072||budget==4096?size_t(budget):0;
        j.device="CUDA0";
        // Native-only settings are kept in the source, not sent to the
        // one-shot runtime. Switching back restores them unchanged.
        j.endless_mode=j.continuous=j.save_every_frame=j.runtime_lora_stack=false;
        j.lora_path.clear();j.lora_path_2.clear();j.guide.clear();j.controlnet.clear();
        j.diffusion_model_path.clear();j.high_noise_diffusion_model_path.clear();j.vae_path.clear();
        j.clip_l_path.clear();j.clip_g_path.clear();j.t5xxl_path.clear();j.llm_path.clear();
        j.cache_mode.clear();j.distilled_guidance=-1.f;j.sampler_name="lcm";j.scheduler_name="lcm";
        d->step_preview_interval=0;d->preview_ms=0;
    }
#endif
    // Prompt/denoise/motion edits apply on the next frame. A new geometry,
    // seed, model or mode invalidates in-flight feedback instead of mixing runs.
    if(d->trigger_generation&&(gguf_runtime(previous.runtime)||gguf_runtime(j.runtime))&&
       !previous.same_gguf_job(j)){
        ++d->epoch;d->trigger_generation=false;
        set_status(d,"Settings changed — start to generate");
    }
    if(d->trigger_generation&&(previous.width!=j.width||previous.height!=j.height||
       previous.seed!=j.seed||previous.init_image_path!=j.init_image_path||
       previous.endless_mode!=j.endless_mode||previous.device!=j.device||previous.vram_limit_mb!=j.vram_limit_mb||
       previous.model_path!=j.model_path||previous.diffusion_model_path!=j.diffusion_model_path||
       previous.high_noise_diffusion_model_path!=j.high_noise_diffusion_model_path||
       previous.vae_path!=j.vae_path||previous.taesd_path!=j.taesd_path||
       previous.clip_l_path!=j.clip_l_path||previous.clip_g_path!=j.clip_g_path||
       previous.t5xxl_path!=j.t5xxl_path||previous.llm_path!=j.llm_path||previous.runtime_lora_stack!=j.runtime_lora_stack||
       (!j.runtime_lora_stack&&previous.lora_path!=j.lora_path)||
       previous.controlnet!=j.controlnet||previous.guide!=j.guide||previous.depth_model!=j.depth_model)){
        ++d->epoch;d->published=0;d->feedback_frames=0;d->guided_frames=0;d->exposure_frames=0;
    }
}

#ifdef __linux__
static bool runtime_visibility(obs_properties_t* p,obs_property_t*,obs_data_t* s){
    const bool gguf=gguf_runtime(obs_data_get_string(s,"diffusion_runtime"));
    if(gguf)gguf_defaults(s);
    for(const char* key:{"gguf_width","gguf_height","gguf_steps","gguf_cfg","gguf_strength","gguf_budget","gguf_info"})
        if(auto* prop=obs_properties_get(p,key))obs_property_set_visible(prop,gguf);
    for(const char* key:{S_WIDTH,S_HEIGHT,S_STEPS,S_CFG_SCALE,S_DISTILLED_GUIDANCE,S_SAMPLER_NAME,S_SCHEDULER_NAME,
                        S_CACHE_MODE,S_STRENGTH,"device","split_model_group","endless_group","step_preview_interval"})
        if(auto* prop=obs_properties_get(p,key))obs_property_set_visible(prop,!gguf);
#ifdef SIGHT_SD_GENERATOR_CUDA_GUARD
    if(auto* budget=obs_properties_get(p,"vram_limit_mb"))obs_property_set_visible(budget,!gguf);
#endif
    if(auto* prop=obs_properties_get(p,"gguf_info")){
        const char* message=!*obs_data_get_string(s,S_MODEL_PATH)?"Choose a local SD1 LCM checkpoint first.":
            !*obs_data_get_string(s,S_TAESD_PATH)?"Choose the matching TAESD model before starting.":
            gguf&&!gguf_worker_available()?"The local GGUF worker is not installed or configured.":
            "One-shot SD1 LCM on CUDA0. Native-only controls are saved but not used in this mode.";
        obs_property_set_description(prop,message);
    }
    return true;
}
#endif
static bool generate_clicked(obs_properties_t *props, obs_property_t *p, void *data) {
    image_gen_data *d = (image_gen_data*)data;
    command(d,true);
#ifdef __linux__
    std::lock_guard lock(d->param_mutex);
    if(!d->trigger_generation&&gguf_runtime(d->worker_job.runtime))
        if(auto* info=obs_properties_get(props,"gguf_info")){
            if(const auto* error=gguf_preflight(d->worker_job))obs_property_set_description(info,error);
            return true;
        }
#endif
    return false;
}

static bool stop_clicked(obs_properties_t*,obs_property_t*,void*data){
    command(static_cast<image_gen_data*>(data),false);return false;
}
static obs_properties_t *get_properties(void *data) {
    obs_properties_t *props = obs_properties_create();
    
    obs_properties_add_path(props, S_MODEL_PATH, "Checkpoint / GGUF (or use split components below)", OBS_PATH_FILE, "*.safetensors *.gguf *.ckpt", sight_preferences::directory().c_str());
    // Split model components are required by some newer image families.
    obs_properties_t* components = obs_properties_create();
    obs_properties_add_path(components, S_DIFFUSION_PATH, "Diffusion model (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_HIGH_NOISE_PATH, "High-noise diffusion model (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    [[maybe_unused]] auto* tae=obs_properties_add_path(props, S_TAESD_PATH, "TAESD decoder (required for local GGUF)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
#ifdef __linux__
    obs_property_set_modified_callback(tae,runtime_visibility);
#endif
    obs_properties_add_path(components, S_VAE_PATH, "VAE (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_CLIP_L_PATH, "CLIP-L (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_CLIP_G_PATH, "CLIP-G (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_T5_PATH, "T5-XXL (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_LLM_PATH, "Text encoder / LLM (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    obs_properties_add_path(components, S_LORA_PATH, "LoRA 1 (optional)", OBS_PATH_FILE, "*.safetensors *.gguf", sight_preferences::directory().c_str());
    auto*stack=obs_properties_add_bool(components,"runtime_lora_stack","Live LoRA mixing (SD 1.x)");
    obs_property_set_long_description(stack,"Enable two weighted adapters without rebuilding the diffusion context. Edits apply on the next generated frame in Endless Mode. Off preserves the original single-adapter behavior.");
    obs_properties_add_float_slider(components,"lora_weight","LoRA 1 weight",-2.,2.,.05);
    obs_properties_add_path(components,"lora_path_2","LoRA 2 (optional)",OBS_PATH_FILE,"*.safetensors *.gguf",sight_preferences::directory().c_str());
    obs_properties_add_float_slider(components,"lora_weight_2","LoRA 2 weight",-2.,2.,.05);
    obs_properties_add_group(props, "split_model_group", "Advanced model components", OBS_GROUP_NORMAL, components);
#ifdef __linux__
    auto*runtime=obs_properties_add_list(props,"diffusion_runtime","Image inference runtime",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(runtime,"Native Sight (default)","pinned");
    obs_property_list_add_string(runtime,"Local GGUF — resident (SD1 one-shot)","gguf-resident");
    obs_property_list_add_string(runtime,"Local GGUF — offload (SD1 one-shot)","gguf-offload");
    obs_property_list_add_string(runtime,"Local GGUF — stream (SD1 one-shot)","gguf-stream");
    if(!gguf_worker_available())
        for(size_t index=1;index<obs_property_list_item_count(runtime);++index)
            obs_property_list_item_disable(runtime,index,true);
    obs_property_set_long_description(runtime,"Sight supplies native inference. GGUF choices are available only when the packaged worker is present. Requires SD1 LCM + TAESD, CUDA0, 128–512 aligned dimensions, 2–8 steps, CFG 1–3, plain prompts and no recursive feedback, split components, LoRA, guides, caching or step previews. Budget 0 selects 2048 MiB; otherwise 2048/3072/4096 MiB. Never silently falls back.");
    obs_property_set_modified_callback(runtime,runtime_visibility);
    obs_property_set_modified_callback(obs_properties_get(props,S_MODEL_PATH),runtime_visibility);
    obs_properties_add_int(props,"gguf_width","GGUF width",128,512,64);
    obs_properties_add_int(props,"gguf_height","GGUF height",128,512,64);
    obs_properties_add_int(props,"gguf_steps","LCM steps",2,8,1);
    obs_properties_add_float_slider(props,"gguf_cfg","LCM guidance",1.,3.,.1);
    obs_properties_add_float_slider(props,"gguf_strength","Init image denoise",.01,1.,.01);
    auto* gguf_budget=obs_properties_add_list(props,"gguf_budget","GGUF memory budget",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(gguf_budget,"Automatic (2048 MiB)",0);
    for(int mb:{2048,3072,4096})obs_property_list_add_int(gguf_budget,(std::to_string(mb)+" MiB").c_str(),mb);
    obs_properties_add_text(props,"gguf_info","",OBS_TEXT_INFO);

#endif
    auto*device=obs_properties_add_list(props,"device","Inference device",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
#ifdef SIGHT_SD_GENERATOR_CUDA_GUARD
    obs_property_list_add_string(device,"NVIDIA CUDA 0","CUDA0");
#endif
    obs_property_list_add_string(device,"CPU","cpu");
    auto*budget=obs_properties_add_int(props,"vram_limit_mb","GPU memory budget (MiB, 0 = automatic)",0,32768,256);
#ifndef SIGHT_SD_GENERATOR_CUDA_GUARD
    obs_property_set_visible(budget,false);
#endif
    obs_property_set_long_description(budget,"Managed diffusion weights and graph buffers budget, not a hard limit on total process VRAM. GPU only; changing it reloads the model.");
    sight::generative::add_presets(props,"look_preset","Apply appearance preset",sight::generative::looks,sight::generative::apply_look,"Replace only the editable positive prompt with an appearance example. Your model, seed, negative prompt and tuning stay unchanged. Results depend on the selected model.");
    obs_properties_add_text(props, S_PROMPT, "Prompt", OBS_TEXT_MULTILINE);
    obs_properties_add_text(props, S_NEGATIVE_PROMPT, "Negative Prompt", OBS_TEXT_DEFAULT);
    obs_properties_add_path(props, S_INIT_IMAGE, "Init Image (Optional)", OBS_PATH_FILE, "*.png *.jpg *.jpeg", NULL);
    
    auto*step_preview=obs_properties_add_int_slider(props,"step_preview_interval","Denoising preview interval (steps, 0 = off)",0,50,1);
    obs_property_set_long_description(step_preview,"SD 1.x only. Show decoded intermediate sampling images. Adds decoder work; final image and feedback use completed frames only. These previews are visible in the OBS source, including program output.");
    obs_properties_add_int(props, S_WIDTH, "Width", 128, 1024, 64);
    obs_properties_add_int(props, S_HEIGHT, "Height", 128, 1024, 64);
    obs_properties_add_int(props, S_STEPS, "Steps", 1, 50, 1);
    obs_properties_add_float_slider(props, S_CFG_SCALE, "CFG Scale", 0.0, 20.0, 0.5);
    obs_properties_add_float(props, S_DISTILLED_GUIDANCE, "Distilled guidance (-1 = model default)", -1.0, 30.0, 0.5);
    auto sampling_list=[&](const char* key,const char* label,const auto& names){
        auto* list=obs_properties_add_list(props,key,label,OBS_COMBO_TYPE_EDITABLE,OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(list,"","");
        for(const char* name:names)obs_property_list_add_string(list,name,name);
    };
    sampling_list(S_SAMPLER_NAME,"Sampler (empty = model default)",std::initializer_list<const char*>{
        "euler","euler_a","heun","dpm2","dpm++2s_a","dpm++2m","dpm++2mv2","ipndm","ipndm_v","lcm","ddim_trailing","tcd"});
    sampling_list(S_SCHEDULER_NAME,"Scheduler (empty = model default)",std::initializer_list<const char*>{
        "discrete","karras","exponential","ays","gits","sgm_uniform","simple","smoothstep","kl_optimal","lcm"});
    obs_property_t* cache = obs_properties_add_list(props, S_CACHE_MODE, "Generation cache", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(cache, "Model default", "");
    obs_property_list_add_string(cache, "Disabled", "disabled");
    obs_property_list_add_string(cache, "EasyCache", "easycache");
    obs_property_list_add_string(cache, "UCache", "ucache");
    obs_property_list_add_string(cache, "DBCache", "dbcache");
    obs_property_list_add_string(cache, "TaylorSeer", "taylorseer");
    obs_property_list_add_string(cache, "CacheDiT", "cache_dit");
    obs_property_list_add_string(cache, "Spectrum", "spectrum");
    obs_properties_add_int(props, S_SEED, "Seed (-1 = random)", -1, 2147483647, 1);
    
    // Endless Mode Group
    obs_properties_t *grp = obs_properties_create();
    obs_properties_add_group(props, "endless_group", "Recursive prompt video", OBS_GROUP_NORMAL, grp);

    sight::generative::add_presets(grp,"motion_preset","Apply motion preset",sight::generative::motions,sight::generative::apply_motion,"Set camera zoom, pan, rotation and denoise per generated frame. Does not enable feedback, start generation, alter schedules, change frame limit or save files. Keyframes may override these values.");
    obs_properties_add_bool(grp, S_ENDLESS_MODE, "Enable recursive feedback");
    obs_properties_add_float_slider(grp, S_ZOOM, "Zoom per generated frame (1.0 = none)", 0.9, 1.1, 0.001);
    obs_properties_add_float(grp, S_PAN_X, "Pan X per generated frame (pixels)", -100.0, 100.0, 0.1);
    obs_properties_add_float(grp, S_PAN_Y, "Pan Y per generated frame (pixels)", -100.0, 100.0, 0.1);

    obs_properties_add_float_slider(grp, S_STRENGTH, "Denoising Strength (0.1=Little Change, 0.9=Big Change)", 0.0, 1.0, 0.05);

    obs_properties_add_float_slider(grp,"rotation_deg","Rotation per generated frame (degrees)",-15.,15.,.1);
    obs_properties_add_int(grp,"seed_stride","Seed increment per frame (0 = fixed)",0,1000,1);
    obs_properties_add_int(grp,"refresh_interval","Prompt-only refresh every N frames (0 = off)",0,10000,1);
    obs_properties_add_int(grp,"frame_limit","Frame limit (0 = unlimited)",0,1000000,1);
    auto*exposure=obs_properties_add_float_slider(grp,"exposure_strength","Feedback exposure anchoring",0.,1.,.05);
    obs_property_set_long_description(exposure,"Limit cumulative brightness drift toward the first image of the current prompt segment. Bounded common RGB offset; refresh or prompt change establishes a new reference.");
    obs_properties_add_bool(grp,"continuous_denoise","Continuous noise level (SD 1.x / LCM)");
    auto*preview=obs_properties_add_int_slider(grp,"preview_ms","Camera-aware preview smoothing (ms)",0,2000,50);
    obs_property_set_long_description(preview,"Display-only motion-aligned interpolation between completed consecutive frames. Duration is capped by the generation interval. Zero disables smoothing; refreshes and restarts are cuts.");
#ifdef SIGHT_HAVE_DENSE_FLOW
    auto*flow=obs_properties_add_bool(grp,"preview_flow","Compensate object motion in preview");
    obs_property_set_long_description(flow,"Estimate residual motion on a bounded CPU proxy once per generated frame. Unreliable regions fall back to camera-aware interpolation. Requires nonzero smoothing.");
#endif
    auto*schedule=obs_properties_create();
    obs_properties_add_group(grp,"animation_schedule","Animation keyframes",OBS_GROUP_NORMAL,schedule);
    obs_properties_add_text(schedule,"motion_schedule","Motion and denoise keyframes",OBS_TEXT_MULTILINE);
    obs_properties_add_text(schedule,"prompt_schedule","Prompt keyframes",OBS_TEXT_MULTILINE);
    obs_properties_add_text(schedule,"schedule_help","One keyframe per line, e.g. 0: zoom=1.005, pan_x=1, denoise=.25\n120: zoom=1.02, pan_x=-1, denoise=.35\nFields: zoom, pan_x, pan_y, rotation, denoise, control. Numeric tracks interpolate; prompts switch at their frame. Frame 0 is the first image.",OBS_TEXT_INFO);
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
    auto*guide=obs_properties_add_list(grp,"feedback_guide","Feedback conditioning",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(guide,"Off","off");
    obs_property_list_add_string(guide,"Canny edges","canny");
    obs_property_list_add_string(guide,"Edge mix (thin / thick)","edge_mix");
    obs_property_list_add_string(guide,"Tile / RGB","tile");
    obs_property_list_add_string(guide,"Depth Anything V2","depth");
    obs_properties_add_path(grp,"controlnet_path","Matching ControlNet weights",OBS_PATH_FILE,"*.safetensors *.gguf",sight_preferences::directory().c_str());
    obs_properties_add_path(grp,"guide_depth_model","Depth model (ONNX)",OBS_PATH_FILE,"*.onnx",sight_preferences::directory().c_str());
    obs_properties_add_float_slider(grp,"control_strength","ControlNet strength",0.,1.,.05);
    auto*edge_settings=obs_properties_create();
    obs_properties_add_group(grp,"edge_mix_settings","Edge mix settings",OBS_GROUP_NORMAL,edge_settings);
    obs_properties_add_float_slider(edge_settings,"edge_mix","Thick edge contribution",0.,1.,.05);
    obs_properties_add_float_slider(edge_settings,"edge_high","Strong edge threshold",1.,1443.,1.);
    obs_properties_add_float_slider(edge_settings,"edge_low","Weak edge threshold",1.,1443.,1.);
    obs_properties_add_int_slider(edge_settings,"edge_radius","Thick edge radius (px)",0,16,1);
    obs_properties_add_text(grp,"guide_help","Match Canny, tile or relative depth guidance to the corresponding SD1.x ControlNet model. Edge mix blends thin and thick maps for one Canny ControlNet, not multiple models. Guidance uses the transformed feedback image; depth runs on CPU. No guide on a prompt-only refresh.",OBS_TEXT_INFO);
#endif
    obs_properties_add_bool(grp, S_SAVE_EVERY, "Save Every Frame");
    obs_properties_add_path(grp, S_OUTPUT_DIR, "Output Directory", OBS_PATH_DIRECTORY, NULL, NULL);

    obs_properties_add_button(props, S_BUTTON_GENERATE, "Start / Restart", generate_clicked);
    obs_properties_add_button(props,"stop_generation","Stop",stop_clicked);
    
    using sight::generative::tip;
    tip(props,S_MODEL_PATH,"Choose a compatible local model. Split-component models need their matching weights below; no automatic download.");
    tip(props,S_PROMPT,"Describe the desired image. In recursive feedback, prompt edits affect later generated frames.");
    tip(props,S_NEGATIVE_PROMPT,"Describe unwanted content; effectiveness depends on model and guidance.");
    tip(props,S_INIT_IMAGE,"Optional starting image for image-to-image and recursive feedback.");
    tip(props,S_WIDTH,"Generated image width in pixels. Higher resolution costs more memory and inference time.");
    tip(props,S_HEIGHT,"Generated image height in pixels. Higher resolution costs more memory and inference time.");
    tip(props,S_STEPS,"Denoising iterations; LCM models typically use fewer steps than conventional diffusion. Higher values cost more compute.");
    tip(props,S_CFG_SCALE,"Classifier-free guidance strength. Higher values may increase prompt influence and compute; use model-appropriate values.");
    tip(props,S_DISTILLED_GUIDANCE,"Separate guidance input for supported distilled models. -1 uses the model default.");
    tip(props,S_SAMPLER_NAME,"Sampler name recognized by the native runtime. Empty keeps the model default.");
    tip(props,S_SCHEDULER_NAME,"Noise schedule recognized by the native runtime. Empty keeps the model default.");
    tip(props,S_SEED,"Fixed seed for reproducibility; -1 selects a random seed.");
    tip(grp,S_ENDLESS_MODE,"Feed each completed generated frame into the next generation. Start / Restart is explicit.");
    tip(grp,S_ZOOM,"Scale the previous frame before generating the next. 1.0 is unchanged; above 1 pushes in, below 1 pulls out.");
    tip(grp,S_PAN_X,"Horizontal translation in pixels per generated frame, not per OBS video frame.");
    tip(grp,S_PAN_Y,"Vertical translation in pixels per generated frame, not per OBS video frame.");
    tip(grp,S_STRENGTH,"Amount of image-to-image change. Low values preserve the previous frame; high values allow larger changes.");
    tip(grp,"rotation_deg","Rotate the previous image by this many degrees per generated frame.");
    tip(grp,"seed_stride","Increment the sampling seed after each generated frame. Zero keeps it fixed.");
    tip(grp,"refresh_interval","Generate a fresh prompt-only anchor every N generated frames. Zero disables this.");
    tip(grp,"frame_limit","Stop after this many completed generated frames. Zero allows an unbounded run.");
    tip(grp,S_SAVE_EVERY,"Explicitly save each completed frame to the selected output directory. Long runs may use substantial disk space.");
    tip(grp,S_OUTPUT_DIR,"Destination for optional frame saving. Presets do not change this path or enable saving.");
#ifdef __linux__
    obs_data_t* settings=data?obs_source_get_settings(static_cast<image_gen_data*>(data)->context):obs_data_create();
    if(settings){runtime_visibility(props,nullptr,settings);obs_data_release(settings);}
#endif
    return props;
}

static void get_defaults(obs_data_t* settings) {
    obs_data_set_default_string(settings,"diffusion_runtime","pinned");
    obs_data_set_default_bool(settings,"runtime_lora_stack",false);
    obs_data_set_default_double(settings,"lora_weight",1.);
    obs_data_set_default_double(settings,"lora_weight_2",1.);
    obs_data_set_default_int(settings, S_WIDTH, 512);
    obs_data_set_default_int(settings, S_HEIGHT, 512);
    obs_data_set_default_int(settings, S_STEPS, 20);
    obs_data_set_default_double(settings, S_CFG_SCALE, 7.0);
    obs_data_set_default_double(settings, S_DISTILLED_GUIDANCE, -1.0);
    obs_data_set_default_int(settings, S_SEED, -1);
    obs_data_set_default_double(settings, S_STRENGTH, 0.7);
    obs_data_set_default_double(settings, S_ZOOM, 1.0);
#ifdef SIGHT_SD_GENERATOR_CUDA_GUARD
    obs_data_set_default_string(settings,"device","CUDA0");
#else
    obs_data_set_default_string(settings,"device","cpu");
#endif
    obs_data_set_default_int(settings,"vram_limit_mb",0);
    obs_data_set_default_string(settings,"feedback_guide","off");
    obs_data_set_default_double(settings,"control_strength",.65);
    obs_data_set_default_double(settings,"edge_mix",.5);
    obs_data_set_default_double(settings,"edge_high",100.);
    obs_data_set_default_double(settings,"edge_low",50.);
    obs_data_set_default_int(settings,"edge_radius",2);
    obs_data_set_default_int(settings,"preview_ms",0);
    obs_data_set_default_int(settings,"step_preview_interval",0);
    obs_data_set_default_int(settings,"frame_limit",0);
    obs_data_set_default_double(settings,"exposure_strength",0.);
}

static uint32_t get_width(void *data) { return ((image_gen_data*)data)->width; }
static uint32_t get_height(void *data) { return ((image_gen_data*)data)->height; }

static void video_render(void *data, gs_effect_t *) {
    auto*d=static_cast<image_gen_data*>(data);
    const auto now=os_gettime_ns();
    const auto request=d->step_active_request.load();
    if(request&&d->step_preview_interval.load()&&d->trigger_generation.load()){
        std::unique_lock lock(d->step_mutex,std::try_to_lock);
        if(lock.owns_lock()&&d->step_pending_request==request&&d->step_pending_epoch==d->epoch.load()){
            if(d->step_texture&&(gs_texture_get_width(d->step_texture)!=d->step_width||gs_texture_get_height(d->step_texture)!=d->step_height)){
                gs_texture_destroy(d->step_texture);d->step_texture=nullptr;
            }
            if(!d->step_texture)d->step_texture=gs_texture_create(d->step_width,d->step_height,GS_RGBA,1,nullptr,GS_DYNAMIC);
            if(d->step_texture){
                gs_texture_set_image(d->step_texture,d->step_pixels.data(),d->step_width*4,false);
                d->step_uploaded_request=request;d->step_uploaded_epoch=d->step_pending_epoch;
                d->step_pending_request=0;
            }
        }
    }
    {
        std::unique_lock lock(d->curr_mutex,std::try_to_lock);
        if(lock.owns_lock()&&d->new_texture_ready){
            const auto key=d->pending_key;
            const bool pair=d->texture&&d->preview_effect&&d->preview_ms&&d->trigger_generation&&
                key.epoch==d->epoch&&sight::sd::can_interpolate(d->displayed_key,key);
            // Upload to the spare texture first so allocation failure never
            // discards the last successfully displayed image.
            if(d->previous_texture&&(gs_texture_get_width(d->previous_texture)!=key.width||
                                     gs_texture_get_height(d->previous_texture)!=key.height)){
                gs_texture_destroy(d->previous_texture);d->previous_texture=nullptr;
            }
            if(!d->previous_texture)
                d->previous_texture=gs_texture_create(key.width,key.height,GS_RGBA,1,nullptr,GS_DYNAMIC);
            if(d->previous_texture){
                gs_texture_set_image(d->previous_texture,d->texture_data.data(),key.width*4,false);
                std::swap(d->texture,d->previous_texture);
                d->blend_duration=pair?sight::sd::preview_duration_ns(d->displayed_key,key,d->preview_ms):0;
                d->displayed_flow_coverage=0;
                if(pair&&d->preview_flow&&d->pending_flow.coverage>0){
                    if(!d->preview_flow_texture)
                        d->preview_flow_texture=gs_texture_create(SIGHT_FLOW_WIDTH,SIGHT_FLOW_HEIGHT,GS_RGBA32F,1,nullptr,GS_DYNAMIC);
                    if(d->preview_flow_texture){
                        gs_texture_set_image(d->preview_flow_texture,
                            reinterpret_cast<const uint8_t*>(d->pending_flow.grid.data()),
                            SIGHT_FLOW_WIDTH*4*sizeof(float),false);
                        d->displayed_flow_coverage=d->pending_flow.coverage;
                    }
                }
                d->blend_started=now;d->displayed_key=key;d->new_texture_ready=false;
            }
        }
    }
    if(request&&d->step_active_request.load()==request&&d->step_preview_interval.load()&&d->trigger_generation.load()&&
       d->step_texture&&d->step_uploaded_request==request&&d->step_uploaded_epoch==d->epoch.load()){
        if(auto*active=gs_get_effect()){
            if(auto*image=gs_effect_get_param_by_name(active,"image")){
                gs_effect_set_texture(image,d->step_texture);
                gs_draw_sprite(d->step_texture,0,d->width,d->height);
                ++d->step_draws;
            }
        }else{
            auto*base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
            gs_effect_set_texture(gs_effect_get_param_by_name(base,"image"),d->step_texture);
            while(gs_effect_loop(base,"Draw"))gs_draw_sprite(d->step_texture,0,d->width,d->height);
            ++d->step_draws;
        }
        d->preview_progress=1;d->drawn_flow_coverage=0;return;
    }
    if(!d->texture)return;
    const bool smooth=d->preview_effect&&d->previous_texture&&d->preview_ms&&
        d->trigger_generation&&d->displayed_key.epoch==d->epoch;
    if(!smooth)d->blend_duration=0;
    const float phase=sight::sd::preview_phase(now-d->blend_started,d->blend_duration);
    d->preview_progress=phase;
    d->drawn_flow_coverage=0;
    // Respect a caller-owned effect rather than nesting effect loops.
    if(auto*active=gs_get_effect()){
        if(auto*image=gs_effect_get_param_by_name(active,"image")){
            gs_effect_set_texture(image,d->texture);
            gs_draw_sprite(d->texture,0,d->width,d->height);
        }
        d->preview_progress=1;return;
    }
    if(smooth&&phase<1){
        auto*fx=d->preview_effect;
        const auto map=sight::sd::preview_mapping(d->displayed_key.transform,phase);
        vec2 size;vec2_set(&size,float(d->displayed_key.width),float(d->displayed_key.height));
        vec4 a,b;vec4_set(&a,map.old_scale,map.old_angle,map.old_pan_x,map.old_pan_y);
        vec4_set(&b,map.new_scale,map.new_angle,map.new_pan_x,map.new_pan_y);
        gs_effect_set_texture(gs_effect_get_param_by_name(fx,"image"),d->texture);
        gs_effect_set_texture(gs_effect_get_param_by_name(fx,"previous_image"),d->previous_texture);
        gs_effect_set_vec2(gs_effect_get_param_by_name(fx,"image_size"),&size);
        gs_effect_set_vec4(gs_effect_get_param_by_name(fx,"old_transform"),&a);
        gs_effect_set_vec4(gs_effect_get_param_by_name(fx,"new_transform"),&b);
        gs_effect_set_float(gs_effect_get_param_by_name(fx,"phase"),phase);
        const bool use_flow=d->preview_flow&&d->preview_flow_texture&&d->displayed_flow_coverage>0;
        gs_effect_set_texture(gs_effect_get_param_by_name(fx,"residual_flow"),
            use_flow?d->preview_flow_texture:d->texture);
        gs_effect_set_float(gs_effect_get_param_by_name(fx,"flow_enabled"),use_flow?1.f:0.f);

        while(gs_effect_loop(fx,"Draw"))gs_draw_sprite(d->texture,0,d->width,d->height);
        if(use_flow){
            d->drawn_flow_coverage=d->displayed_flow_coverage;
            if(d->flow_draws.fetch_add(1)==0)
                blog(LOG_INFO,"[Sight] SIGHT_SD_PREVIEW_FLOW_20261124_B49 coverage=%.3f",d->displayed_flow_coverage);
        }
        if(d->preview_draws.fetch_add(1)==0)
            blog(LOG_INFO,"[Sight] SIGHT_SD_PREVIEW_20261124_M27 camera-aware draw");
    }else{
        auto*base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
        gs_effect_set_texture(gs_effect_get_param_by_name(base,"image"),d->texture);
        while(gs_effect_loop(base,"Draw"))gs_draw_sprite(d->texture,0,d->width,d->height);
    }
}

struct obs_source_info image_gen_source_info = {
    .id = "lll.sight.generator",
    .type = OBS_SOURCE_TYPE_INPUT,
    .output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name = get_name,
    .create = create,
    .destroy = destroy,
    .get_width = get_width,
    .get_height = get_height,
    .get_defaults = get_defaults,
    .get_properties = get_properties,
    .update = update,
    .video_render = video_render,
};
