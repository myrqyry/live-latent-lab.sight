#include "common/backend-status.hpp"
#include "common/model-diagnostics.hpp"
#include "common/preferences.hpp"
#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <util/platform.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <memory>
#include <utility>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/depth_backend.hpp"
#include "core/depth_temporal_policy.hpp"
#include "core/stage_ticket.hpp"
#include "core/analysis_capture.hpp"
#include "core/sight_depth_v1.h"
#include "core/depth_texture.hpp"
#include "core/capture-target.hpp"
#include "common/interop/revision_client.hpp"
#include "core/shared_gpu_map.hpp"
#include "core/sight_depth_gpu_v1.h"

// Depth Anything v2: genuine ONNX depth inference, with independent
// capture, CPU worker, and graphics texture ownership.
namespace {
std::atomic<uint64_t> depth_sequence{0};
constexpr const char *MODEL_PATH = "model_path";
constexpr const char *INFERENCE_EDGE = "inference_edge";
constexpr const char *INFERENCE_CADENCE = "inference_cadence";
constexpr const char *TEMPORAL_BLEND = "temporal_blend";
constexpr const char *REJECT_STALE_DEPTH = "reject_stale_depth";
constexpr const char *MAX_DEPTH_AGE_SECONDS = "max_depth_age_seconds";
constexpr const char *VIEW_MODE = "view_mode";
constexpr const char *FOG_AMOUNT = "fog_amount";
constexpr const char *FOCUS_DEPTH = "focus_depth";
constexpr const char *FOCUS_RANGE = "focus_range";
constexpr const char *FOCUS_RADIUS = "focus_radius";

uint32_t valid_edge(int64_t input)
{
    return input == 252 || input == 336 || input == 518
        ? static_cast<uint32_t>(input) : 252u;
}
unsigned valid_cadence(int64_t input)
{
    return input == 1 || input == 2 || input == 4 || input == 8
        ? static_cast<unsigned>(input) : 4u;
}
std::string applied_capture_limit(unsigned cadence)
{
    return cadence == 1 ? "Applied capture limit: every OBS frame."
                        : "Applied capture limit: every " + std::to_string(cadence) + " OBS frames.";
}
int valid_blend(int64_t input)
{
    return static_cast<int>(std::clamp<int64_t>(input, 0, 95));
}
unsigned valid_max_age_seconds(int64_t input)
{
    return input == 0 || input == 2 || input == 5 || input == 10 || input == 20
        ? static_cast<unsigned>(input) : 5u;
}

uint64_t monotonic_milliseconds()
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
std::pair<uint32_t, uint32_t> capture_dimensions(
    uint32_t width, uint32_t height, uint32_t max_edge)
{
    if (width == 0 || height == 0)
        return {0, 0};
    const uint32_t longest = std::max(width, height);
    auto aligned = [&](uint32_t axis) {
        // DPT patch embedding requires spatial input sizes divisible by 14.
        const uint32_t raw = static_cast<uint32_t>(
            (static_cast<uint64_t>(axis) * max_edge + longest / 2) / longest);
        return std::max(14u, ((raw + 7u) / 14u) * 14u);
    };
    return {aligned(width), aligned(height)};
}

struct DepthRevision {
    uint64_t binding=0;
    sight::interop::ContentRevision content{};
    sight::interop::CaptureSource source;
    bool matches(const DepthRevision& other)const{
        return binding&&binding==other.binding&&content.valid()&&content==other.content&&source&&source==other.source;
    }
};
struct DepthFilter : lll::SharedGpuMap {
    obs_source_t *context = nullptr;
    std::mutex input_mutex;
    std::condition_variable frame_cv;
    std::thread worker;
    std::atomic<bool> stopping{false};
    bool load_requested = false;
    bool frame_pending = false;
    std::string requested_path;
    std::string active_path;
    sight_backend::Status backend_status;
    std::atomic<uint64_t> model_generation{0};
    uint32_t frame_width = 0, frame_height = 0;
    uint32_t frame_source_width=0,frame_source_height=0;
    uint64_t frame_capture_ms=0,frame_video_frame=0;
    DepthRevision frame_revision,output_revision,upload_revision,texture_revision;
    DepthRevision shared_revision;
    uint64_t shared_video_frame=0;
    sight::interop::CaptureSource revision_source;
    std::vector<uint8_t> input_rgba,capture_scratch,upload_scratch;
    std::atomic<int64_t> captures{0},completed{0},growths{0},uploads{0},loads{0};
    uint64_t texture_generation=0;
    std::atomic<bool> model_ready{false};
    std::atomic<uint32_t> edge{252};
    std::atomic<unsigned> cadence{4};
    std::atomic<int> temporal_blend{65};
    std::atomic<bool> exact_static{false};
    std::atomic<uint64_t> exact_reuses{0};
    sight::interop::RevisionClient revision_client;
    uint64_t revision_binding=1;
    bool certified=false;
    std::atomic<bool> reject_stale_depth{false};
    // A disabled model should not leave a frozen map displayed indefinitely.
    std::atomic<unsigned> max_depth_age_seconds{5};
    std::atomic<uint64_t> last_successful_ms{0};
    // Graphics-thread state only, validated against the current source size.
    lll::DepthSourceGeometry source_geometry;
    sight::CaptureTarget capture_target;
    bool announced_expired_depth = false;
    std::atomic<int> view_mode{0};
    uint64_t analysis_policy=1; // input_mutex owned
    std::atomic<int> fog_amount{40};
    std::atomic<int> focus_depth{80},focus_range{15},focus_radius{12};
    // Graphics thread owns capture cadence; a worker can only request work.
    uint64_t render_number = 0;
    std::atomic<uint64_t> next_capture{0};
    // Exact-content reuse admits one serial inference. Ordinary depth
    // can replace a single pending frame while the worker is busy.
    std::atomic<bool> wants_frame{false};

    std::mutex output_mutex;
    std::vector<uint8_t> output_mask;
    uint32_t output_width = 0, output_height = 0;
    uint32_t output_source_width=0,output_source_height=0;
    uint64_t output_capture_ms=0,output_video_frame=0,output_sequence=0,output_generation=0;
    bool new_output = false;
    std::atomic<bool> reset_output_texture{false};
    bool announced_first_frame = false;

    // Graphics-thread resources; never touched by inference worker.
    gs_texrender_t *capture = nullptr;
    gs_stagesurf_t *stage = nullptr;
    lll::DepthTexture output_texture; // Exact one-channel visualization cache
    gs_texrender_t *full_resolution = nullptr;
    gs_effect_t *matte_effect = nullptr; // GPU depth visualization/fog
    uint32_t stage_width = 0, stage_height = 0;
    // All ticket fields and pixel staging are graphics-thread owned.
    sight::StageTicket stage_ticket;
    DepthRevision stage_revision;
    uint64_t stage_render_number=0;
    std::atomic<int64_t> staged_count{0},mapped_count{0},same_frame_maps{0};
    std::atomic<bool> stage_pending{false};
};
void discard_stage(DepthFilter* f){
    f->stage_ticket.clear();
    f->stage_revision={};
    f->stage_pending=false;
}

void resize_pixels(DepthFilter*f,std::vector<uint8_t>&v,size_t n){
    if(v.capacity()<n)++f->growths;
    v.resize(n);
}
bool try_submit(DepthFilter*f,uint64_t generation,uint32_t w,uint32_t h,uint32_t sw,uint32_t sh,uint64_t capture_ms,const DepthRevision& revision={},uint64_t video_frame=0){
    std::unique_lock lock(f->input_mutex,std::try_to_lock);
    if(!lock||!f->model_ready||f->load_requested||f->stopping||
        !lll::depth_can_queue(f->exact_static.load(),f->wants_frame.load(),f->frame_pending)||
        generation!=f->model_generation||f->capture_scratch.size()!=size_t(w)*h*4)return false;
    f->capture_scratch.swap(f->input_rgba);
    f->frame_width=w;f->frame_height=h;f->frame_source_width=sw;f->frame_source_height=sh;
    f->frame_capture_ms=capture_ms;f->frame_video_frame=video_frame;f->frame_revision=revision;f->frame_pending=true;++f->captures;
    f->next_capture=lll::next_depth_capture(f->stage_render_number,f->cadence.load());
    f->wants_frame=false;
    lock.unlock();f->frame_cv.notify_one();return true;
}
bool try_copy_depth(DepthFilter*f,uint32_t&w,uint32_t&h,uint64_t&generation){
    std::unique_lock lock(f->output_mutex,std::try_to_lock);
    if(!lock||!f->output_sequence||f->output_generation!=f->model_generation||
       (!f->new_output&&f->output_texture.get()&&f->texture_generation==f->output_generation)||
       f->output_mask.size()!=size_t(f->output_width)*f->output_height||f->output_mask.empty())return false;
    resize_pixels(f,f->upload_scratch,f->output_mask.size());
    std::memcpy(f->upload_scratch.data(),f->output_mask.data(),f->output_mask.size());
    w=f->output_width;h=f->output_height;generation=f->output_generation;f->upload_revision=f->output_revision;f->new_output=false;
    return true;
}
bool observe_geometry(DepthFilter*f,obs_source_t* target,uint32_t w,uint32_t h){
    if(!target||!w||!h)return false;
    // Only the graphics thread changes the binding. Readers inspect it
    // under output_mutex. The unchanged path never waits on worker locks.
    if(f->capture_target.matches(target)&&f->source_geometry.width==w&&f->source_geometry.height==h)return true;
    std::unique_lock input(f->input_mutex,std::try_to_lock);
    if(!input)return false;
    std::unique_lock output(f->output_mutex,std::try_to_lock);
    if(!output)return false;
    const bool had_target=f->capture_target.bound();
    if(!f->capture_target.bind(target))return false;
    f->source_geometry.observe(w,h);
    if(!had_target)return true;
    if(f->model_ready&&!f->load_requested){
        f->backend_status.health={};++f->model_generation;f->wants_frame=true;
    }
    f->frame_pending=false;f->input_rgba.clear();f->next_capture=0;f->last_successful_ms=0;
    f->output_sequence=0;f->shared_candidate=0;f->shared_prepared=0;f->output_mask.clear();f->new_output=false;
    f->reset_output_texture=true;f->announced_expired_depth=false;
    discard_stage(f);
    output.unlock();input.unlock();
    blog(LOG_INFO,"[Sight/Depth] Source geometry changed to %ux%u; depth invalidated",w,h);
    return true;
}
void worker_main(DepthFilter *f)
{
    lll::DepthBackend processor;
    std::vector<uint8_t> previous_depth;
    std::vector<uint8_t> previous_rgb;
    uint64_t previous_generation = 0;
    uint32_t previous_width = 0, previous_height = 0;
    using Clock = std::chrono::steady_clock;
    double accumulated_inference_ms = 0;
    uint32_t measured_frames = 0;
    bool announced_change_aware = false;
    std::vector<uint8_t> frame,rgb,mask;
    for (;;) {
        std::string model_path;
        uint32_t w = 0, h = 0,sw=0,sh=0;
        uint64_t capture_ms=0,video_frame=0;
        DepthRevision revision;
        uint64_t generation = 0;
        bool do_load = false;
        {
            std::unique_lock lock(f->input_mutex);
            f->frame_cv.wait(lock, [&] {
                return f->stopping || f->load_requested || f->frame_pending;
            });
            if (f->stopping)
                return;
            if (f->load_requested) {
                do_load = true;
                model_path = f->requested_path;
                generation = f->model_generation;
                f->load_requested = false;
                f->frame_pending = false;
            } else {
                generation = f->model_generation;
                w = f->frame_width;
                h = f->frame_height;
                sw=f->frame_source_width;sh=f->frame_source_height;capture_ms=f->frame_capture_ms;
                video_frame=f->frame_video_frame;revision=f->frame_revision;
                frame.swap(f->input_rgba);
                f->frame_pending = false;
                f->wants_frame=false;
            }
        }

        if (do_load) {
            const bool loaded = processor.load(model_path,[&]{return f->stopping.load();});
            if(loaded)++f->loads;
            previous_depth.clear();
            previous_rgb.clear();
            previous_generation = 0;
            previous_width = previous_height = 0;
            accumulated_inference_ms = 0;
            measured_frames = 0;
            announced_change_aware = false;
            {
                std::lock_guard lock(f->input_mutex);
                if(f->stopping)return;
                if (generation != f->model_generation)
                    continue;
                f->active_path = loaded ? model_path : std::string();
                f->backend_status.complete(model_path,loaded,processor.configured_provider(),processor.last_error());
                f->backend_status.detail = applied_capture_limit(f->cadence.load());
                f->model_ready = loaded;
                f->wants_frame = loaded;
            }
            if (loaded)
                blog(LOG_INFO, "[Sight/Depth] Loaded real depth model (%s): %s", processor.configured_provider(),model_path.c_str());
            else if (!model_path.empty())
                blog(LOG_ERROR, "[Sight/Depth] Failed to load %s: %s",
                     model_path.c_str(), processor.last_error().c_str());
            continue;
        }

        if (!f->model_ready || !w || !h ||
            frame.size() != static_cast<size_t>(w) * h * 4) {
            std::lock_guard lock(f->input_mutex);
            if(f->model_ready&&generation==f->model_generation){
                lll::recycle_depth_input(frame,f->input_rgba,f->frame_pending);f->wants_frame=true;
            }
            continue;
        }

        resize_pixels(f,rgb,size_t(w)*h*3);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
            std::memcpy(&rgb[i * 3], &frame[i * 4], 3);

        resize_pixels(f,mask,size_t(w)*h);
        const auto inference_start = Clock::now();
        {
            std::lock_guard lock(f->input_mutex);
            if(generation!=f->model_generation||!f->model_ready)continue;
            f->backend_status.health.begin(inference_start);
        }
        const bool succeeded = processor.estimate(rgb.data(),w,h,mask,[&]{return f->stopping.load();});
        const double inference_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - inference_start).count();
        if (!succeeded || mask.size() != static_cast<size_t>(w) * h) {
            std::lock_guard lock(f->input_mutex);
            if(f->stopping)return;
            if (f->model_ready && generation == f->model_generation) {
                blog(LOG_ERROR, "[Sight/Depth] Actual model inference failed: %ux%u %s",
                     w,h,processor.last_error().c_str());
                f->backend_status.health.record(false,inference_ms,Clock::now());
                if(processor.uses_da3()&&!processor.ready()){
                    f->active_path.clear();
                    f->model_ready=false;
                    f->backend_status.complete(f->requested_path,false,nullptr,processor.last_error());
                    f->backend_status.detail=applied_capture_limit(f->cadence.load());
                    f->reset_output_texture=true;
                }
                std::lock_guard out_lock(f->output_mutex);
                f->output_sequence=0;f->shared_candidate=0;f->shared_prepared=0;
                lll::recycle_depth_input(frame,f->input_rgba,f->frame_pending);f->wants_frame=f->model_ready.load();
            }
            continue;
        }

        // History is worker-owned. A generation mismatch clears it on
        // the next result; do not hold the input mutex during pixel loops.
        if(generation!=f->model_generation||!f->model_ready)continue;
        {
            // History from another model/input generation is never valid,
            // even if a quick setting change returns to identical dimensions.
            if (generation != previous_generation) {
                previous_depth.clear();
                previous_rgb.clear();
                previous_width = previous_height = 0;
            }
            // Smoothing runs only on genuine inference updates. RGB at the
            // same model-input resolution can reject stale history in pixels
            // with obvious appearance changes; it does not estimate flow.
            if (previous_width == w && previous_height == h) {
                const auto blend = static_cast<unsigned>(f->temporal_blend.load());
                if (f->reject_stale_depth.load()) {
                    lll::blend_depth_result_change_aware(
                        mask, previous_depth, rgb, previous_rgb, blend);
                    if (!announced_change_aware) {
                        blog(LOG_INFO, "[Sight/Depth] Change-aware history blending active");
                        announced_change_aware = true;
                    }
                } else {
                    lll::blend_depth_result(mask, previous_depth, blend);
                }
            }
            previous_rgb.swap(rgb);
            resize_pixels(f,previous_depth,mask.size());
            std::copy(mask.begin(),mask.end(),previous_depth.begin());
            previous_width = w;
            previous_height = h;
            previous_generation = generation;
            std::lock_guard lock(f->input_mutex);
            if(generation!=f->model_generation||!f->model_ready)continue;
            std::lock_guard out_lock(f->output_mutex);
            f->output_mask.swap(mask);lll::recycle_depth_input(frame,f->input_rgba,f->frame_pending);++f->completed;
            f->output_width = w;
            f->output_height = h;
            f->output_source_width=sw;f->output_source_height=sh;
            f->output_capture_ms=capture_ms;f->output_video_frame=video_frame;f->output_generation=generation;
            f->output_revision=f->exact_static&&!f->temporal_blend?revision:DepthRevision{};
            f->output_sequence=++depth_sequence;f->shared_candidate=f->output_sequence;
            f->new_output = true;
            f->last_successful_ms = monotonic_milliseconds();
            f->backend_status.health.record(true,inference_ms,Clock::now());
            accumulated_inference_ms += inference_ms;
            ++measured_frames;
            if (measured_frames == 8 && accumulated_inference_ms > 0) {
                const double avg_ms = accumulated_inference_ms / measured_frames;
                blog(LOG_INFO,
                     "[Sight/Depth] Inference average: %.1f ms/frame (%.1f inference fps, first %u frames)",
                     avg_ms, 1000.0 / avg_ms, measured_frames);
            }
            if (!f->announced_first_frame) {
                blog(LOG_INFO, "[Sight/Depth] First real depth map: %ux%u", w, h);
                f->announced_first_frame = true;
            }
            f->wants_frame = true;
        }
    }
}

void read_depth_common(void* data,calldata_t* params,bool timed,bool content=false,bool identity=false)
{
    auto* f=static_cast<DepthFilter*>(data);
    calldata_set_bool(params,"available",false);
    void* buffer=nullptr;long long age=0,known=0;
    if(!calldata_get_ptr(params,"snapshot",&buffer)||!buffer||
       !calldata_get_int(params,"max_age_ms",&age)||age<1||age>5000||
       !calldata_get_int(params,"known_sequence",&known))return;
    auto* out=static_cast<sight_depth_v1*>(buffer);
    if(out->abi_version!=SIGHT_DEPTH_ABI_V1||out->struct_size!=sizeof(*out))return;
    out->sequence=0;
    if(!obs_source_enabled(f->context)||f->view_mode!=2)return;
    auto* target=obs_filter_get_target(f->context);
    if(!target||!obs_filter_get_parent(f->context))return;
    const uint32_t sw=obs_source_get_base_width(target),sh=obs_source_get_base_height(target);
    std::unique_lock input(f->input_mutex,std::try_to_lock);
    if(!input||!f->model_ready||f->load_requested)return;
    std::unique_lock output(f->output_mutex,std::try_to_lock);
    if(!output||!f->capture_target.matches(target)||!f->output_sequence||f->output_generation!=f->model_generation||
       !sw||!sh||sw!=f->output_source_width||sh!=f->output_source_height||
       !f->output_width||!f->output_height||f->output_width>SIGHT_DEPTH_MAX_EDGE||
       f->output_height>SIGHT_DEPTH_MAX_EDGE||
       !lll::depth_result_recent(monotonic_milliseconds(),f->output_capture_ms,uint64_t(age)))return;
    const size_t count=size_t(f->output_width)*f->output_height;
    if(f->output_mask.size()!=count)return;
    out->width=f->output_width;out->height=f->output_height;
    out->source_width=sw;out->source_height=sh;out->sequence=f->output_sequence;
    if(uint64_t(known)!=out->sequence)std::memcpy(out->pixels,f->output_mask.data(),count);
    if(timed){
        calldata_set_int(params,"capture_ms",f->output_capture_ms);
        calldata_set_int(params,"video_frame",f->output_video_frame);
    }
    if(content){
        const bool certified=f->output_revision.content.valid()&&f->exact_static&&!f->temporal_blend;
        calldata_set_bool(params,"certified",certified);
        calldata_set_int(params,"content_generation",certified?f->output_revision.content.generation:0);
        calldata_set_int(params,"content_revision",certified?f->output_revision.content.revision:0);
        calldata_set_int(params,"capture_binding",certified?f->output_revision.binding:0);
        if(identity)calldata_set_bool(params,"source_matches",certified&&
            sight::interop::matches_source(f->output_revision.source,static_cast<obs_source_t*>(calldata_ptr(params,"expected_source"))));
    }
    calldata_set_bool(params,"available",true);
}
void read_depth(void* data,calldata_t* params){read_depth_common(data,params,false);}
void read_depth_timed(void* data,calldata_t* params){read_depth_common(data,params,true);}
void read_depth_content(void* data,calldata_t* params){read_depth_common(data,params,true,true);}

void read_depth_identity(void* data,calldata_t* params){read_depth_common(data,params,true,true,true);}

bool matching_depth_lease(DepthFilter*f,calldata_t* args){
    long long seq=0;
    return gs_get_context()&&calldata_get_int(args,"sequence",&seq)&&seq>0&&
        f->shared_pinned&&f->shared_texture&&uint64_t(seq)==f->shared_sequence;
}
void read_depth_gpu_timing(void*data,calldata_t*args){
    auto*f=static_cast<DepthFilter*>(data);
    calldata_set_bool(args,"available",false);
    if(!matching_depth_lease(f,args)||!f->shared_capture_ms||!f->shared_video_frame)return;
    calldata_set_int(args,"capture_ms",f->shared_capture_ms);
    calldata_set_int(args,"video_frame",f->shared_video_frame);
    calldata_set_bool(args,"available",true);
}
void read_depth_gpu_content(void*data,calldata_t*args,bool identity){
    auto*f=static_cast<DepthFilter*>(data);
    calldata_set_bool(args,"available",false);
    if(!matching_depth_lease(f,args))return;
    const auto &r=f->shared_revision;
    const bool certified=r.content.valid()&&r.source&&!obs_weak_source_expired(r.source.get())&&
        f->shared_generation==f->model_generation.load()&&f->model_ready&&f->exact_static&&!f->temporal_blend;
    calldata_set_bool(args,"certified",certified);
    calldata_set_int(args,"content_generation",certified?r.content.generation:0);
    calldata_set_int(args,"content_revision",certified?r.content.revision:0);
    calldata_set_int(args,"capture_binding",certified?r.binding:0);
    if(identity)calldata_set_bool(args,"source_matches",certified&&
        sight::interop::matches_source(r.source,static_cast<obs_source_t*>(calldata_ptr(args,"expected_source"))));
    calldata_set_bool(args,"available",true);
}
void release_shared_texture(DepthFilter *f) {
    f->release_texture();
    if(!f->shared_texture){f->shared_revision={};f->shared_video_frame=0;}
}

// Graphics ownership is required. Capture identity is retained weakly,
// so same-size reparenting cannot certify another source's analysis.
bool shared_target_valid(DepthFilter *f,obs_source_t *parent)
{
    return parent&&obs_filter_get_target(f->context)==parent&&
        f->capture_target.matches(parent)&&
        f->view_mode==2&&obs_source_enabled(f->context)&&!obs_source_removed(f->context);
}

void prepare_depth_gpu(DepthFilter *f)
{
    auto *parent=obs_filter_get_parent(f->context);
    if(f->shared_pinned||!shared_target_valid(f,parent))return;
    const auto sw=obs_source_get_base_width(parent),sh=obs_source_get_base_height(parent);
    const uint64_t policy=0;
    uint32_t w=0,h=0;uint64_t seq=0,gen=0,captured=0,video_frame=0;
    DepthRevision revision;
    {
        std::unique_lock in(f->input_mutex,std::try_to_lock);
        if(!in||!f->model_ready||f->load_requested||f->stopping)return;
        std::unique_lock out(f->output_mutex,std::try_to_lock);
        if(!out||!f->output_sequence||f->output_generation!=f->model_generation||
           !sw||!sh||sw!=f->output_source_width||sh!=f->output_source_height||
           !f->output_width||!f->output_height||f->output_width>SIGHT_DEPTH_MAX_EDGE||
           f->output_height>SIGHT_DEPTH_MAX_EDGE||
           !lll::depth_result_recent(monotonic_milliseconds(),f->output_capture_ms,5000))return;
        w=f->output_width;h=f->output_height;seq=f->output_sequence;
        gen=f->output_generation;captured=f->output_capture_ms;video_frame=f->output_video_frame;
        revision=f->output_revision;
        if(f->output_mask.size()!=size_t(w)*h)return;
        if(!f->shared_texture||f->shared_sequence!=seq)
            f->shared_upload.assign(f->output_mask.begin(),f->output_mask.end());
    }
    if(!f->upload(w,h,seq))return;
    if(gen!=f->model_generation.load()||!f->model_ready||
       !shared_target_valid(f,parent)||obs_filter_get_parent(f->context)!=parent||
       obs_source_get_base_width(parent)!=sw||obs_source_get_base_height(parent)!=sh){
        f->shared_prepared=0;return;
    }
    f->shared_generation=gen;f->shared_capture_ms=captured;f->shared_policy=policy;
    f->shared_video_frame=video_frame;f->shared_revision=std::move(revision);
    f->shared_source_width=sw;f->shared_source_height=sh;f->shared_prepared=seq;
    if(f->shared_candidate.load()!=seq)f->shared_prepared=0;
}

void depth_gpu_tick(void *data,float)
{
    auto *f=static_cast<DepthFilter*>(data);
    auto wanted=[&](){
        return f->view_mode==2&&obs_source_enabled(f->context)&&
            lll::depth_result_recent(monotonic_milliseconds(),f->shared_requested_ms.load(),2000);
    };
    f->tick(wanted,[&]{prepare_depth_gpu(f);});
}

// The renderer only posts demand and borrows an already-prepared texture.
// No worker mutex, allocations, pixel copying or GPU upload here.
int acquire_depth_gpu(void *data,uint32_t age,sight_depth_gpu_view_v1 *view)
{
    auto *f=static_cast<DepthFilter*>(data);
    if(!gs_get_context()||!view||view->abi_version!=SIGHT_DEPTH_GPU_ABI_V1||view->struct_size!=sizeof(*view))return 0;
    view->texture=nullptr;view->sequence=0;
    auto *parent=obs_filter_get_parent(f->context);
    if(!shared_target_valid(f,parent)||!age||age>5000||f->shared_pinned)return 0;
    const auto now=monotonic_milliseconds();
    f->request(now);
    return f->acquire(now,age,f->model_generation.load(),0,
                      obs_source_get_base_width(parent),obs_source_get_base_height(parent),
                      f->model_ready.load(),*view)?1:0;
}

int acquire_depth_gpu_v2(void *data,uint32_t age,sight_gpu_map_view_v2 *view)
{
    auto *f=static_cast<DepthFilter*>(data);
    if(!gs_get_context()||!view||view->abi_version!=SIGHT_GPU_MAP_ABI_V2||view->struct_size!=sizeof(*view))return 0;
    view->texture=nullptr;view->sequence=0;view->token=0;
    auto *parent=obs_filter_get_parent(f->context);
    if(!shared_target_valid(f,parent)||!age||age>5000||f->shared_exclusive)return 0;
    const auto now=monotonic_milliseconds();
    f->request(now);
    return f->acquire_shared(now,age,f->model_generation.load(),0,
                      obs_source_get_base_width(parent),obs_source_get_base_height(parent),
                      f->model_ready.load(),*view)?1:0;
}

void release_depth_gpu_v2(void *data,uint64_t token) { if(gs_get_context())static_cast<DepthFilter*>(data)->release_shared(token); }

void release_depth_gpu(void *data)
{
    auto *f=static_cast<DepthFilter*>(data);
    if(gs_get_context())f->release();
}

void stage_stats(void*data,calldata_t*d){
    auto*f=static_cast<DepthFilter*>(data);
    calldata_set_int(d,"staged",f->staged_count.load());
    calldata_set_int(d,"mapped",f->mapped_count.load());
    calldata_set_int(d,"same_frame",f->same_frame_maps.load());
    calldata_set_int(d,"pending",f->stage_pending.load()?1:0);
    calldata_set_int(d,"submitted",f->captures.load());
    calldata_set_int(d,"exact_reuses",f->exact_reuses.load());
}

void buffer_stats(void*data,calldata_t*d){
    auto*f=static_cast<DepthFilter*>(data);
    calldata_set_int(d,"captures",f->captures.load());calldata_set_int(d,"completed",f->completed.load());
    calldata_set_int(d,"growths",f->growths.load());calldata_set_int(d,"uploads",f->uploads.load());
    calldata_set_int(d,"loads",f->loads.load());
    calldata_set_int(d,"exact_reuses",f->exact_reuses.load());
}

void *create(obs_data_t *settings, obs_source_t *context)
{
    auto *f = new DepthFilter;
    f->context = context;
    sight_backend::register_snapshot(context,f);
    f->edge = valid_edge(obs_data_get_int(settings, INFERENCE_EDGE));
    f->cadence = valid_cadence(obs_data_get_int(settings, INFERENCE_CADENCE));
    f->temporal_blend = valid_blend(obs_data_get_int(settings, TEMPORAL_BLEND));
    f->exact_static=obs_data_get_bool(settings,"exact_static_depth");
    f->reject_stale_depth = obs_data_get_bool(settings, REJECT_STALE_DEPTH);
    f->max_depth_age_seconds = valid_max_age_seconds(
        obs_data_get_int(settings, MAX_DEPTH_AGE_SECONDS));
    f->view_mode = static_cast<int>(std::clamp<int64_t>(
        obs_data_get_int(settings, VIEW_MODE), 0, 3));
    f->fog_amount = static_cast<int>(std::clamp<int64_t>(
        obs_data_get_int(settings, FOG_AMOUNT), 0, 100));
    f->focus_depth=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_DEPTH),0,100));
    f->focus_range=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_RANGE),0,80));
    f->focus_radius=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_RADIUS),0,24));
    const char *path = obs_data_get_string(settings, MODEL_PATH);
    if (path && *path) {
        f->requested_path = path;
        f->backend_status.request(path);
        f->load_requested = true;
        ++f->model_generation;
    }
    f->backend_status.detail = applied_capture_limit(f->cadence.load());
    if(auto* procs=obs_source_get_proc_handler(context)){
        proc_handler_add(procs,SIGHT_DEPTH_GPU_DECL_V2,[](void *data,calldata_t *args){
            auto *p=static_cast<sight_gpu_map_provider_v2*>(calldata_ptr(args,"provider"));
            if(p&&p->abi_version==SIGHT_GPU_MAP_ABI_V2&&p->struct_size==sizeof(*p)){
                p->context=data;p->acquire=acquire_depth_gpu_v2;p->release=release_depth_gpu_v2;
            }
        },f);
        proc_handler_add(procs,SIGHT_DEPTH_GPU_DECL_V1,[](void *data,calldata_t *args){
            auto *p=static_cast<sight_depth_gpu_provider_v1*>(calldata_ptr(args,"provider"));
            if(p&&p->abi_version==SIGHT_DEPTH_GPU_ABI_V1&&p->struct_size==sizeof(*p)){
                p->context=data;p->acquire=acquire_depth_gpu;p->release=release_depth_gpu;
            }
        },f);
        proc_handler_add(procs,"void sight_depth_gpu_stats_v1(out int uploads, out int leases, out int active, out int bytes)",
            [](void *data,calldata_t *args){
                auto *f=static_cast<DepthFilter*>(data);
                calldata_set_int(args,"uploads",f->shared_uploads.load());
                calldata_set_int(args,"leases",f->shared_leases.load());
                calldata_set_int(args,"active",f->shared_active.load());
                calldata_set_int(args,"bytes",f->shared_bytes.load());
            },f);
        proc_handler_add(procs,"void sight_depth_read_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, out bool available)",read_depth,f);
        proc_handler_add(procs,"void sight_depth_timed_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, out int capture_ms, out int video_frame, out bool available)",read_depth_timed,f);
        proc_handler_add(procs,"void sight_depth_content_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, out int capture_ms, out int video_frame, out bool certified, out int content_generation, out int content_revision, out int capture_binding, out bool available)",read_depth_content,f);
        proc_handler_add(procs,"void sight_depth_identity_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, in ptr expected_source, out int capture_ms, out int video_frame, out bool certified, out int content_generation, out int content_revision, out int capture_binding, out bool source_matches, out bool available)",read_depth_identity,f);
        proc_handler_add(procs,"void sight_depth_analysis_path_v1(out int policy, out bool passthrough)",
            [](void*data,calldata_t*args){
                auto*f=static_cast<DepthFilter*>(data);
                std::unique_lock lock(f->input_mutex,std::try_to_lock);
                auto* parent=obs_filter_get_parent(f->context);
                const auto policy=lock?f->analysis_policy:0;
                const bool pass=lock&&parent&&obs_filter_get_target(f->context)==parent&&
                    f->view_mode==2&&obs_source_enabled(f->context)&&!obs_source_removed(f->context);
                calldata_set_bool(args,"passthrough",pass);
                calldata_set_int(args,"policy",pass?policy:0);
            },f);
        proc_handler_add(procs,"void sight_depth_gpu_timing_v1(in int sequence, out int capture_ms, out int video_frame, out bool available)",read_depth_gpu_timing,f);
        proc_handler_add(procs,"void sight_depth_gpu_content_v1(in int sequence, out bool certified, out int content_generation, out int content_revision, out int capture_binding, out bool available)",
            [](void*data,calldata_t*args){read_depth_gpu_content(data,args,false);},f);
        proc_handler_add(procs,"void sight_depth_gpu_identity_v1(in int sequence, in ptr expected_source, out bool certified, out int content_generation, out int content_revision, out int capture_binding, out bool source_matches, out bool available)",
            [](void*data,calldata_t*args){read_depth_gpu_content(data,args,true);},f);
        proc_handler_add(procs,"void sight_depth_stage_stats_v1(out int staged, out int mapped, out int same_frame, out int pending, out int submitted, out int exact_reuses)",stage_stats,f);
        proc_handler_add(procs,"void sight_depth_buffer_stats_v1(out int captures, out int completed, out int growths, out int uploads, out int loads, out int exact_reuses)",buffer_stats,f);
    }
    f->worker = std::thread(worker_main, f);
    if (f->load_requested)
        f->frame_cv.notify_one();
    return f;
}

void destroy(void *data)
{
    auto *f = static_cast<DepthFilter *>(data);
    if (!f)
        return;
    {
        std::lock_guard lock(f->input_mutex);
        f->stopping = true;
    }
    f->frame_cv.notify_one();
    if (f->worker.joinable())
        f->worker.join();

    obs_enter_graphics();
    release_shared_texture(f);
    f->output_texture.reset();
    if (f->full_resolution)
        gs_texrender_destroy(f->full_resolution);
    if (f->matte_effect)
        gs_effect_destroy(f->matte_effect);
    if (f->stage)
        gs_stagesurface_destroy(f->stage);
    if (f->capture)
        gs_texrender_destroy(f->capture);
    obs_leave_graphics();
    delete f;
}

void update(void *data, obs_data_t *settings)
{
    auto *f = static_cast<DepthFilter *>(data);
    const char *path = obs_data_get_string(settings, MODEL_PATH);
    const std::string selected = path ? path : "";
    const uint32_t edge = valid_edge(obs_data_get_int(settings, INFERENCE_EDGE));
    f->cadence = valid_cadence(obs_data_get_int(settings, INFERENCE_CADENCE));
    const auto blend=valid_blend(obs_data_get_int(settings,TEMPORAL_BLEND));
    const bool exact=obs_data_get_bool(settings,"exact_static_depth");
    f->reject_stale_depth = obs_data_get_bool(settings, REJECT_STALE_DEPTH);
    f->max_depth_age_seconds = valid_max_age_seconds(
        obs_data_get_int(settings, MAX_DEPTH_AGE_SECONDS));
    const int view=static_cast<int>(std::clamp<int64_t>(obs_data_get_int(settings,VIEW_MODE),0,3));
    f->fog_amount = static_cast<int>(std::clamp<int64_t>(
        obs_data_get_int(settings, FOG_AMOUNT), 0, 100));
    f->focus_depth=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_DEPTH),0,100));
    f->focus_range=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_RANGE),0,80));
    f->focus_radius=int(std::clamp<int64_t>(obs_data_get_int(settings, FOCUS_RADIUS),0,24));
    {
        std::lock_guard lock(f->input_mutex);
        const bool reload = selected != f->requested_path;
        const bool policy_changed=exact!=f->exact_static||
            ((exact||f->exact_static)&&((blend!=f->temporal_blend)||(view!=f->view_mode)));
        if(view!=f->view_mode)++f->analysis_policy;
        f->view_mode=view;f->temporal_blend=blend;f->exact_static=exact;
        if (!reload && edge == f->edge && !policy_changed) {
            f->backend_status.detail = applied_capture_limit(f->cadence.load());
            return;
        }
        f->edge = edge;
        if (reload || !f->model_ready) {
            f->requested_path = selected;
            f->backend_status.request(selected);
            f->load_requested = true;
            f->model_ready = false;
            f->wants_frame = false;
        } else {
            // In-flight inference from the previous edge is stale. Rearm
            // capture or this filter could wait forever for a discarded map.
            f->wants_frame = true;
        }
        f->backend_status.detail = applied_capture_limit(f->cadence.load());
        f->frame_pending = false;
        f->backend_status.health={};
        ++f->model_generation;
        f->next_capture = 0;
        f->announced_first_frame = false;
        f->reset_output_texture = true;
        f->last_successful_ms = 0;
        std::lock_guard out_lock(f->output_mutex);
        f->new_output = false;
        f->output_mask.clear();
        f->output_sequence=0;f->shared_candidate=0;f->shared_prepared=0;
    }
    f->frame_cv.notify_one();
}

void defaults(obs_data_t *settings)
{
    obs_data_set_default_string(settings, MODEL_PATH, "");
    obs_data_set_default_int(settings, INFERENCE_EDGE, 252);
    obs_data_set_default_int(settings, INFERENCE_CADENCE, 4);
    obs_data_set_default_int(settings, TEMPORAL_BLEND, 65);
    obs_data_set_default_bool(settings,"exact_static_depth",false);
    obs_data_set_default_bool(settings, REJECT_STALE_DEPTH, false);
    obs_data_set_default_int(settings, MAX_DEPTH_AGE_SECONDS, 5);
    obs_data_set_default_int(settings, VIEW_MODE, 0);
    obs_data_set_default_int(settings, FOG_AMOUNT, 40);
    obs_data_set_default_int(settings, FOCUS_DEPTH, 80);
    obs_data_set_default_int(settings, FOCUS_RANGE, 15);
    obs_data_set_default_int(settings, FOCUS_RADIUS, 12);
}

// OBS uses the final obs_properties_add_path argument as the Browse dialog's
// initial directory. Prefer the selected model's folder when it still exists,
// otherwise use the persistent Sight model directory (not the source checkout).
std::string model_browser_directory(DepthFilter *filter)
{
    namespace fs = std::filesystem;
    std::error_code ec;

    if (filter) {
        std::string selected;
        {
            std::lock_guard lock(filter->input_mutex);
            selected = filter->requested_path;
        }
        if (!selected.empty() && fs::is_regular_file(selected, ec)) {
            const fs::path directory = fs::absolute(fs::path(selected).parent_path(), ec);
            if (!ec && fs::is_directory(directory))
                return directory.string();
        }
    }

    if(auto configured=sight_preferences::directory();!configured.empty())return configured;
    char *module_path = obs_module_config_path("models");
    fs::path directory;
    if (module_path) {
        directory = module_path;
        bfree(module_path);
    }
    if (directory.empty() || directory.is_relative()) {
        // Standalone module loaders can return a relative module config path.
        // Don't turn it into an arbitrary CWD-dependent directory.
        char *config_path = os_get_config_path_ptr(
            "obs-studio/plugin_config/live-latent-lab-sight/models");
        if (!config_path)
            return {};
        directory = config_path;
        bfree(config_path);
    }
    if (!directory.is_absolute())
        return {};
    fs::create_directories(directory, ec);
    if (ec && !fs::is_directory(directory))
        return {};
    return directory.string();
}

obs_properties_t *properties(void *data)
{
    obs_properties_t *p = obs_properties_create();
    const auto folder = model_browser_directory(static_cast<DepthFilter *>(data));
    auto *path = obs_properties_add_path(
#ifdef SIGHT_HAVE_DA3_WORKER
        p, MODEL_PATH, "Depth model (V2 ONNX / DA3 Small GGUF)",
        OBS_PATH_FILE, "Depth models (*.onnx *.gguf)",
#else
        p, MODEL_PATH, "Depth Anything V2 ONNX model",
        OBS_PATH_FILE, "ONNX model (*.onnx)",
#endif
        folder.empty() ? nullptr : folder.c_str());
#ifdef SIGHT_HAVE_DA3_WORKER
    sight_diagnostics::add<sight_diagnostics::Format::Depth>(p,path);
#else
    sight_diagnostics::add<sight_diagnostics::Format::Onnx>(p,path);
#endif
    sight_backend::add(p,static_cast<DepthFilter *>(data));
    auto *formats = obs_properties_add_text(p, "sight_depth_model_formats",
        "V2: use a Depth Anything V2 Small FP32 ONNX model (NCHW). "
#ifdef SIGHT_HAVE_DA3_WORKER
        "DA3: select the compatible DA3 Small GGUF explicitly. "
        "The worker needs CUDA0 and 2500 MiB free at startup; no automatic CPU or V2 fallback. "
#endif
        "Output is relative depth, not measured distance. Without a valid model "
        "the source passes through unchanged.", OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(formats, true);
    auto *size = obs_properties_add_list(p, INFERENCE_EDGE,
        "Inference detail (longest side)",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(size, "Fast — 252 px", 252);
    obs_property_list_add_int(size, "Balanced — 336 px", 336);
    obs_property_list_add_int(size, "Detail — 518 px (slow CPU)", 518);
    auto *cadence = obs_properties_add_list(p, INFERENCE_CADENCE,
        "Capture no more often than every N OBS frames",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    for (int n : {1, 2, 4, 8})
        obs_property_list_add_int(cadence, std::to_string(n).c_str(), n);
    obs_property_set_long_description(cadence,
        "Throttles new inference inputs; preserves the previous result. "
        "Slow models already compute less frequently than OBS renders.");
    obs_properties_add_int_slider(p, TEMPORAL_BLEND,
        "Temporal smoothing (reuse previous map, %)", 0, 95, 5);
    auto* exact=obs_properties_add_bool(p,"exact_static_depth","Reuse certified unchanged input");
    obs_property_set_long_description(exact,"Only unsmoothed depth from a cooperating direct SDR source. Analysis-only mode continues real capture and publishes content evidence without extending snapshot freshness.");
    auto *reject = obs_properties_add_bool(p, REJECT_STALE_DEPTH,
        "Reject stale depth at changed pixels (experimental)");
    obs_property_set_long_description(reject,
        "When new inference arrives, reduce smoothing where the source RGB "
        "changed significantly. This is not optical-flow reprojection: "
        "it cannot fix lag between model updates or low-contrast motion.");
    auto *max_age = obs_properties_add_list(p, MAX_DEPTH_AGE_SECONDS,
        "Discard depth if no fresh result for",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(max_age, "2 seconds", 2);
    obs_property_list_add_int(max_age, "5 seconds (recommended)", 5);
    obs_property_list_add_int(max_age, "10 seconds", 10);
    obs_property_list_add_int(max_age, "20 seconds", 20);
    obs_property_list_add_int(max_age, "Never (keep last map)", 0);
    obs_property_set_long_description(max_age,
        "Pass through the original camera image if inference stops producing "
        "new depth maps. Limits indefinite frozen depth after model failure; "
        "does not eliminate latency while an inference is still running.");
    auto *mode = obs_properties_add_list(p, VIEW_MODE, "Visualization",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(mode, "Relative depth (grayscale)", 0);
    obs_property_list_add_int(mode, "Depth fog (original colors)", 1);
    obs_property_list_add_int(mode,"Original source (share depth)",2);
    obs_property_list_add_int(mode,"Depth of field",3);
    obs_properties_add_int_slider(p, FOG_AMOUNT, "Depth fog strength", 0, 100, 5);
    auto* focus=obs_properties_add_int_slider(p, FOCUS_DEPTH, "Focus depth (near = 100%)", 0, 100, 1);
    obs_property_set_long_description(focus,"Relative depth, not physical distance. Applies to Depth of field mode.");
    obs_properties_add_int_slider(p, FOCUS_RANGE, "In-focus depth range (%)", 0, 80, 1);
    obs_properties_add_int_slider(p, FOCUS_RADIUS, "Maximum blur radius (pixels)", 0, 24, 1);
    return p;
}

const char *name(void *)
{
    return "lll.sight Depth Camera (Depth Anything)";
}

void render(void *data, gs_effect_t *)
{
    auto *f = static_cast<DepthFilter *>(data);
    obs_source_t *target = obs_filter_get_target(f->context);
    if (!target || !obs_filter_get_parent(f->context)) {
        discard_stage(f);f->revision_client.reset();++f->revision_binding;f->certified=false;
        obs_source_skip_video_filter(f->context);
        return;
    }
    const uint32_t width = obs_source_get_base_width(target);
    const uint32_t height = obs_source_get_base_height(target);
    if (!width || !height) {
        discard_stage(f);f->revision_client.reset();++f->revision_binding;f->certified=false;
        obs_source_skip_video_filter(f->context);
        return;
    }
    // A new camera/source size invalidates the spatial correspondence of
    // every old depth pixel. Cancel stale queued/in-flight inference and
    // demand a fresh capture; do not restart a model still loading.
    if(!observe_geometry(f,target,width,height)){
        obs_source_skip_video_filter(f->context);return;
    }
    if (f->reset_output_texture.exchange(false)) {
        f->output_texture.reset();
        f->texture_generation=0;
    }
    if (!f->matte_effect) {
        char *path = obs_module_file("sight-depth-camera.effect");
        if (path) {
            char *errors = nullptr;
            f->matte_effect = gs_effect_create_from_file(path, &errors);
            if (errors) {
                blog(LOG_ERROR, "[Sight/Depth] Depth shader: %s", errors);
                bfree(errors);
            }
            bfree(path);
        }
        if (!f->matte_effect) {
            obs_source_skip_video_filter(f->context);
            return;
        }
    }
    const auto generation=f->model_generation.load();
    const auto [pw, ph] = capture_dimensions(width, height, f->edge.load());
    ++f->render_number;
    auto* parent=obs_filter_get_parent(f->context);
    const bool analysis_only=f->view_mode==2;
    const gs_color_space spaces[]={GS_CS_SRGB,GS_CS_SRGB_16F,GS_CS_709_EXTENDED};
    sight::interop::ContentRevision content;
    bool changed=false;
    if(f->exact_static&&!f->temporal_blend&&target==parent&&!gs_get_effect()&&
       gs_get_color_space()==GS_CS_SRGB&&obs_source_get_color_space(target,3,spaces)==GS_CS_SRGB){
        if(f->revision_client.bind(target,changed))content=f->revision_client.read_bound(target,width,height);
    }else{f->revision_client.reset();changed=f->certified;}
    if(changed||f->certified!=content.valid()||
       (content.valid()&&!sight::interop::matches_source(f->revision_source,target))){
        ++f->revision_binding;
        f->revision_source=content.valid()?sight::interop::capture_source(target):sight::interop::CaptureSource{};
    }
    if(!f->revision_source)content={};
    f->certified=content.valid();
    const DepthRevision current{f->revision_binding,content,f->revision_source};
    auto exact_texture=[&](){
        return !analysis_only&&f->exact_static&&!f->temporal_blend&&f->model_ready&&
            f->shared_candidate.load()&&f->output_texture.get()&&
            f->texture_generation==f->model_generation.load()&&f->texture_revision.matches(current);
    };
    bool pending=false;
    if(!analysis_only&&content.valid()&&!exact_texture()){
        std::unique_lock out(f->output_mutex,std::try_to_lock);
        pending=!out||(f->new_output&&f->output_sequence&&f->output_generation==generation&&
            f->output_revision.matches(current));
    }
    if(exact_texture())++f->exact_reuses;
    const auto now=sight::StageTicket::Clock::now();
    const auto video_frame=obs_get_video_frame_time();
    const auto action=f->stage_ticket.action(video_frame,generation,width,height,now);
    if(action==sight::StageAction::Read){
        const auto ticket=f->stage_ticket;
        // Mapping may block on the graphics driver, but never map a
        // texture staged in the current OBS video frame.
        if(f->stage&&f->model_ready&&ticket.generation==f->model_generation.load()){
            uint8_t* pixels=nullptr;uint32_t pitch=0;
            ++f->mapped_count;
            if(video_frame==ticket.video_frame)++f->same_frame_maps;
            if(gs_stagesurface_map(f->stage,&pixels,&pitch)){
                const bool valid=pixels&&pitch>=ticket.width*4;
                if(valid){
                    resize_pixels(f,f->capture_scratch,size_t(ticket.width)*ticket.height*4);
                    for(uint32_t y=0;y<ticket.height;++y)
                        std::memcpy(f->capture_scratch.data()+size_t(y)*ticket.width*4,
                                    pixels+size_t(y)*pitch,ticket.width*4);
                }
                gs_stagesurface_unmap(f->stage);
                if(valid)try_submit(f,ticket.generation,ticket.width,ticket.height,
                    ticket.source_width,ticket.source_height,
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                        ticket.captured.time_since_epoch()).count()),
                    f->stage_revision,ticket.video_frame);
            }
        }
        discard_stage(f);
    }else if(action==sight::StageAction::Discard){
        discard_stage(f);
    }
    // A single stage ticket and a single replaceable worker mailbox
    // bound memory. Exact reuse remains serial and avoids speculation.
    const bool overlap=!f->exact_static.load();
    bool admit=false;
    if(!exact_texture()&&!pending&&f->model_ready&&!f->stage_ticket.pending&&
       (overlap||action!=sight::StageAction::Read)&&
       (!f->staged_count.load()||f->stage_ticket.video_frame!=video_frame)&&
       lll::depth_capture_due(f->render_number,f->next_capture.load())){
        std::unique_lock lock(f->input_mutex,std::try_to_lock);
        admit=lock&&f->model_ready&&!f->load_requested&&!f->stopping&&
            generation==f->model_generation&&
            lll::depth_can_queue(f->exact_static.load(),f->wants_frame.load(),f->frame_pending);
    }
    if(admit){
        if (!f->capture)
            f->capture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        if (!f->stage || f->stage_width != pw || f->stage_height != ph) {
            if (f->stage)
                gs_stagesurface_destroy(f->stage);
            f->stage = gs_stagesurface_create(pw, ph, GS_RGBA);
            f->stage_width = pw;
            f->stage_height = ph;
        }
        if (f->capture && f->stage) {
            gs_texrender_reset(f->capture);
            if (gs_texrender_begin(f->capture, pw, ph)) {
                gs_projection_push();
                gs_matrix_push();
                gs_matrix_identity();
                gs_ortho(0, static_cast<float>(width), 0,
                    static_cast<float>(height), -100, 100);
                struct vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
                gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
                if(content.valid()&&!analysis_only)obs_source_skip_video_filter(f->context);
                else sight_draw_analysis_source(target);
                gs_blend_state_pop();
                gs_matrix_pop();
                gs_projection_pop();
                gs_texrender_end(f->capture);

                gs_texture_t *tex = gs_texrender_get_texture(f->capture);
                if(tex){
                    gs_stage_texture(f->stage,tex);
                    f->stage_revision={};
                    if(content.valid()&&obs_filter_get_target(f->context)==target&&
                       obs_filter_get_parent(f->context)==parent&&
                       f->revision_client.read_bound(target,width,height)==content)
                        f->stage_revision=current;
                    f->stage_ticket.begin(video_frame,generation,width,height,pw,ph,now);
                    f->stage_render_number=f->render_number;
                    ++f->staged_count;f->stage_pending=true;
                }
            }
        }
    }

    if(f->view_mode==2){obs_source_skip_video_filter(f->context);return;}
    uint32_t mw=0,mh=0;uint64_t output_gen=0;
    if(try_copy_depth(f,mw,mh,output_gen)&&output_gen==f->model_generation){
        const auto transfer=f->output_texture.update(mw,mh,f->upload_scratch);
        if(transfer!=lll::DepthTransfer::Failed){
            f->texture_generation=output_gen;f->texture_revision=f->upload_revision;
            if(transfer==lll::DepthTransfer::Uploaded)++f->uploads;
        }else{
            // Retry the latest result even if new_output was consumed by
            // try_copy_depth. Do not render a previous generation/map.
            f->texture_generation=0;
        }
    }
    if(!f->model_ready||!f->output_texture.get()||f->texture_generation!=f->model_generation){
        obs_source_skip_video_filter(f->context);return;
    }
    const uint64_t last_success = f->last_successful_ms.load();
    const uint64_t max_age_ms = uint64_t(f->max_depth_age_seconds.load()) * 1000;
    const bool exact_current=exact_texture()&&obs_filter_get_target(f->context)==target&&
        obs_filter_get_parent(f->context)==parent&&f->revision_client.read_bound(target,width,height)==content;
    if(content.valid()&&!exact_current){obs_source_skip_video_filter(f->context);return;}
    if (!exact_current&&!lll::depth_result_recent(monotonic_milliseconds(), last_success,
                                  max_age_ms)) {
        if (last_success && !f->announced_expired_depth) {
            blog(LOG_WARNING,
                 "[Sight/Depth] Last depth result expired; passing through source until inference recovers");
            f->announced_expired_depth = true;
        }
        obs_source_skip_video_filter(f->context);
        return;
    }
    f->announced_expired_depth = false;

    // The map was inferred at <= 518px. The original colors must remain
    // full-resolution in the output; this capture stays on the GPU.
    gs_texture_t *native_texture = f->output_texture.get();
    const int view=f->view_mode.load();
    if (view == 3 && f->focus_radius.load()==0) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    if (view == 1 || view == 3) {
        // Fog and focus need original RGB; grayscale depth does not.
        // Avoid an unnecessary full-resolution FBO pass in the default mode.
        if (!f->full_resolution)
            f->full_resolution = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        if (!f->full_resolution) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        gs_texrender_reset(f->full_resolution);
        if (!gs_texrender_begin(f->full_resolution, width, height)) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        gs_projection_push();
        gs_matrix_push();
        gs_matrix_identity();
        gs_ortho(0, static_cast<float>(width), 0,
                 static_cast<float>(height), -100, 100);
        struct vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
        sight_draw_analysis_source(target);
        gs_matrix_pop();
        gs_projection_pop();
        gs_texrender_end(f->full_resolution);
        native_texture = gs_texrender_get_texture(f->full_resolution);
    }
    gs_eparam_t *source_param = gs_effect_get_param_by_name(f->matte_effect, "original_frame");
    gs_eparam_t *mask_param = gs_effect_get_param_by_name(f->matte_effect, "depth_map");
    if (!native_texture || !source_param || !mask_param) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    if(!f->model_ready||f->texture_generation!=f->model_generation){
        obs_source_skip_video_filter(f->context);return;
    }
    gs_effect_set_texture(source_param, native_texture);
    gs_effect_set_texture(mask_param, f->output_texture.get());
    auto *view_param = gs_effect_get_param_by_name(f->matte_effect, "view_mode");
    auto *fog_param = gs_effect_get_param_by_name(f->matte_effect, "fog_strength");
    if (!view_param || !fog_param) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    gs_effect_set_int(view_param, view);
    gs_effect_set_float(fog_param, f->fog_amount.load() / 100.0f);
    if(view==3){
        auto* depth=gs_effect_get_param_by_name(f->matte_effect,"focus_depth");
        auto* range=gs_effect_get_param_by_name(f->matte_effect,"focus_range");
        auto* radius=gs_effect_get_param_by_name(f->matte_effect,"focus_radius");
        auto* pixel=gs_effect_get_param_by_name(f->matte_effect,"pixel_size");
        if(!depth||!range||!radius||!pixel){obs_source_skip_video_filter(f->context);return;}
        gs_effect_set_float(depth,f->focus_depth.load()/100.f);
        gs_effect_set_float(range,f->focus_range.load()/100.f);
        gs_effect_set_float(radius,float(f->focus_radius.load()));
        vec2 size;vec2_set(&size,1.f/width,1.f/height);gs_effect_set_vec2(pixel,&size);
    }
    while (gs_effect_loop(f->matte_effect, "Draw"))
        gs_draw_sprite(native_texture, 0, width, height);
}
} // namespace

// A distinct persistent OBS filter ID. Does not overwrite Portrait Sketch.
struct obs_source_info sight_depth_filter_info = {
    .id = "lll.sight.depth_filter",
    .type = OBS_SOURCE_TYPE_FILTER,
    .output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name = name,
    .create = create,
    .destroy = destroy,
    .get_defaults = defaults,
    .get_properties = properties,
    .update = update,
    .video_tick = depth_gpu_tick,
    .video_render = render,
};
