#include "common/backend-status.hpp"
#include "common/model-diagnostics.hpp"
#include "common/preferences.hpp"
#include <obs-module.h>
#include "core/analysis_capture.hpp"
#include <graphics/graphics.h>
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

#include "core/segmentation_processor.hpp"
#include "core/compact-matte.hpp"
#include "core/capture-target.hpp"
#include "common/interop/revision_client.hpp"
#include "core/shared_gpu_map.hpp"
#include "core/sight_matte_gpu_v1.h"
#include "core/subject_matte_history.hpp"
#include "core/tracking_signal_bus.hpp"
#ifdef SIGHT_HAVE_DENSE_FLOW
#include "core/matte_local_motion.hpp"
#endif
#include "core/sight_matte_v1.h"
#include "core/sight_motion_v1.h"
#include "core/subject_motion.hpp"
#include "core/longpipe-flow.hpp"

// U2Net subject matte. This is a distinct, independently-verified effect.
// Frame capture, ONNX inference, and output upload have separate thread ownership.
namespace {
constexpr const char *MODEL_PATH = "model_path";
constexpr const char *MODEL_FAMILY = "cutout_model_family";
constexpr const char *DEVICE = "cutout_device";
constexpr const char *FLOW_PATH = "cutout_flow_model";
enum class Device {Auto=0, CPU=1, CUDA=2};
Device requested_device(obs_data_t* settings){
    switch(obs_data_get_int(settings,DEVICE)){
        case 1:return Device::CPU;
        case 2:return Device::CUDA;
        default:return Device::Auto;
    }
}
lll::SegModelType model_family(obs_data_t* settings){
    switch(obs_data_get_int(settings,MODEL_FAMILY)){
        case 1:return lll::SegModelType::MODNet;
        case 2:return lll::SegModelType::Longpipe;
        default:return lll::SegModelType::U2Net;
    }
}
constexpr const char *TREATMENT_MODE = "subject_treatment";
constexpr const char *TREATMENT_STRENGTH = "subject_strength";
constexpr const char *REFINE_EDGES = "refine_edges";
constexpr int MAX_TREATMENT = 3;

std::pair<uint32_t, uint32_t> capture_dimensions(uint32_t width, uint32_t height,uint32_t edge)
{
    if (width == 0 || height == 0)
        return {0, 0};
    const uint32_t longest = std::max(width, height);
    if (longest <= edge)
        return {width, height};
    return {
        std::max(1u, static_cast<uint32_t>(
            static_cast<uint64_t>(width) * edge / longest)),
        std::max(1u, static_cast<uint32_t>(
            static_cast<uint64_t>(height) * edge / longest))
    };
}

std::atomic<uint64_t> matte_sequence{0},matte_stream_sequence{0};

struct MatteRevision {
    uint64_t binding=0;
    sight::interop::ContentRevision content{};
    bool matches(const MatteRevision& other)const{
        return binding&&binding==other.binding&&content.valid()&&content==other.content;
    }
};

struct U2NetFilter : lll::SharedGpuMap {
    obs_source_t *context = nullptr;
    std::mutex input_mutex;
    std::condition_variable frame_cv;
    std::thread worker;
    bool stopping = false;
    bool load_requested = false;
    bool frame_pending = false;
    std::string requested_path,requested_flow;
    lll::SegModelType requested_family=lll::SegModelType::U2Net;
    Device device=Device::Auto;
    std::atomic<uint32_t> capture_edge{320};
    std::string active_path;
    sight_backend::Status backend_status;
    std::atomic<uint64_t> model_generation{0};
    uint32_t frame_width = 0, frame_height = 0;
    uint32_t frame_source_width = 0, frame_source_height = 0;
    std::chrono::steady_clock::time_point frame_time{};
    std::vector<uint8_t> input_rgba, capture_scratch;
    std::atomic<int64_t> captures{0},completed{0},growths{0},uploads{0},source_draws{0},reused_draws{0};
    std::vector<uint8_t> upload_scratch;
    uint64_t output_generation=0,texture_generation=0;
    std::atomic<bool> model_ready{false};
    std::atomic<bool> stateless_family{false};
    std::atomic<bool> exact_static{false};
    std::atomic<int64_t> last_reader_ns{0};
    std::atomic<uint64_t> exact_reuses{0};
    const uint64_t matte_stream=++matte_stream_sequence;
    const uint64_t framing_publisher=sight::TrackingSignalBus::new_publisher_id();
    std::string framing_channel;
    uint8_t framing_threshold=128;
    std::atomic<uint64_t> framing_revision{1};
    uint64_t frame_framing_revision=0;
    sight::SourceIdentity frame_source{};

    sight::interop::RevisionClient revision_client;
    uint64_t revision_binding=1;
    bool certified=false;
    MatteRevision frame_revision,output_revision,upload_revision,texture_revision;
    // OBS property writes can arrive off the graphics thread.
    std::atomic<int> treatment_mode{0};
    std::atomic<float> treatment_strength{0.7f};
    std::atomic<bool> refine_edges{false};
    std::atomic<bool> reuse_source_draw{false};
    std::atomic<float> matte_gamma{1.f}, matte_low{0.f}, matte_high{1.f}, retention{0.f};
    std::atomic<int> matte_view{0};
    std::atomic<bool> reset_history{false},motion_aligned{false},motion_local{false};
    std::atomic<int64_t> local_frames{0},local_attempts{0},local_accepted{0};
    // The render thread only captures after the worker requests a frame.
    // Avoid copying pixels off the GPU 60 times/sec for ~4fps CPU inference.
    std::atomic<bool> wants_frame{false};

    sight::CaptureTarget capture_target;
    uint32_t capture_source_width=0,capture_source_height=0;
    std::mutex output_mutex;
    std::vector<uint8_t> output_mask, raw_mask, shared_mask;
    uint32_t shared_width=0,shared_height=0;
    uint32_t output_width = 0, output_height = 0;
    uint32_t output_source_width = 0, output_source_height = 0;
    std::chrono::steady_clock::time_point output_time{};
    uint64_t output_sequence = 0;
    sight::MotionSample output_motion{};
    bool new_output = false;
    std::atomic<bool> reset_output_texture{false};
    bool announced_first_frame = false;

    // Graphics-thread resources; never touched by inference worker.
    gs_texrender_t *capture = nullptr;
    gs_stagesurf_t *stage = nullptr;
    gs_texture_t *output_texture = nullptr; // Small one-channel alpha mask only
    gs_texrender_t *full_resolution = nullptr; // Original full-resolution color
    gs_effect_t *matte_effect = nullptr;
    bool uploaded_raw = false;
    bool announced_calibration = false;
    bool announced_refinement = false; // graphics thread only
    uint32_t stage_width = 0, stage_height = 0;
};

int64_t matte_now_ns(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void record_reader(U2NetFilter*f){
    const auto now=matte_now_ns();
    auto old=f->last_reader_ns.load();
    while(old<now&&!f->last_reader_ns.compare_exchange_weak(old,now)){}
}
bool live_reader(U2NetFilter*f){
    const auto stamp=f->last_reader_ns.load(),now=matte_now_ns();
    return stamp>0&&now>=stamp&&now-stamp<=5000000000LL;
}

void resize_pixels(U2NetFilter* f,std::vector<uint8_t>&v,size_t n){
    if(v.capacity()<n)++f->growths;
    v.resize(n);
}

bool try_submit(U2NetFilter* f,uint64_t generation,uint32_t edge,uint32_t w,uint32_t h,
                uint32_t sw,uint32_t sh,std::chrono::steady_clock::time_point captured,const MatteRevision& revision,sight::SourceIdentity source,uint64_t framing_revision){
    std::unique_lock lock(f->input_mutex,std::try_to_lock);
    if(!lock||!f->model_ready||f->load_requested||f->stopping||f->frame_pending||
       generation!=f->model_generation||edge!=f->capture_edge||
       f->capture_scratch.size()!=size_t(w)*h*4)return false;
    f->capture_scratch.swap(f->input_rgba);
    f->frame_width=w;f->frame_height=h;f->frame_source_width=sw;f->frame_source_height=sh;
    f->frame_time=captured;f->frame_revision=revision;
    f->frame_source=source;f->frame_framing_revision=framing_revision;
    f->frame_pending=true;++f->captures;
    lock.unlock();f->frame_cv.notify_one();return true;
}
void rearm_capture(U2NetFilter*f,uint64_t generation){
    // A failed old-generation capture must not override the new model's gate.
    std::unique_lock lock(f->input_mutex,std::try_to_lock);
    if(lock&&generation==f->model_generation&&f->model_ready&&!f->frame_pending&&!f->load_requested)
        f->wants_frame=true;
    else if(!lock&&generation==f->model_generation&&f->model_ready)
        f->wants_frame=true;
}
bool try_copy_matte(U2NetFilter*f,bool want_raw,uint32_t&w,uint32_t&h,uint64_t&generation){
    std::unique_lock lock(f->output_mutex,std::try_to_lock);
    if(!lock||f->output_mask.empty()||f->output_generation!=f->model_generation||
       (!f->new_output&&f->output_texture&&f->uploaded_raw==want_raw))return false;
    auto& pixels=want_raw&&!f->raw_mask.empty()?f->raw_mask:f->output_mask;
    // The published matte remains available to ABI consumers. Copy only
    // the small R8 mask; no driver operations while holding this lock.
    resize_pixels(f,f->upload_scratch,pixels.size());
    std::memcpy(f->upload_scratch.data(),pixels.data(),pixels.size());
    w=f->output_width;h=f->output_height;generation=f->output_generation;f->upload_revision=f->output_revision;
    f->new_output=false;return true;
}

bool observe_matte_target(U2NetFilter*f,obs_source_t*target,uint32_t w,uint32_t h){
    if(!target||!w||!h)return false;
    if(f->capture_target.matches(target)&&f->capture_source_width==w&&f->capture_source_height==h)return true;
    std::unique_lock input(f->input_mutex,std::try_to_lock);
    if(!input)return false;
    std::unique_lock output(f->output_mutex,std::try_to_lock);
    if(!output)return false;
    const bool had_target=f->capture_target.bound();
    if(!f->capture_target.bind(target))return false;
    f->capture_source_width=w;f->capture_source_height=h;
    if(!had_target)return true;
    ++f->framing_revision;
    sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);
    if(f->model_ready&&!f->load_requested){
        f->backend_status.health={};++f->model_generation;f->wants_frame=true;
    }
    f->frame_pending=false;f->input_rgba.clear();f->new_output=false;
    f->output_mask.clear();f->raw_mask.clear();f->shared_mask.clear();
    f->output_sequence=0;f->shared_candidate=0;f->shared_prepared=0;f->shared_width=f->shared_height=0;f->output_motion={};
    f->reset_output_texture=true;f->reset_history=true;
    return true;
}

void worker_main(U2NetFilter *f)
{
    lll::SegmentationProcessor processor;
    sight::SubjectMatteHistory history;
#ifdef SIGHT_HAVE_DENSE_FLOW
    sight::LocalMatteMotion local_motion;
#endif
    sight::LongpipeFlow flow;
    sight::SubjectMotion motion;
    using Clock = std::chrono::steady_clock;
    double accumulated_inference_ms = 0;
    uint32_t measured_frames = 0;
    bool announced_history = false;
    Clock::time_point previous_result{};
    uint64_t previous_generation=0;
    std::vector<uint8_t> frame,rgb,mask,raw,compact;
    sight::CompactMatteSampler compact_sampler;
    for (;;) {
        std::string model_path,flow_path;
        auto family=lll::SegModelType::U2Net;
        auto device=Device::Auto;
        uint32_t w = 0, h = 0, source_w = 0, source_h = 0;
        Clock::time_point captured{};
        MatteRevision revision;
        uint64_t generation = 0;
        bool do_load = false;
        sight::SourceIdentity frame_source{};
        uint64_t framing_revision=0;
        uint8_t framing_threshold=0;
        bool publish_framing=false;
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
                flow_path=f->requested_flow;
                family=f->requested_family;
                device=f->device;
                generation = f->model_generation;
                f->load_requested = false;
                f->frame_pending = false;
            } else {
                generation = f->model_generation;
                w = f->frame_width;
                h = f->frame_height;
                source_w = f->frame_source_width;
                source_h = f->frame_source_height;
                captured = f->frame_time;revision=f->frame_revision;
                frame_source=f->frame_source;framing_revision=f->frame_framing_revision;
                framing_threshold=f->framing_threshold;
                publish_framing=f->matte_view==4&&!f->framing_channel.empty();
                frame.swap(f->input_rgba);
                f->frame_pending = false;
            }
        }

        if (do_load) {
            history.reset();
            motion.reset();
            const bool loaded = !model_path.empty() &&
                processor.load(model_path.c_str(), family, device!=Device::CPU, device==Device::CUDA);
            flow.load(loaded&&family==lll::SegModelType::Longpipe?flow_path:std::string(),
                processor.input_width(),processor.input_height(),device!=Device::CPU,device==Device::CUDA);
            accumulated_inference_ms = 0;
            measured_frames = 0;
            {
                std::lock_guard lock(f->input_mutex);
                if (generation != f->model_generation)
                    continue;
                f->active_path = loaded ? model_path : std::string();
                f->backend_status.complete(model_path,loaded,processor.configured_provider(),processor.last_error());
                if(family==lll::SegModelType::Longpipe)
                    f->backend_status.detail=!loaded&&!flow_path.empty()
                        ?"Longpipe flow is waiting for a valid matte model."
                        :flow.detail(f->retention.load());
                f->capture_edge=family==lll::SegModelType::U2Net?320:
                    family==lll::SegModelType::Longpipe&&loaded?std::max(512,processor.input_edge()):512;
                f->stateless_family=loaded&&family==lll::SegModelType::U2Net;
                f->model_ready = loaded;
                f->wants_frame = loaded;
            }
            if (loaded) {
                blog(LOG_INFO, "[Sight/U2Net] Loaded real ONNX model: %s", model_path.c_str());
                blog(LOG_INFO, "[Sight/U2Net] SIGHT_CUTOUT_FAMILY_20261126_K427 family=%d device=%d", int(family),int(device));
                blog(LOG_INFO, "[Sight/U2Net] SIGHT_MATTE_ABI_BOUND_20261126_Q582 capture_edge=%u shared_edge=%u", f->capture_edge.load(),SIGHT_MATTE_MAX_EDGE);
            }
            else if (!model_path.empty())
                blog(LOG_ERROR, "[Sight/U2Net] Failed to load model: %s", model_path.c_str());
            continue;
        }

        if (!f->model_ready || !w || !h ||
            frame.size() != static_cast<size_t>(w) * h * 4) {
            std::lock_guard lock(f->input_mutex);
            if (f->model_ready && generation == f->model_generation){
                frame.swap(f->input_rgba);f->wants_frame = true;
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
        const bool succeeded = processor.process(rgb.data(), w, h, mask.data());
        double inference_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - inference_start).count();
        if (!succeeded) {
            history.reset();flow.reset();
            motion.reset();
            blog(LOG_ERROR, "[Sight/U2Net] Actual subject mask inference failed: %ux%u", w, h);
            std::lock_guard lock(f->input_mutex);
            if (f->model_ready && generation == f->model_generation) {
                sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);
                f->backend_status.health.record(false,inference_ms,Clock::now());
                f->shared_candidate=0;f->shared_prepared=0;
                frame.swap(f->input_rgba);f->wants_frame = true;
            }
            continue;
        }

        if(previous_generation!=generation){
            history.reset();flow.reset();motion.reset();previous_result={};
            previous_generation=generation;
        }
        if (f->reset_history.exchange(false)){
            history.reset();flow.reset();
        }
        raw.clear();
        const float retention = f->retention.load();
        if(retention>0.f){resize_pixels(f,raw,mask.size());std::copy(mask.begin(),mask.end(),raw.begin());}
        const auto now = Clock::now();
        if (now - previous_result > std::chrono::seconds(2)){
            history.reset();flow.reset();
        }
        previous_result = now;
        size_t blended=0;
        if(flow.ready()){
            history.reset();
            const auto flow_start=Clock::now();
            auto prior_runs=flow.runs();
            blended=flow.apply(mask,rgb,processor.canvas_rgb(),w,h,source_w,source_h,captured,retention);
            inference_ms+=std::chrono::duration<double,std::milli>(Clock::now()-flow_start).count();
            if((prior_runs==0&&flow.runs()>0)||!flow.ready())
                blog(LOG_INFO,"[Sight/Cutout] SIGHT_LONGPIPE_FLOW_ADAPTIVE_20261126_N417 %s",flow.status().c_str());
        }else if(f->stateless_family.load()&&f->motion_aligned.load()&&retention>0.f){
#ifdef SIGHT_HAVE_DENSE_FLOW
            if(f->motion_local.load()){
                const auto start=Clock::now();
                const auto before=local_motion.runs(),accepted=local_motion.accepted();
                blended=history.apply_local(mask,rgb,w,h,retention,captured,local_motion);
                inference_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                ++f->local_frames;f->local_attempts+=local_motion.runs()-before;
                f->local_accepted+=local_motion.accepted()-accepted;
            }else
#endif
                blended=history.apply_aligned(mask,rgb,w,h,retention,captured);
        }else blended=history.apply(mask, rgb, w, h, retention);
        if (blended && !announced_history) {
            blog(LOG_INFO, "[Sight/U2Net] SIGHT_MATTE_HISTORY_20261117: %zu stable pixels blended", blended);
            announced_history = true;
        }

        const auto motion_sample = motion.update(rgb,w,h,source_w,source_h,captured);
        const auto [sw,sh]=capture_dimensions(w,h,SIGHT_MATTE_MAX_EDGE);
        if(w!=sw||h!=sh)resize_pixels(f,compact,size_t(sw)*sh);
        compact_sampler.prepare(mask,w,h,sw,sh,compact);
        const auto envelope=publish_framing?sight::matte_subject_bounds(compact.empty()?mask:compact,sw,sh,framing_threshold):std::optional<sight::FrameRect>{};

        // Inference only returns a small matte. Rendering later applies it to
        // the live original-resolution source entirely on the GPU, so no
        // low-resolution RGB frame is ever stretched into the final output.
        // Drop stale results if the user selected a different model mid-run.
        {
            std::lock_guard lock(f->input_mutex);
            if (generation != f->model_generation || !f->model_ready)
                continue;
            if(publish_framing&&framing_revision==f->framing_revision.load()&&f->matte_view==4&&
               obs_source_enabled(f->context)&&!obs_source_removed(f->context))
                sight::TrackingSignalBus::publish_matte(f->framing_channel,f->framing_publisher,
                    envelope,source_w,source_h,frame_source,captured);
            std::lock_guard out_lock(f->output_mutex);
            f->output_mask.swap(mask);f->shared_mask.swap(compact);
            f->shared_width=sw;f->shared_height=sh;
            f->raw_mask.swap(raw);frame.swap(f->input_rgba);
            f->output_generation=generation;++f->completed;
            f->output_revision=f->exact_static&&f->stateless_family&&retention==0.f&&!f->retention?revision:MatteRevision{};
            f->output_width = w;
            f->output_height = h;
            f->output_source_width = source_w;
            f->output_source_height = source_h;
            f->output_time = captured;
            f->output_sequence = ++matte_sequence;f->shared_candidate=f->output_sequence;
            f->output_motion = motion_sample;
            f->new_output = true;
            if(f->requested_family==lll::SegModelType::Longpipe)
                f->backend_status.detail=flow.detail(retention);
            if(flow.ready()){
                f->backend_status.detail+="; flow runs="+std::to_string(flow.runs());
                f->backend_status.detail+="; cuda warp runs="+std::to_string(flow.cuda_warp_runs());
                f->backend_status.detail+="; graph replays="+std::to_string(flow.graph_replays());
            }
            f->backend_status.health.record(true,inference_ms,Clock::now());
            accumulated_inference_ms += inference_ms;
            ++measured_frames;
            if (measured_frames == 8 && accumulated_inference_ms > 0) {
                const double avg_ms = accumulated_inference_ms / measured_frames;
                blog(LOG_INFO,
                     "[Sight/U2Net] Inference average: %.1f ms/frame (%.1f inference fps, first %u frames)",
                     avg_ms, 1000.0 / avg_ms, measured_frames);
            }
            if (!f->announced_first_frame) {
                blog(LOG_INFO, "[Sight/U2Net] First real subject matte: %ux%u", w, h);
                f->announced_first_frame = true;
            }
            f->wants_frame = true;
        }
    }
}

void read_matte_impl(void *data, calldata_t *params,bool timed)
{
    auto *f = static_cast<U2NetFilter *>(data);
    calldata_set_bool(params, "available", false);
    void *buffer = nullptr;
    long long max_age = 0, known_sequence = 0;
    if (!calldata_get_ptr(params,"snapshot",&buffer) || !buffer ||
        !calldata_get_int(params,"max_age_ms",&max_age) || max_age < 1 || max_age > 5000)
        return;
    calldata_get_int(params,"known_sequence",&known_sequence);
    auto *out = static_cast<sight_matte_v1 *>(buffer);
    if (out->abi_version != SIGHT_MATTE_ABI_V1 || out->struct_size != sizeof(*out))
        return;
    out->sequence = 0;
    if(obs_source_enabled(f->context))record_reader(f);
    // Never wait for a producer upload or a model change.
    auto* target=obs_filter_get_target(f->context);
    if(!target||!obs_filter_get_parent(f->context))return;
    const auto sw=obs_source_get_base_width(target),sh=obs_source_get_base_height(target);
    std::unique_lock lock(f->output_mutex, std::try_to_lock);
    if (!lock || !f->capture_target.matches(target) || !sw || !sh ||
        sw!=f->output_source_width || sh!=f->output_source_height || !f->model_ready || !obs_source_enabled(f->context) ||
        !f->output_sequence || f->output_generation!=f->model_generation || f->output_mask.empty() ||
        std::chrono::steady_clock::now() - f->output_time > std::chrono::milliseconds(max_age))
        return;
    const auto&pixels=f->shared_mask.empty()?f->output_mask:f->shared_mask;
    const auto count=size_t(f->shared_width)*f->shared_height;
    if (!count || f->shared_width>SIGHT_MATTE_MAX_EDGE || f->shared_height>SIGHT_MATTE_MAX_EDGE ||
        count != pixels.size() || count > SIGHT_MATTE_MAX_PIXELS)
        return;
    out->width = f->shared_width;
    out->height = f->shared_height;
    out->source_width = f->output_source_width;
    out->source_height = f->output_source_height;
    out->sequence = f->output_sequence;
    if (uint64_t(known_sequence) != out->sequence)
        std::memcpy(out->pixels,pixels.data(),count);
    if(timed){
        calldata_set_int(params,"capture_ns",std::chrono::duration_cast<std::chrono::nanoseconds>(f->output_time.time_since_epoch()).count());
        calldata_set_int(params,"stream_id",f->matte_stream);
        calldata_set_int(params,"generation",f->output_generation);
    }
    calldata_set_bool(params,"available",true);
}
void read_matte(void*data,calldata_t*params){read_matte_impl(data,params,false);}
void read_matte_timed(void*data,calldata_t*params){read_matte_impl(data,params,true);}

void read_motion(void *data, calldata_t *params)
{
    auto *f = static_cast<U2NetFilter *>(data);
    calldata_set_bool(params,"available",false);
    void *buffer=nullptr;
    long long max_age=0;
    if (!calldata_get_ptr(params,"snapshot",&buffer) || !buffer ||
        !calldata_get_int(params,"max_age_ms",&max_age) || max_age<1 || max_age>5000)
        return;
    auto *out=static_cast<sight_motion_v1 *>(buffer);
    if (out->abi_version!=SIGHT_MOTION_ABI_V1 || out->struct_size!=sizeof(*out)) return;
    out->sequence=0; out->energy=0.f;
    if(obs_source_enabled(f->context))record_reader(f);
    auto* target=obs_filter_get_target(f->context);
    if(!target||!obs_filter_get_parent(f->context))return;
    const auto sw=obs_source_get_base_width(target),sh=obs_source_get_base_height(target);
    std::unique_lock lock(f->output_mutex,std::try_to_lock);
    if (!lock || !f->capture_target.matches(target) || !sw || !sh ||
        sw!=f->output_source_width || sh!=f->output_source_height || !f->model_ready || !obs_source_enabled(f->context) ||
        !f->output_sequence || f->output_generation!=f->model_generation || !f->output_motion.valid ||
        std::chrono::steady_clock::now()-f->output_time>std::chrono::milliseconds(max_age))
        return;
    out->source_width=f->output_source_width;
    out->source_height=f->output_source_height;
    out->sequence=f->output_sequence;
    out->energy=f->output_motion.energy;
    out->reserved=0;
    calldata_set_bool(params,"available",true);
}

void release_shared_texture(U2NetFilter *f) { f->release_texture(); }

// Graphics ownership is required. Capture identity is retained weakly,
// so same-size reparenting cannot certify another source's analysis.
bool shared_target_valid(U2NetFilter *f,obs_source_t *parent)
{
    return parent&&obs_filter_get_target(f->context)==parent&&
        f->capture_target.matches(parent)&&
        f->matte_view==4&&f->stateless_family.load()&&obs_source_enabled(f->context)&&!obs_source_removed(f->context);
}

void prepare_matte_gpu(U2NetFilter *f)
{
    auto *parent=obs_filter_get_parent(f->context);
    if(f->shared_pinned||!shared_target_valid(f,parent))return;
    const auto sw=obs_source_get_base_width(parent),sh=obs_source_get_base_height(parent);
    const uint64_t policy=0;
    uint32_t w=0,h=0;uint64_t seq=0,gen=0,captured=0;
    {
        std::unique_lock in(f->input_mutex,std::try_to_lock);
        if(!in||!f->model_ready||f->load_requested||f->stopping)return;
        std::unique_lock out(f->output_mutex,std::try_to_lock);
        if(!out||!f->shared_candidate.load()||!f->output_sequence||f->output_generation!=f->model_generation||
           !sw||!sh||sw!=f->output_source_width||sh!=f->output_source_height||
           !f->shared_width||!f->shared_height||f->shared_width>SIGHT_MATTE_MAX_EDGE||
           f->shared_height>SIGHT_MATTE_MAX_EDGE||
           !lll::depth_result_recent(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()),uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(f->output_time.time_since_epoch()).count()),5000))return;
        w=f->shared_width;h=f->shared_height;seq=f->output_sequence;
        gen=f->output_generation;captured=uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(f->output_time.time_since_epoch()).count());
        const auto& pixels=f->shared_mask.empty()?f->output_mask:f->shared_mask;
        if(pixels.size()!=size_t(w)*h)return;
        if(!f->shared_texture||f->shared_sequence!=seq)
            f->shared_upload.assign(pixels.begin(),pixels.end());
    }
    if(!f->upload(w,h,seq))return;
    if(gen!=f->model_generation.load()||!f->model_ready||
       !shared_target_valid(f,parent)||obs_filter_get_parent(f->context)!=parent||
       obs_source_get_base_width(parent)!=sw||obs_source_get_base_height(parent)!=sh){
        f->shared_prepared=0;return;
    }
    f->shared_generation=gen;f->shared_capture_ms=captured;f->shared_policy=policy;
    f->shared_source_width=sw;f->shared_source_height=sh;f->shared_prepared=seq;
    if(f->shared_candidate.load()!=seq)f->shared_prepared=0;
}

void matte_gpu_tick(void *data,float)
{
    auto *f=static_cast<U2NetFilter*>(data);
    auto wanted=[&](){
        return f->matte_view==4&&f->stateless_family.load()&&obs_source_enabled(f->context)&&
            lll::depth_result_recent(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()),f->shared_requested_ms.load(),2000);
    };
    f->tick(wanted,[&]{prepare_matte_gpu(f);});
}

// The renderer only posts demand and borrows an already-prepared texture.
// No worker mutex, allocations, pixel copying or GPU upload here.
int acquire_matte_gpu(void *data,uint32_t age,sight_matte_gpu_view_v1 *view)
{
    auto *f=static_cast<U2NetFilter*>(data);
    if(!gs_get_context()||!view||view->abi_version!=SIGHT_MATTE_GPU_ABI_V1||view->struct_size!=sizeof(*view))return 0;
    view->texture=nullptr;view->sequence=0;
    auto *parent=obs_filter_get_parent(f->context);
    if(!shared_target_valid(f,parent)||!age||age>5000||f->shared_pinned)return 0;
    const auto now=uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    f->request(now);
    return f->acquire(now,age,f->model_generation.load(),0,
                      obs_source_get_base_width(parent),obs_source_get_base_height(parent),
                      f->model_ready.load(),*view)?1:0;
}

int acquire_matte_gpu_v2(void *data,uint32_t age,sight_gpu_map_view_v2 *view)
{
    auto *f=static_cast<U2NetFilter*>(data);
    if(!gs_get_context()||!view||view->abi_version!=SIGHT_GPU_MAP_ABI_V2||view->struct_size!=sizeof(*view))return 0;
    view->texture=nullptr;view->sequence=0;view->token=0;
    auto *parent=obs_filter_get_parent(f->context);
    if(!shared_target_valid(f,parent)||!age||age>5000||f->shared_exclusive)return 0;
    const auto now=uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    f->request(now);
    return f->acquire_shared(now,age,f->model_generation.load(),0,
                      obs_source_get_base_width(parent),obs_source_get_base_height(parent),
                      f->model_ready.load(),*view)?1:0;
}

void release_matte_gpu_v2(void *data,uint64_t token) { if(gs_get_context())static_cast<U2NetFilter*>(data)->release_shared(token); }

void release_matte_gpu(void *data)
{
    auto *f=static_cast<U2NetFilter*>(data);
    if(gs_get_context())f->release();
}

void buffer_stats(void* data,calldata_t*d){
    auto*f=static_cast<U2NetFilter*>(data);
    calldata_set_int(d,"captures",f->captures.load());calldata_set_int(d,"completed",f->completed.load());
    calldata_set_int(d,"growths",f->growths.load());calldata_set_int(d,"uploads",f->uploads.load());
    calldata_set_int(d,"source_draws",f->source_draws.load());calldata_set_int(d,"reused_draws",f->reused_draws.load());
    calldata_set_int(d,"exact_reuses",f->exact_reuses.load());
}

void framing_enable_changed(void* data,calldata_t*){
    auto* f=static_cast<U2NetFilter*>(data);
    std::lock_guard lock(f->input_mutex);
    ++f->framing_revision;
    sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);
}
void *create(obs_data_t *settings, obs_source_t *context)
{
    auto *f = new U2NetFilter;
    f->context = context;
    f->framing_channel=obs_data_get_string(settings,"matte_framing_channel");
    f->framing_threshold=uint8_t(std::clamp<int64_t>(obs_data_get_int(settings,"matte_framing_threshold"),1,255));
    signal_handler_connect(obs_source_get_signal_handler(context),"enable",framing_enable_changed,f);

    sight_backend::register_snapshot(context,f);
    f->treatment_mode = std::clamp(
        static_cast<int>(obs_data_get_int(settings, TREATMENT_MODE)), 0, MAX_TREATMENT);
    f->treatment_strength = std::clamp(
        static_cast<float>(obs_data_get_double(settings, TREATMENT_STRENGTH)), 0.0f, 1.0f);
    f->refine_edges = obs_data_get_bool(settings, REFINE_EDGES);
    f->reuse_source_draw=obs_data_get_bool(settings,"reuse_source_draw");
    f->matte_gamma = std::clamp(float(obs_data_get_double(settings, "matte_gamma")), .1f, 4.f);
    f->matte_low = std::clamp(float(obs_data_get_double(settings, "matte_low")), 0.f, .49f);
    f->matte_high = std::clamp(float(obs_data_get_double(settings, "matte_high")), .51f, 1.f);
    const float retention = std::clamp(float(obs_data_get_double(settings, "matte_retention")), 0.f, .9f);
    if (f->retention.exchange(retention) != retention)
        f->reset_history = true;
    f->motion_aligned=obs_data_get_bool(settings,"matte_motion_aligned");
    f->motion_local=obs_data_get_bool(settings,"matte_motion_local");
    f->matte_view = std::clamp(int(obs_data_get_int(settings, "matte_view")), 0, 4);
    f->exact_static=obs_data_get_bool(settings,"exact_static_matte");
    f->requested_family=model_family(settings);
    f->requested_flow=obs_data_get_string(settings,FLOW_PATH);
    f->device=requested_device(settings);
    const char *path = obs_data_get_string(settings, MODEL_PATH);
    if (path && *path) {
        f->requested_path = path;
        f->backend_status.request(path);
        f->load_requested = true;
        ++f->model_generation;
    }
    if (auto *procs = obs_source_get_proc_handler(context)) {
        proc_handler_add(procs,SIGHT_MATTE_GPU_DECL_V2,[](void *data,calldata_t *args){
            auto *p=static_cast<sight_gpu_map_provider_v2*>(calldata_ptr(args,"provider"));
            if(p&&p->abi_version==SIGHT_GPU_MAP_ABI_V2&&p->struct_size==sizeof(*p)){
                p->context=data;p->acquire=acquire_matte_gpu_v2;p->release=release_matte_gpu_v2;
            }
        },f);
        proc_handler_add(procs,SIGHT_MATTE_GPU_DECL_V1,[](void *data,calldata_t *args){
            auto *p=static_cast<sight_matte_gpu_provider_v1*>(calldata_ptr(args,"provider"));
            if(p&&p->abi_version==SIGHT_MATTE_GPU_ABI_V1&&p->struct_size==sizeof(*p)){
                p->context=data;p->acquire=acquire_matte_gpu;p->release=release_matte_gpu;
            }
        },f);
        proc_handler_add(procs,"void sight_matte_gpu_stats_v1(out int uploads, out int leases, out int active, out int bytes)",
            [](void *data,calldata_t *args){
                auto *f=static_cast<U2NetFilter*>(data);
                calldata_set_int(args,"uploads",f->shared_uploads.load());
                calldata_set_int(args,"leases",f->shared_leases.load());
                calldata_set_int(args,"active",f->shared_active.load());
                calldata_set_int(args,"bytes",f->shared_bytes.load());
            },f);
        proc_handler_add(procs,"void sight_matte_local_stats_v1(out int frames, out int attempts, out int accepted)",
            [](void *data,calldata_t *args){
                auto *f=static_cast<U2NetFilter*>(data);
                calldata_set_int(args,"frames",f->local_frames.load());
                calldata_set_int(args,"attempts",f->local_attempts.load());
                calldata_set_int(args,"accepted",f->local_accepted.load());
            },f);
        proc_handler_add(procs,"void sight_cutout_buffer_stats_v1(out int captures, out int completed, out int growths, out int uploads, out int source_draws, out int reused_draws, out int exact_reuses)",buffer_stats,f);
        proc_handler_add(procs,
            "void sight_matte_read_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, out bool available)",
            read_matte, f);
        proc_handler_add(procs,
            "void sight_matte_read_timed_v1(in int max_age_ms, in int known_sequence, in ptr snapshot, out int capture_ns, out int stream_id, out int generation, out bool available)",
            read_matte_timed,f);
        proc_handler_add(procs,
            "void sight_motion_read_v1(in int max_age_ms, in ptr snapshot, out bool available)",
            read_motion,f);
    }
    f->worker = std::thread(worker_main, f);
    if (f->load_requested)
        f->frame_cv.notify_one();
    return f;
}

void destroy(void *data)
{
    auto *f = static_cast<U2NetFilter *>(data);
    if (!f)
        return;
    {
        std::lock_guard lock(f->input_mutex);
        f->stopping = true;
    }
    f->frame_cv.notify_one();
    if (f->worker.joinable())
        f->worker.join();
    signal_handler_disconnect(obs_source_get_signal_handler(f->context),"enable",framing_enable_changed,f);
    sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);

    obs_enter_graphics();
    release_shared_texture(f);
    if (f->output_texture)
        gs_texture_destroy(f->output_texture);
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
    auto *f = static_cast<U2NetFilter *>(data);
    const char *path = obs_data_get_string(settings, MODEL_PATH);
    const std::string selected = path ? path : "";
    const auto family=model_family(settings);
    const auto device=requested_device(settings);
    const std::string flow_path=obs_data_get_string(settings,FLOW_PATH);
    f->treatment_mode = std::clamp(
        static_cast<int>(obs_data_get_int(settings, TREATMENT_MODE)), 0, MAX_TREATMENT);
    f->treatment_strength = std::clamp(
        static_cast<float>(obs_data_get_double(settings, TREATMENT_STRENGTH)), 0.0f, 1.0f);
    f->refine_edges = obs_data_get_bool(settings, REFINE_EDGES);
    f->reuse_source_draw=obs_data_get_bool(settings,"reuse_source_draw");
    f->matte_gamma = std::clamp(float(obs_data_get_double(settings, "matte_gamma")), .1f, 4.f);
    f->matte_low = std::clamp(float(obs_data_get_double(settings, "matte_low")), 0.f, .49f);
    f->matte_high = std::clamp(float(obs_data_get_double(settings, "matte_high")), .51f, 1.f);
    const float retention = std::clamp(float(obs_data_get_double(settings, "matte_retention")), 0.f, .9f);
    const int view=std::clamp(int(obs_data_get_int(settings,"matte_view")),0,4);
    const bool exact=obs_data_get_bool(settings,"exact_static_matte");
    {
        std::lock_guard lock(f->input_mutex);
        const std::string channel=obs_data_get_string(settings,"matte_framing_channel");
        const auto threshold=uint8_t(std::clamp<int64_t>(obs_data_get_int(settings,"matte_framing_threshold"),1,255));
        if(channel!=f->framing_channel||threshold!=f->framing_threshold||view!=f->matte_view.load()){
            ++f->framing_revision;
            sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);
            f->framing_channel=channel;f->framing_threshold=threshold;
        }
        const bool reload=selected!=f->requested_path||family!=f->requested_family||device!=f->device||flow_path!=f->requested_flow;
        const bool policy_changed=exact!=f->exact_static||
            ((exact||f->exact_static)&&(retention!=f->retention||view!=f->matte_view));
        if(f->retention.exchange(retention)!=retention)f->reset_history=true;
        if(f->motion_aligned.exchange(obs_data_get_bool(settings,"matte_motion_aligned"))!=obs_data_get_bool(settings,"matte_motion_aligned"))f->reset_history=true;
        if(f->motion_local.exchange(obs_data_get_bool(settings,"matte_motion_local"))!=obs_data_get_bool(settings,"matte_motion_local"))f->reset_history=true;
        f->matte_view=view;f->exact_static=exact;
        if(!reload&&!policy_changed)return;
        ++f->framing_revision;
        sight::TrackingSignalBus::withdraw(f->framing_channel,f->framing_publisher);
        if(reload||!f->model_ready){
            f->requested_path=selected;
            f->requested_family=family;
            f->requested_flow=flow_path;
            f->device=device;
            f->backend_status.request(selected);
            f->load_requested=true;
            f->model_ready=false;
            f->wants_frame=false;
        }else f->wants_frame=true;
        f->frame_pending = false;
        f->backend_status.health={};
        ++f->model_generation;
        f->announced_first_frame = false;
        f->reset_output_texture = true;
        std::lock_guard out_lock(f->output_mutex);
        f->new_output = false;
        f->output_mask.clear();
        f->shared_mask.clear();f->shared_width=f->shared_height=0;
        f->output_sequence=0;f->shared_candidate=0;f->shared_prepared=0;
        f->output_motion = {};
        f->raw_mask.clear();
    }
    f->frame_cv.notify_one();
}

void defaults(obs_data_t *settings)
{
    obs_data_set_default_string(settings, MODEL_PATH, "");
    obs_data_set_default_int(settings,MODEL_FAMILY,0);
    obs_data_set_default_int(settings,DEVICE,0);
    obs_data_set_default_string(settings,FLOW_PATH,"");
    obs_data_set_default_int(settings, TREATMENT_MODE, 0);
    obs_data_set_default_double(settings, TREATMENT_STRENGTH, 0.7);
    obs_data_set_default_bool(settings, REFINE_EDGES, false);
    obs_data_set_default_bool(settings,"reuse_source_draw",false);
    obs_data_set_default_double(settings, "matte_gamma", 1.);
    obs_data_set_default_double(settings, "matte_low", 0.);
    obs_data_set_default_double(settings, "matte_high", 1.);
    obs_data_set_default_double(settings, "matte_retention", 0.);
    obs_data_set_default_bool(settings,"matte_motion_aligned",false);
    obs_data_set_default_bool(settings,"matte_motion_local",false);
    obs_data_set_default_bool(settings,"exact_static_matte",false);
    obs_data_set_default_int(settings, "matte_view", 0);
    obs_data_set_default_string(settings,"matte_framing_channel","");
    obs_data_set_default_int(settings,"matte_framing_threshold",128);
}

// OBS uses the final obs_properties_add_path argument as the Browse dialog's
// initial directory. Prefer the selected model's folder when it still exists,
// otherwise use the persistent Sight model directory (not the source checkout).
std::string model_browser_directory(U2NetFilter *filter)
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
    const auto folder = model_browser_directory(static_cast<U2NetFilter *>(data));
    auto*family=obs_properties_add_list(p,MODEL_FAMILY,"Model family",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(family,"U²-Net / U²-NetP (general subjects)",0);
    obs_property_list_add_int(family,"MODNet (portrait matting)",1);
    obs_property_list_add_int(family,"Longpipe (portrait matting)",2);
    obs_property_t *path = obs_properties_add_path(
        p, MODEL_PATH, "Foreground / alpha model",
        OBS_PATH_FILE, "ONNX model (*.onnx)",
        folder.empty() ? nullptr : folder.c_str());
    sight_diagnostics::add<sight_diagnostics::Format::Onnx>(p,path);
    auto*device=obs_properties_add_list(p,DEVICE,"Inference device",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(device,"Auto (CUDA when available)",0);
    obs_property_list_add_int(device,"CPU",1);
    obs_property_list_add_int(device,"CUDA (required)",2);
    obs_property_set_long_description(device,
        "Choose per filter. CPU is useful for lightweight FP32 models. "
        "CUDA requires an initialized CUDA session; individual operators may still use CPU. "
        "The process-wide SIGHT_ONNX_DEVICE=cpu override disables CUDA. "
        "Changing device reloads the selected model. Failed loading passes through video.");
    auto*flow_picker=obs_properties_add_path(p,FLOW_PATH,"Longpipe optical flow (optional)",
        OBS_PATH_FILE,"ONNX model (*.onnx)",folder.empty()?nullptr:folder.c_str());
    obs_property_set_long_description(flow_picker,
        "Select the flow ONNX matching the refined matte’s tier and orientation. Refresh backend status after applying to see the expected pair. "
        "Fresh matting still runs each cycle; mismatched or failed flow falls back to ordinary stabilization.");
    obs_property_set_modified_callback(family,[](obs_properties_t*props,obs_property_t*,obs_data_t*settings){
        auto*field=obs_properties_get(props,FLOW_PATH);
        const bool visible=model_family(settings)==lll::SegModelType::Longpipe;
        const bool changed=obs_property_visible(field)!=visible;
        obs_property_set_visible(field,visible);return changed;
    });
    obs_property_set_visible(flow_picker,false);
    sight_backend::add(p,static_cast<U2NetFilter *>(data));
    obs_property_set_long_description(path,
        "Select the matching model family and local ONNX file. The default Cutout mode preserves "
        "the original behavior. No model or mask = passthrough.");
    obs_property_t *mode = obs_properties_add_list(p, TREATMENT_MODE,
        "Mask treatment", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(mode, "Cutout (transparent background)", 0);
    obs_property_list_add_int(mode, "Spotlight (desaturate background)", 1);
    obs_property_list_add_int(mode, "Warm subject (color treatment)", 2);
    obs_property_list_add_int(mode, "Soft subject edge glow", 3);
    obs_property_set_long_description(mode,
        "Use the selected model’s foreground mask to alter only the subject or surroundings. "
        "This detects foreground, not arbitrary prompt-selected objects or SAM3 tracking.");
    obs_properties_add_float_slider(p, TREATMENT_STRENGTH,
        "Treatment strength", 0.0, 1.0, 0.01);
    auto *refine = obs_properties_add_bool(p, REFINE_EDGES, "Edge-aware matte refinement");
    obs_property_set_long_description(refine,
        "Use source colors to guide mask upsampling. Optional GPU work; "
        "does not change the model or guarantee accurate hair detail.");
    auto* reuse=obs_properties_add_bool(p,"reuse_source_draw","Reuse full-resolution source draw");
    obs_property_set_long_description(reuse,"Optional: avoid a second source draw when analysis and source dimensions match. Nested/custom sources and downscaled captures keep the existing direct capture. Alpha compositing may differ; disable for exact legacy capture.");
    obs_properties_add_float_slider(p, "matte_gamma", "Matte gamma", .1, 4., .05);
    obs_properties_add_float_slider(p, "matte_low", "Background cutoff", 0., .49, .01);
    obs_properties_add_float_slider(p, "matte_high", "Foreground cutoff", .51, 1., .01);
    auto* exact=obs_properties_add_bool(p,"exact_static_matte","Reuse certified unchanged matte");
    obs_property_set_long_description(exact,"Opt-in U2Net with zero stabilization, direct opaque SDR revision source. Matte/motion readers restore real captures for five seconds; analysis-only mode always captures.");
    auto *retention = obs_properties_add_float_slider(p, "matte_retention", "Matte stabilization", 0., .9, .05);
    obs_property_set_long_description(retention,
        "Blend recent inference masks only where source color and alpha remain similar. "
        "Zero disables history. Higher values may lag during subtle motion.");
    auto* aligned=obs_properties_add_bool(p,"matte_motion_aligned","Motion-aligned stabilization (U2Net)");
    obs_property_set_long_description(aligned,"Requires nonzero matte stabilization. Bounded one-frame translation alignment; fresh inference remains authoritative.");
#ifdef SIGHT_HAVE_DENSE_FLOW
    auto* local=obs_properties_add_bool(p,"matte_motion_local","Local motion refinement (U2Net)");
    obs_property_set_long_description(local,"Requires motion-aligned stabilization and nonzero retention. Confidence-qualified local optical flow, without another model; adds CPU processing.");
#endif
    auto *view = obs_properties_add_list(p, "matte_view", "Diagnostic view",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(view, "Normal treatment", 0);
    obs_property_list_add_int(view, "Final matte", 1);
    obs_property_list_add_int(view, "Raw inference matte", 2);
    obs_property_list_add_int(view, "Stabilized matte", 3);
    obs_property_list_add_int(view, "Original source", 4);
    obs_property_set_long_description(view,
        "Changes this filter's actual video output. Select Normal treatment before streaming.");
    auto* channel=obs_properties_add_text(p,"matte_framing_channel","Framing channel (Original source view)",OBS_TEXT_DEFAULT);
    obs_property_set_long_description(channel,"In Original source view, publish foreground bounds for Auto Frame. Empty disables publication. No additional inference.");
    obs_properties_add_int_slider(p,"matte_framing_threshold","Framing foreground threshold",1,255,1);
    return p;
}

const char *name(void *)
{
    return "lll.sight Subject Cutout (U2Net)";
}

gs_texture_t* capture_full(U2NetFilter*f,obs_source_t*target,uint32_t w,uint32_t h){
    if(!f->full_resolution)f->full_resolution=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->full_resolution)return nullptr;
    gs_texrender_reset(f->full_resolution);
    if(!gs_texrender_begin(f->full_resolution,w,h))return nullptr;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(w),0,float(h),-100,100);
    struct vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
    sight_draw_analysis_source(target);++f->source_draws;
    gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->full_resolution);
    return gs_texrender_get_texture(f->full_resolution);
}

void render(void *data, gs_effect_t *)
{
    auto *f = static_cast<U2NetFilter *>(data);
    obs_source_t *target = obs_filter_get_target(f->context);
    if (!target || !obs_filter_get_parent(f->context)) {
        f->revision_client.reset();++f->revision_binding;f->certified=false;
        obs_source_skip_video_filter(f->context);
        return;
    }
    const uint32_t width = obs_source_get_base_width(target);
    const uint32_t height = obs_source_get_base_height(target);
    if (!width || !height) {
        f->revision_client.reset();++f->revision_binding;f->certified=false;
        obs_source_skip_video_filter(f->context);
        return;
    }
    if(!observe_matte_target(f,target,width,height)){
        obs_source_skip_video_filter(f->context);return;
    }
    if (f->reset_output_texture.exchange(false) && f->output_texture) {
        gs_texture_destroy(f->output_texture);
        f->output_texture = nullptr;
    }
    if (!f->matte_effect) {
        char *path = obs_module_file("sight-subject-matte.effect");
        if (path) {
            char *errors = nullptr;
            f->matte_effect = gs_effect_create_from_file(path, &errors);
            if (errors) {
                blog(LOG_ERROR, "[Sight/U2Net] Matte shader: %s", errors);
                bfree(errors);
            }
            bfree(path);
        }
        if (!f->matte_effect) {
            obs_source_skip_video_filter(f->context);
            return;
        }
    }
    const auto edge=f->capture_edge.load();
    const auto [pw, ph] = capture_dimensions(width, height,edge);

    const auto generation=f->model_generation.load();
    const int matte_view=f->matte_view.load();
    auto* parent=obs_filter_get_parent(f->context);
    const gs_color_space spaces[]={GS_CS_SRGB,GS_CS_SRGB_16F,GS_CS_709_EXTENDED};
    sight::interop::ContentRevision content;
    bool changed=false;
    if(f->exact_static&&f->stateless_family&&!f->retention&&matte_view!=4&&!live_reader(f)&&
       target==parent&&!gs_get_effect()&&gs_get_color_space()==GS_CS_SRGB&&
       obs_source_get_color_space(target,3,spaces)==GS_CS_SRGB){
        if(f->revision_client.bind(target,changed))content=f->revision_client.read_bound(target,width,height);
    }else{f->revision_client.reset();changed=f->certified;}
    if(changed||f->certified!=content.valid())++f->revision_binding;
    f->certified=content.valid();
    const MatteRevision current{f->revision_binding,content};
    auto exact_texture=[&](){
        return f->exact_static&&f->stateless_family&&!f->retention&&matte_view!=4&&!live_reader(f)&&
            f->model_ready&&f->shared_candidate.load()&&f->output_texture&&
            f->texture_generation==f->model_generation.load()&&f->texture_revision.matches(current);
    };
    bool pending=false;
    if(content.valid()&&!exact_texture()){
        std::unique_lock out(f->output_mutex,std::try_to_lock);
        pending=!out||(f->new_output&&f->output_generation==generation&&f->output_revision.matches(current)&&f->shared_candidate.load());
    }
    if(exact_texture())++f->exact_reuses;
    gs_texture_t* native_texture=nullptr;
    // Reuse the already-needed full-resolution draw for ordinary input
    // sources. Nested filters/custom draws retain their analysis behavior.
    const bool reusable=f->reuse_source_draw&&pw==width&&ph==height&&obs_source_get_type(target)==OBS_SOURCE_TYPE_INPUT&&
        !(obs_source_get_output_flags(target)&OBS_SOURCE_CUSTOM_DRAW)&&
        matte_view!=4&&f->output_texture&&f->texture_generation==generation;
    if (!exact_texture()&&!pending&&f->model_ready && f->wants_frame.exchange(false)) {
        const auto captured=std::chrono::steady_clock::now();
        const auto frame_framing_revision=f->framing_revision.load();
        const char* uuid=obs_source_get_uuid(parent);
        const auto frame_source=sight::source_identity(uuid?uuid:"");
        bool submitted = false;
        if(reusable)native_texture=capture_full(f,target,width,height);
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
                if(native_texture){
                    auto* effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
                    if(effect){
                        gs_effect_set_texture(gs_effect_get_param_by_name(effect,"image"),native_texture);
                        while(gs_effect_loop(effect,"Draw"))gs_draw_sprite(native_texture,0,width,height);
                        ++f->reused_draws;
                    }else{sight_draw_analysis_source(target);++f->source_draws;}
                }else if(content.valid()){obs_source_skip_video_filter(f->context);++f->source_draws;}
                else{sight_draw_analysis_source(target);++f->source_draws;}
                gs_blend_state_pop();
                gs_matrix_pop();
                gs_projection_pop();
                gs_texrender_end(f->capture);

                gs_texture_t *tex = gs_texrender_get_texture(f->capture);
                if (tex) {
                    gs_stage_texture(f->stage, tex);
                    uint8_t *pixels = nullptr;
                    uint32_t pitch = 0;
                    if (gs_stagesurface_map(f->stage, &pixels, &pitch)) {
                        if (pitch >= pw * 4) {
                            auto& frame=f->capture_scratch;
                            resize_pixels(f,frame,size_t(pw)*ph*4);
                            for(uint32_t y=0;y<ph;++y)
                                std::memcpy(frame.data()+size_t(y)*pw*4,pixels+size_t(y)*pitch,pw*4);
                            MatteRevision tag{};
                            if(content.valid()&&obs_filter_get_target(f->context)==target&&
                               obs_filter_get_parent(f->context)==parent&&f->revision_client.read_bound(target,width,height)==content)tag=current;
                            submitted=try_submit(f,generation,edge,pw,ph,width,height,captured,tag,frame_source,frame_framing_revision);
                        }
                        gs_stagesurface_unmap(f->stage);
                    }
                }
            }
        }
        // If capture failed, retry on the next OBS render. A successful
        // submission can only be rearmed after inference finishes.
        if(!submitted)rearm_capture(f,generation);
    }

    // Analysis-only mode publishes worker results without uploading/rendering
    // the treatment, and is safe to place among other analysis-only filters.
    if(matte_view==4){obs_source_skip_video_filter(f->context);return;}
    const bool want_raw=matte_view==2;
    uint32_t mw=0,mh=0;uint64_t output_gen=0;
    if(try_copy_matte(f,want_raw,mw,mh,output_gen)&&output_gen==f->model_generation){
        if(!f->output_texture||gs_texture_get_width(f->output_texture)!=mw||
           gs_texture_get_height(f->output_texture)!=mh){
            if(f->output_texture)gs_texture_destroy(f->output_texture);
            f->output_texture=gs_texture_create(mw,mh,GS_R8,1,nullptr,GS_DYNAMIC);
        }
        if(f->output_texture){
            gs_texture_set_image(f->output_texture,f->upload_scratch.data(),mw,false);
            f->uploaded_raw=want_raw;f->texture_generation=output_gen;f->texture_revision=f->upload_revision;++f->uploads;
        }
    }
    const bool exact_current=exact_texture()&&obs_filter_get_target(f->context)==target&&
        obs_filter_get_parent(f->context)==parent&&f->revision_client.read_bound(target,width,height)==content;
    if(!f->model_ready||!f->output_texture||f->texture_generation!=f->model_generation||(content.valid()&&!exact_current)){
        obs_source_skip_video_filter(f->context);return;
    }
    if(!native_texture)native_texture=capture_full(f,target,width,height);
    if(!native_texture){obs_source_skip_video_filter(f->context);return;}

    gs_eparam_t *source_param = gs_effect_get_param_by_name(f->matte_effect, "original_frame");
    gs_eparam_t *mask_param = gs_effect_get_param_by_name(f->matte_effect, "segmentation_mask");
    gs_eparam_t *mode_param = gs_effect_get_param_by_name(f->matte_effect, "treatment_mode");
    gs_eparam_t *strength_param = gs_effect_get_param_by_name(f->matte_effect, "treatment_strength");
    gs_eparam_t *texel_param = gs_effect_get_param_by_name(f->matte_effect, "mask_texel");
    gs_eparam_t *refine_param = gs_effect_get_param_by_name(f->matte_effect, "refine_edges");
    auto *gamma_param = gs_effect_get_param_by_name(f->matte_effect, "matte_gamma");
    auto *low_param = gs_effect_get_param_by_name(f->matte_effect, "matte_low");
    auto *high_param = gs_effect_get_param_by_name(f->matte_effect, "matte_high");
    auto *view_param = gs_effect_get_param_by_name(f->matte_effect, "matte_view");
    if (!gamma_param || !low_param || !high_param || !view_param ||
        !native_texture || !source_param || !mask_param || !mode_param ||
        !strength_param || !texel_param || !refine_param) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    if(!f->model_ready||f->texture_generation!=f->model_generation){
        obs_source_skip_video_filter(f->context);return;
    }
    gs_effect_set_texture(source_param, native_texture);
    gs_effect_set_texture(mask_param, f->output_texture);
    gs_effect_set_int(mode_param, f->treatment_mode.load());
    gs_effect_set_float(strength_param, f->treatment_strength.load());
    struct vec2 texel = {1.0f / gs_texture_get_width(f->output_texture), 1.0f / gs_texture_get_height(f->output_texture)};
    gs_effect_set_vec2(texel_param, &texel);
    const bool refine = f->refine_edges.load();
    gs_effect_set_bool(refine_param, refine);
    const float gamma = f->matte_gamma.load(), low = f->matte_low.load(), high = f->matte_high.load();
    gs_effect_set_float(gamma_param, gamma);
    gs_effect_set_float(low_param, low);
    gs_effect_set_float(high_param, high);
    gs_effect_set_int(view_param, matte_view);
    if (!f->announced_calibration && (gamma != 1.f || low != 0.f || high != 1.f || matte_view != 0)) {
        f->announced_calibration = true;
        blog(LOG_INFO, "[Sight/U2Net] SIGHT_MATTE_CALIBRATION_20261117: native controls active");
    }
    if (refine && !f->announced_refinement) {
        blog(LOG_INFO, "[Sight/U2Net] SIGHT_EDGE_MATTE_REFINEMENT_20261117: active native shader");
        f->announced_refinement = true;
    }
    while (gs_effect_loop(f->matte_effect, "Draw"))
        gs_draw_sprite(native_texture, 0, width, height);
}
} // namespace

// A distinct persistent OBS filter ID. Does not overwrite Portrait Sketch.
struct obs_source_info sight_u2net_filter_info = {
    .id = "lll.sight.u2net_filter",
    .type = OBS_SOURCE_TYPE_FILTER,
    .output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name = name,
    .create = create,
    .destroy = destroy,
    .get_defaults = defaults,
    .get_properties = properties,
    .update = update,
    .video_tick = matte_gpu_tick,
    .video_render = render,
};
