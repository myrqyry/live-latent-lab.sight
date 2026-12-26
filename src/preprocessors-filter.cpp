#include "common/preferences.hpp"
#include <obs-module.h>
#include <callback/proc.h>
#include <graphics/graphics.h>
#include <util/bmem.h>

#include "core/preprocessors_processor.hpp"
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
#include "core/camera_geometry.hpp"
#include "core/sight_stereo_metric_v1.h"
#endif
#ifdef SIGHT_HAVE_DENSE_FLOW
#include "core/temporal_denoise.hpp"
#endif
#include "common/interop/revision_client.hpp"
#include "common/interop/gpu_frame_client.hpp"
#include "core/depth_backend.hpp"
#include <graphics/vec4.h>
#include "core/onnx_teed_processor.hpp"
#include "core/relay_edge_processor.hpp"
#include "core/onnx_pidinet_processor.hpp"
#include "core/onnx_hed_processor.hpp"
#include "core/face_control_map.hpp"
#ifdef SIGHT_HAVE_RTMW
#include "core/rtmw_tracker.hpp"
#include "core/wholebody_control_map.hpp"
#endif
#ifdef SIGHT_HAVE_MOGE
#include "core/moge_normal_processor.hpp"
#include "common/backend-status.hpp"
#include <graphics/vec3.h>
#endif
#include "core/holistic_runtime_discovery.hpp"
#include "core/pidinet_scribble.hpp"
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>


namespace {
constexpr const char *kMode = "mode_id";
constexpr uint64_t kMaxOutputAgeMs = 2500;

struct RevisionTag {
    uint64_t binding=0;
    sight::interop::ContentRevision content{};
    bool matches(const RevisionTag& other)const {
        return binding&&binding==other.binding&&content.valid()&&content==other.content;
    }
};
#ifdef SIGHT_HAVE_MOGE
struct RelightControls {
    bool enabled=false;
    float strength=.75f,azimuth=0.f,elevation=25.f,ambient=.65f,intensity=.7f;
};
#endif
struct Filter {
    obs_source_t *source = nullptr;
    gs_texrender_t *capture = nullptr;
    gs_stagesurf_t *stage = nullptr;
    gs_texture_t *output_texture = nullptr;
#ifdef SIGHT_HAVE_MOGE
    gs_effect_t *relight_effect=nullptr;
    RelightControls relight;
    std::atomic<bool> relight_enabled{false};
#endif
    uint32_t stage_w = 0, stage_h = 0;

    std::mutex input_mutex;
    std::condition_variable input_ready;
    std::thread worker;
    std::atomic<bool> stopping{false};
    bool frame_queued = false;
    bool capture_in_flight = false;
    std::atomic<uint64_t> generation{1};
    uint64_t cancelled_capture=0,texture_generation=0;
    std::chrono::steady_clock::time_point texture_when{},texture_captured{},upload_captured{};
    sight::interop::RevisionClient revision_client;
    sight::interop::GpuFrameClient gpu_frame_client;
    uint64_t revision_binding=1;
    bool certified=false;
    uint64_t content_generation=0;
    sight::interop::CaptureSource capture_target,capture_parent;
    std::chrono::steady_clock::time_point incoming_when{};
    std::atomic<bool> temporal_mode{false},stereo_mode{false};
    std::atomic<uint64_t> live_binding{0};
    std::atomic<uint64_t> temporal_reused{0};
    std::atomic<uint64_t> stereo_valid{0};
    std::atomic<bool> camera_accepted{false};
    RevisionTag incoming_revision,output_revision,upload_revision,texture_revision;
    std::atomic<uint64_t> exact_reuses{0};
    std::vector<uint8_t> capture_scratch,upload_scratch;
    std::atomic<uint64_t> growths{0},uploads{0};
    std::string mode_id = "off";
    std::string camera_profile_path,stereo_profile_path;
    std::string depth_model_path;
    std::string teed_model_path,teed_relay_pairing;
    bool teed_relay=false;
    std::atomic<int> teed_relay_status{0};
    std::atomic<uint64_t> teed_relay_completed{0};
    std::string pidinet_model_path;
    std::string hed_model_path;
    std::string face_model_path,face_runtime_path;
#ifdef SIGHT_HAVE_RTMW
    std::string rtmw_model_path,rtmw_detector_path;
#endif
#ifdef SIGHT_HAVE_MOGE
    std::string moge_model_path,moge_status;
#endif
    int hed_resolution = 256;
    bool hed_safe = false;
    int pidinet_resolution = 256;
    bool pidinet_safe = false;
    int teed_resolution = 256;
    int teed_safe_steps = 2;
    preprocessors::Settings settings;
    uint32_t incoming_w = 0, incoming_h = 0;
    std::vector<uint8_t> incoming;
    std::atomic<uint64_t> captures{0}, completed{0}, skipped{0}, failed{0};
    std::atomic<uint64_t> depth_completed{0}, teed_completed{0}, pidinet_completed{0};
    std::atomic<uint64_t> hed_completed{0};
    std::atomic<bool> clear_gpu_output{false};

    std::mutex output_mutex;
    uint32_t output_w = 0, output_h = 0;
    uint64_t output_generation = 0;
    std::chrono::steady_clock::time_point output_when{},output_captured{};
    bool upload_due = false;
    std::vector<uint8_t> output_pixels;
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
    sight::interop::CaptureSource incoming_target,incoming_parent,metric_target,metric_parent;
    cv::Mat metric_meters;
    uint64_t metric_sequence=0,metric_generation=0,metric_binding=0;
    uint32_t metric_pair_w=0,metric_pair_h=0;
    std::chrono::steady_clock::time_point metric_when{};
#endif
};

uint64_t millis_since(std::chrono::steady_clock::time_point moment)
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - moment).count());
}

// Worker-owned storage reused across model modes. Preserve OpenCV's
// interpolation and color-conversion semantics exactly.
struct Workspace {
    cv::Mat resized,channels,full;
    std::vector<uint8_t> gray;
};
void resize_pixels(Filter*f,std::vector<uint8_t>&v,size_t n){
    if(v.capacity()<n)++f->growths;
    v.resize(n);
}
bool try_submit(Filter*f,uint64_t generation,uint32_t w,uint32_t h,
                const RevisionTag& revision,std::chrono::steady_clock::time_point captured){
    std::unique_lock lock(f->input_mutex,std::try_to_lock);
    if(!lock||generation!=f->generation||f->stopping||!f->capture_in_flight||f->frame_queued||
        f->capture_scratch.size()!=size_t(w)*h*4)return false;
    f->capture_scratch.swap(f->incoming);
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
    f->incoming_target=f->capture_target;f->incoming_parent=f->capture_parent;
#endif
    f->incoming_w=w;f->incoming_h=h;f->incoming_revision=revision;f->incoming_when=captured;f->frame_queued=true;++f->captures;
    lock.unlock();f->input_ready.notify_one();return true;
}
bool try_take_output(Filter*f,uint32_t&w,uint32_t&h,uint64_t&generation,std::chrono::steady_clock::time_point&when){
    std::unique_lock lock(f->output_mutex,std::try_to_lock);
    if(!lock||!f->upload_due||f->output_generation!=f->generation||
        f->output_when.time_since_epoch().count()==0||millis_since(f->output_when)>kMaxOutputAgeMs||
        f->output_pixels.empty()||f->output_pixels.size()!=size_t(f->output_w)*f->output_h*4)return false;
    f->upload_scratch.swap(f->output_pixels);
    w=f->output_w;h=f->output_h;generation=f->output_generation;when=f->output_when;
    f->upload_captured=f->output_captured;
    f->upload_revision=f->output_revision;f->upload_due=false;return true;
}

// Reuse Sight's validated ONNX Depth Anything V2 backend. Only RGBA->RGB
// conversion, divisible-by-14 sizing and full-resolution grayscale output
// belong here; there is no synthetic image fallback or external service.
bool depth_from_rgba(lll::DepthBackend &processor,
                     const std::vector<uint8_t> &input,
                     uint32_t w, uint32_t h, std::vector<uint8_t> &output, Workspace& work,
                     const lll::DepthBackend::Cancel& cancel)
{
    if (!processor.ready() || w < 14 || h < 14 ||
        input.size() != static_cast<size_t>(w) * h * 4)
        return false;
    constexpr int edge = 392;
    const float scale = float(edge) / float(std::max(w,h));
    const auto dim = [&](uint32_t value) {
        return std::clamp(
            static_cast<int>(std::round(float(value) * scale / 14.f)) * 14,
            14, edge);
    };
    const int input_w = dim(w), input_h = dim(h);
    cv::Mat src(static_cast<int>(h),static_cast<int>(w),CV_8UC4,
                const_cast<uint8_t *>(input.data()));
    auto& resized=work.resized;auto& rgb=work.channels;
    cv::resize(src, resized, cv::Size(input_w,input_h), 0, 0,
               scale < 1.f ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_RGBA2RGB);
    auto& depth=work.gray;
    if (!processor.estimate(rgb.data,input_w,input_h,depth,cancel) ||
        depth.size() != size_t(input_w)*input_h)
        return false;
    cv::Mat depth_map(input_h, input_w, CV_8UC1, depth.data());
    auto& full=work.full;
    cv::resize(depth_map,full,cv::Size(int(w),int(h)),0,0,cv::INTER_LINEAR);
    output.resize(input.size());
    auto& next=output;
    for (size_t i = 0; i < size_t(w)*h; ++i) {
        const uint8_t d = full.data[i];
        next[i*4]=next[i*4+1]=next[i*4+2]=d;
        next[i*4+3]=input[i*4+3];
    }
    return true;
}

// The actual TEED ONNX detector uses raw RGB8 values (0..255), four
// float32 edge maps, sigmoid and safe-step quantization. Both model execution
// and resizing happen on the worker; the OBS render thread only sees pixels.
template<class Processor>
bool teed_from_rgba(Processor &processor,
                    const std::vector<uint8_t> &input, uint32_t w, uint32_t h,
                    int resolution, int safe_steps, std::vector<uint8_t> &output, Workspace& work)
{
    if (!processor.ready() || w < 8 || h < 8 ||
        input.size() != size_t(w) * h * 4)
        return false;
    const float scale = float(resolution) / float(std::max(w, h));
    const auto dim = [&](uint32_t v) {
        return std::clamp(
            int(std::round(float(v) * scale / 8.f)) * 8, 8, 1024);
    };
    const int in_w = dim(w), in_h = dim(h);
    cv::Mat source(int(h), int(w), CV_8UC4,
                   const_cast<uint8_t *>(input.data()));
    auto& resized=work.resized;auto& rgb=work.channels;
    cv::resize(source, resized, cv::Size(in_w, in_h), 0, 0,
               scale < 1.f ? cv::INTER_AREA : cv::INTER_CUBIC);
    cv::cvtColor(resized, rgb, cv::COLOR_RGBA2RGB);
    auto& gray=work.gray;
    if (!processor.estimate(rgb.data, uint32_t(in_w), uint32_t(in_h),
                            uint32_t(safe_steps), gray) ||
        gray.size() != size_t(in_w) * in_h)
        return false;
    cv::Mat result(in_h, in_w, CV_8UC1, gray.data());
    auto& full=work.full;
    cv::resize(result, full, cv::Size(int(w), int(h)), 0, 0, cv::INTER_LINEAR);
    output.resize(input.size());
    auto& next=output;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        const auto value = full.data[i];
        next[4 * i] = next[4 * i + 1] = next[4 * i + 2] = value;
        next[4 * i + 3] = input[4 * i + 3];
    }
    return true;
}

// PiDiNet's actual local model expects BGR float32 normalized by 255,
// not TEED's raw RGB. Preserve source alpha and return full-size edges.
template<class Processor>
bool pidinet_from_rgba(Processor &processor,
                       const std::vector<uint8_t> &input, uint32_t w, uint32_t h,
                       int resolution, bool safe, bool scribble,
                       std::vector<uint8_t> &output, Workspace& work, bool phone=false)
{
    if (!processor.ready() || w < 8 || h < 8 ||
        input.size() != size_t(w) * h * 4)
        return false;
    const float scale = float(resolution) / float(std::max(w, h));
    const auto dim = [&](uint32_t v) {
        return std::clamp(
            int(std::round(float(v) * scale / 8.f)) * 8, 8, phone?512:1024);
    };
    const int in_w = dim(w), in_h = dim(h);
    cv::Mat source(int(h), int(w), CV_8UC4,
                   const_cast<uint8_t *>(input.data()));
    auto& resized=work.resized;auto& bgr=work.channels;
    cv::resize(source, resized, cv::Size(in_w, in_h), 0, 0,
               scale < 1.f ? cv::INTER_AREA : cv::INTER_CUBIC);
    cv::cvtColor(resized, bgr, phone?cv::COLOR_RGBA2RGB:cv::COLOR_RGBA2BGR);
    auto& gray=work.gray;
    if (!processor.estimate(bgr.data, uint32_t(in_w), uint32_t(in_h),
                            safe, gray) || gray.size() != size_t(in_w) * in_h)
        return false;
    if (scribble && !lll::pidinet_scribble_edges(
            gray, uint32_t(in_w), uint32_t(in_h)))
        return false;
    cv::Mat result(in_h, in_w, CV_8UC1, gray.data());
    auto& full=work.full;
    cv::resize(result, full, cv::Size(int(w), int(h)), 0, 0, cv::INTER_LINEAR);
    output.resize(input.size());
    auto& next=output;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        const auto value = full.data[i];
        next[4 * i] = next[4 * i + 1] = next[4 * i + 2] = value;
        next[4 * i + 3] = input[4 * i + 3];
    }
    return true;
}

// Actual HED has five multiscale neural edge projections. All resizing,
// ONNX execution, sigmoid and optional directional scribble NMS stay on the
// bounded worker. Native Sight graphics code only uploads finished RGBA.
bool hed_from_rgba(lll::OnnxHedProcessor &processor,
                   const std::vector<uint8_t> &input, uint32_t w, uint32_t h,
                   int resolution, bool safe, bool scribble,
                   std::vector<uint8_t> &output, Workspace& work)
{
    if (!processor.ready() || w < 16 || h < 16 ||
        input.size() != size_t(w) * h * 4)
        return false;
    const float scale = float(resolution) / float(std::max(w, h));
    const auto dim = [&](uint32_t v) {
        return std::clamp(int(std::round(float(v) * scale / 16.f)) * 16, 16, 1024);
    };
    const int in_w = dim(w), in_h = dim(h);
    cv::Mat source(int(h), int(w), CV_8UC4,
                   const_cast<uint8_t *>(input.data()));
    auto& resized=work.resized;auto& rgb=work.channels;
    cv::resize(source, resized, cv::Size(in_w, in_h), 0, 0,
               scale < 1.f ? cv::INTER_AREA : cv::INTER_CUBIC);
    cv::cvtColor(resized, rgb, cv::COLOR_RGBA2RGB);
    auto& gray=work.gray;
    if (!processor.estimate(rgb.data, uint32_t(in_w), uint32_t(in_h),
                            safe, gray) ||
        gray.size() != size_t(in_w) * in_h)
        return false;
    if (scribble && !lll::pidinet_scribble_edges(
            gray, uint32_t(in_w), uint32_t(in_h)))
        return false;
    cv::Mat result(in_h, in_w, CV_8UC1, gray.data());
    auto& full=work.full;
    cv::resize(result, full, cv::Size(int(w), int(h)), 0, 0, cv::INTER_LINEAR);
    output.resize(input.size());
    auto& next=output;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        const uint8_t value = full.data[i];
        next[4 * i] = next[4 * i + 1] = next[4 * i + 2] = value;
        next[4 * i + 3] = input[4 * i + 3];
    }
    return true;
}

bool face_from_rgba(sight::TasksTracker& tracker,const std::vector<uint8_t>& input,
                    uint32_t w,uint32_t h,int64_t& timestamp,std::vector<uint8_t>& result)
{
    if(!tracker.ready()||!w||!h||w>8192||h>8192||input.size()!=size_t(w)*h*4)return false;
    try{
        cv::Mat source(int(h),int(w),CV_8UC4,const_cast<uint8_t*>(input.data())),resized;
        const double scale=std::min(1.0,512.0/std::max(w,h));
        cv::resize(source,resized,cv::Size(std::max(1,int(std::lround(w*scale))),
                    std::max(1,int(std::lround(h*scale)))),0,0,cv::INTER_AREA);
        sight::TrackingData landmarks;
        const auto now=std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        timestamp=std::max(timestamp+1,int64_t(now));
        if(!tracker.detect(resized.data,uint32_t(resized.cols),uint32_t(resized.rows),timestamp,landmarks))return false;
        return sight::face_control_map(input,w,h,landmarks,result);
    }catch(const std::exception&){return false;}
}

void worker_main(Filter *filter)
{
    lll::DepthBackend depth_processor;
    std::string loaded_path;
    uint64_t last_attempt_generation = 0;
    lll::OnnxTeedProcessor teed_processor;
    lll::RelayEdgeProcessor relay_teed;
    uint64_t relay_teed_generation=0;
    std::string relay_error;
    std::string teed_loaded_path;
    uint64_t teed_last_attempt_generation = 0;
    lll::OnnxPidiNetProcessor pidinet_processor;
    std::string pidinet_loaded_path;
    uint64_t pidinet_last_attempt_generation = 0;
    lll::OnnxHedProcessor hed_processor;
    std::string hed_loaded_path;
    uint64_t hed_last_attempt_generation = 0;
    sight::TasksTracker face_tracker;
    uint64_t face_generation=0;
    int64_t face_timestamp=-1;
#ifdef SIGHT_HAVE_RTMW
    std::unique_ptr<sight::RtmwTracker> pose_tracker;
    uint64_t pose_generation=0;
#endif
#ifdef SIGHT_HAVE_MOGE
    std::unique_ptr<sight::MogeNormalProcessor> normals;
    uint64_t normals_generation=0;
#endif
    Workspace work;
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
    sight::CameraProfile camera_profile;
    sight::LensCorrector lens;
    sight::StereoDepth stereo;
    sight::StereoRectifier rectifier;
    sight::StereoProfile stereo_profile;
    uint64_t stereo_attempt=0;
    bool stereo_ready=false;
    cv::Mat rectified;
    uint64_t camera_attempt=0;
    bool camera_ready=false;
    cv::Mat camera_output;
#endif
#ifdef SIGHT_HAVE_DENSE_FLOW
    sight::TemporalDenoise temporal;
#endif
    std::vector<uint8_t> input,result;
    for (;;) {
        std::string mode;
        preprocessors::Settings settings;
        std::string depth_model_path, teed_model_path, pidinet_model_path,teed_relay_pairing;
        bool teed_relay=false;
        std::string hed_model_path,camera_profile_path,stereo_profile_path,face_model_path,face_runtime_path;
#ifdef SIGHT_HAVE_RTMW
        std::string pose_model_path,pose_detector_path;
#endif
#ifdef SIGHT_HAVE_MOGE
        std::string normals_model_path;
#endif
        int hed_resolution = 256;
        bool hed_safe = false;
        int teed_resolution = 256, teed_safe_steps = 2;
        int pidinet_resolution = 256;
        bool pidinet_safe = false;
        uint32_t width = 0, height = 0;
        uint64_t request_generation = 0;
        RevisionTag request_revision;
        std::chrono::steady_clock::time_point request_when;
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
        sight::interop::CaptureSource request_target,request_parent;
        cv::Mat metric_result;
#endif
        {
            std::unique_lock lock(filter->input_mutex);
#ifdef SIGHT_HAVE_RTMW
            auto retire_pose=[&]{return pose_tracker && (filter->mode_id!="rtmw_pose" || pose_generation!=filter->generation);};
#endif
#ifdef SIGHT_HAVE_MOGE
            auto retire_normals=[&]{return normals && (filter->mode_id!="normal_moge2" || normals_generation!=filter->generation);};
#endif
            auto retire_depth=[&]{
                return depth_processor.native_ready()&&(filter->mode_id!="depth_anything_v2"||
                       filter->depth_model_path!=loaded_path);
            };
            filter->input_ready.wait(lock, [&] {
                return filter->stopping || filter->frame_queued || retire_depth()
#ifdef SIGHT_HAVE_RTMW
                    || retire_pose()
#endif
#ifdef SIGHT_HAVE_MOGE
                    || retire_normals()
#endif
                    ;
            });
            if (filter->stopping) return;
            bool release_pose=false,release_normals=false;
#ifdef SIGHT_HAVE_RTMW
            release_pose=retire_pose();
#endif
#ifdef SIGHT_HAVE_MOGE
            release_normals=retire_normals();
#endif
            const bool release_depth=retire_depth();
            if(release_pose||release_normals||release_depth){
                lock.unlock();
                if(release_depth){depth_processor.release_native();loaded_path.clear();}
#ifdef SIGHT_HAVE_RTMW
                if(release_pose)pose_tracker.reset();
#endif
#ifdef SIGHT_HAVE_MOGE
                if(release_normals)normals.reset();
#endif
                continue;
            }
            input.swap(filter->incoming);
            width = filter->incoming_w;
            height = filter->incoming_h;
            mode = filter->mode_id;
            settings = filter->settings;
            depth_model_path = filter->depth_model_path;
            teed_model_path = filter->teed_model_path;
            teed_relay=filter->teed_relay;teed_relay_pairing=filter->teed_relay_pairing;
            teed_resolution = filter->teed_resolution;
            teed_safe_steps = filter->teed_safe_steps;
            pidinet_model_path = filter->pidinet_model_path;
            pidinet_resolution = filter->pidinet_resolution;
            pidinet_safe = filter->pidinet_safe;
            camera_profile_path=filter->camera_profile_path;
            stereo_profile_path=filter->stereo_profile_path;
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
            request_target=filter->incoming_target;request_parent=filter->incoming_parent;
#endif
            hed_model_path = filter->hed_model_path;
            face_model_path=filter->face_model_path;face_runtime_path=filter->face_runtime_path;
#ifdef SIGHT_HAVE_RTMW
            pose_model_path=filter->rtmw_model_path;
            pose_detector_path=filter->rtmw_detector_path;
#endif
#ifdef SIGHT_HAVE_MOGE
            normals_model_path=filter->moge_model_path;
#endif
            hed_resolution = filter->hed_resolution;
            hed_safe = filter->hed_safe;
            request_generation = filter->generation;
            request_revision=filter->incoming_revision;
            request_when=filter->incoming_when;
            filter->frame_queued = false;
        }
        const auto old_capacity=result.capacity();
        bool valid = false;
        const bool relay_edge=teed_relay&&(mode=="teed"||mode=="pidinet"||mode=="scribble_pidinet");
        if(!relay_edge&&relay_teed_generation){relay_teed.reset();relay_teed_generation=0;}
        if(mode!="mediapipe_face"&&face_tracker.ready()){face_tracker.unload();face_generation=0;}
        uint64_t reused=0,stereo_pixels=0;
        bool camera_accepted=false;
#ifdef SIGHT_HAVE_DENSE_FLOW
        if(mode!="temporal_denoise")temporal.reset();
#endif
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
        if(mode=="lens_correction"||mode=="stereo_depth"){
            cv::Mat rgba(int(height),int(width),CV_8UC4,input.data());
            if(mode=="lens_correction"){
                if(camera_attempt!=request_generation){
                    camera_attempt=request_generation;
                    try{camera_ready=sight::load_camera_profile(std::filesystem::u8path(camera_profile_path),camera_profile);}
                    catch(const std::exception&){camera_ready=false;}
                    if(!camera_ready&&settings.lens_strength>0)
                        blog(LOG_WARNING,"[Sight/Preprocessors] Lens profile rejected; using current input");
                }
                valid=(settings.lens_strength==0||camera_ready)&&lens.process(rgba,camera_profile,settings.lens_strength,settings.lens_zoom,camera_output);
            }else{
                sight::StereoDepth::Settings cfg{settings.stereo_search,settings.stereo_metric,settings.stereo_focal,
                    settings.stereo_baseline,settings.stereo_near,settings.stereo_far};
                const cv::Mat* pair=&rgba;
                bool geometry=true;
                if(!stereo_profile_path.empty()){
                    if(stereo_attempt!=request_generation){
                        stereo_attempt=request_generation;
                        try{stereo_ready=sight::load_stereo_profile(std::filesystem::u8path(stereo_profile_path),stereo_profile);}
                        catch(const std::exception&){stereo_ready=false;}
                        if(!stereo_ready)blog(LOG_WARNING,"[Sight/Preprocessors] Stereo profile rejected; using current input");
                    }
                    geometry=stereo_ready&&rectifier.process(rgba,stereo_profile,rectified,cfg.focal_px,cfg.baseline_m);
                    pair=&rectified;
                }
                valid=geometry&&stereo.process(*pair,cfg,camera_output);
                if(valid){
                    stereo_pixels=stereo.valid_pixels();
                    if(cfg.metric&&!stereo.meters().empty())metric_result=stereo.meters().clone();
                    if(settings.stereo_color_pair)pair->copyTo(camera_output);
                }
            }
            // Rejected geometry/profile settings publish exact dry output,
            // not an old calibrated result or fabricated depth.
            if(valid&&camera_output.size()==rgba.size()&&camera_output.isContinuous()){
                camera_accepted=true;
                result.assign(camera_output.datastart,camera_output.dataend);
            }else{
                result.assign(input.begin(),input.end());
                valid=true;
            }
        }else
#endif
#ifdef SIGHT_HAVE_DENSE_FLOW
        if(mode=="temporal_denoise"){
            valid=temporal.process(cv::Mat(int(height),int(width),CV_8UC4,input.data()),
                request_when,request_generation,request_revision.binding,
                {float(settings.temporal_strength),float(settings.temporal_tolerance),float(settings.temporal_variance_sigma)},result);
            reused=temporal.reused_pixels();
        }else
#endif
#ifdef SIGHT_HAVE_MOGE
        if(mode=="normal_moge2"){
            const auto status=[&](std::string message){
                std::lock_guard lock(filter->input_mutex);
                if(filter->generation==request_generation)filter->moge_status=std::move(message);
            };
            if(normals_generation!=request_generation){
                normals_generation=request_generation;
                normals=std::make_unique<sight::MogeNormalProcessor>();
                std::unique_ptr<char,decltype(&bfree)> guard(obs_module_config_path("initialization-guards"),&bfree);
                if(normals->load(normals_model_path,guard?guard.get():"")){
                    status("Verified MoGe-2 model — LiteRT GPU ready.");
                    blog(LOG_INFO,"SIGHT_MOGE_NORMAL_MAP verified LiteRT GPU ready");
                }else{
                    status(normals_model_path.empty()?"No MoGe-2 model selected.":
                        "MoGe-2 unavailable; original video retained. "+normals->last_error());
                    blog(LOG_WARNING,"[Sight/Preprocessors] MoGe unavailable: %s",normals->last_error().c_str());
                    normals.reset();
                }
            }
            if(normals){
                valid=normals->estimate(input,width,height,result);
                if(valid)status("Verified MoGe-2 model — LiteRT GPU ready.");
                else status("MoGe-2 inference failed; original video retained. "+normals->last_error());
                if(!valid&&!normals->ready()){
                    blog(LOG_WARNING,"[Sight/Preprocessors] MoGe inference failed: %s",normals->last_error().c_str());
                    normals.reset();
                }
            }
        }else
#endif
#ifdef SIGHT_HAVE_RTMW
        if(mode=="rtmw_pose"){
            if(pose_generation!=request_generation){
                pose_generation=request_generation;
                pose_tracker=std::make_unique<sight::RtmwTracker>();
                std::unique_ptr<char,decltype(&bfree)> guard(obs_module_config_path("initialization-guards"),&bfree);
                if(pose_tracker->load(pose_model_path,pose_detector_path,"",sight::RtmwPersonBackend::YoloX,.35f,
                                      guard?guard.get():""))
                    blog(LOG_INFO,"SIGHT_WHOLEBODY_CONTROL_MAP RTMW + YOLOX GPU ready");
                else {
                    blog(LOG_WARNING,"[Sight/Preprocessors] RTMW unavailable: %s",pose_tracker->last_error().c_str());
                    pose_tracker.reset();
                }
            }
            if(pose_tracker&&width&&height&&width<=8192&&height<=8192&&input.size()==size_t(width)*height*4){
                try{
                    cv::Mat source(int(height),int(width),CV_8UC4,input.data()),resized;
                    const double scale=std::min(1.,512./std::max(width,height));
                    cv::resize(source,resized,cv::Size(std::max(1,int(std::lround(width*scale))),
                        std::max(1,int(std::lround(height*scale)))),0,0,cv::INTER_AREA);
                    sight::TrackingData pose;
                    const auto timestamp=std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    valid=pose_tracker->detect(resized.data,resized.cols,resized.rows,timestamp,pose)&&
                          sight::wholebody_control_map(input,width,height,pose,result);
                }catch(const std::exception&){valid=false;}
            }
        }else
#endif
        if(mode=="mediapipe_face"){
            if(face_generation!=request_generation){
                face_generation=request_generation;
                face_tracker.unload();face_timestamp=-1;
                sight::TasksOptions opts;opts.blendshapes=false;opts.head_transform=false;
                if(!face_model_path.empty()&&!face_runtime_path.empty()&&
                   face_tracker.load(face_runtime_path,face_model_path,sight::TrackingKind::Face,opts))
                    blog(LOG_INFO,"SIGHT_FACE_CONTROL_20261210 MediaPipe Tasks face map ready");
                else blog(LOG_WARNING,"[Sight/Preprocessors] Face map unavailable: local runtime/model required or incompatible (%s)",
                          face_tracker.last_error().c_str());
            }
            valid=face_from_rgba(face_tracker,input,width,height,face_timestamp,result);
        } else if (mode == "depth_anything_v2") {
            // Loading and inference stay on the worker: never block OBS
            // render, UI, or network. Retry a failed path only after an
            // explicit setting change (new generation).
            if (!depth_model_path.empty() &&
                (loaded_path != depth_model_path || !depth_processor.ready()) &&
                request_generation != last_attempt_generation) {
                last_attempt_generation = request_generation;
                if (depth_processor.load(depth_model_path,[&]{return filter->stopping.load()||filter->generation!=request_generation;})) {
                    loaded_path = depth_model_path;
                    blog(LOG_INFO,"[Sight/Preprocessors] Native depth model loaded (%s): %s",
                         depth_processor.configured_provider(),depth_model_path.c_str());
                } else {
                    loaded_path.clear();
                    blog(LOG_ERROR, "[Sight/Preprocessors] Depth model load failed: %s",
                         depth_processor.last_error().c_str());
                }
            }
            if (depth_model_path.empty() &&
                request_generation != last_attempt_generation) {
                last_attempt_generation = request_generation;
                blog(LOG_WARNING,"[Sight/Preprocessors] Depth requires a compatible local model.");
            }
            if (loaded_path == depth_model_path && depth_processor.ready()) {
                valid = depth_from_rgba(depth_processor,input,width,height,result,work,
                    [&]{return filter->stopping.load()||filter->generation!=request_generation;});
                if (!valid&&!filter->stopping&&filter->generation==request_generation) {
                    blog(LOG_ERROR, "[Sight/Preprocessors] Native depth inference failed: %s",
                         depth_processor.last_error().c_str());
                }
            }
        } else if (relay_edge) {
            // Explicit backend: never load or run a local edge model for a
            // phone request. All socket I/O is on this existing worker lane.
            if(teed_processor.ready()){teed_processor.load("");teed_loaded_path.clear();teed_last_attempt_generation=0;}
            if(pidinet_processor.ready()){pidinet_processor.load("");pidinet_loaded_path.clear();pidinet_last_attempt_generation=0;}
            if(relay_teed_generation!=request_generation){
                relay_teed_generation=request_generation;relay_error.clear();
                bool configured=relay_teed.load(teed_relay_pairing,mode=="teed"?teed_model_path:pidinet_model_path,
                    [filter,request_generation]{return filter->stopping.load()||filter->generation!=request_generation;},mode=="teed"?2:3);
                if(filter->generation==request_generation)filter->teed_relay_status.store(configured?1:2);
            }
            if(relay_teed.ready()){
                valid=mode=="teed"?teed_from_rgba(relay_teed,input,width,height,
                    std::min(teed_resolution,int(synapse_relay::maxSide)),teed_safe_steps,result,work):
                    pidinet_from_rgba(relay_teed,input,width,height,std::min(pidinet_resolution,int(synapse_relay::maxSide)),pidinet_safe,mode=="scribble_pidinet",result,work,true);
                if(filter->generation==request_generation)filter->teed_relay_status.store(valid?3:4);
            }
            if(!valid&&relay_error!=relay_teed.last_error()){
                relay_error=relay_teed.last_error();
                blog(LOG_WARNING,"[Sight/Preprocessors] Synapse Relay edge: %s",relay_error.c_str());
            }
        } else if (mode == "teed") {
            if (!teed_model_path.empty() &&
                teed_loaded_path != teed_model_path &&
                request_generation != teed_last_attempt_generation) {
                teed_last_attempt_generation = request_generation;
                if (teed_processor.load(teed_model_path)) {
                    teed_loaded_path = teed_model_path;
                    blog(LOG_INFO, "[Sight/Preprocessors] Native TEED ONNX "
                         "model loaded: %s", teed_model_path.c_str());
                } else {
                    teed_loaded_path.clear();
                    blog(LOG_ERROR, "[Sight/Preprocessors] Native TEED "
                         "model load failed: %s",
                         teed_processor.last_error().c_str());
                }
            }
            if (teed_model_path.empty() &&
                request_generation != teed_last_attempt_generation) {
                teed_last_attempt_generation = request_generation;
                blog(LOG_WARNING, "[Sight/Preprocessors] TEED requires a "
                     "local exported ONNX model; passing through");
            }
            if (teed_loaded_path == teed_model_path && teed_processor.ready()) {
                valid = teed_from_rgba(teed_processor, input, width, height,
                                       teed_resolution, teed_safe_steps, result,work);
                if (!valid)
                    blog(LOG_ERROR, "[Sight/Preprocessors] Native TEED "
                         "inference failed: %s",
                         teed_processor.last_error().c_str());
            }
        } else if (mode == "hed" || mode == "scribble_hed") {
            if (!hed_model_path.empty() &&
                hed_loaded_path != hed_model_path &&
                request_generation != hed_last_attempt_generation) {
                hed_last_attempt_generation = request_generation;
                if (hed_processor.load(hed_model_path)) {
                    hed_loaded_path = hed_model_path;
                    blog(LOG_INFO, "[Sight/Preprocessors] Native HED ONNX "
                         "model loaded: %s", hed_model_path.c_str());
                } else {
                    hed_loaded_path.clear();
                    blog(LOG_ERROR, "[Sight/Preprocessors] Native HED load failed: %s",
                         hed_processor.last_error().c_str());
                }
            }
            if (hed_model_path.empty() &&
                request_generation != hed_last_attempt_generation) {
                hed_last_attempt_generation = request_generation;
                blog(LOG_WARNING, "[Sight/Preprocessors] HED requires a "
                     "local ONNX checkpoint, using passthrough");
            }
            if (hed_loaded_path == hed_model_path && hed_processor.ready()) {
                valid = hed_from_rgba(hed_processor, input, width, height,
                                      hed_resolution, hed_safe,
                                      mode == "scribble_hed", result,work);
                if (!valid)
                    blog(LOG_ERROR, "[Sight/Preprocessors] HED inference failed: %s",
                         hed_processor.last_error().c_str());
            }
        } else if (mode == "pidinet" || mode == "scribble_pidinet") {
            if (!pidinet_model_path.empty() &&
                pidinet_loaded_path != pidinet_model_path &&
                request_generation != pidinet_last_attempt_generation) {
                pidinet_last_attempt_generation = request_generation;
                if (pidinet_processor.load(pidinet_model_path)) {
                    pidinet_loaded_path = pidinet_model_path;
                    blog(LOG_INFO, "[Sight/Preprocessors] Native PiDiNet ONNX "
                         "model loaded: %s", pidinet_model_path.c_str());
                } else {
                    pidinet_loaded_path.clear();
                    blog(LOG_ERROR, "[Sight/Preprocessors] PiDiNet model "
                         "load failed: %s", pidinet_processor.last_error().c_str());
                }
            }
            if (pidinet_model_path.empty() &&
                request_generation != pidinet_last_attempt_generation) {
                pidinet_last_attempt_generation = request_generation;
                blog(LOG_WARNING, "[Sight/Preprocessors] PiDiNet requires a "
                     "local ONNX model; using passthrough");
            }
            if (pidinet_loaded_path == pidinet_model_path &&
                pidinet_processor.ready()) {
                valid = pidinet_from_rgba(pidinet_processor, input, width,
                                          height, pidinet_resolution, pidinet_safe,
                                          mode == "scribble_pidinet", result,work);
                if (!valid)
                    blog(LOG_ERROR, "[Sight/Preprocessors] Native PiDiNet "
                         "inference failed: %s",
                         pidinet_processor.last_error().c_str());
            }
        } else {
            valid = preprocessors::process_rgba(input.data(),
                static_cast<int>(width), static_cast<int>(height),
                static_cast<int>(width) * 4, mode, settings, result);
        }
        if(result.capacity()>old_capacity)++filter->growths;
        {
            std::lock_guard lock(filter->input_mutex);
            if (request_generation != filter->generation)
                continue; // Model or mode changed. Never upload stale pixels.
            filter->temporal_reused.store(reused,std::memory_order_relaxed);
            filter->stereo_valid.store(stereo_pixels,std::memory_order_relaxed);
            filter->camera_accepted.store(camera_accepted,std::memory_order_relaxed);
            if (valid) {
                std::lock_guard out_lock(filter->output_mutex);
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
                filter->metric_meters=std::move(metric_result);
                if(!filter->metric_meters.empty()){
                    ++filter->metric_sequence;
                    filter->metric_generation=request_generation;
                    filter->metric_binding=request_revision.binding;
                    filter->metric_target=std::move(request_target);filter->metric_parent=std::move(request_parent);
                    filter->metric_pair_w=width;filter->metric_pair_h=height;filter->metric_when=request_when;
                }
#endif
                filter->output_pixels.swap(result);
                filter->output_w = width;
                filter->output_h = height;
                filter->output_generation = request_generation;
                filter->output_revision=request_revision;
                filter->output_captured=request_when;
                filter->output_when = (mode=="temporal_denoise"||mode=="stereo_depth"||relay_edge)?request_when:std::chrono::steady_clock::now();
                filter->upload_due = true;
                ++filter->completed;
                if (mode == "depth_anything_v2")
                    ++filter->depth_completed;
                if (mode == "teed") {
                    ++filter->teed_completed;
                }
                if(relay_edge)++filter->teed_relay_completed;
                if (mode == "pidinet" || mode == "scribble_pidinet")
                    ++filter->pidinet_completed;
                if (mode == "hed" || mode == "scribble_hed")
                    ++filter->hed_completed;
            } else {
                if(mode=="rtmw_pose"||mode=="normal_moge2"||relay_edge||
                   (mode=="depth_anything_v2"&&depth_processor.uses_da3())){
                    std::lock_guard out_lock(filter->output_mutex);
                    filter->output_pixels.clear();filter->upload_due=false;
                    filter->clear_gpu_output=true;
                }
                ++filter->failed;
            }
            input.swap(filter->incoming);
            filter->capture_in_flight = false;
        }
    }
}

void stats_proc(void *data, calldata_t *args)
{
    const auto *f = static_cast<Filter *>(data);
    calldata_set_int(args, "captures", static_cast<int64_t>(f->captures.load()));
    calldata_set_int(args, "completed", static_cast<int64_t>(f->completed.load()));
    calldata_set_int(args, "skipped", static_cast<int64_t>(f->skipped.load()));
    calldata_set_int(args, "failed", static_cast<int64_t>(f->failed.load()));
    calldata_set_int(args, "depth_completed",
                    static_cast<int64_t>(f->depth_completed.load()));
    calldata_set_int(args,"exact_reuses",f->exact_reuses.load());
}

#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
void read_stereo_metric(void* data,calldata_t* args){
    auto*f=static_cast<Filter*>(data);
    calldata_set_bool(args,"available",false);
    void* ptr=nullptr;long long age=0;
    if(!calldata_get_ptr(args,"snapshot",&ptr)||!ptr||
       !calldata_get_int(args,"max_age_ms",&age)||age<1||age>250)return;
    auto*out=static_cast<sight_stereo_metric_v1*>(ptr);
    if(out->abi_version!=SIGHT_STEREO_METRIC_ABI_V1||out->struct_size!=sizeof(*out))return;
    out->sequence=0;
    if(!obs_source_enabled(f->source)||!f->stereo_mode.load())return;
    auto*target=obs_filter_get_target(f->source);auto*parent=obs_filter_get_parent(f->source);
    if(!target||!parent)return;
    std::unique_lock lock(f->output_mutex,std::try_to_lock);
    if(!lock||f->metric_generation!=f->generation||!f->metric_binding||
       f->metric_binding!=f->live_binding.load()||f->metric_meters.empty()||
       millis_since(f->metric_when)>uint64_t(age)||
       !sight::interop::matches_source(f->metric_target,target)||
       !sight::interop::matches_source(f->metric_parent,parent)||
       obs_source_get_base_width(target)!=f->metric_pair_w||obs_source_get_base_height(target)!=f->metric_pair_h)return;
    const auto& z=f->metric_meters;
    if(z.type()!=CV_32F||!z.isContinuous()||z.total()>SIGHT_STEREO_METRIC_MAX_PIXELS)return;
    out->width=z.cols;out->height=z.rows;out->pair_width=f->metric_pair_w;out->pair_height=f->metric_pair_h;
    std::memcpy(out->meters,z.data,z.total()*sizeof(float));
    if(f->metric_generation!=f->generation||f->metric_binding!=f->live_binding.load())return;
    out->sequence=f->metric_sequence;
    calldata_set_bool(args,"available",true);
}
#endif
void camera_stats_proc(void*data,calldata_t*args){
    const auto*f=static_cast<Filter*>(data);
    calldata_set_int(args,"stereo_valid_pixels",f->stereo_valid.load());
    calldata_set_int(args,"accepted",f->camera_accepted.load()?1:0);
}
void temporal_stats_proc(void*data,calldata_t*args){
    const auto*f=static_cast<Filter*>(data);
    calldata_set_int(args,"reused_pixels",f->temporal_reused.load());
}
void buffer_stats_proc(void*data,calldata_t*args){
    const auto*f=static_cast<Filter*>(data);
    calldata_set_int(args,"growths",f->growths.load());
    calldata_set_int(args,"uploads",f->uploads.load());
}
void teed_stats_proc(void *data, calldata_t *args)
{
    auto *f = static_cast<Filter *>(data);
    calldata_set_int(args, "teed_completed",
                     static_cast<int64_t>(f->teed_completed.load()));
}

void relay_stats_proc(void *data,calldata_t *args){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(args,"relay_completed",f->teed_relay_completed.load());
    calldata_set_int(args,"status",f->teed_relay_status.load());
}

void pidinet_stats_proc(void *data, calldata_t *args)
{
    auto *f = static_cast<Filter *>(data);
    calldata_set_int(args, "pidinet_completed",
                     static_cast<int64_t>(f->pidinet_completed.load()));
}

void hed_stats_proc(void *data, calldata_t *args)
{
    auto *f = static_cast<Filter *>(data);
    calldata_set_int(args, "hed_completed",
                     static_cast<int64_t>(f->hed_completed.load()));
}

void update(void *data, obs_data_t *settings)
{
    auto *f = static_cast<Filter *>(data);
    const auto face_runtime_override=sight_preferences::tracking_runtime_override();
    const std::string requested = obs_data_get_string(settings, kMode);
    const auto *mode = preprocessors::find_mode(requested);
    // Missing or invalid saved modes resolve to passthrough. No imitation
    // of model-based semantics under the native provider.
    const std::string normalized = mode &&
        (mode->backend == preprocessors::Backend::Native || mode->backend == preprocessors::Backend::Temporal || mode->backend == preprocessors::Backend::Camera ||
         requested == "depth_anything_v2" ||
         requested == "teed" || requested == "pidinet" ||
         requested == "scribble_pidinet" || requested == "hed" ||
         requested == "scribble_hed" || requested=="mediapipe_face"
#ifdef SIGHT_HAVE_RTMW
         || requested=="rtmw_pose"
#endif
#ifdef SIGHT_HAVE_MOGE
         || requested=="normal_moge2"
#endif
         ) ? requested : "off";
    if (requested != "off" && normalized == "off") {
        blog(LOG_WARNING, "[LLL/Preprocessors] Unavailable mode '%s': "
             "neural backend not connected or invalid ID; using passthrough",
             requested.c_str());
    }
    preprocessors::Settings opts;
    opts.low_threshold = std::clamp(static_cast<int>(
        obs_data_get_int(settings, "low")), 0, 255);
    opts.high_threshold = std::clamp(static_cast<int>(
        obs_data_get_int(settings, "high")), 0, 255);
    if (opts.high_threshold < opts.low_threshold)
        std::swap(opts.low_threshold, opts.high_threshold);
    opts.sigma = std::clamp(obs_data_get_double(settings, "sigma"), 0.25, 15.0);
    opts.invert = obs_data_get_bool(settings, "invert");
    auto finite_setting=[&](const char* key,double fallback,double lo,double hi){
        double value=obs_data_get_double(settings,key);
        return std::isfinite(value)?std::clamp(value,lo,hi):fallback;
    };
    opts.strength=finite_setting("enhance_strength",1.,0.,1.);
    opts.radius=int(std::clamp<int64_t>(obs_data_get_int(settings,"enhance_radius"),1,5));
    opts.range_sigma=finite_setting("enhance_range",30.,1.,100.);
    opts.contrast_limit=finite_setting("enhance_contrast",3.,1.,8.);
    opts.threshold_offset=finite_setting("enhance_offset",5.,-30.,30.);
    opts.temporal_strength=finite_setting("temporal_strength",.75,0.,.95);
    opts.temporal_tolerance=finite_setting("temporal_tolerance",24.,6.,64.);
    opts.temporal_variance_sigma=finite_setting("temporal_variance_sigma",0.,0.,3.);
    opts.lens_strength=finite_setting("lens_strength",1.,0.,1.);
    opts.lens_zoom=finite_setting("lens_zoom",1.,1.,2.);
    opts.stereo_search=int(std::clamp<int64_t>(obs_data_get_int(settings,"stereo_search"),16,128))/16*16;
    opts.stereo_metric=obs_data_get_bool(settings,"stereo_metric");
    opts.stereo_color_pair=obs_data_get_bool(settings,"stereo_color_pair");
    opts.stereo_focal=finite_setting("stereo_focal",0.,0.,19200.);
    opts.stereo_baseline=finite_setting("stereo_baseline",0.,0.,10.);
    opts.stereo_near=finite_setting("stereo_near",.3,.01,100.);
    opts.stereo_far=finite_setting("stereo_far",5.,.02,1000.);

    opts.palette_size = std::clamp(static_cast<int>(
        obs_data_get_int(settings, "palette_size")), 4, 128);
    {
        std::lock_guard lock(f->input_mutex);
#ifdef SIGHT_HAVE_MOGE
        f->relight={normalized=="normal_moge2"&&obs_data_get_bool(settings,"moge_relight"),
            float(finite_setting("moge_light_strength",.75,0.,1.)),
            float(finite_setting("moge_light_azimuth",0.,-180.,180.)),
            float(finite_setting("moge_light_elevation",25.,-89.,89.)),
            float(finite_setting("moge_light_ambient",.65,0.,1.)),
            float(finite_setting("moge_light_intensity",.7,0.,2.))};
        f->relight_enabled=f->relight.enabled;
        // Geometry depends on the model and mode, not on the light.
        if(normalized=="normal_moge2"&&f->mode_id==normalized&&
           f->moge_model_path==obs_data_get_string(settings,"moge_model_path"))return;
#endif
        f->mode_id = normalized;
        f->temporal_mode=normalized=="temporal_denoise";
        f->stereo_mode=normalized=="stereo_depth";
        f->temporal_reused=0;
        f->stereo_valid=0;
        f->camera_accepted=false;
        f->camera_profile_path=obs_data_get_string(settings,"camera_profile_path");
        f->stereo_profile_path=obs_data_get_string(settings,"stereo_profile_path");
        f->depth_model_path = obs_data_get_string(settings, "depth_model_path");
        f->teed_model_path = obs_data_get_string(settings, "teed_model_path");
        f->teed_relay=std::string(obs_data_get_string(settings,"teed_execution"))=="relay";
        f->teed_relay_pairing=obs_data_get_string(settings,"teed_relay_pairing");
        f->teed_relay_status.store(0);
        f->teed_resolution = std::clamp(
            int(obs_data_get_int(settings, "teed_resolution")), 128, 768);
        f->teed_safe_steps = std::clamp(
            int(obs_data_get_int(settings, "teed_safe_steps")), 0, 10);
        f->pidinet_model_path = obs_data_get_string(settings, "pidinet_model_path");
        f->pidinet_resolution = std::clamp(
            int(obs_data_get_int(settings, "pidinet_resolution")), 128, 768);
        f->pidinet_safe = obs_data_get_bool(settings, "pidinet_safe");
        f->hed_model_path = obs_data_get_string(settings, "hed_model_path");
        f->face_model_path=obs_data_get_string(settings,"face_model_path");
        f->face_runtime_path=face_runtime_override.empty()?obs_data_get_string(settings,"face_runtime_path"):face_runtime_override;
        f->hed_resolution = std::clamp(
            int(obs_data_get_int(settings, "hed_resolution")), 128, 768);
        f->hed_safe = obs_data_get_bool(settings, "hed_safe");
#ifdef SIGHT_HAVE_RTMW
        f->rtmw_model_path=obs_data_get_string(settings,"rtmw_model_path");
        f->rtmw_detector_path=obs_data_get_string(settings,"rtmw_detector_path");
#endif
#ifdef SIGHT_HAVE_MOGE
        f->moge_model_path=obs_data_get_string(settings,"moge_model_path");
        f->moge_status=f->moge_model_path.empty()?"No MoGe-2 model selected.":
            "Waiting for video to validate the MoGe-2 model on LiteRT GPU.";
#endif
        f->settings = opts;
        ++f->generation;
        f->incoming.clear();
        f->frame_queued = false;
        f->capture_in_flight = false;
        std::lock_guard out_lock(f->output_mutex);
        f->output_pixels.clear();
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
        f->metric_meters.release();
#endif
        f->upload_due = false;
    }
    f->clear_gpu_output = true;
    // Settings may select Off, which never submits a new frame.
    f->input_ready.notify_one();
}

void *create(obs_data_t *settings, obs_source_t *source)
{
    std::unique_ptr<Filter> f(new Filter);
    f->source = source;
    update(f.get(), settings);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_stats_v1(out int captures, out int completed, out int skipped, out int failed, out int depth_completed, out int exact_reuses)",
        stats_proc, f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_teed_stats_v1(out int teed_completed)",
        teed_stats_proc, f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_relay_stats_v1(out int relay_completed, out int status)",
        relay_stats_proc, f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_pidinet_stats_v1(out int pidinet_completed)",
        pidinet_stats_proc, f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_hed_stats_v1(out int hed_completed)",
        hed_stats_proc, f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_buffer_stats_v1(out int growths, out int uploads)",buffer_stats_proc,f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_temporal_stats_v1(out int reused_pixels)",temporal_stats_proc,f.get());
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_preprocessor_camera_stats_v1(out int stereo_valid_pixels, out int accepted)",camera_stats_proc,f.get());
#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
    proc_handler_add(obs_source_get_proc_handler(source),SIGHT_STEREO_METRIC_DECL_V1,read_stereo_metric,f.get());
#endif
#ifdef SIGHT_HAVE_MOGE
    obs_enter_graphics();
    if(char* path=obs_module_file("sight-moge-relight.effect")){
        char* errors=nullptr;
        f->relight_effect=gs_effect_create_from_file(path,&errors);
        if(errors){blog(LOG_WARNING,"[Sight/Preprocessors] Relight shader: %s",errors);bfree(errors);}
        bfree(path);
    }
    obs_leave_graphics();
#endif
    f->worker = std::thread(worker_main, f.get());
    return f.release();
}

void destroy(void *data)
{
    auto *f = static_cast<Filter *>(data);
    {
        std::lock_guard lock(f->input_mutex);
        f->stopping = true;
        f->incoming.clear();
        f->frame_queued = false;
    }
    f->input_ready.notify_one();
    if (f->worker.joinable()) f->worker.join();
    obs_enter_graphics();
    if (f->capture) gs_texrender_destroy(f->capture);
    if (f->stage) gs_stagesurface_destroy(f->stage);
    if (f->output_texture) gs_texture_destroy(f->output_texture);
#ifdef SIGHT_HAVE_MOGE
    if(f->relight_effect)gs_effect_destroy(f->relight_effect);
#endif
    obs_leave_graphics();
    delete f;
}

void defaults(obs_data_t *settings)
{
    obs_data_set_default_string(settings, kMode, "standard_lineart");
    obs_data_set_default_int(settings, "low", 64);
    obs_data_set_default_int(settings, "high", 128);
    obs_data_set_default_double(settings, "sigma", 2.0);
    obs_data_set_default_bool(settings, "invert", false);
    obs_data_set_default_int(settings, "palette_size", 32);
    obs_data_set_default_double(settings,"enhance_strength",1.);
    obs_data_set_default_int(settings,"enhance_radius",3);
    obs_data_set_default_double(settings,"enhance_range",30.);
    obs_data_set_default_double(settings,"enhance_contrast",3.);
    obs_data_set_default_double(settings,"enhance_offset",5.);
    obs_data_set_default_double(settings,"temporal_strength",.75);
    obs_data_set_default_double(settings,"temporal_tolerance",24.);
    obs_data_set_default_double(settings,"temporal_variance_sigma",0.);
    obs_data_set_default_string(settings,"camera_profile_path","");
    obs_data_set_default_string(settings,"stereo_profile_path","");
    obs_data_set_default_double(settings,"lens_strength",1.);
    obs_data_set_default_double(settings,"lens_zoom",1.);
    obs_data_set_default_int(settings,"stereo_search",32);
    obs_data_set_default_bool(settings,"stereo_metric",false);
    obs_data_set_default_bool(settings,"stereo_color_pair",false);
    obs_data_set_default_double(settings,"stereo_focal",0.);
    obs_data_set_default_double(settings,"stereo_baseline",0.);
    obs_data_set_default_double(settings,"stereo_near",.3);
    obs_data_set_default_double(settings,"stereo_far",5.);

    obs_data_set_default_string(settings, "depth_model_path", "");
    obs_data_set_default_string(settings, "teed_model_path", "");
    obs_data_set_default_string(settings,"teed_execution","local");
    obs_data_set_default_string(settings,"teed_relay_pairing","");
    obs_data_set_default_int(settings, "teed_resolution", 256);
    obs_data_set_default_int(settings, "teed_safe_steps", 2);
    obs_data_set_default_string(settings, "pidinet_model_path", "");
    obs_data_set_default_int(settings, "pidinet_resolution", 256);
    obs_data_set_default_bool(settings, "pidinet_safe", false);
    obs_data_set_default_string(settings, "hed_model_path", "");
    obs_data_set_default_int(settings, "hed_resolution", 256);
    obs_data_set_default_bool(settings, "hed_safe", false);
    const char* binary=obs_get_module_binary_path(obs_current_module());
    const auto runtime=sight::tracking_runtime_default(binary?binary:"");
    obs_data_set_default_string(settings,"face_runtime_path",runtime.c_str());
    const auto models=sight_preferences::directory();
    obs_data_set_default_string(settings,"face_model_path",models.empty()?"":(models+"/face_landmarker.task").c_str());
#ifdef SIGHT_HAVE_RTMW
    obs_data_set_default_string(settings,"rtmw_model_path",models.empty()?"":(models+"/rtmw_wholebody.tflite").c_str());
    obs_data_set_default_string(settings,"rtmw_detector_path",models.empty()?"":(models+"/yolox_nano.tflite").c_str());
#endif
#ifdef SIGHT_HAVE_MOGE
    obs_data_set_default_string(settings,"moge_model_path",models.empty()?"":(models+"/moge_fp16.tflite").c_str());
    obs_data_set_default_bool(settings,"moge_relight",false);
    obs_data_set_default_double(settings,"moge_light_strength",.75);
    obs_data_set_default_double(settings,"moge_light_azimuth",0);
    obs_data_set_default_double(settings,"moge_light_elevation",25);
    obs_data_set_default_double(settings,"moge_light_ambient",.65);
    obs_data_set_default_double(settings,"moge_light_intensity",.7);
#endif
    obs_data_set_default_string(settings, "backend_status",
         "Native OpenCV, Depth Anything V2, TEED, PiDiNet, HED ONNX and MediaPipe face landmarks. "
#ifdef SIGHT_HAVE_RTMW
         "RTMW WholeBody + YOLOX GPU. "
#endif
#ifdef SIGHT_HAVE_MOGE
         "MoGe-2 normals. "
#endif
        "Other model-backed preprocessors remain unimplemented.");
}

void set_control_visibility(obs_properties_t *properties, const std::string &mode,[[maybe_unused]] bool relight,bool relay)
{
    const bool edge = mode == "canny" || mode == "pyracanny" ||
                      mode == "scribble_canny" || mode == "scribble_xdog" ||
                      mode == "binary" || mode == "standard_lineart";
    const bool blur = mode == "standard_lineart" || mode == "scribble_xdog";
    const bool enhancement=preprocessors::is_enhancement(mode);
    auto visible=[&](const char* key,bool show){if(auto*p=obs_properties_get(properties,key))obs_property_set_visible(p,show);};
#ifdef SIGHT_HAVE_RTMW
    visible("rtmw_model_path",mode=="rtmw_pose");
    visible("rtmw_detector_path",mode=="rtmw_pose");
#endif
#ifdef SIGHT_HAVE_MOGE
    for(const char* key:{"moge_model_path","moge_relight","moge_status","moge_status_refresh"})
        visible(key,mode=="normal_moge2");
    for(const char* key:{"moge_light_strength","moge_light_azimuth","moge_light_elevation",
                         "moge_light_ambient","moge_light_intensity"})
        visible(key,mode=="normal_moge2"&&relight);
#endif
    visible("face_model_path",mode=="mediapipe_face");
    visible("face_runtime_path",mode=="mediapipe_face"&&sight_preferences::tracking_runtime_override().empty());
    visible("enhance_strength",enhancement);
    visible("enhance_radius",enhancement&&mode!="local_contrast");
    visible("enhance_range",mode=="edge_denoise");
    visible("enhance_contrast",mode=="local_contrast");
    visible("enhance_offset",mode=="adaptive_binary");
    visible("temporal_strength",mode=="temporal_denoise");
    visible("temporal_tolerance",mode=="temporal_denoise");
    visible("temporal_variance_sigma",mode=="temporal_denoise");
    for(auto key:{"camera_profile_path","lens_strength","lens_zoom"})visible(key,mode=="lens_correction");
    for(auto key:{"stereo_profile_path","stereo_search","stereo_color_pair","stereo_metric","stereo_focal","stereo_baseline","stereo_near","stereo_far","stereo_info"})visible(key,mode=="stereo_depth");
    if (auto *p = obs_properties_get(properties, "low"))
        obs_property_set_visible(p, edge);
    if (auto *p = obs_properties_get(properties, "high"))
        obs_property_set_visible(p, mode == "canny" ||
            mode == "pyracanny" || mode == "scribble_canny");
    if (auto *p = obs_properties_get(properties, "sigma"))
        obs_property_set_visible(p, blur);
    if (auto *p = obs_properties_get(properties, "invert"))
        obs_property_set_visible(p, edge||mode=="adaptive_binary"||mode=="detail_map");
    if (auto *p = obs_properties_get(properties, "palette_size"))
        obs_property_set_visible(p, mode == "color_palette");
    if (auto *p = obs_properties_get(properties, "depth_model_path"))
        obs_property_set_visible(p, mode == "depth_anything_v2");
    for (const char *key : {"teed_model_path", "teed_resolution", "teed_safe_steps"})
        if (auto *p = obs_properties_get(properties, key))
            obs_property_set_visible(p, mode == "teed");
    const bool edge_model=mode=="teed"||mode=="pidinet"||mode=="scribble_pidinet";
    visible("teed_execution",edge_model);
    for(const char*key:{"teed_relay_pairing","teed_relay_status","teed_relay_refresh"})
        if(auto* prop=obs_properties_get(properties,key))obs_property_set_visible(prop,edge_model&&relay);
    for (const char *key : {"pidinet_model_path", "pidinet_resolution", "pidinet_safe"})
        if (auto *p = obs_properties_get(properties, key))
            obs_property_set_visible(p, mode == "pidinet" ||
                                            mode == "scribble_pidinet");
    for (const char *key : {"hed_model_path", "hed_resolution", "hed_safe"})
        if (auto *p = obs_properties_get(properties, key))
            obs_property_set_visible(p, mode == "hed" || mode == "scribble_hed");
}

bool modified_mode(obs_properties_t *properties, obs_property_t *,
                   obs_data_t *settings)
{
    set_control_visibility(properties,obs_data_get_string(settings,kMode),obs_data_get_bool(settings,"moge_relight"),std::string(obs_data_get_string(settings,"teed_execution"))=="relay");
    return true; // OBS refreshes widgets after this callback safely unwinds.
}

obs_properties_t *properties(void *data)
{
    auto *p = obs_properties_create();
    auto *combo = obs_properties_add_list(p, kMode,
        "Preprocessor", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
    std::string category;
    for (const auto &mode : preprocessors::catalog()) {
        if (mode.backend != preprocessors::Backend::Native && mode.backend != preprocessors::Backend::Temporal && mode.backend != preprocessors::Backend::Camera &&
            std::strcmp(mode.id, "depth_anything_v2") != 0 &&
            std::strcmp(mode.id, "teed") != 0 &&
            std::strcmp(mode.id, "pidinet") != 0 &&
            std::strcmp(mode.id, "scribble_pidinet") != 0 &&
            std::strcmp(mode.id, "hed") != 0 &&
            std::strcmp(mode.id, "scribble_hed") != 0 &&
            std::strcmp(mode.id, "mediapipe_face") != 0
#ifdef SIGHT_HAVE_RTMW
            && std::strcmp(mode.id,"rtmw_pose")!=0
#endif
#ifdef SIGHT_HAVE_MOGE
            && std::strcmp(mode.id,"normal_moge2")!=0
#endif
            ) continue;
        // Tile Preprocessor is an identity map without a downstream
        // ControlNet consumer; don't clutter Sight with a duplicate of Off.
        if (std::strcmp(mode.id, "tile") == 0) continue;
        if (category != mode.category) {
            category = mode.category;
            const std::string divider = "── " + category + " ──";
            const auto i = obs_property_list_add_string(combo, divider.c_str(),
                                                         ("category/" + category).c_str());
            obs_property_list_item_disable(combo, i, true);
        }
        const auto i = obs_property_list_add_string(combo, mode.label, mode.id);

    }
    obs_property_set_long_description(combo,
        "Native OpenCV and model-backed Depth Anything V2, TEED, "
        "PiDiNet, HED, native Scribble NMS and MediaPipe face landmarks. "
        "Neural backends run locally on an isolated worker. "
        "No ComfyUI process, HTTP API, or network inference.");
    obs_property_set_modified_callback(combo, modified_mode);
    obs_properties_add_int_slider(p, "low", "Low threshold", 0, 255, 1);
    obs_properties_add_int_slider(p, "high", "High threshold", 0, 255, 1);
    obs_properties_add_float_slider(p, "sigma", "Line softness", 0.25, 15.0, 0.25);
    obs_properties_add_bool(p, "invert", "Invert black/white");
    obs_properties_add_int_slider(p, "palette_size", "Palette grid", 4, 128, 1);
    obs_properties_add_float_slider(p,"enhance_strength","Strength",0.,1.,.01);
    obs_properties_add_int_slider(p,"enhance_radius","Radius",1,5,1);
    obs_properties_add_float_slider(p,"enhance_range","Color tolerance",1.,100.,1.);
    obs_properties_add_float_slider(p,"enhance_contrast","Contrast limit",1.,8.,.1);
    obs_properties_add_float_slider(p,"enhance_offset","Threshold offset",-30.,30.,1.);
#ifdef SIGHT_HAVE_DENSE_FLOW
    obs_properties_add_float_slider(p,"temporal_strength","History strength",0.,.95,.01);
    obs_properties_add_float_slider(p,"temporal_tolerance","History color tolerance",6.,64.,1.);
    obs_properties_add_float_slider(p,"temporal_variance_sigma","History variance sigma (0 = off)",0.,3.,.25);
#endif

#ifdef SIGHT_HAVE_CAMERA_GEOMETRY
    obs_properties_add_path(p,"camera_profile_path","Camera calibration",OBS_PATH_FILE,"Sight camera (*.sightcam);;All files (*.*)",nullptr);
    obs_properties_add_float_slider(p,"lens_strength","Correction strength",0.,1.,.01);
    obs_properties_add_float_slider(p,"lens_zoom","Crop zoom",1.,2.,.01);
    obs_properties_add_text(p,"stereo_info","Synchronized left | right input. Select a stereo calibration for rectification, or supply already rectified input. Output: depth preview | validity mask, or rectified color pair. No automatic camera sync; profile supplies metric calibration. Invalid geometry or calibration passes input through.",OBS_TEXT_INFO);
    obs_properties_add_path(p,"stereo_profile_path","Stereo calibration (optional)",OBS_PATH_FILE,"Sight stereo (*.sightstereo)",nullptr);
    obs_properties_add_int_slider(p,"stereo_search","Disparity range (analysis pixels)",16,128,16);
    obs_properties_add_bool(p,"stereo_metric","Metric depth (calibrated pair)");
    obs_properties_add_bool(p,"stereo_color_pair","Show rectified color pair (keep depth publication)");
    obs_properties_add_float(p,"stereo_focal","Rectified focal length (eye pixels)",0.,19200.,1.);
    obs_properties_add_float(p,"stereo_baseline","Camera baseline (meters)",0.,10.,.001);
    obs_properties_add_float(p,"stereo_near","Near white (meters)",.01,100.,.01);
    obs_properties_add_float(p,"stereo_far","Far black (meters)",.02,1000.,.01);
#endif
#ifdef SIGHT_HAVE_DA3_WORKER
    auto* depth_path=obs_properties_add_path(p,"depth_model_path","Depth model (V2 ONNX / DA3 Small GGUF)",
        OBS_PATH_FILE,"Depth models (*.onnx *.gguf)",sight_preferences::directory().c_str());
    obs_property_set_long_description(depth_path,"The original video passes through if the selected model cannot run. DA3 uses its local CUDA worker; it does not fall back to V2.");
#else
    obs_properties_add_path(p, "depth_model_path", "Depth Anything V2 ONNX",
                            OBS_PATH_FILE, "ONNX models (*.onnx)", sight_preferences::directory().c_str());
#endif
    auto* execution=obs_properties_add_list(p,"teed_execution","Edge inference backend",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(execution,"Local (CPU/GPU)","local");
    obs_property_list_add_string(execution,"Synapse Relay (paired phone)","relay");
    obs_property_set_modified_callback(execution,modified_mode);
    auto* pairing=obs_properties_add_path(p,"teed_relay_pairing","Synapse desktop pairing file",OBS_PATH_FILE,"Synapse pairing (*.pairing)",nullptr);
    obs_property_set_long_description(pairing,"Select the private obs.pairing file from the Synapse Relay desktop gateway. Phone mode never falls back to the local model.");
    auto* relay_label=obs_properties_add_text(p,"teed_relay_status","Phone: not checked",OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(relay_label,true);
    if(data)obs_properties_add_button2(p,"teed_relay_refresh","Refresh phone status",
        [](obs_properties_t* props,obs_property_t*,void* opaque){
            auto* f=static_cast<Filter*>(opaque);auto* label=obs_properties_get(props,"teed_relay_status");
            if(!f||!label)return false;
            const char* status[]={"Phone: not checked","Phone: pairing configured; waiting for a frame","Phone: invalid pairing or model file","Phone: inference succeeded","Phone: unavailable, busy, or model changed. Original video passes through."};
            int state=std::clamp(f->teed_relay_status.load(),0,4);obs_property_set_description(label,status[state]);return true;
        },nullptr);
    obs_properties_add_path(p, "teed_model_path", "TEED ONNX model",
                            OBS_PATH_FILE, "ONNX models (*.onnx)", sight_preferences::directory().c_str());
    obs_properties_add_int_slider(p, "teed_resolution",
                                  "TEED detection resolution", 128, 768, 32);
    obs_properties_add_int_slider(p, "teed_safe_steps",
                                  "TEED Safe Steps (0 = smooth)", 0, 10, 1);
    obs_properties_add_path(p, "pidinet_model_path", "PiDiNet ONNX model",
                            OBS_PATH_FILE, "ONNX models (*.onnx)", sight_preferences::directory().c_str());
    obs_properties_add_int_slider(p, "pidinet_resolution",
                                  "PiDiNet detection resolution", 128, 768, 32);
    obs_properties_add_bool(p, "pidinet_safe",
                            "PiDiNet safe edges (3-level quantization)");
    obs_properties_add_path(p, "hed_model_path", "HED ONNX model",
                            OBS_PATH_FILE, "ONNX models (*.onnx)", sight_preferences::directory().c_str());
    obs_properties_add_int_slider(p, "hed_resolution",
                                  "HED detection resolution", 128, 768, 32);
    obs_properties_add_bool(p, "hed_safe",
                            "HED safe edges (3-level quantization)");
    obs_properties_add_path(p,"face_model_path","MediaPipe face landmarker model",
                            OBS_PATH_FILE,"Task models (*.task)",sight_preferences::directory().c_str());
    obs_properties_add_path(p,"face_runtime_path","MediaPipe Tasks runtime",
                            OBS_PATH_FILE,"Shared libraries (*.so)",sight_preferences::directory(true).c_str());
#ifdef SIGHT_HAVE_RTMW
    obs_properties_add_path(p,"rtmw_model_path","RTMW-m WholeBody model",
                            OBS_PATH_FILE,"TFLite models (*.tflite)",sight_preferences::directory().c_str());
    obs_properties_add_path(p,"rtmw_detector_path","YOLOX-Nano person detector",
                            OBS_PATH_FILE,"TFLite models (*.tflite)",sight_preferences::directory().c_str());
#endif
#ifdef SIGHT_HAVE_MOGE
    obs_properties_add_path(p,"moge_model_path","MoGe-2 Small FP16 model",
                            OBS_PATH_FILE,"TFLite models (*.tflite)",sight_preferences::directory().c_str());
    auto* relight=obs_properties_add_bool(p,"moge_relight","Relight original video");
    obs_property_set_long_description(relight,"Apply light using the estimated normals. Off displays the normal map. Invalid or stale normals pass through.");
    obs_properties_add_float_slider(p,"moge_light_strength","Relight strength",0,1,.01);
    obs_properties_add_float_slider(p,"moge_light_azimuth","Light azimuth (degrees)",-180,180,1);
    obs_properties_add_float_slider(p,"moge_light_elevation","Light elevation (degrees)",-89,89,1);
    obs_properties_add_float_slider(p,"moge_light_ambient","Ambient fill",0,1,.01);
    obs_properties_add_float_slider(p,"moge_light_intensity","Directional intensity",0,2,.01);
    obs_property_set_modified_callback(relight,modified_mode);
    auto* status=obs_properties_add_text(p,"moge_status","Apply a MoGe-2 model and render video to check readiness.",OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(status,true);
    if(data)obs_properties_add_button2(p,"moge_status_refresh","Refresh MoGe status",
        [](obs_properties_t* props,obs_property_t*,void* opaque){
            auto* f=static_cast<Filter*>(opaque);
            auto* label=obs_properties_get(props,"moge_status");
            if(!f||!label)return false;
            std::lock_guard lock(f->input_mutex);
            obs_property_set_description(label,sight_backend::plain(f->moge_status).c_str());
            return true;
        },nullptr);
#endif
    obs_properties_add_text(p, "backend_status", "Available backends", OBS_TEXT_INFO);
    std::string selected = "standard_lineart";
    bool relight_selected=false,relay_selected=false;
    if (auto *f = static_cast<Filter *>(data)) {
        std::lock_guard lock(f->input_mutex);
        selected = f->mode_id;relay_selected=f->teed_relay;
#ifdef SIGHT_HAVE_MOGE
        relight_selected=f->relight.enabled;
        obs_property_set_description(status,sight_backend::plain(f->moge_status).c_str());
#endif
    }
    set_control_visibility(p,selected,relight_selected,relay_selected);
    return p;
}

const char *name(void *)
{
    return "lll.sight Preprocessors";
}

void render(void *data, gs_effect_t *)
{
    auto *f = static_cast<Filter *>(data);
    auto *target = obs_filter_get_target(f->source);
    if (!target || !obs_filter_get_parent(f->source)) {
        f->revision_client.reset();f->gpu_frame_client.reset();++f->revision_binding;f->live_binding.store(0);f->certified=false;
        obs_source_skip_video_filter(f->source);
        return;
    }
    const uint32_t w = obs_source_get_base_width(target);
    const uint32_t h = obs_source_get_base_height(target);
    if (w < 8 || h < 8 || w > 8192 || h > 8192) {
        f->revision_client.reset();f->gpu_frame_client.reset();++f->revision_binding;f->live_binding.store(0);f->certified=false;
        obs_source_skip_video_filter(f->source);
        return;
    }

    if (f->clear_gpu_output.exchange(false) && f->output_texture) {
        gs_texture_destroy(f->output_texture);
        f->output_texture = nullptr;
    }
    sight::interop::ContentRevision content;
    bool changed=false;
    const gs_color_space spaces[]={GS_CS_SRGB,GS_CS_SRGB_16F,GS_CS_709_EXTENDED};
    auto* parent=obs_filter_get_parent(f->source);
    if(!sight::interop::matches_source(f->capture_target,target)||
       !sight::interop::matches_source(f->capture_parent,parent)){
        f->capture_target=sight::interop::capture_source(target);
        f->capture_parent=sight::interop::capture_source(parent);
        ++f->revision_binding;
    }
    const bool direct=target==parent;
    const bool settled_filter=!direct&&obs_source_get_type(target)==OBS_SOURCE_TYPE_FILTER&&
        obs_filter_get_parent(target)==parent&&obs_source_enabled(target);
    const bool standalone=!gs_get_effect()&&gs_get_color_space()==GS_CS_SRGB;
    if(standalone&&(direct||settled_filter)&&obs_source_get_color_space(target,3,spaces)==GS_CS_SRGB){
        if(f->revision_client.bind(target,changed,settled_filter))
            content=f->revision_client.read_bound(target,w,h);
    }else{
        f->revision_client.reset();changed=f->certified;
    }
    if(changed||f->certified!=content.valid()||
       (content.valid()&&f->content_generation!=content.generation))++f->revision_binding;
    f->content_generation=content.generation;
    f->certified=content.valid();
    // A publication sequence is not an exact Renderloom revision. Prefer
    // the certified capture route, and never borrow past an upstream filter.
    const bool direct_gpu=standalone&&direct&&!content.valid()&&
        obs_source_get_type(target)==OBS_SOURCE_TYPE_INPUT&&
        obs_source_get_color_space(target,3,spaces)==GS_CS_SRGB;
    if(!direct_gpu)f->gpu_frame_client.reset();
    const RevisionTag current{f->revision_binding,content};
    f->live_binding.store(current.binding);
    auto exact_output=[&](){
        return f->output_texture&&f->texture_generation==f->generation.load()&&
            gs_texture_get_width(f->output_texture)==w&&gs_texture_get_height(f->output_texture)==h&&
            f->texture_revision.matches(current);
    };
    const bool temporal_mode=f->temporal_mode.load()||f->stereo_mode.load();
    bool capture_due=false,off=false;
    uint64_t request_generation=0;
    {
        std::unique_lock lock(f->input_mutex,std::try_to_lock);
        if(lock){
            // A failed graphics submission cannot leave the reservation
            // stuck; retry cancellation at the next available handoff.
            if(f->cancelled_capture){
                if(f->cancelled_capture==f->generation&&!f->frame_queued)
                    f->capture_in_flight=false;
                f->cancelled_capture=0;
            }
            off=f->mode_id=="off";
            if(!off&&!temporal_mode&&exact_output()){
                ++f->exact_reuses;
            }else if(!off&&!f->capture_in_flight){
                bool pending=false;
                if(content.valid()){
                    std::unique_lock out(f->output_mutex,std::try_to_lock);
                    pending=!out||(f->upload_due&&f->output_generation==f->generation&&
                        millis_since(f->output_when)<=kMaxOutputAgeMs&&f->output_w==w&&f->output_h==h&&f->output_revision.matches(current));
                }
                if(!pending){
                    f->capture_in_flight=true;request_generation=f->generation;capture_due=true;
                }
            }else if(!off)++f->skipped;
        }else ++f->skipped;
    }
    if(off){obs_source_skip_video_filter(f->source);return;}
    if (capture_due) {
        const auto captured=std::chrono::steady_clock::now();
        bool submitted=false;
        if (!f->stage || f->stage_w != w || f->stage_h != h) {
            if (f->stage) gs_stagesurface_destroy(f->stage);
            f->stage = gs_stagesurface_create(w, h, GS_RGBA);
            f->stage_w = w;
            f->stage_h = h;
        }
        const bool borrowed=f->stage&&direct_gpu&&
            f->gpu_frame_client.bind(target)&&
            f->gpu_frame_client.stage(f->source,target,f->stage,w,h);
        bool copied=borrowed;
        if(!borrowed&&f->stage&&(f->capture||(f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE)))) {
            gs_texrender_reset(f->capture);
            if(gs_texrender_begin(f->capture,w,h)){
                vec4 transparent{};
                gs_clear(GS_CLEAR_COLOR,&transparent,0.f,0);
                gs_projection_push();
                gs_matrix_push();
                gs_matrix_identity();
                gs_ortho(0,static_cast<float>(w),0,static_cast<float>(h),-100.f,100.f);
                if(content.valid()||(standalone&&(obs_source_get_output_flags(target)&OBS_SOURCE_CUSTOM_DRAW))){
                    obs_source_skip_video_filter(f->source);
                }else{
                    auto *base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
                    if(base)while(gs_effect_loop(base,"Draw"))obs_source_video_render(target);
                }
                gs_matrix_pop();
                gs_projection_pop();
                gs_texrender_end(f->capture);
                if(auto*tex=gs_texrender_get_texture(f->capture)){
                    gs_stage_texture(f->stage,tex);
                    copied=true;
                }
            }
        }
        // Mapping happens after the provider visitor returns. The borrowed
        // pointer never escapes; only the local staging surface is read.
        if(copied&&(!borrowed||(obs_filter_get_target(f->source)==target&&
                                obs_filter_get_parent(f->source)==target))){
            uint8_t*mapped=nullptr;
            uint32_t pitch=0;
            if(gs_stagesurface_map(f->stage,&mapped,&pitch)){
                if(mapped&&pitch>=w*4){
                    auto&frame=f->capture_scratch;
                    resize_pixels(f,frame,size_t(w)*h*4);
                    for(uint32_t y=0;y<h;++y)
                        std::memcpy(frame.data()+size_t(y)*w*4,mapped+size_t(y)*pitch,w*4);
                    RevisionTag tag{current.binding,{}};
                    if(!borrowed&&content.valid()&&obs_filter_get_target(f->source)==target&&
                        f->revision_client.read_bound(target,w,h)==content)tag=current;
                    if(obs_filter_get_target(f->source)==target&&obs_filter_get_parent(f->source)==parent&&
                        (!borrowed||parent==target)){
                        if(content.valid()&&!tag.content.valid())tag.binding=0;
                        submitted=try_submit(f,request_generation,w,h,tag,captured);
                    }
                }
                gs_stagesurface_unmap(f->stage);
            }
        }
        if(!submitted)f->cancelled_capture=request_generation;
    }

    uint32_t ow=0,oh=0;uint64_t generation=0;
    std::chrono::steady_clock::time_point when{};
    if(try_take_output(f,ow,oh,generation,when)&&generation==f->generation){
        if(!f->output_texture||gs_texture_get_width(f->output_texture)!=ow||
            gs_texture_get_height(f->output_texture)!=oh){
            if(f->output_texture)gs_texture_destroy(f->output_texture);
            f->output_texture=gs_texture_create(ow,oh,GS_RGBA,1,nullptr,GS_DYNAMIC);
        }
        if(f->output_texture){
            gs_texture_set_image(f->output_texture,f->upload_scratch.data(),ow*4,false);
            f->texture_captured=f->upload_captured;
            f->texture_when=when;f->texture_generation=generation;f->texture_revision=f->upload_revision;++f->uploads;
        }
    }
    const bool exact_current=exact_output()&&obs_filter_get_target(f->source)==target&&
        obs_filter_get_parent(f->source)==parent&&f->revision_client.read_bound(target,w,h)==content;
    const bool output_active=f->output_texture&&f->texture_generation==f->generation&&
        f->texture_when.time_since_epoch().count()!=0&&
        (exact_current||(!content.valid()&&millis_since(f->texture_when)<=kMaxOutputAgeMs))&&
        (!temporal_mode||(f->texture_revision.binding==current.binding&&millis_since(f->texture_when)<=250))&&
        gs_texture_get_width(f->output_texture)==w&&gs_texture_get_height(f->output_texture)==h;

    if (!output_active) {
        obs_source_skip_video_filter(f->source);
        return;
    }
#ifdef SIGHT_HAVE_MOGE
    if(f->relight_enabled.load()){
        RelightControls controls;
        {
            std::unique_lock lock(f->input_mutex,std::try_to_lock);
            if(!lock||f->mode_id!="normal_moge2"||f->texture_generation!=f->generation.load()){
                obs_source_skip_video_filter(f->source);return;
            }
            controls=f->relight;
        }
        constexpr uint64_t max_live_normal_age_ms=250;
        if(!controls.enabled||!f->relight_effect||controls.strength<=0.f||
           gs_get_color_space()!=GS_CS_SRGB||obs_source_get_color_space(target,3,spaces)!=GS_CS_SRGB||
           obs_filter_get_target(f->source)!=target||obs_filter_get_parent(f->source)!=parent||
           f->texture_revision.binding!=current.binding||
           (content.valid()?!exact_current:millis_since(f->texture_captured)>max_live_normal_age_ms)){
            obs_source_skip_video_filter(f->source);return;
        }
        constexpr float radians=3.14159265358979323846f/180.f;
        const float az=controls.azimuth*radians,el=controls.elevation*radians;
        vec3 direction{};
        vec3_set(&direction,std::sin(az)*std::cos(el),-std::sin(el),std::cos(az)*std::cos(el));
        if(obs_source_process_filter_begin(f->source,GS_RGBA,OBS_NO_DIRECT_RENDERING)){
            auto* e=f->relight_effect;
            gs_effect_set_texture(gs_effect_get_param_by_name(e,"normal_image"),f->output_texture);
            gs_effect_set_vec3(gs_effect_get_param_by_name(e,"light_direction"),&direction);
            gs_effect_set_float(gs_effect_get_param_by_name(e,"strength"),controls.strength);
            gs_effect_set_float(gs_effect_get_param_by_name(e,"ambient"),controls.ambient);
            gs_effect_set_float(gs_effect_get_param_by_name(e,"intensity"),controls.intensity);
            obs_source_process_filter_end(f->source,e,w,h);
        }
        return;
    }
#endif
    auto *effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if (effect) {
        auto *image = gs_effect_get_param_by_name(effect, "image");
        if (image) {
            gs_effect_set_texture(image, f->output_texture);
            while (gs_effect_loop(effect, "Draw"))
                gs_draw_sprite(f->output_texture, 0, w, h);
        }
    }
}

} // namespace

struct obs_source_info sight_preprocessors_filter_info = {
    .id = "lll.sight.preprocessors_filter",
    .type = OBS_SOURCE_TYPE_FILTER,
    .output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name = name,
    .create = create,
    .destroy = destroy,
    .get_defaults = defaults,
    .get_properties = properties,
    .update = update,
    .video_render = render,
};
