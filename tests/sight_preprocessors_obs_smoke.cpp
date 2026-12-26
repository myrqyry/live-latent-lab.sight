#include <obs.h>
#include "../src/common/interop/gpu_frame_v1.h"
#include <graphics/vec4.h>
#include "../src/common/interop/renderloom_revision_v1.h"
#include "../src/core/sight_depth_v1.h"
#include "../src/core/sight_stereo_metric_v1.h"
#include <memory>
#include "../src/core/sight_flow_v1.h"
#include "../src/core/sight_gpu_map_v2.h"
#include <tuple>
#include "../src/core/sight_matte_v1.h"
#include "../src/core/sight_motion_v1.h"
#include <atomic>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <callback/proc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <util/platform.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <utility>

namespace {
constexpr uint32_t W = 320, H = 192;

std::mutex ui_mutex;
std::vector<std::pair<obs_task_t, void *>> ui_tasks;

void queue_ui(obs_task_t task, void *param, bool wait)
{
    if (wait) {
        std::cerr << "FAIL: synchronous UI task in test\n";
        return;
    }
    std::lock_guard lock(ui_mutex);
    ui_tasks.emplace_back(task, param);
}

void drain_ui()
{
    std::vector<std::pair<obs_task_t, void *>> ready;
    {
        std::lock_guard lock(ui_mutex);
        ready.swap(ui_tasks);
    }
    for (const auto &item : ready)
        item.first(item.second);
}

struct Pattern { gs_texture_t *tex = nullptr, *alternate=nullptr; bool changed=false; uint64_t revision=1; };
std::atomic<bool> provider_valid{true};
std::atomic<bool> gpu_available{true},gpu_malformed{false};
std::atomic<unsigned> gpu_visits{0},gpu_accepts{0},pattern_draws{0};
std::atomic<bool> alternate_requested{false};
bool flow_fixture=false;
const char *pattern_name(void *) { return "Preprocessors test pattern"; }
uint32_t pattern_width(void *) { return W; }
uint32_t pattern_height(void *) { return H; }

void *pattern_create(obs_data_t *, obs_source_t *source)
{
    auto *p = new Pattern;
    std::vector<uint8_t> rgba(W * H * 4);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            const auto i = (y * W + x) * 4;
            const bool block = x > 60 && x < 260 && y > 45 && y < 152;
            rgba[i] = block ? 245 : static_cast<uint8_t>(20 + x / 6);
            rgba[i + 1] = block ? 30 : static_cast<uint8_t>(90 + y / 3);
            rgba[i + 2] = block ? 60 : static_cast<uint8_t>(30 + y / 7);
            if(flow_fixture){
                const auto value=uint8_t(50+(((x*73856093u)^(y*19349663u))%156));
                rgba[i]=rgba[i+1]=rgba[i+2]=value;
            }
            rgba[i + 3] = 255;
            if(std::getenv("SIGHT_PREPROCESSORS_RELIGHT_ALPHA")&&x<W/8){
                rgba[i+3]=128;
                for(size_t c=0;c<3;++c)rgba[i+c]=uint8_t(unsigned(rgba[i+c])*128/255);
            }

        }
    const bool temporal=std::getenv("SIGHT_PREPROCESSORS_TEMPORAL")!=nullptr;
    auto base=[](int x,int y){return int(128+50*std::sin(x*.17)*std::cos(y*.19)+30*std::sin(x*.41+y*.23));};
    auto temporal_frame=[&](int shift){
        for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
            const int v=base(int(x)-shift,int(y))+int(((x*13+y*19+shift*7)%17))-8;
            const auto i=(y*W+x)*4;
            rgba[i]=uint8_t(std::clamp(v,0,255));rgba[i+1]=uint8_t(std::clamp(v+(shift?0:10),0,255));rgba[i+2]=uint8_t(std::clamp(v-(shift?0:10),0,255));rgba[i+3]=255;
        }
    };
    if(temporal)temporal_frame(0);
    if(std::getenv("SIGHT_PREPROCESSORS_CAMERA")){
        auto pattern=[](unsigned x,unsigned y){return uint8_t(35+(((x*73856093u)^(y*19349663u))%185));};
        for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
            const unsigned eye_x=x%(W/2)+(x>=W/2?8:0);
            auto i=(y*W+x)*4;
            rgba[i]=rgba[i+1]=rgba[i+2]=pattern(eye_x,y);rgba[i+3]=255;
        }
    }
    if(const char* path=std::getenv("SIGHT_PREPROCESSORS_FACE_RGBA")){
        std::ifstream file(path,std::ios::binary);
        std::vector<uint8_t> face((std::istreambuf_iterator<char>(file)),{});
        if(face.size()!=512u*512*4){delete p;return nullptr;}
        std::fill(rgba.begin(),rgba.end(),0);
        for(size_t i=3;i<rgba.size();i+=4)rgba[i]=255;
        for(unsigned y=0;y<H;++y)for(unsigned x=0;x<H;++x)
            std::memcpy(&rgba[(y*W+x+(W-H)/2)*4],&face[((y*512/H)*512+x*512/H)*4],4);
    }
    const uint8_t *bytes = rgba.data();
    obs_enter_graphics();
    p->tex = gs_texture_create(W, H, GS_RGBA, 1, &bytes, 0);
    if(std::getenv("SIGHT_PREPROCESSORS_MOGE_MODEL")||std::getenv("SIGHT_PREPROCESSORS_GPU_FRAME")||std::getenv("SIGHT_PREPROCESSORS_EXACT")||std::getenv("SIGHT_SKETCH_EXACT_MODEL")||std::getenv("SIGHT_DEPTH_EXACT_MODEL")||std::getenv("SIGHT_CUTOUT_EXACT_MODEL")){
        // A mirrored asymmetric pattern changes the actual spatial content.
        if(flow_fixture){
            const auto original=rgba;
            for(uint32_t y=0;y<H;++y)for(uint32_t x=0;x<W;++x)
                for(unsigned c=0;c<4;++c)
                    rgba[(y*W+x)*4+c]=original[(y*W+(x+W-5)%W)*4+c];
        }else
        for(uint32_t y=0;y<H;++y)
            for(uint32_t x=0;x<W/2;++x)
                for(unsigned c=0;c<4;++c)
                    std::swap(rgba[(y*W+x)*4+c],rgba[(y*W+W-1-x)*4+c]);
        p->alternate=gs_texture_create(W,H,GS_RGBA,1,&bytes,0);
    }
    if(temporal){temporal_frame(2);p->alternate=gs_texture_create(W,H,GS_RGBA,1,&bytes,0);}
    if(std::getenv("SIGHT_PREPROCESSORS_FACE_RGBA")){
        std::fill(rgba.begin(),rgba.end(),0);
        for(size_t i=3;i<rgba.size();i+=4)rgba[i]=255;
        p->alternate=gs_texture_create(W,H,GS_RGBA,1,&bytes,0);
    }
    obs_leave_graphics();
    if(std::getenv("SIGHT_PREPROCESSORS_RELIGHT")||std::getenv("SIGHT_PREPROCESSORS_GPU_FRAME")||std::getenv("SIGHT_PREPROCESSORS_EXACT")||std::getenv("SIGHT_SKETCH_EXACT_MODEL")||std::getenv("SIGHT_DEPTH_EXACT_MODEL")||std::getenv("SIGHT_CUTOUT_EXACT_MODEL")){
        proc_handler_add(obs_source_get_proc_handler(source),RENDERLOOM_REVISION_DECL_V1,
            [](void*context,calldata_t*a){
                auto*p=static_cast<renderloom_revision_provider_v1*>(calldata_ptr(a,"provider"));
                if(p&&p->size==sizeof(*p)&&p->abi==RENDERLOOM_REVISION_ABI_V1){
                    p->context=context;
                    p->read=[](void*opaque,uint64_t*g,uint64_t*r)->int{
                        if(!provider_valid)return 0;
                        *g=1;*r=static_cast<Pattern*>(opaque)->revision;return 1;
                    };
                }
            },p);
    }
    if(std::getenv("SIGHT_PREPROCESSORS_GPU_FRAME")){
        proc_handler_add(obs_source_get_proc_handler(source),SYNAPSE_GPU_FRAME_DECL_V1,
            [](void*context,calldata_t*a){
                auto*p=static_cast<synapse_gpu_frame_provider_v1*>(calldata_ptr(a,"provider"));
                if(p&&p->size==sizeof(*p)&&p->abi==SYNAPSE_GPU_FRAME_ABI_V1){
                    p->context=context;
                    p->visit=[](void*opaque,synapse_gpu_frame_visitor_v1 visitor,void*ctx)->int{
                        ++gpu_visits;
                        if(!gpu_available)return 0;
                        auto*p=static_cast<Pattern*>(opaque);
                        synapse_gpu_frame_v1 frame{sizeof(frame),SYNAPSE_GPU_FRAME_ABI_V1,p->tex,W,H,gpu_malformed?0u:1u,1};
                        const int ok=visitor(ctx,&frame);
                        if(ok)++gpu_accepts;
                        return ok;
                    };
                }
            },p);
    }
    return p;
}
void pattern_destroy(void *data)
{
    auto *p = static_cast<Pattern *>(data);
    obs_enter_graphics();
    if (p->tex) gs_texture_destroy(p->tex);
    if(p->alternate)gs_texture_destroy(p->alternate);
    obs_leave_graphics();
    delete p;
}
void pattern_tick(void*data,float){
    auto*p=static_cast<Pattern*>(data);
    if(!p->alternate)return;
    const bool requested=alternate_requested.load();
    if(requested==p->changed)return;
    obs_enter_graphics();
    p->changed=requested;++p->revision;
    obs_leave_graphics();
}
void pattern_render(void *data, gs_effect_t *)
{
    ++pattern_draws;
    auto *p = static_cast<Pattern *>(data);
    if (auto*t=p->changed?p->alternate:p->tex) obs_source_draw(t, 0, 0, W, H, false);
}

obs_source_info pattern_info = {
    .id = "preprocessors_smoke_pattern",
    .type = OBS_SOURCE_TYPE_INPUT,
    .output_flags = OBS_SOURCE_VIDEO,
    .get_name = pattern_name,
    .create = pattern_create,
    .destroy = pattern_destroy,
    .get_width = pattern_width,
    .get_height = pattern_height,
    .video_tick = pattern_tick,
    .video_render = pattern_render,
};

bool render(obs_source_t *source, std::vector<uint8_t> &pixels)
{
    obs_enter_graphics();
    auto *surface = gs_stagesurface_create(W, H, GS_RGBA);
    auto *target = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    bool success = false;
    if (surface && target && gs_texrender_begin(target, W, H)) {
        vec4 transparent{};
        gs_clear(GS_CLEAR_COLOR,&transparent,0.f,0);
        gs_projection_push();
        gs_matrix_push();
        gs_matrix_identity();
        gs_ortho(0.f, float(W), 0.f, float(H), -100.f, 100.f);
        obs_source_video_render(source);
        gs_matrix_pop();
        gs_projection_pop();
        gs_texrender_end(target);
        auto *tex = gs_texrender_get_texture(target);
        if (tex) {
            gs_stage_texture(surface, tex);
            uint8_t *bytes = nullptr;
            uint32_t stride = 0;
            if (gs_stagesurface_map(surface, &bytes, &stride)) {
                if (stride >= W * 4) {
                    pixels.resize(size_t(W) * H * 4);
                    for (uint32_t y = 0; y < H; ++y)
                        std::memcpy(pixels.data() + size_t(y) * W * 4,
                                    bytes + size_t(y) * stride, W * 4);
                    success = true;
                }
                gs_stagesurface_unmap(surface);
            }
        }
    }
    if (surface) gs_stagesurface_destroy(surface);
    if (target) gs_texrender_destroy(target);
    obs_leave_graphics();
    drain_ui();
    return success;
}

size_t changed(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
    if (a.size() != b.size()) return 0;
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); i += 4)
        if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2])
            ++diff;
    return diff;
}
// OBS defers video-source updates until its next video tick. Wait for the
// source's update signal before sampling counters for the new generation.
bool apply_video_update(obs_source_t *filter, obs_data_t *settings)
{
    std::atomic<bool> applied{false};
    auto *handler = obs_source_get_signal_handler(filter);
    auto callback = [](void *data, calldata_t *) {
        static_cast<std::atomic<bool> *>(data)->store(true);
    };
    signal_handler_connect(handler, "update", callback, &applied);
    obs_source_update(filter, settings);
    for (int i = 0; i < 100 && !applied.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    signal_handler_disconnect(handler, "update", callback, &applied);
    if (!applied.load())
        std::cerr << "FAIL: deferred OBS settings update was not applied\n";
    return applied.load();
}

int64_t stat(obs_source_t *filter, const char *key)
{
    calldata_t args;
    calldata_init(&args);
    const bool called = proc_handler_call(
        obs_source_get_proc_handler(filter),
        std::strcmp(key, "teed_completed") == 0
            ? "sight_preprocessor_teed_stats_v1"
            : std::strcmp(key, "pidinet_completed") == 0
            ? "sight_preprocessor_pidinet_stats_v1"
            : std::strcmp(key, "hed_completed") == 0
            ? "sight_preprocessor_hed_stats_v1"
            : "sight_preprocessor_stats_v1",
        &args);
    const int64_t count = called ? calldata_int(&args, key) : -1;
    calldata_free(&args);
    return count;
}
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        std::cerr << "Usage: sight_preprocessors_obs_smoke /path/to/module.so /path/to/data\n";
        return 2;
    }
    if (!obs_startup("en-US", std::getenv("SIGHT_SMOKE_MODULE_CONFIG_ROOT"), nullptr)) return 1;
    obs_set_ui_task_handler(queue_ui);
    obs_video_info video{};
    video.graphics_module = "libobs-opengl";
    video.fps_num = 30;
    video.fps_den = 1;
    video.base_width = W;
    video.base_height = H;
    video.output_width = W;
    video.output_height = H;
    video.output_format = VIDEO_FORMAT_RGBA;
    video.colorspace = VIDEO_CS_DEFAULT;
    video.range = VIDEO_RANGE_DEFAULT;
    video.scale_type = OBS_SCALE_DISABLE;
    if (obs_reset_video(&video) != OBS_VIDEO_SUCCESS) {
        std::cerr << "FAIL: OBS OpenGL video initialization\n";
        obs_shutdown();
        return 1;
    }
    obs_module_t *module = nullptr;
    if (obs_open_module(&module, argv[1], argv[2]) != MODULE_SUCCESS ||
        !obs_init_module(module)) {
        std::cerr << "FAIL: native plugin did not load\n";
        obs_shutdown();
        return 1;
    }
    size_t index = 0, count = 0;
    const char *type = nullptr;
    bool found_sight = false, found_unified = false, found_preprocessors = false;
    while (obs_enum_filter_types(index++, &type)) {
        ++count;
        if (std::strcmp(type, "lll.sight.preprocessors_filter") == 0)
            found_preprocessors = true;
        if (std::strcmp(type, "lll.sight.unified_tracking_filter") == 0)
            found_unified = true;
        if (std::strcmp(type, "lll.sight.neural_enhance_filter") == 0)
            found_sight = true;
    }
    const char *display = obs_source_get_display_name("lll.sight.preprocessors_filter");
    if (!found_preprocessors || !found_unified || !found_sight || !display ||
        std::strcmp(display, "lll.sight Preprocessors") != 0 ||
        (obs_get_source_output_flags("lll.sight.preprocessors_filter") &
             OBS_SOURCE_CAP_OBSOLETE) != 0) {
        std::cerr << "FAIL: unified preprocessors not exposed from Sight\n";
        obs_shutdown(); return 1;
    }
    auto *properties = obs_get_source_properties("lll.sight.preprocessors_filter");
    auto *modes = properties ? obs_properties_get(properties, "mode_id") : nullptr;
    bool native_found = false, neural_exposed = false, teed_listed = false;
    bool pidinet_listed = false, scribble_pidinet_listed = false;
    bool hed_listed = false, scribble_hed_listed = false, face_listed=false,rtmw_listed=false,moge_listed=false;
    if (modes) for (size_t i = 0; i < obs_property_list_item_count(modes); ++i) {
        const std::string id = obs_property_list_item_string(modes, i);
        if (id == "standard_lineart" && !obs_property_list_item_disabled(modes, i))
            native_found = true;
        if(id=="normal_moge2"&&!obs_property_list_item_disabled(modes,i))moge_listed=true;
        if(id=="rtmw_pose"&&!obs_property_list_item_disabled(modes,i))rtmw_listed=true;
        if(id=="mediapipe_face"&&!obs_property_list_item_disabled(modes,i))face_listed=true;
        if (id == "anime_lineart")
            neural_exposed = true;
        if (id == "teed" && !obs_property_list_item_disabled(modes, i))
            teed_listed = true;
        if (id == "pidinet" && !obs_property_list_item_disabled(modes, i))
            pidinet_listed = true;
        if (id == "scribble_pidinet" &&
            !obs_property_list_item_disabled(modes, i))
            scribble_pidinet_listed = true;
        if (id == "hed" && !obs_property_list_item_disabled(modes, i))
            hed_listed = true;
        if (id == "scribble_hed" && !obs_property_list_item_disabled(modes, i))
            scribble_hed_listed = true;
    }
    bool moge_controls=!moge_listed;
    if(moge_listed&&modes){
        auto* settings=obs_data_create();
        auto* toggle=obs_properties_get(properties,"moge_relight");
        auto* strength=obs_properties_get(properties,"moge_light_strength");
        auto* status=obs_properties_get(properties,"moge_status");
        if(toggle&&strength&&status){
            obs_data_set_string(settings,"mode_id","normal_moge2");
            obs_property_modified(modes,settings);
            const bool normals_only=obs_property_visible(toggle)&&obs_property_visible(status)&&
                !obs_property_visible(strength);
            obs_data_set_bool(settings,"moge_relight",true);
            obs_property_modified(toggle,settings);
            const bool relight=obs_property_visible(strength);
            obs_data_set_string(settings,"mode_id","teed");
            obs_property_modified(modes,settings);
            moge_controls=normals_only&&relight&&!obs_property_visible(toggle)&&
                !obs_property_visible(status)&&!obs_property_visible(strength);
        }
        obs_data_release(settings);
    }
    if (properties) obs_properties_destroy(properties);
    if (!native_found || neural_exposed || !teed_listed ||
        !pidinet_listed || !scribble_pidinet_listed ||
        !hed_listed || !scribble_hed_listed) {
        std::cerr << "FAIL: native mode unavailable or incomplete neural mode exposed\n";
        obs_shutdown(); return 1;
    }

    if(std::getenv("SIGHT_PREPROCESSORS_GPU_FRAME"))provider_valid=false;
    obs_register_source(&pattern_info);
    obs_source_t *source = obs_source_create("preprocessors_smoke_pattern",
                                              "Native input", nullptr, nullptr);
    std::vector<uint8_t> baseline, output, previous;
    if (!source || !render(source, baseline)) {
        std::cerr << "FAIL: source baseline readback\n";
        obs_shutdown(); return 1;
    }

    if(std::getenv("SIGHT_GPU_DETAIL_TEST")){
        obs_source_inc_showing(source);obs_set_output_source(0,source);
        auto* cfg=obs_data_create();obs_data_set_double(cfg,"strength",0.0);
        auto* filter=obs_source_create_private("lll.sight.gpu_detail_filter","GPU detail fixture",cfg);
        bool ok=filter!=nullptr;
        if(filter){
            obs_source_filter_add(source,filter);
            auto* props=obs_source_properties(filter);
            ok=ok&&props&&obs_properties_get(props,"strength")&&obs_properties_get(props,"noise_floor")&&obs_properties_get(props,"halo_limit");
            if(props)obs_properties_destroy(props);
            ok=ok&&render(source,output)&&output==baseline;
            obs_data_set_double(cfg,"strength",1.0);obs_data_set_double(cfg,"noise_floor",0.0);
            obs_data_set_double(cfg,"halo_limit",.04);obs_source_update(filter,cfg);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            bool active=render(source,output)&&changed(baseline,output)>100;
            std::cout<<"GPU_DETAIL changed="<<changed(baseline,output)<<"\n";
            bool alpha=output.size()==baseline.size(),bounded=alpha;
            if(alpha)for(size_t i=0;i<output.size();i+=4){
                alpha=alpha&&output[i+3]==baseline[i+3];
                for(int c=0;c<3;++c)bounded=bounded&&std::abs(int(output[i+c])-int(baseline[i+c]))<=12;
            }
            obs_data_set_double(cfg,"noise_floor",1.0);obs_source_update(filter,cfg);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            bool suppressed=render(source,output)&&output==baseline;
            obs_data_set_double(cfg,"strength",0.0);obs_source_update(filter,cfg);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            bool dry=render(source,output)&&output==baseline;
            std::cout<<"GPU_DETAIL active="<<active<<" alpha="<<alpha<<" bounded="<<bounded<<" suppressed="<<suppressed<<" dry="<<dry<<"\n";
            ok=ok&&active&&alpha&&bounded&&suppressed&&dry;
            obs_source_filter_remove(source,filter);obs_source_release(filter);
        }
        obs_data_release(cfg);obs_set_output_source(0,nullptr);obs_source_dec_showing(source);obs_source_release(source);obs_shutdown();
        return ok?0:1;
    }

    if(std::getenv("SIGHT_PREPROCESSORS_CAMERA")){
        obs_source_inc_showing(source);obs_set_output_source(0,source);
        const auto path=std::filesystem::temp_directory_path()/("sight-camera-"+std::to_string(os_gettime_ns())+".sightcam");
        {std::ofstream file(path);file<<"SIGHT_CAMERA_V1 320 192 240 242 159.5 95.5 -0.28 0.08 0.001 -0.002 0\n";}
        auto* cfg=obs_data_create();obs_data_set_string(cfg,"mode_id","lens_correction");
        obs_data_set_string(cfg,"camera_profile_path",path.string().c_str());
        auto* filter=obs_source_create_private("lll.sight.preprocessors_filter","Camera test",cfg);
        if(!filter)return 1;
        obs_source_filter_add(source,filter);
        auto stats=[&](){
            calldata_t d{};bool called=proc_handler_call(obs_source_get_proc_handler(filter),"sight_preprocessor_camera_stats_v1",&d);
            auto result=std::make_pair(called&&calldata_int(&d,"accepted")==1,calldata_int(&d,"stereo_valid_pixels"));
            calldata_free(&d);return result;
        };
        auto await=[&](auto predicate){
            auto count=stat(filter,"completed");
            for(int i=0;i<150;++i){
                if(render(source,output)&&stat(filter,"completed")>count&&predicate())return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            const auto [accepted,pixels]=stats();
            std::cout<<"CAMERA_WAIT_FAIL count="<<count<<" completed="<<stat(filter,"completed")<<" captured="<<stat(filter,"captures")<<" accepted="<<accepted<<" pixels="<<pixels<<" diff="<<changed(output,baseline)<<std::endl;
            return false;
        };
        bool lens=await([&]{return stats().first&&changed(output,baseline)>W*H/5;});
        obs_data_set_double(cfg,"lens_strength",0);obs_source_update(filter,cfg);
        bool zero=await([&]{return stats().first&&output==baseline;});
        obs_data_set_double(cfg,"lens_strength",1);obs_data_set_string(cfg,"camera_profile_path","/nonexistent.sightcam");obs_source_update(filter,cfg);
        bool invalid=await([&]{return !stats().first&&output==baseline;});
        obs_data_set_string(cfg,"mode_id","stereo_depth");obs_data_set_int(cfg,"stereo_search",32);obs_source_update(filter,cfg);
        bool disparity=await([&]{
            auto [ok,n]=stats();
            if(!ok||n<W*H/8)return false;
            double mean=0,mask=0;int count=0;
            for(unsigned y=20;y<H-20;++y)for(unsigned x=48;x<116;++x){
                mean+=output[(y*W+x)*4];mask+=output[(y*W+x+W/2)*4];++count;
            }
            return std::abs(mean/count-63.75)<6&&mask/count>245;
        });
        obs_data_set_bool(cfg,"stereo_metric",true);obs_data_set_double(cfg,"stereo_focal",160.);
        obs_data_set_double(cfg,"stereo_baseline",.1);obs_data_set_double(cfg,"stereo_near",1.);obs_data_set_double(cfg,"stereo_far",3.);
        obs_source_update(filter,cfg);
        bool metric=await([&]{
            if(!stats().first)return false;
            double sum=0;int n=0;
            for(unsigned y=20;y<H-20;++y)for(unsigned x=48;x<116;++x){sum+=output[(y*W+x)*4];++n;}
            return std::abs(sum/n-127.5)<8;
        });
        auto snapshot=std::make_unique<sight_stereo_metric_v1>();
        snapshot->abi_version=SIGHT_STEREO_METRIC_ABI_V1;snapshot->struct_size=sizeof(*snapshot);
        auto read_metric=[&](int age){
            calldata_t d{};calldata_set_ptr(&d,"snapshot",snapshot.get());calldata_set_int(&d,"max_age_ms",age);
            bool ok=proc_handler_call(obs_source_get_proc_handler(filter),SIGHT_STEREO_METRIC_PROC_V1,&d)&&calldata_bool(&d,"available");
            calldata_free(&d);return ok;
        };
        bool metric_data=await([&]{
            if(!read_metric(250)||snapshot->width!=W/2||snapshot->height!=H||snapshot->pair_width!=W||!snapshot->sequence)return false;
            double mean=0;unsigned n=0;
            for(unsigned y=20;y<H-20;++y)for(unsigned x=48;x<116;++x){float z=snapshot->meters[y*snapshot->width+x];if(z>0){mean+=z;++n;}}
            return n>9000&&std::abs(mean/n-2.)<.06&&snapshot->meters[0]==0;
        });
        auto rig=path;rig.replace_extension(".sightstereo");
        {std::ofstream file(rig);file<<"SIGHT_STEREO_V1 160 192 160 160 79.5 95.5 0 0 0 0 0 160 160 79.5 95.5 0 0 0 0 0 1 0 0 0 1 0 0 0 1 -0.1 0 0\n";}
        obs_data_set_string(cfg,"stereo_profile_path",rig.string().c_str());
        obs_data_set_double(cfg,"stereo_baseline",0);obs_data_set_double(cfg,"stereo_focal",0);obs_source_update(filter,cfg);
        bool calibrated=await([&]{return stats().first&&read_metric(250)&&std::abs(snapshot->meters[96*snapshot->width+80]-2)<.06;});
        obs_data_set_bool(cfg,"stereo_color_pair",true);obs_source_update(filter,cfg);
        bool color_pair=await([&]{return stats().first&&read_metric(250)&&output==baseline;});
        snapshot->abi_version=0;bool bad_abi=!read_metric(250);snapshot->abi_version=SIGHT_STEREO_METRIC_ABI_V1;
        obs_source_set_enabled(filter,false);
        bool disabled=!read_metric(250);
        obs_source_set_enabled(filter,true);
        obs_data_set_string(cfg,"stereo_profile_path","/nonexistent.sightstereo");obs_source_update(filter,cfg);
        bool revoked=await([&]{return !stats().first&&output==baseline&&!read_metric(250);});
        revoked&=disabled&&bad_abi&&!read_metric(0)&&!read_metric(251);
        std::filesystem::remove(rig);
        obs_data_set_string(cfg,"stereo_profile_path","");
        obs_data_set_double(cfg,"stereo_baseline",0.);obs_source_update(filter,cfg);
        bool metric_reject=await([&]{return !stats().first&&output==baseline;});
        auto props=obs_source_properties(filter);bool controls=props&&obs_properties_get(props,"stereo_search")&&obs_property_visible(obs_properties_get(props,"stereo_search"));
        if(props)obs_properties_destroy(props);
        std::cout<<"CAMERA_OBS lens="<<lens<<" zero="<<zero<<" invalid="<<invalid<<" disparity="<<disparity<<" metric="<<metric<<" rejected="<<metric_reject<<" controls="<<controls<<" metric_data="<<metric_data<<" calibrated="<<calibrated<<" revoked="<<revoked<<" color_pair="<<color_pair<<std::endl;
        obs_set_output_source(0,nullptr);obs_source_dec_showing(source);obs_data_release(cfg);obs_source_filter_remove(source,filter);obs_source_release(filter);obs_source_release(source);
        std::filesystem::remove(path);drain_ui();obs_shutdown();
        return lens&&zero&&invalid&&disparity&&metric&&metric_reject&&controls&&metric_data&&calibrated&&revoked&&color_pair?0:1;
    }

    if(std::getenv("SIGHT_PREPROCESSORS_TEMPORAL")){
        obs_source_inc_showing(source);obs_set_output_source(0,source);
        std::vector<uint8_t> alternate;
        alternate_requested=true;
        bool switched=false;
        for(int i=0;i<80;++i){
            if(render(source,alternate)&&alternate!=baseline){switched=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        alternate_requested=false;
        bool returned=false;
        for(int i=0;i<80;++i){
            if(render(source,output)&&output==baseline){returned=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        auto* cfg=obs_data_create();obs_data_set_string(cfg,"mode_id","temporal_denoise");
        obs_data_set_double(cfg,"temporal_strength",.85);obs_data_set_double(cfg,"temporal_tolerance",32);
        auto* filter=obs_source_create_private("lll.sight.preprocessors_filter","Temporal test",cfg);
        if(!filter)return 1;
        obs_source_filter_add(source,filter);
        auto reused=[&](){
            calldata_t d{};const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_preprocessor_temporal_stats_v1",&d);
            const auto n=calldata_int(&d,"reused_pixels");calldata_free(&d);return ok?n:0;
        };
        bool first=false;
        for(int i=0;i<100;++i){
            if(render(source,output)&&stat(filter,"completed")>0&&output==baseline){first=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        alternate_requested=true;
        bool wet=false;
        for(int i=0;i<150;++i){
            if(render(source,output)&&reused()>W*H/10&&changed(output,alternate)>W*H/20&&changed(output,baseline)>W*H/20){wet=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const auto legacy=output;
        alternate_requested=false;
        auto before_clip=stat(filter,"completed");
        obs_data_set_double(cfg,"temporal_variance_sigma",1.5);obs_source_update(filter,cfg);
        bool clip_reset=false;
        for(int i=0;i<100;++i){
            if(render(source,output)&&stat(filter,"completed")>before_clip&&output==baseline){clip_reset=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        alternate_requested=true;
        bool clipped=false;
        double legacy_chroma=0,clipped_chroma=0;
        auto chroma_error=[&](const std::vector<uint8_t>& pixels){
            double error=0;
            if(pixels.size()!=alternate.size())return 1e12;
            for(size_t i=0;i<pixels.size();i+=4)
                error+=std::abs((int(pixels[i])-int(pixels[i+2]))-(int(alternate[i])-int(alternate[i+2])));
            return error;
        };
        legacy_chroma=chroma_error(legacy);
        for(int i=0;i<150;++i){
            if(render(source,output)&&reused()>W*H/10&&changed(output,alternate)>W*H/20){
                clipped_chroma=chroma_error(output);
                if(legacy_chroma>1000&&clipped_chroma<legacy_chroma*.6){clipped=true;break;}
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        std::cout<<"TEMPORAL_VARIANCE_OBS reset="<<clip_reset<<" clipped="<<clipped<<" legacy_chroma="<<legacy_chroma<<" clipped_chroma="<<clipped_chroma<<std::endl;
        auto* props=obs_source_properties(filter);
        bool controls=props&&obs_properties_get(props,"temporal_variance_sigma")&&obs_property_visible(obs_properties_get(props,"temporal_variance_sigma"))&&obs_properties_get(props,"temporal_strength")&&obs_property_visible(obs_properties_get(props,"temporal_strength"))&&obs_properties_get(props,"temporal_tolerance")&&obs_property_visible(obs_properties_get(props,"temporal_tolerance"));
        if(props)obs_properties_destroy(props);
        auto count=stat(filter,"completed");
        obs_data_set_double(cfg,"temporal_strength",0);obs_source_update(filter,cfg);obs_data_release(cfg);
        bool dry=false;
        for(int i=0;i<100;++i){
            if(render(source,output)&&stat(filter,"completed")>count&&output==alternate&&reused()==0){dry=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        std::cout<<"TEMPORAL_OBS switched="<<switched<<" returned="<<returned<<" first="<<first<<" wet="<<wet<<" dry="<<dry<<" controls="<<controls<<std::endl;
        obs_set_output_source(0,nullptr);obs_source_dec_showing(source);obs_source_filter_remove(source,filter);
        obs_source_release(filter);obs_source_release(source);drain_ui();obs_shutdown();
        return switched&&returned&&first&&wet&&dry&&controls&&clip_reset&&clipped?0:1;
    }

    if(const char* model=std::getenv("SIGHT_PREPROCESSORS_MOGE_MODEL")){
        auto* cfg=obs_data_create();
        obs_data_set_string(cfg,"mode_id","normal_moge2");
        obs_data_set_string(cfg,"moge_model_path",model);
        auto* filter=obs_source_create("lll.sight.preprocessors_filter","MoGe normals",cfg,nullptr);
        obs_data_release(cfg);
        bool detected=false,motion=false,missing=false,restored=false,switched=false;
        bool ready_status=false,missing_status=false;
        const auto status_contains=[&](const char* phrase){
            auto* props=obs_source_properties(filter);
            auto* status=props?obs_properties_get(props,"moge_status"):nullptr;
            const bool found=status&&std::string(obs_property_description(status)).find(phrase)!=std::string::npos;
            if(props)obs_properties_destroy(props);
            return found;
        };
        const bool relight=std::getenv("SIGHT_PREPROCESSORS_RELIGHT")!=nullptr;
        bool neutral=!relight,directional=!relight,return_map=!relight,alpha_ok=!relight,stale_ok=!relight;
        bool reuse_ok=!relight;
        auto normal_pixels=[&](){
            size_t count=0;
            for(size_t i=0;i+3<output.size();i+=4){
                if(output[i+2]>160&&output[i+2]>output[i]&&output[i+2]>output[i+1])++count;
            }
            return count;
        };
        size_t ink=0;
        auto wait_normal=[&](int64_t before){
            for(int i=0;i<300;++i){
                if(render(source,output)&&stat(filter,"completed")>before&&
                   normal_pixels()>W*H/8&&changed(baseline,output)>W*H/4){
                    ink=normal_pixels();return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            return false;
        };
        auto select=[&](const char* key,const char* value){
            auto* d=obs_data_create();obs_data_set_string(d,key,value);
            obs_source_update(filter,d);obs_data_release(d);
        };
        if(filter&&moge_listed){
            obs_source_filter_add(source,filter);
            detected=wait_normal(0);
            if(!relight){
                const auto original_map=output;
                const auto motion_start=stat(filter,"completed");
                alternate_requested=true;
                for(int i=0;i<300&&detected;++i){
                    if(render(source,output)&&stat(filter,"completed")>motion_start+1&&
                       normal_pixels()>W*H/8&&changed(original_map,output)>W*H/10){motion=true;break;}
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                alternate_requested=false;
            }else motion=true;
            if(relight&&detected){
                auto control=[&](bool enabled,double strength,double azimuth,double ambient,double intensity){
                    auto* d=obs_data_create();
                    obs_data_set_bool(d,"moge_relight",enabled);
                    obs_data_set_double(d,"moge_light_strength",strength);
                    obs_data_set_double(d,"moge_light_azimuth",azimuth);
                    obs_data_set_double(d,"moge_light_elevation",0.);
                    obs_data_set_double(d,"moge_light_ambient",ambient);
                    obs_data_set_double(d,"moge_light_intensity",intensity);
                    obs_source_update(filter,d);obs_data_release(d);
                };
                const auto map=output;
                auto wait_image=[&](std::vector<uint8_t>& pixels,auto check){
                    for(int i=0;i<80;++i){
                        if(render(source,pixels)&&check(pixels))return true;
                        std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    }
                    return false;
                };
                control(true,0.,0.,.15,1.25);
                neutral=wait_image(output,[&](const auto& pixels){return changed(baseline,pixels)==0;});
                auto luma=[](const std::vector<uint8_t>& image){
                    uint64_t sum=0;
                    for(size_t i=0;i<image.size();i+=4)sum+=image[i]+image[i+1]+image[i+2];
                    return sum;
                };
                std::vector<uint8_t> bright,dark;
                auto bright_pixel_check=[&](const auto& pixels){
                    return pixels!=map&&changed(baseline,pixels)>W*H/4&&luma(pixels)>luma(baseline);
                };
                auto dark_pixel_check=[&](const auto& pixels){
                    return pixels!=map&&changed(baseline,pixels)>W*H/4&&luma(pixels)<luma(baseline)/2;
                };
                auto uploads=[&](){
                    calldata_t args{};
                    const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_preprocessor_buffer_stats_v1",&args);
                    const auto count=ok?calldata_int(&args,"uploads"):-1;
                    calldata_free(&args);
                    return count;
                };
                bool b=false,d=false;
                for(int retry=0;retry<5&&!reuse_ok;++retry){
                    control(true,1.,0.,.15,1.25);
                    b=wait_image(bright,bright_pixel_check);
                    const auto before=uploads();
                    control(true,1.,180.,.15,1.25);
                    d=wait_image(dark,dark_pixel_check);
                    reuse_ok=b&&d&&before>0&&uploads()==before;
                }
                std::cout<<"SIGHT_MOGE_LIGHT_LEVELS original="<<luma(baseline)<<" front="<<luma(bright)
                         <<" rear="<<luma(dark)<<" front_valid="<<b<<" rear_valid="<<d<<std::endl;
                directional=b&&d&&changed(baseline,bright)>W*H/4&&
                    changed(baseline,dark)>W*H/4&&luma(bright)>luma(dark)+uint64_t(W)*H*15;
                alpha_ok=b&&d;
                if(std::getenv("SIGHT_PREPROCESSORS_RELIGHT_ALPHA")){
                    bool translucent=false;
                    for(size_t j=3;j<baseline.size();j+=4)translucent=translucent||(baseline[j]>0&&baseline[j]<255);
                    alpha_ok=alpha_ok&&translucent;
                }
                if(alpha_ok)for(size_t j=3;j<baseline.size();j+=4)
                    alpha_ok=alpha_ok&&bright[j]==baseline[j]&&dark[j]==baseline[j];
                // A certified static input can reuse its exact normal indefinitely.
                // Drop certification and wait for a new LIVE result before testing age.
                provider_valid=false;
                std::vector<uint8_t> live;
                const auto live_before=uploads();
                const bool live_ready=wait_image(live,[&](const auto& pixels){
                    return uploads()>live_before&&dark_pixel_check(pixels);
                });
                // No render during the pause, so every available normal
                // was captured before the freshness deadline.
                std::this_thread::sleep_for(std::chrono::milliseconds(350));
                stale_ok=live_ready&&render(source,output)&&output==baseline;
                control(false,1.,0.,.15,1.25);
                return_map=wait_image(output,[&](const auto& pixels){return pixels==map;});
                if(!return_map){
                    size_t alpha_diff=0,opaque_diff=0;
                    for(size_t j=0;j<map.size();j+=4){
                        if(!std::equal(map.begin()+j,map.begin()+j+4,output.begin()+j)){
                            if(baseline[j+3]==255)++opaque_diff;else ++alpha_diff;
                        }
                    }
                    std::cout<<"SIGHT_MOGE_MAP_DIFF opaque="<<opaque_diff<<" translucent="<<alpha_diff<<std::endl;
                }
                std::cout<<"SIGHT_MOGE_RELIGHT neutral="<<neutral<<" direction="<<directional
                         <<" alpha="<<alpha_ok<<" stale="<<stale_ok<<" map_return="<<return_map<<" same_map="<<reuse_ok<<std::endl;
            }
            const auto failed=stat(filter,"failed");
            ready_status=status_contains("LiteRT GPU ready");
            select("moge_model_path","/nonexistent");
            for(int i=0;i<150;++i){
                if(render(source,output)&&changed(baseline,output)==0&&stat(filter,"failed")>failed){missing=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            missing_status=status_contains("original video retained");
            auto before=stat(filter,"completed");select("moge_model_path",model);restored=wait_normal(before);
            select("mode_id","off");
            bool off=false;
            for(int i=0;i<100;++i){
                if(render(source,output)&&changed(baseline,output)==0){off=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            before=stat(filter,"completed");select("mode_id","normal_moge2");switched=off&&wait_normal(before);
            obs_source_filter_remove(source,filter);
        }
        std::cout<<"SIGHT_MOGE_NORMAL listed="<<moge_listed<<" detected="<<detected<<" front_pixels="<<ink
                 <<" changed_input="<<motion<<" missing="<<missing<<" restored="<<restored<<" switched="<<switched
                 <<" ready_status="<<ready_status<<" missing_status="<<missing_status
                 <<" controls="<<moge_controls<<" rtmw="<<rtmw_listed<<std::endl;
        if(filter)obs_source_release(filter);
        obs_source_release(source);drain_ui();obs_wait_for_destroy_queue();obs_shutdown();
        return !(moge_listed&&detected&&motion&&missing&&restored&&switched&&ready_status&&missing_status&&neutral&&directional&&alpha_ok&&stale_ok&&return_map&&reuse_ok);
    }
    const char* pose_model=std::getenv("SIGHT_PREPROCESSORS_RTMW_MODEL");
    if(const char* model=pose_model?pose_model:std::getenv("SIGHT_PREPROCESSORS_FACE_MODEL")){
        const bool pose=pose_model!=nullptr;
        const bool listed=pose?rtmw_listed:face_listed;
        const char* model_key=pose?"rtmw_model_path":"face_model_path";
        const char* runtime=std::getenv("SIGHT_PREPROCESSORS_FACE_RUNTIME");
        auto* cfg=obs_data_create();
        obs_data_set_string(cfg,"mode_id",pose?"rtmw_pose":"mediapipe_face");
        obs_data_set_string(cfg,model_key,model);
        if(pose){
            const char* detector=std::getenv("SIGHT_PREPROCESSORS_RTMW_DETECTOR");
            obs_data_set_string(cfg,"rtmw_detector_path",detector?detector:"");
        }
        obs_data_set_string(cfg,"face_runtime_path",runtime?runtime:"");
        auto* filter=obs_source_create("lll.sight.preprocessors_filter","Face guide",cfg,nullptr);
        obs_data_release(cfg);
        bool detected=false,cleared=false,missing=false,restored=false,switched=!pose;
        auto gray_ink=[&](){
            size_t ink=0;bool gray=true;
            for(size_t p=0;p<output.size();p+=4){
                gray &= output[p]==output[p+1]&&output[p]==output[p+2];
                ink+=output[p]>64;
            }
            return gray?ink:0;
        };
        size_t count=0;
        if(filter&&listed){
            obs_source_filter_add(source,filter);
            for(int i=0;i<180;++i){
                if(render(source,output)&&stat(filter,"completed")>0){
                    count=gray_ink();
                    if(count>50&&count<W*H/3&&changed(baseline,output)>W*H/10){detected=true;break;}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            const auto before=stat(filter,"completed");
            alternate_requested=true;
            const auto before_fail=stat(filter,"failed");
            for(int i=0;i<150;++i){
                if(render(source,output)&&stat(filter,"completed")>before+1){
                    size_t rgb=0;for(size_t j=0;j<output.size();j+=4)rgb+=output[j]+output[j+1]+output[j+2];
                    if(rgb==0&&stat(filter,"failed")==before_fail){cleared=true;break;}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            alternate_requested=false;
            cfg=obs_data_create();obs_data_set_string(cfg,model_key,"/sight-qualification/nonexistent.task");
            obs_source_update(filter,cfg);obs_data_release(cfg);
            auto failures=stat(filter,"failed");
            for(int i=0;i<100;++i){
                if(render(source,output)&&changed(baseline,output)==0&&stat(filter,"failed")>failures){missing=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            cfg=obs_data_create();obs_data_set_string(cfg,model_key,model);obs_source_update(filter,cfg);obs_data_release(cfg);
            const auto before_restore=stat(filter,"completed");
            for(int i=0;i<180;++i){
                if(render(source,output)&&stat(filter,"completed")>before_restore&&gray_ink()>50){restored=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if(pose&&restored){
                cfg=obs_data_create();obs_data_set_string(cfg,"mode_id","off");
                obs_source_update(filter,cfg);obs_data_release(cfg);
                bool off=false;
                for(int i=0;i<100;++i){
                    if(render(source,output)&&changed(baseline,output)==0){off=true;break;}
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                cfg=obs_data_create();obs_data_set_string(cfg,"mode_id","rtmw_pose");
                obs_source_update(filter,cfg);obs_data_release(cfg);
                const auto count_before=stat(filter,"completed");
                for(int i=0;i<180&&off;++i){
                    if(render(source,output)&&stat(filter,"completed")>count_before&&gray_ink()>50){switched=true;break;}
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
            }
            obs_source_filter_remove(source,filter);
        }
        std::cout<<(pose?"SIGHT_RTMW_PREPROCESSOR listed=":"SIGHT_FACE_PREPROCESSOR listed=")<<listed<<" detected="<<detected<<" ink="<<count<<" empty="<<cleared<<" missing="<<missing<<" restored="<<restored<<" switched="<<switched<<std::endl;
        if(filter)obs_source_release(filter);
        obs_source_release(source);drain_ui();obs_shutdown();
        return !(listed&&detected&&cleared&&missing&&restored&&switched);
    }
    if(std::getenv("SIGHT_PREPROCESSORS_GPU_FRAME")){
        // Run the real native luminance preprocessor with and without the
        // borrowed raw input. No model download or synthetic inference.
        auto*cfg=obs_data_create();
        obs_data_set_string(cfg,"mode_id","luminance");
        auto*filter=obs_source_create_private("lll.sight.preprocessors_filter","GPU frame consumer",cfg);
        obs_data_release(cfg);
        if(!filter)return 1;
        obs_source_filter_add(source,filter);
        auto run=[&](int n){
            const auto completed=stat(filter,"completed");
            for(int j=0;j<180;++j){
                if(!render(source,output))return false;
                if(stat(filter,"completed")>=completed+n&&changed(output,baseline)>W*H/8){
                    for(int k=0;k<6;++k){
                        std::this_thread::sleep_for(std::chrono::milliseconds(35));
                        if(!render(source,output))return false;
                    }
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(35));
            }
            return false;
        };
        bool good=run(4);
        const auto borrowed=output;
        const auto accepted=gpu_accepts.load();
        good &= accepted>=4;
        gpu_available=false;
        auto draws=pattern_draws.load();
        const bool fallback=run(4)&&output==borrowed&&pattern_draws.load()>draws&&gpu_accepts.load()==accepted;
        good &= fallback;
        gpu_available=true;gpu_malformed=true;
        draws=pattern_draws.load();
        const bool malformed=run(4)&&output==borrowed&&pattern_draws.load()>draws&&gpu_accepts.load()==accepted;
        good &= malformed;
        gpu_malformed=false;
        const bool recovered=run(4)&&output==borrowed&&gpu_accepts.load()>accepted;
        good &= recovered;
        // A real intermediate filter must not be silently bypassed.
        static obs_source_info blocker{};
        blocker.id="sight_gpu_frame_blocker";blocker.type=OBS_SOURCE_TYPE_FILTER;
        blocker.output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW;
        blocker.get_name=[](void*)->const char*{return "GPU frame blocker";};
        blocker.create=[](obs_data_t*,obs_source_t*s)->void*{return s;};
        blocker.destroy=[](void*){};
        blocker.video_render=[](void*,gs_effect_t*){
            vec4 c;vec4_set(&c,0.1f,0.7f,0.2f,1.f);
            auto*effect=obs_get_base_effect(OBS_EFFECT_SOLID);
            gs_effect_set_vec4(gs_effect_get_param_by_name(effect,"color"),&c);
            while(gs_effect_loop(effect,"Solid"))gs_draw_sprite(nullptr,0,W,H);
        };
        obs_register_source(&blocker);
        auto*intermediate=obs_source_create_private(blocker.id,"Intermediate",nullptr);
        if(!intermediate)return 1;
        obs_source_filter_remove(source,filter);
        obs_source_filter_add(source,intermediate);
        obs_source_filter_add(source,filter);
        auto before=gpu_accepts.load();
        const bool filtered=run(4)&&gpu_accepts.load()==before&&output!=borrowed;
        good &= filtered;
        obs_source_filter_remove(source,intermediate);
        const bool restored=run(4)&&output==borrowed&&gpu_accepts.load()>before;
        good &= restored;
        // A valid revision must take precedence even if both providers exist.
        provider_valid=true;
        const auto prior_visits=gpu_visits.load();
        const auto reuse=stat(filter,"exact_reuses");
        bool certified=false;
        for(int j=0;j<180;++j){
            if(!render(source,output))break;
            if(stat(filter,"exact_reuses")>reuse&&output==borrowed){certified=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        certified=certified&&gpu_visits.load()==prior_visits;
        good &= certified;
        provider_valid=false;
        const auto old_accepts=gpu_accepts.load();
        const bool decertified=run(4)&&output==borrowed&&gpu_accepts.load()>old_accepts;
        good &= decertified;
        std::cout<<"SIGHT_GPU_FRAME accepts="<<accepted<<" fallback="<<fallback<<" malformed="<<malformed
                 <<" recovered="<<recovered<<" filtered="<<filtered<<" restored="<<restored<<" certified="<<certified<<" decertified="<<decertified<<" PASS="<<good<<std::endl;
        obs_source_filter_remove(source,filter);
        obs_source_release(intermediate);obs_source_release(filter);obs_source_release(source);
        drain_ui();obs_shutdown();return good?0:1;
    }

    if(const char*hed=std::getenv("SIGHT_SKETCH_CHAIN_HED")){
        const char*sketch=std::getenv("SIGHT_SKETCH_EXACT_MODEL");
        if(!sketch)return 1;
        auto*cfg=obs_data_create();
        obs_data_set_string(cfg,"model_path",sketch);
        obs_data_set_int(cfg,"detail_size",256);
        obs_data_set_bool(cfg,"exact_static_sketch",true);
        auto*first=obs_source_create_private("lll.sight.neural_enhance_filter","Sketch chain",cfg);
        if(!first)return 1;
        obs_source_filter_add(source,first);
        auto count=[&](const char*key,const char*proc="sight_sketch_capture_stats_v1"){
            calldata_t a{};
            bool ok=proc_handler_call(obs_source_get_proc_handler(first),proc,&a);
            auto n=ok?calldata_int(&a,key):-1;calldata_free(&a);return n;
        };
        auto loop=[&](int n){
            for(int j=0;j<n;++j){if(!render(source,output))return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(40));}
            return true;
        };
        bool ready=false;
        for(int j=0;j<250;++j){if(!loop(1))break;if(count("completed")>0&&changed(output,baseline)>W*H/100){ready=true;break;}}
        ready &= loop(20);
        renderloom_revision_provider_v1 provider{};
        provider.size=sizeof(provider);provider.abi=RENDERLOOM_REVISION_ABI_V1;
        calldata_t a{};calldata_set_ptr(&a,"provider",&provider);
        const bool registered=proc_handler_call(obs_source_get_proc_handler(first),RENDERLOOM_FILTER_REVISION_PROC_V1,&a)&&provider.read;
        calldata_free(&a);
        auto read=[&](){
            uint64_t g=0,r=0;obs_enter_graphics();
            const bool ok=registered&&provider.read(provider.context,&g,&r);
            obs_leave_graphics();return ok&&g&&r?r:0;
        };
        const auto stable=read();
        std::cout<<"SKETCH_CHAIN_PROVIDER ready="<<ready<<" registered="<<registered<<" revision="<<stable<<std::endl;
        if(!ready||!registered||!stable)return 1;
        auto*hc=obs_data_create();
        obs_data_set_string(hc,"mode_id","hed");
        obs_data_set_string(hc,"hed_model_path",hed);
        obs_data_set_int(hc,"hed_resolution",256);
        auto*second=obs_source_create_private("lll.sight.preprocessors_filter","HED downstream",hc);
        obs_data_release(hc);
        if(!second)return 1;
        const auto sketch_pixels=output;
        obs_source_filter_add(source,second);
        bool inferred=false;
        for(int j=0;j<250;++j){
            if(!loop(1))break;
            if(stat(second,"exact_reuses")>0&&stat(second,"completed")>0&&changed(output,sketch_pixels)>W*H/100){inferred=true;break;}
        }
        bool good=inferred&&loop(15);
        auto settled=output;
        int64_t sk=count("completed"), hd=stat(second,"completed"), cap=stat(second,"captures");
        const auto draws_before=count("draws","sight_sketch_render_stats_v1");
        bool same=true;
        for(int j=0;j<70;++j)same &= loop(1)&&output==settled;
        int64_t sk_delta=count("completed")-sk, hd_delta=stat(second,"completed")-hd, cap_delta=stat(second,"captures")-cap;
        std::cout<<"SKETCH_CHAIN_STABLE inferred="<<inferred<<" sketch="<<sk_delta<<" hed="<<hd_delta<<" captures="<<cap_delta<<" equal="<<same<<std::endl;
        const auto redundant_draws=count("draws","sight_sketch_render_stats_v1")-draws_before;
        std::cout<<"SKETCH_CHAIN_REDUNDANT_DRAWS="<<redundant_draws<<std::endl;
        good &= same&&!sk_delta&&!hd_delta&&!cap_delta&&!redundant_draws;
        alternate_requested=true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const bool invalidated=read()==0;
        bool refreshed=false;
        const auto old_reuse=stat(second,"exact_reuses");
        for(int j=0;j<250;++j){
            if(!loop(1))break;
            if(count("completed")>sk&&stat(second,"completed")>hd&&stat(second,"exact_reuses")>old_reuse&&
                read()!=0&&read()!=stable&&changed(output,settled)>W*H/100){refreshed=true;break;}
        }
        good &= invalidated&&refreshed;
        obs_source_set_enabled(first,false);
        const bool disabled_invalid=read()==0;
        hd=stat(second,"completed");
        bool fallback=false;
        for(int j=0;j<150;++j){if(!loop(1))break;if(stat(second,"completed")>=hd+2){fallback=true;break;}}
        obs_source_set_enabled(first,true);
        const auto reuse=stat(second,"exact_reuses");
        bool restored=false;
        for(int j=0;j<200;++j){if(!loop(1))break;if(stat(second,"exact_reuses")>reuse&&read()!=0){restored=true;break;}}
        // Insert an ordinary, uncertified no-op filter between the two.
        auto*off=obs_data_create();obs_data_set_string(off,"mode_id","off");
        auto*unknown=obs_source_create_private("lll.sight.preprocessors_filter","Unknown chain link",off);
        obs_data_release(off);
        bool unknown_fallback=false, unknown_restored=false;
        if(unknown){
            obs_source_filter_add(source,unknown);
            obs_source_filter_set_order(source,unknown,OBS_ORDER_MOVE_UP);
            const bool placed=obs_filter_get_target(second)==unknown;
            hd=stat(second,"completed");
            for(int j=0;j<150;++j){if(!loop(1))break;if(stat(second,"completed")>=hd+2){unknown_fallback=placed;break;}}
            obs_source_filter_remove(source,unknown);obs_source_release(unknown);
            const auto reuse=stat(second,"exact_reuses");
            for(int j=0;j<200;++j){if(!loop(1))break;if(stat(second,"exact_reuses")>reuse){unknown_restored=true;break;}}
        }
        std::cout<<"SKETCH_CHAIN_UNKNOWN fallback="<<unknown_fallback<<" restored="<<unknown_restored<<std::endl;
        good &= unknown_fallback&&unknown_restored;
        obs_data_set_int(cfg,"detail_size",512);obs_source_update(first,cfg);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const bool settings_invalid=read()==0;
        std::cout<<"SKETCH_CHAIN_CHANGE invalid="<<invalidated<<" refreshed="<<refreshed
            <<" disabled="<<disabled_invalid<<" fallback="<<fallback<<" restored="<<restored
            <<" settings_invalid="<<settings_invalid<<std::endl;
        good &= disabled_invalid&&fallback&&restored&&settings_invalid;
        obs_source_filter_remove(source,second);obs_source_release(second);
        if(const char*module_path=std::getenv("SIGHT_SKETCH_CHAIN_RENDERLOOM")){
            bool settled_again=false;
            for(int j=0;j<200;++j){if(!loop(1))break;if(read()!=0){settled_again=true;break;}}
            settled_again &= loop(2);
            auto plain=output;
            obs_module_t*rl=nullptr;
            bool loaded=obs_open_module(&rl,module_path,".")==MODULE_SUCCESS&&obs_init_module(rl);
            auto*rcfg=obs_data_create();
            obs_data_set_bool(rcfg,"opaque_opt_in",true);
            obs_data_set_bool(rcfg,"exact_revision",true);
            auto*reuse=loaded?obs_source_create_private("renderloom_frame_reuse","Settled Sketch reuse",rcfg):nullptr;
            obs_data_release(rcfg);
            bool cached=false,equal=false,invalid=false,recovered=false;
            int64_t extra=-1;
            if(reuse){
                obs_source_filter_add(source,reuse);
                auto bytes=[&](){
                    calldata_t a{};
                    bool ok=proc_handler_call(obs_source_get_proc_handler(reuse),"renderloom_cache_status",&a);
                    auto n=ok?calldata_int(&a,"surface_bytes"):-1;calldata_free(&a);return n;
                };
                for(int j=0;j<100;++j){if(!loop(1))break;if(bytes()==int64_t(W)*H*4){cached=true;break;}}
                auto delta=[](const std::vector<uint8_t>&a,const std::vector<uint8_t>&b){
                    if(a.size()!=b.size())return 256u;
                    unsigned d=0;for(size_t i=0;i<a.size();++i)d=std::max(d,unsigned(std::abs(int(a[i])-int(b[i]))));return d;
                };
                cached &= loop(2);
                auto cached_pixels=output;equal=delta(plain,cached_pixels)<=1;
                const auto before=count("draws","sight_sketch_render_stats_v1");
                for(int j=0;j<24;++j)equal &= loop(1)&&output==cached_pixels;
                extra=count("draws","sight_sketch_render_stats_v1")-before;
                provider_valid=false;
                loop(4);invalid=bytes()==0;
                provider_valid=true;
                for(int j=0;j<200;++j){if(!loop(1))break;if(bytes()==int64_t(W)*H*4){recovered=true;break;}}
                // Exercise the actual model-backed consumer of Renderloom's
                // settled-filter certificate, not merely two cache instances.
                auto*cfg3=obs_data_create();
                obs_data_set_string(cfg3,"mode_id","hed");
                obs_data_set_string(cfg3,"hed_model_path",hed);
                obs_data_set_int(cfg3,"hed_resolution",256);
                auto*third=obs_source_create_private("lll.sight.preprocessors_filter","HED after Renderloom",cfg3);
                obs_data_release(cfg3);
                bool chain_ok=false;
                if(third){
                    obs_source_filter_add(source,third);
                    auto rl_draws=[&](){
                        calldata_t a{};
                        const bool ok=proc_handler_call(obs_source_get_proc_handler(reuse),"renderloom_cache_status_v2",&a)&&calldata_bool(&a,"available");
                        int64_t n=ok?calldata_int(&a,"hits")+calldata_int(&a,"captures")+calldata_int(&a,"bypasses"):-1;
                        calldata_free(&a);return n;
                    };
                    // First qualify the direct model chain as a reference.
                    obs_source_set_enabled(reuse,false);
                    bool direct_ready=false;
                    for(int j=0;j<250;++j){
                        if(!loop(1))break;
                        if(stat(third,"completed")>0&&changed(output,cached_pixels)>W*H/100){direct_ready=true;break;}
                    }
                    direct_ready &= loop(20);
                    const auto direct=output;
                    obs_source_set_enabled(reuse,true);
                    bool chain_ready=false;
                    auto old_exact=stat(third,"exact_reuses");
                    for(int j=0;j<250;++j){
                        if(!loop(1))break;
                        if(bytes()>0&&stat(third,"exact_reuses")>old_exact){chain_ready=true;break;}
                    }
                    chain_ready &= loop(20);
                    const auto reference=output;
                    bool same=delta(direct,reference)<=1;
                    auto rl_before=rl_draws(); auto sk_before=count("draws","sight_sketch_render_stats_v1");
                    auto captures=stat(third,"captures"),completed=stat(third,"completed");
                    const auto sketch_completed=count("completed");
                    for(int j=0;j<70;++j)same &= loop(1)&&output==reference;
                    const auto rl_extra=rl_draws()-rl_before; const auto sk_extra=count("draws","sight_sketch_render_stats_v1")-sk_before;
                    const auto cap_extra=stat(third,"captures")-captures,inf_extra=stat(third,"completed")-completed;
                    const auto sketch_inf_extra=count("completed")-sketch_completed;
                    alternate_requested=!alternate_requested.load();
                    bool changed_ok=false;
                    for(int j=0;j<250;++j){
                        if(!loop(1))break;
                        if(stat(third,"completed")>completed&&changed(output,reference)>W*H/100){changed_ok=true;break;}
                    }
                    provider_valid=false;
                    bool lost=false;
                    for(int j=0;j<100;++j){if(!loop(1))break;if(bytes()==0){lost=true;break;}}
                    provider_valid=true;
                    bool restored_chain=false;
                    old_exact=stat(third,"exact_reuses");
                    for(int j=0;j<250;++j){if(!loop(1))break;if(bytes()>0&&stat(third,"exact_reuses")>old_exact){restored_chain=true;break;}}
                    chain_ok=direct_ready&&chain_ready&&same&&rl_before>=0&&rl_extra==0&&sk_extra==0&&cap_extra==0&&inf_extra==0&&sketch_inf_extra==0&&changed_ok&&lost&&restored_chain;
                    std::cout<<"SKETCH_RENDERLOOM_HED direct="<<direct_ready<<" ready="<<chain_ready
                        <<" equal="<<same<<" renderloom_draws="<<rl_extra<<" sketch_draws="<<sk_extra
                        <<" captures="<<cap_extra<<" inferences="<<inf_extra<<" sketch_inferences="<<sketch_inf_extra<<" changed="<<changed_ok
                        <<" lost="<<lost<<" restored="<<restored_chain<<std::endl;
                    obs_source_filter_remove(source,third);obs_source_release(third);
                }
                good &= chain_ok;
                obs_source_filter_remove(source,reuse);obs_source_release(reuse);
            }
            std::cout<<"SKETCH_RENDERLOOM settled="<<settled_again<<" cached="<<cached<<" equal="<<equal
                <<" redundant_draws="<<extra<<" invalid="<<invalid<<" recovered="<<recovered<<std::endl;
            good &= settled_again&&cached&&equal&&extra==0&&invalid&&recovered;
        }
        obs_source_filter_remove(source,first);obs_source_release(first);obs_data_release(cfg);
        obs_source_release(source);drain_ui();obs_shutdown();return good?0:1;
    }

    if(const char*model=std::getenv("SIGHT_SKETCH_EXACT_MODEL")){
        auto*cfg=obs_data_create();
        obs_data_set_string(cfg,"model_path",model);
        obs_data_set_int(cfg,"detail_size",256);
        obs_data_set_bool(cfg,"exact_static_sketch",false);
        auto*filter=obs_source_create_private("lll.sight.neural_enhance_filter","Sketch exact",cfg);
        if(!filter)return 1;
        obs_source_filter_add(source,filter);
        auto count=[&](const char*key,const char*proc="sight_sketch_capture_stats_v1"){
            calldata_t a{};
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),proc,&a);
            auto n=ok?calldata_int(&a,key):-1;calldata_free(&a);return n;
        };
        auto loop=[&](int n){for(int j=0;j<n;++j){
            if(!render(source,output))return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }return true;};
        auto await=[&](const std::vector<uint8_t>&old,int64_t before){
            for(int j=0;j<300;++j){
                if(!loop(1))return false;
                if(count("completed")>before&&changed(output,old)>W*H/100)return true;
            }return false;
        };
        bool good=await(baseline,0)&&loop(20);
        auto ordinary=output;
        auto before=count("completed");
        auto before_stage=count("captures");
        unsigned baseline_max_delta=0;
        size_t baseline_different=0;
        for(int j=0;j<70;++j){
            good &= loop(1);
            baseline_different=std::max(baseline_different,changed(output,ordinary));
            for(size_t k=0;k<output.size()&&k<ordinary.size();++k)
                baseline_max_delta=std::max(baseline_max_delta,unsigned(std::abs(int(output[k])-int(ordinary[k]))));
        }
        good &= count("completed")>before;
        std::cout<<"SKETCH_BASELINE_VARIATION pixels="<<baseline_different<<" max_delta="<<baseline_max_delta<<std::endl;
        ordinary=output;
        std::cout<<"SKETCH_BASELINE completed="<<count("completed")-before
            <<" staged="<<count("captures")-before_stage<<std::endl;
        obs_data_set_bool(cfg,"exact_static_sketch",true);
        obs_source_update(filter,cfg);
        good &= loop(35);
        auto settled=output;
        before=count("completed");
        auto staged=count("captures");
        bool same=true;
        for(int j=0;j<70;++j){same &= loop(1)&&output==settled;}
        auto extra=count("completed")-before;
        auto extra_staged=count("captures")-staged;
        std::cout<<"SKETCH_EXACT extra_completed="<<extra<<" extra_staged="<<extra_staged
            <<" pixels_equal="<<same<<" ordinary_equal="<<(ordinary==settled)<<std::endl;
        unsigned max_delta=0;
        for(size_t k=0;k<ordinary.size()&&k<settled.size();++k)
            max_delta=std::max(max_delta,unsigned(std::abs(int(ordinary[k])-int(settled[k]))));
        std::cout<<"SKETCH_COMPARE different="<<changed(ordinary,settled)<<" max_delta="<<max_delta<<std::endl;
        // CUDA convolution kernels can differ by a single quantized channel
        // value on repeated inference of the same frame. Cached draws must
        // be byte-exact; ordinary re-inference may vary by at most one code.
        good &= same&&ordinary.size()==settled.size()&&baseline_max_delta<=1&&
            max_delta<=1&&extra==0&&extra_staged==0;
        if(!good)return 1;
        alternate_requested=true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        bool refreshed=await(settled,before);
        provider_valid=false;
        before=count("completed");
        bool fallback=false;
        for(int j=0;j<150;++j){if(!loop(1))break;if(count("completed")>before+1){fallback=true;break;}}
        provider_valid=true;
        good &= loop(35);
        before=count("completed");
        good &= loop(20)&&count("completed")==before;
        obs_data_set_int(cfg,"detail_size",512);
        obs_source_update(filter,cfg);
        bool settings_refresh=false;
        for(int j=0;j<150;++j){if(!loop(1))break;if(count("completed")>before){settings_refresh=true;break;}}
        std::cout<<"SKETCH_EXACT changed="<<refreshed<<" unknown_resumed="<<fallback
            <<" settings_refresh="<<settings_refresh<<std::endl;
        good &= refreshed&&fallback&&settings_refresh;
        obs_source_filter_remove(source,filter);obs_source_release(filter);obs_data_release(cfg);
        obs_source_release(source);drain_ui();obs_shutdown();return good?0:1;
    }

    if(const char*model=std::getenv("SIGHT_CUTOUT_EXACT_MODEL")){
        auto*cfg=obs_data_create();
        obs_data_set_string(cfg,"model_path",model);
        obs_data_set_int(cfg,"cutout_device",std::getenv("SIGHT_CUTOUT_EXACT_CUDA")?2:0);
        obs_data_set_int(cfg,"matte_view",1);
        obs_data_set_double(cfg,"matte_retention",0.);
        obs_data_set_bool(cfg,"exact_static_matte",true);
        auto*filter=obs_source_create_private("lll.sight.u2net_filter","Cutout exact",cfg);
        if(!filter){obs_data_release(cfg);obs_source_release(source);obs_shutdown();return 1;}
        obs_source_filter_add(source,filter);
        auto count=[&](const char*key){
            calldata_t a{};
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_cutout_buffer_stats_v1",&a);
            auto n=ok?calldata_int(&a,key):-1;calldata_free(&a);return n;
        };
        auto await=[&](const std::vector<uint8_t>&old,int64_t before){
            for(int j=0;j<300;++j){
                if(render(source,output)&&count("completed")>before&&changed(output,old)>W*H/100){
                    unsigned lo=255,hi=0;bool gray=true;
                    for(size_t k=0;k<output.size();k+=4){
                        lo=std::min(lo,unsigned(output[k]));hi=std::max(hi,unsigned(output[k]));
                        gray &= output[k]==output[k+1]&&output[k]==output[k+2];
                    }
                    if(gray&&hi>lo+10)return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
            return false;
        };
        bool good=await(baseline,0);
        for(int j=0;j<16;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(45));}
        auto settled=output;
        auto before=count("completed"),staged=count("captures");
        bool same=true;
        for(int j=0;j<70;++j){
            same &= render(source,output)&&output==settled;
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        auto extra=count("completed")-before,extra_stage=count("captures")-staged;
        std::cout<<"CUTOUT_EXACT extra_submitted="<<extra<<" extra_staged="<<extra_stage<<" pixels_equal="<<same<<std::endl;
        good &= same&&extra==0&&extra_stage==0&&count("exact_reuses")>0;
        alternate_requested=true;
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        bool refreshed=await(settled,before);
        for(int j=0;j<80;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(45));}
        sight_matte_v1 snap{};
        int64_t stamp=0,stream=0,generation=0;
        auto read=[&](){
            snap.abi_version=SIGHT_MATTE_ABI_V1;snap.struct_size=sizeof(snap);
            calldata_t a{};calldata_set_ptr(&a,"snapshot",&snap);
            calldata_set_int(&a,"max_age_ms",1000);calldata_set_int(&a,"known_sequence",0);
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_matte_read_timed_v1",&a)&&calldata_bool(&a,"available");
            stamp=calldata_int(&a,"capture_ns");stream=calldata_int(&a,"stream_id");generation=calldata_int(&a,"generation");
            calldata_free(&a);return ok;
        };
        const bool expired=!read();
        before=count("completed");
        bool shared_fresh=false;
        for(int j=0;j<200;++j){
            if(render(source,output)&&read()&&snap.sequence&&stamp>0&&snap.source_width==W&&snap.source_height==H&&count("completed")>before){
                shared_fresh=true;break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        auto first_stamp=stamp,first_stream=stream,first_generation=generation;
        const auto first_sequence=snap.sequence;
        bool continuous=false;
        for(int j=0;j<200;++j){
            if(render(source,output)&&read()&&stamp>first_stamp&&snap.sequence>first_sequence&&stream>0&&stream==first_stream&&generation>0&&generation==first_generation){continuous=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        std::cout<<"CUTOUT_EXACT refreshed="<<refreshed<<" shared_expired="<<expired<<" shared_fresh="<<shared_fresh<<" shared_continuous="<<continuous<<std::endl;
        good &= refreshed&&expired&&shared_fresh&&continuous;
        // Stop polling; the demand lease must expire and allow exact reuse again.
        const auto reuse_before=count("exact_reuses");
        bool recached=false;
        for(int j=0;j<200;++j){
            render(source,output);
            if(count("exact_reuses")>reuse_before){recached=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        before=count("completed");
        for(int j=0;j<20;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(45));}
        recached &= count("completed")==before;
        // A motion-only reader must wake the same capture worker without
        // relying on any recent matte reader demand.
        const auto motion_before=count("completed");
        bool motion_live=false;
        for(int j=0;j<150&&!motion_live;++j){
            sight_motion_v1 m{};m.abi_version=SIGHT_MOTION_ABI_V1;m.struct_size=sizeof(m);
            calldata_t a{};calldata_set_ptr(&a,"snapshot",&m);calldata_set_int(&a,"max_age_ms",1000);
            const bool valid=proc_handler_call(obs_source_get_proc_handler(filter),"sight_motion_read_v1",&a)&&calldata_bool(&a,"available");
            calldata_free(&a);
            motion_live=valid&&m.sequence&&count("completed")>motion_before+1;
            render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        // Analysis-only mode must continue even when no consumers poll.
        obs_data_set_int(cfg,"matte_view",4);obs_source_update(filter,cfg);
        before=count("completed");
        for(int j=0;j<150&&count("completed")<before+3;++j){
            render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        const bool analysis_live=count("completed")>=before+3;
        obs_data_set_int(cfg,"matte_view",1);obs_source_update(filter,cfg);
        const auto resume=count("exact_reuses");
        bool analysis_recovered=false;
        for(int j=0;j<220&&!analysis_recovered;++j){
            render(source,output);analysis_recovered=count("exact_reuses")>resume;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        std::cout<<"CUTOUT_DEMAND motion="<<motion_live<<" analysis="<<analysis_live<<" visual_recovered="<<analysis_recovered<<std::endl;
        good &= motion_live&&analysis_live&&analysis_recovered;
        provider_valid=false;
        before=count("completed");
        for(int j=0;j<150&&count("completed")<before+2;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));}
        const bool unknown_resumed=count("completed")>=before+2;
        provider_valid=true;
        obs_data_set_double(cfg,"matte_retention",.65);
        obs_source_update(filter,cfg);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        before=count("completed");
        for(int j=0;j<150&&count("completed")<before+2;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));}
        const bool smoothing_resumed=count("completed")>=before+2;
        std::cout<<"CUTOUT_EXACT recached="<<recached<<" unknown_resumed="<<unknown_resumed<<" smoothing_resumed="<<smoothing_resumed<<std::endl;
        good &= recached&&unknown_resumed&&smoothing_resumed;
        obs_source_filter_remove(source,filter);obs_source_release(filter);obs_data_release(cfg);
        obs_source_release(source);drain_ui();obs_shutdown();return good?0:1;
    }

    if(const char*model=std::getenv("SIGHT_DEPTH_EXACT_MODEL")){
        auto*cfg=obs_data_create();
        obs_data_set_string(cfg,"model_path",model);
        obs_data_set_int(cfg,"temporal_blend",0);
        obs_data_set_bool(cfg,"exact_static_depth",true);
        obs_data_set_int(cfg,"inference_cadence",1);
        obs_data_set_int(cfg,"max_depth_age_seconds",2);
        auto*filter=obs_source_create_private("lll.sight.depth_filter","Depth exact",cfg);
        if(!filter){obs_data_release(cfg);obs_source_release(source);obs_shutdown();return 1;}
        obs_source_filter_add(source,filter);
        auto count=[&](const char*key){
            calldata_t args{};
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_buffer_stats_v1",&args);
            const auto n=ok?calldata_int(&args,key):-1;
            calldata_free(&args);return n;
        };
        auto await=[&](const std::vector<uint8_t>&old,int64_t before){
            for(int i=0;i<300;++i){
                if(render(source,output)&&count("completed")>before&&changed(output,old)>W*H/100){
                    unsigned low=255,high=0;bool gray=true;
                    for(size_t p=0;p<output.size();p+=4){
                        low=std::min(low,unsigned(output[p]));high=std::max(high,unsigned(output[p]));
                        gray &= output[p]==output[p+1]&&output[p]==output[p+2];
                    }
                    if(gray&&high>low+10)return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(35));
            }
            return false;
        };
        bool good=await(baseline,0);
        for(int j=0;j<15;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));}
        const auto settled=output;
        const auto start=count("completed"),staged=count("captures");
        bool same=true;
        for(int j=0;j<70;++j){
            same &= render(source,output)&&output==settled;
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        const auto extra=count("completed")-start,extra_stage=count("captures")-staged;
        std::cout<<"DEPTH_EXACT extra_submitted="<<extra<<" extra_staged="<<extra_stage<<" pixels_equal="<<same<<"\n";
        good &= same&&extra==0&&extra_stage==0&&count("exact_reuses")>0;
        // A cached visualization must never refresh the public capture timestamp.
        obs_data_set_int(cfg,"view_mode",2);
        obs_source_update(filter,cfg);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        sight_depth_v1 snap{};
        auto read_depth=[&](){
            snap.abi_version=SIGHT_DEPTH_ABI_V1;snap.struct_size=sizeof(snap);
            calldata_t a{};calldata_set_ptr(&a,"snapshot",&snap);
            calldata_set_int(&a,"max_age_ms",1000);calldata_set_int(&a,"known_sequence",0);
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_read_v1",&a)&&calldata_bool(&a,"available");
            calldata_free(&a);return ok;
        };
        const bool expired=!read_depth();
        bool shared_fresh=false;
        for(int j=0;j<150;++j){
            if(render(source,output)&&read_depth()&&snap.source_width==W&&snap.source_height==H&&snap.sequence&&output==baseline){
                shared_fresh=true;break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        std::cout<<"DEPTH_EXACT shared_expired="<<expired<<" shared_fresh="<<shared_fresh<<"\n";
        good &= expired&&shared_fresh;
        auto certified=[&](uint64_t expected,bool known){
            sight_depth_v1 depth{};depth.abi_version=SIGHT_DEPTH_ABI_V1;depth.struct_size=sizeof(depth);
            calldata_t a{};calldata_set_ptr(&a,"snapshot",&depth);
            calldata_set_int(&a,"max_age_ms",1000);calldata_set_int(&a,"known_sequence",0);
            calldata_set_ptr(&a,"expected_source",source);
            const bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_identity_v1",&a)&&calldata_bool(&a,"available");
            const bool match=ok&&depth.sequence&&calldata_bool(&a,"source_matches")==known&&calldata_bool(&a,"certified")==known&&
                uint64_t(calldata_int(&a,"content_revision"))==expected&&
                calldata_int(&a,"content_generation")== (known?1:0)&&
                (calldata_int(&a,"capture_binding")>0)==known;
            calldata_free(&a);return match;
        };
        auto wait_cert=[&](uint64_t expected,bool known,bool original=true){
            for(int j=0;j<150;++j){
                if(render(source,output)&&certified(expected,known)&&((output==baseline)==original))return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(35));
            }
            return false;
        };
        const bool certified_initial=wait_cert(1,true);
        struct Timing{uint64_t sequence=0,capture_ms=0,video_frame=0;};
        auto timed=[&](){
            Timing t;
            sight_depth_v1 depth{};depth.abi_version=SIGHT_DEPTH_ABI_V1;depth.struct_size=sizeof(depth);
            calldata_t a{};calldata_set_ptr(&a,"snapshot",&depth);
            calldata_set_int(&a,"max_age_ms",1000);calldata_set_int(&a,"known_sequence",0);
            if(proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_timed_v1",&a)&&calldata_bool(&a,"available")){
                t={depth.sequence,uint64_t(calldata_int(&a,"capture_ms")),uint64_t(calldata_int(&a,"video_frame"))};
            }
            calldata_free(&a);return t;
        };
        Timing first{};
        for(int j=0;j<30&&!first.sequence;++j){render(source,output);first=timed();std::this_thread::sleep_for(std::chrono::milliseconds(20));}
        const auto analysis_start=count("completed");
        for(int j=0;j<30;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(40));}
        Timing last{};
        for(int j=0;j<30&&!last.sequence;++j){render(source,output);last=timed();std::this_thread::sleep_for(std::chrono::milliseconds(20));}
        const bool timing=first.sequence&&first.capture_ms&&first.video_frame&&last.sequence>first.sequence&&
            last.capture_ms>first.capture_ms&&last.video_frame>first.video_frame;
        std::cout<<"DEPTH_ANALYSIS_TIMING advancing="<<timing<<std::endl;
        const bool continuous=timing&&count("completed")>analysis_start+1&&certified(1,true);
        provider_valid=false;
        const bool withdrawn=wait_cert(0,false);
        provider_valid=true;
        const bool regained=wait_cert(1,true);
        alternate_requested=true;
        const bool changed_revision=wait_cert(2,true,false);
        alternate_requested=false;
        const bool restored_revision=wait_cert(3,true);
        obs_data_set_int(cfg,"temporal_blend",65);obs_source_update(filter,cfg);
        const bool smoothing_uncertified=wait_cert(0,false);
        obs_data_set_int(cfg,"temporal_blend",0);obs_source_update(filter,cfg);
        const bool unsmoothed=wait_cert(3,true);
        sight_gpu_map_provider_v2 provider{};
        provider.abi_version=SIGHT_GPU_MAP_ABI_V2;provider.struct_size=sizeof(provider);
        calldata_t discover{};calldata_set_ptr(&discover,"provider",&provider);
        bool found=proc_handler_call(obs_source_get_proc_handler(filter),SIGHT_DEPTH_GPU_PROC_V2,&discover)&&provider.acquire&&provider.release;
        calldata_free(&discover);
        auto gpu_content=[&](uint64_t seq,uint64_t expected,bool known,bool available){
            calldata_t a{};calldata_set_int(&a,"sequence",seq);
            calldata_set_ptr(&a,"expected_source",source);
            bool called=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_gpu_identity_v1",&a);
            bool match=called&&calldata_bool(&a,"available")==available;
            if(available)match &= calldata_bool(&a,"source_matches")==known&&calldata_bool(&a,"certified")==known&&
                uint64_t(calldata_int(&a,"content_revision"))==expected&&
                calldata_int(&a,"content_generation")== (known?1:0)&&
                (calldata_int(&a,"capture_binding")>0)==known;
            calldata_free(&a);return match;
        };
        bool gpu_cert=false,gpu_reject=false,gpu_release=false,gpu_unknown=false,gpu_timing=false,gpu_two=false;
        bool gpu_cpu_match=false,cpu_wrong_source=false;
        auto timing_query=[&](uint64_t seq,bool available){
            calldata_t a{};calldata_set_int(&a,"sequence",seq);
            bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_gpu_timing_v1",&a)&&
                calldata_bool(&a,"available")==available;
            if(available)ok &= calldata_int(&a,"capture_ms")>0&&calldata_int(&a,"video_frame")>0;
            const auto ms=calldata_int(&a,"capture_ms"),frame=calldata_int(&a,"video_frame");
            calldata_free(&a);return std::tuple{ok,ms,frame};
        };
        auto wait_gpu=[&](uint64_t expected,bool known){
            for(int j=0;found&&j<80;++j){
                render(source,output);obs_enter_graphics();
                sight_gpu_map_view_v2 v{};v.abi_version=SIGHT_GPU_MAP_ABI_V2;v.struct_size=sizeof(v);
                bool match=false;
                if(provider.acquire(provider.context,1000,&v)==1){
                    match=gpu_content(v.sequence,expected,known,true);
                    if(match&&known){
                        calldata_t other{};calldata_set_int(&other,"sequence",v.sequence);
                        calldata_set_ptr(&other,"expected_source",filter);
                        match &= proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_gpu_identity_v1",&other)&&
                            calldata_bool(&other,"available")&&calldata_bool(&other,"certified")&&!calldata_bool(&other,"source_matches");
                        calldata_free(&other);
                    }
                    auto [time_ok,ms,frame]=timing_query(v.sequence,true);
                    // Compare only the CPU publication of the same sequence.
                    // A newer worker publication is allowed while a map is pinned.
                    sight_depth_v1 cpu{};cpu.abi_version=SIGHT_DEPTH_ABI_V1;cpu.struct_size=sizeof(cpu);
                    calldata_t evidence{};calldata_set_ptr(&evidence,"snapshot",&cpu);
                    calldata_set_ptr(&evidence,"expected_source",filter);
                    calldata_set_int(&evidence,"max_age_ms",1000);calldata_set_int(&evidence,"known_sequence",0);
                    if(proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_identity_v1",&evidence)&&
                       calldata_bool(&evidence,"available")){
                        if(calldata_bool(&evidence,"certified"))cpu_wrong_source |= !calldata_bool(&evidence,"source_matches");
                        if(cpu.sequence==v.sequence){
                            gpu_cpu_match |= time_ok&&ms==calldata_int(&evidence,"capture_ms")&&frame==calldata_int(&evidence,"video_frame")&&
                                gpu_content(v.sequence,uint64_t(calldata_int(&evidence,"content_revision")),calldata_bool(&evidence,"certified"),true);
                        }
                    }
                    calldata_free(&evidence);
                    gpu_timing |= time_ok&&!std::get<0>(timing_query(v.sequence+1,true))&&std::get<0>(timing_query(v.sequence+1,false));
                    sight_gpu_map_view_v2 second{};second.abi_version=SIGHT_GPU_MAP_ABI_V2;second.struct_size=sizeof(second);
                    const bool borrowed=provider.acquire(provider.context,1000,&second)==1;
                    if(borrowed){
                        provider.release(provider.context,v.token);
                        const auto [ok2,ms2,frame2]=timing_query(second.sequence,true);
                        gpu_two |= second.sequence==v.sequence&&second.texture==v.texture&&ok2&&ms2==ms&&frame2==frame&&gpu_content(second.sequence,expected,known,true);
                        provider.release(provider.context,second.token);
                    }
                    gpu_reject |= gpu_content(v.sequence+1,0,false,false);
                    provider.release(provider.context,v.token);
                    gpu_release |= gpu_content(v.sequence,0,false,false);
                }
                obs_leave_graphics();
                if(match&&(!known||gpu_cpu_match))return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(35));
            }
            return false;
        };
        gpu_cert=wait_gpu(3,true);
        provider_valid=false;wait_cert(0,false);
        gpu_unknown=wait_gpu(0,false);
        provider_valid=true;wait_cert(3,true);
        std::cout<<"DEPTH_GPU_CONTENT certified="<<gpu_cert<<" wrong_sequence="<<gpu_reject
                 <<" released="<<gpu_release<<" unknown="<<gpu_unknown<<"\n";
        std::cout<<"DEPTH_GPU_TIMING timing="<<gpu_timing<<" two_readers="<<gpu_two<<std::endl;
        const bool no_graphics=gpu_content(1,0,false,false)&&std::get<0>(timing_query(1,false));
        std::cout<<"DEPTH_GPU_EVIDENCE cpu_match="<<gpu_cpu_match<<" cpu_wrong_source="<<cpu_wrong_source<<" no_graphics="<<no_graphics<<std::endl;
        good &= gpu_cert&&gpu_reject&&gpu_release&&gpu_unknown&&gpu_timing&&gpu_two&&gpu_cpu_match&&cpu_wrong_source&&no_graphics;

        std::cout<<"DEPTH_ANALYSIS_CONTENT initial="<<certified_initial<<" continuous="<<continuous
                 <<" withdrawn="<<withdrawn<<" regained="<<regained<<" changed="<<changed_revision
                 <<" restored="<<restored_revision<<" smoothing_uncertified="<<smoothing_uncertified
                 <<" unsmoothed="<<unsmoothed<<"\n";
        good &= certified_initial&&continuous&&withdrawn&&regained&&changed_revision&&restored_revision&&smoothing_uncertified&&unsmoothed;
        obs_data_set_int(cfg,"view_mode",0);obs_source_update(filter,cfg);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        alternate_requested=true;
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        bool refreshed=await(settled,start);
        auto before=count("completed");
        provider_valid=false;
        for(int j=0;j<120&&count("completed")<before+2;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(35));}
        bool unknown_resumed=count("completed")>=before+2;
        // Temporal smoothing must retain its existing repeated inference behavior.
        provider_valid=true;
        obs_data_set_int(cfg,"temporal_blend",65);
        obs_source_update(filter,cfg);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        before=count("completed");
        for(int j=0;j<120&&count("completed")<before+2;++j){render(source,output);std::this_thread::sleep_for(std::chrono::milliseconds(35));}
        const bool smoothing_resumed=count("completed")>=before+2;
        std::cout<<"DEPTH_EXACT refreshed="<<refreshed<<" unknown_resumed="<<unknown_resumed<<" smoothing_resumed="<<smoothing_resumed<<"\n";
        good &= refreshed&&unknown_resumed&&smoothing_resumed;
        obs_source_filter_remove(source,filter);
        if(std::getenv("SIGHT_FLOW_ENDPOINTS")){
        obs_data_set_int(cfg,"view_mode",2);
        obs_data_set_int(cfg,"temporal_blend",0);
        obs_source_update(filter,cfg);obs_data_release(cfg);
        provider_valid=true;alternate_requested=false;
        flow_fixture=true;
        auto *flow_source=obs_source_create("preprocessors_smoke_pattern","Certified textured input",nullptr,nullptr);
        flow_fixture=false;
        auto *flow_cfg=obs_data_create();obs_data_set_int(flow_cfg,"flow_view",0);
        obs_data_set_int(flow_cfg,"flow_interval",100);
        auto *flow=obs_source_create_private("lll.sight.spatial_motion_filter","Certified motion",flow_cfg);
        obs_data_release(flow_cfg);
        bool flow_stable=false,flow_changed=false,flow_unknown=false,flow_regained=false;
        if(flow&&flow_source){
            obs_source_filter_add(flow_source,filter);
            obs_source_filter_add(flow_source,flow);
            auto read_pair=[&](uint64_t previous,uint64_t current){
                sight_flow_v1 snap{};snap.abi_version=SIGHT_FLOW_ABI_V1;snap.struct_size=sizeof(snap);
                calldata_t a{};calldata_set_ptr(&a,"snapshot",&snap);calldata_set_int(&a,"max_age_ms",500);
                calldata_set_ptr(&a,"expected_source",flow_source);
                bool ok=proc_handler_call(obs_source_get_proc_handler(flow),"sight_flow_identity_v1",&a)&&calldata_bool(&a,"available")&&snap.sequence;
                const auto ms=calldata_int(&a,"capture_ms"),old_ms=calldata_int(&a,"previous_capture_ms");
                const auto vf=calldata_int(&a,"video_frame"),old_vf=calldata_int(&a,"previous_video_frame");
                ok &= old_ms>0&&ms>old_ms&&old_vf>0&&vf>=old_vf&&std::abs(snap.interval_seconds-float(ms-old_ms)/1000.f)<0.002f;
                ok &= uint64_t(calldata_int(&a,"content_revision"))==current&&uint64_t(calldata_int(&a,"previous_content_revision"))==previous;
                ok &= calldata_int(&a,"content_generation")== (current?1:0)&&calldata_int(&a,"previous_content_generation")== (previous?1:0);
                ok &= (calldata_int(&a,"capture_binding")>0)==bool(current)&&(calldata_int(&a,"previous_capture_binding")>0)==bool(previous);
                if(previous&&current)ok &= calldata_int(&a,"capture_binding")==calldata_int(&a,"previous_capture_binding");
                ok &= calldata_bool(&a,"source_matches")==bool(current)&&calldata_bool(&a,"previous_source_matches")==bool(previous);
                calldata_free(&a);
                if(current&&previous){
                    calldata_t wrong{};calldata_set_ptr(&wrong,"snapshot",&snap);calldata_set_int(&wrong,"max_age_ms",500);
                    calldata_set_ptr(&wrong,"expected_source",source);
                    ok &= proc_handler_call(obs_source_get_proc_handler(flow),"sight_flow_identity_v1",&wrong)&&
                        calldata_bool(&wrong,"available")&&!calldata_bool(&wrong,"source_matches")&&!calldata_bool(&wrong,"previous_source_matches");
                    calldata_free(&wrong);
                }
                return ok;
            };
            auto wait_pair=[&](uint64_t prev,uint64_t curr){
                for(int j=0;j<80;++j){
                    if(render(flow_source,output)&&read_pair(prev,curr))return true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                return false;
            };
            bool reattached=false;
            for(int j=0;j<100&&!reattached;++j){
                render(flow_source,output);
                sight_depth_v1 snap{};snap.abi_version=SIGHT_DEPTH_ABI_V1;snap.struct_size=sizeof(snap);
                calldata_t a{};calldata_set_ptr(&a,"snapshot",&snap);calldata_set_int(&a,"max_age_ms",1000);
                calldata_set_int(&a,"known_sequence",0);calldata_set_ptr(&a,"expected_source",flow_source);
                reattached=proc_handler_call(obs_source_get_proc_handler(filter),"sight_depth_identity_v1",&a)&&
                    calldata_bool(&a,"available")&&calldata_bool(&a,"certified")&&calldata_bool(&a,"source_matches")&&
                    calldata_int(&a,"content_revision")==1;
                calldata_free(&a);
                if(!reattached)std::this_thread::sleep_for(std::chrono::milliseconds(35));
            }
            std::cout<<"DEPTH_CONTENT_REATTACHED match="<<reattached<<"\n";
            good &= reattached;
            flow_stable=wait_pair(1,1);
            alternate_requested=true;
            flow_changed=wait_pair(1,2);
            provider_valid=false;
            flow_unknown=wait_pair(0,0);
            provider_valid=true;
            flow_regained=wait_pair(2,2);
            obs_source_filter_remove(flow_source,flow);
            obs_source_filter_remove(flow_source,filter);
            flow_fixture=true;
            auto* replacement=obs_source_create("preprocessors_smoke_pattern","Equal-size replacement",nullptr,nullptr);
            flow_fixture=false;
            bool rebind=false;
            if(replacement){
                obs_source_filter_add(replacement,filter);obs_source_filter_add(replacement,flow);
                sight_flow_v1 snap{};snap.abi_version=SIGHT_FLOW_ABI_V1;snap.struct_size=sizeof(snap);
                auto query=[&](obs_source_t* expected,bool available){
                    calldata_t a{};calldata_set_ptr(&a,"snapshot",&snap);calldata_set_int(&a,"max_age_ms",500);
                    calldata_set_ptr(&a,"expected_source",expected);
                    bool ok=proc_handler_call(obs_source_get_proc_handler(flow),"sight_flow_identity_v1",&a)&&calldata_bool(&a,"available")==available;
                    if(available)ok &= calldata_bool(&a,"source_matches")&&calldata_bool(&a,"previous_source_matches");
                    calldata_free(&a);return ok;
                };
                const bool rejected=query(replacement,false);
                bool fresh=false;
                for(int i=0;i<120&&!fresh;++i){
                    render(replacement,output);fresh=query(replacement,true);
                    if(!fresh)std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                rebind=rejected&&fresh;
                obs_source_filter_remove(replacement,flow);obs_source_filter_remove(replacement,filter);obs_source_release(replacement);
            }
            std::cout<<"FLOW_REBIND pass="<<rebind<<std::endl;
            good &= rebind;
        }
        obs_source_release(filter);
        if(flow)obs_source_release(flow);
        if(flow_source)obs_source_release(flow_source);
        std::cout<<"FLOW_CONTENT stable="<<flow_stable<<" changed="<<flow_changed
                 <<" unknown="<<flow_unknown<<" regained="<<flow_regained<<"\n";
        good &= flow_stable&&flow_changed&&flow_unknown&&flow_regained;
        }else{obs_source_release(filter);obs_data_release(cfg);}

        obs_source_release(source);drain_ui();obs_shutdown();
        return good?0:1;
    }

    auto *settings = obs_data_create();
    obs_data_set_string(settings, "mode_id", "canny");
    obs_source_t *filter = obs_source_create("lll.sight.preprocessors_filter",
                                               "Native Preprocessors", settings, nullptr);
    obs_data_release(settings);
    if (!filter) {
        std::cerr << "FAIL: filter create\n";
        obs_source_release(source);obs_shutdown(); return 1;
    }
    obs_source_filter_add(source, filter);
    if(std::getenv("SIGHT_PREPROCESSORS_EXACT")){obs_source_inc_showing(source);obs_set_output_source(0,source);}
    auto reuse=[&](const char* label){
        if(!std::getenv("SIGHT_PREPROCESSORS_REUSE"))return true;
        int64_t growths=0,uploads=0;
        auto stats=[&]{
            calldata_t d{};bool ok=proc_handler_call(obs_source_get_proc_handler(filter),"sight_preprocessor_buffer_stats_v1",&d);
            growths=calldata_int(&d,"growths");uploads=calldata_int(&d,"uploads");calldata_free(&d);return ok;
        };
        auto advance=[&](int64_t target){
            auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
            while(std::chrono::steady_clock::now()<end){
                if(!stats())return false;
                if(uploads>=target)return true;
                if(!render(source,output))return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            return false;
        };
        bool warm=stats()&&advance(uploads+4);auto initial=growths;
        const auto reference=output;
        bool continued=warm&&advance(uploads+4);
        uint64_t error=0;unsigned max_error=0;
        if(output.size()==reference.size())for(size_t i=0;i<output.size();++i){
            const unsigned e=unsigned(std::abs(int(output[i])-int(reference[i])));
            error+=e;max_error=std::max(max_error,e);
        }
        const char* device=std::getenv("SIGHT_ONNX_DEVICE");
        const bool cuda_depth=device&&std::string(device)=="cuda"&&std::string(label)=="depth_anything_v2";
        const bool same=output==reference||(cuda_depth&&output.size()==reference.size()&&
            !output.empty()&&max_error<=1&&error<=output.size()/100);
        bool ok=continued&&growths==initial&&initial>0&&same;
        std::cout<<"SIGHT_PREPROCESSOR_REUSE mode="<<label<<" growths="<<initial<<" final="<<growths
            <<" uploads="<<uploads<<" error="<<error<<" max_error="<<max_error<<" pass="<<ok<<"\n";
        return ok;
    };
    for (const char *mode : {"canny", "standard_lineart", "pyracanny", "luminance"}) {
        auto *changed_settings = obs_data_create();
        obs_data_set_string(changed_settings, "mode_id", mode);
        obs_source_update(filter, changed_settings);
        obs_data_release(changed_settings);
        const int64_t start_completed = stat(filter, "completed");
        bool transformed = false;
        size_t diff = 0;
        for (int attempt = 0; attempt < 100; ++attempt) {
            if (!render(source, output)) break;
            diff = changed(output, baseline);
            const bool newer = stat(filter, "completed") > start_completed;
            uint8_t minimum = 255, maximum = 0;
            for (size_t px = 0; px < output.size(); px += 4) {
                for (int channel = 0; channel < 3; ++channel) {
                    minimum = std::min(minimum, output[px + channel]);
                    maximum = std::max(maximum, output[px + channel]);
                }
            }
            const bool has_real_contrast = maximum > minimum + 24;
            if (newer && has_real_contrast && diff > W * H / 8 &&
                (previous.empty() || changed(output, previous) > W * H / 24)) {
                transformed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        std::cout << "mode=" << mode << " transformed=" << transformed
                  << " pixels_different=" << diff
                  << " captures=" << stat(filter, "captures")
                  << " completed=" << stat(filter, "completed")
                  << " skipped=" << stat(filter, "skipped") << "\n";
        if (!transformed) {
            std::cerr << "FAIL: source did not transform under " << mode << "\n";
            obs_source_filter_remove(source, filter);
            obs_source_release(filter);
            obs_source_release(source);
            drain_ui();
            obs_shutdown();
            return 1;
        }
        if(!reuse(mode))return 1;
        previous = output;
    }

    if(std::getenv("SIGHT_PREPROCESSORS_ENHANCEMENT")){
        for(const char* mode:{"local_contrast","edge_denoise","detail_sharpen","adaptive_binary","detail_map"}){
            auto* cfg=obs_data_create();obs_data_set_string(cfg,"mode_id",mode);
            obs_data_set_double(cfg,"enhance_strength",1.);
            obs_source_update(filter,cfg);
            auto initial=stat(filter,"completed");
            bool wet=false;
            for(int attempt=0;attempt<150;++attempt){
                if(!render(source,output))break;
                if(stat(filter,"completed")>initial&&changed(output,baseline)>W*H/200){wet=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            auto props=obs_source_properties(filter);
            auto* strength=props?obs_properties_get(props,"enhance_strength"):nullptr;
            bool controls=strength&&obs_property_visible(strength);
            if(props)obs_properties_destroy(props);
            obs_data_set_double(cfg,"enhance_strength",0.);
            obs_source_update(filter,cfg);obs_data_release(cfg);
            initial=stat(filter,"completed");
            bool dry=false;
            for(int attempt=0;attempt<150;++attempt){
                if(!render(source,output))break;
                if(stat(filter,"completed")>initial&&output==baseline){dry=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            std::cout<<"ENHANCEMENT_OBS mode="<<mode<<" wet="<<wet<<" dry="<<dry<<" controls="<<controls<<std::endl;
            if(!(wet&&dry&&controls)){
                obs_source_filter_remove(source,filter);obs_source_release(filter);obs_source_release(source);drain_ui();obs_shutdown();return 1;
            }
        }
    }

    if (const char *model = std::getenv("SIGHT_PREPROCESSORS_DEPTH_MODEL")) {
        auto *depth_settings = obs_data_create();
        obs_data_set_string(depth_settings, "mode_id", "depth_anything_v2");
        obs_data_set_string(depth_settings, "depth_model_path", model);
        obs_source_update(filter, depth_settings);
        obs_data_release(depth_settings);
        const auto start_depth = stat(filter, "depth_completed");
        bool got_depth = false;
        for (int attempt = 0; attempt < 220; ++attempt) {
            if (!render(source, output)) break;
            uint8_t lowest = 255, highest = 0;
            for (size_t px = 0; px < output.size(); px += 4) {
                lowest = std::min(lowest, output[px]);
                highest = std::max(highest, output[px]);
            }
            const bool real_inference = stat(filter, "depth_completed") > start_depth;
            if (real_inference && highest > lowest + 8 &&
                changed(output, baseline) > W * H / 10) {
                got_depth = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
        }
        std::cout << "mode=depth_anything_v2 transformed=" << got_depth
                  << " completed=" << stat(filter, "completed")
                  << " failures=" << stat(filter, "failed") << "\n";
        if (!got_depth || !reuse("depth_anything_v2")) {
            std::cerr << "FAIL: real native Depth Anything V2 output missing\n";
            obs_source_filter_remove(source, filter);
            obs_source_release(filter);
            obs_source_release(source);
            drain_ui();
            obs_shutdown();
            return 1;
        }
    }

    if (const char *model = std::getenv("SIGHT_PREPROCESSORS_TEED_MODEL")) {
        auto *teed_settings = obs_data_create();
        obs_data_set_string(teed_settings, "mode_id", "teed");
        obs_data_set_string(teed_settings, "teed_model_path", model);
        obs_data_set_int(teed_settings, "teed_resolution", 256);
        obs_data_set_int(teed_settings, "teed_safe_steps", 2);
        obs_source_update(filter, teed_settings);
        obs_data_release(teed_settings);
        const auto start = stat(filter, "teed_completed");
        bool got_edges = false;
        for (int attempt = 0; attempt < 230; ++attempt) {
            if (!render(source, output)) break;
            uint8_t lowest = 255, highest = 0;
            for (size_t px = 0; px < output.size(); px += 4) {
                lowest = std::min(lowest, output[px]);
                highest = std::max(highest, output[px]);
            }
            if (stat(filter, "teed_completed") > start &&
                highest > lowest + 16 &&
                changed(output, baseline) > W * H / 10) {
                got_edges = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        std::cout << "mode=teed real_edge_inference=" << got_edges
                  << " teed_completed=" << stat(filter, "teed_completed")
                  << " failures=" << stat(filter, "failed") << "\n";
        if (!got_edges || !reuse("teed")) {
            std::cerr << "FAIL: TEED native model did not render actual edges\n";
            return 1;
        }
    }

    if (std::getenv("SIGHT_PREPROCESSORS_TEED_BAD_MODEL_CASE")) {
        auto *bad = obs_data_create();
        obs_data_set_string(bad, "mode_id", "teed");
        obs_data_set_string(bad, "teed_model_path",
                            "/nonexistent/sight-teed-should-not-exist.onnx");
        const bool applied = apply_video_update(filter, bad);
        obs_data_release(bad);
        if (!applied) return 1;
        const auto before_failed = stat(filter, "failed");
        const auto before_teed = stat(filter, "teed_completed");
        bool rejected = false, passed_through = false;
        for (int i = 0; i < 100; ++i) {
            if (!render(source, output)) break;
            passed_through = passed_through || changed(output, baseline) == 0;
            rejected = stat(filter, "failed") > before_failed;
            if (passed_through && rejected) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        if (!rejected || !passed_through ||
            stat(filter, "teed_completed") != before_teed) {
            std::cerr << "FAIL: invalid TEED path did not return passthrough "
                         "without claiming neural inference\n";
            return 1;
        }
    }

    if (const char *model = std::getenv("SIGHT_PREPROCESSORS_PIDINET_MODEL")) {
        auto *setting = obs_data_create();
        obs_data_set_string(setting, "mode_id", "pidinet");
        obs_data_set_string(setting, "pidinet_model_path", model);
        obs_data_set_int(setting, "pidinet_resolution", 256);
        obs_data_set_bool(setting, "pidinet_safe", false);
        obs_source_update(filter, setting);
        obs_data_release(setting);
        const auto before = stat(filter, "pidinet_completed");
        bool detected = false;
        for (int i = 0; i < 230; ++i) {
            if (!render(source, output)) break;
            uint8_t minimum = 255, maximum = 0;
            for (size_t idx = 0; idx < output.size(); idx += 4) {
                minimum = std::min(minimum, output[idx]);
                maximum = std::max(maximum, output[idx]);
            }
            if (stat(filter, "pidinet_completed") > before &&
                maximum > minimum + 16 &&
                changed(output, baseline) > W * H / 10) {
                detected = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        std::cout << "mode=pidinet real_inference=" << detected
                  << " pidinet_completed=" << stat(filter, "pidinet_completed")
                  << " failures=" << stat(filter, "failed") << "\n";
        if (!detected || !reuse("pidinet")) {
            std::cerr << "FAIL: real native PiDiNet OBS output missing\n";
            return 1;
        }
        const auto natural_output = output;
        auto *safe_settings = obs_data_create();
        obs_data_set_string(safe_settings, "mode_id", "pidinet");
        obs_data_set_string(safe_settings, "pidinet_model_path", model);
        obs_data_set_int(safe_settings, "pidinet_resolution", 256);
        obs_data_set_bool(safe_settings, "pidinet_safe", true);
        obs_source_update(filter, safe_settings);
        obs_data_release(safe_settings);
        const auto before_safe = stat(filter, "pidinet_completed");
        bool safe_changed = false;
        for (int i = 0; i < 150; ++i) {
            if (!render(source, output)) break;
            if (stat(filter, "pidinet_completed") > before_safe &&
                changed(natural_output, output) > W * H / 100) {
                safe_changed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        std::cout << "mode=pidinet safe_changed=" << safe_changed << "\n";
        if (!safe_changed) {
            std::cerr << "FAIL: PiDiNet safe mode did not change real OBS pixels\n";
            return 1;
        }
        auto *scribble_settings = obs_data_create();
        obs_data_set_string(scribble_settings, "mode_id", "scribble_pidinet");
        obs_data_set_string(scribble_settings, "pidinet_model_path", model);
        obs_data_set_int(scribble_settings, "pidinet_resolution", 256);
        obs_data_set_bool(scribble_settings, "pidinet_safe", false);
        obs_source_update(filter, scribble_settings);
        obs_data_release(scribble_settings);
        const auto before_scribble = stat(filter, "pidinet_completed");
        bool scribble_changed = false;
        for (int i = 0; i < 160; ++i) {
            if (!render(source, output)) break;
            uint8_t minimum = 255, maximum = 0;
            for (size_t idx = 0; idx < output.size(); idx += 4) {
                minimum = std::min(minimum, output[idx]);
                maximum = std::max(maximum, output[idx]);
            }
            if (stat(filter, "pidinet_completed") > before_scribble &&
                maximum > minimum + 100 &&
                changed(output, natural_output) > W * H / 100) {
                scribble_changed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        std::cout << "mode=scribble_pidinet real_scribble="
                  << scribble_changed << "\n";
        if (!scribble_changed) {
            std::cerr << "FAIL: real PiDiNet NMS scribble did not render\n";
            return 1;
        }
    }

    if (std::getenv("SIGHT_PREPROCESSORS_PIDINET_BAD_MODEL_CASE")) {
        auto *setting = obs_data_create();
        obs_data_set_string(setting, "mode_id", "pidinet");
        obs_data_set_string(setting, "pidinet_model_path",
                            "/nonexistent/sight-pidinet-should-not-exist.onnx");
        const bool applied = apply_video_update(filter, setting);
        obs_data_release(setting);
        if (!applied) return 1;
        const auto before_failed = stat(filter, "failed");
        const auto before_pidi = stat(filter, "pidinet_completed");
        bool rejected = false, passed_through = false;
        for (int i = 0; i < 100; ++i) {
            if (!render(source, output)) break;
            passed_through = passed_through || changed(output, baseline) == 0;
            rejected = stat(filter, "failed") > before_failed;
            if (passed_through && rejected) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        if (!rejected || !passed_through ||
            stat(filter, "pidinet_completed") != before_pidi) {
            std::cerr << "FAIL: invalid PiDiNet ONNX path did not fail "
                         "with passthrough and no inference completion"
                      << " rejected=" << rejected << " passthrough=" << passed_through
                      << " before=" << before_pidi << " after=" << stat(filter, "pidinet_completed") << "\n";
            return 1;
        }
    }

    if (const char *model = std::getenv("SIGHT_PREPROCESSORS_HED_MODEL")) {
        auto configure = [&](const char *mode, bool safe) {
            auto *data = obs_data_create();
            obs_data_set_string(data, "mode_id", mode);
            obs_data_set_string(data, "hed_model_path", model);
            obs_data_set_int(data, "hed_resolution", 256);
            obs_data_set_bool(data, "hed_safe", safe);
            obs_source_update(filter, data);
            obs_data_release(data);
        };
        configure("hed", false);
        auto before = stat(filter, "hed_completed");
        auto await_hed = [&](const std::vector<uint8_t> *different,
                             bool require_contrast = true) {
            for (int attempt = 0; attempt < 200; ++attempt) {
                if (!render(source, output)) return false;
                uint8_t lo = 255, hi = 0;
                for (size_t p = 0; p < output.size(); p += 4) {
                    lo = std::min(lo, output[p]);
                    hi = std::max(hi, output[p]);
                }
                if (stat(filter, "hed_completed") > before &&
                    (!require_contrast || hi > lo + 16) &&
                    changed(output, baseline) > W * H / 10 &&
                    (!different || changed(output, *different) > W * H / 100))
                    return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(45));
            }
            return false;
        };
        if (!await_hed(nullptr)||!reuse("hed")) {
            std::cerr << "FAIL: native HED ONNX did not produce real edges\n";
            return 1;
        }
        const auto unsafed = output;
        before = stat(filter, "hed_completed");
        configure("hed", true);
        if (!await_hed(&unsafed)) {
            std::cerr << "FAIL: native HED safe-step setting did not change pixels\n";
            return 1;
        }
        before = stat(filter, "hed_completed");
        configure("scribble_hed", false);
        // The real reference returns ALL-BLACK scribble for this broad
        // synthetic OBS pattern at 256px; nonflat is an invalid assertion.
        // Demand fresh HED inference and changed actual rendered pixels.
        if (!await_hed(&unsafed, false)) {
            std::cerr << "FAIL: native Scribble HED did not render neural NMS edges\n";
            return 1;
        }
        std::cout << "mode=hed native_and_scribble=1 completions="
                  << stat(filter, "hed_completed") << "\n";
    }

    if (std::getenv("SIGHT_PREPROCESSORS_HED_BAD_MODEL_CASE")) {
        auto *data = obs_data_create();
        obs_data_set_string(data, "mode_id", "hed");
        obs_data_set_string(data, "hed_model_path",
                            "/nonexistent/sight-hed-should-not-exist.onnx");
        const bool applied = apply_video_update(filter, data);
        obs_data_release(data);
        if (!applied) return 1;
        const auto previous = stat(filter, "hed_completed");
        const auto failures = stat(filter, "failed");
        bool pass_through = false, rejected = false;
        for (int attempt = 0; attempt < 110; ++attempt) {
            if (!render(source, output)) break;
            pass_through = pass_through || changed(output, baseline) == 0;
            rejected = stat(filter, "failed") > failures;
            if (pass_through && rejected) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        if (!pass_through || !rejected ||
            stat(filter, "hed_completed") != previous) {
            std::cerr << "FAIL: invalid HED path must fail and pass through\n";
            return 1;
        }
    }

    if (std::getenv("SIGHT_PREPROCESSORS_BAD_MODEL_CASE")) {
        auto *bad = obs_data_create();
        obs_data_set_string(bad, "mode_id", "depth_anything_v2");
        obs_data_set_string(bad, "depth_model_path",
                            "/nonexistent/sight-depth-should-not-exist.onnx");
        const bool applied = apply_video_update(filter, bad);
        obs_data_release(bad);
        if (!applied) return 1;
        const auto before_failed = stat(filter, "failed");
        const auto before_depth = stat(filter, "depth_completed");
        bool rejected = false, passed_through = false;
        for (int i = 0; i < 100; ++i) {
            if (!render(source, output)) break;
            passed_through = passed_through || changed(output, baseline) == 0;
            rejected = stat(filter, "failed") > before_failed;
            if (passed_through && rejected) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        if (!rejected || !passed_through ||
            stat(filter, "depth_completed") != before_depth) {
            std::cerr << "FAIL: bad native ONNX path was not rejected "
                         "with real passthrough and zero depth inference\n";
            return 1;
        }
    }

    if(std::getenv("SIGHT_PREPROCESSORS_EXACT")){
        if(const char*model=std::getenv("SIGHT_PREPROCESSORS_HED_MODEL")){
            auto*cfg=obs_data_create();
            obs_data_set_string(cfg,"mode_id","hed");
            obs_data_set_string(cfg,"hed_model_path",model);
            obs_data_set_int(cfg,"hed_resolution",256);
            obs_source_update(filter,cfg);obs_data_release(cfg);
            const auto old=stat(filter,"hed_completed");
            bool ready=false;
            for(int i=0;i<200;++i){
                if(render(source,output)&&stat(filter,"hed_completed")>old&&changed(output,baseline)>W*H/10){ready=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
            if(!ready)return 1;
        }
        // Complete the selected native/ONNX mode first, then prove that the
        // unchanged output survives the ordinary 2.5-second expiry.
        auto settled=output;
        for(int i=0;i<12;++i){render(source,settled);std::this_thread::sleep_for(std::chrono::milliseconds(40));}
        const auto start=stat(filter,"completed");
        const auto captures=stat(filter,"captures");
        bool same=true;
        for(int i=0;i<70;++i){
            same &= render(source,output)&&output==settled;
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
        const auto extra=stat(filter,"completed")-start;
        const auto extra_captures=stat(filter,"captures")-captures;
        std::cout<<"PREPROCESS_EXACT extra_completed="<<extra<<" extra_captures="<<extra_captures<<" pixels_equal="<<same<<"\n";
        if(!same||extra||extra_captures)return 1;
        alternate_requested=true;
        std::this_thread::sleep_for(std::chrono::milliseconds(70));
        const auto reuse_before=stat(filter,"exact_reuses");
        bool refreshed=false;
        for(int i=0;i<100;++i){
            render(source,output);
            if(stat(filter,"completed")>start&&stat(filter,"exact_reuses")>reuse_before&&changed(output,settled)>W*H/100){refreshed=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        const auto refreshed_pixels=output;
        provider_valid=false;
        const auto before=stat(filter,"completed");
        bool resumed=false;
        for(int i=0;i<100;++i){
            render(source,output);
            if(stat(filter,"completed")>before+1&&output==refreshed_pixels){resumed=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        std::cout<<"PREPROCESS_EXACT refreshed="<<refreshed<<" unknown_resumed="<<resumed<<"\n";
        if(!refreshed||!resumed)return 1;
        if(const char* module_path=std::getenv("SIGHT_PREPROCESSORS_RENDERLOOM")){
            obs_module_t* module=nullptr;
            if(obs_open_module(&module,module_path,".")!=MODULE_SUCCESS||!obs_init_module(module))return 1;
            auto* cfg=obs_data_create();
            obs_data_set_bool(cfg,"opaque_opt_in",true);obs_data_set_bool(cfg,"exact_revision",true);
            auto* cache=obs_source_create_private("renderloom_frame_reuse","Revision cache",cfg);obs_data_release(cfg);
            if(!cache)return 1;
            obs_source_filter_remove(source,filter);
            obs_source_filter_add(source,cache);obs_source_filter_add(source,filter);
            provider_valid=true;
            const auto before_exact=stat(filter,"exact_reuses");
            bool chain=false;
            for(int i=0;i<200&&!chain;++i){
                if(!render(source,output))break;
                chain=stat(filter,"exact_reuses")>before_exact;
                if(!chain)std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            const auto count=stat(filter,"completed"),cap=stat(filter,"captures");
            auto rl_draws=[&](){
                calldata_t args{};const bool ok=proc_handler_call(obs_source_get_proc_handler(cache),"renderloom_cache_status_v2",&args)&&calldata_bool(&args,"available");
                auto n=ok?calldata_int(&args,"hits")+calldata_int(&args,"captures")+calldata_int(&args,"bypasses"):-1;
                calldata_free(&args);return n;
            };
            const auto initial_draws=rl_draws();const auto reference=output;
            bool same_chain=chain&&output.size()==refreshed_pixels.size();
            if(same_chain)for(size_t i=0;i<output.size();++i)same_chain &= std::abs(int(output[i])-int(refreshed_pixels[i]))<=1;
            if(chain)for(int i=0;i<70;++i){
                same_chain &= render(source,output)&&output==reference;
                std::this_thread::sleep_for(std::chrono::milliseconds(45));
            }
            const auto extra_draws=rl_draws()-initial_draws;
            const bool reused=chain&&same_chain&&initial_draws>=0&&extra_draws==0&&stat(filter,"completed")==count&&stat(filter,"captures")==cap;
            provider_valid=false;
            bool lost=false;
            for(int i=0;i<100&&!lost;++i){
                render(source,output);lost=stat(filter,"completed")>count+1;
                if(!lost)std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            provider_valid=true;
            const auto recover_exact=stat(filter,"exact_reuses");
            bool recovered=false;
            for(int i=0;i<160&&!recovered;++i){
                render(source,output);recovered=stat(filter,"exact_reuses")>recover_exact;
                if(!recovered)std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            obs_source_filter_remove(source,cache);obs_source_release(cache);
            std::cout<<"PREPROCESS_RENDERLOOM settled="<<chain<<" pixels="<<same_chain<<" extra_draws="<<extra_draws
                     <<" reused="<<reused<<" lost="<<lost<<" recovered="<<recovered<<std::endl;
            if(!reused||!lost||!recovered)return 1;
        }
        alternate_requested=false;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    auto *off = obs_data_create();
    obs_data_set_string(off, "mode_id", "off");
    obs_source_update(filter, off);
    obs_data_release(off);
    bool passthrough = false;
    for (int i = 0; i < 50; ++i) {
        if (render(source, output) && changed(baseline, output) == 0) {
            passthrough = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    std::cout << "off_passthrough=" << passthrough << "\n";
    if(std::getenv("SIGHT_PREPROCESSORS_EXACT")){obs_set_output_source(0,nullptr);obs_source_dec_showing(source);}
    obs_source_filter_remove(source, filter);
    obs_source_release(filter);
    obs_source_release(source);
    drain_ui();
    obs_shutdown();
    if (!passthrough) {
        std::cerr << "FAIL: disabled mode did not restore original pixels\n";
        return 1;
    }
    std::cout << "PASS: one OBS filter, mode switching, actual image results, passthrough\n";
    return 0;
}
