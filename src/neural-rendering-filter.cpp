#include <obs-module.h>
#include <callback/proc.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <util/bmem.h>
#include "core/neural_render_process.hpp"
#include "common/interop/render_pressure_v1.hpp"
#include "core/render-pressure-cadence.hpp"
#include "core/neural_render_residual.hpp"
#include "core/neural_render_depth.hpp"
#include "core/sight_matte_gpu_v1.h"
#include "core/native_sd_temporal.hpp"
#include "core/analysis_capture.hpp"
#include "core/neural_render_motion.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <memory>
#include <string_view>
#include <utility>

#ifdef SIGHT_HAVE_NEURAL_PREVIEW
#include "core/stage_ticket.hpp"
#include <QApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QImage>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QComboBox>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>
#include <QPointer>
#include <QSignalBlocker>
#include <QShowEvent>
#include <QHideEvent>
#include <QCheckBox>
#include <dlfcn.h>
#include <unordered_map>
#endif

namespace {
using Clock=std::chrono::steady_clock;
struct Request {
    uint64_t generation=0,sequence=0;
    int sync=0,structure=100,clarity=0,shadows=0,residual=0;
    int temporal=0;
    uint32_t w=0,h=0,source_w=0,source_h=0;
    std::string precision;
    Clock::time_point captured;
    Clock::time_point completed;
    std::vector<uint8_t> rgb,alpha;
    float history_weight=0.f;
    std::optional<sight::FrameCounters> render_counters,encode_counters;
};
// Large frames may take seconds. Age the completed correction, not the
// capture, so a slow successful inference is actually visible. The capture
// itself is bounded by the worker timeout; no queue of obsolete frames.
int frame_timeout(const Request &r){
    const auto pixels=uint64_t(r.w)*r.h;
    if(pixels>1920ull*1080)return 60000;
    if(pixels>1280ull*720)return 15000;
    if(pixels>640ull*360)return 8000;
    return 3000;
}
auto output_age_limit(const Request &r){
    return std::chrono::milliseconds(frame_timeout(r)==3000?500:std::min(8000,frame_timeout(r)));
}
struct Result {
    Request key;
    std::vector<float> delta;
    std::shared_ptr<const sight::nr::MotionReference> reference;
};
struct Filter {
    obs_source_t *source=nullptr;
    std::string config,packaged_worker;
    std::atomic<bool> stop{false},busy{false};
    std::atomic<uint64_t> generation{1};
    std::atomic<int> edge{320},sync{1},inference_hz{0},pressure_hz{0};
    std::atomic<bool> autopilot{false},adaptive_resolution{false};
    std::atomic<uint32_t> target_edge{0};
    uint64_t pressure_revision=0;
    // Graphics-thread owned admission timestamp; only advance on accepted work.
    Clock::time_point last_capture{};
    uint64_t last_capture_generation=0;
    // These settings are captured together under input_mutex.
    int structure=100,clarity=0,shadows=0,residual=0;
    int temporal=0;
    std::atomic<uint32_t> drawn_conditioning{0};
    std::atomic<int> drawn_residual{0};
    std::atomic<float> drawn_history_weight{0.f};
    std::atomic<uint64_t> drawn_size{0};
    std::atomic<uint64_t> submitted_sequence{0};
    std::atomic<int64_t> worker_starts{0};
    std::atomic<int> submitted_mode{-1};
    std::atomic<float> strength{1.f},relighting{1.f},surface_detail{1.f},color_strength{1.f},highlight_protection{0.f},hud_protection{0.f},edge_aware{0.f},depth_guidance{0.f};
    std::atomic<float> preserve_highlights{0.f},preserve_shadows{0.f},artifact_guard{0.f},texture_hold{0.f},grading_radius{4.f};
    std::atomic<int> grading_region{0};
    std::atomic<float> region_x{.5f},region_y{.5f},region_width{.5f},region_height{.5f},region_feather{.1f};
    std::mutex input_mutex,output_mutex;
    std::condition_variable wake;
    bool queued=false;
    std::string precision="w8a8";
    Request input;
    Result output;
    std::thread worker;
    gs_texrender_t *capture=nullptr;
    gs_stagesurf_t *stage=nullptr;
    gs_texture_t *texture=nullptr;
    gs_effect_t *effect=nullptr;
    gs_texrender_t *locked_pending=nullptr,*locked_display=nullptr,*motion_capture=nullptr;
    gs_stagesurf_t *motion_stage=nullptr;
    gs_texture_t *reference_texture=nullptr,*flow_texture=nullptr,*depth_texture=nullptr;
    std::unique_ptr<sight_depth_v1> depth_snapshot;
    std::string depth_owner;
    uint64_t depth_sequence=0;
    bool depth_announced=false;
    std::atomic<bool> depth_drawn{false};
    std::shared_ptr<const sight::nr::MotionReference> reference;
    sight::nr::MotionSync motion;
    Clock::time_point next_motion{},motion_at{};
    uint64_t pending_sequence=0,next_sequence=0,motion_sequence=0;
    uint32_t motion_w=0,motion_h=0;
    float motion_coverage=0.f;
    Request displayed;
    uint32_t stage_w=0,stage_h=0;
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    bool grading_open=false; // UI thread
    uint64_t grading_serial=0;
    std::atomic<uint64_t> grading_request{0};
    std::atomic<int64_t> grading_completed{0};
    std::mutex grading_mutex;
    struct GradingPair { QImage original,enhanced; };
    GradingPair grading_result;
    sight::StageTicket grading_ticket;
    gs_texrender_t* grading_render=nullptr;
    gs_stagesurf_t* grading_stage[2]{};
    uint64_t grading_generation=0;
    uint32_t grading_w=0,grading_h=0;
#endif
};
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
// Registry holds weak identities only. A UI operation must acquire a source
// reference before looking up its instance; never retain a filter in a dock.
std::mutex grading_registry_mutex;
std::unordered_map<obs_source_t*,Filter*> grading_registry;
Filter* grading_instance(obs_source_t*source){
    std::lock_guard lock(grading_registry_mutex);
    const auto i=grading_registry.find(source);
    return i==grading_registry.end()?nullptr:i->second;
}
#endif
bool compatible(const Request&a,const Request&b){
    return a.generation==b.generation&&
        a.source_w==b.source_w&&a.source_h==b.source_h&&a.precision==b.precision&&a.sync==b.sync&&
        a.structure==b.structure&&a.clarity==b.clarity&&a.shadows==b.shadows&&a.residual==b.residual&&a.temporal==b.temporal;
}
bool same(const Request&a,const Request&b){
    return compatible(a,b)&&a.w==b.w&&a.h==b.h;
}
enum class Model { Unknown, Small31, HT71 };
Model configured_model(obs_data_t* data){
    if(!data)return Model::Unknown;
    const std::string_view name=obs_data_get_string(data,"model");
    if(name.empty()||name=="small31")return Model::Small31;
    return name=="legacy71"?Model::HT71:Model::Unknown;
}
Model configured_model(const Filter* filter){
    if(!filter||filter->config.empty())return Model::Unknown;
    const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> data(
        obs_data_create_from_json_file(filter->config.c_str()),obs_data_release);
    return configured_model(data.get());
}
std::vector<std::string> arguments(const std::string &config,const std::string &packaged_worker,const Request&r,
                                   bool* eager_ht=nullptr){
    if(config.empty())return {};
    auto *data=obs_data_create_from_json_file(config.c_str());
    if(!data)return {};
    auto read=[&](const char *key){return std::string(obs_data_get_string(data,key));};
    auto python=read("python"),script=read("worker"),repo=read("graph_repo"),
        checkpoint=read("checkpoint"),fused=read("fused_so"),ht=read("ht_directory");
    const auto model=configured_model(data);
    bool graph=obs_data_get_bool(data,"cuda_graph");
    obs_data_release(data);
    if(model==Model::Unknown)return {};
    const bool legacy=model==Model::HT71;
    if(eager_ht)*eager_ht=legacy;
    if(legacy){
        if(!script.empty()&&script!=packaged_worker)return {};
        checkpoint=ht;
        graph=false;
    }
    const bool managed=python.empty()&&repo.empty()&&script.empty()&&fused.empty();
    auto valid=[](const std::string& path){
        return !path.empty()&&path[0]=='/'&&std::filesystem::is_regular_file(path);
    };
    if(legacy){
        std::error_code error;
        const auto dir=std::filesystem::path(checkpoint);
        if(!dir.is_absolute()||!std::filesystem::is_directory(dir,error)||error||
           !std::filesystem::is_regular_file(dir/"manifest.json",error)||error)return {};
    }else if(!valid(checkpoint))return {};
    std::vector<std::string> args;
    if(managed){
        // Resolve executables and graph source only from the module-owned
        // runtime. A model-only configuration cannot select arbitrary code.
        const auto runtime=std::filesystem::path(packaged_worker).parent_path()/"runtime";
        const auto launcher=(runtime/"run-neural").string();
        if(!valid(packaged_worker)||!valid(launcher))return {};
        args={launcher};
        blog(LOG_INFO,"[Sight/NR] SIGHT_NR_MANAGED_RUNTIME");
    }else{
        // Preserve the existing explicitly configured developer route. A
        // partial override must never silently mix with packaged dependencies.
        if(script.empty())script=packaged_worker;
        if(!valid(python)||!valid(script)||repo.empty()||repo[0]!='/'||
           !std::filesystem::is_directory(repo)||(!fused.empty()&&!valid(fused)))return {};
        args={python,"-B","-c",
            "import os,runpy,sys;os.environ.setdefault('OMP_NUM_THREADS','4');"
            "os.environ.setdefault('MKL_NUM_THREADS','4');"
            "repo,worker=sys.argv[1:3];sys.path[:0]=[repo,os.path.dirname(worker)];"
            "sys.argv=[worker]+sys.argv[3:];runpy.run_path(worker,run_name='__main__')",repo,script};
    }
    args.insert(args.end(),{"--checkpoint",checkpoint,"--width",std::to_string(r.w),
        "--height",std::to_string(r.h),"--precision",legacy?"fp32":r.precision});
    if(legacy)args.insert(args.end(),{"--model","legacy71"});
    blog(LOG_INFO,"[Sight/NR] SIGHT_NR_OWNED_WORKER_20261124_E82 packaged=%d",managed||script==packaged_worker);
    // Neutral settings retain the original RGB24 worker command contract.
    auto control=[&](const char*flag,int value,int neutral){
        if(value!=neutral){args.emplace_back(flag);args.push_back(std::to_string(value/100.));}
    };
    control("--structure",r.structure,100);
    control("--input-clarity",r.clarity,0);
    control("--shadow-recovery",r.shadows,0);
    if(r.residual){
        args.emplace_back("--output-format");
        args.emplace_back(r.residual==2?"raw-residual-f32":"residual-f32");
    }
    if(!fused.empty()){args.push_back("--fused-so");args.push_back(fused);}
    if(graph && uint64_t(r.w)*r.h<=1280ull*720)args.push_back("--cuda-graph");
    return args;
}
void worker(Filter*f){
    sight::nr::Process process;
    sight::sd::TemporalHistory history(640);
    Request active,failed;
    bool first=true,using_ht=false;
    sight::NeuralPressureGovernor governor;
    sight::FrameMissPressure render_misses,encode_misses;
    auto next_pressure=Clock::time_point{};
    uint64_t observed_pressure_revision=0;
    uint64_t first_residual_generation=0;
    while(!f->stop){
        Request r;
        uint64_t pressure_revision;
        bool autopilot;
        {
            std::unique_lock lock(f->input_mutex);
            f->wake.wait(lock,[&]{return f->stop||f->queued;});
            if(f->stop)break;
            r=std::move(f->input);f->queued=false;
            pressure_revision=f->pressure_revision;autopilot=f->autopilot.load();
        }
        if(observed_pressure_revision!=pressure_revision){
            governor.reset();render_misses.reset();encode_misses.reset();next_pressure={};observed_pressure_revision=pressure_revision;
        }
        if(autopilot&&Clock::now()>=next_pressure){
            const auto now=Clock::now();next_pressure=now+std::chrono::milliseconds(500);
            const auto timing=synapse::read_render_pressure();
            auto counter_pressure=[&](auto& tracker,const auto& counters)->std::optional<double>{
                if(!counters){tracker.reset();return std::nullopt;}
                return tracker.observe(*counters,now);
            };
            auto pressure=sight::merge_pressure(timing?std::optional<double>(timing->budget_percent()):std::nullopt,
                counter_pressure(render_misses,r.render_counters));
            pressure=sight::merge_pressure(pressure,counter_pressure(encode_misses,r.encode_counters));
            const int cap=governor.observe(pressure,now);
            bool changed=false;
            {
                std::lock_guard lock(f->input_mutex);
                if(f->pressure_revision==pressure_revision)changed=f->pressure_hz.exchange(cap)!=cap;
            }
            if(changed)blog(LOG_INFO,"[Sight/NR] Render pressure cap: %d Hz (0 = unrestricted)",cap);
        }
        auto cancelled=[&]{return f->stop||f->generation.load()!=r.generation;};
        if(cancelled()||same(r,failed)){f->busy=false;continue;}
        if(!same(r,active)){
            history.reset();process.close();active={};
            try {
                auto args=arguments(f->config,f->packaged_worker,r,&using_ht);
                if(args.empty()||!process.start(std::move(args))){
                    blog(LOG_WARNING,"[Sight/NR] local worker configuration missing or invalid; passthrough");
                    failed=r;failed.rgb.clear();failed.alpha.clear();f->busy=false;continue;
                }
            }catch(const std::exception&e){
                blog(LOG_WARNING,"[Sight/NR] local worker setup failed: %s",e.what());
                failed=r;failed.rgb.clear();failed.alpha.clear();f->busy=false;continue;
            }
            active=r;active.rgb.clear();active.alpha.clear();first=true;++f->worker_starts;
        }
        std::vector<uint8_t> rendered;
        const size_t response_size=r.residual?4+size_t(r.w)*r.h*12:0;
        if(!process.exchange(r.rgb,rendered,first?frame_timeout(r)+30000:frame_timeout(r),cancelled,response_size)){
            history.reset();process.close();active={};
            if(!cancelled()){
                failed=r;failed.rgb.clear();failed.alpha.clear();
                blog(LOG_WARNING,"[Sight/NR] worker stopped or timed out; passthrough until settings change");
            }
            f->busy=false;continue;
        }
        if(first) {
            blog(LOG_INFO,"[Sight/NR] SIGHT_NR_REAL_RGB_20261123_C8A4 %ux%u %s",
                r.w,r.h,using_ht?"fp32":r.precision.c_str());
            blog(LOG_INFO,"[Sight/NR] SIGHT_NR_CONDITIONING_20261123_90AF structure=%d clarity=%d shadows=%d",
                r.structure,r.clarity,r.shadows);
            first=false;
        }
        if(!cancelled()){
            Result result;
            if(r.residual){
                if(!sight::nr::decode_float_residual(rendered,size_t(r.w)*r.h,result.delta)){
                    history.reset();process.close();active={};failed=r;failed.rgb.clear();failed.alpha.clear();f->busy=false;
                    blog(LOG_WARNING,"[Sight/NR] Invalid NRF1 residual; passthrough until settings change");
                    continue;
                }
                if(first_residual_generation!=r.generation){
                    blog(LOG_INFO,"[Sight/NR] SIGHT_NR_FLOAT_RESIDUAL_20261124_A91 mode=%d %ux%u",r.residual,r.w,r.h);
                    first_residual_generation=r.generation;
                }
            }else{
                result.delta.resize(size_t(r.w)*r.h*4);
                for(size_t i=0;i<size_t(r.w)*r.h;++i){
                    for(int c=0;c<3;++c)
                        result.delta[i*4+c]=(int(rendered[i*3+c])-int(r.rgb[i*3+c]))/255.f;
                    result.delta[i*4+3]=0.f;
                }
            }
            if(r.sync==1 && r.temporal>0 && std::max(r.w,r.h)<=640 && r.alpha.size()==size_t(r.w)*r.h){
                try {
                    cv::Mat rgba;
                    cv::cvtColor(cv::Mat(int(r.h),int(r.w),CV_8UC3,r.rgb.data()),rgba,cv::COLOR_RGB2RGBA);
                    cv::insertChannel(cv::Mat(int(r.h),int(r.w),CV_8UC1,r.alpha.data()),rgba,3);
                    auto stats=history.apply(r.generation,rgba,result.delta,r.temporal/100.f,r.captured);
                    r.history_weight=stats.mean_weight;
                }catch(const cv::Exception&){history.reset();}
            }else history.reset();
            if(r.sync==1) {
                try{result.reference=sight::nr::make_reference(r.sequence,r.rgb,int(r.w),int(r.h));}
                catch(const cv::Exception&){result.reference.reset();}
            }
            r.completed=Clock::now();
            result.key=std::move(r);result.key.rgb.clear();result.key.alpha.clear();
            std::lock_guard lock(f->output_mutex);
            if(!cancelled())f->output=std::move(result);
        }
        f->busy=false;
    }
}
void defaults(obs_data_t*s){
    obs_data_set_default_int(s,"resolution",320);
    obs_data_set_default_int(s,"inference_hz",0);
    obs_data_set_default_bool(s,"autopilot",false);
    obs_data_set_default_bool(s,"adaptive_resolution",false);
    obs_data_set_default_string(s,"precision","w8a8");
    obs_data_set_default_double(s,"strength",1.);
    obs_data_set_default_double(s,"relighting",1.);
    obs_data_set_default_double(s,"surface_detail",1.);
    obs_data_set_default_double(s,"color_strength",1.);
    obs_data_set_default_double(s,"highlight_protection",0.);
    obs_data_set_default_double(s,"hud_protection",0.);
    obs_data_set_default_int(s,"sync_mode",1);
    obs_data_set_default_double(s,"structure_preservation",1.);
    obs_data_set_default_double(s,"input_clarity",0.);
    obs_data_set_default_double(s,"shadow_recovery",0.);
    obs_data_set_default_int(s,"residual_format",0);
    obs_data_set_default_double(s,"temporal_stability",0.);
    obs_data_set_default_double(s,"edge_aware",0.);
    obs_data_set_default_double(s,"depth_guidance",0.);
    obs_data_set_default_int(s,"grading_region",0);
    obs_data_set_default_double(s,"preserve_highlights",0.0);
    obs_data_set_default_double(s,"preserve_shadows",0.0);
    obs_data_set_default_double(s,"artifact_guard",0.0);
    obs_data_set_default_double(s,"texture_hold",0.0);
    obs_data_set_default_double(s,"grading_radius",4.0);
    obs_data_set_default_double(s,"region_x",0.5);
    obs_data_set_default_double(s,"region_y",0.5);
    obs_data_set_default_double(s,"region_width",0.5);
    obs_data_set_default_double(s,"region_height",0.5);
    obs_data_set_default_double(s,"region_feather",0.1);
}
void update(void*data,obs_data_t*s){
    auto*f=static_cast<Filter*>(data);
    auto edge=obs_data_get_int(s,"resolution");
    std::string p=obs_data_get_string(s,"precision");
    if(p!="fp32")p="w8a8";
    double strength=obs_data_get_double(s,"strength");
    if(!std::isfinite(strength))strength=0.;
    auto slider=[&](const char*name,double maximum,double fallback){
        const auto v=obs_data_get_double(s,name);
        return float(std::isfinite(v)?std::clamp(v,0.,maximum):fallback);
    };
    {
        std::lock_guard lock(f->input_mutex);
        const int next=(edge==0||edge==640||edge==960||edge==1280)?int(edge):320;
        const int sync=int(std::clamp<int64_t>(obs_data_get_int(s,"sync_mode"),0,2));
        const int structure=int(std::lround(slider("structure_preservation",1.,1.)*100));
        const int clarity=int(std::lround(slider("input_clarity",1.,0.)*100));
        const int shadows=int(std::lround(slider("shadow_recovery",1.,0.)*100));
        const int residual=int(std::clamp<int64_t>(obs_data_get_int(s,"residual_format"),0,2));
        const int temporal=int(std::lround(slider("temporal_stability",.9,0.)*100));
        if(f->edge!=next||f->precision!=p||f->sync!=sync||f->structure!=structure||
           f->clarity!=clarity||f->shadows!=shadows||f->residual!=residual||f->temporal!=temporal||((f->strength<=0)!=(strength<=0)))
            {++f->generation;f->drawn_size=0;}
        const bool autopilot=obs_data_get_bool(s,"autopilot");
        f->adaptive_resolution=obs_data_get_bool(s,"adaptive_resolution");
        if(f->autopilot.load()!=autopilot){
            ++f->pressure_revision;f->pressure_hz=0;f->autopilot=autopilot;
        }
        const auto hz=obs_data_get_int(s,"inference_hz");
        f->inference_hz=(hz==5||hz==10||hz==15||hz==20||hz==30||hz==60)?int(hz):0;
        f->edge=next;f->sync=sync;f->structure=structure;f->clarity=clarity;f->shadows=shadows;
        f->precision=p;f->residual=residual;f->temporal=temporal;
        f->strength=float(std::clamp(strength,0.,5.));
        f->relighting=slider("relighting",5.,1.);
        f->surface_detail=slider("surface_detail",5.,1.);
        f->color_strength=slider("color_strength",5.,1.);
        f->highlight_protection=slider("highlight_protection",1.,0.);
        f->hud_protection=slider("hud_protection",1.,0.);
        f->edge_aware=slider("edge_aware",1.,0.);
        f->depth_guidance=slider("depth_guidance",1.,0.);
        f->grading_region=int(std::clamp<int64_t>(obs_data_get_int(s,"grading_region"),0,4));
        f->preserve_highlights=slider("preserve_highlights",1.0,0.0);
        f->preserve_shadows=slider("preserve_shadows",1.0,0.0);
        f->artifact_guard=slider("artifact_guard",1.0,0.0);
        f->texture_hold=slider("texture_hold",1.0,0.0);
        f->grading_radius=slider("grading_radius",32.0,4.0);
        f->region_x=slider("region_x",1.0,0.5);
        f->region_y=slider("region_y",1.0,0.5);
        f->region_width=slider("region_width",1.0,0.5);
        f->region_height=slider("region_height",1.0,0.5);
        f->region_feather=slider("region_feather",1.0,0.1);
    }
}
void render_stats(void *data,calldata_t *args){
    auto *f=static_cast<Filter*>(data);
    const auto size=f->drawn_size.load();
    calldata_set_int(args,"width",int64_t(size>>32));
    calldata_set_int(args,"height",int64_t(size&0xffffffffu));
}
void sync_stats(void* data,calldata_t* args){
    auto *f=static_cast<Filter*>(data);
    calldata_set_int(args,"submitted_mode",f->submitted_mode.load());
    calldata_set_int(args,"submitted_sequence",f->submitted_sequence.load());
}
void input_stats(void*data,calldata_t*args){
    auto*f=static_cast<Filter*>(data);
    const uint32_t packed=f->drawn_conditioning.load();
    calldata_set_int(args,"structure",packed&255u);
    calldata_set_int(args,"clarity",(packed>>8)&255u);
    calldata_set_int(args,"shadows",(packed>>16)&255u);
}
void residual_stats(void*data,calldata_t*args){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(args,"format",f->drawn_size?f->drawn_residual.load():-1);
}
void temporal_stats(void*data,calldata_t*args){
    auto*f=static_cast<Filter*>(data);
    calldata_set_float(args,"history_weight",f->drawn_size?f->drawn_history_weight.load():0.f);
}
void depth_stats(void*data,calldata_t*args){
    auto*f=static_cast<Filter*>(data);
    calldata_set_bool(args,"active",f->drawn_size&&f->depth_drawn.load());
}
void* create(obs_data_t*s,obs_source_t*source){
    auto*f=new Filter;
    f->source=source;
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_pressure_v1(out int cap_hz, out int effective_hz)",
        [](void*data,calldata_t*d){auto*f=static_cast<Filter*>(data);const int cap=f->autopilot?f->pressure_hz.load():0;
            calldata_set_int(d,"cap_hz",cap);calldata_set_int(d,"effective_hz",sight::combine_inference_limits(f->inference_hz.load(),cap));},f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_resolution_v1(out int target_edge)",
        [](void*data,calldata_t*d){calldata_set_int(d,"target_edge",static_cast<Filter*>(data)->target_edge.load());},f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_stats_v1(out int width, out int height)",
        render_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_sync_stats_v1(out int submitted_mode, out int submitted_sequence)",
        sync_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_input_stats_v1(out int structure, out int clarity, out int shadows)",
        input_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_residual_stats_v1(out int format)",residual_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_temporal_stats_v1(out float history_weight)",temporal_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_depth_stats_v1(out bool active)",depth_stats,f);
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_worker_v1(out int starts)",
        [](void*data,calldata_t*d){calldata_set_int(d,"starts",static_cast<Filter*>(data)->worker_starts.load());},f);
    if(const char *env=std::getenv("SIGHT_NR_CONFIG"))f->config=env;
    else if(char *path=obs_module_config_path("neural-rendering.json")){
        f->config=path;bfree(path);
    }
    if(char *path=obs_module_file("neural-rendering/worker.py")){
        // OBS may supply a relative module data root (notably staged/local
        // launches). Resolve only the trusted module-owned worker path;
        // explicit config paths still require absolute local paths.
        std::error_code ec;
        const auto absolute=std::filesystem::absolute(path,ec);
        if(!ec)f->packaged_worker=absolute.lexically_normal().string();
        bfree(path);
    }
    update(f,s);
    obs_enter_graphics();
    if(char *path=obs_module_file("sight-neural-rendering.effect")){
        char *errors=nullptr;
        f->effect=gs_effect_create_from_file(path,&errors);
        if(errors){blog(LOG_WARNING,"[Sight/NR] shader: %s",errors);bfree(errors);}
        bfree(path);
    }
    obs_leave_graphics();
    f->worker=std::thread(worker,f);
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    {std::lock_guard lock(grading_registry_mutex);grading_registry.emplace(source,f);}
    proc_handler_add(obs_source_get_proc_handler(source),
        "void sight_neural_rendering_preview_stats_v1(out int completed, out int pending)",
        [](void*data,calldata_t*d){auto*f=static_cast<Filter*>(data);calldata_set_int(d,"completed",f->grading_completed.load());
            calldata_set_int(d,"pending",f->grading_request.load()?1:0);},f);
#endif
    return f;
}
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
QImage grading_image(const Filter::GradingPair&pair,int mode,int split){
    if(pair.original.isNull()||pair.enhanced.isNull())return {};
    QImage result=pair.enhanced.copy();
    if(mode==0){
        QPainter painter(&result);
        const int x=result.width()*split/100;
        painter.setCompositionMode(QPainter::CompositionMode_Source);
        painter.drawImage(QRect(0,0,x,result.height()),pair.original,QRect(0,0,x,result.height()));
    }else if(mode==1)result=pair.original;
    else if(mode==3){
        for(int y=0;y<result.height();++y){
            auto*d=result.scanLine(y);const auto*a=pair.original.constScanLine(y);const auto*b=pair.enhanced.constScanLine(y);
            for(int x=0;x<result.width();++x){
                const int i=x*4;const int v=std::min(255,4*std::max({std::abs(int(a[i])-b[i]),std::abs(int(a[i+1])-b[i+1]),std::abs(int(a[i+2])-b[i+2])}));
                d[i]=v;d[i+1]=v/3;d[i+2]=0;d[i+3]=255;
            }
        }
    }
    return result;
}
// Only the UI consumes this private snapshot. No scene settings are changed.
bool grading_dialog(obs_properties_t*,obs_property_t*,void* data){
    auto*f=static_cast<Filter*>(data);
    auto*app=qobject_cast<QApplication*>(QCoreApplication::instance());
    if(!f||!app||app->thread()!=QThread::currentThread()||f->grading_open)return false;
    auto*retained=obs_source_get_ref(f->source);
    if(!retained)return false;
    f->grading_open=true;
    QDialog dialog;
    dialog.setObjectName("sightNeuralGrading");
    dialog.setWindowTitle("lll.sight · Neural grading comparison");
    dialog.setWindowModality(Qt::ApplicationModal);
    dialog.resize(720,540);
    auto*layout=new QVBoxLayout(&dialog);
    auto*status=new QLabel("Waiting for an enhanced source frame…",&dialog);
    status->setObjectName("sightGradingStatus");status->setWordWrap(true);
    auto*canvas=new QLabel(&dialog);canvas->setObjectName("sightGradingImage");
    canvas->setAlignment(Qt::AlignCenter);canvas->setMinimumSize(320,180);
    auto*mode=new QComboBox(&dialog);mode->setObjectName("sightGradingMode");
    mode->addItems({"Split · original / enhanced","Original","Enhanced","Difference · 4× RGB magnitude"});
    auto*split=new QSlider(Qt::Horizontal,&dialog);split->setObjectName("sightGradingSplit");
    split->setRange(0,100);split->setValue(50);split->setAccessibleName("Original portion");
    auto*refresh=new QPushButton("Refresh snapshot",&dialog);refresh->setObjectName("sightGradingRefresh");
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close,&dialog);
    layout->addWidget(status);layout->addWidget(canvas,1);layout->addWidget(mode);layout->addWidget(split);
    layout->addWidget(refresh);layout->addWidget(buttons);
    Filter::GradingPair pair;
    auto paint=[&](){
        const auto result=grading_image(pair,mode->currentIndex(),split->value());
        if(!result.isNull())canvas->setPixmap(QPixmap::fromImage(result).scaled(canvas->size(),Qt::KeepAspectRatio,Qt::SmoothTransformation));
    };
    QTimer timer;timer.setInterval(75);int attempts=0;
    auto cancel=[&](){std::lock_guard lock(f->grading_mutex);f->grading_request=0;f->grading_result={};};
    auto request=[&](){
        std::lock_guard lock(f->grading_mutex);
        pair={};canvas->clear();status->setText("Waiting for an enhanced source frame…");
        f->grading_result={};f->grading_request=++f->grading_serial;attempts=0;timer.start();
    };
    QObject::connect(&timer,&QTimer::timeout,&dialog,[&](){
        {std::unique_lock lock(f->grading_mutex,std::try_to_lock);
            if(lock&&!f->grading_result.original.isNull())pair=std::move(f->grading_result);}
        if(!pair.original.isNull()){timer.stop();status->setText("Frozen comparison · same input frame · preview only");paint();}
        else if(++attempts>=120){timer.stop();cancel();status->setText("No enhanced frame received. Enable the filter on a rendered SDR source and refresh.");}
    });
    QObject::connect(mode,&QComboBox::currentIndexChanged,&dialog,[&](int index){split->setEnabled(index==0);paint();});
    QObject::connect(split,&QSlider::valueChanged,&dialog,[&](int){paint();});
    QObject::connect(refresh,&QPushButton::clicked,&dialog,request);
    QObject::connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    request();dialog.exec();timer.stop();cancel();f->grading_open=false;obs_source_release(retained);return false;
}
// UI timer issues at most one outstanding pair request. Hidden/paused docks
// cancel immediately; no source is activated or duplicated to feed a preview.
class GradingDock final:public QWidget{
    QComboBox*picker;QComboBox*mode;QSlider*split;QLabel*status;QLabel*canvas;
    QCheckBox*live;QTimer timer;Filter::GradingPair pair;
    std::vector<obs_weak_source_t*> entries;
    int selected=-1;
    Clock::time_point last_pair{};
    template<class Fn> void with_filter(Fn fn){
        if(selected<0||size_t(selected)>=entries.size())return;
        auto*source=obs_weak_source_get_source(entries[selected]);
        if(!source)return;
        if(auto*f=grading_instance(source))fn(f);
        obs_source_release(source);
    }
    void cancel(){
        with_filter([](Filter*f){
            if(f->grading_open)return;
            std::lock_guard lock(f->grading_mutex);f->grading_request=0;f->grading_result={};
        });
    }
    void paint_pair(){
        auto image=grading_image(pair,mode->currentIndex(),split->value());
        if(!image.isNull())canvas->setPixmap(QPixmap::fromImage(image).scaled(canvas->size(),Qt::KeepAspectRatio,Qt::SmoothTransformation));
    }
    void clear_entries(){for(auto*w:entries)obs_weak_source_release(w);entries.clear();}
    void scan(){
        std::string previous;
        with_filter([&](Filter*f){previous=obs_source_get_uuid(f->source);});
        cancel();selected=-1;clear_entries();pair={};canvas->clear();last_pair={};
        QSignalBlocker block(picker);
        picker->clear();picker->addItem("Choose a neural rendering filter");
        std::vector<obs_weak_source_t*> candidates;
        {std::lock_guard lock(grading_registry_mutex);
            for(const auto&item:grading_registry)candidates.push_back(obs_source_get_weak_source(item.first));}
        for(auto*w:candidates){
            auto*source=obs_weak_source_get_source(w);
            auto*parent=source?obs_filter_get_parent(source):nullptr;
            if(source&&parent&&!obs_source_removed(source)&&!obs_source_removed(parent)){
                picker->addItem(QString::fromUtf8(obs_source_get_name(parent))+" / "+QString::fromUtf8(obs_source_get_name(source)));
                entries.push_back(w);
                if(previous==obs_source_get_uuid(source))selected=int(entries.size())-1;
            }else obs_weak_source_release(w);
            if(source)obs_source_release(source);
        }
        picker->setCurrentIndex(selected+1);
        status->setText(selected<0?"Choose a filter on an active source.":"Waiting for an enhanced frame…");
    }
    void tick(){
        if(!isVisible()||!live->isChecked()||selected<0)return;
        bool available=false;
        with_filter([&](Filter*f){
            if(f->grading_open){available=true;status->setText("Snapshot inspector is open · live preview paused");return;}
            if(!obs_filter_get_parent(f->source)||obs_source_removed(f->source)||!obs_source_enabled(f->source)){cancel();return;}
            available=true;
            {
                std::unique_lock lock(f->grading_mutex,std::try_to_lock);
                if(!lock)return;
                if(!f->grading_result.original.isNull()){
                    pair=std::move(f->grading_result);last_pair=Clock::now();
                }
                if(!f->grading_request)f->grading_request=++f->grading_serial;
            }
            if(last_pair!=Clock::time_point{}&&Clock::now()-last_pair<std::chrono::seconds(2)){
                status->setText("Live comparison · preview only");paint_pair();
            }else{
                pair={};canvas->clear();status->setText("Waiting for an enhanced frame…");
            }
        });
        if(!available){pair={};canvas->clear();status->setText("Filter unavailable · refresh sources");}
    }
public:
    GradingDock(){
        setObjectName("sightNeuralGradingDock");
        auto*layout=new QVBoxLayout(this);
        layout->setContentsMargins(6,6,6,6);
        picker=new QComboBox(this);picker->setObjectName("sightGradingSource");
        auto*refresh=new QPushButton("Refresh sources",this);
        live=new QCheckBox("Live preview (up to 4 Hz)",this);live->setChecked(true);
        status=new QLabel(this);status->setObjectName("sightGradingStatus");status->setWordWrap(true);
        canvas=new QLabel(this);canvas->setObjectName("sightGradingImage");canvas->setAlignment(Qt::AlignCenter);
        canvas->setMinimumSize(180,100);canvas->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Ignored);
        mode=new QComboBox(this);mode->setObjectName("sightGradingMode");
        mode->addItems({"Split · original / enhanced","Original","Enhanced","Difference · 4× RGB magnitude"});
        split=new QSlider(Qt::Horizontal,this);split->setObjectName("sightGradingSplit");split->setRange(0,100);split->setValue(50);split->setAccessibleName("Original portion");
        layout->addWidget(picker);layout->addWidget(refresh);layout->addWidget(live);layout->addWidget(status);
        layout->addWidget(canvas,1);layout->addWidget(mode);layout->addWidget(split);
        timer.setInterval(250);
        connect(&timer,&QTimer::timeout,this,[this]{tick();});
        connect(refresh,&QPushButton::clicked,this,[this]{scan();});
        connect(picker,&QComboBox::currentIndexChanged,this,[this](int i){cancel();selected=i-1;pair={};canvas->clear();last_pair={};tick();});
        connect(live,&QCheckBox::toggled,this,[this](bool on){if(!on){cancel();status->setText("Paused · frozen comparison");}else tick();});
        connect(mode,&QComboBox::currentIndexChanged,this,[this](int i){split->setEnabled(i==0);paint_pair();});
        connect(split,&QSlider::valueChanged,this,[this]{paint_pair();});
    }
    ~GradingDock()override{timer.stop();cancel();clear_entries();}
protected:
    void showEvent(QShowEvent*e)override{QWidget::showEvent(e);scan();timer.start();}
    void hideEvent(QHideEvent*e)override{timer.stop();cancel();QWidget::hideEvent(e);}
};
void grading_release(Filter*f){
    f->grading_ticket.clear();
    if(f->grading_render){gs_texrender_destroy(f->grading_render);f->grading_render=nullptr;}
    for(auto&stage:f->grading_stage){if(stage)gs_stagesurface_destroy(stage);stage=nullptr;}
    f->grading_w=f->grading_h=0;
}
void grading_tick(Filter*f,uint32_t w,uint32_t h){
    const auto request=f->grading_request.load();
    if(!request){if(f->grading_render)grading_release(f);return;}
    if(f->grading_generation!=f->generation.load())f->grading_ticket.clear();
    const auto action=f->grading_ticket.action(obs_get_video_frame_time(),request,w,h,Clock::now());
    if(action==sight::StageAction::Discard){f->grading_ticket.clear();return;}
    if(action!=sight::StageAction::Read)return;
    std::unique_lock lock(f->grading_mutex,std::try_to_lock);
    if(!lock)return;
    f->grading_ticket.clear();
    if(f->grading_request!=request)return;
    QImage images[2];
    for(int i=0;i<2;++i){
        uint8_t*bytes=nullptr;uint32_t pitch=0;
        if(!gs_stagesurface_map(f->grading_stage[i],&bytes,&pitch))return;
        if(bytes&&pitch>=f->grading_w*4)
            images[i]=QImage(bytes,int(f->grading_w),int(f->grading_h),int(pitch),QImage::Format_RGBA8888).copy();
        gs_stagesurface_unmap(f->grading_stage[i]);
        if(images[i].isNull())return;
    }
    f->grading_result={std::move(images[0]),std::move(images[1])};f->grading_request=0;++f->grading_completed;
}
// Reuse the already-rendered libobs filter input, or the exact locked texture.
// Two offscreen passes never change the program render's uniforms permanently.
template<class Bind>
void grading_offer(Filter*f,uint32_t w,uint32_t h,gs_texture_t*locked,float live_strength,uint64_t generation,Bind bind){
    const auto request=f->grading_request.load();
    if(!request||f->grading_ticket.pending)return;
    const auto edge=std::max(w,h),limit=std::min(640u,edge);
    const auto pw=std::max(1u,uint32_t(uint64_t(w)*limit/edge)),ph=std::max(1u,uint32_t(uint64_t(h)*limit/edge));
    if(!f->grading_render||pw!=f->grading_w||ph!=f->grading_h){
        grading_release(f);f->grading_render=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
        for(auto&stage:f->grading_stage)stage=gs_stagesurface_create(pw,ph,GS_RGBA);
        f->grading_w=pw;f->grading_h=ph;
    }
    if(!f->grading_render||!f->grading_stage[0]||!f->grading_stage[1])return;
    bool success=true;
    for(int i=0;i<2;++i){
        gs_texrender_reset(f->grading_render);
        if(!gs_texrender_begin(f->grading_render,pw,ph)){success=false;break;}
        gs_projection_push();gs_matrix_push();gs_matrix_identity();gs_ortho(0,float(w),0,float(h),-100,100);
        gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
        bind(i?live_strength:0.f);
        if(locked){
            gs_effect_set_texture(gs_effect_get_param_by_name(f->effect,"image"),locked);
            while(gs_effect_loop(f->effect,"Draw"))gs_draw_sprite(locked,0,w,h);
        }else obs_source_process_filter_end(f->source,f->effect,w,h);
        gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->grading_render);
        auto*tex=gs_texrender_get_texture(f->grading_render);
        if(!tex){success=false;break;}
        gs_stage_texture(f->grading_stage[i],tex);
    }
    if(success){
        f->grading_generation=generation;
        f->grading_ticket.begin(obs_get_video_frame_time(),request,w,h,pw,ph,Clock::now());
    }
}
#endif
void destroy(void*data){
    auto*f=static_cast<Filter*>(data);if(!f)return;
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    {std::lock_guard lock(grading_registry_mutex);grading_registry.erase(f->source);}
#endif
    {std::lock_guard lock(f->input_mutex);f->stop=true;}
    f->wake.notify_all();
    if(f->worker.joinable())f->worker.join();
    obs_enter_graphics();
    if(f->texture)gs_texture_destroy(f->texture);
    if(f->capture)gs_texrender_destroy(f->capture);
    if(f->stage)gs_stagesurface_destroy(f->stage);
    if(f->locked_pending)gs_texrender_destroy(f->locked_pending);
    if(f->locked_display)gs_texrender_destroy(f->locked_display);
    if(f->motion_capture)gs_texrender_destroy(f->motion_capture);
    if(f->motion_stage)gs_stagesurface_destroy(f->motion_stage);
    if(f->reference_texture)gs_texture_destroy(f->reference_texture);
    if(f->flow_texture)gs_texture_destroy(f->flow_texture);
    if(f->depth_texture)gs_texture_destroy(f->depth_texture);
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    grading_release(f);
#endif
    if(f->effect)gs_effect_destroy(f->effect);
    obs_leave_graphics();
    delete f;
}
obs_properties_t*properties(void*data){
    auto*p=obs_properties_create();
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    obs_properties_add_button2(p,"grading_preview","Inspect neural grading…",grading_dialog,data);
#endif
    auto*r=obs_properties_add_list(p,"resolution","Inference long edge",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(r,"320 (Realtime target)",320);
    obs_property_list_add_int(r,"640 (More detail)",640);
    obs_property_list_add_int(r,"960 (High detail)",960);
    obs_property_list_add_int(r,"1280 (Heavy)",1280);
    obs_property_list_add_int(r,"Full source resolution (slow)",0);
    auto* cadence=obs_properties_add_list(p,"inference_hz","Maximum inference cadence",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(cadence,"Unrestricted",0);
    for(int hz:{5,10,15,20,30,60}){
        auto label=std::to_string(hz)+" Hz";obs_property_list_add_int(cadence,label.c_str(),hz);
    }
    obs_property_set_long_description(cadence,"Limits new inference captures, not live rendering.");
    auto* pilot=obs_properties_add_bool(p,"autopilot","Protect OBS render budget");
    obs_property_set_long_description(pilot,"Caps neural captures at 10 Hz under sustained render pressure or missed frames; recovers after sustained relief.");
    auto* adaptive=obs_properties_add_bool(p,"adaptive_resolution","Allow lower neural resolution under pressure");
    obs_property_set_long_description(adaptive,"Requires render budget protection. Live and motion modes only; reloads worker at tier changes. Previous correction may expire.");
    const auto model=configured_model(static_cast<const Filter*>(data));
    if(model==Model::HT71){
        auto*q=obs_properties_add_text(p,"precision_fixed",
            "HT71 precision: eager FP32 (fixed). Your Small31 precision preference is retained.",
            OBS_TEXT_INFO);
        obs_property_text_set_info_word_wrap(q,true);
    }else{
        auto*q=obs_properties_add_list(p,"precision","Precision (Small31)",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(q,"Selective INT8","w8a8");
        obs_property_list_add_string(q,"FP32","fp32");
    }
    auto*residual=obs_properties_add_list(p,"residual_format","Neural correction precision",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(residual,"RGB24 (compatible)",0);
    obs_property_list_add_int(residual,"Float32 (fine correction)",1);
    obs_property_list_add_int(residual,"Float32 (unclipped correction)",2);
    obs_property_set_long_description(residual,"Float modes require the updated local worker. Unclipped retains predictions before display-range clipping; use highlight / shadow protection when amplifying. Changes restart the worker.");
    auto *sync=obs_properties_add_list(p,"sync_mode","Synchronization",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(sync,"Live (lowest latency)",0);
#ifdef SIGHT_HAVE_DENSE_FLOW
    obs_property_list_add_int(sync,"Motion compensated",1);
#else
    obs_property_list_add_int(sync,"Motion gated (no optical flow)",1);
#endif
    obs_property_list_add_int(sync,"Frame locked (exact alignment)",2);
    obs_property_set_long_description(sync,"Motion compensated tracks the captured frame and fades uncertain corrections. Frame locked holds the full-resolution input until its corresponding neural result is ready; video may lag audio.");
    auto*temporal=obs_properties_add_float_slider(p,"temporal_stability","Temporal stability",0.,.9,.05);
    obs_property_set_long_description(temporal,"Motion-compensated mode at inference long edge up to 640. Blend only the preceding raw correction at matching source pixels. Zero disables history. Changes restart the worker.");
    auto*input=obs_properties_create();
    auto*structure=obs_properties_add_float_slider(input,"structure_preservation","Structure preservation",0.,1.,.01);
    obs_property_set_long_description(structure,"Experimental network conditioning. 1 preserves the original conditioning; lower values alter the network's structure input. Changes restart the worker.");
    auto*clarity=obs_properties_add_float_slider(input,"input_clarity","Input clarity",0.,1.,.01);
    obs_property_set_long_description(clarity,"Edge-aware suppression of small noise and compression variations before inference only.");
    auto*shadows=obs_properties_add_float_slider(input,"shadow_recovery","Shadow recovery",0.,1.,.01);
    obs_property_set_long_description(shadows,"Lift low and mid tones for neural inference only. The original source exposure is preserved in compositing.");
    obs_properties_add_group(p,"neural_input","Neural input",OBS_GROUP_NORMAL,input);
    obs_properties_add_float_slider(p,"strength","Strength multiplier",0.,5.,.05);
    auto *light=obs_properties_add_float_slider(p,"relighting","Relighting",0.,5.,.05);
    obs_property_set_long_description(light,"Amplifies broad luminance changes predicted by the neural renderer. 1 is neutral.");
    auto *detail=obs_properties_add_float_slider(p,"surface_detail","Surface detail",0.,5.,.05);
    obs_property_set_long_description(detail,"Amplifies localized luminance changes in the neural residual, not sharpening of the original source. Native inference preserves the finest available neural variations.");
    auto *color=obs_properties_add_float_slider(p,"color_strength","Color",0.,5.,.05);
    obs_property_set_long_description(color,"Amplifies chromatic changes predicted by the neural renderer. 1 is neutral.");
    auto*edge_aware=obs_properties_add_float_slider(p,"edge_aware","Edge-aware upscaling",0.,1.,.05);
    obs_property_set_long_description(edge_aware,"Guide the low-resolution neural correction with full-resolution source color and alpha. Reduces correction bleed at visible boundaries. Zero uses ordinary interpolation; native inference is unchanged. No model restart.");
    auto*depth=obs_properties_add_float_slider(p,"depth_guidance","Depth guidance",0.,1.,.05);
    obs_property_set_long_description(depth,"Reuse a Depth Camera filter immediately upstream in Original source mode. Fresh relative depth guides correction interpolation and relighting separation. Live/motion-compensated only; falls back to RGB guidance if unavailable. No additional model.");
    auto*hud=obs_properties_add_float_slider(p,"hud_protection","HUD / fine text protection",0.,1.,.05);
    obs_property_set_long_description(hud,"Suppresses neural corrections on narrow high-contrast light or dark strokes at source resolution. A spatial heuristic, not text recognition; fine scene detail can also be protected. Zero disables it; no worker restart.");
    auto *protect=obs_properties_add_float_slider(p,"highlight_protection","Highlight / shadow protection",0.,1.,.01);
    obs_property_set_long_description(protect,"Softly compresses amplified corrections near RGB limits to reduce clipping without changing their color direction.");
    auto*finish=obs_properties_create();
    auto finish_slider=[&](const char*key,const char*label,const char*help,double max=1.,double min=0.,double step=.05){
        auto*prop=obs_properties_add_float_slider(finish,key,label,min,max,step);
        obs_property_set_long_description(prop,help);
    };
    finish_slider("preserve_highlights","Preserve bright areas","Suppress neural changes in bright source areas, independently of clipping protection.");
    finish_slider("preserve_shadows","Preserve dark areas","Suppress neural changes in dark source areas, independently of inference shadow recovery.");
    finish_slider("artifact_guard","Artifact guard","Limit strong neural corrections in locally flat source regions. Spatial heuristic, not semantic recognition.");
    finish_slider("texture_hold","Preserve original texture","Attenuate high-frequency luminance corrections while retaining broad relighting. Does not sharpen the source.");
    finish_slider("grading_radius","Relighting separation radius","Sampling radius in correction pixels for broad versus fine luminance changes. Only used when their gains differ.",32.,.5,.5);
    auto*region=obs_properties_add_list(finish,"grading_region","Enhance region",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(region,"Whole image",0);
    obs_property_list_add_int(region,"Inside ellipse",1);
    obs_property_list_add_int(region,"Outside ellipse",2);
    obs_property_list_add_int(region,"Subject (upstream matte)",3);
    obs_property_list_add_int(region,"Background (upstream matte)",4);
    obs_property_set_long_description(region,"Subject/background requires a fresh analysis-only Subject Cutout immediately upstream. Live/motion modes only; missing or incompatible matte leaves the source unenhanced.");
    finish_slider("region_x","Center X","Normalized horizontal center.",1.,0.,.01);
    finish_slider("region_y","Center Y","Normalized vertical center.",1.,0.,.01);
    finish_slider("region_width","Width","Fraction of source width.",1.,.01,.01);
    finish_slider("region_height","Height","Fraction of source height.",1.,.01,.01);
    finish_slider("region_feather","Feather","Fraction of ellipse radius used for the soft boundary.");
    obs_properties_add_group(p,"grading_finish","Neural finishing and preservation",OBS_GROUP_NORMAL,finish);
    auto*t=obs_properties_add_text(p,"local_backend",model==Model::HT71
        ?"Configured model: local HT71 worker. Missing backend passes through."
        :model==Model::Small31?"Configured model: local Small31 worker. Missing backend passes through."
        :"Experimental local CUDA worker. Select a model in Sight settings. Missing backend passes through.",OBS_TEXT_INFO);
    obs_property_text_set_info_type(t,OBS_TEXT_INFO_NORMAL);
    return p;
}
const char* name(void*){return "lll.sight Neural Rendering (Experimental)";}
bool capture_source(gs_texrender_t *&capture,obs_source_t *target,uint32_t cw,uint32_t ch,uint32_t w,uint32_t h){
    if(!capture)capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!capture)return false;
    gs_texrender_reset(capture);
    if(!gs_texrender_begin(capture,cw,ch))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(w),0,float(h),-100.f,100.f);
    vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
    sight_draw_analysis_source(target);
    gs_matrix_pop();gs_projection_pop();gs_texrender_end(capture);
    return gs_texrender_get_texture(capture)!=nullptr;
}
bool capture_locked(Filter*f,obs_source_t*target,const Request&key){
    if(!capture_source(f->locked_pending,target,key.source_w,key.source_h,key.source_w,key.source_h))return false;
    if(!f->capture)f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->capture)return false;
    gs_texrender_reset(f->capture);
    if(!gs_texrender_begin(f->capture,key.w,key.h))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(key.w),0,float(key.h),-100.f,100.f);
    auto*tex=gs_texrender_get_texture(f->locked_pending);
    auto*base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
    if(base){
        gs_effect_set_texture(gs_effect_get_param_by_name(base,"image"),tex);
        while(gs_effect_loop(base,"Draw"))gs_draw_sprite(tex,0,key.w,key.h);
    }
    gs_blend_state_pop();
    gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->capture);
    return base&&gs_texrender_get_texture(f->capture);
}
void update_motion(Filter*f,obs_source_t*target,const Request&key){
    if(!f->reference||!f->reference_texture)return;
    const auto now=Clock::now();
    const auto mw=uint32_t(f->reference->rgba.cols),mh=uint32_t(f->reference->rgba.rows);
    if(now>=f->next_motion){
        f->next_motion=now+std::chrono::milliseconds(50);
        if(!f->motion_stage||mw!=f->motion_w||mh!=f->motion_h){
            if(f->motion_stage)gs_stagesurface_destroy(f->motion_stage);
            f->motion_stage=gs_stagesurface_create(mw,mh,GS_RGBA);
            f->motion_w=mw;f->motion_h=mh;
        }
        if(f->motion_stage&&capture_source(f->motion_capture,target,mw,mh,key.source_w,key.source_h)){
            gs_stage_texture(f->motion_stage,gs_texrender_get_texture(f->motion_capture));
            uint8_t *bytes=nullptr;uint32_t pitch=0;
            if(gs_stagesurface_map(f->motion_stage,&bytes,&pitch)){
                if(pitch>=mw*4){
                    cv::Mat frame(int(mh),int(mw),CV_8UC4,bytes,pitch);
                    f->motion.submit(f->reference,frame.clone(),now);
                    f->motion_at=now;
                }
                gs_stagesurface_unmap(f->motion_stage);
            }
        }
    }
    sight::nr::MotionResult motion;
    if(f->motion.latest(f->reference->sequence,motion)){
        if(!f->flow_texture)f->flow_texture=gs_texture_create(SIGHT_FLOW_WIDTH,SIGHT_FLOW_HEIGHT,GS_RGBA32F,1,nullptr,GS_DYNAMIC);
        if(f->flow_texture){
            std::array<float,SIGHT_FLOW_CELLS*4> grid{};
            for(size_t i=0;i<SIGHT_FLOW_CELLS;++i){
                const auto&c=motion.flow.cells[i];
                grid[i*4]=c.dx*c.confidence;grid[i*4+1]=c.dy*c.confidence;grid[i*4+2]=c.confidence;
            }
            gs_texture_set_image(f->flow_texture,reinterpret_cast<const uint8_t*>(grid.data()),SIGHT_FLOW_WIDTH*4*sizeof(float),false);
            f->motion_sequence=motion.sequence;f->motion_coverage=motion.flow.coverage;
        }
    }else{f->motion_sequence=0;f->motion_coverage=0.f;}
}

// Only the direct upstream producer can provide a geometrically compatible
// snapshot. Do not search unrelated sources or silently launch a model.
bool update_depth(Filter*f,obs_source_t*target,const Request&key){
    if(key.sync==2||f->depth_guidance<=0.f||!target||
       std::strcmp(obs_source_get_unversioned_id(target),"lll.sight.depth_filter")!=0||
       !obs_source_enabled(target)){
        f->depth_sequence=0;f->depth_owner.clear();return false;
    }
    const char* uuid=obs_source_get_uuid(target);
    if(!uuid||!*uuid)return false;
    if(f->depth_owner!=uuid){f->depth_owner=uuid;f->depth_sequence=0;}
    if(!f->depth_snapshot)f->depth_snapshot=std::make_unique<sight_depth_v1>();
    auto&s=*f->depth_snapshot;
    if(!sight::nr::read_depth_snapshot(obs_source_get_proc_handler(target),s,key.source_w,key.source_h,f->depth_sequence)){
        f->depth_sequence=0;return false;
    }
    if(!f->depth_texture||gs_texture_get_width(f->depth_texture)!=s.width||gs_texture_get_height(f->depth_texture)!=s.height){
        // The producer can omit pixels for a known sequence. Request a
        // complete snapshot only in the unexpected same-sequence resize case.
        if(f->depth_sequence==s.sequence&&
           !sight::nr::read_depth_snapshot(obs_source_get_proc_handler(target),s,key.source_w,key.source_h,0)){
            f->depth_sequence=0;return false;
        }
        if(f->depth_texture)gs_texture_destroy(f->depth_texture);
        f->depth_texture=gs_texture_create(s.width,s.height,GS_R8,1,nullptr,GS_DYNAMIC);
        f->depth_sequence=0;
    }
    if(!f->depth_texture){f->depth_sequence=0;return false;}
    if(f->depth_sequence!=s.sequence){
        gs_texture_set_image(f->depth_texture,s.pixels,s.width,false);
        f->depth_sequence=s.sequence;
        if(!f->depth_announced){
            blog(LOG_INFO,"[Sight/NR] SIGHT_NR_DEPTH_GUIDE_20261124_D61 active=%ux%u",s.width,s.height);
            f->depth_announced=true;
        }
    }
    return true;
}
// Borrow the existing immutable GPU map only for this render and its
// optional comparison passes. Never retain or destroy producer textures.
struct GradingMatteLease {
    obs_source_t* owner=nullptr;
    sight_matte_gpu_provider_v1 provider{};
    sight_matte_gpu_view_v1 view{};
    bool acquired=false;
    GradingMatteLease()=default;
    GradingMatteLease(const GradingMatteLease&)=delete;
    GradingMatteLease&operator=(const GradingMatteLease&)=delete;
    ~GradingMatteLease(){
        if(acquired)provider.release(provider.context);
        if(owner)obs_source_release(owner);
    }
    gs_texture_t* acquire(obs_source_t*target,uint32_t w,uint32_t h,int sync,int region){
        if(region<3||sync==2||!target||
            std::strcmp(obs_source_get_unversioned_id(target),"lll.sight.u2net_filter")!=0||
            !obs_source_enabled(target))return nullptr;
        owner=obs_source_get_ref(target);
        if(!owner)return nullptr;
        provider.abi_version=SIGHT_MATTE_GPU_ABI_V1;provider.struct_size=sizeof(provider);
        calldata_t args{};calldata_set_ptr(&args,"provider",&provider);
        const bool called=proc_handler_call(obs_source_get_proc_handler(owner),SIGHT_MATTE_GPU_PROC_V1,&args);
        calldata_free(&args);
        if(!called||provider.abi_version!=SIGHT_MATTE_GPU_ABI_V1||provider.struct_size!=sizeof(provider)||
           !provider.context||!provider.acquire||!provider.release)return nullptr;
        view.abi_version=SIGHT_MATTE_GPU_ABI_V1;view.struct_size=sizeof(view);
        acquired=provider.acquire(provider.context,250,&view)!=0;
        if(!acquired||!view.texture||!view.sequence||view.source_width!=w||view.source_height!=h||
           !view.width||!view.height||view.width>320||view.height>320)return nullptr;
        return static_cast<gs_texture_t*>(view.texture);
    }
};
void render(void*data,gs_effect_t*){
    auto*f=static_cast<Filter*>(data);
    auto*target=obs_filter_get_target(f->source);
    f->depth_drawn=false;
    auto passthrough=[&]{f->drawn_size=0;obs_source_skip_video_filter(f->source);};
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    if(!f->grading_request.load()&&f->grading_render)grading_release(f);
#endif
    if(!target||!obs_filter_get_parent(f->source)||!f->effect||f->strength<=0){passthrough();return;}
    uint32_t w=obs_source_get_base_width(target),h=obs_source_get_base_height(target);
    if(!w||!h||w>8192||h>8192){passthrough();return;}
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
    grading_tick(f,w,h);
#endif
    Request key;
    {
        std::unique_lock lock(f->input_mutex,std::try_to_lock);
        if(!lock.owns_lock()){passthrough();return;}
        const auto edge=uint32_t(f->edge.load());
        key.generation=f->generation;key.precision=f->precision;key.sync=f->sync;
        key.structure=f->structure;key.clarity=f->clarity;key.shadows=f->shadows;key.residual=f->residual;key.temporal=f->temporal;
        key.source_w=w;key.source_h=h;
        const uint32_t limit=sight::adaptive_neural_edge(edge,std::max(w,h),
            key.sync!=2&&f->adaptive_resolution.load()&&f->autopilot.load()&&f->pressure_hz.load()!=0,std::min(w,h));
        f->target_edge=limit;
        key.w=uint32_t(uint64_t(w)*limit/std::max(w,h));
        key.h=uint32_t(uint64_t(h)*limit/std::max(w,h));
    }
    if(std::min(key.w,key.h)<33){passthrough();return;}
    // GPU snapshots belong only to the frame-locked path. The worker owns
    // RGB bytes, not these textures, so switching modes can release them.
    if(key.sync!=2){
        if(f->locked_pending){gs_texrender_destroy(f->locked_pending);f->locked_pending=nullptr;}
        if(f->locked_display){gs_texrender_destroy(f->locked_display);f->locked_display=nullptr;}
    }
    if(key.sync!=1){
        f->reference.reset();
        if(f->reference_texture){gs_texture_destroy(f->reference_texture);f->reference_texture=nullptr;}
        if(f->flow_texture){gs_texture_destroy(f->flow_texture);f->flow_texture=nullptr;}
        if(f->motion_capture){gs_texrender_destroy(f->motion_capture);f->motion_capture=nullptr;}
        if(f->motion_stage){gs_stagesurface_destroy(f->motion_stage);f->motion_stage=nullptr;}
        f->motion_at={};f->next_motion={};
    }
    const auto now=Clock::now();
    const int hz=sight::combine_inference_limits(f->inference_hz.load(),f->autopilot?f->pressure_hz.load():0);
    const bool cadence_due=hz==0||f->last_capture_generation!=key.generation||
        now-f->last_capture>=std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(1.0/hz));
    bool available=false;
    const bool capture_due=cadence_due&&f->busy.compare_exchange_strong(available,true);
    {
        Result result;
        {
            std::unique_lock lock(f->output_mutex,std::try_to_lock);
            if(lock.owns_lock()&&!f->output.delta.empty())result=std::move(f->output);
        }
        if(!result.delta.empty()&&same(key,result.key)&&Clock::now()-result.key.completed<=output_age_limit(result.key)){
            if(!f->texture||gs_texture_get_width(f->texture)!=key.w||gs_texture_get_height(f->texture)!=key.h){
                if(f->texture)gs_texture_destroy(f->texture);
                f->texture=gs_texture_create(key.w,key.h,GS_RGBA32F,1,nullptr,GS_DYNAMIC);
            }
            if(f->texture&& (key.sync!=2||result.key.sequence==f->pending_sequence)){
                if(key.sync==2)std::swap(f->locked_pending,f->locked_display);
                f->reference=std::move(result.reference);
                f->motion_sequence=0;f->motion_coverage=0.f;f->next_motion={};f->motion_at={};
                if(f->reference){
                    const auto rw=uint32_t(f->reference->rgba.cols),rh=uint32_t(f->reference->rgba.rows);
                    if(!f->reference_texture||gs_texture_get_width(f->reference_texture)!=rw||gs_texture_get_height(f->reference_texture)!=rh){
                        if(f->reference_texture)gs_texture_destroy(f->reference_texture);
                        f->reference_texture=gs_texture_create(rw,rh,GS_RGBA,1,nullptr,GS_DYNAMIC);
                    }
                    if(f->reference_texture)gs_texture_set_image(f->reference_texture,f->reference->rgba.data,
                        uint32_t(f->reference->rgba.step),false);
                }
                gs_texture_set_image(f->texture,reinterpret_cast<const uint8_t*>(result.delta.data()),key.w*4*sizeof(float),false);
                f->displayed=std::move(result.key);
            }
        }
    }
    if(capture_due){
        bool queued=false;
        if(!f->capture)f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
        if(!f->stage||f->stage_w!=key.w||f->stage_h!=key.h){
            if(f->stage)gs_stagesurface_destroy(f->stage);
            f->stage=gs_stagesurface_create(key.w,key.h,GS_RGBA);
            f->stage_w=key.w;f->stage_h=key.h;
        }
        if(f->stage){
            if(key.sync==2?capture_locked(f,target,key):capture_source(f->capture,target,key.w,key.h,w,h)){
                if(auto*tex=gs_texrender_get_texture(f->capture)){
                    gs_stage_texture(f->stage,tex);
                    uint8_t*bytes=nullptr;uint32_t pitch=0;
                    if(gs_stagesurface_map(f->stage,&bytes,&pitch)){
                        if(pitch>=key.w*4){
                            Request r=key;r.captured=Clock::now();r.sequence=++f->next_sequence;
                            r.rgb.resize(size_t(key.w)*key.h*3);
                            if(key.sync==1&&key.temporal>0&&std::max(key.w,key.h)<=640)
                                r.alpha.resize(size_t(key.w)*key.h);
                            for(uint32_t y=0;y<key.h;++y)
                                for(uint32_t x=0;x<key.w;++x){
                                    const auto i=size_t(y)*key.w+x;
                                    const auto*pixel=bytes+size_t(y)*pitch+x*4;
                                    std::memcpy(r.rgb.data()+i*3,pixel,3);
                                    if(!r.alpha.empty())r.alpha[i]=pixel[3];
                                }
                            std::unique_lock lock(f->input_mutex,std::try_to_lock);
                            if(lock.owns_lock()&&f->generation==key.generation&&!f->stop){
                                if(f->autopilot){
                                    r.render_counters=sight::FrameCounters{obs_get_total_frames(),obs_get_lagged_frames()};
                                    if(auto* video=obs_get_video())r.encode_counters=sight::FrameCounters{
                                        video_output_get_total_frames(video),video_output_get_skipped_frames(video)};
                                }
                                f->last_capture=now;f->last_capture_generation=key.generation;
                                f->pending_sequence=r.sequence;
                                f->submitted_sequence=r.sequence;f->submitted_mode=r.sync;
                                f->input=std::move(r);f->queued=true;queued=true;f->wake.notify_one();
                            }
                        }
                        gs_stagesurface_unmap(f->stage);
                    }
                }
            }
        }
        if(!queued)f->busy=false;
    }
    if(!f->texture||!compatible(key,f->displayed)||(key.sync==2&&!same(key,f->displayed))||f->generation!=key.generation||
       Clock::now()-f->displayed.completed>output_age_limit(f->displayed)){passthrough();return;}
    key.w=f->displayed.w;key.h=f->displayed.h;
    auto*correction=gs_effect_get_param_by_name(f->effect,"correction");
    auto*strength=gs_effect_get_param_by_name(f->effect,"strength");
    if(!correction||!strength){passthrough();return;}
    vec2 correction_size{},source_size{},proxy_size{};
    vec2_set(&source_size,float(w),float(h));
    vec2_set(&correction_size,float(key.w),float(key.h));
    vec2_set(&proxy_size,float(key.w),float(key.h));
    auto*reference=f->texture;auto*flow=f->texture;
    float flow_enabled=0.f;
    if(key.sync==1){
        update_motion(f,target,key);
        if(!f->reference_texture||!f->motion_capture||Clock::now()-f->motion_at>std::chrono::milliseconds(150)){
            passthrough();return;
        }
        if(!gs_texrender_get_texture(f->motion_capture)){passthrough();return;}
        reference=f->reference_texture;flow=f->flow_texture?f->flow_texture:f->reference_texture;
        vec2_set(&proxy_size,float(f->motion_w),float(f->motion_h));
        flow_enabled=f->motion_sequence==f->displayed.sequence&&f->motion_coverage>0.f?1.f:0.f;
    }
    const bool depth_ready=update_depth(f,target,key);
    const float relighting=f->relighting.load(),detail=f->surface_detail.load(),color=f->color_strength.load(),
        highlight=f->highlight_protection.load(),hud=f->hud_protection.load(),
        edge=(key.w<w||key.h<h)?f->edge_aware.load():0.f,depth=depth_ready?f->depth_guidance.load():0.f,
        live_strength=f->strength.load();
    const int grading_region=f->grading_region.load();
    GradingMatteLease matte_lease;
    auto*grading_matte=matte_lease.acquire(target,w,h,key.sync,grading_region);
    const float preserve_highlights=f->preserve_highlights.load();
    const float preserve_shadows=f->preserve_shadows.load();
    const float artifact_guard=f->artifact_guard.load();
    const float texture_hold=f->texture_hold.load();
    const float grading_radius=f->grading_radius.load();
    const float region_x=f->region_x.load();
    const float region_y=f->region_y.load();
    const float region_width=f->region_width.load();
    const float region_height=f->region_height.load();
    const float region_feather=f->region_feather.load();
    // OBS clears effect parameter values at technique end. Bind the same
    // captured controls and textures for program and each preview pass.
    auto bind=[&](float amount){
        auto param=[&](const char*name){return gs_effect_get_param_by_name(f->effect,name);};
        gs_effect_set_vec2(param("correction_size"),&correction_size);
        gs_effect_set_vec2(param("source_size"),&source_size);
        gs_effect_set_vec2(param("proxy_size"),&proxy_size);
        gs_effect_set_float(param("relighting"),relighting);
        gs_effect_set_float(param("surface_detail"),detail);
        gs_effect_set_float(param("color_strength"),color);
        gs_effect_set_float(param("highlight_protection"),highlight);
        gs_effect_set_float(param("hud_protection"),hud);
        gs_effect_set_int(param("grading_region"),grading_region);
        gs_effect_set_texture(param("grading_matte"),grading_matte?grading_matte:f->texture);
        gs_effect_set_float(param("matte_available"),grading_matte?1.f:0.f);
        gs_effect_set_float(param("preserve_highlights"),preserve_highlights);
        gs_effect_set_float(param("preserve_shadows"),preserve_shadows);
        gs_effect_set_float(param("artifact_guard"),artifact_guard);
        gs_effect_set_float(param("texture_hold"),texture_hold);
        gs_effect_set_float(param("grading_radius"),grading_radius);
        gs_effect_set_float(param("region_x"),region_x);
        gs_effect_set_float(param("region_y"),region_y);
        gs_effect_set_float(param("region_width"),region_width);
        gs_effect_set_float(param("region_height"),region_height);
        gs_effect_set_float(param("region_feather"),region_feather);
        gs_effect_set_int(param("sync_mode"),key.sync);
        gs_effect_set_float(param("edge_aware"),edge);
        gs_effect_set_float(param("flow_enabled"),flow_enabled);
        gs_effect_set_texture(param("reference_image"),reference);
        gs_effect_set_texture(param("motion_grid"),flow);
        gs_effect_set_texture(param("depth_image"),depth_ready?f->depth_texture:f->texture);
        gs_effect_set_float(param("depth_guidance"),depth);
        gs_effect_set_texture(correction,f->texture);
        gs_effect_set_float(strength,amount);
    };
    if(key.sync==2){
        auto*tex=f->locked_display?gs_texrender_get_texture(f->locked_display):nullptr;
        if(!tex){passthrough();return;}
        gs_effect_set_texture(gs_effect_get_param_by_name(f->effect,"image"),tex);
        bind(live_strength);
        while(gs_effect_loop(f->effect,"Draw"))gs_draw_sprite(tex,0,w,h);
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
        grading_offer(f,w,h,tex,live_strength,key.generation,bind);
#endif
        f->drawn_conditioning=uint32_t(key.structure)|(uint32_t(key.clarity)<<8)|(uint32_t(key.shadows)<<16);
        f->drawn_residual=key.residual;
        f->drawn_history_weight=f->displayed.history_weight;
        f->drawn_size=(uint64_t(key.w)<<32)|key.h;
        return;
    }
    if(obs_source_process_filter_begin(f->source,GS_RGBA,OBS_NO_DIRECT_RENDERING)){
        bind(live_strength);
        obs_source_process_filter_end(f->source,f->effect,w,h);
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
        grading_offer(f,w,h,nullptr,live_strength,key.generation,bind);
#endif
        f->depth_drawn=depth_ready;
        f->drawn_conditioning=uint32_t(key.structure)|(uint32_t(key.clarity)<<8)|(uint32_t(key.shadows)<<16);
        f->drawn_residual=key.residual;
        f->drawn_history_weight=f->displayed.history_weight;
        f->drawn_size=(uint64_t(key.w)<<32)|key.h;
    }
}
}
#ifdef SIGHT_HAVE_NEURAL_PREVIEW
MODULE_EXPORT QWidget* sight_create_neural_grading_dock(){
    auto*app=qobject_cast<QApplication*>(QCoreApplication::instance());
    return app&&app->thread()==QThread::currentThread()?new GradingDock:nullptr;
}
namespace {
QPointer<QWidget> neural_dock;
constexpr const char* neural_dock_id="lll.sight.neural-grading";
}
void register_neural_grading_dock(){
    // Resolve the frontend only when present. Standalone libobs test and
    // non-frontend hosts continue to load the neural filter without it.
    using Add=bool(*)(const char*,const char*,void*);
    using Remove=void(*)(const char*);
    auto add=reinterpret_cast<Add>(dlsym(RTLD_DEFAULT,"obs_frontend_add_dock_by_id"));
    auto remove=reinterpret_cast<Remove>(dlsym(RTLD_DEFAULT,"obs_frontend_remove_dock"));
    if(!add||!remove||neural_dock)return;
    auto*widget=sight_create_neural_grading_dock();
    if(!widget)return;
    if(add(neural_dock_id,"Sight · Neural Grading",widget)){
        neural_dock=widget;
        blog(LOG_INFO,"[Sight/NR] Neural grading dock registered");
    }else delete widget;
}
void unregister_neural_grading_dock(){
    if(!neural_dock)return;
    using Remove=void(*)(const char*);
    if(auto remove=reinterpret_cast<Remove>(dlsym(RTLD_DEFAULT,"obs_frontend_remove_dock"))){
        neural_dock->hide();remove(neural_dock_id);
    }
    if(neural_dock)delete neural_dock.data();
}
#endif
struct obs_source_info sight_neural_rendering_filter_info={
    .id="lll.sight.neural_rendering_filter",
    .type=OBS_SOURCE_TYPE_FILTER,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=name,.create=create,.destroy=destroy,.get_defaults=defaults,
    .get_properties=properties,.update=update,.video_render=render,
};
